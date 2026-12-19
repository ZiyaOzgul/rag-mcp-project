"""Hybrid Turkish Legal Retriever: Naive BM25, Dense Vector, Hybrid RRF, and Cross-Encoder Reranking."""

from __future__ import annotations

import json
import math
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
from rank_bm25 import BM25Okapi

from rag_engine.turkish_norm import (
    STANDALONE_ARTICLE_RE,
    detect_unindexed_law,
    extract_citations,
    tokenize_naive,
    tokenize_turkish,
    tr_fold,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_CORPUS_PATH = PROJECT_ROOT / "data" / "corpus" / "public_legal_chunks.jsonl"
DEFAULT_EMBEDDINGS_PATH = PROJECT_ROOT / "data" / "corpus" / "embeddings.npy"
DEFAULT_META_PATH = PROJECT_ROOT / "data" / "corpus" / "embeddings_meta.json"
DEFAULT_CACHE_DIR = PROJECT_ROOT / ".model_cache"

DEFAULT_EMBED_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
DEFAULT_RERANK_MODEL = "jinaai/jina-reranker-v2-base-multilingual"

RETRIEVAL_MODES = ("bm25_naive", "vector_only", "hybrid_rrf", "hybrid_rrf_rerank")


def _sigmoid(x: float) -> float:
    if x >= 0:
        z = math.exp(-min(x, 30.0))
        return 1.0 / (1.0 + z)
    z = math.exp(max(x, -30.0))
    return z / (1.0 + z)


def load_chunks(corpus_path: Path = DEFAULT_CORPUS_PATH) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with corpus_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


class HybridLegalRetriever:
    """Offline-capable hybrid retriever with stage-level tracing and deterministic refusal gate."""

    def __init__(
        self,
        corpus_path: Path = DEFAULT_CORPUS_PATH,
        embeddings_path: Path = DEFAULT_EMBEDDINGS_PATH,
        meta_path: Path = DEFAULT_META_PATH,
        cache_dir: Path = DEFAULT_CACHE_DIR,
        use_local_only: bool = True,
        rrf_k: int = 60,
        rerank_pool: int = 8,
        tau_vector: float = 0.42,
        tau_rerank_prob: float = 0.25,
    ) -> None:
        self.corpus_path = Path(corpus_path)
        self.embeddings_path = Path(embeddings_path)
        self.meta_path = Path(meta_path)
        self.cache_dir = Path(cache_dir)
        self.use_local_only = use_local_only
        self.rrf_k = rrf_k
        self.rerank_pool = rerank_pool
        self.tau_vector = tau_vector
        self.tau_rerank_prob = tau_rerank_prob

        self.chunks = load_chunks(self.corpus_path)
        self.index_by_law_art: dict[tuple[str, str], list[int]] = {}
        self.index_by_decision: dict[str, list[int]] = {}

        for i, c in enumerate(self.chunks):
            lc = str(c.get("law_code", "")).upper()
            art = str(c.get("article_no", "")).strip()
            dec = str(c.get("decision_id", "")).strip()
            if lc and art:
                self.index_by_law_art.setdefault((lc, str(int(art))), []).append(i)
            if dec:
                self.index_by_decision.setdefault(dec, []).append(i)

        # Read model metadata written by scripts/warm_models.py
        self.embed_model_name = DEFAULT_EMBED_MODEL
        self.rerank_model_name = DEFAULT_RERANK_MODEL
        if self.meta_path.exists():
            meta = json.loads(self.meta_path.read_text(encoding="utf-8"))
            self.embed_model_name = meta.get("embed_model", self.embed_model_name)
            self.rerank_model_name = meta.get("rerank_model", self.rerank_model_name)

        # Build both BM25 indexes (naive baseline vs Turkish-normalized)
        naive_docs = [tokenize_naive(f"{c['citation']} {c['title']} {c['text']}") for c in self.chunks]
        norm_docs = [tokenize_turkish(f"{c['citation']} {c['title']} {c['text']}") for c in self.chunks]
        self.bm25_naive = BM25Okapi(naive_docs)
        self.bm25_tr = BM25Okapi(norm_docs)

        # Load L2-normalized dense embeddings
        if not self.embeddings_path.exists():
            raise FileNotFoundError(
                f"Embeddings file not found at {self.embeddings_path}. Run scripts/warm_models.py first."
            )
        emb = np.load(self.embeddings_path).astype(np.float32)
        norms = np.linalg.norm(emb, axis=1, keepdims=True)
        self.embeddings = emb / np.maximum(norms, 1e-12)

        # Lazy-loaded ONNX models
        self._embedder = None
        self._reranker = None

    def _ensure_embedder(self):
        if self._embedder is None:
            if self.use_local_only:
                os.environ.setdefault("HF_HUB_OFFLINE", "1")
            from fastembed import TextEmbedding

            self._embedder = TextEmbedding(
                model_name=self.embed_model_name,
                cache_dir=str(self.cache_dir),
                local_files_only=self.use_local_only,
            )
        return self._embedder

    def _ensure_reranker(self):
        if self._reranker is None:
            if self.use_local_only:
                os.environ.setdefault("HF_HUB_OFFLINE", "1")
            from fastembed.rerank.cross_encoder import TextCrossEncoder

            self._reranker = TextCrossEncoder(
                model_name=self.rerank_model_name,
                cache_dir=str(self.cache_dir),
                local_files_only=self.use_local_only,
            )
        return self._reranker

    def _embed_query(self, query: str) -> np.ndarray:
        embedder = self._ensure_embedder()
        vec = np.asarray(next(iter(embedder.embed([query]))), dtype=np.float32)
        norm = float(np.linalg.norm(vec))
        return vec / max(norm, 1e-12)

    def _check_explicit_out_of_corpus(self, query: str) -> str | None:
        unindexed = detect_unindexed_law(query)
        if unindexed:
            return f"Requested law is outside the indexed public corpus: {unindexed}."

        # Explicit statute + article number absent from corpus (e.g. "TBK m.999")
        cites = extract_citations(query)
        if cites:
            missing = []
            for c in cites:
                if c["kind"] == "statute":
                    if (c["law_code"].upper(), c["article_no"]) not in self.index_by_law_art:
                        missing.append(c["canonical"])
                elif c["kind"] == "decision":
                    if c["decision_id"] not in self.index_by_decision:
                        missing.append(c["canonical"])
            if len(missing) == len(cites):
                return f"Requested citation(s) not present in indexed corpus: {', '.join(missing)}."

        # Explicit standalone large article like "Madde 9999"
        if not cites:
            for m in STANDALONE_ARTICLE_RE.finditer(query):
                art_no = str(int(m.group(1)))
                if not any(art == art_no for (_, art) in self.index_by_law_art):
                    return f"Article {art_no} is not present in the indexed corpus."

        return None

    def search(
        self,
        query: str,
        mode: str = "hybrid_rrf_rerank",
        top_k: int = 5,
        law_code: str | None = None,
    ) -> dict[str, Any]:
        if mode not in RETRIEVAL_MODES:
            raise ValueError(f"Unsupported mode '{mode}'. Choose one of {RETRIEVAL_MODES}.")

        t0 = time.perf_counter()
        lexical_ms = 0.0
        vector_ms = 0.0
        rerank_ms = 0.0

        n = len(self.chunks)
        allowed_mask = np.ones(n, dtype=bool)
        if law_code:
            lc_norm = law_code.strip().upper()
            allowed_mask = np.array(
                [str(c.get("law_code", "")).upper() == lc_norm for c in self.chunks], dtype=bool
            )

        # Deterministic check for explicitly unindexed laws/citations
        refusal_reason = self._check_explicit_out_of_corpus(query)

        # Channel 1: Lexical (naive vs Turkish-normalized)
        bm25_scores = np.zeros(n, dtype=np.float32)
        t_lex = time.perf_counter()
        if mode == "bm25_naive":
            q_toks = tokenize_naive(query)
            if q_toks:
                bm25_scores = np.asarray(self.bm25_naive.get_scores(q_toks), dtype=np.float32)
        elif mode in ("hybrid_rrf", "hybrid_rrf_rerank"):
            q_toks = tokenize_turkish(query)
            if q_toks:
                bm25_scores = np.asarray(self.bm25_tr.get_scores(q_toks), dtype=np.float32)
        lexical_ms = (time.perf_counter() - t_lex) * 1000.0

        # Channel 2: Dense multilingual vector similarity
        vec_scores = np.full(n, -1.0, dtype=np.float32)
        if mode in ("vector_only", "hybrid_rrf", "hybrid_rrf_rerank"):
            t_vec = time.perf_counter()
            q_vec = self._embed_query(query)
            vec_scores = self.embeddings @ q_vec
            vector_ms = (time.perf_counter() - t_vec) * 1000.0

        # Exact canonical citation matches (used in hybrid modes)
        exact_cite_hits: set[int] = set()
        if mode in ("hybrid_rrf", "hybrid_rrf_rerank"):
            for c in extract_citations(query):
                if c["kind"] == "statute":
                    exact_cite_hits.update(self.index_by_law_art.get((c["law_code"].upper(), c["article_no"]), []))
                elif c["kind"] == "decision":
                    exact_cite_hits.update(self.index_by_decision.get(c["decision_id"], []))
            exact_cite_hits = {i for i in exact_cite_hits if allowed_mask[i]}

        # Mask disallowed docs
        masked_bm25 = np.where(allowed_mask, bm25_scores, -1e9)
        masked_vec = np.where(allowed_mask, vec_scores, -1e9)

        max_bm25 = float(np.max(masked_bm25)) if n > 0 else 0.0
        max_vec = float(np.max(masked_vec)) if n > 0 else -1.0

        # Ranking per mode
        rerank_raw: dict[int, float] = {}
        rerank_prob: dict[int, float] = {}

        if mode == "bm25_naive":
            order = [int(i) for i in np.argsort(-masked_bm25)[: max(top_k, 10)] if allowed_mask[i]]
            final_scores = {i: float(masked_bm25[i]) for i in order}
        elif mode == "vector_only":
            order = [int(i) for i in np.argsort(-masked_vec)[: max(top_k, 10)] if allowed_mask[i]]
            final_scores = {i: float(masked_vec[i]) for i in order}
        else:
            # Reciprocal Rank Fusion over lexical + vector + exact citation channel
            rrf = np.zeros(n, dtype=np.float64)
            lex_rank = [int(i) for i in np.argsort(-masked_bm25)[:40] if allowed_mask[i] and masked_bm25[i] > 0]
            vec_rank = [int(i) for i in np.argsort(-masked_vec)[:40] if allowed_mask[i]]
            for r, idx in enumerate(lex_rank, start=1):
                rrf[idx] += 1.0 / (self.rrf_k + r)
            for r, idx in enumerate(vec_rank, start=1):
                rrf[idx] += 1.0 / (self.rrf_k + r)
            for idx in exact_cite_hits:
                rrf[idx] += 0.08  # Strong deterministic boost for exact canonical citation match

            pool_size = max(top_k, self.rerank_pool if mode == "hybrid_rrf_rerank" else 10)
            cand_indices = [int(i) for i in np.argsort(-rrf)[:pool_size] if allowed_mask[i]]

            if mode == "hybrid_rrf":
                order = cand_indices
                final_scores = {i: float(rrf[i]) for i in order}
            else:
                # Skip expensive Cross-Encoder inference if query already failed explicit out-of-corpus check
                # or has zero exact citations + low dense similarity for an obvious off-topic refusal.
                if refusal_reason is None:
                    # Stage 3: ONNX Cross-Encoder reranking (top-8 pool, concise 480-char passage for fast CPU p95)
                    t_rr = time.perf_counter()
                    reranker = self._ensure_reranker()
                    passages = [
                        f"{self.chunks[i]['citation']} — {self.chunks[i]['title']}\n{self.chunks[i]['text'][:480]}"
                        for i in cand_indices
                    ]
                    if passages:
                        ce_scores = [float(s) for s in reranker.rerank(query, passages)]
                        for idx, raw_s in zip(cand_indices, ce_scores):
                            rerank_raw[idx] = raw_s
                            rerank_prob[idx] = _sigmoid(raw_s)
                    rerank_ms = (time.perf_counter() - t_rr) * 1000.0

                # Normalize RRF inside pool to [0, 1] and fuse cleanly with Cross-Encoder probability
                max_rrf = max((rrf[i] for i in cand_indices), default=1.0) or 1.0
                combined: dict[int, float] = {}
                for idx in cand_indices:
                    norm_rrf = float(rrf[idx] / max_rrf)
                    prob = rerank_prob.get(idx, 0.5)
                    cite_bonus = 0.35 if idx in exact_cite_hits else 0.0
                    combined[idx] = 0.55 * norm_rrf + 0.45 * prob + cite_bonus

                order = sorted(cand_indices, key=lambda i: combined[i], reverse=True)
                final_scores = combined

        # Semantic / confidence refusal gate (for hybrid and vector modes)
        if refusal_reason is None and mode != "bm25_naive":
            top_ce_prob = max(rerank_prob.values(), default=0.0)
            if max_vec < self.tau_vector:
                if mode == "hybrid_rrf_rerank":
                    if top_ce_prob < self.tau_rerank_prob and not exact_cite_hits:
                        refusal_reason = (
                            f"Low retrieval confidence (max_vector_sim={max_vec:.3f} < {self.tau_vector:.2f}, "
                            f"max_rerank_prob={top_ce_prob:.3f} < {self.tau_rerank_prob:.2f})."
                        )
                elif mode == "vector_only":
                    refusal_reason = f"Low dense vector confidence (max_vector_sim={max_vec:.3f} < {self.tau_vector:.2f})."
                elif mode == "hybrid_rrf" and max_bm25 <= 0.0 and not exact_cite_hits:
                    refusal_reason = (
                        f"Low hybrid confidence (max_vector_sim={max_vec:.3f} < {self.tau_vector:.2f}, zero lexical match)."
                    )
        elif refusal_reason is None and mode == "bm25_naive" and max_bm25 <= 0.0:
            refusal_reason = "No lexical overlap found in corpus (naive BM25)."

        insufficient = refusal_reason is not None
        results: list[dict[str, Any]] = []
        if not insufficient:
            for rank, idx in enumerate(order[:top_k], start=1):
                c = self.chunks[idx]
                results.append(
                    {
                        "rank": rank,
                        "chunk_id": c["chunk_id"],
                        "source_type": c["source_type"],
                        "law_code": c["law_code"],
                        "law_abbrev": c["law_abbrev"],
                        "article_no": c["article_no"],
                        "decision_id": c["decision_id"],
                        "citation": c["citation"],
                        "title": c["title"],
                        "text": c["text"],
                        "score": round(float(final_scores[idx]), 5),
                        "signals": {
                            "bm25": round(float(max(0.0, masked_bm25[idx])), 4),
                            "vector_sim": round(float(masked_vec[idx]), 4) if masked_vec[idx] > -1.0 else None,
                            "exact_citation": idx in exact_cite_hits,
                            "rerank_prob": round(float(rerank_prob[idx]), 4) if idx in rerank_prob else None,
                        },
                    }
                )

        total_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "query": query,
            "mode": mode,
            "status": "INSUFFICIENT_CONTEXT" if insufficient else "OK",
            "insufficient_context": insufficient,
            "refusal_reason": refusal_reason,
            "results": results,
            "trace_ms": {
                "lexical_ms": round(lexical_ms, 2),
                "vector_ms": round(vector_ms, 2),
                "rerank_ms": round(rerank_ms, 2),
                "total_ms": round(total_ms, 2),
            },
            "confidence": {
                "max_vector_sim": round(max_vec, 4) if max_vec > -1.0 else None,
                "max_bm25": round(max_bm25, 4),
                "exact_citation_hits": len(exact_cite_hits),
                "max_rerank_prob": round(max(rerank_prob.values(), default=0.0), 4) if rerank_prob else None,
            },
        }

    def assemble_context(
        self,
        query: str,
        max_tokens: int = 1200,
        mode: str = "hybrid_rrf_rerank",
        top_k: int = 6,
    ) -> dict[str, Any]:
        """Separate retrieval from generation: enforce strict token budget and structured refusal."""
        res = self.search(query=query, mode=mode, top_k=top_k)
        if res["insufficient_context"]:
            return {
                "status": "INSUFFICIENT_CONTEXT",
                "insufficient_context": True,
                "refusal_reason": res["refusal_reason"],
                "context_text": "",
                "citations_available": [],
                "used_chunks": [],
                "estimated_tokens": 0,
                "trace_ms": res["trace_ms"],
                "guardrail_instruction": (
                    "Refuse to answer using prior knowledge. Inform the user that the indexed public "
                    "Turkish legal corpus lacks sufficient evidence for this query."
                ),
            }

        # Rough conservative token heuristic for Turkish text (~3.2 chars/token)
        char_budget = int(max_tokens * 3.2)
        blocks: list[str] = []
        used_chunks: list[dict[str, Any]] = []
        used_chars = 0

        for item in res["results"]:
            block = f"[{item['citation']}] {item['title']}\n{item['text']}"
            if blocks and used_chars + len(block) > char_budget:
                break
            blocks.append(block)
            used_chars += len(block) + 2
            used_chunks.append({
                "chunk_id": item["chunk_id"],
                "citation": item["citation"],
                "law_code": item["law_code"],
                "article_no": item["article_no"],
                "decision_id": item["decision_id"],
                "score": item["score"],
            })

        return {
            "status": "OK",
            "insufficient_context": False,
            "refusal_reason": None,
            "context_text": "\n\n---\n\n".join(blocks),
            "citations_available": [c["citation"] for c in used_chunks],
            "used_chunks": used_chunks,
            "estimated_tokens": int(used_chars / 3.2),
            "trace_ms": res["trace_ms"],
            "guardrail_instruction": (
                "Answer ONLY from the bracketed context above. Cite every factual legal claim using "
                "its exact bracketed citation (e.g. [TBK m.49]). Verify citations via verify_legal_citations."
            ),
        }
