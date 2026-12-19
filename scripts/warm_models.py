#!/usr/bin/env python3
"""One-time warmup: inspect supported ONNX models, download into .model_cache, and precompute corpus embeddings."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CORPUS_PATH = PROJECT_ROOT / "data" / "corpus" / "public_legal_chunks.jsonl"
EMB_PATH = PROJECT_ROOT / "data" / "corpus" / "embeddings.npy"
META_PATH = PROJECT_ROOT / "data" / "corpus" / "embeddings_meta.json"
CACHE_DIR = PROJECT_ROOT / ".model_cache"

EMBED_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"


def pick_reranker() -> tuple[str, float]:
    from fastembed.rerank.cross_encoder import TextCrossEncoder

    models = TextCrossEncoder.list_supported_models()
    by_name = {m["model"]: float(m.get("size_in_GB", 99.0)) for m in models}
    print("Available Cross-Encoders:")
    for name, sz in sorted(by_name.items(), key=lambda x: x[1]):
        print(f"  - {name} ({sz:.2f} GB)")

    # Prefer quantized multilingual INT8 BGE reranker (0.57 GB) for strong Turkish + English reranking
    for candidate in (
        "BAAI/bge-reranker-v2-m3-int8",
        "jinaai/jina-reranker-v2-base-multilingual",
        "BAAI/bge-reranker-base",
        "Xenova/ms-marco-MiniLM-L-6-v2",
    ):
        if candidate in by_name and by_name[candidate] <= 0.65:
            return candidate, by_name[candidate]

    # Pick smallest supported if none matched preference
    smallest_name, smallest_sz = min(by_name.items(), key=lambda x: x[1])
    return smallest_name, smallest_sz


def main() -> None:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    from fastembed import TextEmbedding
    from fastembed.rerank.cross_encoder import TextCrossEncoder

    rerank_model, rerank_sz = pick_reranker()
    print(f"\n[WARM] Embedding model: {EMBED_MODEL}")
    print(f"[WARM] Selected reranker: {rerank_model} ({rerank_sz:.2f} GB)")
    print(f"[WARM] Cache dir: {CACHE_DIR}")

    embedder = TextEmbedding(model_name=EMBED_MODEL, cache_dir=str(CACHE_DIR))
    reranker = TextCrossEncoder(model_name=rerank_model, cache_dir=str(CACHE_DIR))

    # Quick smoke test on reranker download
    _ = list(reranker.rerank("haksız fiil", ["TBK m.49 haksız fiil sorumluluğu."]))

    chunks = [json.loads(ln) for ln in CORPUS_PATH.open("r", encoding="utf-8") if ln.strip()]
    texts = [f"{c['citation']} — {c['title']}\n{c['text'][:1200]}" for c in chunks]
    print(f"[WARM] Encoding {len(texts)} chunks...")
    vecs = np.vstack(list(embedder.embed(texts, batch_size=32))).astype(np.float32)
    norms = np.linalg.norm(vecs, axis=1, keepdims=True)
    vecs = vecs / np.maximum(norms, 1e-12)

    np.save(EMB_PATH, vecs)
    meta = {
        "embed_model": EMBED_MODEL,
        "rerank_model": rerank_model,
        "rerank_size_gb": rerank_sz,
        "num_chunks": int(vecs.shape[0]),
        "dim": int(vecs.shape[1]),
    }
    META_PATH.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"[WARM] Saved embeddings {vecs.shape} to {EMB_PATH}")
    print(f"[WARM] Saved metadata to {META_PATH}")


if __name__ == "__main__":
    main()
