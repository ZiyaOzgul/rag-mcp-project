#!/usr/bin/env python3
"""
Automated 100-case 4-way retrieval ablation, refusal guardrail, citation-verifier, and latency benchmark.

Usage:
    python -m rag_engine.evaluate [--ci-gate] [--eval-path data/eval/golden_100.jsonl]
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np

from rag_engine.citations import verify_citations
from rag_engine.retriever import PROJECT_ROOT, RETRIEVAL_MODES, HybridLegalRetriever

# Model scores differ slightly between CPUs, enough to swap two near-tied results. One swap at rank 1
# costs 0.0067 MRR and one lost hit costs 0.0133 Recall over 75 grounded queries, so the floors sit
# about one question below the recorded results (0.8533 and 0.7531).
MIN_RECALL_AT_5 = 0.84
MIN_MRR_AT_10 = 0.74

DEFAULT_EVAL_PATH = PROJECT_ROOT / "data" / "eval" / "golden_100.jsonl"
RESULTS_JSON = PROJECT_ROOT / "benchmarks" / "latest_results.json"
REPORT_MD = PROJECT_ROOT / "benchmarks" / "latest_report.md"


def load_eval_cases(path: Path) -> list[dict[str, Any]]:
    cases: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                cases.append(json.loads(line))
    return cases


def dcg_at_k(relevances: list[int], k: int) -> float:
    return sum((rel / math.log2(idx + 2)) for idx, rel in enumerate(relevances[:k]))


def eval_citation_verifier() -> dict[str, Any]:
    """Deterministic unit benchmark for hallucinated vs grounded citation verification."""
    sample_chunks = [
        {"chunk_id": "tbk-6098-m49", "law_code": "TBK-6098", "article_no": "49", "citation": "TBK m.49", "decision_id": ""},
        {"chunk_id": "isk-4857-m17", "law_code": "ISK-4857", "article_no": "17", "citation": "İşK m.17", "decision_id": ""},
        {"chunk_id": "karar-1", "law_code": "DECISION", "article_no": "", "citation": "Karar #1000002600", "decision_id": "1000002600"},
    ]
    cases = [
        ("Haksız fiil sorumluluğu TBK m.49 hükmüne dayanır.", True),
        ("Bildirimli fesih süreleri İşK m.17 uyarınca belirlenir.", True),
        ("İlgili içtihat Karar #1000002600 kapsamında değerlendirilmiştir.", True),
        ("Bu tazminat TBK m.999 gereğince ödenir.", False),
        ("Sanık TCK m.141 uyarınca cezalandırılır.", False),
        ("TBK m.49 ve İşK m.17 birlikte uygulanır; ancak HMK m.999 geçerli değildir.", False),
        ("Genel değerlendirme yapılmıştır, ek madde belirtilmemiştir.", True),
        ("Karar #9999999999 emsal oluşturur.", False),
    ]
    correct = 0
    for text, expected_valid in cases:
        out = verify_citations(text, sample_chunks)
        if out["valid"] == expected_valid:
            correct += 1
    return {"cases": len(cases), "correct": correct, "accuracy": round(correct / len(cases), 4)}


def evaluate_mode(retriever: HybridLegalRetriever, cases: list[dict[str, Any]], mode: str) -> dict[str, Any]:
    grounded = [c for c in cases if not c.get("expected_refusal", False)]
    traps = [c for c in cases if c.get("expected_refusal", False)]

    hit_1 = 0
    hit_5 = 0
    mrr_sum = 0.0
    ndcg_5_sum = 0.0
    false_refusals = 0
    true_refusals = 0
    latencies: list[float] = []
    by_category: dict[str, dict[str, Any]] = {}

    for case in cases:
        res = retriever.search(query=case["query"], mode=mode, top_k=10)
        latencies.append(res["trace_ms"]["total_ms"])
        cat = case.get("category", "other")
        by_category.setdefault(cat, {"n": 0, "hit5": 0, "mrr": 0.0, "refused": 0})
        by_category[cat]["n"] += 1
        if res["insufficient_context"]:
            by_category[cat]["refused"] += 1

        if case.get("expected_refusal", False):
            if res["insufficient_context"]:
                true_refusals += 1
            continue

        expected_ids = set(case.get("expected_chunk_ids", []))
        if res["insufficient_context"]:
            false_refusals += 1
            continue

        ranked_ids = [r["chunk_id"] for r in res["results"]]
        rels = [1 if cid in expected_ids else 0 for cid in ranked_ids]

        if rels and rels[0] == 1:
            hit_1 += 1
        if any(rels[:5]):
            hit_5 += 1
            by_category[cat]["hit5"] += 1

        rr = 0.0
        for rank, rel in enumerate(rels[:10], start=1):
            if rel == 1:
                rr = 1.0 / rank
                break
        mrr_sum += rr
        by_category[cat]["mrr"] += rr

        ideal_rels = sorted([1] * min(len(expected_ids), 5), reverse=True)
        idcg = dcg_at_k(ideal_rels, 5)
        if idcg > 0:
            ndcg_5_sum += dcg_at_k(rels, 5) / idcg

    n_g = max(len(grounded), 1)
    n_t = max(len(traps), 1)
    p50 = float(np.percentile(latencies, 50)) if latencies else 0.0
    p95 = float(np.percentile(latencies, 95)) if latencies else 0.0

    cat_summary = {}
    for cat, st in sorted(by_category.items()):
        if cat == "out_of_corpus_trap":
            cat_summary[cat] = {"n": st["n"], "refusal_rate": round(st["refused"] / st["n"], 4)}
        else:
            cat_summary[cat] = {
                "n": st["n"],
                "recall_5": round(st["hit5"] / st["n"], 4),
                "mrr_10": round(st["mrr"] / st["n"], 4),
                "false_refusals": st["refused"],
            }

    return {
        "mode": mode,
        "grounded_queries": len(grounded),
        "trap_queries": len(traps),
        "recall_at_1": round(hit_1 / n_g, 4),
        "recall_at_5": round(hit_5 / n_g, 4),
        "mrr_at_10": round(mrr_sum / n_g, 4),
        "ndcg_at_5": round(ndcg_5_sum / n_g, 4),
        "refusal_accuracy": round(true_refusals / n_t, 4),
        "false_refusal_rate": round(false_refusals / n_g, 4),
        "p50_ms": round(p50, 2),
        "p95_ms": round(p95, 2),
        "by_category": cat_summary,
    }


def render_markdown(payload: dict[str, Any]) -> str:
    lines = [
        "# Benchmark Report — Turkish Legal Hybrid RAG & MCP Server",
        "",
        f"- **Corpus:** `{payload['corpus_size']}` public chunks (6 Turkish statutes + public court decisions)",
        f"- **Golden eval set:** `{payload['eval_size']}` cases (`75` grounded + `25` out-of-corpus refusal traps)",
        f"- **Embedding model:** `{payload['embed_model']}` (ONNX local)",
        f"- **Reranker model:** `{payload['rerank_model']}` (ONNX local)",
        f"- **Citation verifier accuracy:** `{payload['citation_verifier']['accuracy']*100:.1f}%` ({payload['citation_verifier']['correct']}/{payload['citation_verifier']['cases']})",
        "",
        "## 4-Way Retrieval Ablation",
        "",
        "| Mode | Recall@1 | Recall@5 | MRR@10 | NDCG@5 | Refusal Acc | False Refusal | p50 (ms) | p95 (ms) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for m in payload["modes"]:
        lines.append(
            f"| `{m['mode']}` | {m['recall_at_1']*100:.1f}% | {m['recall_at_5']*100:.1f}% | "
            f"{m['mrr_at_10']:.4f} | {m['ndcg_at_5']:.4f} | {m['refusal_accuracy']*100:.1f}% | "
            f"{m['false_refusal_rate']*100:.1f}% | {m['p50_ms']:.1f} | {m['p95_ms']:.1f} |"
        )
    lines.extend(["", "## Per-Category Breakdown (`hybrid_rrf_rerank`)", ""])
    best = next((m for m in payload["modes"] if m["mode"] == "hybrid_rrf_rerank"), None)
    if best:
        lines.append("| Category | N | Recall@5 / Refusal | MRR@10 |")
        lines.append("| :--- | :---: | :---: | :---: |")
        for cat, st in best["by_category"].items():
            if "refusal_rate" in st:
                lines.append(f"| `{cat}` | {st['n']} | Refusal: **{st['refusal_rate']*100:.1f}%** | — |")
            else:
                lines.append(f"| `{cat}` | {st['n']} | **{st['recall_5']*100:.1f}%** | {st['mrr_10']:.4f} |")
    lines.extend(["", f"## CI Gate Status: **{'PASS' if payload['ci_gate']['passed'] else 'FAIL'}**", ""])
    for check in payload["ci_gate"]["checks"]:
        mark = "PASS" if check["passed"] else "FAIL"
        lines.append(f"- [{mark}] {check['name']}: `{check['actual']}` (threshold: `{check['threshold']}`)")
    return "\n".join(lines) + "\n"


def check_ci_gate(modes: list[dict[str, Any]], cite_eval: dict[str, Any]) -> dict[str, Any]:
    by_mode = {m["mode"]: m for m in modes}
    naive = by_mode["bm25_naive"]
    vec = by_mode["vector_only"]
    hybrid_rr = by_mode["hybrid_rrf_rerank"]

    checks = [
        {
            "name": f"hybrid_rrf_rerank Recall@5 >= {MIN_RECALL_AT_5}",
            "actual": hybrid_rr["recall_at_5"],
            "threshold": f">= {MIN_RECALL_AT_5}",
            "passed": hybrid_rr["recall_at_5"] >= MIN_RECALL_AT_5,
        },
        {
            "name": f"hybrid_rrf_rerank MRR@10 >= {MIN_MRR_AT_10}",
            "actual": hybrid_rr["mrr_at_10"],
            "threshold": f">= {MIN_MRR_AT_10}",
            "passed": hybrid_rr["mrr_at_10"] >= MIN_MRR_AT_10,
        },
        {
            "name": "hybrid_rrf_rerank beats bm25_naive on MRR@10",
            "actual": round(hybrid_rr["mrr_at_10"] - naive["mrr_at_10"], 4),
            "threshold": "> 0",
            "passed": hybrid_rr["mrr_at_10"] > naive["mrr_at_10"],
        },
        {
            "name": "hybrid_rrf_rerank beats vector_only on MRR@10",
            "actual": round(hybrid_rr["mrr_at_10"] - vec["mrr_at_10"], 4),
            "threshold": "> 0",
            "passed": hybrid_rr["mrr_at_10"] > vec["mrr_at_10"],
        },
        {
            "name": "hybrid_rrf_rerank beats bm25_naive on Recall@5",
            "actual": round(hybrid_rr["recall_at_5"] - naive["recall_at_5"], 4),
            "threshold": "> 0",
            "passed": hybrid_rr["recall_at_5"] > naive["recall_at_5"],
        },
        {
            "name": "hybrid_rrf_rerank beats vector_only on Recall@5",
            "actual": round(hybrid_rr["recall_at_5"] - vec["recall_at_5"], 4),
            "threshold": "> 0",
            "passed": hybrid_rr["recall_at_5"] > vec["recall_at_5"],
        },
        {
            "name": "Refusal Accuracy >= 0.88",
            "actual": hybrid_rr["refusal_accuracy"],
            "threshold": ">= 0.88",
            "passed": hybrid_rr["refusal_accuracy"] >= 0.88,
        },
        {
            "name": "Citation Verifier Accuracy == 1.0",
            "actual": cite_eval["accuracy"],
            "threshold": "== 1.0",
            "passed": cite_eval["accuracy"] == 1.0,
        },
    ]
    return {"passed": all(c["passed"] for c in checks), "checks": checks}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--eval-path", type=Path, default=DEFAULT_EVAL_PATH)
    parser.add_argument("--ci-gate", action="store_true")
    args = parser.parse_args()

    retriever = HybridLegalRetriever(use_local_only=True)
    # Warm models before measuring latency
    retriever._embed_query("ısınma sorgusu")
    retriever._ensure_reranker().rerank("ısınma", ["TBK m.49 haksız fiil sorumluluğu."])

    cases = load_eval_cases(args.eval_path)
    modes = []
    for m in RETRIEVAL_MODES:
        print(f"[EVAL] Running mode: {m} ({len(cases)} cases)...", flush=True)
        res_m = evaluate_mode(retriever, cases, m)
        print(
            f"[EVAL]   -> R@1={res_m['recall_at_1']*100:.1f}% R@5={res_m['recall_at_5']*100:.1f}% "
            f"MRR@10={res_m['mrr_at_10']:.4f} Refusal={res_m['refusal_accuracy']*100:.1f}% "
            f"FalseRef={res_m['false_refusal_rate']*100:.1f}% p50={res_m['p50_ms']}ms p95={res_m['p95_ms']}ms",
            flush=True,
        )
        modes.append(res_m)
    cite_eval = eval_citation_verifier()
    ci_gate = check_ci_gate(modes, cite_eval)

    payload = {
        "corpus_size": len(retriever.chunks),
        "eval_size": len(cases),
        "embed_model": retriever.embed_model_name,
        "rerank_model": retriever.rerank_model_name,
        "citation_verifier": cite_eval,
        "modes": modes,
        "ci_gate": ci_gate,
    }

    RESULTS_JSON.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_JSON.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    md = render_markdown(payload)
    REPORT_MD.write_text(md, encoding="utf-8")
    print(md)

    if args.ci_gate and not ci_gate["passed"]:
        print("[CI GATE] FAILED", file=sys.stderr)
        sys.exit(1)
    if args.ci_gate:
        print("[CI GATE] PASSED")


if __name__ == "__main__":
    main()
