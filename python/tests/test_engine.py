"""Unit and integration tests for the Turkish Legal Hybrid RAG Engine."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from rag_engine.citations import verify_citations
from rag_engine.retriever import PROJECT_ROOT, HybridLegalRetriever
from rag_engine.turkish_norm import (
    detect_unindexed_law,
    extract_citations,
    tokenize_turkish,
    tr_fold,
)


def test_turkish_folding_preserves_dotted_and_dotless_i():
    assert tr_fold("İSTANBUL İŞ KANUNU") == "istanbul is kanunu"
    assert tr_fold("Haksız fiil zamanaşımı") == "haksiz fiil zamanasimi"


def test_canonical_citation_extraction():
    c1 = extract_citations("6098 sayılı Kanunun 49. maddesi ve İşK m.17 uyarınca")
    canons = {c["canonical"] for c in c1}
    assert "TBK m.49" in canons
    assert "İşK m.17" in canons

    c2 = extract_citations("Yargıtay kararı Karar #1000002600 kapsamında incelenmiştir.")
    assert any(c["canonical"] == "Karar #1000002600" for c in c2)


def test_turkish_morphology_tokenizer_emits_canonical_and_stems():
    toks_a = set(tokenize_turkish("TBK m.49 uyarınca haksız fiilden doğan tazminatın zamanaşımına uğraması"))
    toks_b = set(tokenize_turkish("6098 sayılı Kanun 49. madde tazminat zamanaşımı"))
    assert "cite_tbk-6098_m49" in toks_a
    assert "cite_tbk-6098_m49" in toks_b
    assert "zamanasim" in toks_a
    assert "zamanasim" in toks_b
    assert "tazminat" in toks_a
    assert "tazminat" in toks_b


def test_detect_unindexed_law():
    assert detect_unindexed_law("TCK m.141 hırsızlık suçu cezası nedir?") is not None
    assert detect_unindexed_law("What does GDPR Article 17 require?") is not None
    assert detect_unindexed_law("TBK m.49 haksız fiil nedir?") is None


def test_citation_verifier_catches_hallucinations():
    chunks = [
        {"chunk_id": "tbk-6098-m49", "law_code": "TBK-6098", "article_no": "49", "citation": "TBK m.49", "decision_id": ""},
        {"chunk_id": "isk-4857-m17", "law_code": "ISK-4857", "article_no": "17", "citation": "İşK m.17", "decision_id": ""},
    ]
    ok = verify_citations("TBK m.49 ve İşK m.17 kapsamında değerlendirilir.", chunks)
    assert ok["valid"] is True
    assert ok["coverage_ratio"] == 1.0
    assert ok["hallucinated_citations"] == []

    bad = verify_citations("TBK m.49 ve TBK m.999 ile TCK m.141 uygulanır.", chunks)
    assert bad["valid"] is False
    assert "TBK m.49" in bad["verified_citations"]
    assert "TBK m.999" in bad["hallucinated_citations"]
    assert "TCK m.141" in bad["hallucinated_citations"]


@pytest.fixture(scope="module")
def retriever() -> HybridLegalRetriever:
    return HybridLegalRetriever(use_local_only=True)


def test_all_four_retrieval_modes_return_traces(retriever: HybridLegalRetriever):
    for mode in ("bm25_naive", "vector_only", "hybrid_rrf", "hybrid_rrf_rerank"):
        res = retriever.search("TBK m.49 haksız fiil tazminat sorumluluğu", mode=mode, top_k=5)
        assert res["status"] == "OK"
        assert len(res["results"]) >= 1
        assert res["trace_ms"]["total_ms"] >= 0


def test_insufficient_context_refusal_on_out_of_corpus(retriever: HybridLegalRetriever):
    for q in (
        "TCK m.141 hırsızlık suçunun hapis cezası nedir?",
        "What are the patent eligibility requirements under 35 U.S.C. 101?",
        "TBK m.999 hükmüne göre tazminat hesaplaması",
    ):
        res = retriever.search(q, mode="hybrid_rrf_rerank", top_k=5)
        assert res["insufficient_context"] is True
        assert res["status"] == "INSUFFICIENT_CONTEXT"
        assert res["results"] == []


def test_assemble_context_isolates_budget_and_refusal(retriever: HybridLegalRetriever):
    ctx_ok = retriever.assemble_context("İş Kanunu madde 17 ihbar süresi", max_tokens=900)
    assert ctx_ok["status"] == "OK"
    assert ctx_ok["context_text"]
    assert len(ctx_ok["citations_available"]) >= 1

    ctx_bad = retriever.assemble_context("VUK m.359 vergi kaçakçılığı cezası", max_tokens=900)
    assert ctx_bad["status"] == "INSUFFICIENT_CONTEXT"
    assert ctx_bad["context_text"] == ""


def test_json_rpc_bridge_daemon_roundtrip():
    env = {"PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8", "PYTHONPATH": str(PROJECT_ROOT / "python")}
    # Inherit PATH and SystemRoot for Windows Python runtime
    import os

    full_env = {**os.environ, **env}
    requests = [
        {"id": 1, "method": "ping", "params": {}},
        {"id": 2, "method": "search", "params": {"query": "İşK m.17 süreli fesih", "mode": "hybrid_rrf", "top_k": 3}},
        {
            "id": 3,
            "method": "verify_citations",
            "params": {
                "answer_text": "İşK m.17 ve TBK m.999",
                "retrieved_chunks": [{"law_code": "ISK-4857", "article_no": "17", "citation": "İşK m.17"}],
            },
        },
    ]
    payload = "\n".join(json.dumps(r, ensure_ascii=False) for r in requests) + "\n"
    proc = subprocess.run(
        [sys.executable, "-m", "rag_engine.bridge_daemon"],
        cwd=str(PROJECT_ROOT),
        env=full_env,
        input=payload,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=60,
        check=True,
    )
    lines = [json.loads(ln) for ln in proc.stdout.strip().splitlines() if ln.strip()]
    assert len(lines) == 3
    assert lines[0]["ok"] is True and lines[0]["result"]["corpus_size"] >= 500
    assert lines[1]["ok"] is True and any(r["citation"] == "İşK m.17" for r in lines[1]["result"]["results"])
    assert lines[2]["ok"] is True and lines[2]["result"]["valid"] is False
    assert "TBK m.999" in lines[2]["result"]["hallucinated_citations"]
