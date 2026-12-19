#!/usr/bin/env python3
"""Persistent UTF-8 line-delimited JSON-RPC bridge daemon for the TypeScript MCP Server."""

from __future__ import annotations

import json
import sys
import traceback
from typing import Any

# Enforce strict UTF-8 on Windows stdio so Turkish characters (İ, ı, ş, ğ, ü, ö, ç) never corrupt
if hasattr(sys.stdin, "reconfigure"):
    sys.stdin.reconfigure(encoding="utf-8")
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8")

from rag_engine.citations import verify_citations
from rag_engine.retriever import HybridLegalRetriever


def log(msg: str) -> None:
    sys.stderr.write(f"[rag-bridge] {msg}\n")
    sys.stderr.flush()


def main() -> None:
    retriever = HybridLegalRetriever(use_local_only=True)
    # Warm-up dense embedder silently to avoid first-call latency spikes on MCP tool requests
    try:
        retriever._ensure_embedder()
    except Exception as exc:
        log(f"embedder preload warning: {exc}")

    log(f"ready with {len(retriever.chunks)} chunks (embed={retriever.embed_model_name}, rerank={retriever.rerank_model_name})")

    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        req_id: Any = None
        try:
            req = json.loads(line)
            req_id = req.get("id")
            method = req.get("method")
            params = req.get("params") or {}

            if method == "ping":
                result = {
                    "ok": True,
                    "corpus_size": len(retriever.chunks),
                    "embed_model": retriever.embed_model_name,
                    "rerank_model": retriever.rerank_model_name,
                }
            elif method == "search":
                result = retriever.search(
                    query=str(params["query"]),
                    mode=str(params.get("mode", "hybrid_rrf_rerank")),
                    top_k=int(params.get("top_k", 5)),
                    law_code=params.get("law_code"),
                )
            elif method == "verify_citations":
                result = verify_citations(
                    answer_text=str(params["answer_text"]),
                    retrieved_chunks=list(params.get("retrieved_chunks", [])),
                )
            elif method == "assemble_context":
                result = retriever.assemble_context(
                    query=str(params["query"]),
                    max_tokens=int(params.get("max_tokens", 1200)),
                    mode=str(params.get("mode", "hybrid_rrf_rerank")),
                    top_k=int(params.get("top_k", 6)),
                )
            else:
                raise ValueError(f"Unknown RPC method: {method}")

            resp = {"id": req_id, "ok": True, "result": result}
        except Exception as exc:
            log(f"error handling {req_id}: {exc}\n{traceback.format_exc()}")
            resp = {"id": req_id, "ok": False, "error": str(exc)}

        sys.stdout.write(json.dumps(resp, ensure_ascii=False) + "\n")
        sys.stdout.flush()


if __name__ == "__main__":
    main()
