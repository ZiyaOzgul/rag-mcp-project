# Turkish Legal Hybrid RAG & MCP Server (`rag-mcp-project`)

Production-style **TypeScript + Python** Applied AI portfolio project showcasing:
1. **4-Stage Hybrid Retrieval Engine** (Naive BM25 vs. Dense Multilingual ONNX Vector vs. Turkish-Normalized Hybrid RRF vs. Hybrid RRF + INT8 Cross-Encoder Reranking) over **654 real public Turkish legal chunks** (Constitution, Labor, Obligations, Civil Procedure, Consumer Protection, Civil Code + public Yargıtay decisions).
2. **Official MCP Server (`@modelcontextprotocol/sdk`)** over `stdio` communicating with a persistent UTF-8 Python JSON-RPC daemon — ready to plug into **Claude Code** and **Cursor**.
3. **Deterministic Guardrails:** Retrieval/generation isolation with token budgeting, canonical citation verification (catching fabricated/unindexed citations), and structured `INSUFFICIENT_CONTEXT` refusals.
4. **100-Case Automated CI Eval Gate (`.github/workflows/eval-gate.yml`):** Fails PRs automatically if retrieval quality, refusal accuracy, or citation verification regresses.
5. **Dual Backend Ready:** Runs **100% locally and offline** using ONNX models (`fastembed`), and ships a production **Supabase `pgvector` + Turkish `tsvector` GIN + SQL RRF RPC** migration (`supabase/migrations/0001_hybrid_rrf_pgvector.sql`).

---

## Architecture

```mermaid
flowchart LR
  Client["Claude Code / Cursor / Vitest MCP Client"] -->|"MCP stdio (JSON-RPC)"| TS["TypeScript MCP Server<br/>(src/server.ts)"]
  TS -->|"Persistent UTF-8 JSON-RPC"| PY["Python RAG Daemon<br/>(bridge_daemon.py)"]
  PY --> Lex["Turkish BM25 +<br/>Canonical Citation Channel"]
  PY --> Vec["Multilingual ONNX Embeddings<br/>(paraphrase-multilingual-MiniLM-L12-v2)"]
  Lex --> RRF["Reciprocal Rank Fusion<br/>(k=60)"]
  Vec --> RRF
  RRF --> CE["INT8 Cross-Encoder Reranker<br/>(BAAI/bge-reranker-v2-m3-int8)"]
  CE --> Gate{"Confidence & Out-of-Corpus<br/>Refusal Gate"}
  Gate -->|Grounded| Ctx["Token-Budgeted Context +<br/>Citation Verifier"]
  Gate -->|Ungrounded| Ref["INSUFFICIENT_CONTEXT"]
  TS -.->|"Optional prod RPC"| SB["Supabase pgvector +<br/>Turkish FTS RRF SQL"]
```

---

## Measured Benchmark Results (100-Case Golden Eval)

- **Corpus:** `654` public chunks (`AY-2709`: 90, `ISK-4857`: 90, `TBK-6098`: 95, `HMK-6100`: 90, `TKHK-6502`: 85, `TMK-4721`: 90, `DECISION`: 114)
- **Eval set:** `100` verified cases (`75` grounded across 4 categories + `25` out-of-corpus refusal traps)
- **Embedding model:** `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` (384-dim ONNX local)
- **Reranker model:** `BAAI/bge-reranker-v2-m3-int8` (0.57 GB quantized ONNX local)
- **Citation verifier accuracy:** **`100.0%`** (8/8 deterministic grounded vs. hallucinated cases)

### 4-Way Retrieval Ablation

| Mode | Recall@1 | Recall@5 | MRR@10 | NDCG@5 | Refusal Acc | False Refusal | p50 (ms) | p95 (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `bm25_naive` | 48.0% | 77.3% | 0.6045 | 0.5992 | 84.0% | 0.0% | 0.7 | 0.9 |
| `vector_only` | 26.7% | 56.0% | 0.3854 | 0.3856 | 96.0% | 2.7% | 4.5 | 5.2 |
| `hybrid_rrf` | 62.7% | 82.7% | 0.7190 | 0.7242 | 88.0% | 0.0% | 5.8 | 7.2 |
| `hybrid_rrf_rerank` | **68.0%** | **85.3%** | **0.7531** | **0.7576** | **96.0%** | **2.7%** | 1343.0 | 1529.4 |

### Key Tradeoffs & Honest Failure Analysis (`hybrid_rrf_rerank`)

| Category | N | Recall@5 / Refusal | MRR@10 |
| :--- | :---: | :---: | :---: |
| `exact_citation` | 20 | **100.0%** | 1.0000 |
| `court_decision` | 15 | **100.0%** | 0.8000 |
| `morphological_tr` | 20 | **90.0%** | 0.7392 |
| `colloquial_paraphrase` | 20 | **55.0%** | 0.4850 |
| `out_of_corpus_trap` | 25 | Refusal: **96.0%** | — |

- Adding Turkish morphological stemming, canonical citation boosting, and RRF (`bm25_naive` -> `hybrid_rrf`) delivers **+14.7 pts Recall@1** and **+0.1145 MRR@10** at only **+5.1 ms p50** latency.
- Adding the INT8 multilingual Cross-Encoder (`hybrid_rrf` -> `hybrid_rrf_rerank`) further lifts **Recall@1 (+5.3 pts)**, **MRR@10 (+0.0341)**, and **Refusal Accuracy (88.0% -> 96.0%)** at a measured CPU latency cost (`1.34s p50 / 1.53s p95`).
- Remaining bottleneck: **`colloquial_paraphrase` (55.0% Recall@5)** due to the semantic gap between everyday citizen phrasing and statutory Turkish text when using a compact 384-dim multilingual bi-encoder — clear next step is testing a stronger Turkish dense encoder or HyDE/query-expansion stage.

---

## MCP Tools & Resources

| Type | Name | Description |
| :--- | :--- | :--- |
| Tool | `search_legal_corpus` | Search with `bm25_naive`, `vector_only`, `hybrid_rrf`, or `hybrid_rrf_rerank`, returning citations, confidence signals, and `trace_ms` |
| Tool | `verify_legal_citations` | Flag fabricated/unindexed statute or court-decision citations against retrieved chunks |
| Tool | `assemble_grounded_context` | Token-budgeted retrieval-generation isolation returning `INSUFFICIENT_CONTEXT` when ungrounded |
| Tool | `get_retrieval_metrics` | Live session latency/refusal telemetry + latest 100-case ablation summary |
| Resource | `benchmark://latest` | Latest Markdown benchmark report (`benchmarks/latest_report.md`) |

### Claude Code / Cursor MCP Configuration

```json
{
  "mcpServers": {
    "turkish-legal-hybrid-rag": {
      "command": "node",
      "args": ["D:/code/rag-mcp-project/dist/server.js"],
      "env": {
        "PYTHONUTF8": "1",
        "PYTHONIOENCODING": "utf-8"
      }
    }
  }
}
```

---

## Quick Start (Zero API Keys Required)

```bash
# 1. Python setup & one-time local ONNX model cache
python -m venv .venv
.venv\Scripts\activate          # macOS/Linux: source .venv/bin/activate
pip install fastembed rank-bm25 numpy pytest
python scripts/warm_models.py

# 2. Run Python unit tests & 100-case CI eval gate
set PYTHONPATH=python
pytest -q
python -m rag_engine.evaluate --ci-gate

# 3. Build TypeScript MCP server & run real stdio E2E tests
npm install
npm run build
npm test
```

## Optional Supabase `pgvector` Backend

Apply `supabase/migrations/0001_hybrid_rrf_pgvector.sql` to a Supabase project to enable the `legal_chunks` table (384-dim HNSW cosine index + generated Turkish `tsvector` GIN index + public read RLS policy) and the `match_legal_chunks_hybrid_rrf(...)` SQL RPC function. Set `SUPABASE_URL` and `SUPABASE_SERVICE_ROLE_KEY` in `.env` (see `.env.example`).

## Privacy & Data Provenance

The corpus (`data/corpus/public_legal_chunks.jsonl`) contains **exclusively public Turkish legislation** (`AY-2709`, `ISK-4857`, `TBK-6098`, `HMK-6100`, `TKHK-6502`, `TMK-4721`) and **publicly published court decisions**. Zero private client data, matter files, or API credentials are included.
