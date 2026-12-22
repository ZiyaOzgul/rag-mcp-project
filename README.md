# rag-mcp-project

TypeScript MCP server (`@modelcontextprotocol/sdk` over `stdio`) backed by a persistent Python retrieval worker for public Turkish legislation and court decisions. Indexes `654` chunks from six Turkish statutes (`AY-2709`, `ISK-4857`, `TBK-6098`, `HMK-6100`, `TKHK-6502`, `TMK-4721`) and public Yargıtay decisions, runs locally with ONNX models, and includes a `100`-case retrieval/refusal benchmark enforced in GitHub Actions.

## Why hybrid search is needed on Turkish law

Running plain keyword search or plain dense embeddings alone fails on predictable Turkish legal query patterns:

- **Citation surface mismatch:** `"6098 sayılı Kanunun 117. maddesi"` and `"TBK m.117"` refer to the exact same article, but share zero surface tokens in naive BM25.
- **Agglutinative morphology & dotless `ı`:** Turkish suffixes change word endings (`zamanaşımına` vs `zamanaşımı`, `feshedilmesi` vs `fesih`), and standard `.lower()` breaks `İ` / `I` folding.
- **Neighboring article collisions in dense space:** A compact multilingual bi-encoder embeds `İşK m.17` (notice periods) and `İşK m.18` (valid termination grounds) close together, hurting top-1 accuracy without lexical and cross-encoder signals.
- **Out-of-corpus false positives:** Queries against unindexed laws (`TCK`, `VUK`, `TTK`, `KVKK`, `GDPR`, `35 U.S.C.`) still return nearest neighbors from a vector index unless blocked by an explicit refusal gate.

## Architecture and design choices

```text
MCP Client (Claude Code / Cursor / Vitest)
   |
   |  stdio (JSON-RPC; stdout reserved strictly for protocol frames)
   v
TypeScript MCP Server (src/server.ts)
   |
   |  persistent UTF-8 line-delimited JSON-RPC child process (PYTHONUTF8=1)
   v
Python RAG Worker (python/rag_engine/bridge_daemon.py)
   +-- Turkish BM25 + canonical citation channel (cite_tbk-6098_m49)
   +-- Dense ONNX bi-encoder (paraphrase-multilingual-MiniLM-L12-v2, 384d)
   +-- Reciprocal Rank Fusion (k=60)
   +-- Cross-Encoder reranker (BAAI/bge-reranker-v2-m3-int8, top-8 pool)
   +-- Refusal gate (INSUFFICIENT_CONTEXT) + deterministic citation checker
```

- **Persistent Python worker instead of per-call subprocesses:** Loading ONNX models takes a few seconds on CPU. Spawning `bridge_daemon.py` once from `src/python_bridge.ts` keeps the indexes and models resident in memory. Diagnostics go to `stderr` only so MCP `stdio` JSON-RPC frames are never corrupted.
- **Windows UTF-8 handling:** `src/python_bridge.ts` sets `PYTHONUTF8=1` and `PYTHONIOENCODING=utf-8`, and `bridge_daemon.py` reconfigures `stdin`/`stdout`/`stderr` to UTF-8 so Turkish characters (`İ`, `ı`, `ş`, `ğ`, `ü`, `ö`, `ç`) do not break across pipes.
- **Four explicit retrieval modes:**
  - `bm25_naive`: lowercase whitespace BM25 baseline (no Turkish folding, stemming, or citation canonicalization).
  - `vector_only`: L2-normalized cosine similarity on `paraphrase-multilingual-MiniLM-L12-v2`.
  - `hybrid_rrf`: Turkish-normalized BM25 + dense vector + canonical citation match boost fused with RRF (`1 / (60 + rank)`). Raw BM25 scores and cosine similarities sit on incompatible scales, so rank fusion avoids brittle score weighting.
  - `hybrid_rrf_rerank`: takes the top-8 candidates from `hybrid_rrf` (trimmed to 480 chars) and scores `(query, chunk)` pairs jointly with `BAAI/bge-reranker-v2-m3-int8`, then combines normalized RRF (`0.55`), reranker sigmoid probability (`0.45`), and exact-citation bonus (`+0.35`).
- **Two deterministic guardrails:**
  - `INSUFFICIENT_CONTEXT` gate (`retriever.py`): triggers immediately when a query references an unindexed law (`TCK`, `CMK`, `VUK`, `GVK`, `KDVK`, `KVKK`, `TTK`, `İİK`, `GDPR`, `CCPA`, `HIPAA`, `U.S.C.`) or a missing explicit article/decision ID (e.g., `TBK m.999`), or when `max_vector_sim < 0.42` and `max_rerank_prob < 0.25`. Explicit refusals skip Cross-Encoder inference.
  - Citation checker (`citations.py`): extracts statute and decision citations from generated text, checks them against retrieved chunks, and flags missing or unindexed citations as `hallucinated_citations`.

## Evaluation (100 cases)

Dataset: `data/eval/golden_100.jsonl` (`75` grounded queries across 4 categories + `25` out-of-corpus refusal traps), run against `654` public chunks (`AY-2709`: 90, `ISK-4857`: 90, `TBK-6098`: 95, `HMK-6100`: 90, `TKHK-6502`: 85, `TMK-4721`: 90, `DECISION`: 114). Full output lives in `benchmarks/latest_results.json` and `benchmarks/latest_report.md`.

### 4-way ablation

| Mode | Recall@1 | Recall@5 | MRR@10 | NDCG@5 | Refusal Acc | False Refusal | p50 (ms) | p95 (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `bm25_naive` | 48.0% | 77.3% | 0.6045 | 0.5992 | 84.0% | 0.0% | 0.7 | 0.9 |
| `vector_only` | 26.7% | 56.0% | 0.3854 | 0.3856 | 96.0% | 2.7% | 4.5 | 5.2 |
| `hybrid_rrf` | 62.7% | 82.7% | 0.7190 | 0.7242 | 88.0% | 0.0% | 5.8 | 7.2 |
| `hybrid_rrf_rerank` | 68.0% | 85.3% | 0.7531 | 0.7576 | 96.0% | 2.7% | 1343.0 | 1529.4 |

### Per-category breakdown (`hybrid_rrf_rerank`)

| Category | N | Recall@5 / Refusal | MRR@10 | False Refusals |
| :--- | :---: | :---: | :---: | :---: |
| `exact_citation` | 20 | 100.0% | 1.0000 | 0 |
| `court_decision` | 15 | 100.0% | 0.8000 | 0 |
| `morphological_tr` | 20 | 90.0% | 0.7392 | 0 |
| `colloquial_paraphrase` | 20 | 55.0% | 0.4850 | 2 |
| `out_of_corpus_trap` | 25 | Refusal: 96.0% | — | — |

Citation verifier synthetic check (`eval_citation_verifier`): `100.0%` (`8/8`).

### Observations and known limitations

- **Uniform RRF slightly diluted `morphological_tr` before reranking:** On `morphological_tr`, `bm25_naive` reached `85.0%` Recall@5 (`0.7364` MRR@10) while `vector_only` scored `75.0%` (`0.5350` MRR@10). Merging them with equal RRF weights dropped `hybrid_rrf` to `80.0%` Recall@5 (`0.6931` MRR@10); adding the Cross-Encoder in `hybrid_rrf_rerank` recovered it to `90.0%` Recall@5 (`0.7392` MRR@10).
- **Everyday phrasing gap:** `colloquial_paraphrase` stays at `55.0%` Recall@5 (`0.4850` MRR@10, up from `0.2742` on `bm25_naive`), with `2` false refusals (`2.7%` of the 75 grounded queries). Informal Turkish citizen phrasing diverges from statutory language under a 384-dim multilingual bi-encoder and the current refusal floor (`tau_vector=0.42`, `tau_rerank_prob=0.25`). Next improvements to test on the same eval set: query rewriting/HyDE or a stronger Turkish bi-encoder.
- **CPU latency tradeoff:** `hybrid_rrf` runs at `5.8 ms` p50 (`7.2 ms` p95). Running the 568M-parameter INT8 Cross-Encoder over top-8 candidates on CPU raises latency to `1343.0 ms` p50 (`1529.4 ms` p95). Use `hybrid_rrf` for latency-sensitive retrieval and `hybrid_rrf_rerank` when top-1 precision and refusal accuracy matter more than sub-second response times.
- **Citation verifier sample size:** The automated citation check suite currently covers `8` deterministic test cases (valid, unindexed law, fabricated article, mixed). Expanding it with noisy LLM outputs is still to do.

## CI gate (`.github/workflows/eval-gate.yml`)

Every push/PR runs `pytest -q`, `python -m rag_engine.evaluate --ci-gate`, `npm run build`, and `npm test` (real MCP stdio client-server handshake). `--ci-gate` fails if:

- `hybrid_rrf_rerank` `Recall@5 < 0.84` or `MRR@10 < 0.74`. These floors sit about one question below the recorded results, because model scores differ slightly between CPUs and a single swapped near-tie moves MRR@10 by `0.0067` or more. The gate will therefore not catch a one-question regression.
- `hybrid_rrf_rerank` fails to beat both `bm25_naive` and `vector_only` on `MRR@10` and `Recall@5`
- `Refusal Accuracy < 0.88`
- Citation verifier accuracy `!= 1.0`

## MCP interface

Tools registered in `src/server.ts`:

- `search_legal_corpus`: runs any of the four retrieval modes with optional `law_code` filter (`AY-2709`, `ISK-4857`, `TBK-6098`, `HMK-6100`, `TKHK-6502`, `TMK-4721`, `DECISION`), returning chunks, signal breakdown, `trace_ms`, and refusal status.
- `verify_legal_citations`: checks citations present in `answer_text` against `retrieved_chunks`.
- `assemble_grounded_context`: packs context under a token budget (`max_tokens`) separated from generation, or returns `INSUFFICIENT_CONTEXT` with an empty `context_text`.
- `get_retrieval_metrics`: returns in-memory session counts/latency percentiles and `benchmarks/latest_results.json`.

Resource: `benchmark://latest` returns `benchmarks/latest_report.md`.

### Claude Code / Cursor config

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

## Local setup

No API keys are required for local indexing, tests, eval, or MCP usage.

```bash
# Python venv + ONNX model cache + embeddings
python -m venv .venv
.venv\Scripts\activate          # macOS/Linux: source .venv/bin/activate
pip install fastembed==0.10.0 onnxruntime==1.32.0 tokenizers==0.23.3 rank-bm25==0.2.2 numpy==2.5.5 pytest==9.2.0
python scripts/warm_models.py

# Unit tests + 100-case eval gate
set PYTHONPATH=python           # macOS/Linux: export PYTHONPATH=python
pytest -q
python -m rag_engine.evaluate --ci-gate

# TypeScript build + real MCP stdio tests
npm install
npm run build
npm test
```

## Optional Supabase pgvector migration

`supabase/migrations/0001_hybrid_rrf_pgvector.sql` defines a `legal_chunks` table with a `vector(384)` HNSW cosine index, a generated Turkish `tsvector` GIN index, a public read RLS policy, and `match_legal_chunks_hybrid_rrf(...)` implementing RRF in SQL. `src/supabase_adapter.ts` activates when `SUPABASE_URL` and `SUPABASE_SERVICE_ROLE_KEY` are set (see `.env.example`).

## Data

`data/corpus/public_legal_chunks.jsonl` contains public Turkish statute articles and published court decisions only. No private client documents, matter records, or API keys are included.
