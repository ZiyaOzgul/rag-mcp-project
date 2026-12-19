# Benchmark Report — Turkish Legal Hybrid RAG & MCP Server

- **Corpus:** `654` public chunks (6 Turkish statutes + public court decisions)
- **Golden eval set:** `100` cases (`75` grounded + `25` out-of-corpus refusal traps)
- **Embedding model:** `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` (ONNX local)
- **Reranker model:** `BAAI/bge-reranker-v2-m3-int8` (ONNX local)
- **Citation verifier accuracy:** `100.0%` (8/8)

## 4-Way Retrieval Ablation

| Mode | Recall@1 | Recall@5 | MRR@10 | NDCG@5 | Refusal Acc | False Refusal | p50 (ms) | p95 (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `bm25_naive` | 48.0% | 77.3% | 0.6045 | 0.5992 | 84.0% | 0.0% | 0.7 | 0.9 |
| `vector_only` | 26.7% | 56.0% | 0.3854 | 0.3856 | 96.0% | 2.7% | 4.5 | 5.2 |
| `hybrid_rrf` | 62.7% | 82.7% | 0.7190 | 0.7242 | 88.0% | 0.0% | 5.8 | 7.2 |
| `hybrid_rrf_rerank` | 68.0% | 85.3% | 0.7531 | 0.7576 | 96.0% | 2.7% | 1343.0 | 1529.4 |

## Per-Category Breakdown (`hybrid_rrf_rerank`)

| Category | N | Recall@5 / Refusal | MRR@10 |
| :--- | :---: | :---: | :---: |
| `colloquial_paraphrase` | 20 | **55.0%** | 0.4850 |
| `court_decision` | 15 | **100.0%** | 0.8000 |
| `exact_citation` | 20 | **100.0%** | 1.0000 |
| `morphological_tr` | 20 | **90.0%** | 0.7392 |
| `out_of_corpus_trap` | 25 | Refusal: **96.0%** | — |

## CI Gate Status: **PASS**

- [PASS] hybrid_rrf_rerank Recall@5 >= 0.85: `0.8533` (threshold: `>= 0.85`)
- [PASS] hybrid_rrf_rerank MRR@10 >= 0.75: `0.7531` (threshold: `>= 0.75`)
- [PASS] hybrid_rrf_rerank beats bm25_naive on MRR@10: `0.1486` (threshold: `> 0`)
- [PASS] hybrid_rrf_rerank beats vector_only on MRR@10: `0.3677` (threshold: `> 0`)
- [PASS] hybrid_rrf_rerank beats bm25_naive on Recall@5: `0.08` (threshold: `> 0`)
- [PASS] hybrid_rrf_rerank beats vector_only on Recall@5: `0.2933` (threshold: `> 0`)
- [PASS] Refusal Accuracy >= 0.88: `0.96` (threshold: `>= 0.88`)
- [PASS] Citation Verifier Accuracy == 1.0: `1.0` (threshold: `== 1.0`)
