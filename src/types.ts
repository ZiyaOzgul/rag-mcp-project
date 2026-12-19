export type RetrievalMode =
  | "bm25_naive"
  | "vector_only"
  | "hybrid_rrf"
  | "hybrid_rrf_rerank";

export interface TraceMs {
  lexical_ms: number;
  vector_ms: number;
  rerank_ms: number;
  total_ms: number;
}

export interface SearchSignals {
  bm25: number;
  vector_sim: number | null;
  exact_citation: boolean;
  rerank_prob: number | null;
}

export interface RetrievedChunk {
  rank: number;
  chunk_id: string;
  source_type: "statute" | "decision";
  law_code: string;
  law_abbrev: string;
  article_no: string;
  decision_id: string;
  citation: string;
  title: string;
  text: string;
  score: number;
  signals: SearchSignals;
}

export interface SearchResponse {
  query: string;
  mode: RetrievalMode;
  status: "OK" | "INSUFFICIENT_CONTEXT";
  insufficient_context: boolean;
  refusal_reason: string | null;
  results: RetrievedChunk[];
  trace_ms: TraceMs;
  confidence: {
    max_vector_sim: number | null;
    max_bm25: number;
    exact_citation_hits: number;
    max_rerank_prob: number | null;
  };
}

export interface CitationVerificationResult {
  valid: boolean;
  total_citations: number;
  verified_citations: string[];
  hallucinated_citations: string[];
  coverage_ratio: number;
  details: {
    verified: Array<Record<string, string>>;
    hallucinated: Array<Record<string, string>>;
  };
}

export interface AssembledContextResponse {
  status: "OK" | "INSUFFICIENT_CONTEXT";
  insufficient_context: boolean;
  refusal_reason: string | null;
  context_text: string;
  citations_available: string[];
  used_chunks: Array<{
    chunk_id: string;
    citation: string;
    law_code: string;
    article_no: string;
    decision_id: string;
    score: number;
  }>;
  estimated_tokens: number;
  trace_ms: TraceMs;
  guardrail_instruction: string;
}
