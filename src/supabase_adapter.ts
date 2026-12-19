import { createClient, type SupabaseClient } from "@supabase/supabase-js";
import type { RetrievedChunk } from "./types.js";

export interface SupabaseHybridConfig {
  url: string;
  serviceRoleKey: string;
}

export interface SupabaseHybridRow {
  chunk_id: string;
  source_type: "statute" | "decision";
  law_code: string;
  law_abbrev: string;
  article_no: string;
  decision_id: string;
  citation: string;
  title: string;
  content: string;
  vector_sim: number;
  fts_rank: number;
  rrf_score: number;
}

/**
 * Optional Supabase pgvector + Turkish FTS Hybrid RRF adapter.
 * Activated only when SUPABASE_URL and SUPABASE_SERVICE_ROLE_KEY are configured;
 * otherwise the MCP server uses the zero-dependency local ONNX + BM25 backend.
 */
export class SupabaseHybridAdapter {
  private client: SupabaseClient;

  constructor(config: SupabaseHybridConfig) {
    this.client = createClient(config.url, config.serviceRoleKey, {
      auth: { persistSession: false, autoRefreshToken: false },
    });
  }

  static fromEnv(): SupabaseHybridAdapter | null {
    const url = process.env.SUPABASE_URL?.trim();
    const key = process.env.SUPABASE_SERVICE_ROLE_KEY?.trim();
    if (!url || !key) return null;
    return new SupabaseHybridAdapter({ url, serviceRoleKey: key });
  }

  async hybridSearch(params: {
    queryText: string;
    queryEmbedding: number[];
    matchCount?: number;
    rrfK?: number;
    filterLawCode?: string | null;
  }): Promise<RetrievedChunk[]> {
    const { data, error } = await this.client.rpc("match_legal_chunks_hybrid_rrf", {
      query_text: params.queryText,
      query_embedding: params.queryEmbedding,
      match_count: params.matchCount ?? 5,
      rrf_k: params.rrfK ?? 60,
      filter_law_code: params.filterLawCode ?? null,
    });

    if (error) {
      throw new Error(`Supabase hybrid RRF RPC failed: ${error.message}`);
    }

    const rows = (data ?? []) as SupabaseHybridRow[];
    return rows.map((row, idx) => ({
      rank: idx + 1,
      chunk_id: row.chunk_id,
      source_type: row.source_type,
      law_code: row.law_code,
      law_abbrev: row.law_abbrev,
      article_no: row.article_no,
      decision_id: row.decision_id,
      citation: row.citation,
      title: row.title,
      text: row.content,
      score: Number(row.rrf_score.toFixed(5)),
      signals: {
        bm25: Number(row.fts_rank.toFixed(4)),
        vector_sim: Number(row.vector_sim.toFixed(4)),
        exact_citation: false,
        rerank_prob: null,
      },
    }));
  }
}
