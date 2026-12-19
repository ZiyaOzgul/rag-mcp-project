#!/usr/bin/env node
import fs from "node:fs";
import path from "node:path";
import { McpServer } from "@modelcontextprotocol/sdk/server/mcp.js";
import { StdioServerTransport } from "@modelcontextprotocol/sdk/server/stdio.js";
import { z } from "zod";
import { formatCitationGuardSummary, sanitizeRetrievedChunksForRpc } from "./citation_guard.js";
import { PROJECT_ROOT, PythonRagBridge } from "./python_bridge.js";
import { SupabaseHybridAdapter } from "./supabase_adapter.js";
import type {
  AssembledContextResponse,
  CitationVerificationResult,
  SearchResponse,
} from "./types.js";

const bridge = new PythonRagBridge();
const supabaseAdapter = SupabaseHybridAdapter.fromEnv();

const sessionStats = {
  started_at: new Date().toISOString(),
  searches: 0,
  refusals: 0,
  citation_checks: 0,
  hallucinations_caught: 0,
  latencies_ms: [] as number[],
  backend: supabaseAdapter ? "supabase_pgvector_hybrid_rrf+local_rerank" : "local_onnx_bm25_hybrid_rrf_rerank",
};

function percentile(values: number[], p: number): number {
  if (values.length === 0) return 0;
  const sorted = [...values].sort((a, b) => a - b);
  const idx = Math.min(sorted.length - 1, Math.floor((p / 100) * sorted.length));
  return Number(sorted[idx].toFixed(2));
}

function readJsonIfExists(filePath: string): unknown {
  if (!fs.existsSync(filePath)) return null;
  return JSON.parse(fs.readFileSync(filePath, "utf-8"));
}

const server = new McpServer({
  name: "turkish-legal-hybrid-rag-mcp",
  version: "0.1.0",
});

// Tool 1: Hybrid retrieval with ablation mode selection and stage-level latency trace
server.tool(
  "search_legal_corpus",
  "Search the indexed public Turkish legal corpus (6 statutes + court decisions) using naive BM25, dense multilingual ONNX vector, hybrid RRF, or hybrid RRF + Cross-Encoder reranking. Returns canonical citations, confidence signals, trace_ms, and deterministic INSUFFICIENT_CONTEXT refusals.",
  {
    query: z.string().min(2).describe("Turkish or bilingual legal query"),
    mode: z
      .enum(["bm25_naive", "vector_only", "hybrid_rrf", "hybrid_rrf_rerank"])
      .default("hybrid_rrf_rerank")
      .describe("Retrieval pipeline stage to execute"),
    top_k: z.number().int().min(1).max(15).default(5).describe("Maximum chunks to return"),
    law_code: z
      .string()
      .optional()
      .describe("Optional filter: AY-2709, ISK-4857, TBK-6098, HMK-6100, TKHK-6502, TMK-4721, or DECISION"),
  },
  async ({ query, mode, top_k, law_code }) => {
    const res = await bridge.call<SearchResponse>("search", {
      query,
      mode,
      top_k,
      law_code: law_code ?? null,
    });

    sessionStats.searches += 1;
    if (res.insufficient_context) sessionStats.refusals += 1;
    sessionStats.latencies_ms.push(res.trace_ms.total_ms);

    return {
      content: [{ type: "text", text: JSON.stringify(res, null, 2) }],
    };
  }
);

// Tool 2: Deterministic citation verification against retrieved chunks
server.tool(
  "verify_legal_citations",
  "Deterministically verify every statutory article or court-decision citation claimed in an LLM answer against the actually retrieved chunks, flagging fabricated or unindexed citations.",
  {
    answer_text: z.string().min(1).describe("Generated answer text containing legal citations to verify"),
    retrieved_chunks: z
      .array(
        z.object({
          chunk_id: z.string().optional(),
          law_code: z.string().optional(),
          article_no: z.string().optional(),
          decision_id: z.string().optional(),
          citation: z.string(),
        })
      )
      .describe("Chunks returned by search_legal_corpus or assemble_grounded_context"),
  },
  async ({ answer_text, retrieved_chunks }) => {
    const res = await bridge.call<CitationVerificationResult>("verify_citations", {
      answer_text,
      retrieved_chunks: sanitizeRetrievedChunksForRpc(retrieved_chunks),
    });

    sessionStats.citation_checks += 1;
    sessionStats.hallucinations_caught += res.hallucinated_citations.length;

    return {
      content: [
        {
          type: "text",
          text: JSON.stringify(
            {
              ...res,
              summary: formatCitationGuardSummary(res),
            },
            null,
            2
          ),
        },
      ],
    };
  }
);

// Tool 3: Retrieval-generation isolation with token budget and INSUFFICIENT_CONTEXT guardrail
server.tool(
  "assemble_grounded_context",
  "Retrieve and pack token-budgeted legal evidence separated from generation. Returns structured INSUFFICIENT_CONTEXT when evidence is missing or out-of-corpus so the calling agent refuses rather than hallucinates.",
  {
    query: z.string().min(2).describe("User legal question"),
    max_tokens: z.number().int().min(200).max(4000).default(1200).describe("Conservative token budget"),
    mode: z
      .enum(["bm25_naive", "vector_only", "hybrid_rrf", "hybrid_rrf_rerank"])
      .default("hybrid_rrf_rerank"),
  },
  async ({ query, max_tokens, mode }) => {
    const res = await bridge.call<AssembledContextResponse>("assemble_context", {
      query,
      max_tokens,
      mode,
    });

    sessionStats.searches += 1;
    if (res.insufficient_context) sessionStats.refusals += 1;
    sessionStats.latencies_ms.push(res.trace_ms.total_ms);

    return {
      content: [{ type: "text", text: JSON.stringify(res, null, 2) }],
    };
  }
);

// Tool 4: Live session telemetry + latest automated benchmark results
server.tool(
  "get_retrieval_metrics",
  "Return live MCP session telemetry (request counts, refusal rate, p50/p95 latency) alongside the latest 100-case automated ablation benchmark results.",
  {},
  async () => {
    const latestBench = readJsonIfExists(path.join(PROJECT_ROOT, "benchmarks", "latest_results.json"));
    const payload = {
      session: {
        started_at: sessionStats.started_at,
        backend: sessionStats.backend,
        searches: sessionStats.searches,
        refusals: sessionStats.refusals,
        refusal_rate:
          sessionStats.searches > 0
            ? Number((sessionStats.refusals / sessionStats.searches).toFixed(4))
            : 0,
        citation_checks: sessionStats.citation_checks,
        hallucinations_caught: sessionStats.hallucinations_caught,
        p50_ms: percentile(sessionStats.latencies_ms, 50),
        p95_ms: percentile(sessionStats.latencies_ms, 95),
      },
      latest_benchmark: latestBench,
    };
    return {
      content: [{ type: "text", text: JSON.stringify(payload, null, 2) }],
    };
  }
);

// Resource: Latest markdown ablation benchmark report
server.resource(
  "latest-benchmark-report",
  "benchmark://latest",
  {
    description: "Latest 100-case 4-way retrieval ablation benchmark report (Markdown)",
    mimeType: "text/markdown",
  },
  async () => {
    const reportPath = path.join(PROJECT_ROOT, "benchmarks", "latest_report.md");
    const text = fs.existsSync(reportPath)
      ? fs.readFileSync(reportPath, "utf-8")
      : "# Benchmark report not generated yet.\nRun `python -m rag_engine.evaluate --ci-gate`.\n";
    return {
      contents: [{ uri: "benchmark://latest", mimeType: "text/markdown", text }],
    };
  }
);

async function main() {
  await bridge.ensureStarted();
  const transport = new StdioServerTransport();
  await server.connect(transport);
  process.stderr.write("[mcp-server] turkish-legal-hybrid-rag-mcp connected via stdio\n");
}

process.on("SIGINT", () => {
  bridge.dispose();
  process.exit(0);
});
process.on("SIGTERM", () => {
  bridge.dispose();
  process.exit(0);
});

main().catch((err) => {
  process.stderr.write(`[mcp-server] fatal: ${String(err)}\n`);
  bridge.dispose();
  process.exit(1);
});
