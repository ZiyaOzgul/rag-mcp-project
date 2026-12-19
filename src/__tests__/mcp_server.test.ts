import path from "node:path";
import { fileURLToPath } from "node:url";
import { Client } from "@modelcontextprotocol/sdk/client/index.js";
import { StdioClientTransport } from "@modelcontextprotocol/sdk/client/stdio.js";
import { afterAll, beforeAll, describe, expect, it } from "vitest";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const PROJECT_ROOT = path.resolve(__dirname, "..", "..");
const SERVER_ENTRY = path.join(PROJECT_ROOT, "dist", "server.js");

function parseToolJson<T>(res: { content?: Array<{ type: string; text?: string }> }): T {
  const first = res.content?.[0];
  if (!first || first.type !== "text" || typeof first.text !== "string") {
    throw new Error(`Unexpected MCP content payload: ${JSON.stringify(res)}`);
  }
  return JSON.parse(first.text) as T;
}

describe("Turkish Legal Hybrid RAG MCP Server (stdio E2E)", () => {
  let client: Client;
  let transport: StdioClientTransport;

  beforeAll(async () => {
    transport = new StdioClientTransport({
      command: process.execPath,
      args: [SERVER_ENTRY],
      cwd: PROJECT_ROOT,
      env: {
        ...process.env,
        PYTHONUTF8: "1",
        PYTHONIOENCODING: "utf-8",
      } as Record<string, string>,
    });

    client = new Client({ name: "vitest-mcp-client", version: "1.0.0" });
    await client.connect(transport);
  });

  afterAll(async () => {
    await client.close();
  });

  it("exposes all 4 MCP tools", async () => {
    const { tools } = await client.listTools();
    const names = tools.map((t) => t.name).sort();
    expect(names).toEqual([
      "assemble_grounded_context",
      "get_retrieval_metrics",
      "search_legal_corpus",
      "verify_legal_citations",
    ]);
  });

  it("retrieves ranked Turkish legal chunks with canonical citations and latency trace", async () => {
    const raw = await client.callTool({
      name: "search_legal_corpus",
      arguments: {
        query: "TBK m.49 haksız fiil sorumluluğu",
        mode: "hybrid_rrf_rerank",
        top_k: 5,
      },
    });
    const data = parseToolJson<{
      status: string;
      insufficient_context: boolean;
      results: Array<{ citation: string; chunk_id: string; score: number }>;
      trace_ms: { total_ms: number; lexical_ms: number; vector_ms: number; rerank_ms: number };
    }>(raw as never);

    expect(data.status).toBe("OK");
    expect(data.insufficient_context).toBe(false);
    expect(data.results.length).toBeGreaterThanOrEqual(1);
    expect(data.results[0].citation).toBe("TBK m.49");
    expect(data.trace_ms.total_ms).toBeGreaterThan(0);
  });

  it("verifies truthful citations and catches fabricated [TBK m.999] citations", async () => {
    const retrieved = [{ law_code: "TBK-6098", article_no: "49", citation: "TBK m.49" }];

    const validRes = await client.callTool({
      name: "verify_legal_citations",
      arguments: {
        answer_text: "Haksız fiil sorumluluğu [TBK m.49] kapsamında doğar.",
        retrieved_chunks: retrieved,
      },
    });
    const validData = parseToolJson<{ valid: boolean; verified_citations: string[]; hallucinated_citations: string[] }>(
      validRes as never
    );
    expect(validData.valid).toBe(true);
    expect(validData.verified_citations).toContain("TBK m.49");
    expect(validData.hallucinated_citations).toHaveLength(0);

    const badRes = await client.callTool({
      name: "verify_legal_citations",
      arguments: {
        answer_text: "Tazminat talebi [TBK m.999] uyarınca hesaplanır.",
        retrieved_chunks: retrieved,
      },
    });
    const badData = parseToolJson<{ valid: boolean; hallucinated_citations: string[] }>(badRes as never);
    expect(badData.valid).toBe(false);
    expect(badData.hallucinated_citations).toContain("TBK m.999");
  });

  it("returns structured INSUFFICIENT_CONTEXT for out-of-corpus questions", async () => {
    const raw = await client.callTool({
      name: "assemble_grounded_context",
      arguments: {
        query: "What is the prison sentence under TCK m.141 or US patent law 35 U.S.C. 101?",
        max_tokens: 1000,
      },
    });
    const data = parseToolJson<{ status: string; insufficient_context: boolean; context_text: string }>(raw as never);
    expect(data.status).toBe("INSUFFICIENT_CONTEXT");
    expect(data.insufficient_context).toBe(true);
    expect(data.context_text).toBe("");
  });

  it("reports session telemetry and benchmark data via get_retrieval_metrics", async () => {
    const raw = await client.callTool({
      name: "get_retrieval_metrics",
      arguments: {},
    });
    const data = parseToolJson<{
      session: { searches: number; refusals: number; citation_checks: number; hallucinations_caught: number };
      latest_benchmark: { corpus_size: number; eval_size: number } | null;
    }>(raw as never);

    expect(data.session.searches).toBeGreaterThanOrEqual(2);
    expect(data.session.refusals).toBeGreaterThanOrEqual(1);
    expect(data.session.citation_checks).toBeGreaterThanOrEqual(2);
    expect(data.session.hallucinations_caught).toBeGreaterThanOrEqual(1);
    expect(data.latest_benchmark).not.toBeNull();
    expect(data.latest_benchmark?.eval_size).toBe(100);
  });
});
