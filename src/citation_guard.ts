import type { CitationVerificationResult, RetrievedChunk } from "./types.js";

/**
 * Lightweight TypeScript citation syntax pre-check + summary formatter.
 * Ground-truth canonical matching runs in Python (`rag_engine.citations.verify_citations`).
 */
export function formatCitationGuardSummary(result: CitationVerificationResult): string {
  if (result.total_citations === 0) {
    return "No explicit statute or court-decision citations detected in answer_text.";
  }
  if (result.valid) {
    return `ALL CITATIONS VERIFIED (${result.verified_citations.length}/${result.total_citations}): ${result.verified_citations.join(", ")}`;
  }
  return (
    `HALLUCINATED CITATIONS DETECTED (${result.hallucinated_citations.length}/${result.total_citations}): ` +
    `${result.hallucinated_citations.join(", ")}. Verified: ${result.verified_citations.join(", ") || "none"}.`
  );
}

export function sanitizeRetrievedChunksForRpc(chunks: Array<Partial<RetrievedChunk>>): Array<Record<string, string>> {
  return chunks.map((c) => ({
    chunk_id: String(c.chunk_id ?? ""),
    law_code: String(c.law_code ?? ""),
    article_no: String(c.article_no ?? ""),
    decision_id: String(c.decision_id ?? ""),
    citation: String(c.citation ?? ""),
  }));
}
