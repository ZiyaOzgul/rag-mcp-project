"""Deterministic citation verification against retrieved legal corpus chunks."""

from __future__ import annotations

import re
from typing import Any

from rag_engine.turkish_norm import extract_citations, resolve_law_code, tr_fold

# Also catch bracketed or loosely formatted claims like "[TBK m.999]", "(İşK m. 999)", "Madde 999"
EXTRA_CLAIM_RE = re.compile(
    r"(?<![A-Za-zÇĞİÖŞÜçğıöşü])(TBK|TMK|HMK|TKHK|İSK|ISK|İşK|AY|TCK|CMK|VUK|TTK|İİK|IIK|KVKK)\s*(?:m\.?|md\.?|madde)\s*(\d{1,4})\b",
    re.IGNORECASE,
)


def verify_citations(answer_text: str, retrieved_chunks: list[dict[str, Any]]) -> dict[str, Any]:
    """Verify every statutory or court-decision citation mentioned in answer_text."""
    allowed_canon: set[str] = set()
    allowed_pairs: set[tuple[str, str]] = set()
    allowed_decisions: set[str] = set()

    for chunk in retrieved_chunks:
        cit = str(chunk.get("citation", "")).strip()
        if cit:
            allowed_canon.add(tr_fold(cit))
        law_code = str(chunk.get("law_code", "")).strip().upper()
        art_no = str(chunk.get("article_no", "")).strip()
        dec_id = str(chunk.get("decision_id", "")).strip()
        if law_code and art_no:
            allowed_pairs.add((law_code, str(int(art_no))))
        if dec_id:
            allowed_decisions.add(dec_id)

    extracted = extract_citations(answer_text)
    claimed_keys: set[str] = set()
    verified: list[dict[str, str]] = []
    hallucinated: list[dict[str, str]] = []

    for c in extracted:
        canonical = c["canonical"]
        if canonical in claimed_keys:
            continue
        claimed_keys.add(canonical)
        if c["kind"] == "statute":
            ok = (c["law_code"].upper(), c["article_no"]) in allowed_pairs or tr_fold(canonical) in allowed_canon
        else:
            ok = c["decision_id"] in allowed_decisions or tr_fold(canonical) in allowed_canon
        (verified if ok else hallucinated).append(c)

    # Catch unindexed law codes like TCK m.141 / VUK m.359 that extract_citations intentionally skips
    for m in EXTRA_CLAIM_RE.finditer(answer_text):
        raw_abbrev = m.group(1)
        art_no = str(int(m.group(2)))
        resolved = resolve_law_code(raw_abbrev)
        if resolved is None:
            canonical = f"{raw_abbrev.upper()} m.{art_no}"
            if canonical not in claimed_keys:
                claimed_keys.add(canonical)
                hallucinated.append({
                    "kind": "statute",
                    "law_code": f"UNINDEXED-{raw_abbrev.upper()}",
                    "law_abbrev": raw_abbrev.upper(),
                    "article_no": art_no,
                    "decision_id": "",
                    "canonical": canonical,
                    "raw": m.group(0).strip(),
                })

    total = len(verified) + len(hallucinated)
    coverage = 1.0 if total == 0 else round(len(verified) / total, 4)

    return {
        "valid": len(hallucinated) == 0,
        "total_citations": total,
        "verified_citations": [c["canonical"] for c in verified],
        "hallucinated_citations": [c["canonical"] for c in hallucinated],
        "coverage_ratio": coverage,
        "details": {
            "verified": verified,
            "hallucinated": hallucinated,
        },
    }
