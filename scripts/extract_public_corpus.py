#!/usr/bin/env python3
"""
Extract a clean, strictly PUBLIC Turkish legal corpus from Law Agent's raw directory.

Privacy boundary:
- Reads ONLY the 6 public statute .utf8.txt files and up to 50 public court decision .md files.
- NEVER reads .env*, backups, matters, client documents, or private files.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path

RAW_DIR = Path(r"D:\code\Law Agent\lawyer_agent\data\raw")
DECISIONS_DIR = RAW_DIR / "decisions"
OUT_PATH = Path(__file__).resolve().parent.parent / "data" / "corpus" / "public_legal_chunks.jsonl"

STATUTES = [
    {
        "file": "anayasa-2709.utf8.txt",
        "law_code": "AY-2709",
        "law_abbrev": "AY",
        "law_name": "Türkiye Cumhuriyeti Anayasası (2709)",
        "target_count": 90,
        "must_include": ["1", "2", "10", "13", "17", "19", "20", "22", "24", "26", "35", "36", "38", "40", "48", "49", "56", "74", "125", "138", "148"],
    },
    {
        "file": "isk-4857.utf8.txt",
        "law_code": "ISK-4857",
        "law_abbrev": "İşK",
        "law_name": "İş Kanunu (4857)",
        "target_count": 90,
        "must_include": ["1", "2", "5", "8", "11", "13", "15", "17", "18", "19", "20", "21", "22", "24", "25", "26", "28", "32", "34", "41", "46", "47", "53", "59", "63", "68"],
    },
    {
        "file": "tbk-6098.utf8.txt",
        "law_code": "TBK-6098",
        "law_abbrev": "TBK",
        "law_name": "Türk Borçlar Kanunu (6098)",
        "target_count": 95,
        "must_include": ["1", "20", "27", "30", "36", "49", "50", "51", "56", "58", "66", "72", "74", "77", "112", "117", "120", "125", "146", "147", "179", "182", "219", "299", "301", "315", "344", "347", "350", "352", "420"],
    },
    {
        "file": "hmk-6100.utf8.txt",
        "law_code": "HMK-6100",
        "law_abbrev": "HMK",
        "law_name": "Hukuk Muhakemeleri Kanunu (6100)",
        "target_count": 90,
        "must_include": ["1", "2", "5", "6", "7", "16", "27", "36", "71", "90", "107", "109", "114", "119", "127", "141", "187", "190", "200", "266", "297", "316", "341", "361", "389"],
    },
    {
        "file": "tkhk-6502.utf8.txt",
        "law_code": "TKHK-6502",
        "law_abbrev": "TKHK",
        "law_name": "Tüketicinin Korunması Hakkında Kanun (6502)",
        "target_count": 85,
        "must_include": ["1", "3", "4", "5", "8", "9", "11", "12", "13", "15", "18", "31", "40", "48", "50", "52", "56", "58", "66", "68", "70", "73"],
    },
    {
        "file": "tmk-4721.utf8.txt",
        "law_code": "TMK-4721",
        "law_abbrev": "TMK",
        "law_name": "Türk Medeni Kanunu (4721)",
        "target_count": 90,
        "must_include": ["1", "2", "3", "6", "8", "10", "14", "19", "23", "24", "28", "124", "161", "166", "174", "175", "182", "185", "194", "336", "405", "495", "560", "683", "705", "706", "713", "985"],
    },
]

# Match article headers like:
# "MADDE 17-", "Madde 17 -", "MADDE 17 –", "MADDE 17\n", "Madde 17."
ARTICLE_RE = re.compile(
    r"(?m)^[ \t]*(?:MADDE|Madde)[ \t]+(\d{1,4})[ \t]*[-–—\.:\)]?[ \t]*(.*)$"
)


def clean_text(raw: str) -> str:
    txt = raw.replace("\r\n", "\n").replace("\r", "\n").replace("\u00a0", " ")
    # Remove footnote brackets or excessive blank lines
    txt = re.sub(r"[ \t]+", " ", txt)
    txt = re.sub(r"\n{3,}", "\n\n", txt)
    lines = [line.strip() for line in txt.split("\n")]
    return "\n".join(lines).strip()


def split_statute_articles(raw_text: str) -> list[dict]:
    matches = list(ARTICLE_RE.finditer(raw_text))
    articles: dict[str, dict] = {}
    for idx, m in enumerate(matches):
        art_no = m.group(1).strip()
        start = m.start()
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(raw_text)
        body = clean_text(raw_text[start:end])

        # Ignore cross-references or table-of-contents lines that are too short
        if len(body) < 120:
            continue

        # Truncate overly long multi-page articles cleanly at sentence/newline boundary
        if len(body) > 1550:
            cut = body.rfind("\n", 1000, 1550)
            if cut == -1:
                cut = body.rfind(".", 1000, 1550)
            if cut == -1:
                cut = 1550
            body = body[:cut + 1].strip()

        # Look slightly above for article title/heading (1-2 short lines)
        prev_slice = raw_text[max(0, start - 160):start].strip()
        prev_lines = [ln.strip() for ln in prev_slice.splitlines() if ln.strip()]
        heading = ""
        if prev_lines:
            cand = prev_lines[-1]
            if 3 <= len(cand) <= 95 and not re.search(r"MADDE|Madde|\.$", cand):
                heading = cand

        # Keep the longest/cleanest occurrence if duplicated (e.g., TOC + body)
        existing = articles.get(art_no)
        if existing is None or len(body) > len(existing["text"]):
            articles[art_no] = {
                "article_no": art_no,
                "heading": heading,
                "text": body,
            }

    return sorted(articles.values(), key=lambda x: int(x["article_no"]))


def stratified_pick(articles: list[dict], target: int, must_include: list[str]) -> list[dict]:
    by_no = {a["article_no"]: a for a in articles}
    chosen: list[dict] = []
    seen: set[str] = set()

    for no in must_include:
        if no in by_no and no not in seen:
            chosen.append(by_no[no])
            seen.add(no)

    remaining = [a for a in articles if a["article_no"] not in seen]
    need = max(0, target - len(chosen))
    if need > 0 and remaining:
        if len(remaining) <= need:
            chosen.extend(remaining)
        else:
            step = len(remaining) / need
            for i in range(need):
                chosen.append(remaining[int(i * step)])

    return sorted(chosen, key=lambda x: int(x["article_no"]))


def extract_statutes() -> list[dict]:
    out: list[dict] = []
    for cfg in STATUTES:
        path = RAW_DIR / cfg["file"]
        if not path.exists():
            print(f"[WARN] Missing statute file: {path}")
            continue
        raw = path.read_text(encoding="utf-8", errors="replace")
        articles = split_statute_articles(raw)
        picked = stratified_pick(articles, cfg["target_count"], cfg["must_include"])
        print(
            f"[STATUTE] {cfg['law_code']}: parsed={len(articles)} valid articles, picked={len(picked)}"
        )
        for a in picked:
            citation = f"{cfg['law_abbrev']} m.{a['article_no']}"
            title = (
                f"{cfg['law_name']} — Madde {a['article_no']}: {a['heading']}"
                if a["heading"]
                else f"{cfg['law_name']} — Madde {a['article_no']}"
            )
            out.append(
                {
                    "chunk_id": f"{cfg['law_code'].lower()}-m{a['article_no']}",
                    "source_type": "statute",
                    "law_code": cfg["law_code"],
                    "law_abbrev": cfg["law_abbrev"],
                    "article_no": a["article_no"],
                    "decision_id": "",
                    "citation": citation,
                    "title": title,
                    "text": a["text"],
                }
            )
    return out


def extract_decisions(max_files: int = 50, max_chunks: int = 120) -> list[dict]:
    if not DECISIONS_DIR.exists():
        print(f"[WARN] Missing decisions dir: {DECISIONS_DIR}")
        return []
    md_files = sorted(
        [p for p in DECISIONS_DIR.glob("*.md") if re.match(r"^\d+\.md$", p.name)]
    )
    # Stratified pick across sorted decision IDs for topic diversity
    if len(md_files) > max_files:
        step = len(md_files) / max_files
        selected_files = [md_files[int(i * step)] for i in range(max_files)]
    else:
        selected_files = md_files

    out: list[dict] = []
    for p in selected_files:
        if len(out) >= max_chunks:
            break
        dec_id = p.stem
        raw = p.read_text(encoding="utf-8", errors="replace")
        text = clean_text(raw)
        # Drop markdown frontmatter if present
        if text.startswith("---"):
            end_fm = text.find("---", 3)
            if end_fm != -1:
                text = text[end_fm + 3:].strip()
        if len(text) < 250:
            continue

        # Grab first line as informative header if available
        first_line = text.splitlines()[0].lstrip("#").strip()[:120]
        paragraphs = [para.strip() for para in re.split(r"\n{2,}", text) if len(para.strip()) >= 140]
        if not paragraphs:
            continue

        # Take up to 2–3 informative passages focusing on reasoning/holding ("karar", "gerekçe", "özet")
        taken = 0
        for idx, para in enumerate(paragraphs):
            if len(para) > 1500:
                cut = para.rfind(".", 900, 1500)
                para = para[: (cut + 1 if cut != -1 else 1500)].strip()
            if len(para) < 180:
                continue
            out.append(
                {
                    "chunk_id": f"karar-{dec_id}-p{idx + 1}",
                    "source_type": "decision",
                    "law_code": "DECISION",
                    "law_abbrev": "Karar",
                    "article_no": "",
                    "decision_id": dec_id,
                    "citation": f"Karar #{dec_id}",
                    "title": f"Yargı Kararı #{dec_id} — {first_line}" if first_line else f"Yargı Kararı #{dec_id}",
                    "text": para,
                }
            )
            taken += 1
            if taken >= 2 or len(out) >= max_chunks:
                break

    print(f"[DECISIONS] sampled_files={len(selected_files)}, emitted_chunks={len(out)}")
    return out


def main() -> None:
    statutes = extract_statutes()
    decisions = extract_decisions(max_files=60, max_chunks=120)
    all_chunks = statutes + decisions

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with OUT_PATH.open("w", encoding="utf-8") as fh:
        for row in all_chunks:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    counts = Counter(c["law_code"] for c in all_chunks)
    print(f"\nWrote {len(all_chunks)} chunks to {OUT_PATH}")
    print("Distribution:", dict(counts))


if __name__ == "__main__":
    main()
