"""Turkish morphological normalization, ASCII folding, and canonical legal citation parser."""

from __future__ import annotations

import re

# Canonical law code mapping from abbreviations, full names, and statute numbers
LAW_ALIASES: list[tuple[re.Pattern[str], str, str]] = [
    (re.compile(r"\b(?:anayasa|ay|2709\s*sayili\s*kanun|t\.?\s*c\.?\s*anayasasi)\b", re.I), "AY-2709", "AY"),
    (re.compile(r"\b(?:is\s*kanunu|isk|4857\s*sayili\s*kanun|4857)\b", re.I), "ISK-4857", "İşK"),
    (re.compile(r"\b(?:turk\s*borclar\s*kanunu|borclar\s*kanunu|tbk|6098\s*sayili\s*kanun|6098)\b", re.I), "TBK-6098", "TBK"),
    (re.compile(r"\b(?:hukuk\s*muhakemeleri\s*kanunu|hmk|6100\s*sayili\s*kanun|6100)\b", re.I), "HMK-6100", "HMK"),
    (re.compile(r"\b(?:tuketicinin\s*korunmasi\s*hakkinda\s*kanun|tuketici\s*kanunu|tkhk|6502\s*sayili\s*kanun|6502)\b", re.I), "TKHK-6502", "TKHK"),
    (re.compile(r"\b(?:turk\s*medeni\s*kanunu|medeni\s*kanun|tmk|4721\s*sayili\s*kanun|4721)\b", re.I), "TMK-4721", "TMK"),
]

# Out-of-corpus law codes explicitly demanded by a user query
UNINDEXED_LAW_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\b(?:tck|5237\s*sayili|turk\s*ceza\s*kanunu)\b", re.I), "TCK (5237 — Criminal Code not indexed)"),
    (re.compile(r"\b(?:cmk|5271\s*sayili|ceza\s*muhakemesi)\b", re.I), "CMK (5271 — Criminal Procedure not indexed)"),
    (re.compile(r"\b(?:vuk|213\s*sayili|vergi\s*usul\s*kanunu)\b", re.I), "VUK (213 — Tax Procedure not indexed)"),
    (re.compile(r"\b(?:gvk|193\s*sayili|gelir\s*vergisi)\b", re.I), "GVK (193 — Income Tax not indexed)"),
    (re.compile(r"\b(?:kdv\s*kanunu|3065\s*sayili)\b", re.I), "KDVK (3065 — VAT Law not indexed)"),
    (re.compile(r"\b(?:kvkk|6698\s*sayili)\b", re.I), "KVKK (6698 — Data Protection not indexed)"),
    (re.compile(r"\b(?:ttk|6102\s*sayili|turk\s*ticaret\s*kanunu)\b", re.I), "TTK (6102 — Commercial Code not indexed)"),
    (re.compile(r"\b(?:iik|2004\s*sayili|icra\s*ve?\s*iflas)\b", re.I), "İİK (2004 — Enforcement & Bankruptcy not indexed)"),
    (re.compile(r"\b(?:gdpr|ccpa|hipaa|u\.?s\.?c\.?|35\s*u\.?s\.?c)\b", re.I), "Foreign/EU/US statute not indexed"),
    (re.compile(r"\b(?:us\s*patent|sec\s*rule|sarbanes[- ]oxley|irs\s*code|california\s*civil)\b", re.I), "Foreign statute not indexed"),
]

# Common Turkish inflectional/derivational suffixes ordered longest-first
_TR_SUFFIXES: tuple[str, ...] = (
    "larindan", "lerinden", "larinin", "lerinin",
    "ilmasina", "ilmesine", "ulmasina", "ulmesine",
    "ilmis", "ilmis", "ulmus", "ulmus",
    "masina", "mesine", "masini", "mesini",
    "ilabilir", "ilebilir", "abilir", "ebilir",
    "dikten", "duktan", "tikten", "tuktan",
    "lardan", "lerden", "larina", "lerine",
    "larini", "lerini", "larda", "lerde",
    "indaki", "indeki", "undaki", "undeki",
    "sinda", "sinde", "sundan", "sunden",
    "nin", "nun", "dan", "den", "tan", "ten",
    "lar", "ler", "lik", "luk", "dik", "duk",
    "mis", "mus", "mak", "mek", "mas", "mes",
    "ina", "ine", "una", "une", "ini", "inu",
    "nda", "nde", "yla", "yle", "dir", "dur",
    "tir", "tur", "aci", "eci", "ici", "ucu",
    "ya", "ye", "yi", "yu", "na", "ne", "ni",
    "da", "de", "ta", "te", "in", "un", "si",
    "su", "la", "le", "li", "lu", "ca", "ce",
)

# Turkish stopwords (folded)
TR_STOPWORDS: frozenset[str] = frozenset({
    "ve", "veya", "ile", "icin", "gibi", "kadar", "olan", "olarak", "bir", "bu", "su", "o",
    "da", "de", "ta", "te", "mi", "mu", "ne", "nasil", "neden", "kim", "hangi", "kac", "gore",
    "ilgili", "hakkinda", "geregi", "madde", "maddesi", "sayili", "kanun", "kanunu", "kanununda",
    "ise", "ama", "ancak", "eger", "her", "tum", "daha", "cok", "az", "en", "hem", "ya", "ki",
})

_LAW_TOKEN_GROUP = (
    r"(?:TBK|TMK|HMK|TKHK|İSK|ISK|İşK|ISK|AY|Anayasa|Türk\s+Borçlar\s+Kanunu|"
    r"Borçlar\s+Kanunu|İş\s+Kanunu|Hukuk\s+Muhakemeleri\s+Kanunu|"
    r"Türk\s+Medeni\s+Kanunu|Medeni\s+Kanun|Tüketicinin\s+Korunması\s+Hakkında\s+Kanun|"
    r"Tüketici\s+Kanunu|6098\s+sayılı\s+Kanun|4857\s+sayılı\s+Kanun|"
    r"6100\s+sayılı\s+Kanun|4721\s+sayılı\s+Kanun|6502\s+sayılı\s+Kanun|2709\s+sayılı\s+Kanun)"
)

# Pattern 1: "TBK m.49", "TBK md. 49", "İşK madde 17", "Anayasa 36"
CITE_BEFORE_RE = re.compile(
    rf"(?<![A-Za-zÇĞİÖŞÜçğıöşü])({_LAW_TOKEN_GROUP})\s*(?:m\.?|md\.?|madde|mad\.)?\s*(\d{{1,4}})\b",
    re.IGNORECASE,
)

# Pattern 2: "6098 sayılı Kanunun 49. maddesi", "İş Kanunu'nun 17. maddesi"
CITE_ORDINAL_RE = re.compile(
    rf"(?<![A-Za-zÇĞİÖŞÜçğıöşü])({_LAW_TOKEN_GROUP})(?:['’]?(?:n?[ıiuü]n|un|ün|in|ın))?\s+(\d{{1,4}})\s*\.?\s*madde(?:si|sine|sinde|sinden|ye|yi)?\b",
    re.IGNORECASE,
)

# Pattern 3: "Karar #1000002600" or "Karar 1000002600"
DECISION_CITE_RE = re.compile(
    r"\b(?:karar|esas|yargıtay\s+kararı|yargitay\s+karari)\s*#?\s*(\d{7,12})\b",
    re.IGNORECASE,
)

# Standalone article number when no law is mentioned: "Madde 999" or "m.999"
STANDALONE_ARTICLE_RE = re.compile(
    r"\b(?:m\.?|md\.?|madde)\s*(\d{1,4})\b",
    re.IGNORECASE,
)


def tr_fold(text: str) -> str:
    """Fold Turkish characters safely to lowercase ASCII without losing İ/ı mapping."""
    s = (
        text.replace("İ", "i")
        .replace("I", "i")
        .replace("ı", "i")
        .replace("Ş", "s")
        .replace("ş", "s")
        .replace("Ğ", "g")
        .replace("ğ", "g")
        .replace("Ü", "u")
        .replace("ü", "u")
        .replace("Ö", "o")
        .replace("ö", "o")
        .replace("Ç", "c")
        .replace("ç", "c")
        .replace("â", "a")
        .replace("î", "i")
        .replace("û", "u")
    )
    return s.lower()


def resolve_law_code(raw_law: str) -> tuple[str, str] | None:
    folded = tr_fold(raw_law)
    folded = re.sub(r"\s+", " ", folded).strip()
    for pat, code, abbrev in LAW_ALIASES:
        if pat.search(folded):
            return code, abbrev
    return None


def detect_unindexed_law(text: str) -> str | None:
    folded = tr_fold(text)
    for pat, label in UNINDEXED_LAW_PATTERNS:
        if pat.search(folded):
            return label
    return None


def extract_citations(text: str) -> list[dict[str, str]]:
    """Extract canonical statute article and decision citations from Turkish text."""
    seen: set[str] = set()
    found: list[dict[str, str]] = []

    def add_statute(raw_law: str, art_no: str, span_text: str) -> None:
        resolved = resolve_law_code(raw_law)
        if not resolved:
            return
        code, abbrev = resolved
        canonical = f"{abbrev} m.{int(art_no)}"
        if canonical in seen:
            return
        seen.add(canonical)
        found.append({
            "kind": "statute",
            "law_code": code,
            "law_abbrev": abbrev,
            "article_no": str(int(art_no)),
            "decision_id": "",
            "canonical": canonical,
            "raw": span_text.strip(),
        })

    for m in CITE_ORDINAL_RE.finditer(text):
        add_statute(m.group(1), m.group(2), m.group(0))

    for m in CITE_BEFORE_RE.finditer(text):
        # Filter accidental matches like "6098 sayılı" where 6098 matched without m./madde
        raw_law = m.group(1)
        art_no = m.group(2)
        if raw_law.strip() == art_no:
            continue
        # Ensure either a short abbreviation or explicit madde marker or plausible article number
        if int(art_no) in {2709, 4857, 6098, 6100, 6502, 4721} and not re.search(
            r"m\.|md\.|madde", m.group(0), re.I
        ):
            continue
        add_statute(raw_law, art_no, m.group(0))

    for m in DECISION_CITE_RE.finditer(text):
        dec_id = m.group(1)
        canonical = f"Karar #{dec_id}"
        if canonical not in seen:
            seen.add(canonical)
            found.append({
                "kind": "decision",
                "law_code": "DECISION",
                "law_abbrev": "Karar",
                "article_no": "",
                "decision_id": dec_id,
                "canonical": canonical,
                "raw": m.group(0).strip(),
            })

    return found


def stem_tr_token(token: str) -> str:
    """Lightweight suffix stripper tuned for Turkish legal morphology."""
    t = token
    # Handle common legal consonant softening / stems
    if t.startswith("feshed") or t.startswith("feshi"):
        return "fesih"
    if t.startswith("zamanasim"):
        return "zamanasim"
    if t.startswith("tuketici"):
        return "tuketici"
    if t.startswith("tazminat"):
        return "tazminat"
    if t.startswith("sozlesme"):
        return "sozlesme"
    if t.startswith("isci"):
        return "isci"
    if t.startswith("isveren"):
        return "isveren"
    if t.startswith("isyer"):
        return "isyeri"
    if t.startswith("kiraci"):
        return "kiraci"
    if t.startswith("kiralay"):
        return "kiralayan"
    if t.startswith("bosan"):
        return "bosanma"
    if t.startswith("velay"):
        return "velayet"
    if t.startswith("nafaka"):
        return "nafaka"
    if t.startswith("miras"):
        return "miras"
    if t.startswith("istina"):
        return "istinaf"
    if t.startswith("temyiz"):
        return "temyiz"
    if t.startswith("mahkem"):
        return "mahkeme"
    if t.startswith("daval"):
        return "davali"
    if t.startswith("davac"):
        return "davaci"
    if t.startswith("yetki"):
        return "yetki"
    if t.startswith("gorev"):
        return "gorev"
    if t.startswith("ayıpl") or t.startswith("ayipl"):
        return "ayip"
    if t.startswith("ihbar"):
        return "ihbar"
    if t.startswith("kidem"):
        return "kidem"
    if t.startswith("mesai"):
        return "mesai"
    if t.startswith("alacak"):
        return "alacak"
    if t.startswith("temerr"):
        return "temerrut"
    if t.startswith("muvaza"):
        return "muvazaa"
    if t.startswith("durusm"):
        return "durusma"

    for _ in range(2):
        matched = False
        for suf in _TR_SUFFIXES:
            if t.endswith(suf) and len(t) - len(suf) >= 4:
                t = t[: -len(suf)]
                matched = True
                break
        if not matched:
            break
    return t


def tokenize_naive(text: str) -> list[str]:
    """Naive baseline tokenizer: lowercase whitespace split without Turkish folding or stemming."""
    return [tok for tok in re.split(r"\s+", text.lower()) if tok]


def tokenize_turkish(text: str) -> list[str]:
    """Normalized Turkish tokenizer emitting exact folded tokens + morphological stems + canonical citation keys."""
    folded = tr_fold(text)
    raw_tokens = re.findall(r"[a-z0-9]+", folded)
    tokens: list[str] = []

    for tok in raw_tokens:
        if len(tok) < 2:
            continue
        if tok in TR_STOPWORDS:
            continue
        tokens.append(tok)
        stem = stem_tr_token(tok)
        if stem != tok and len(stem) >= 3:
            tokens.append(stem)

    # Inject canonical law:article keys so "6098 sayılı Kanun 49. madde" matches "TBK m.49"
    for cite in extract_citations(text):
        if cite["kind"] == "statute":
            tokens.append(f"cite_{cite['law_code'].lower()}_m{cite['article_no']}")
        elif cite["kind"] == "decision":
            tokens.append(f"cite_dec_{cite['decision_id']}")

    return tokens
