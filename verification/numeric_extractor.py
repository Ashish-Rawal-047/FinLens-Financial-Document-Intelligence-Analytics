"""Financial numerical claim extraction from LLM answers and prose."""

import re
from typing import List, Optional, Set, Tuple

from pydantic import BaseModel, Field

_SCALE_PATTERN = r"(?:trillions?|billions?|millions?|thousands?|[TMBK](?=\b|\s|[.,;)\]]))"
_CURR_PREFIX = r"(?:US\$|\$|USD|EUR|€|GBP|£|JPY|¥)"
_CURR_SUFFIX = r"(?:USD|EUR|GBP|JPY)"

# Match financial quantities: optional sign/parens, optional currency, number, optional scale, optional %/x/bps
_QUANTITY_RE = re.compile(
    rf"(?P<open_paren>\()?"
    rf"(?P<sign>[-+])?\s*"
    rf"(?P<curr_pre>{_CURR_PREFIX})?\s*"
    rf"(?P<num>\d{{1,3}}(?:,\d{{3}})+(?:\.\d+)?|\d+(?:\.\d+)?)"
    rf"(?P<close_paren>\))?\s*"
    rf"(?P<scale>{_SCALE_PATTERN})?\s*"
    rf"(?P<curr_post>{_CURR_SUFFIX})?\s*"
    rf"(?P<suffix>%|percent|bps|basis\s+points|x\b|per\s+share)?",
    re.I,
)

_YEAR_RE = re.compile(r"\b(20\d{2}|19\d{2})\b")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9(\[])")

_METRIC_KEYWORDS = [
    "free cash flow",
    "operating cash flow",
    "cash flow from operations",
    "capital expenditures",
    "operating income",
    "operating margin",
    "gross profit",
    "gross margin",
    "net income",
    "net sales",
    "total revenue",
    "revenue",
    "sales",
    "diluted eps",
    "basic eps",
    "earnings per share",
    "ebitda",
    "total assets",
    "total liabilities",
    "long-term debt",
    "total debt",
    "cash and cash equivalents",
    "accounts receivable",
    "research and development",
    "cost of sales",
    "cost of revenue",
    "gross margin",
    "operating expenses",
]

_DERIVED_CUES = re.compile(
    r"\b(percentage\s+change|percent\s+change|changed\s+by|increased\s+by|"
    r"decreased\s+by|grew\s+by|declined\s+by|growth\s+of|increase\s+of|"
    r"decrease\s+of|difference\s+of|margin|ratio|change\s+of)\b",
    re.I,
)


class NumericClaim(BaseModel):
    """Single extracted numerical claim with unit, period, and metric context."""

    raw_text: str
    value: float
    unit: Optional[str] = None
    currency: Optional[str] = None
    is_percent: bool = False
    is_ratio: bool = False
    is_negative: bool = False
    metric_hint: str = ""
    reporting_period: Optional[str] = None
    is_calculated: bool = False
    sentence: str = ""
    char_span: Tuple[int, int] = (0, 0)


def _is_non_claim_number(text: str, start: int, end: int, match_str: str) -> bool:
    """Filter out reporting years, page numbers, Form 10-K, Item 7, Note 3, and dates."""
    before = text[max(0, start - 28) : start]
    after = text[end : min(len(text), end + 16)]

    # Inside [evidence_id] bracket citation like [doc_p1_c0002]
    open_b = text.rfind("[", max(0, start - 40), start)
    close_b = text.find("]", end, min(len(text), end + 40))
    if open_b != -1 and close_b != -1 and "]" not in text[open_b:start]:
        return True

    # Page / Item / Note / Section / Part / Step / Form references
    if re.search(
        r"(?:page|p\.|pp\.|item|note|section|part|step|form|table|q)\s*$",
        before,
        re.I,
    ):
        return True
    if re.match(r"^\s*-\s*[KQ]\b", after, re.I):  # e.g. 10-K, 10-Q
        return True

    # Bare 4-digit year (e.g., 2023, 2024) without currency, scale, or %
    stripped = match_str.strip()
    if re.fullmatch(r"(?:19|20)\d{2}", stripped):
        return True
    if re.search(r"\b(?:FY|fiscal\s+year|in|for|between|from|to|ended)\s*$", before, re.I) and re.match(
        r"^(?:19|20)\d{2}$", stripped
    ):
        return True

    # Date day numbers like "September 28, 2024" or "June 30, 2024"
    if re.search(
        r"\b(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec)[a-z]*\.?\s+$",
        before,
        re.I,
    ):
        return True

    return False


_SEGMENT_QUALIFIERS = [
    "productivity and business processes",
    "more personal computing",
    "compute & networking",
    "rest of asia pacific",
    "intelligent cloud",
    "greater china",
    "wearables, home and accessories",
    "americas",
    "europe",
    "japan",
    "graphics",
    "iphone",
    "ipad",
    "mac",
    "services",
    "products",
]


def _detect_metric_hint(sentence: str, local_before: str) -> str:
    """Identify the most likely financial metric (with segment/product qualifier) for a number."""
    combined_low = local_before.lower()
    sent_low = sentence.lower()
    qual = ""
    for sq in _SEGMENT_QUALIFIERS:
        if sq in combined_low or sq in sent_low:
            qual = sq
            break

    best = ""
    best_pos = -1
    for kw in _METRIC_KEYWORDS:
        pos = combined_low.rfind(kw)
        if pos != -1 and (pos > best_pos or (pos == best_pos and len(kw) > len(best))):
            best = kw
            best_pos = pos
    if not best:
        for kw in _METRIC_KEYWORDS:
            if kw in sent_low:
                best = kw
                break
    if qual and best and qual not in best:
        return f"{qual} {best}"
    return best or qual


def _detect_period_near_span(sentence: str, start_in_sent: int, end_in_sent: int) -> Optional[str]:
    """Find the closest reporting period (e.g. 2024) to a numerical match in its sentence."""
    # Check local window after ("in 2024") and before ("2024 revenue")
    after_win = sentence[end_in_sent : min(len(sentence), end_in_sent + 25)]
    m_after = _YEAR_RE.search(after_win)
    if m_after:
        return m_after.group(1)

    before_win = sentence[max(0, start_in_sent - 30) : start_in_sent]
    m_before = list(_YEAR_RE.finditer(before_win))
    if m_before:
        return m_before[-1].group(1)

    all_years = _YEAR_RE.findall(sentence)
    if len(set(all_years)) == 1:
        return all_years[0]
    if len(set(all_years)) >= 2 and _DERIVED_CUES.search(sentence):
        yrs = sorted(set(all_years))
        return f"{yrs[0]}-{yrs[-1]}"
    return None


def _normalize_currency_code(raw_curr: Optional[str]) -> Optional[str]:
    if not raw_curr:
        return None
    c = raw_curr.strip().upper()
    if c in {"$", "US$", "USD"}:
        return "USD"
    if c in {"€", "EUR"}:
        return "EUR"
    if c in {"£", "GBP"}:
        return "GBP"
    if c in {"¥", "JPY"}:
        return "JPY"
    return c


def _normalize_scale(raw_scale: Optional[str]) -> Optional[str]:
    if not raw_scale:
        return None
    s = raw_scale.strip().lower()
    mapping = {
        "t": "trillion",
        "trillion": "trillion",
        "trillions": "trillion",
        "b": "billion",
        "billion": "billion",
        "billions": "billion",
        "m": "million",
        "million": "million",
        "millions": "million",
        "k": "thousand",
        "thousand": "thousand",
        "thousands": "thousand",
    }
    return mapping.get(s, s)


class NumericClaimExtractor:
    """Extracts financial numerical claims while ignoring years, pages, and citations."""

    def extract(self, text: str) -> List[NumericClaim]:
        """Extract all financial numerical claims from generated answer text."""
        if not text or not text.strip():
            return []

        claims: List[NumericClaim] = []
        seen_spans: Set[Tuple[int, int]] = set()

        # Split into sentences keeping track of offsets
        offset = 0
        sentences = _SENTENCE_SPLIT_RE.split(text)
        for sent in sentences:
            sent_start = text.find(sent, offset)
            if sent_start == -1:
                sent_start = offset
            offset = sent_start + len(sent)

            for m in _QUANTITY_RE.finditer(sent):
                abs_start = sent_start + m.start()
                abs_end = sent_start + m.end()
                raw = m.group(0).strip()

                if _is_non_claim_number(text, abs_start, abs_end, raw):
                    continue

                # Avoid un-unitized standalone integers like "2 segments" unless currency/percent/scale/decimal
                has_curr = bool(m.group("curr_pre") or m.group("curr_post"))
                has_scale = bool(m.group("scale"))
                has_suffix = bool(m.group("suffix"))
                has_decimal_or_comma = "." in m.group("num") or "," in m.group("num")
                if not (has_curr or has_scale or has_suffix or has_decimal_or_comma):
                    continue

                if (abs_start, abs_end) in seen_spans:
                    continue
                seen_spans.add((abs_start, abs_end))

                num_val = float(m.group("num").replace(",", ""))
                is_neg = bool(
                    m.group("sign") == "-"
                    or (m.group("open_paren") and m.group("close_paren"))
                )
                if is_neg:
                    num_val = -abs(num_val)

                suffix = (m.group("suffix") or "").lower()
                is_pct = "%" in suffix or "percent" in suffix or "bps" in suffix or "basis" in suffix
                is_ratio = suffix == "x"
                currency = _normalize_currency_code(m.group("curr_pre") or m.group("curr_post"))
                scale = _normalize_scale(m.group("scale"))

                unit: Optional[str] = scale
                if "bps" in suffix or "basis" in suffix:
                    unit = "bps"
                elif is_pct:
                    unit = "percent"
                elif is_ratio:
                    unit = "ratio"
                elif "per share" in suffix or "per share" in sent.lower():
                    unit = "per_share"

                # Check trailing unit phrase e.g. "391,035 million" where regex didn't catch or "USD"
                after_win = sent[m.end() : min(len(sent), m.end() + 20)]
                if not unit:
                    u_after = re.match(r"^\s*(trillions?|billions?|millions?|thousands?)\b", after_win, re.I)
                    if u_after:
                        unit = _normalize_scale(u_after.group(1))
                if not currency and re.match(r"^\s*USD\b", after_win, re.I):
                    currency = "USD"

                local_before = sent[max(0, m.start() - 80) : m.start()]
                immediate_before = sent[max(0, m.start() - 30) : m.start()]
                # Only treat as calculated if derived cue is immediately before the number (not across "from/to/was")
                if re.search(r"(?:from|to|compared\s+with)\s*$", immediate_before, re.I):
                    is_calc = False
                else:
                    last_clause = re.split(r"[,;]", immediate_before)[-1]
                    is_calc = bool(_DERIVED_CUES.search(last_clause)) or (
                        is_pct and bool(_DERIVED_CUES.search(immediate_before))
                    )
                if m.group("open_paren") and not m.group("close_paren") and raw.startswith("("):
                    raw = raw[1:].strip()

                metric_hint = _detect_metric_hint(sent, local_before)
                period = _detect_period_near_span(sent, m.start(), m.end())

                claims.append(
                    NumericClaim(
                        raw_text=raw,
                        value=num_val,
                        unit=unit,
                        currency=currency,
                        is_percent=is_pct,
                        is_ratio=is_ratio,
                        is_negative=is_neg,
                        metric_hint=metric_hint,
                        reporting_period=period,
                        is_calculated=is_calc,
                        sentence=sent.strip(),
                        char_span=(abs_start, abs_end),
                    )
                )

        return claims
