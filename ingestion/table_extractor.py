"""Table-aware extraction and structured normalization for financial tables."""

import re
from typing import Dict, List, Optional, Tuple

from ingestion.metadata import FinancialTable, TableCell

_CURRENCY_SYMBOLS = {
    "$": "USD",
    "US$": "USD",
    "USD": "USD",
    "€": "EUR",
    "EUR": "EUR",
    "£": "GBP",
    "GBP": "GBP",
    "¥": "JPY",
    "JPY": "JPY",
}

_UNIT_PATTERNS: List[Tuple[re.Pattern, str]] = [
    (re.compile(r"\b(?:in\s+)?trillions?\b", re.I), "trillion"),
    (re.compile(r"\b(?:in\s+)?billions?\b", re.I), "billion"),
    (re.compile(r"\b(?:in\s+)?millions?\b", re.I), "million"),
    (re.compile(r"\b(?:in\s+)?thousands?\b", re.I), "thousand"),
    (re.compile(r"\bper\s+share\b", re.I), "per_share"),
    (re.compile(r"\bbasis\s+points?\b|\bbps\b", re.I), "bps"),
]

_PERIOD_PATTERN = re.compile(
    r"\b(?:FY\s*20\d{2}|20\d{2}|19\d{2}|Q[1-4]\s*20\d{2}|"
    r"(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec)[a-z]*\.?\s+\d{1,2},?\s+20\d{2})\b",
    re.I,
)

_YEAR_PATTERN = re.compile(r"\b(20\d{2}|19\d{2})\b")
_FOOTNOTE_MARKER_RE = re.compile(r"(?:\((\d{1,2})\)|\[(\d{1,2})\]|\s+(\*{1,3}|†))$")
_NUMERIC_CELL_RE = re.compile(
    r"^\s*(?P<neg1>-|\()?\s*(?P<curr>US\$|\$|USD|EUR|€|GBP|£|JPY|¥)?\s*"
    r"(?P<neg1b>\()?\s*"
    r"(?P<num>\d{1,3}(?:,\d{3})*(?:\.\d+)?|\d+(?:\.\d+)?)\s*"
    r"(?P<scale>[TMBK]|trillion|billion|million|thousand)?\s*"
    r"(?P<neg2>\))?\s*(?P<pct>%|percent)?\s*(?P<neg2b>\))?\s*$",
    re.I,
)


def detect_unit_and_currency(text: str) -> Tuple[Optional[str], Optional[str]]:
    """Detect scale unit (million, billion, thousand) and currency from banner or text."""
    unit: Optional[str] = None
    currency: Optional[str] = None
    for pat, label in _UNIT_PATTERNS:
        if pat.search(text):
            unit = label
            break
    for sym, code in _CURRENCY_SYMBOLS.items():
        if sym in text:
            currency = code
            break
    return unit, currency


def extract_reporting_period(text: str) -> Optional[str]:
    """Extract normalized reporting period (e.g., '2024', 'Q4 2024', 'September 28, 2024')."""
    if not text:
        return None
    m = _PERIOD_PATTERN.search(text)
    if m:
        val = m.group(0).strip()
        fy = re.match(r"FY\s*(20\d{2})", val, re.I)
        if fy:
            return fy.group(1)
        yr = _YEAR_PATTERN.search(val)
        if yr and re.search(r"(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)", val, re.I):
            return f"{val} ({yr.group(1)})"
        return val
    return None


def parse_financial_cell_value(
    raw_value: str,
    default_unit: Optional[str] = None,
    default_currency: Optional[str] = None,
    row_label: str = "",
    col_header: str = "",
) -> Dict[str, object]:
    """Parse a financial table cell string into numeric value, unit, currency, and sign."""
    cleaned = (raw_value or "").strip()
    footnote: Optional[str] = None

    fn_match = _FOOTNOTE_MARKER_RE.search(cleaned)
    if fn_match and (
        not cleaned.endswith(")")
        or (fn_match.group(1) and len(cleaned) > len(fn_match.group(0)) + 1)
    ):
        if not re.match(r"^\s*\$?\s*\([\d,.]+\)%?\s*$", cleaned):
            footnote = fn_match.group(1) or fn_match.group(2) or fn_match.group(3)
            cleaned = cleaned[: fn_match.start()].strip()

    if cleaned in {"", "-", "—", "–", "N/A", "n/a", "nil", "Nil"}:
        return {
            "numeric_value": None,
            "unit": default_unit,
            "currency": default_currency,
            "is_percent": False,
            "is_negative": False,
            "footnote": footnote,
        }

    m = _NUMERIC_CELL_RE.match(cleaned)
    if not m:
        return {
            "numeric_value": None,
            "unit": default_unit,
            "currency": default_currency,
            "is_percent": False,
            "is_negative": False,
            "footnote": footnote,
        }

    num_str = m.group("num").replace(",", "")
    value = float(num_str)
    has_open_p = bool(m.group("neg1") == "(" or m.group("neg1b") == "(")
    has_close_p = bool(m.group("neg2") == ")" or m.group("neg2b") == ")")
    is_negative = bool(m.group("neg1") == "-" or (has_open_p and has_close_p))
    if is_negative:
        value = -abs(value)

    row_lower = row_label.lower()
    col_lower = col_header.lower()
    is_percent = bool(
        m.group("pct")
        or "% change" in col_lower
        or "percentage" in row_lower
        or "gross margin %" in row_lower
    )
    if col_lower.strip() == "change" and "%" in cleaned:
        is_percent = True

    curr_sym = m.group("curr")
    currency = _CURRENCY_SYMBOLS.get(curr_sym.upper() if curr_sym else "", default_currency)
    if curr_sym and curr_sym in _CURRENCY_SYMBOLS:
        currency = _CURRENCY_SYMBOLS[curr_sym]

    scale_map = {
        "t": "trillion",
        "trillion": "trillion",
        "b": "billion",
        "billion": "billion",
        "m": "million",
        "million": "million",
        "k": "thousand",
        "thousand": "thousand",
    }
    scale_raw = (m.group("scale") or "").lower()
    unit = scale_map.get(scale_raw, default_unit)

    if is_percent:
        unit = "percent"
        currency = None
    elif any(k in row_lower for k in ("per share", "eps", "earnings per", "dividend per")):
        unit = "per_share"
    elif "shares" in row_lower and ("thousand" in row_lower or "million" in row_lower):
        if "thousand" in row_lower:
            unit = "thousand_shares"
        elif "million" in row_lower:
            unit = "million_shares"
        currency = None

    return {
        "numeric_value": value,
        "unit": unit,
        "currency": currency,
        "is_percent": is_percent,
        "is_negative": is_negative,
        "footnote": footnote,
    }


def _clean_grid(raw_rows: List[List[Optional[str]]]) -> List[List[str]]:
    """Clean raw table rows, merge split '$'/'%' columns, and drop empty columns."""
    cleaned: List[List[str]] = []
    for row in raw_rows:
        cells = [re.sub(r"\s+", " ", (c or "")).strip() for c in row]
        if any(cells):
            cleaned.append(cells)
    if not cleaned:
        return []
    max_cols = max(len(r) for r in cleaned)
    padded = [r + [""] * (max_cols - len(r)) for r in cleaned]

    for r in padded:
        for c in range(max_cols - 1):
            if r[c] in {"$", "US$", "€", "£", "$("} and r[c + 1]:
                r[c] = f"{r[c]}{r[c + 1]}"
                r[c + 1] = ""
        for c in range(1, max_cols):
            if r[c] in {"%", ")%", "%)"} and r[c - 1]:
                r[c - 1] = f"{r[c - 1]}{r[c]}"
                r[c] = ""

    keep_cols = [c for c in range(max_cols) if any(r[c] for r in padded)]
    return [[r[c] for c in keep_cols] for r in padded]


def _split_headers_and_body(grid: List[List[str]]) -> Tuple[List[str], List[List[str]]]:
    """Identify header row(s) vs data rows, merging multi-row headers cleanly."""
    if not grid:
        return [], []
    if len(grid) == 1:
        return grid[0], []

    header_end = 1
    for idx in range(min(3, len(grid) - 1)):
        row = grid[idx]
        non_empty = [c for c in row if c]
        numeric_count = sum(
            1
            for c in non_empty[1:]
            if _NUMERIC_CELL_RE.match(c) and not _YEAR_PATTERN.fullmatch(c)
        )
        if idx == 0 or (
            numeric_count == 0
            and any(_PERIOD_PATTERN.search(c) or "change" in c.lower() for c in non_empty)
        ):
            header_end = idx + 1
        else:
            break

    num_cols = len(grid[0])
    merged_headers: List[str] = []
    for col in range(num_cols):
        parts = [grid[r][col] for r in range(header_end) if grid[r][col]]
        deduped: List[str] = []
        for p in parts:
            if not deduped or deduped[-1] != p:
                deduped.append(p)
        merged_headers.append(" ".join(deduped).strip())

    if merged_headers and not merged_headers[0]:
        merged_headers[0] = "Metric"
    for c in range(1, len(merged_headers)):
        if not merged_headers[c]:
            merged_headers[c] = f"Col_{c}"

    return merged_headers, grid[header_end:]


def _format_cell_display(
    raw_value: str,
    numeric_value: Optional[float],
    unit: Optional[str],
    currency: Optional[str],
    is_percent: bool,
) -> str:
    """Format a cell value cleanly with explicit unit & currency when numeric."""
    if numeric_value is None:
        return raw_value
    if is_percent:
        return raw_value if "%" in raw_value else f"{numeric_value}%"
    if unit == "per_share":
        base = raw_value if "$" in raw_value else f"${raw_value}"
        return base if "per share" in base.lower() else f"{base} per share"
    unit_suffix = f" {unit}" if unit else ""
    curr_prefix = "$" if currency == "USD" and "$" not in raw_value and "USD" not in raw_value else ""
    if unit and unit in raw_value.lower():
        return f"{curr_prefix}{raw_value}".strip()
    return f"{curr_prefix}{raw_value}{unit_suffix}".strip()


def build_financial_table(
    raw_rows: List[List[Optional[str]]],
    table_id: str,
    title: str = "Financial Table",
    section: str = "General",
    page_number: int = 1,
    context_text: str = "",
    footnotes: Optional[List[str]] = None,
) -> Optional[FinancialTable]:
    """Build a structured FinancialTable with cell-level normalization and structured text."""
    grid = _clean_grid(raw_rows)
    if len(grid) < 2 or len(grid[0]) < 2:
        return None

    banner_unit, banner_currency = detect_unit_and_currency(f"{title} {context_text}")
    if len(grid) > 2 and len([c for c in grid[0] if c]) == 1:
        row0_unit, row0_curr = detect_unit_and_currency(grid[0][0])
        if row0_unit or row0_curr:
            banner_unit = row0_unit or banner_unit
            banner_currency = row0_curr or banner_currency
            grid = grid[1:]

    headers, body = _split_headers_and_body(grid)
    if not body:
        return None

    header_text = " ".join(headers)
    hdr_unit, hdr_curr = detect_unit_and_currency(header_text)
    body_text = " ".join(r[c] for r in body for c in range(len(r)))
    table_unit = hdr_unit or banner_unit
    table_currency = hdr_curr or banner_currency or ("USD" if "$" in body_text else None)

    col_periods: List[Optional[str]] = [extract_reporting_period(h) for h in headers]
    all_periods: List[str] = []
    for p in col_periods[1:]:
        if p and p not in all_periods:
            all_periods.append(p)

    cells: List[TableCell] = []
    lines: List[str] = [
        f"[Table: {title} | Section: {section} | Page: {page_number}"
        + (f" | Unit: {table_unit}" if table_unit else "")
        + (f" | Currency: {table_currency}" if table_currency else "")
        + "]",
        "Columns: " + " | ".join(headers),
    ]

    extracted_footnotes: List[str] = list(footnotes or [])
    current_row_group = ""

    for r_idx, row in enumerate(body):
        row_label = row[0] if row else ""
        if not row_label and not any(row[1:]):
            continue
        if row_label.startswith("(") and len(row_label) > 4 and not any(row[1:]):
            extracted_footnotes.append(row_label)
            continue

        # Subheader row inside table (e.g., "Earnings per share:", "Shares used...")
        if row_label and not any(row[1:]):
            current_row_group = row_label.rstrip(":")
            lines.append(f"[{row_label}]")
            continue

        effective_label = row_label
        if row_label.lower() in {"basic", "diluted", "products", "services"} and current_row_group:
            effective_label = f"{current_row_group} - {row_label}"

        row_pairs: List[str] = []
        for c_idx in range(1, len(headers)):
            raw_val = row[c_idx] if c_idx < len(row) else ""
            if not raw_val:
                continue
            col_hdr = headers[c_idx]
            col_period = col_periods[c_idx]
            parsed = parse_financial_cell_value(
                raw_val,
                default_unit=table_unit,
                default_currency=table_currency,
                row_label=effective_label,
                col_header=col_hdr,
            )
            cell = TableCell(
                row_idx=r_idx,
                col_idx=c_idx,
                row_label=effective_label or f"Row_{r_idx}",
                col_header=col_hdr,
                raw_value=raw_val,
                numeric_value=parsed["numeric_value"],  # type: ignore[arg-type]
                unit=parsed["unit"],  # type: ignore[arg-type]
                currency=parsed["currency"],  # type: ignore[arg-type]
                reporting_period=col_period,
                is_percent=bool(parsed["is_percent"]),
                is_negative=bool(parsed["is_negative"]),
                footnote=parsed["footnote"],  # type: ignore[arg-type]
            )
            cells.append(cell)
            display_val = _format_cell_display(
                raw_val,
                cell.numeric_value,
                cell.unit,
                cell.currency,
                cell.is_percent,
            )
            row_pairs.append(f"{col_hdr}: {display_val}")

        if row_pairs:
            prefix = f"{row_label}: " if row_label else ""
            lines.append(prefix + " | ".join(row_pairs))
        elif row_label:
            lines.append(f"[{row_label}]")

    if extracted_footnotes:
        lines.append("Footnotes: " + " ; ".join(extracted_footnotes))

    return FinancialTable(
        table_id=table_id,
        title=title,
        section=section,
        page_number=page_number,
        headers=headers,
        rows=body,
        cells=cells,
        unit=table_unit,
        currency=table_currency,
        reporting_periods=all_periods,
        footnotes=extracted_footnotes,
        structured_text="\n".join(lines),
    )
