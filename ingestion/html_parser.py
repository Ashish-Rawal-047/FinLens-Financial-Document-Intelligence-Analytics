"""HTML and SEC EDGAR HTML parser for financial filings."""

import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from bs4 import BeautifulSoup, Tag

from config.logging_config import get_logger
from ingestion.metadata import DocumentMetadata, DocumentSection, FinancialTable, ParsedDocument
from ingestion.table_extractor import build_financial_table

logger = get_logger(__name__)

_SEC_SECTION_RE = re.compile(
    r"^(?:ITEM\s+\d+[A-Z]?\b.*|PART\s+[IVX]+\b.*|"
    r"Consolidated\s+Statements?\s+of\s+.*|"
    r"Consolidated\s+Balance\s+Sheets?.*|"
    r"Note\s+\d+\s*[-—:.].*|Segment\s+.*)$",
    re.I,
)


def _expand_html_table(table_tag: Tag) -> List[List[str]]:
    """Convert an HTML <table> into a 2D grid, expanding colspan and rowspan."""
    rows: List[List[str]] = []
    span_grid: Dict[Tuple[int, int], str] = {}

    tr_tags = table_tag.find_all("tr")
    for r_idx, tr in enumerate(tr_tags):
        row_cells: List[str] = []
        c_idx = 0
        for cell in tr.find_all(["th", "td"]):
            while (r_idx, c_idx) in span_grid:
                row_cells.append(span_grid.pop((r_idx, c_idx)))
                c_idx += 1

            text = re.sub(r"\s+", " ", cell.get_text(" ", strip=True)).strip()
            colspan = int(cell.get("colspan", 1) or 1)
            rowspan = int(cell.get("rowspan", 1) or 1)

            for dc in range(colspan):
                val = text if dc == 0 else ""
                row_cells.append(val)
                for dr in range(1, rowspan):
                    span_grid[(r_idx + dr, c_idx + dc)] = val
            c_idx += colspan

        while (r_idx, c_idx) in span_grid:
            row_cells.append(span_grid.pop((r_idx, c_idx)))
            c_idx += 1

        if any(row_cells):
            rows.append(row_cells)
    return rows


class HTMLParser:
    """Parses HTML-based financial filings (including SEC EDGAR 10-K/10-Q HTML)."""

    def parse(self, file_path: Path, metadata: DocumentMetadata) -> ParsedDocument:
        """Parse an HTML file into structured sections, tables, and page approximations."""
        html_content = file_path.read_text(encoding="utf-8", errors="replace")
        soup = BeautifulSoup(html_content, "lxml")

        for tag in soup(["script", "style", "noscript"]):
            tag.decompose()

        sections: List[DocumentSection] = []
        all_tables: List[FinancialTable] = []
        page_texts: Dict[int, str] = {}

        current_section = DocumentSection(
            section_id=f"{metadata.document_id}_sec_0",
            title="Document Overview",
            level=1,
            page_start=1,
            page_end=1,
            text="",
            tables=[],
        )
        section_counter = 1
        table_counter = 0
        current_page = 1
        last_caption = current_section.title
        recent_context: List[str] = []

        # Walk top-level semantic elements in document order without duplicating nested content
        processed_tables = set()
        body = soup.body or soup
        for elem in body.find_all(["h1", "h2", "h3", "h4", "p", "div", "table", "hr"]):
            # Skip divs that contain child blocks we will visit individually
            if elem.name == "div" and elem.find(["h1", "h2", "h3", "h4", "p", "table", "div"]):
                continue
            # Skip elements inside a table already being handled by table tag
            if elem.name != "table" and elem.find_parent("table") is not None:
                continue

            if elem.name == "hr" or (
                elem.get("style") and "page-break" in str(elem.get("style")).lower()
            ):
                current_page += 1
                continue

            # Explicit page marker attribute if present
            page_attr = elem.get("data-page")
            if page_attr and str(page_attr).isdigit():
                current_page = int(page_attr)

            if elem.name == "table":
                if id(elem) in processed_tables:
                    continue
                # Skip layout tables containing nested tables
                if elem.find("table") is not None:
                    continue
                processed_tables.add(id(elem))

                raw_rows = _expand_html_table(elem)
                caption_tag = elem.find("caption")
                tbl_title = (
                    caption_tag.get_text(" ", strip=True)
                    if caption_tag
                    else last_caption or current_section.title
                )
                table_counter += 1
                fin_table = build_financial_table(
                    raw_rows=raw_rows,
                    table_id=f"{metadata.document_id}_tbl_{table_counter}",
                    title=tbl_title,
                    section=current_section.title,
                    page_number=current_page,
                    context_text=" ".join(recent_context[-5:]),
                )
                if fin_table is not None:
                    all_tables.append(fin_table)
                    current_section.tables.append(fin_table)
                    current_section.page_end = max(current_section.page_end, current_page)
                    page_texts[current_page] = (
                        page_texts.get(current_page, "") + "\n" + fin_table.structured_text
                    ).strip()
                continue

            text = re.sub(r"\s+", " ", elem.get_text(" ", strip=True)).strip()
            if not text:
                continue

            is_heading = elem.name in ("h1", "h2", "h3", "h4") or bool(
                _SEC_SECTION_RE.match(text)
            )
            if is_heading and len(text) <= 150:
                if current_section.text or current_section.tables:
                    sections.append(current_section)
                level = int(elem.name[1]) if elem.name.startswith("h") and elem.name[1].isdigit() else 2
                last_caption = text
                current_section = DocumentSection(
                    section_id=f"{metadata.document_id}_sec_{section_counter}",
                    title=text,
                    level=level,
                    page_start=current_page,
                    page_end=current_page,
                    text="",
                    tables=[],
                )
                section_counter += 1
                recent_context.append(text)
                page_texts[current_page] = (page_texts.get(current_page, "") + "\n" + text).strip()
            else:
                current_section.text = (current_section.text + "\n" + text).strip()
                current_section.page_end = max(current_section.page_end, current_page)
                page_texts[current_page] = (page_texts.get(current_page, "") + "\n" + text).strip()
                recent_context.append(text)
                if len(text) < 110 and any(
                    kw in text.lower()
                    for kw in (
                        "statement",
                        "balance sheet",
                        "cash flow",
                        "segment",
                        "in millions",
                        "in billions",
                    )
                ):
                    last_caption = text

        if current_section.text or current_section.tables:
            sections.append(current_section)

        metadata.total_pages = max(page_texts.keys(), default=1)
        periods = list(metadata.reporting_periods)
        for tbl in all_tables:
            for p in tbl.reporting_periods:
                if p not in periods:
                    periods.append(p)
        metadata.reporting_periods = periods

        raw_text = "\n\n".join(
            f"[Page {p}]\n{txt}" for p, txt in sorted(page_texts.items())
        )
        logger.info(
            "Parsed HTML %s: %d pages, %d sections, %d tables",
            file_path.name,
            metadata.total_pages,
            len(sections),
            len(all_tables),
        )
        return ParsedDocument(
            metadata=metadata,
            sections=sections,
            tables=all_tables,
            raw_text=raw_text,
            page_texts=page_texts,
        )
