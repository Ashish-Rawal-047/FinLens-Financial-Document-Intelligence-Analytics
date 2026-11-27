"""PDF parsing for financial filings using pdfplumber and PyMuPDF."""

import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pdfplumber
import pymupdf

from config.logging_config import get_logger
from ingestion.metadata import DocumentMetadata, DocumentSection, FinancialTable, ParsedDocument
from ingestion.table_extractor import build_financial_table

logger = get_logger(__name__)

_SECTION_HEADING_RE = re.compile(
    r"^(?:"
    r"ITEM\s+\d+[A-Z]?\b.*|"
    r"PART\s+[IVX]+\b.*|"
    r"Note\s+\d+\s*[-—:.].*|"
    r"Consolidated\s+Statements?\s+of\s+.*|"
    r"Consolidated\s+Balance\s+Sheets?.*|"
    r"Management['’]s\s+Discussion\s+and\s+Analysis.*|"
    r"Segment\s+(?:Information|Results|Revenue).*|"
    r"Executive\s+Overview.*|"
    r"Liquidity\s+and\s+Capital\s+Resources.*"
    r")$",
    re.I,
)


def _detect_heading(line: str) -> Optional[Tuple[str, int]]:
    """Return (heading_title, level) if line looks like a financial filing heading."""
    cleaned = re.sub(r"\s+", " ", line).strip()
    if not cleaned or len(cleaned) > 130 or len(cleaned) < 4:
        return None
    if re.match(r"^PART\s+[IVX]+\b", cleaned, re.I):
        return cleaned, 1
    if re.match(r"^ITEM\s+\d+[A-Z]?\b", cleaned, re.I):
        return cleaned, 1
    if _SECTION_HEADING_RE.match(cleaned):
        return cleaned, 2
    return None


class PDFParser:
    """Extracts text, section hierarchy, page numbers, and tables from financial PDFs."""

    def parse(self, file_path: Path, metadata: DocumentMetadata) -> ParsedDocument:
        """Parse a PDF file into structured sections, tables, and page-level text."""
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

        pymupdf_doc = pymupdf.open(str(file_path))
        try:
            with pdfplumber.open(str(file_path)) as plumber_pdf:
                metadata.total_pages = len(plumber_pdf.pages)

                for page_idx, page in enumerate(plumber_pdf.pages, start=1):
                    # Extract tables with bounding boxes to avoid duplicating table text in prose
                    found_tables = page.find_tables(
                        table_settings={
                            "vertical_strategy": "text",
                            "horizontal_strategy": "text",
                            "intersection_tolerance": 5,
                        }
                    )
                    # Also try line-based extraction for bordered financial tables
                    line_tables = page.find_tables(
                        table_settings={
                            "vertical_strategy": "lines",
                            "horizontal_strategy": "lines",
                        }
                    )
                    chosen_tables = line_tables if line_tables else found_tables

                    table_bboxes = [t.bbox for t in chosen_tables]

                    def _not_in_tables(obj: dict) -> bool:
                        x0 = obj.get("x0", 0)
                        top = obj.get("top", 0)
                        for bx0, btop, bx1, bbot in table_bboxes:
                            if bx0 - 2 <= x0 <= bx1 + 2 and btop - 2 <= top <= bbot + 2:
                                return False
                        return True

                    prose_page = page.filter(_not_in_tables) if table_bboxes else page
                    prose_text = prose_page.extract_text() or ""
                    if not prose_text.strip() and page_idx - 1 < len(pymupdf_doc):
                        prose_text = pymupdf_doc[page_idx - 1].get_text("text") or ""

                    page_lines = [ln.strip() for ln in prose_text.splitlines() if ln.strip()]
                    page_texts[page_idx] = prose_text

                    last_heading_candidate = current_section.title
                    prose_buffer: List[str] = []

                    for ln in page_lines:
                        heading = _detect_heading(ln)
                        if heading:
                            if prose_buffer:
                                current_section.text = (
                                    current_section.text + "\n" + "\n".join(prose_buffer)
                                ).strip()
                                current_section.page_end = page_idx
                                prose_buffer.clear()
                            if current_section.text or current_section.tables:
                                sections.append(current_section)
                            title, level = heading
                            last_heading_candidate = title
                            current_section = DocumentSection(
                                section_id=f"{metadata.document_id}_sec_{section_counter}",
                                title=title,
                                level=level,
                                page_start=page_idx,
                                page_end=page_idx,
                                text="",
                                tables=[],
                            )
                            section_counter += 1
                        else:
                            prose_buffer.append(ln)
                            if len(ln) < 90 and any(
                                kw in ln.lower()
                                for kw in (
                                    "statement",
                                    "balance sheet",
                                    "cash flow",
                                    "segment",
                                    "revenue",
                                    "income",
                                    "schedule",
                                )
                            ):
                                last_heading_candidate = ln

                    if prose_buffer:
                        current_section.text = (
                            current_section.text + "\n" + "\n".join(prose_buffer)
                        ).strip()
                        current_section.page_end = page_idx

                    for tbl_obj in chosen_tables:
                        raw_rows = tbl_obj.extract()
                        if not raw_rows:
                            continue
                        table_counter += 1
                        tbl_id = f"{metadata.document_id}_tbl_{table_counter}"
                        tbl_title = last_heading_candidate or current_section.title
                        fin_table = build_financial_table(
                            raw_rows=raw_rows,
                            table_id=tbl_id,
                            title=tbl_title,
                            section=current_section.title,
                            page_number=page_idx,
                            context_text="\n".join(page_lines[:10]),
                        )
                        if fin_table is not None:
                            all_tables.append(fin_table)
                            current_section.tables.append(fin_table)
                            current_section.page_end = page_idx
        finally:
            pymupdf_doc.close()

        if current_section.text or current_section.tables:
            sections.append(current_section)

        # Collect reporting periods across tables
        periods: List[str] = list(metadata.reporting_periods)
        for tbl in all_tables:
            for p in tbl.reporting_periods:
                if p not in periods:
                    periods.append(p)
        metadata.reporting_periods = periods

        raw_text = "\n\n".join(
            f"[Page {p}]\n{txt}" for p, txt in sorted(page_texts.items())
        )
        logger.info(
            "Parsed PDF %s: %d pages, %d sections, %d tables",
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
