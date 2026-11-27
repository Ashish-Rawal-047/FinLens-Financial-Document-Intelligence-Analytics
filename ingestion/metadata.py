"""Metadata schemas for parsed financial documents, tables, and chunks."""

from datetime import datetime, timezone
from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field


class DocumentMetadata(BaseModel):
    """Metadata describing an ingested financial document."""

    document_id: str
    filename: str
    company_name: str = "Unknown"
    filing_type: str = "Financial Document"
    fiscal_year: Optional[str] = None
    reporting_periods: List[str] = Field(default_factory=list)
    total_pages: int = 1
    source_path: Optional[str] = None
    file_format: str = "unknown"
    ingested_at: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )


class TableCell(BaseModel):
    """Structured representation of a single cell inside a financial table."""

    row_idx: int
    col_idx: int
    row_label: str
    col_header: str
    raw_value: str
    numeric_value: Optional[float] = None
    unit: Optional[str] = None
    currency: Optional[str] = None
    reporting_period: Optional[str] = None
    is_percent: bool = False
    is_negative: bool = False
    footnote: Optional[str] = None


class FinancialTable(BaseModel):
    """Structured financial table preserving headers, units, periods, and cells."""

    table_id: str
    title: str = "Financial Table"
    section: str = "General"
    page_number: int = 1
    headers: List[str] = Field(default_factory=list)
    rows: List[List[str]] = Field(default_factory=list)
    cells: List[TableCell] = Field(default_factory=list)
    unit: Optional[str] = None
    currency: Optional[str] = None
    reporting_periods: List[str] = Field(default_factory=list)
    footnotes: List[str] = Field(default_factory=list)
    structured_text: str = ""


class DocumentSection(BaseModel):
    """Logical section extracted from a financial filing or report."""

    section_id: str
    title: str
    level: int = 1
    page_start: int = 1
    page_end: int = 1
    text: str = ""
    tables: List[FinancialTable] = Field(default_factory=list)


class ParsedDocument(BaseModel):
    """Complete output of parsing a financial PDF, HTML, or text document."""

    metadata: DocumentMetadata
    sections: List[DocumentSection] = Field(default_factory=list)
    tables: List[FinancialTable] = Field(default_factory=list)
    raw_text: str = ""
    page_texts: Dict[int, str] = Field(default_factory=dict)


class Chunk(BaseModel):
    """Retrievable document chunk with full traceability metadata."""

    chunk_id: str
    evidence_id: str
    document_id: str
    company_name: str = "Unknown"
    filing_type: str = "Financial Document"
    fiscal_year: Optional[str] = None
    page_number: int = 1
    section: str = "General"
    table_id: Optional[str] = None
    table_title: Optional[str] = None
    chunk_type: Literal["text", "table", "mixed"] = "text"
    strategy: str = "metadata_aware"
    text: str
    raw_text: str
    unit: Optional[str] = None
    currency: Optional[str] = None
    reporting_periods: List[str] = Field(default_factory=list)
    source_location: str = ""
    metadata: Dict[str, Any] = Field(default_factory=dict)
