"""Unified financial document parser dispatching PDF, HTML, and text files."""

import hashlib
import re
from pathlib import Path
from typing import Dict, List, Optional

from config.logging_config import get_logger
from ingestion.html_parser import HTMLParser
from ingestion.metadata import DocumentMetadata, DocumentSection, ParsedDocument
from ingestion.pdf_parser import PDFParser

logger = get_logger(__name__)

_FILING_PATTERNS = [
    (re.compile(r"\b10[-_\s]?K\b", re.I), "10-K"),
    (re.compile(r"\b10[-_\s]?Q\b", re.I), "10-Q"),
    (re.compile(r"\b8[-_\s]?K\b", re.I), "8-K"),
    (re.compile(r"\bannual\s+report\b", re.I), "Annual Report"),
    (re.compile(r"\bfinancial\s+statements?\b", re.I), "Financial Statement"),
]

_KNOWN_COMPANIES = [
    ("apple", "Apple Inc."),
    ("aapl", "Apple Inc."),
    ("microsoft", "Microsoft Corporation"),
    ("msft", "Microsoft Corporation"),
    ("nvidia", "NVIDIA Corporation"),
    ("nvda", "NVIDIA Corporation"),
    ("alphabet", "Alphabet Inc."),
    ("googl", "Alphabet Inc."),
    ("amazon", "Amazon.com, Inc."),
    ("amzn", "Amazon.com, Inc."),
    ("meta", "Meta Platforms, Inc."),
    ("tesla", "Tesla, Inc."),
]


def _generate_document_id(file_path: Path) -> str:
    """Create a deterministic short document ID from filename and file content hash."""
    h = hashlib.sha256()
    with file_path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    stem = re.sub(r"[^a-zA-Z0-9]+", "_", file_path.stem).strip("_").lower()[:32]
    return f"{stem}_{h.hexdigest()[:8]}"


def _infer_metadata(
    file_path: Path,
    document_id: str,
    company_name: Optional[str] = None,
    filing_type: Optional[str] = None,
    fiscal_year: Optional[str] = None,
    header_snippet: str = "",
) -> DocumentMetadata:
    """Infer company name, filing type, and fiscal year from filename and header text."""
    combined = f"{file_path.stem} {header_snippet[:2000]}"

    resolved_company = company_name
    if not resolved_company:
        lower = combined.lower()
        for key, canonical in _KNOWN_COMPANIES:
            if re.search(rf"\b{re.escape(key)}\b", lower):
                resolved_company = canonical
                break
    if not resolved_company:
        resolved_company = "Unknown"

    resolved_filing = filing_type
    if not resolved_filing:
        for pat, label in _FILING_PATTERNS:
            if pat.search(combined):
                resolved_filing = label
                break
    if not resolved_filing:
        resolved_filing = "Financial Document"

    resolved_fy = fiscal_year
    if not resolved_fy:
        fy_match = re.search(r"\b(?:FY|fiscal\s+year)\s*(20\d{2})\b", combined, re.I)
        if fy_match:
            resolved_fy = fy_match.group(1)
        else:
            yr_match = re.search(r"\b(202[0-9]|201[0-9])\b", file_path.stem)
            if yr_match:
                resolved_fy = yr_match.group(1)

    return DocumentMetadata(
        document_id=document_id,
        filename=file_path.name,
        company_name=resolved_company,
        filing_type=resolved_filing,
        fiscal_year=resolved_fy,
        source_path=str(file_path),
        file_format=file_path.suffix.lstrip(".").lower(),
    )


class DocumentParser:
    """Main entry point for parsing financial PDF, HTML, and text documents."""

    SUPPORTED_EXTENSIONS = {".pdf", ".html", ".htm", ".txt", ".md"}

    def __init__(self) -> None:
        self.pdf_parser = PDFParser()
        self.html_parser = HTMLParser()

    def parse(
        self,
        file_path: str | Path,
        document_id: Optional[str] = None,
        company_name: Optional[str] = None,
        filing_type: Optional[str] = None,
        fiscal_year: Optional[str] = None,
    ) -> ParsedDocument:
        """Parse a financial document and extract sections, tables, and metadata."""
        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"Document not found: {path}")

        ext = path.suffix.lower()
        if ext not in self.SUPPORTED_EXTENSIONS:
            raise ValueError(
                f"Unsupported file extension '{ext}'. Supported: {sorted(self.SUPPORTED_EXTENSIONS)}"
            )

        doc_id = document_id or _generate_document_id(path)
        header_snippet = ""
        if ext in {".html", ".htm", ".txt", ".md"}:
            header_snippet = path.read_text(encoding="utf-8", errors="replace")[:3000]

        metadata = _infer_metadata(
            path,
            document_id=doc_id,
            company_name=company_name,
            filing_type=filing_type,
            fiscal_year=fiscal_year,
            header_snippet=header_snippet,
        )

        if ext == ".pdf":
            parsed = self.pdf_parser.parse(path, metadata)
        elif ext in {".html", ".htm"}:
            parsed = self.html_parser.parse(path, metadata)
        else:
            parsed = self._parse_plain_text(path, metadata)

        # Refine metadata from parsed raw text if still unknown
        if parsed.metadata.company_name == "Unknown" and parsed.raw_text:
            refined = _infer_metadata(
                path,
                document_id=doc_id,
                company_name=company_name,
                filing_type=filing_type,
                fiscal_year=fiscal_year,
                header_snippet=parsed.raw_text[:3000],
            )
            parsed.metadata.company_name = refined.company_name
            if parsed.metadata.filing_type == "Financial Document":
                parsed.metadata.filing_type = refined.filing_type
            if not parsed.metadata.fiscal_year:
                parsed.metadata.fiscal_year = refined.fiscal_year

        return parsed

    def _parse_plain_text(
        self, file_path: Path, metadata: DocumentMetadata
    ) -> ParsedDocument:
        text = file_path.read_text(encoding="utf-8", errors="replace")
        pages = text.split("\f") if "\f" in text else [text]
        page_texts: Dict[int, str] = {i + 1: p.strip() for i, p in enumerate(pages) if p.strip()}
        sections: List[DocumentSection] = [
            DocumentSection(
                section_id=f"{metadata.document_id}_sec_0",
                title="Document Text",
                level=1,
                page_start=1,
                page_end=max(len(page_texts), 1),
                text=text.strip(),
                tables=[],
            )
        ]
        metadata.total_pages = max(len(page_texts), 1)
        return ParsedDocument(
            metadata=metadata,
            sections=sections,
            tables=[],
            raw_text=text,
            page_texts=page_texts,
        )
