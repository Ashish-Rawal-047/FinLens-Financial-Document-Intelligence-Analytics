"""Financial document ingestion package."""

from ingestion.chunker import ChunkStrategy, FinancialChunker
from ingestion.html_parser import HTMLParser
from ingestion.metadata import (
    Chunk,
    DocumentMetadata,
    DocumentSection,
    FinancialTable,
    ParsedDocument,
    TableCell,
)
from ingestion.parser import DocumentParser
from ingestion.pdf_parser import PDFParser
from ingestion.table_extractor import build_financial_table, parse_financial_cell_value

__all__ = [
    "Chunk",
    "ChunkStrategy",
    "DocumentMetadata",
    "DocumentParser",
    "DocumentSection",
    "FinancialChunker",
    "FinancialTable",
    "HTMLParser",
    "PDFParser",
    "ParsedDocument",
    "TableCell",
    "build_financial_table",
    "parse_financial_cell_value",
]
