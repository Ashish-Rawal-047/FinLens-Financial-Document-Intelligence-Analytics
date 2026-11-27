"""Tests for PDF/HTML parsing, table extraction, metadata, and chunking strategies."""

from pathlib import Path

from ingestion.chunker import FinancialChunker
from ingestion.parser import DocumentParser
from ingestion.table_extractor import build_financial_table, parse_financial_cell_value


def test_parse_financial_cell_value_negatives_and_units():
    pos = parse_financial_cell_value("$391,035", default_unit="million", default_currency="USD")
    assert pos["numeric_value"] == 391035.0
    assert pos["unit"] == "million"
    assert pos["currency"] == "USD"
    assert pos["is_negative"] is False

    neg = parse_financial_cell_value("$(1,234)", default_unit="million", default_currency="USD")
    assert neg["numeric_value"] == -1234.0
    assert neg["is_negative"] is True

    pct = parse_financial_cell_value("(4.5)%", default_unit="million", row_label="Change")
    assert pct["numeric_value"] == -4.5
    assert pct["is_percent"] is True
    assert pct["unit"] == "percent"


def test_html_parser_preserves_tables_pages_and_metadata(sample_html_file: Path):
    parser = DocumentParser()
    doc = parser.parse(sample_html_file, company_name="Acme Corp", filing_type="10-K", fiscal_year="2024")

    assert doc.metadata.company_name == "Acme Corp"
    assert doc.metadata.filing_type == "10-K"
    assert doc.metadata.fiscal_year == "2024"
    assert doc.metadata.total_pages >= 2
    assert len(doc.tables) == 2

    t1 = doc.tables[0]
    assert t1.unit == "million"
    assert t1.currency == "USD"
    assert "2024" in t1.reporting_periods and "2023" in t1.reporting_periods
    assert "Total net sales: 2024: $391,035 million | 2023: $383,285 million" in t1.structured_text
    assert any(c.numeric_value == -321.0 for c in t1.cells)


def test_pdf_parser_extracts_tables_and_pages(sample_pdf_file: Path):
    parser = DocumentParser()
    doc = parser.parse(sample_pdf_file, company_name="Beta Systems Inc.", filing_type="10-K", fiscal_year="2024")

    assert doc.metadata.total_pages >= 1
    assert len(doc.tables) >= 1
    tbl = doc.tables[0]
    assert any(c.numeric_value == 85000.0 for c in tbl.cells)
    assert any(c.numeric_value == 21250.0 for c in tbl.cells)


def test_all_chunking_strategies_and_table_header_preservation(sample_html_file: Path):
    parser = DocumentParser()
    doc = parser.parse(sample_html_file, company_name="Acme Corp", filing_type="10-K", fiscal_year="2024")

    for strategy in ("fixed", "recursive", "section_aware", "table_aware", "metadata_aware"):
        chunker = FinancialChunker(strategy=strategy, chunk_size=300, chunk_overlap=40, max_table_size=260)
        chunks = chunker.chunk_document(doc)
        assert len(chunks) > 0
        assert all(c.document_id == doc.metadata.document_id for c in chunks)
        assert all(c.evidence_id for c in chunks)

        if strategy in ("table_aware", "metadata_aware"):
            table_chunks = [c for c in chunks if c.chunk_type == "table"]
            assert len(table_chunks) >= 2
            # Every split table part must retain its header & Columns line
            for tc in table_chunks:
                assert "[Table:" in tc.raw_text
                assert "Columns:" in tc.raw_text
        if strategy == "metadata_aware":
            assert all("[Document:" in c.text and "Company: Acme Corp" in c.text for c in chunks)


def test_build_financial_table_rejects_empty():
    assert build_financial_table([], table_id="empty") is None
    assert build_financial_table([["OnlyOneRow"]], table_id="tiny") is None
