"""Shared pytest fixtures for FinLens unit and API tests."""

from pathlib import Path

import pytest
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.platypus import Paragraph, SimpleDocTemplate, Table, TableStyle
from reportlab.lib.styles import getSampleStyleSheet

from config.settings import Settings
from retrieval.embeddings import HashingTfidfEmbedder
from retrieval.index_manager import IndexManager
from retrieval.reranker import FinancialEvidenceReranker


@pytest.fixture()
def sample_html_file(tmp_path: Path) -> Path:
    html = """<!DOCTYPE html>
    <html><body>
    <h1>Acme Corp — Form 10-K (FY2024)</h1>
    <section data-page="1">
      <h2>ITEM 7. Management's Discussion and Analysis</h2>
      <p>Consolidated Statements of Operations (in millions, except per share amounts)</p>
      <table border="1">
        <tr><th>Metric</th><th>2024</th><th>2023</th></tr>
        <tr><td>Total net sales</td><td>$391,035</td><td>$383,285</td></tr>
        <tr><td>Operating income</td><td>$123,216</td><td>$114,301</td></tr>
        <tr><td>Net income</td><td>$93,736</td><td>$96,995</td></tr>
        <tr><td>Other expense</td><td>$(321)</td><td>$269</td></tr>
      </table>
    </section>
    <hr/>
    <section data-page="2">
      <h2>Segment Operating Performance</h2>
      <p>Net sales by reportable segment (in millions):</p>
      <table border="1">
        <tr><th>Segment</th><th>2024</th><th>2023</th></tr>
        <tr><td>Americas</td><td>$167,045</td><td>$162,560</td></tr>
        <tr><td>Europe</td><td>$101,328</td><td>$94,294</td></tr>
        <tr><td>Greater China</td><td>$66,952</td><td>$72,559</td></tr>
      </table>
    </section>
    </body></html>
    """
    p = tmp_path / "acme_10k_2024.html"
    p.write_text(html, encoding="utf-8")
    return p


@pytest.fixture()
def sample_pdf_file(tmp_path: Path) -> Path:
    pdf_path = tmp_path / "beta_10k_2024.pdf"
    styles = getSampleStyleSheet()
    story = [
        Paragraph("Beta Systems Inc. Form 10-K (FY2024)", styles["Title"]),
        Paragraph("Consolidated Statements of Operations (in millions)", styles["Heading2"]),
        Table(
            [
                ["Metric", "2024", "2023"],
                ["Total revenue", "$85,000", "$72,000"],
                ["Operating income", "$21,250", "$16,500"],
                ["Net income", "$17,400", "$13,100"],
            ],
            style=TableStyle([("GRID", (0, 0), (-1, -1), 0.5, colors.black)]),
        ),
    ]
    SimpleDocTemplate(str(pdf_path), pagesize=letter).build(story)
    return pdf_path


@pytest.fixture()
def isolated_settings(tmp_path: Path) -> Settings:
    s = Settings(
        data_dir=tmp_path / "data",
        raw_dir=tmp_path / "data" / "raw",
        processed_dir=tmp_path / "data" / "processed",
        evaluation_dir=tmp_path / "data" / "evaluation",
        reports_dir=tmp_path / "reports",
        artifacts_dir=tmp_path / "artifacts",
        experiments_dir=tmp_path / "experiments",
        llm_provider="local_fallback",
        embedding_backend="tfidf",
        reranker_backend="lexical",
        cache_enabled=True,
    )
    s.ensure_directories()
    return s


@pytest.fixture()
def indexed_manager(
    isolated_settings: Settings, sample_html_file: Path, sample_pdf_file: Path
) -> IndexManager:
    embedder = HashingTfidfEmbedder(dim=384)
    mgr = IndexManager(
        settings=isolated_settings,
        embedder=embedder,
        persist_dir=isolated_settings.processed_dir,
        auto_load=False,
    )
    mgr.ingest_file(sample_html_file, company_name="Acme Corp", filing_type="10-K", fiscal_year="2024")
    mgr.ingest_file(sample_pdf_file, company_name="Beta Systems Inc.", filing_type="10-K", fiscal_year="2024")
    return mgr


@pytest.fixture()
def lexical_reranker() -> FinancialEvidenceReranker:
    return FinancialEvidenceReranker()
