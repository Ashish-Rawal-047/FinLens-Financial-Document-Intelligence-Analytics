"""FastAPI endpoint integration tests using TestClient (no external LLM key required)."""

from pathlib import Path

from fastapi.testclient import TestClient

from api.dependencies import reset_service
from api.main import create_app


def test_api_end_to_end_workflow(isolated_settings, sample_html_file: Path):
    reset_service(isolated_settings)
    app = create_app()
    client = TestClient(app)

    # 1. Health
    h = client.get("/health")
    assert h.status_code == 200
    assert h.json()["status"] == "ok"

    # 2. Invalid upload rejected
    bad = client.post(
        "/documents/upload",
        files={"file": ("malware.exe", b"binary", "application/octet-stream")},
    )
    assert bad.status_code == 400

    # 3. Valid HTML document upload
    up = client.post(
        "/documents/upload",
        files={"file": ("acme_10k_2024.html", sample_html_file.read_bytes(), "text/html")},
        data={"company_name": "Acme Corp", "filing_type": "10-K", "fiscal_year": "2024"},
    )
    assert up.status_code == 201
    doc_id = up.json()["document"]["document_id"]

    # 4. List & Get Document Details
    lst = client.get("/documents")
    assert lst.status_code == 200
    assert any(d["document_id"] == doc_id for d in lst.json())

    det = client.get(f"/documents/{doc_id}")
    assert det.status_code == 200
    assert len(det.json()["tables"]) == 2

    # 5. Retrieve
    ret = client.post(
        "/retrieve",
        json={"query": "operating income 2024", "document_ids": [doc_id], "top_k": 5, "top_n": 3},
    )
    assert ret.status_code == 200
    assert len(ret.json()["passages"]) > 0

    # 6. Query (answered + verified)
    q1 = client.post(
        "/query",
        json={"question": "What was Acme's operating income in 2024?", "document_ids": [doc_id]},
    )
    assert q1.status_code == 200
    body1 = q1.json()
    assert body1["status"] == "answered"
    assert "123,216" in body1["answer"]
    assert body1["verification_status"] == "verified"

    # 7. Query cache hit
    q1_cached = client.post(
        "/query",
        json={"question": "What was Acme's operating income in 2024?", "document_ids": [doc_id]},
    )
    assert q1_cached.status_code == 200
    assert q1_cached.json()["cached"] is True

    # 8. Query unanswerable -> abstained
    q_abs = client.post(
        "/query",
        json={"question": "What was Acme's revenue in 2029?", "document_ids": [doc_id]},
    )
    assert q_abs.status_code == 200
    assert q_abs.json()["status"] == "abstained"

    # 9. Verify endpoint
    ver = client.post(
        "/verify",
        json={
            "answer": "Operating income in 2024 was $999,999 million.",
            "evidence_texts": ["Operating income: 2024: $123,216 million | 2023: $114,301 million"],
        },
    )
    assert ver.status_code == 200
    assert ver.json()["verification_report"]["overall_status"] == "CONTRADICTED"

    # 10. Metrics endpoint
    met = client.get("/metrics")
    assert met.status_code == 200
    assert met.json()["total_queries"] >= 3
