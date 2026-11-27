"""Document upload, listing, inspection, and deletion routes."""

import re
from pathlib import Path
from typing import List, Optional

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile, status

from api.dependencies import FinLensService, get_service
from api.schemas import DocumentDetailResponse, DocumentSummary, DocumentUploadResponse
from ingestion.chunker import ChunkStrategy
from retrieval.index_manager import DocumentRecord

router = APIRouter(prefix="/documents", tags=["Documents"])

ALLOWED_EXTENSIONS = {".pdf", ".html", ".htm", ".txt", ".md"}


def _to_summary(rec: DocumentRecord) -> DocumentSummary:
    m = rec.metadata
    return DocumentSummary(
        document_id=m.document_id,
        filename=m.filename,
        company_name=m.company_name,
        filing_type=m.filing_type,
        fiscal_year=m.fiscal_year,
        reporting_periods=m.reporting_periods,
        total_pages=m.total_pages,
        chunk_count=rec.chunk_count,
        table_count=rec.table_count,
        section_count=rec.section_count,
        chunk_strategy=rec.chunk_strategy,
        ingestion_latency_ms=round(rec.ingestion_latency_ms, 2),
    )


@router.post(
    "/upload",
    response_model=DocumentUploadResponse,
    status_code=status.HTTP_201_CREATED,
)
async def upload_document(
    file: UploadFile = File(...),
    company_name: Optional[str] = Form(default=None),
    filing_type: Optional[str] = Form(default=None),
    fiscal_year: Optional[str] = Form(default=None),
    chunk_strategy: Optional[ChunkStrategy] = Form(default=None),
    svc: FinLensService = Depends(get_service),
) -> DocumentUploadResponse:
    """Validate, parse, chunk, and index an uploaded financial document."""
    if not file.filename:
        raise HTTPException(status_code=400, detail="Uploaded file must have a filename.")

    safe_name = Path(file.filename).name
    ext = Path(safe_name).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file extension '{ext}'. Allowed: {sorted(ALLOWED_EXTENSIONS)}",
        )

    content = await file.read()
    max_bytes = svc.settings.max_upload_size_mb * 1024 * 1024
    if len(content) == 0:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    if len(content) > max_bytes:
        raise HTTPException(
            status_code=413,
            detail=f"File exceeds maximum size limit of {svc.settings.max_upload_size_mb} MB.",
        )

    # Sanitize filename and store under data/raw/uploads
    clean_name = re.sub(r"[^a-zA-Z0-9._-]", "_", safe_name)
    upload_dir = svc.settings.raw_dir / "uploads"
    upload_dir.mkdir(parents=True, exist_ok=True)
    target_path = upload_dir / clean_name
    target_path.write_bytes(content)

    try:
        record = svc.index_manager.ingest_file(
            file_path=target_path,
            company_name=company_name,
            filing_type=filing_type,
            fiscal_year=fiscal_year,
            chunk_strategy=chunk_strategy,
        )
        svc.invalidate_cache()
    except Exception as exc:
        raise HTTPException(
            status_code=422, detail=f"Failed to parse or index document: {exc}"
        ) from exc

    return DocumentUploadResponse(
        message="Document ingested and indexed successfully.",
        document=_to_summary(record),
    )


@router.get("", response_model=List[DocumentSummary])
def list_documents(svc: FinLensService = Depends(get_service)) -> List[DocumentSummary]:
    """List all indexed financial documents."""
    return [_to_summary(rec) for rec in svc.index_manager.list_documents()]


@router.get("/{document_id}", response_model=DocumentDetailResponse)
def get_document_details(
    document_id: str, svc: FinLensService = Depends(get_service)
) -> DocumentDetailResponse:
    """Return metadata, extracted sections, and extracted tables for a document."""
    rec = svc.index_manager.get_document(document_id)
    if rec is None:
        raise HTTPException(status_code=404, detail=f"Document '{document_id}' not found.")

    parsed = svc.index_manager.get_parsed_document(document_id)
    sections = []
    tables = []
    if parsed:
        sections = [
            {
                "section_id": s.section_id,
                "title": s.title,
                "page_start": s.page_start,
                "page_end": s.page_end,
                "table_count": len(s.tables),
            }
            for s in parsed.sections
        ]
        tables = [
            {
                "table_id": t.table_id,
                "title": t.title,
                "section": t.section,
                "page_number": t.page_number,
                "unit": t.unit,
                "currency": t.currency,
                "reporting_periods": t.reporting_periods,
                "headers": t.headers,
                "structured_text": t.structured_text,
            }
            for t in parsed.tables
        ]

    return DocumentDetailResponse(
        document=_to_summary(rec),
        sections=sections,
        tables=tables,
    )


@router.delete("/{document_id}")
def delete_document(
    document_id: str, svc: FinLensService = Depends(get_service)
) -> dict:
    """Remove a document from the retrieval index."""
    removed = svc.index_manager.remove_document(document_id)
    if not removed:
        raise HTTPException(status_code=404, detail=f"Document '{document_id}' not found.")
    svc.invalidate_cache()
    return {"status": "deleted", "document_id": document_id}

