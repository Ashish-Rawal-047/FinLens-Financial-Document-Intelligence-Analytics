"""Health check route."""

from fastapi import APIRouter, Depends

from api.dependencies import FinLensService, get_service
from api.schemas import HealthResponse

router = APIRouter(tags=["Health"])


@router.get("/health", response_model=HealthResponse)
def health_check(svc: FinLensService = Depends(get_service)) -> HealthResponse:
    """Return service health, model backends, and index counts."""
    return HealthResponse(
        status="ok",
        version="1.0.0",
        indexed_documents=len(svc.index_manager.list_documents()),
        total_chunks=len(svc.index_manager.vector_store.chunks),
        embedding_model=svc.index_manager.embedder.model_name,
        reranker_model=svc.reranker.model_name,
        llm_provider=svc.llm_client.provider,
        llm_model=svc.llm_client.model,
    )

