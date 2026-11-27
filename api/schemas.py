"""Pydantic request and response schemas for the FinLens FastAPI service."""

from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field

from verification.abstention import Citation
from verification.claim_verifier import VerificationReport
from verification.confidence import ConfidenceBreakdown


class HealthResponse(BaseModel):
    status: str
    version: str
    indexed_documents: int
    total_chunks: int
    embedding_model: str
    reranker_model: str
    llm_provider: str
    llm_model: str


class DocumentSummary(BaseModel):
    document_id: str
    filename: str
    company_name: str
    filing_type: str
    fiscal_year: Optional[str] = None
    reporting_periods: List[str] = Field(default_factory=list)
    total_pages: int
    chunk_count: int
    table_count: int
    section_count: int
    chunk_strategy: str
    ingestion_latency_ms: float


class DocumentUploadResponse(BaseModel):
    message: str
    document: DocumentSummary


class DocumentDetailResponse(BaseModel):
    document: DocumentSummary
    sections: List[Dict[str, Any]] = Field(default_factory=list)
    tables: List[Dict[str, Any]] = Field(default_factory=list)


class RetrieveRequest(BaseModel):
    query: str = Field(..., min_length=2, max_length=1000)
    document_ids: Optional[List[str]] = None
    top_k: int = Field(default=10, ge=1, le=50)
    top_n: int = Field(default=5, ge=1, le=20)
    mode: Literal["hybrid", "dense", "bm25"] = "hybrid"
    rerank: bool = True


class RetrievedPassageSchema(BaseModel):
    evidence_id: str
    document_id: str
    company_name: str
    section: str
    page_number: int
    table_title: Optional[str] = None
    chunk_type: str
    score: float
    dense_score: Optional[float] = None
    bm25_score: Optional[float] = None
    rrf_score: Optional[float] = None
    rerank_score: Optional[float] = None
    text: str
    source_location: str


class RetrieveResponse(BaseModel):
    query: str
    mode: str
    reranked: bool
    reranker_model: str
    retrieval_latency_ms: float
    rerank_latency_ms: float
    passages: List[RetrievedPassageSchema]


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=2, max_length=1000)
    document_ids: Optional[List[str]] = None
    retrieval_mode: Literal["hybrid", "dense", "bm25"] = "hybrid"
    top_k: int = Field(default=15, ge=1, le=50)
    top_n: int = Field(default=5, ge=1, le=20)
    confidence_threshold: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    use_decomposition: bool = True


class LatencyBreakdown(BaseModel):
    retrieval_ms: float
    rerank_ms: float
    generation_ms: float
    verification_ms: float
    end_to_end_ms: float


class TokenUsage(BaseModel):
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    estimated_cost_usd: Optional[float] = None
    model: str
    provider: str


class QueryResponse(BaseModel):
    request_id: str
    status: Literal["answered", "abstained"]
    answer: Optional[str] = None
    reason: Optional[str] = None
    confidence: float
    confidence_breakdown: ConfidenceBreakdown
    verification_status: str
    verification_report: VerificationReport
    citations: List[Citation] = Field(default_factory=list)
    sub_queries: List[str] = Field(default_factory=list)
    used_decomposition: bool = False
    latency: LatencyBreakdown
    token_usage: TokenUsage
    cached: bool = False


class VerifyRequest(BaseModel):
    answer: str = Field(..., min_length=1)
    evidence_texts: Optional[List[str]] = None
    query: Optional[str] = None
    document_ids: Optional[List[str]] = None
    top_k: int = Field(default=8, ge=1, le=30)


class VerifyResponse(BaseModel):
    verification_report: VerificationReport
    evidence_count: int


class EvaluateRequest(BaseModel):
    mode: Literal["benchmark", "ablations"] = "benchmark"
    max_questions: Optional[int] = Field(default=None, ge=5, le=100)


class EvaluateResponse(BaseModel):
    mode: str
    results: Dict[str, Any]


class SystemMetricsResponse(BaseModel):
    total_queries: int
    answered_queries: int
    abstained_queries: int
    cache_hits: int
    total_tokens_consumed: int
    total_estimated_cost_usd: Optional[float] = None
    mean_end_to_end_latency_ms: float
    indexed_documents: int
    total_chunks: int

