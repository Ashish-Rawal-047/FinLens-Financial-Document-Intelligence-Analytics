"""Query, retrieve, and numerical verification routes."""

from fastapi import APIRouter, Depends, HTTPException

from api.dependencies import FinLensService, get_service
from api.schemas import (
    LatencyBreakdown,
    QueryRequest,
    QueryResponse,
    RetrieveRequest,
    RetrieveResponse,
    RetrievedPassageSchema,
    TokenUsage,
    VerifyRequest,
    VerifyResponse,
)
from config.logging_config import request_id_var
from ingestion.metadata import Chunk
from retrieval.hybrid import RetrievedPassage

router = APIRouter(tags=["Query & Verification"])


def _validate_document_ids(
    svc: FinLensService, document_ids: list[str] | None
) -> None:
    if not document_ids:
        return
    missing = [d for d in document_ids if svc.index_manager.get_document(d) is None]
    if missing:
        raise HTTPException(
            status_code=404, detail=f"Unknown document_id(s): {missing}"
        )


@router.post("/retrieve", response_model=RetrieveResponse)
def retrieve_evidence(
    req: RetrieveRequest, svc: FinLensService = Depends(get_service)
) -> RetrieveResponse:
    """Retrieve and optionally rerank financial evidence passages."""
    _validate_document_ids(svc, req.document_ids)
    ret_res = svc.index_manager.retrieve(
        query=req.query,
        top_k=req.top_k,
        mode=req.mode,
        document_ids=req.document_ids,
    )

    passages = ret_res.passages
    rerank_ms = 0.0
    rerank_model = "none"
    if req.rerank and passages:
        rer_res = svc.reranker.rerank(req.query, passages, top_n=req.top_n)
        passages = rer_res.passages
        rerank_ms = rer_res.latency_ms
        rerank_model = rer_res.model_name
    else:
        passages = passages[: req.top_n]

    return RetrieveResponse(
        query=req.query,
        mode=req.mode,
        reranked=req.rerank,
        reranker_model=rerank_model,
        retrieval_latency_ms=round(ret_res.latency_ms, 2),
        rerank_latency_ms=round(rerank_ms, 2),
        passages=[
            RetrievedPassageSchema(
                evidence_id=p.chunk.evidence_id,
                document_id=p.chunk.document_id,
                company_name=p.chunk.company_name,
                section=p.chunk.section,
                page_number=p.chunk.page_number,
                table_title=p.chunk.table_title,
                chunk_type=p.chunk.chunk_type,
                score=round(p.score, 4),
                dense_score=round(p.dense_score, 4) if p.dense_score is not None else None,
                bm25_score=round(p.bm25_score, 4) if p.bm25_score is not None else None,
                rrf_score=round(p.rrf_score, 4) if p.rrf_score is not None else None,
                rerank_score=round(p.rerank_score, 4) if p.rerank_score is not None else None,
                text=p.chunk.raw_text,
                source_location=p.chunk.source_location,
            )
            for p in passages
        ],
    )


@router.post("/query", response_model=QueryResponse)
def ask_question(
    req: QueryRequest, svc: FinLensService = Depends(get_service)
) -> QueryResponse:
    """Run full Retrieve -> Generate -> Verify -> Decide pipeline for a question."""
    _validate_document_ids(svc, req.document_ids)
    req_id = request_id_var.get("-")

    key = svc.cache_key(
        req.question,
        req.document_ids,
        req.retrieval_mode,
        req.top_k,
        req.top_n,
        req.confidence_threshold,
        req.use_decomposition,
    )
    cached_payload = svc.get_cached(key)
    if cached_payload is not None:
        resp_dict = dict(cached_payload)
        resp_dict["request_id"] = req_id
        resp_dict["cached"] = True
        return QueryResponse(**resp_dict)

    prev_decomp = svc.pipeline.use_decomposition
    svc.pipeline.use_decomposition = req.use_decomposition
    try:
        trace = svc.pipeline.answer(
            question=req.question,
            document_ids=req.document_ids,
            top_k=req.top_k,
            top_n=req.top_n,
            retrieval_mode=req.retrieval_mode,
            confidence_threshold=req.confidence_threshold,
        )
    finally:
        svc.pipeline.use_decomposition = prev_decomp

    dec = trace.decision
    gen = trace.generated
    svc.record_query_metrics(
        status=dec.status,
        latency_ms=trace.end_to_end_latency_ms,
        tokens=gen.total_tokens,
        cost=gen.estimated_cost_usd,
    )

    resp = QueryResponse(
        request_id=req_id,
        status=dec.status,
        answer=dec.answer,
        reason=dec.reason,
        confidence=dec.confidence,
        confidence_breakdown=dec.confidence_breakdown,
        verification_status=dec.verification_status,
        verification_report=dec.verification_report,
        citations=dec.citations,
        sub_queries=dec.sub_queries,
        used_decomposition=trace.used_decomposition,
        latency=LatencyBreakdown(
            retrieval_ms=round(trace.retrieval_latency_ms, 2),
            rerank_ms=round(trace.rerank_latency_ms, 2),
            generation_ms=round(trace.generation_latency_ms, 2),
            verification_ms=round(trace.verification_latency_ms, 2),
            end_to_end_ms=round(trace.end_to_end_latency_ms, 2),
        ),
        token_usage=TokenUsage(
            prompt_tokens=gen.prompt_tokens,
            completion_tokens=gen.completion_tokens,
            total_tokens=gen.total_tokens,
            estimated_cost_usd=gen.estimated_cost_usd,
            model=gen.model,
            provider=gen.provider,
        ),
        cached=False,
    )
    svc.put_cached(key, resp.model_dump())
    return resp


@router.post("/verify", response_model=VerifyResponse)
def verify_answer(
    req: VerifyRequest, svc: FinLensService = Depends(get_service)
) -> VerifyResponse:
    """Verify numerical claims in an arbitrary answer against provided or retrieved evidence."""
    _validate_document_ids(svc, req.document_ids)
    passages: list[RetrievedPassage] = []

    if req.evidence_texts:
        for i, txt in enumerate(req.evidence_texts):
            chunk = Chunk(
                chunk_id=f"manual_{i}",
                evidence_id=f"manual_ev_{i + 1}",
                document_id="manual",
                text=txt,
                raw_text=txt,
                source_location=f"Provided Evidence #{i + 1}",
            )
            passages.append(
                RetrievedPassage(
                    chunk=chunk, score=1.0, rank=i + 1, retrieval_mode="manual"
                )
            )
    elif req.query:
        res = svc.index_manager.retrieve(
            query=req.query,
            top_k=req.top_k,
            mode="hybrid",
            document_ids=req.document_ids,
        )
        passages = res.passages
    else:
        raise HTTPException(
            status_code=400,
            detail="Provide either 'evidence_texts' or 'query' to ground verification.",
        )

    report = svc.verifier.verify(req.answer, passages)
    return VerifyResponse(verification_report=report, evidence_count=len(passages))

