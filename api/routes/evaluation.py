"""Evaluation and runtime metrics routes."""

import numpy as np
from fastapi import APIRouter, Depends

from api.dependencies import FinLensService, get_service
from api.schemas import EvaluateRequest, EvaluateResponse, SystemMetricsResponse
from data.evaluation.build_dataset import load_dataset
from evaluation.ablation import run_all_experiments
from evaluation.benchmark import run_benchmark

router = APIRouter(tags=["Evaluation & Metrics"])


@router.post("/evaluate", response_model=EvaluateResponse)
def run_evaluation(
    req: EvaluateRequest, svc: FinLensService = Depends(get_service)
) -> EvaluateResponse:
    """Run benchmark or ablation evaluation on the verified dataset."""
    examples = load_dataset()
    if req.max_questions is not None:
        examples = examples[: req.max_questions]

    if req.mode == "ablations":
        results = run_all_experiments(
            settings=svc.settings, index_manager=svc.index_manager
        )
    else:
        results = run_benchmark(
            settings=svc.settings,
            examples=examples,
            index_manager=svc.index_manager,
            reranker=svc.reranker,
        )
    return EvaluateResponse(mode=req.mode, results=results)


@router.get("/metrics", response_model=SystemMetricsResponse)
def get_metrics(svc: FinLensService = Depends(get_service)) -> SystemMetricsResponse:
    """Return live system query, abstention, latency, token, and index telemetry."""
    mean_lat = (
        round(float(np.mean(svc.latencies_ms)), 2) if svc.latencies_ms else 0.0
    )
    return SystemMetricsResponse(
        total_queries=svc.total_queries,
        answered_queries=svc.answered_queries,
        abstained_queries=svc.abstained_queries,
        cache_hits=svc.cache_hits,
        total_tokens_consumed=svc.total_tokens,
        total_estimated_cost_usd=(
            round(svc.total_cost_usd, 6) if svc.has_known_cost else None
        ),
        mean_end_to_end_latency_ms=mean_lat,
        indexed_documents=len(svc.index_manager.list_documents()),
        total_chunks=len(svc.index_manager.vector_store.chunks),
    )

