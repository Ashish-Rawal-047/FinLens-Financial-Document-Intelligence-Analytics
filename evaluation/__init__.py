"""Evaluation, baselines, ablations, calibration, and error analysis package."""

from evaluation.ablation import run_all_experiments
from evaluation.baselines import (
    FinLensSystem,
    PipelineTrace,
    build_baseline_llm_only,
    build_baseline_standard_rag,
    build_finlens_system,
)
from evaluation.benchmark import ensure_evaluation_corpus_indexed, run_benchmark
from evaluation.calibration import CalibrationReport, evaluate_calibration
from evaluation.error_analysis import ErrorAnalysisReport, analyze_errors
from evaluation.metrics import (
    EvalExample,
    EvaluationSummary,
    PredictionRecord,
    compute_evaluation_summary,
)

__all__ = [
    "CalibrationReport",
    "ErrorAnalysisReport",
    "EvalExample",
    "EvaluationSummary",
    "FinLensSystem",
    "PipelineTrace",
    "PredictionRecord",
    "analyze_errors",
    "build_baseline_llm_only",
    "build_baseline_standard_rag",
    "build_finlens_system",
    "compute_evaluation_summary",
    "ensure_evaluation_corpus_indexed",
    "evaluate_calibration",
    "run_all_experiments",
    "run_benchmark",
]

