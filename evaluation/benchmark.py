"""Benchmark runner comparing LLM-Only, Standard RAG, and Proposed FinLens."""

import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from config.logging_config import get_logger
from config.settings import Settings, get_settings
from evaluation.baselines import (
    FinLensSystem,
    build_baseline_llm_only,
    build_baseline_standard_rag,
    build_finlens_system,
)
from evaluation.calibration import evaluate_calibration, save_calibration_report
from evaluation.error_analysis import analyze_errors, save_error_report
from evaluation.metrics import (
    EvalExample,
    EvaluationSummary,
    PredictionRecord,
    compute_evaluation_summary,
)
from retrieval.index_manager import IndexManager
from retrieval.reranker import BaseReranker, create_reranker

logger = get_logger(__name__)


def ensure_evaluation_corpus_indexed(index_manager: IndexManager) -> None:
    """Ingest the three verified SEC EDGAR 10-K clean HTML documents if not yet indexed."""
    settings = index_manager.settings
    files = [
        ("aapl_10k_2026_clean.html", "Apple Inc.", "10-K", "2026"),
        ("msft_10k_2026_clean.html", "Microsoft Corporation", "10-K", "2026"),
        ("nvda_10k_2026_clean.html", "NVIDIA Corporation", "10-K", "2026"),
    ]
    existing_filenames = {rec.metadata.filename for rec in index_manager.list_documents()}
    for fname, company, filing, fy in files:
        fpath = settings.raw_dir / fname
        if fpath.exists() and fname not in existing_filenames:
            index_manager.ingest_file(
                fpath,
                company_name=company,
                filing_type=filing,
                fiscal_year=fy,
                save_after=False,
            )
    if index_manager.list_documents():
        index_manager.save()


def evaluate_system_on_dataset(
    system: FinLensSystem,
    examples: List[EvalExample],
    isolate_by_document: bool = True,
) -> Tuple[EvaluationSummary, List[PredictionRecord]]:
    """Run a FinLensSystem across all EvalExamples and return summary + per-question records."""
    records: List[PredictionRecord] = []
    for ex in examples:
        doc_filter = [ex.document_id] if (isolate_by_document and ex.document_id) else None
        trace = system.answer(ex.question, document_ids=doc_filter)
        dec = trace.decision
        ver = dec.verification_report

        records.append(
            PredictionRecord(
                question_id=ex.question_id,
                status=dec.status,
                predicted_answer=dec.answer,
                confidence=dec.confidence,
                verification_status=dec.verification_status,
                unsupported_claims_count=len(ver.unsupported_claims),
                contradicted_claims_count=len(ver.contradicted_claims),
                total_claims_count=ver.total_claims,
                retrieved_passages=[
                    {
                        "evidence_id": p.chunk.evidence_id,
                        "section": p.chunk.section,
                        "text": p.chunk.text,
                        "score": p.score,
                    }
                    for p in trace.passages
                ],
                retrieval_latency_ms=trace.retrieval_latency_ms,
                rerank_latency_ms=trace.rerank_latency_ms,
                generation_latency_ms=trace.generation_latency_ms,
                verification_latency_ms=trace.verification_latency_ms,
                end_to_end_latency_ms=trace.end_to_end_latency_ms,
                prompt_tokens=trace.generated.prompt_tokens,
                completion_tokens=trace.generated.completion_tokens,
                total_tokens=trace.generated.total_tokens,
                estimated_cost_usd=trace.generated.estimated_cost_usd,
                model=trace.generated.model,
                provider=trace.generated.provider,
                used_decomposition=trace.used_decomposition,
            )
        )

    summary = compute_evaluation_summary(system.system_name, examples, records)
    return summary, records


def plot_baseline_comparison(
    summaries: List[EvaluationSummary], output_path: Path
) -> Path:
    """Create a comparison bar chart across baselines and proposed FinLens."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    names = [s.system_name for s in summaries]
    metrics = {
        "Numeric Acc": [s.numeric_accuracy for s in summaries],
        "Answered Acc": [s.answered_numeric_accuracy for s in summaries],
        "Hallucination Rate": [s.hallucination_rate for s in summaries],
        "Abstention Recall": [s.abstention_recall for s in summaries],
        "Retrieval Recall": [s.retrieval_recall for s in summaries],
    }

    df = pd.DataFrame(metrics, index=names)
    ax = df.plot(kind="bar", figsize=(10.5, 4.8), rot=0, colormap="Set2")
    ax.set_title("FinLens Baseline Comparison")
    ax.set_ylabel("Score (0.0 - 1.0)")
    ax.set_ylim(0, 1.12)
    ax.legend(loc="upper right", ncol=3, fontsize=8)
    ax.grid(axis="y", alpha=0.25)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()
    return output_path


def run_benchmark(
    settings: Optional[Settings] = None,
    examples: Optional[List[EvalExample]] = None,
    index_manager: Optional[IndexManager] = None,
    reranker: Optional[BaseReranker] = None,
) -> Dict[str, object]:
    """Run full 3-baseline benchmark, calibration, and error analysis, saving reports."""
    from data.evaluation.build_dataset import load_dataset

    s = settings or get_settings()
    idx_mgr = index_manager or IndexManager(settings=s)
    ensure_evaluation_corpus_indexed(idx_mgr)
    ds = examples or load_dataset()
    rer = reranker or create_reranker(
        backend=s.reranker_backend, model_name=s.reranker_model
    )

    systems = [
        build_baseline_llm_only(settings=s),
        build_baseline_standard_rag(idx_mgr, settings=s),
        build_finlens_system(idx_mgr, settings=s, reranker=rer),
    ]

    summaries: List[EvaluationSummary] = []
    all_predictions: Dict[str, List[PredictionRecord]] = {}

    for sys_obj in systems:
        logger.info("Running benchmark for %s on %d questions...", sys_obj.system_name, len(ds))
        summary, preds = evaluate_system_on_dataset(sys_obj, ds)
        summaries.append(summary)
        all_predictions[sys_obj.system_name] = preds

    # Error analysis on Proposed FinLens & Standard RAG
    parsed_texts = {
        rec.metadata.document_id: (
            idx_mgr.get_parsed_document(rec.metadata.document_id).raw_text
            if idx_mgr.get_parsed_document(rec.metadata.document_id)
            else ""
        )
        for rec in idx_mgr.list_documents()
    }
    finlens_preds = all_predictions["Proposed: FinLens"]
    err_report = analyze_errors("Proposed: FinLens", ds, finlens_preds, parsed_texts)
    save_error_report(err_report, s.reports_dir)

    rag_err = analyze_errors("Baseline 2: Standard RAG", ds, all_predictions["Baseline 2: Standard RAG"], parsed_texts)
    (s.reports_dir / "standard_rag_error_analysis.json").write_text(
        rag_err.model_dump_json(indent=2), encoding="utf-8"
    )

    # Confidence calibration on FinLens
    cal_report = evaluate_calibration(ds, finlens_preds)
    save_calibration_report(cal_report, s.reports_dir)

    # Save benchmark JSON, CSV, Markdown, and chart
    s.reports_dir.mkdir(parents=True, exist_ok=True)
    bench_payload = {
        "dataset_size": len(ds),
        "summaries": [sm.model_dump() for sm in summaries],
        "error_analysis_summary": {
            "finlens_failures": err_report.total_failures,
            "finlens_primary_counts": err_report.primary_counts,
            "standard_rag_failures": rag_err.total_failures,
            "standard_rag_primary_counts": rag_err.primary_counts,
        },
        "calibration": {
            "ece": cal_report.expected_calibration_error,
            "brier_score": cal_report.brier_score,
            "recommended_threshold": cal_report.recommended_threshold,
        },
    }
    (s.reports_dir / "benchmark_results.json").write_text(
        json.dumps(bench_payload, indent=2), encoding="utf-8"
    )
    pd.DataFrame([sm.model_dump() for sm in summaries]).to_csv(
        s.reports_dir / "benchmark_results.csv", index=False
    )
    plot_baseline_comparison(summaries, s.reports_dir / "figures" / "baseline_comparison.png")

    return bench_payload
