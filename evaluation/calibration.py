"""Confidence calibration, reliability curve, and abstention threshold tuning."""

import json
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from pydantic import BaseModel, Field

from evaluation.metrics import EvalExample, PredictionRecord, numeric_values_match


class CalibrationBin(BaseModel):
    """Single reliability diagram bin."""

    bin_lower: float
    bin_upper: float
    count: int
    mean_confidence: float
    empirical_accuracy: float


class ThresholdPoint(BaseModel):
    """Coverage vs reliability trade-off at a candidate abstention threshold."""

    threshold: float
    coverage: float
    answered_accuracy: float
    overall_accuracy: float
    abstention_precision: float
    abstention_recall: float


class CalibrationReport(BaseModel):
    """Full confidence calibration report."""

    expected_calibration_error: float
    brier_score: float
    recommended_threshold: float
    bins: List[CalibrationBin] = Field(default_factory=list)
    threshold_sweep: List[ThresholdPoint] = Field(default_factory=list)


def _is_prediction_reliable(ex: EvalExample, pr: PredictionRecord) -> float:
    """1.0 if answering was reliable and correct, 0.0 otherwise."""
    if not ex.sufficient_evidence:
        return 0.0
    if not pr.predicted_answer:
        return 0.0
    ok = numeric_values_match(pr.predicted_answer, ex.expected_values, rel_tolerance=0.015)
    no_halluc = pr.unsupported_claims_count == 0 and pr.contradicted_claims_count == 0
    return 1.0 if (ok and no_halluc) else 0.0


def evaluate_calibration(
    examples: List[EvalExample],
    predictions: List[PredictionRecord],
    n_bins: int = 5,
) -> CalibrationReport:
    """Compute ECE, Brier score, reliability bins, and threshold trade-off curve."""
    pred_map = {p.question_id: p for p in predictions}
    confs: List[float] = []
    outcomes: List[float] = []

    for ex in examples:
        pr = pred_map.get(ex.question_id)
        if not pr:
            continue
        confs.append(float(np.clip(pr.confidence, 0.0, 1.0)))
        outcomes.append(_is_prediction_reliable(ex, pr))

    if not confs:
        return CalibrationReport(
            expected_calibration_error=0.0,
            brier_score=0.0,
            recommended_threshold=0.62,
        )

    conf_arr = np.array(confs)
    out_arr = np.array(outcomes)
    brier = float(np.mean((conf_arr - out_arr) ** 2))

    # Reliability bins & ECE
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bins: List[CalibrationBin] = []
    ece = 0.0
    for i in range(n_bins):
        lo, hi = float(edges[i]), float(edges[i + 1])
        mask = (conf_arr >= lo) & (conf_arr <= hi if i == n_bins - 1 else conf_arr < hi)
        cnt = int(np.sum(mask))
        if cnt > 0:
            mc = float(np.mean(conf_arr[mask]))
            acc = float(np.mean(out_arr[mask]))
            ece += (cnt / len(conf_arr)) * abs(acc - mc)
        else:
            mc = (lo + hi) / 2.0
            acc = 0.0
        bins.append(
            CalibrationBin(
                bin_lower=round(lo, 2),
                bin_upper=round(hi, 2),
                count=cnt,
                mean_confidence=round(mc, 4),
                empirical_accuracy=round(acc, 4),
            )
        )

    # Threshold sweep
    unans_ids = {e.question_id for e in examples if not e.sufficient_evidence}
    ans_examples = [e for e in examples if e.sufficient_evidence]
    sweep: List[ThresholdPoint] = []
    best_th = 0.62
    best_f1_score = -1.0

    for th in np.round(np.linspace(0.30, 0.90, 13), 2):
        answered_ids = {
            e.question_id
            for e in examples
            if e.question_id in pred_map and pred_map[e.question_id].confidence >= th
        }
        abstained_ids = {e.question_id for e in examples if e.question_id in pred_map} - answered_ids
        coverage = len(answered_ids) / max(len(examples), 1)

        ans_answered = [e for e in ans_examples if e.question_id in answered_ids]
        correct_ans = sum(
            1
            for e in ans_answered
            if numeric_values_match(
                pred_map[e.question_id].predicted_answer,
                e.expected_values,
                rel_tolerance=0.015,
            )
        )
        ans_acc = correct_ans / len(ans_answered) if ans_answered else 0.0
        overall_acc = correct_ans / max(len(ans_examples), 1)

        tp_abs = len(abstained_ids & unans_ids)
        abs_prec = tp_abs / len(abstained_ids) if abstained_ids else 1.0
        abs_rec = tp_abs / len(unans_ids) if unans_ids else 1.0

        # Harmonic trade-off between answered reliability, coverage, and abstention recall
        score = 0.45 * ans_acc + 0.30 * abs_rec + 0.25 * coverage
        if score > best_f1_score:
            best_f1_score = score
            best_th = float(th)

        sweep.append(
            ThresholdPoint(
                threshold=float(th),
                coverage=round(coverage, 4),
                answered_accuracy=round(ans_acc, 4),
                overall_accuracy=round(overall_acc, 4),
                abstention_precision=round(abs_prec, 4),
                abstention_recall=round(abs_rec, 4),
            )
        )

    return CalibrationReport(
        expected_calibration_error=round(ece, 4),
        brier_score=round(brier, 4),
        recommended_threshold=best_th,
        bins=bins,
        threshold_sweep=sweep,
    )


def save_calibration_report(
    report: CalibrationReport, reports_dir: Path
) -> Tuple[Path, Path]:
    """Save JSON calibration report and reliability/coverage plot."""
    reports_dir.mkdir(parents=True, exist_ok=True)
    fig_dir = reports_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    json_path = reports_dir / "calibration_report.json"
    json_path.write_text(report.model_dump_json(indent=2), encoding="utf-8")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    # Plot 1: Reliability Diagram
    non_empty = [b for b in report.bins if b.count > 0]
    axes[0].plot([0, 1], [0, 1], "--", color="gray", label="Perfect Calibration")
    if non_empty:
        axes[0].plot(
            [b.mean_confidence for b in non_empty],
            [b.empirical_accuracy for b in non_empty],
            marker="o",
            linewidth=2,
            color="#2563eb",
            label=f"FinLens (ECE={report.expected_calibration_error:.3f})",
        )
    axes[0].set_title("Confidence Reliability Diagram")
    axes[0].set_xlabel("Predicted Confidence")
    axes[0].set_ylabel("Empirical Accuracy")
    axes[0].set_xlim(0, 1)
    axes[0].set_ylim(0, 1.05)
    axes[0].legend()
    axes[0].grid(alpha=0.25)

    # Plot 2: Coverage vs Answered Accuracy & Abstention Recall
    ths = [p.threshold for p in report.threshold_sweep]
    axes[1].plot(ths, [p.coverage for p in report.threshold_sweep], marker="s", label="Coverage")
    axes[1].plot(
        ths,
        [p.answered_accuracy for p in report.threshold_sweep],
        marker="o",
        label="Answered Accuracy",
    )
    axes[1].plot(
        ths,
        [p.abstention_recall for p in report.threshold_sweep],
        marker="^",
        label="Abstention Recall",
    )
    axes[1].axvline(
        report.recommended_threshold,
        color="red",
        linestyle="--",
        label=f"Recommended ({report.recommended_threshold:.2f})",
    )
    axes[1].set_title("Abstention Threshold Trade-off")
    axes[1].set_xlabel("Confidence Threshold")
    axes[1].set_ylabel("Score")
    axes[1].set_ylim(0, 1.05)
    axes[1].legend(fontsize=8)
    axes[1].grid(alpha=0.25)

    fig.tight_layout()
    fig_path = fig_dir / "confidence_calibration.png"
    fig.savefig(fig_path, dpi=150)
    plt.close(fig)
    return json_path, fig_path

