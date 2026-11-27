"""Tests for evaluation metrics, calibration, and error analysis."""

from evaluation.calibration import evaluate_calibration
from evaluation.error_analysis import analyze_errors
from evaluation.metrics import EvalExample, PredictionRecord, compute_evaluation_summary


def test_evaluation_metrics_and_abstention_precision_recall():
    examples = [
        EvalExample(
            question_id="q1",
            question="What was revenue in 2024?",
            ground_truth_answer="$391,035 million",
            expected_values=[391035.0],
            unit="million USD",
            document_id="d1",
            sufficient_evidence=True,
            gold_period="2024",
        ),
        EvalExample(
            question_id="q2",
            question="What was operating income in 2024?",
            ground_truth_answer="$123,216 million",
            expected_values=[123216.0],
            unit="million USD",
            document_id="d1",
            sufficient_evidence=True,
            gold_period="2024",
        ),
        EvalExample(
            question_id="q3",
            question="What was revenue in 2029?",
            ground_truth_answer="Abstain",
            expected_values=[],
            document_id="d1",
            sufficient_evidence=False,
            gold_period="2029",
        ),
    ]
    preds = [
        PredictionRecord(
            question_id="q1",
            status="answered",
            predicted_answer="Revenue in 2024 was $391,035 million.",
            confidence=0.92,
            unsupported_claims_count=0,
            contradicted_claims_count=0,
            retrieved_passages=[{"text": "Total revenue 2024: $391,035 million", "section": "Ops"}],
            end_to_end_latency_ms=40.0,
        ),
        PredictionRecord(
            question_id="q2",
            status="answered",
            predicted_answer="Operating income in 2024 was $999,999 million.",
            confidence=0.45,
            unsupported_claims_count=0,
            contradicted_claims_count=1,
            retrieved_passages=[{"text": "Operating income 2024: $123,216 million", "section": "Ops"}],
            end_to_end_latency_ms=50.0,
        ),
        PredictionRecord(
            question_id="q3",
            status="abstained",
            predicted_answer=None,
            confidence=0.18,
            retrieved_passages=[],
            end_to_end_latency_ms=30.0,
        ),
    ]

    summary = compute_evaluation_summary("TestSys", examples, preds)
    assert summary.numeric_accuracy == 0.5
    assert summary.hallucination_rate == 0.5
    assert summary.abstention_precision == 1.0
    assert summary.abstention_recall == 1.0
    assert summary.retrieval_recall == 1.0

    cal = evaluate_calibration(examples, preds)
    assert 0.0 <= cal.expected_calibration_error <= 1.0
    assert 0.30 <= cal.recommended_threshold <= 0.90

    err = analyze_errors("TestSys", examples, preds)
    assert err.total_failures == 1
    assert err.primary_counts.get("generation_hallucination") == 1
