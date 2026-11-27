"""Failure mode taxonomy and structured error analysis for FinLens."""

import json
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional

from pydantic import BaseModel, Field

from evaluation.metrics import EvalExample, PredictionRecord, check_retrieval_recall, numeric_values_match


class ErrorCase(BaseModel):
    """Single categorized failure instance."""

    question_id: str
    question: str
    primary_category: str  # retrieval_failure | generation_hallucination | table_parsing_failure | abstention_error
    sub_category: str
    details: str
    sufficient_evidence: bool
    system_status: str
    expected_values: List[float] = Field(default_factory=list)
    predicted_answer: str = ""


class ErrorAnalysisReport(BaseModel):
    """Summary of failure modes across an evaluation run."""

    system_name: str
    total_examples: int
    total_failures: int
    primary_counts: Dict[str, int] = Field(default_factory=dict)
    sub_category_counts: Dict[str, int] = Field(default_factory=dict)
    cases: List[ErrorCase] = Field(default_factory=list)


def analyze_errors(
    system_name: str,
    examples: List[EvalExample],
    predictions: List[PredictionRecord],
    parsed_texts_by_doc: Optional[Dict[str, str]] = None,
    rel_tolerance: float = 0.015,
) -> ErrorAnalysisReport:
    """
    Classify every incorrect answer, hallucination, or mis-calibrated abstention into:
    - Primary: retrieval_failure, generation_hallucination, table_parsing_failure, abstention_error
    - Granular: query_decomposition_failure, unit_mismatch, reporting_period_mismatch,
      arithmetic_error, citation_failure, incorrect_abstention, confidence_calibration_failure
    """
    pred_map = {p.question_id: p for p in predictions}
    cases: List[ErrorCase] = []
    primary_ctr: Counter = Counter()
    sub_ctr: Counter = Counter()

    for ex in examples:
        pr = pred_map.get(ex.question_id)
        if not pr:
            continue

        # Case 1: Unanswerable / insufficient-evidence question was answered instead of abstained
        if not ex.sufficient_evidence:
            if pr.status == "answered":
                primary = "generation_hallucination"
                sub = "confidence_calibration_failure"
                details = (
                    f"System answered unanswerable/ambiguous question ({ex.question_type}) "
                    f"with confidence {pr.confidence:.2f} instead of abstaining."
                )
                primary_ctr[primary] += 1
                sub_ctr[sub] += 1
                cases.append(
                    ErrorCase(
                        question_id=ex.question_id,
                        question=ex.question,
                        primary_category=primary,
                        sub_category=sub,
                        details=details,
                        sufficient_evidence=ex.sufficient_evidence,
                        system_status=pr.status,
                        expected_values=ex.expected_values,
                        predicted_answer=pr.predicted_answer or "",
                    )
                )
            continue

        # Case 2: Answerable question was incorrectly abstained
        if pr.status == "abstained":
            ret_ok = check_retrieval_recall(ex, pr.retrieved_passages)
            if not ret_ok:
                primary = "retrieval_failure"
                sub = (
                    "query_decomposition_failure"
                    if ex.multi_hop
                    else "retrieval_miss"
                )
                details = "Required evidence was not present in retrieved passages, leading to abstention."
            else:
                primary = "abstention_error"
                sub = "incorrect_abstention"
                details = (
                    f"Required evidence was retrieved, yet system abstained (confidence={pr.confidence:.2f})."
                )
            primary_ctr[primary] += 1
            sub_ctr[sub] += 1
            cases.append(
                ErrorCase(
                    question_id=ex.question_id,
                    question=ex.question,
                    primary_category=primary,
                    sub_category=sub,
                    details=details,
                    sufficient_evidence=ex.sufficient_evidence,
                    system_status=pr.status,
                    expected_values=ex.expected_values,
                    predicted_answer=pr.predicted_answer or "",
                )
            )
            continue

        # Case 3: Answered answerable question -> check numeric correctness & hallucination
        num_ok = numeric_values_match(
            pr.predicted_answer, ex.expected_values, rel_tolerance=rel_tolerance
        )
        has_hallucination = pr.unsupported_claims_count > 0 or pr.contradicted_claims_count > 0
        if num_ok and not has_hallucination:
            continue

        ret_ok = check_retrieval_recall(ex, pr.retrieved_passages)
        if not ret_ok:
            # Check if parsed source text itself lacked expected values -> table parsing failure
            raw_doc_text = (parsed_texts_by_doc or {}).get(ex.document_id, "")
            if raw_doc_text and not numeric_values_match(
                raw_doc_text, ex.expected_values, rel_tolerance=0.02
            ):
                primary = "table_parsing_failure"
                sub = "table_extraction_mismatch"
                details = "Expected numerical figure was missing or distorted in parsed document representation."
            else:
                primary = "retrieval_failure"
                sub = (
                    "query_decomposition_failure"
                    if ex.multi_hop
                    else "retrieval_miss"
                )
                details = "Evidence existed in parsed document but was not retrieved in top passages."
        else:
            primary = "generation_hallucination"
            ans_low = (pr.predicted_answer or "").lower()
            if ex.question_type in {"percentage_calculation", "yoy_comparison", "segment_comparison"}:
                sub = "arithmetic_error"
                details = "Evidence retrieved, but derived calculation or comparison was inaccurate."
            elif ex.unit and ex.unit.split()[0].lower() not in ans_low and any(
                u in ans_low for u in ("billion", "million", "thousand", "%")
            ):
                sub = "unit_mismatch"
                details = f"Generated answer used an inconsistent unit relative to ground truth ({ex.unit})."
            elif ex.gold_period and ex.gold_period not in ans_low:
                sub = "reporting_period_mismatch"
                details = f"Generated answer missed or mismatched reporting period {ex.gold_period}."
            elif pr.unsupported_claims_count > 0:
                sub = "citation_failure"
                details = "Generated claim lacked supporting evidence alignment."
            else:
                sub = "unsupported_generation"
                details = "Correct evidence retrieved, but generator produced an incorrect numerical claim."

        primary_ctr[primary] += 1
        sub_ctr[sub] += 1
        cases.append(
            ErrorCase(
                question_id=ex.question_id,
                question=ex.question,
                primary_category=primary,
                sub_category=sub,
                details=details,
                sufficient_evidence=ex.sufficient_evidence,
                system_status=pr.status,
                expected_values=ex.expected_values,
                predicted_answer=pr.predicted_answer or "",
            )
        )

    return ErrorAnalysisReport(
        system_name=system_name,
        total_examples=len(examples),
        total_failures=len(cases),
        primary_counts=dict(primary_ctr),
        sub_category_counts=dict(sub_ctr),
        cases=cases,
    )


def save_error_report(report: ErrorAnalysisReport, output_dir: Path) -> Path:
    """Persist structured JSON and Markdown error analysis reports."""
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "error_analysis.json"
    json_path.write_text(report.model_dump_json(indent=2), encoding="utf-8")

    md_lines = [
        f"# FinLens Error Analysis — {report.system_name}",
        "",
        f"- **Total Examples**: {report.total_examples}",
        f"- **Total Failures**: {report.total_failures}",
        "",
        "## Primary Failure Categories",
        "| Category | Count |",
        "|---|---|",
    ]
    for k, v in sorted(report.primary_counts.items()):
        md_lines.append(f"| {k} | {v} |")
    md_lines.extend(["", "## Granular Sub-Categories", "| Sub-Category | Count |", "|---|---|"])
    for k, v in sorted(report.sub_category_counts.items()):
        md_lines.append(f"| {k} | {v} |")

    if report.cases:
        md_lines.extend(["", "## Sample Failure Cases"])
        for c in report.cases[:15]:
            md_lines.append(
                f"- **{c.question_id}** (`{c.primary_category}` / `{c.sub_category}`): {c.question} — {c.details}"
            )

    (output_dir / "error_analysis.md").write_text("\n".join(md_lines), encoding="utf-8")
    return json_path
