"""Evaluation metrics for FinLens financial QA, grounding, abstention, and latency."""

import re
from typing import Any, Dict, List, Optional

import numpy as np
from pydantic import BaseModel, Field

from retrieval.hybrid import RetrievedPassage
from verification.grounding import VerificationStatus
from verification.numeric_extractor import NumericClaimExtractor


class EvalExample(BaseModel):
    """Schema for a single ground-truth financial QA evaluation item."""

    question_id: str
    question: str
    ground_truth_answer: str
    expected_values: List[float] = Field(default_factory=list)
    unit: Optional[str] = None
    document_id: str
    source_section: str = ""
    supporting_evidence_span: str = ""
    question_type: str = "direct_lookup"
    difficulty: str = "medium"
    multi_hop: bool = False
    sufficient_evidence: bool = True
    gold_period: Optional[str] = None


class PredictionRecord(BaseModel):
    """Recorded output of a QA system on one EvalExample."""

    question_id: str
    status: str  # "answered" or "abstained"
    predicted_answer: Optional[str] = None
    confidence: float = 0.0
    verification_status: str = "unknown"
    unsupported_claims_count: int = 0
    contradicted_claims_count: int = 0
    total_claims_count: int = 0
    retrieved_passages: List[Dict[str, Any]] = Field(default_factory=list)
    retrieval_latency_ms: float = 0.0
    rerank_latency_ms: float = 0.0
    generation_latency_ms: float = 0.0
    verification_latency_ms: float = 0.0
    end_to_end_latency_ms: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    estimated_cost_usd: Optional[float] = None
    model: str = ""
    provider: str = ""
    used_decomposition: bool = False


class EvaluationSummary(BaseModel):
    """Aggregate evaluation metrics across an evaluation dataset."""

    system_name: str
    total_questions: int
    answerable_questions: int
    unanswerable_questions: int
    answered_count: int
    abstained_count: int
    answer_coverage: float
    numeric_accuracy: float
    answered_numeric_accuracy: float
    exact_match: float
    numeric_tolerance_accuracy: float
    hallucination_rate: float
    abstention_precision: float
    abstention_recall: float
    retrieval_recall: float
    mean_retrieval_latency_ms: float
    mean_rerank_latency_ms: float
    mean_generation_latency_ms: float
    mean_verification_latency_ms: float
    mean_end_to_end_latency_ms: float
    p95_end_to_end_latency_ms: float
    total_prompt_tokens: int
    total_completion_tokens: int
    total_tokens: int
    total_estimated_cost_usd: Optional[float] = None


_NUM_EXTRACTOR = NumericClaimExtractor()


def _normalize_text(s: str) -> str:
    s = s.lower().strip()
    s = re.sub(r"[^a-z0-9.%$-]+", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def _extract_candidate_numbers(text: str) -> List[float]:
    claims = _NUM_EXTRACTOR.extract(text)
    vals = [c.value for c in claims]
    if vals:
        return vals
    # Fallback regex if text has bare formatted numbers
    raw_nums = re.findall(r"-?\d[\d,]*(?:\.\d+)?", text or "")
    out = []
    for r in raw_nums:
        if re.fullmatch(r"(?:19|20)\d{2}", r):
            continue
        try:
            out.append(float(r.replace(",", "")))
        except ValueError:
            pass
    return out


def _scale_variants(val: float) -> List[float]:
    """Allow matching across equivalent unit scales (e.g., 391.035 billion vs 391,035 million)."""
    return [val, val * 1e3, val / 1e3, val * 1e6, val / 1e6, val * 1e9, val / 1e9]


def numeric_values_match(
    predicted_text: Optional[str],
    expected_values: List[float],
    rel_tolerance: float = 0.015,
) -> bool:
    """Check whether every expected numerical value appears in predicted text within tolerance."""
    if not expected_values:
        return bool(predicted_text)
    if not predicted_text:
        return False

    pred_nums = _extract_candidate_numbers(predicted_text)
    if not pred_nums:
        return False

    for exp in expected_values:
        matched = False
        for p in pred_nums:
            for scaled_p in _scale_variants(p):
                denom = max(abs(exp), 1e-9)
                rel = abs(scaled_p - exp) / denom
                abs_err = abs(scaled_p - exp)
                if rel <= rel_tolerance or (abs(exp) <= 100 and abs_err <= 0.15):
                    matched = True
                    break
            if matched:
                break
        if not matched:
            return False
    return True


def check_retrieval_recall(
    example: EvalExample,
    passages: List[Dict[str, Any]] | List[RetrievedPassage],
) -> bool:
    """Determine if required evidence span/section/values appeared in retrieved passages."""
    if not example.sufficient_evidence:
        return True
    if not passages:
        return False

    texts = []
    sections = []
    for p in passages:
        if isinstance(p, RetrievedPassage):
            texts.append(p.chunk.text.lower())
            sections.append(p.chunk.section.lower())
        else:
            texts.append(str(p.get("text", "")).lower())
            sections.append(str(p.get("section", "")).lower())

    combined = "\n".join(texts)
    if example.supporting_evidence_span and example.supporting_evidence_span.lower() in combined:
        return True

    # Check if expected numbers + gold period appear in retrieved passages
    has_num = True
    if example.expected_values:
        has_num = numeric_values_match(combined, example.expected_values, rel_tolerance=0.02)
    has_period = (
        True
        if not example.gold_period
        else (example.gold_period.lower() in combined)
    )
    if has_num and has_period:
        return True

    if example.source_section:
        sec_low = example.source_section.lower()
        if any(sec_low in s for s in sections) and has_period:
            return True

    return False


def compute_evaluation_summary(
    system_name: str,
    examples: List[EvalExample],
    predictions: List[PredictionRecord],
    strict_tolerance: float = 0.002,
    lenient_tolerance: float = 0.015,
) -> EvaluationSummary:
    """Compute all 9 FinLens evaluation metrics across examples and predictions."""
    pred_map = {p.question_id: p for p in predictions}
    total = len(examples)
    ans_examples = [e for e in examples if e.sufficient_evidence]
    unans_examples = [e for e in examples if not e.sufficient_evidence]

    answered_preds = [
        pred_map[e.question_id]
        for e in examples
        if e.question_id in pred_map and pred_map[e.question_id].status == "answered"
    ]
    abstained_preds = [
        pred_map[e.question_id]
        for e in examples
        if e.question_id in pred_map and pred_map[e.question_id].status == "abstained"
    ]

    strict_hits = 0
    tol_hits = 0
    em_hits = 0
    answered_ans_strict = 0
    answered_ans_count = 0

    for ex in ans_examples:
        pr = pred_map.get(ex.question_id)
        if not pr or pr.status != "answered" or not pr.predicted_answer:
            continue
        answered_ans_count += 1
        if numeric_values_match(pr.predicted_answer, ex.expected_values, rel_tolerance=strict_tolerance):
            strict_hits += 1
            answered_ans_strict += 1
        if numeric_values_match(pr.predicted_answer, ex.expected_values, rel_tolerance=lenient_tolerance):
            tol_hits += 1
        if _normalize_text(ex.ground_truth_answer) in _normalize_text(pr.predicted_answer):
            em_hits += 1

    # Hallucination rate: answered outputs containing unsupported or contradicted numeric claims
    hallucinated_answers = 0
    for pr in answered_preds:
        if pr.unsupported_claims_count > 0 or pr.contradicted_claims_count > 0:
            hallucinated_answers += 1

    # Abstention Precision & Recall (positive class = insufficient_evidence == True)
    tp_abstain = sum(
        1
        for ex in unans_examples
        if ex.question_id in pred_map and pred_map[ex.question_id].status == "abstained"
    )
    total_abstained = len(abstained_preds)
    abst_prec = tp_abstain / total_abstained if total_abstained > 0 else 1.0
    abst_rec = tp_abstain / len(unans_examples) if unans_examples else 1.0

    # Retrieval Recall
    ret_hits = sum(
        1
        for ex in ans_examples
        if ex.question_id in pred_map
        and check_retrieval_recall(ex, pred_map[ex.question_id].retrieved_passages)
    )
    ret_recall = ret_hits / len(ans_examples) if ans_examples else 0.0

    lat_ret = [pred_map[e.question_id].retrieval_latency_ms for e in examples if e.question_id in pred_map]
    lat_rer = [pred_map[e.question_id].rerank_latency_ms for e in examples if e.question_id in pred_map]
    lat_gen = [pred_map[e.question_id].generation_latency_ms for e in examples if e.question_id in pred_map]
    lat_ver = [pred_map[e.question_id].verification_latency_ms for e in examples if e.question_id in pred_map]
    lat_e2e = [pred_map[e.question_id].end_to_end_latency_ms for e in examples if e.question_id in pred_map]

    costs = [
        pred_map[e.question_id].estimated_cost_usd
        for e in examples
        if e.question_id in pred_map and pred_map[e.question_id].estimated_cost_usd is not None
    ]

    return EvaluationSummary(
        system_name=system_name,
        total_questions=total,
        answerable_questions=len(ans_examples),
        unanswerable_questions=len(unans_examples),
        answered_count=len(answered_preds),
        abstained_count=len(abstained_preds),
        answer_coverage=round(len(answered_preds) / max(total, 1), 4),
        numeric_accuracy=round(strict_hits / max(len(ans_examples), 1), 4),
        answered_numeric_accuracy=round(
            answered_ans_strict / max(answered_ans_count, 1), 4
        )
        if answered_ans_count > 0
        else 0.0,
        exact_match=round(em_hits / max(len(ans_examples), 1), 4),
        numeric_tolerance_accuracy=round(tol_hits / max(len(ans_examples), 1), 4),
        hallucination_rate=round(
            hallucinated_answers / max(len(answered_preds), 1), 4
        )
        if answered_preds
        else 0.0,
        abstention_precision=round(abst_prec, 4),
        abstention_recall=round(abst_rec, 4),
        retrieval_recall=round(ret_recall, 4),
        mean_retrieval_latency_ms=round(float(np.mean(lat_ret)) if lat_ret else 0.0, 2),
        mean_rerank_latency_ms=round(float(np.mean(lat_rer)) if lat_rer else 0.0, 2),
        mean_generation_latency_ms=round(float(np.mean(lat_gen)) if lat_gen else 0.0, 2),
        mean_verification_latency_ms=round(float(np.mean(lat_ver)) if lat_ver else 0.0, 2),
        mean_end_to_end_latency_ms=round(float(np.mean(lat_e2e)) if lat_e2e else 0.0, 2),
        p95_end_to_end_latency_ms=round(float(np.percentile(lat_e2e, 95)) if lat_e2e else 0.0, 2),
        total_prompt_tokens=sum(pred_map[e.question_id].prompt_tokens for e in examples if e.question_id in pred_map),
        total_completion_tokens=sum(pred_map[e.question_id].completion_tokens for e in examples if e.question_id in pred_map),
        total_tokens=sum(pred_map[e.question_id].total_tokens for e in examples if e.question_id in pred_map),
        total_estimated_cost_usd=round(sum(costs), 6) if costs else None,
    )

