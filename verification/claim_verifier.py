"""End-to-end numerical claim and deterministic arithmetic verification engine."""

import re
import time
from typing import List, Optional

from pydantic import BaseModel, Field

from generation.generator import GeneratedAnswer
from retrieval.hybrid import RetrievedPassage
from verification.grounding import (
    ClaimVerificationResult,
    EvidenceFact,
    VerificationStatus,
    _metrics_align,
    extract_facts_from_passages,
    ground_claim,
)
from verification.numeric_extractor import NumericClaim, NumericClaimExtractor


class CalculationCheck(BaseModel):
    """Result of deterministic Python verification for derived financial metrics."""

    description: str
    formula: str
    expected_value: float
    claimed_value: float
    unit: str
    passed: bool
    explanation: str


class VerificationReport(BaseModel):
    """Comprehensive verification report returned for every generated answer."""

    claim_results: List[ClaimVerificationResult] = Field(default_factory=list)
    calculation_checks: List[CalculationCheck] = Field(default_factory=list)
    unsupported_claims: List[str] = Field(default_factory=list)
    contradicted_claims: List[str] = Field(default_factory=list)
    ambiguous_claims: List[str] = Field(default_factory=list)
    unit_consistent: bool = True
    period_consistent: bool = True
    overall_verification_score: float = 1.0
    overall_status: str = "VERIFIED"
    total_claims: int = 0
    verified_claims: int = 0
    latency_ms: float = 0.0


def _verify_derived_calculation(
    claim: NumericClaim,
    direct_verified: List[ClaimVerificationResult],
    facts: List[EvidenceFact],
    rel_tolerance: float,
) -> Optional[CalculationCheck]:
    """Independently compute percentage change, difference, or margin from verified operands."""
    sent_low = claim.sentence.lower()

    # Percentage change: ((new - old) / old) * 100
    is_pct_change = claim.is_percent and any(
        k in sent_low
        for k in ("change", "increas", "decreas", "grew", "growth", "declin", "compar")
    )
    if is_pct_change:
        # Gather two verified base values with periods from direct claims or evidence
        operands = [
            r
            for r in direct_verified
            if r.status in {VerificationStatus.VERIFIED, VerificationStatus.PARTIALLY_VERIFIED}
            and r.normalized_claim.unit_category in {"currency", "count", "per_share"}
            and r.claim.reporting_period
        ]
        if len(operands) >= 2:
            sorted_ops = sorted(
                operands[:2], key=lambda r: str(r.claim.reporting_period)
            )
            old_val = sorted_ops[0].normalized_claim.base_value
            new_val = sorted_ops[1].normalized_claim.base_value
            if old_val != 0:
                expected_pct = ((new_val - old_val) / abs(old_val)) * 100.0
                # Standard percentage change formula ((new - old) / old) * 100
                expected_pct = ((new_val - old_val) / old_val) * 100.0
                diff = abs(claim.value - expected_pct)
                passed = diff <= 0.25 or (
                    abs(expected_pct) > 1e-6 and diff / abs(expected_pct) <= rel_tolerance
                )
                return CalculationCheck(
                    description=f"Percentage change ({sorted_ops[0].claim.reporting_period} -> {sorted_ops[1].claim.reporting_period})",
                    formula=f"(({new_val:,.2f} - {old_val:,.2f}) / {old_val:,.2f}) * 100",
                    expected_value=round(expected_pct, 4),
                    claimed_value=claim.value,
                    unit="percent",
                    passed=passed,
                    explanation=(
                        "Arithmetic verified in Python."
                        if passed
                        else f"Arithmetic mismatch: expected {expected_pct:.2f}%, got {claim.value:.2f}%."
                    ),
                )

        # Fallback: find two facts matching claim metric for distinct years mentioned in sentence
        yrs = sorted(set(re.findall(r"\b(20\d{2}|19\d{2})\b", claim.sentence)))
        if len(yrs) >= 2 and claim.metric_hint:
            y0, y1 = yrs[0], yrs[-1]
            f0 = next(
                (
                    f
                    for f in facts
                    if y0 in str(f.reporting_period)
                    and f.quantity.unit_category == "currency"
                    and _metrics_align(claim.metric_hint, f.metric_label)
                ),
                None,
            )
            f1 = next(
                (
                    f
                    for f in facts
                    if y1 in str(f.reporting_period)
                    and f.quantity.unit_category == "currency"
                    and _metrics_align(claim.metric_hint, f.metric_label)
                ),
                None,
            )
            if f0 and f1 and f0.quantity.base_value != 0:
                old_val = f0.quantity.base_value
                new_val = f1.quantity.base_value
                expected_pct = ((new_val - old_val) / old_val) * 100.0
                diff = abs(claim.value - expected_pct)
                passed = diff <= 0.25 or (
                    abs(expected_pct) > 1e-6 and diff / abs(expected_pct) <= rel_tolerance
                )
                return CalculationCheck(
                    description=f"Percentage change ({y0} -> {y1})",
                    formula=f"(({new_val:,.2f} - {old_val:,.2f}) / {old_val:,.2f}) * 100",
                    expected_value=round(expected_pct, 4),
                    claimed_value=claim.value,
                    unit="percent",
                    passed=passed,
                    explanation=(
                        "Arithmetic verified against evidence tables."
                        if passed
                        else f"Arithmetic mismatch: expected {expected_pct:.2f}%, got {claim.value:.2f}%."
                    ),
                )

    # Absolute change: new - old
    if not claim.is_percent and any(
        k in sent_low for k in ("increase of", "increasing by", "decrease of", "change of", "difference")
    ):
        operands = [
            r
            for r in direct_verified
            if r.status in {VerificationStatus.VERIFIED, VerificationStatus.PARTIALLY_VERIFIED}
            and not r.claim.is_calculated
            and r.normalized_claim.unit_category == "currency"
        ]
        if len(operands) >= 2:
            sorted_ops = sorted(
                operands[:2], key=lambda r: str(r.claim.reporting_period or "")
            )
            old_val = sorted_ops[0].normalized_claim.base_value
            new_val = sorted_ops[1].normalized_claim.base_value
            expected_diff = new_val - old_val
            from verification.grounding import normalize_quantity

            claimed_base = normalize_quantity(
                claim.value, unit=claim.unit, currency=claim.currency
            ).base_value
            tol = max(abs(expected_diff) * rel_tolerance, 1.0)
            passed = abs(claimed_base - expected_diff) <= tol
            return CalculationCheck(
                description="Absolute change verification",
                formula=f"{new_val:,.2f} - {old_val:,.2f}",
                expected_value=round(expected_diff, 4),
                claimed_value=claimed_base,
                unit="USD",
                passed=passed,
                explanation=(
                    "Difference verified in Python."
                    if passed
                    else f"Difference mismatch: expected {expected_diff:,.2f}, got {claimed_base:,.2f}."
                ),
            )

    return None


class NumericVerifier:
    """Verifies generated answers and numerical claims against retrieved evidence."""

    def __init__(self, rel_tolerance: float = 0.015) -> None:
        self.rel_tolerance = rel_tolerance
        self.extractor = NumericClaimExtractor()

    def verify(
        self,
        answer_text: str,
        passages: List[RetrievedPassage],
        generated_answer: Optional[GeneratedAnswer] = None,
    ) -> VerificationReport:
        """Extract claims, ground against retrieved passages, and verify arithmetic."""
        t0 = time.perf_counter()
        claims = self.extractor.extract(answer_text)

        # If answer prose yielded no claims but structured JSON had claims, include them
        if not claims and generated_answer and generated_answer.numerical_claims:
            for sc in generated_answer.numerical_claims:
                if sc.value is not None:
                    claims.append(
                        NumericClaim(
                            raw_text=str(sc.value),
                            value=sc.value,
                            unit=sc.unit,
                            is_percent=(sc.unit == "percent"),
                            metric_hint=sc.metric,
                            reporting_period=sc.period,
                            is_calculated=sc.is_calculated,
                            sentence=answer_text,
                        )
                    )

        facts = extract_facts_from_passages(passages)
        direct_results: List[ClaimVerificationResult] = []
        derived_indices: List[int] = []

        for idx, claim in enumerate(claims):
            res = ground_claim(claim, facts, rel_tolerance=self.rel_tolerance)
            direct_results.append(res)
            if claim.is_calculated:
                derived_indices.append(idx)

        calc_checks: List[CalculationCheck] = []
        for idx in derived_indices:
            res = direct_results[idx]
            non_calc_verified = [
                r
                for j, r in enumerate(direct_results)
                if j != idx and not r.claim.is_calculated
            ]
            chk = _verify_derived_calculation(
                res.claim, non_calc_verified, facts, self.rel_tolerance
            )
            if chk is not None:
                calc_checks.append(chk)
                if chk.passed:
                    res.status = VerificationStatus.VERIFIED
                    res.unit_consistent = True
                    res.period_consistent = True
                    res.explanation = chk.explanation
                else:
                    res.status = VerificationStatus.CONTRADICTED
                    res.explanation = chk.explanation

        unsupported = [
            r.claim.raw_text
            for r in direct_results
            if r.status == VerificationStatus.UNSUPPORTED
        ]
        contradicted = [
            r.claim.raw_text
            for r in direct_results
            if r.status == VerificationStatus.CONTRADICTED
        ]
        ambiguous = [
            r.claim.raw_text
            for r in direct_results
            if r.status == VerificationStatus.AMBIGUOUS
        ]

        unit_ok = all(r.unit_consistent for r in direct_results)
        period_ok = all(r.period_consistent for r in direct_results)
        verified_count = sum(
            1
            for r in direct_results
            if r.status in {VerificationStatus.VERIFIED, VerificationStatus.PARTIALLY_VERIFIED}
        )

        if not direct_results:
            if generated_answer and generated_answer.insufficient_evidence:
                score = 0.0
                overall_status = "UNSUPPORTED"
            else:
                score = 0.7 if passages else 0.0
                overall_status = "NO_NUMERIC_CLAIMS"
        else:
            weights = {
                VerificationStatus.VERIFIED: 1.0,
                VerificationStatus.PARTIALLY_VERIFIED: 0.65,
                VerificationStatus.AMBIGUOUS: 0.25,
                VerificationStatus.UNSUPPORTED: 0.0,
                VerificationStatus.CONTRADICTED: 0.0,
            }
            score = sum(weights[r.status] for r in direct_results) / len(direct_results)
            if contradicted:
                score = min(score, 0.25)
                overall_status = "CONTRADICTED"
            elif unsupported:
                overall_status = (
                    "PARTIALLY_VERIFIED" if verified_count > 0 else "UNSUPPORTED"
                )
            elif ambiguous:
                overall_status = "AMBIGUOUS"
            elif any(r.status == VerificationStatus.PARTIALLY_VERIFIED for r in direct_results):
                overall_status = "PARTIALLY_VERIFIED"
            else:
                overall_status = "VERIFIED"

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return VerificationReport(
            claim_results=direct_results,
            calculation_checks=calc_checks,
            unsupported_claims=unsupported,
            contradicted_claims=contradicted,
            ambiguous_claims=ambiguous,
            unit_consistent=unit_ok,
            period_consistent=period_ok,
            overall_verification_score=round(score, 4),
            overall_status=overall_status,
            total_claims=len(direct_results),
            verified_claims=verified_count,
            latency_ms=elapsed_ms,
        )
