"""Confidence-aware abstention gate and evidence citation builder."""

from typing import List, Literal, Optional

from pydantic import BaseModel, Field

from generation.generator import GeneratedAnswer
from retrieval.hybrid import RetrievedPassage
from verification.claim_verifier import VerificationReport
from verification.confidence import ConfidenceBreakdown, ConfidenceScorer


class Citation(BaseModel):
    """Traceable source reference pointing to an ingested financial chunk."""

    evidence_id: str
    document_id: str
    company_name: str
    filing_type: str
    fiscal_year: Optional[str] = None
    section: str
    page_number: int
    table_title: Optional[str] = None
    source_location: str
    snippet: str


class FinLensDecision(BaseModel):
    """Final verified decision returned by FinLens (Answer or Abstain)."""

    status: Literal["answered", "abstained"]
    answer: Optional[str] = None
    reason: Optional[str] = None
    confidence: float
    confidence_breakdown: ConfidenceBreakdown
    verification_status: str
    verification_report: VerificationReport
    citations: List[Citation] = Field(default_factory=list)
    sub_queries: List[str] = Field(default_factory=list)


def build_citations(
    passages: List[RetrievedPassage],
    cited_ids: Optional[List[str]] = None,
) -> List[Citation]:
    """Construct verified Citation objects prioritizing passages cited in the answer."""
    by_id = {p.chunk.evidence_id: p for p in passages}
    ordered: List[RetrievedPassage] = []
    seen = set()

    for eid in cited_ids or []:
        if eid in by_id and eid not in seen:
            ordered.append(by_id[eid])
            seen.add(eid)
    for p in passages:
        if p.chunk.evidence_id not in seen:
            ordered.append(p)
            seen.add(p.chunk.evidence_id)

    citations: List[Citation] = []
    for p in ordered:
        c = p.chunk
        citations.append(
            Citation(
                evidence_id=c.evidence_id,
                document_id=c.document_id,
                company_name=c.company_name,
                filing_type=c.filing_type,
                fiscal_year=c.fiscal_year,
                section=c.section,
                page_number=c.page_number,
                table_title=c.table_title,
                source_location=c.source_location,
                snippet=c.raw_text[:450],
            )
        )
    return citations


class AbstentionGate:
    """Decides whether to emit a verified answer or abstain due to low reliability."""

    def __init__(
        self,
        confidence_threshold: float = 0.62,
        scorer: Optional[ConfidenceScorer] = None,
    ) -> None:
        self.confidence_threshold = confidence_threshold
        self.scorer = scorer or ConfidenceScorer()

    def decide(
        self,
        question: str,
        generated: GeneratedAnswer,
        passages: List[RetrievedPassage],
        verification: VerificationReport,
        sub_queries: Optional[List[str]] = None,
        threshold_override: Optional[float] = None,
    ) -> FinLensDecision:
        """Apply verification hard-gates and confidence threshold to decide Answer vs Abstain."""
        threshold = (
            self.confidence_threshold
            if threshold_override is None
            else threshold_override
        )
        breakdown = self.scorer.score(
            question=question,
            passages=passages,
            verification=verification,
            generated_answer=generated,
        )
        citations = build_citations(passages, cited_ids=generated.evidence_ids)

        abstain_reasons: List[str] = []
        if not passages:
            abstain_reasons.append("No relevant supporting evidence retrieved")
        if generated.insufficient_evidence:
            abstain_reasons.append("Insufficient supporting evidence in retrieved documents")
        if verification.contradicted_claims:
            abstain_reasons.append(
                f"Contradicted numerical claim(s): {', '.join(verification.contradicted_claims)}"
            )
        if not verification.unit_consistent:
            abstain_reasons.append("Ambiguous or inconsistent financial units")
        if not verification.period_consistent:
            abstain_reasons.append("Reporting period mismatch between claim and evidence")
        if verification.unsupported_claims and verification.verified_claims == 0:
            abstain_reasons.append(
                f"Unsupported numerical claim(s): {', '.join(verification.unsupported_claims)}"
            )
        if breakdown.period_alignment < 0.5:
            abstain_reasons.append("Requested reporting period missing from retrieved evidence")
        if breakdown.final_confidence < threshold:
            abstain_reasons.append(
                f"Confidence ({breakdown.final_confidence:.2f}) below threshold ({threshold:.2f})"
            )

        if abstain_reasons:
            return FinLensDecision(
                status="abstained",
                answer=None,
                reason="; ".join(dict.fromkeys(abstain_reasons)),
                confidence=breakdown.final_confidence,
                confidence_breakdown=breakdown,
                verification_status=verification.overall_status.lower(),
                verification_report=verification,
                citations=citations,
                sub_queries=sub_queries or [],
            )

        return FinLensDecision(
            status="answered",
            answer=generated.answer,
            reason=None,
            confidence=breakdown.final_confidence,
            confidence_breakdown=breakdown,
            verification_status=verification.overall_status.lower(),
            verification_report=verification,
            citations=citations,
            sub_queries=sub_queries or [],
        )
