"""Numeric extraction, normalization, verification, confidence, and abstention package."""

from verification.abstention import AbstentionGate, Citation, FinLensDecision, build_citations
from verification.claim_verifier import CalculationCheck, NumericVerifier, VerificationReport
from verification.confidence import ConfidenceBreakdown, ConfidenceScorer
from verification.grounding import (
    ClaimVerificationResult,
    EvidenceFact,
    NormalizedQuantity,
    VerificationStatus,
    extract_facts_from_passages,
    ground_claim,
    normalize_quantity,
    quantities_match,
)
from verification.numeric_extractor import NumericClaim, NumericClaimExtractor

__all__ = [
    "AbstentionGate",
    "CalculationCheck",
    "Citation",
    "ClaimVerificationResult",
    "ConfidenceBreakdown",
    "ConfidenceScorer",
    "EvidenceFact",
    "FinLensDecision",
    "NormalizedQuantity",
    "NumericClaim",
    "NumericClaimExtractor",
    "NumericVerifier",
    "VerificationReport",
    "VerificationStatus",
    "build_citations",
    "extract_facts_from_passages",
    "ground_claim",
    "normalize_quantity",
    "quantities_match",
]
