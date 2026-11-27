"""Multi-signal confidence estimation for financial QA reliability."""

import re
from typing import List, Optional

from pydantic import BaseModel

from generation.generator import GeneratedAnswer
from retrieval.hybrid import RetrievedPassage
from verification.claim_verifier import VerificationReport

_YEAR_RE = re.compile(r"\b(20\d{2}|19\d{2})\b")


class ConfidenceBreakdown(BaseModel):
    """Decomposed reliability signals contributing to final confidence."""

    retrieval_relevance: float
    reranker_score: float
    evidence_coverage: float
    verification_score: float
    source_consistency: float
    period_alignment: float
    model_uncertainty_penalty: float
    final_confidence: float


def _question_keywords(question: str) -> set:
    stop = {
        "what", "was", "were", "the", "in", "of", "and", "or", "to", "for", "a", "an",
        "between", "how", "much", "did", "by", "from", "is", "are", "with", "which",
        "company", "compare", "compared", "percentage", "change", "fiscal", "year",
        "as", "september", "june", "january", "apple", "microsoft", "nvidia",
    }
    cleaned = re.sub(r"['’]s\b", "", question.lower())
    toks = re.findall(r"[a-zA-Z]+", cleaned)
    return {t for t in toks if t not in stop and len(t) > 2}


class ConfidenceScorer:
    """Combines retrieval, reranker, coverage, verification, and consistency signals."""

    def score(
        self,
        question: str,
        passages: List[RetrievedPassage],
        verification: VerificationReport,
        generated_answer: Optional[GeneratedAnswer] = None,
    ) -> ConfidenceBreakdown:
        if not passages:
            return ConfidenceBreakdown(
                retrieval_relevance=0.0,
                reranker_score=0.0,
                evidence_coverage=0.0,
                verification_score=0.0,
                source_consistency=0.0,
                period_alignment=0.0,
                model_uncertainty_penalty=1.0,
                final_confidence=0.0,
            )

        # 1. Retrieval relevance (peak dense cosine scaled to [0, 1] or normalized RRF)
        top_dense = [p.dense_score for p in passages[:5] if p.dense_score is not None]
        if top_dense:
            best_d = max(top_dense)
            mean_d = sum(sorted(top_dense, reverse=True)[:2]) / min(len(top_dense), 2)
            ret_rel = min(max((0.7 * best_d + 0.3 * mean_d) / 0.65, 0.0), 1.0)
        else:
            top_scores = [p.score for p in passages[:3]]
            ret_rel = min(max(max(top_scores), 0.0), 1.0)

        # 2. Reranker score (peak + top-2 so 1 exact table isn't penalized by unrelated chunks 2-5)
        reranks = [p.rerank_score for p in passages[:5] if p.rerank_score is not None]
        if reranks:
            top_r = sorted(reranks, reverse=True)
            rerank_sig = min(max(0.75 * top_r[0] + 0.25 * (sum(top_r[:2]) / min(len(top_r), 2)), 0.0), 1.0)
        else:
            rerank_sig = ret_rel

        # 3. Evidence coverage of question metric keywords across retrieved passages
        q_kw = _question_keywords(question)
        combined_ev = " ".join(p.chunk.text.lower() for p in passages[:5])
        ev_tokens = set(re.findall(r"[a-zA-Z]+", combined_ev))
        if q_kw:
            matched_kw = sum(
                1 for kw in q_kw if kw in ev_tokens or any(kw[:5] == et[:5] and len(kw) >= 5 for et in ev_tokens)
            )
            coverage = matched_kw / len(q_kw)
        else:
            coverage = 0.5

        # 4. Verification score
        ver_sig = verification.overall_verification_score

        # 5. Source consistency (penalize contradictions & ambiguous units)
        consistency = 1.0
        if verification.contradicted_claims:
            consistency -= 0.70
        if verification.ambiguous_claims or not verification.unit_consistent:
            consistency -= 0.40
        if verification.unsupported_claims:
            consistency -= 0.25 * min(len(verification.unsupported_claims), 2)
        consistency = max(0.0, consistency)

        # 6. Reporting period alignment
        q_years = set(_YEAR_RE.findall(question))
        ev_years = set(_YEAR_RE.findall(combined_ev))
        if q_years:
            period_align = len(q_years & ev_years) / len(q_years)
            if not verification.period_consistent:
                period_align *= 0.3
        else:
            period_align = 1.0 if verification.period_consistent else 0.4

        # 7. Model uncertainty penalty (only a penalty, never sole confidence signal)
        uncertainty_penalty = 0.0
        if generated_answer:
            if generated_answer.insufficient_evidence:
                uncertainty_penalty = 0.65
            elif generated_answer.uncertainty_notes:
                uncertainty_penalty = 0.15

        # Weighted reliability combination
        raw_conf = (
            0.12 * ret_rel
            + 0.15 * rerank_sig
            + 0.18 * coverage
            + 0.35 * ver_sig
            + 0.12 * consistency
            + 0.08 * period_align
            - uncertainty_penalty
        )
        final_conf = round(min(max(raw_conf, 0.0), 1.0), 4)

        return ConfidenceBreakdown(
            retrieval_relevance=round(ret_rel, 4),
            reranker_score=round(rerank_sig, 4),
            evidence_coverage=round(coverage, 4),
            verification_score=round(ver_sig, 4),
            source_consistency=round(consistency, 4),
            period_alignment=round(period_align, 4),
            model_uncertainty_penalty=round(uncertainty_penalty, 4),
            final_confidence=final_conf,
        )
