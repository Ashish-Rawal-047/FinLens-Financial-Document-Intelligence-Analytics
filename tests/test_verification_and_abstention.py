"""Tests for numeric extraction, normalization, grounding, arithmetic, and abstention."""

from generation.generator import GeneratedAnswer
from ingestion.metadata import Chunk
from retrieval.hybrid import RetrievedPassage
from verification.abstention import AbstentionGate
from verification.claim_verifier import NumericVerifier
from verification.grounding import VerificationStatus, normalize_quantity, quantities_match
from verification.numeric_extractor import NumericClaimExtractor


def _make_passage(ev_id: str, text: str, unit: str = "million") -> RetrievedPassage:
    c = Chunk(
        chunk_id=ev_id,
        evidence_id=ev_id,
        document_id="doc1",
        company_name="Acme Corp",
        filing_type="10-K",
        fiscal_year="2024",
        page_number=1,
        section="Consolidated Statements of Operations",
        chunk_type="table",
        text=text,
        raw_text=text,
        unit=unit,
        currency="USD",
        reporting_periods=["2024", "2023"],
        source_location="Acme Corp 10-K (2024), Page 1",
    )
    return RetrievedPassage(chunk=c, score=0.9, rank=1, retrieval_mode="hybrid", rerank_score=0.92)


def test_numeric_extractor_ignores_years_pages_and_forms():
    text = (
        "Per Apple Form 10-K on Page 32, Item 7, in 2024 total revenue increased by 2.0% "
        "to $391.0 billion, while other expense was $(321) million and leverage was 1.45x [aapl_p32_c0001]."
    )
    claims = NumericClaimExtractor().extract(text)
    vals = [c.value for c in claims]
    # Should extract 2.0%, 391.0 billion, -321 million, 1.45x; NOT 10, 32, 7, 2024, 1
    assert 2.0 in vals
    assert 391.0 in vals
    assert -321.0 in vals
    assert 1.45 in vals
    assert 2024.0 not in vals
    assert 32.0 not in vals
    assert 10.0 not in vals


def test_unit_and_currency_normalization_equivalence():
    q1 = normalize_quantity(391.0, unit="billion", currency="USD")
    q2 = normalize_quantity(391000.0, unit="million", currency="USD")
    q3 = normalize_quantity(391_000_000_000.0, unit=None, currency="USD")
    q_pct = normalize_quantity(391.0, unit="percent", is_percent=True)
    q_eur = normalize_quantity(391.0, unit="billion", currency="EUR")

    assert quantities_match(q1, q2)[0] is True
    assert quantities_match(q1, q3)[0] is True
    assert quantities_match(q1, q_pct)[1] is False  # incompatible category
    assert quantities_match(q1, q_eur)[1] is False  # incompatible currency


def test_period_mismatch_and_metric_mismatch_rejected():
    ev = _make_passage(
        "doc1_p1_c0001",
        "Total net sales: 2024: $391,035 million | 2023: $383,285 million\n"
        "Operating income: 2024: $123,216 million | 2023: $114,301 million",
    )
    verifier = NumericVerifier()

    # 2023 revenue figure claimed as 2024 revenue -> MUST be CONTRADICTED/UNSUPPORTED
    wrong_period = verifier.verify(
        "Total net sales in 2024 was $383,285 million.", [ev]
    )
    assert wrong_period.claim_results[0].status in {
        VerificationStatus.CONTRADICTED,
        VerificationStatus.UNSUPPORTED,
    }

    # Operating income number claimed as revenue -> MUST NOT verify
    wrong_metric = verifier.verify(
        "Total net sales in 2024 was $123,216 million.", [ev]
    )
    assert wrong_metric.claim_results[0].status != VerificationStatus.VERIFIED


def test_deterministic_arithmetic_verification_catches_llm_math_error():
    ev = _make_passage(
        "doc1_p1_c0001",
        "Operating income: 2024: $120 million | 2023: $100 million",
    )
    verifier = NumericVerifier()

    # Correct arithmetic: ((120 - 100) / 100) * 100 = 20.0%
    ok_rep = verifier.verify(
        "Operating income increased by 20.0% from $100 million in 2023 to $120 million in 2024.",
        [ev],
    )
    assert ok_rep.overall_status == "VERIFIED"
    assert ok_rep.calculation_checks and ok_rep.calculation_checks[0].passed is True

    # Wrong arithmetic: LLM says 35.0% instead of 20.0%
    bad_rep = verifier.verify(
        "Operating income increased by 35.0% from $100 million in 2023 to $120 million in 2024.",
        [ev],
    )
    assert bad_rep.overall_status == "CONTRADICTED"
    assert bad_rep.calculation_checks and bad_rep.calculation_checks[0].passed is False


def test_abstention_gate_accepts_verified_and_rejects_unreliable():
    ev = _make_passage(
        "doc1_p1_c0001",
        "Total net sales: 2024: $391,035 million | 2023: $383,285 million",
    )
    verifier = NumericVerifier()
    gate = AbstentionGate(confidence_threshold=0.60)

    # 1. Supported verified answer -> answered
    good_ans = "Total net sales in 2024 was $391,035 million [doc1_p1_c0001]."
    good_gen = GeneratedAnswer(answer=good_ans, evidence_ids=["doc1_p1_c0001"])
    good_ver = verifier.verify(good_ans, [ev], good_gen)
    dec_ok = gate.decide("What was total net sales in 2024?", good_gen, [ev], good_ver)
    assert dec_ok.status == "answered"
    assert dec_ok.confidence >= 0.60

    # 2. Contradicted / hallucinated answer -> abstained
    bad_ans = "Total net sales in 2024 was $500,000 million [doc1_p1_c0001]."
    bad_gen = GeneratedAnswer(answer=bad_ans, evidence_ids=["doc1_p1_c0001"])
    bad_ver = verifier.verify(bad_ans, [ev], bad_gen)
    dec_bad = gate.decide("What was total net sales in 2024?", bad_gen, [ev], bad_ver)
    assert dec_bad.status == "abstained"
    assert "Contradicted" in (dec_bad.reason or "")

    # 3. Missing reporting period (2028) -> abstained
    dec_missing = gate.decide(
        "What was total net sales in 2028?",
        GeneratedAnswer(answer="Insufficient evidence.", insufficient_evidence=True),
        [ev],
        verifier.verify("Insufficient evidence.", [ev]),
    )
    assert dec_missing.status == "abstained"
