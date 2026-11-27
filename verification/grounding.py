"""Numeric normalization and evidence-to-claim grounding."""

import re
from enum import Enum
from typing import Dict, List, Literal, Optional, Set, Tuple

from pydantic import BaseModel, Field

from ingestion.metadata import Chunk, TableCell
from retrieval.hybrid import RetrievedPassage
from verification.numeric_extractor import NumericClaim, NumericClaimExtractor

_SCALE_MULTIPLIERS: Dict[str, float] = {
    "thousand": 1e3,
    "million": 1e6,
    "billion": 1e9,
    "trillion": 1e12,
}

_STOP_TOKENS = {
    "the", "of", "in", "and", "or", "to", "for", "a", "an", "total", "consolidated",
    "company", "companys", "fiscal", "year", "ended", "was", "were", "is", "are",
}


class VerificationStatus(str, Enum):
    """Status assigned to each numerical claim during grounding."""

    VERIFIED = "VERIFIED"
    PARTIALLY_VERIFIED = "PARTIALLY_VERIFIED"
    UNSUPPORTED = "UNSUPPORTED"
    CONTRADICTED = "CONTRADICTED"
    AMBIGUOUS = "AMBIGUOUS"


class NormalizedQuantity(BaseModel):
    """Canonical representation of a numerical financial quantity."""

    base_value: float
    unit_category: Literal["currency", "percent", "ratio", "per_share", "count", "unknown"]
    currency: Optional[str] = None
    scale_name: Optional[str] = None
    original_value: float
    original_unit: Optional[str] = None


class EvidenceFact(BaseModel):
    """Candidate numerical fact extracted from retrieved document chunks."""

    evidence_id: str
    metric_label: str
    reporting_period: Optional[str] = None
    quantity: NormalizedQuantity
    raw_text: str
    source_location: str = ""
    from_table: bool = False


class ClaimVerificationResult(BaseModel):
    """Detailed verification outcome for a single numerical claim."""

    claim: NumericClaim
    normalized_claim: NormalizedQuantity
    status: VerificationStatus
    matched_evidence: Optional[EvidenceFact] = None
    unit_consistent: bool = True
    period_consistent: bool = True
    metric_aligned: bool = True
    explanation: str = ""


def normalize_quantity(
    value: float,
    unit: Optional[str] = None,
    currency: Optional[str] = None,
    is_percent: bool = False,
    is_ratio: bool = False,
) -> NormalizedQuantity:
    """Normalize value and unit into a comparable canonical quantity."""
    u = (unit or "").lower().strip()

    if is_percent or u in {"percent", "%"}:
        return NormalizedQuantity(
            base_value=value,
            unit_category="percent",
            currency=None,
            scale_name="percent",
            original_value=value,
            original_unit=unit or "%",
        )
    if u == "bps":
        return NormalizedQuantity(
            base_value=value / 100.0,
            unit_category="percent",
            currency=None,
            scale_name="bps",
            original_value=value,
            original_unit="bps",
        )
    if is_ratio or u == "ratio":
        return NormalizedQuantity(
            base_value=value,
            unit_category="ratio",
            currency=None,
            scale_name="ratio",
            original_value=value,
            original_unit=unit or "x",
        )
    if u == "per_share":
        return NormalizedQuantity(
            base_value=value,
            unit_category="per_share",
            currency=currency or "USD",
            scale_name="per_share",
            original_value=value,
            original_unit="per_share",
        )
    if u in {"thousand_shares", "million_shares"}:
        mult = 1e3 if "thousand" in u else 1e6
        return NormalizedQuantity(
            base_value=value * mult,
            unit_category="count",
            currency=None,
            scale_name=u,
            original_value=value,
            original_unit=u,
        )

    # Currency or scaled numeric quantity
    mult = _SCALE_MULTIPLIERS.get(u, 1.0)
    if currency or u in _SCALE_MULTIPLIERS:
        return NormalizedQuantity(
            base_value=value * mult,
            unit_category="currency",
            currency=currency or "USD",
            scale_name=u or "base",
            original_value=value,
            original_unit=unit,
        )

    return NormalizedQuantity(
        base_value=value,
        unit_category="unknown",
        currency=currency,
        scale_name=u or None,
        original_value=value,
        original_unit=unit,
    )


def quantities_match(
    q1: NormalizedQuantity,
    q2: NormalizedQuantity,
    rel_tolerance: float = 0.015,
) -> Tuple[bool, bool, str]:
    """
    Compare two NormalizedQuantity objects.
    Returns (values_match, units_compatible, reason).
    Never compares across incompatible unit categories or currencies.
    """
    if q1.unit_category != "unknown" and q2.unit_category != "unknown":
        if q1.unit_category != q2.unit_category:
            return False, False, f"Unit category mismatch: {q1.unit_category} vs {q2.unit_category}"

    if q1.currency and q2.currency and q1.currency != q2.currency:
        return False, False, f"Currency mismatch: {q1.currency} vs {q2.currency}"

    v1, v2 = q1.base_value, q2.base_value
    denom = max(abs(v2), 1e-9)
    rel_diff = abs(v1 - v2) / denom
    abs_diff = abs(v1 - v2)

    # Allow small absolute rounding tolerance for percentages / per-share figures
    if q1.unit_category in {"percent", "per_share", "ratio"}:
        if abs_diff <= 0.15 or rel_diff <= rel_tolerance:
            return True, True, "Values match within rounding tolerance."
        return False, True, f"Numeric mismatch: {v1:.4f} vs {v2:.4f}"

    if rel_diff <= rel_tolerance or abs_diff <= 1e-6:
        return True, True, "Normalized values match within tolerance."

    # Check if one was missing scale (e.g., 391035 vs 391035 million) -> scale mismatch!
    if q1.unit_category == "currency" and q2.unit_category == "currency":
        ratio = max(abs(v1), abs(v2)) / max(min(abs(v1), abs(v2)), 1e-9)
        if any(abs(ratio - factor) / factor < 0.02 for factor in (1e3, 1e6, 1e9)):
            return False, False, f"Scale/unit mismatch ({q1.scale_name} vs {q2.scale_name})"

    return False, True, f"Numeric mismatch: {v1:,.2f} vs {v2:,.2f}"


def _metric_tokens(label: str) -> Set[str]:
    tokens = re.findall(r"[a-zA-Z]+", label.lower())
    out = set()
    for t in tokens:
        if t in _STOP_TOKENS or len(t) <= 2:
            continue
        out.add(t)
        if t.endswith("s") and len(t) > 4:
            out.add(t[:-1])
    return out


def _metrics_align(claim_metric: str, fact_metric: str) -> bool:
    """Verify that claim metric and evidence metric refer to compatible financial concepts."""
    c_toks = _metric_tokens(claim_metric)
    f_toks = _metric_tokens(fact_metric)
    if not c_toks or not f_toks:
        return True  # Cannot reject when label is absent

    c_low = claim_metric.lower()
    f_low = fact_metric.lower()
    sub_markers = {
        "americas", "europe", "china", "japan", "asia", "iphone", "mac", "ipad",
        "wearables", "products", "services", "productivity", "intelligent", "graphics",
        "compute", "corporate", "current", "non-current",
    }
    # If either side names a specific segment/product/sub-item and the other doesn't, do not cross-match
    c_subs = c_toks & sub_markers
    f_subs = f_toks & sub_markers
    if c_subs != f_subs:
        return False

    # Prevent cross-confusion between distinct core financial statements items
    distinct_pairs = [
        ({"revenue", "sale"}, {"operating", "net", "cash", "asset", "debt", "liability", "expense", "cost"}),
        ({"operating"}, {"net", "gross", "cash"}),
        ({"income"}, {"expense", "cost"}),
        ({"gross"}, {"operating", "net", "cash"}),
        ({"free"}, {"operating"}),
    ]
    for grp_a, grp_b in distinct_pairs:
        if (c_toks & grp_a and not (c_toks & grp_b)) and (f_toks & grp_b and not (f_toks & grp_a)):
            if "income" in c_toks and "income" in f_toks and ({"operating"} <= c_toks) != ({"operating"} <= f_toks):
                return False
            if ("revenue" in c_toks or "sale" in c_toks) and not ("revenue" in f_toks or "sale" in f_toks):
                return False
            if ("income" in c_toks and ("expense" in f_toks or "cost" in f_toks)) or (
                "income" in f_toks and ("expense" in c_toks or "cost" in c_toks)
            ):
                return False

    overlap = c_toks & f_toks
    if overlap:
        return True
    # Stem prefix fallback
    return any(ct[:5] == ft[:5] and len(ct) >= 5 for ct in c_toks for ft in f_toks)


def _periods_compatible(claim_period: Optional[str], fact_period: Optional[str]) -> Tuple[bool, bool]:
    """
    Check reporting period compatibility.
    Returns (compatible, explicit_match).
    """
    if not claim_period or not fact_period:
        return True, False
    c_years = set(re.findall(r"20\d{2}|19\d{2}", claim_period))
    f_years = set(re.findall(r"20\d{2}|19\d{2}", fact_period))
    if c_years and f_years:
        if c_years & f_years:
            return True, True
        return False, False
    return claim_period.lower() == fact_period.lower(), claim_period.lower() == fact_period.lower()


def extract_facts_from_passages(passages: List[RetrievedPassage]) -> List[EvidenceFact]:
    """Extract structured EvidenceFact candidates from retrieved chunks (tables + text)."""
    facts: List[EvidenceFact] = []
    extractor = NumericClaimExtractor()

    for p in passages:
        chunk: Chunk = p.chunk
        # 1. Structured TableCell metadata (highest precision)
        raw_cells = chunk.metadata.get("table_cells") or []
        for cell_dict in raw_cells:
            cell = TableCell(**cell_dict) if isinstance(cell_dict, dict) else cell_dict
            if cell.numeric_value is None:
                continue
            qty = normalize_quantity(
                value=cell.numeric_value,
                unit=cell.unit or chunk.unit,
                currency=cell.currency or chunk.currency,
                is_percent=cell.is_percent,
            )
            # If col_header is a segment/category name (not just a year/date), bind it into metric_label
            hdr_clean = cell.col_header.strip()
            has_date_only = bool(re.search(r"20\d{2}|19\d{2}|change|col_|total", hdr_clean, re.I))
            label = (
                f"{cell.row_label} ({hdr_clean})"
                if hdr_clean and not has_date_only
                else cell.row_label
            )
            facts.append(
                EvidenceFact(
                    evidence_id=chunk.evidence_id,
                    metric_label=label,
                    reporting_period=cell.reporting_period or cell.col_header,
                    quantity=qty,
                    raw_text=f"{label} ({cell.col_header}): {cell.raw_value}",
                    source_location=chunk.source_location,
                    from_table=True,
                )
            )

        # 2. Structured text lines and prose claims inside chunk.raw_text
        current_subgroup = ""
        for line in chunk.raw_text.splitlines():
            line_s = line.strip()
            if not line_s or line_s.startswith("Columns:") or line_s.startswith("[Table:"):
                continue
            if line_s.startswith("[") and line_s.endswith("]"):
                current_subgroup = line_s.strip("[]").rstrip(":")
                continue
            if ":" in line_s and ("|" in line_s or "=" in line_s):
                metric_part, rest = line_s.split(":", 1)
                eff_metric = (
                    f"{current_subgroup} {metric_part.strip()}"
                    if current_subgroup and current_subgroup.lower() not in metric_part.lower() and "total" not in current_subgroup.lower()
                    else metric_part.strip()
                )
                for seg in rest.split("|"):
                    m_seg = re.search(
                        r"(?P<period>[^:=]+?)\s*[:=]\s*(?P<val>.+)", seg.strip()
                    )
                    if not m_seg:
                        continue
                    period_str = m_seg.group("period").strip()
                    val_str = m_seg.group("val").strip()
                    parsed_claims = extractor.extract(f"{eff_metric} in {period_str} was {val_str}.")
                    for pc in parsed_claims:
                        qty = normalize_quantity(
                            value=pc.value,
                            unit=pc.unit or chunk.unit,
                            currency=pc.currency or chunk.currency,
                            is_percent=pc.is_percent,
                            is_ratio=pc.is_ratio,
                        )
                        facts.append(
                            EvidenceFact(
                                evidence_id=chunk.evidence_id,
                                metric_label=eff_metric,
                                reporting_period=pc.reporting_period or period_str,
                                quantity=qty,
                                raw_text=f"{eff_metric} | {seg.strip()}",
                                source_location=chunk.source_location,
                                from_table=True,
                            )
                        )
            else:
                for pc in extractor.extract(line_s):
                    qty = normalize_quantity(
                        value=pc.value,
                        unit=pc.unit or chunk.unit,
                        currency=pc.currency or chunk.currency,
                        is_percent=pc.is_percent,
                        is_ratio=pc.is_ratio,
                    )
                    facts.append(
                        EvidenceFact(
                            evidence_id=chunk.evidence_id,
                            metric_label=pc.metric_hint or chunk.section,
                            reporting_period=pc.reporting_period
                            or (chunk.reporting_periods[0] if len(chunk.reporting_periods) == 1 else None),
                            quantity=qty,
                            raw_text=line_s,
                            source_location=chunk.source_location,
                            from_table=chunk.chunk_type == "table",
                        )
                    )
    return facts


def ground_claim(
    claim: NumericClaim,
    facts: List[EvidenceFact],
    rel_tolerance: float = 0.015,
) -> ClaimVerificationResult:
    """Match a single numerical claim against extracted evidence facts."""
    norm_claim = normalize_quantity(
        value=claim.value,
        unit=claim.unit,
        currency=claim.currency,
        is_percent=claim.is_percent,
        is_ratio=claim.is_ratio,
    )

    if not facts:
        return ClaimVerificationResult(
            claim=claim,
            normalized_claim=norm_claim,
            status=VerificationStatus.UNSUPPORTED,
            unit_consistent=True,
            period_consistent=True,
            metric_aligned=False,
            explanation="No numerical evidence facts available in retrieved passages.",
        )

    full_matches: List[EvidenceFact] = []
    partial_matches: List[Tuple[EvidenceFact, str]] = []
    contradictions: List[Tuple[EvidenceFact, str]] = []
    unit_mismatches: List[Tuple[EvidenceFact, str]] = []
    period_mismatches: List[Tuple[EvidenceFact, str]] = []

    for fact in facts:
        metric_ok = _metrics_align(claim.metric_hint, fact.metric_label)
        period_ok, period_explicit = _periods_compatible(
            claim.reporting_period, fact.reporting_period
        )
        val_ok, unit_ok, val_reason = quantities_match(
            norm_claim, fact.quantity, rel_tolerance=rel_tolerance
        )

        if val_ok and unit_ok and metric_ok and period_ok:
            if claim.reporting_period and not period_explicit:
                partial_matches.append((fact, "Value & metric match, but evidence period is implicit."))
            else:
                full_matches.append(fact)
        elif val_ok and unit_ok and metric_ok and not period_ok:
            period_mismatches.append(
                (fact, f"Reporting period mismatch: claim={claim.reporting_period} vs evidence={fact.reporting_period}")
            )
        elif not unit_ok and metric_ok and period_ok:
            # Only treat as unit ambiguity if comparing similar-category numbers or numeric digits match
            # (Do not flag a calculated % change against a dollar table row as a unit mismatch!)
            same_digits = abs(claim.value - fact.quantity.original_value) <= 0.15
            if not claim.is_calculated and (same_digits or (norm_claim.unit_category == fact.quantity.unit_category)):
                unit_mismatches.append((fact, val_reason))
        elif not val_ok and unit_ok and metric_ok and period_ok and (
            not claim.is_calculated
            and claim.metric_hint
            and fact.metric_label
            and (not claim.reporting_period or period_explicit)
        ):
            contradictions.append(
                (fact, f"Same metric & period but different value: {val_reason}")
            )

    if full_matches:
        # Check if evidence itself has conflicting values for the same metric & period
        distinct_vals = {round(f.quantity.base_value, 4) for f in full_matches}
        if contradictions and len(distinct_vals) >= 1:
            return ClaimVerificationResult(
                claim=claim,
                normalized_claim=norm_claim,
                status=VerificationStatus.AMBIGUOUS,
                matched_evidence=full_matches[0],
                explanation="Conflicting values exist across retrieved evidence passages.",
            )
        return ClaimVerificationResult(
            claim=claim,
            normalized_claim=norm_claim,
            status=VerificationStatus.VERIFIED,
            matched_evidence=full_matches[0],
            unit_consistent=True,
            period_consistent=True,
            metric_aligned=True,
            explanation="Verified: value, unit, metric, and reporting period match evidence.",
        )

    if contradictions:
        fact, reason = contradictions[0]
        return ClaimVerificationResult(
            claim=claim,
            normalized_claim=norm_claim,
            status=VerificationStatus.CONTRADICTED,
            matched_evidence=fact,
            unit_consistent=True,
            period_consistent=True,
            metric_aligned=True,
            explanation=f"Contradicted by {fact.evidence_id}: {reason}",
        )

    if unit_mismatches:
        fact, reason = unit_mismatches[0]
        return ClaimVerificationResult(
            claim=claim,
            normalized_claim=norm_claim,
            status=VerificationStatus.AMBIGUOUS,
            matched_evidence=fact,
            unit_consistent=False,
            period_consistent=True,
            metric_aligned=True,
            explanation=f"Unit/scale inconsistency with {fact.evidence_id}: {reason}",
        )

    if period_mismatches:
        fact, reason = period_mismatches[0]
        return ClaimVerificationResult(
            claim=claim,
            normalized_claim=norm_claim,
            status=VerificationStatus.UNSUPPORTED,
            matched_evidence=fact,
            unit_consistent=True,
            period_consistent=False,
            metric_aligned=True,
            explanation=f"Unsupported for requested period ({reason}).",
        )

    if partial_matches:
        fact, reason = partial_matches[0]
        return ClaimVerificationResult(
            claim=claim,
            normalized_claim=norm_claim,
            status=VerificationStatus.PARTIALLY_VERIFIED,
            matched_evidence=fact,
            unit_consistent=True,
            period_consistent=True,
            metric_aligned=True,
            explanation=reason,
        )

    return ClaimVerificationResult(
        claim=claim,
        normalized_claim=norm_claim,
        status=VerificationStatus.UNSUPPORTED,
        unit_consistent=True,
        period_consistent=True,
        metric_aligned=False,
        explanation="No matching grounded evidence found for claim.",
    )
