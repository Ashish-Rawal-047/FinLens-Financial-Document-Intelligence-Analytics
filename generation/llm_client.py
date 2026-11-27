"""Provider-independent LLM client with retries, token/cost tracking, and local fallback."""

import json
import re
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import httpx
from openai import APIConnectionError, APITimeoutError, OpenAI, RateLimitError
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

from config.logging_config import get_logger
from config.settings import Settings, get_settings

logger = get_logger(__name__)

# Known USD pricing per 1M tokens: (input_per_1M, output_per_1M).
# Unknown models return None for estimated_cost_usd rather than inventing costs.
MODEL_PRICING_PER_1M: Dict[str, Tuple[float, float]] = {
    "gpt-4o-mini": (0.15, 0.60),
    "gpt-4o": (2.50, 10.00),
    "gpt-4.1-mini": (0.40, 1.60),
    "gpt-4.1": (2.00, 8.00),
    "openai/gpt-4o-mini": (0.15, 0.60),
    "openai/gpt-4o": (2.50, 10.00),
    "anthropic/claude-3.5-sonnet": (3.00, 15.00),
}


def estimate_cost_usd(
    model: str, prompt_tokens: int, completion_tokens: int
) -> Optional[float]:
    """Estimate USD cost only when model pricing metadata is explicitly known."""
    pricing = MODEL_PRICING_PER_1M.get(model)
    if not pricing:
        return None
    in_price, out_price = pricing
    return round(
        (prompt_tokens / 1_000_000.0) * in_price
        + (completion_tokens / 1_000_000.0) * out_price,
        8,
    )


@dataclass
class LLMResponse:
    """Standardized response envelope from any LLM provider."""

    content: str
    model: str
    provider: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    estimated_cost_usd: Optional[float] = None
    latency_ms: float = 0.0
    is_fallback: bool = False


class LLMConfigurationError(RuntimeError):
    """Raised when a remote LLM provider is selected without required credentials."""


class LLMClient:
    """Unified interface for OpenAI, OpenRouter, Ollama, and deterministic local fallback."""

    def __init__(self, settings: Optional[Settings] = None) -> None:
        self.settings = settings or get_settings()
        self.provider = self.settings.llm_provider
        self.model = self.settings.llm_model
        self.temperature = self.settings.llm_temperature
        self.max_tokens = self.settings.llm_max_tokens
        self.timeout = self.settings.llm_timeout
        self.max_retries = self.settings.llm_max_retries
        self._client: Optional[OpenAI] = None

        if self.provider in {"openai", "openrouter", "ollama"}:
            self._init_openai_compatible_client()

    def _init_openai_compatible_client(self) -> None:
        api_key = self.settings.llm_api_key
        base_url = self.settings.llm_base_url

        if self.provider == "openrouter":
            base_url = base_url or "https://openrouter.ai/api/v1"
        elif self.provider == "ollama":
            base_url = base_url or "http://localhost:11434/v1"
            api_key = api_key or "ollama"

        if self.provider in {"openai", "openrouter"} and not api_key:
            raise LLMConfigurationError(
                f"API key is required for provider '{self.provider}'. "
                "Set FINLENS_LLM_API_KEY or switch FINLENS_LLM_PROVIDER=local_fallback."
            )

        self._client = OpenAI(
            api_key=api_key,
            base_url=base_url,
            timeout=httpx.Timeout(self.timeout),
        )

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
    ) -> LLMResponse:
        """Send a chat completion request with retries and token/latency accounting."""
        t0 = time.perf_counter()
        temp = self.temperature if temperature is None else temperature
        toks = self.max_tokens if max_tokens is None else max_tokens

        if self.provider == "local_fallback":
            content = self._deterministic_local_synthesize(system_prompt, user_prompt)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            p_tok = max(1, len((system_prompt + user_prompt).split()))
            c_tok = max(1, len(content.split()))
            return LLMResponse(
                content=content,
                model="finlens-extractive-fallback-v1",
                provider="local_fallback",
                prompt_tokens=p_tok,
                completion_tokens=c_tok,
                total_tokens=p_tok + c_tok,
                estimated_cost_usd=None,
                latency_ms=elapsed_ms,
                is_fallback=True,
            )

        if self._client is None:
            raise LLMConfigurationError("LLM client is not initialized.")

        @retry(
            stop=stop_after_attempt(max(1, self.max_retries)),
            wait=wait_exponential(multiplier=0.5, min=0.5, max=4.0),
            retry=retry_if_exception_type(
                (APIConnectionError, APITimeoutError, RateLimitError, httpx.TimeoutException)
            ),
            reraise=True,
        )
        def _call() -> Any:
            return self._client.chat.completions.create(  # type: ignore[union-attr]
                model=self.model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=temp,
                max_tokens=toks,
            )

        completion = _call()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        content = completion.choices[0].message.content or ""
        usage = getattr(completion, "usage", None)
        p_tok = int(getattr(usage, "prompt_tokens", 0) or 0)
        c_tok = int(getattr(usage, "completion_tokens", 0) or 0)
        tot_tok = int(getattr(usage, "total_tokens", p_tok + c_tok) or (p_tok + c_tok))
        cost = estimate_cost_usd(self.model, p_tok, c_tok)

        return LLMResponse(
            content=content,
            model=self.model,
            provider=self.provider,
            prompt_tokens=p_tok,
            completion_tokens=c_tok,
            total_tokens=tot_tok,
            estimated_cost_usd=cost,
            latency_ms=elapsed_ms,
            is_fallback=False,
        )

    def _deterministic_local_synthesize(
        self, system_prompt: str, user_prompt: str
    ) -> str:
        """
        Grounded extractive synthesizer used only when provider='local_fallback'.
        Never invents numbers; extracts matching values directly from [evidence_id] context
        and computes YoY/percentage/segment comparisons deterministically when present.
        """
        if "sub_questions" in system_prompt.lower() and "decompose" in system_prompt.lower():
            return json.dumps({"is_complex": False, "sub_questions": []})

        q_match = re.search(r"QUESTION:\s*(.+?)(?:\n|$)", user_prompt, re.I)
        question = q_match.group(1).strip() if q_match else user_prompt.strip()

        ev_blocks = re.findall(
            r"\[EVIDENCE_ID:\s*([^\]]+)\]\s*(.*?)(?=\n\[EVIDENCE_ID:|\nINSTRUCTIONS:|\Z)",
            user_prompt,
            re.S,
        )
        if not ev_blocks:
            return json.dumps(
                {
                    "answer": "Insufficient information: no supporting financial documents were provided.",
                    "numerical_claims": [],
                    "evidence_ids": [],
                    "calculation_steps": [],
                    "uncertainty_notes": ["No retrieved context available."],
                    "insufficient_evidence": True,
                }
            )

        return _synthesize_from_evidence_blocks(question, ev_blocks)


_FACT_LINE_RE = re.compile(
    r"(?P<metric>[^:\n|]+?):\s*(?P<pairs>(?:[^|\n]+(?:\s*\|\s*[^|\n]+)*))"
)
_PAIR_VAL_RE = re.compile(
    r"(?P<period>[^:=]+?)\s*[:=]\s*(?P<val>\(?[-+]?\$?\s*\d[\d,]*(?:\.\d+)?\)?(?:\s*(?:trillion|billion|million|thousand|%|percent|per share|bps))?)",
    re.I,
)
_INLINE_NUM_RE = re.compile(
    r"(?P<sign>-|\()?(?P<curr>\$|USD\s*)?(?P<num>\d{1,3}(?:,\d{3})*(?:\.\d+)?|\d+(?:\.\d+)?)\)?\s*"
    r"(?P<unit>trillion|billion|million|thousand|%|percent|per share)?",
    re.I,
)
_YEAR_ONLY_RE = re.compile(r"\b(20\d{2}|19\d{2})\b")


def _parse_num_str(raw: str) -> Optional[float]:
    cleaned = raw.strip()
    is_neg = cleaned.startswith("-") or (cleaned.startswith("(") and cleaned.endswith(")"))
    m = re.search(r"(\d[\d,]*(?:\.\d+)?)", cleaned)
    if not m:
        return None
    val = float(m.group(1).replace(",", ""))
    return -val if is_neg else val


def _extract_unit_str(raw: str, default_unit: Optional[str]) -> Optional[str]:
    low = raw.lower()
    if "%" in low or "percent" in low:
        return "percent"
    if "per share" in low:
        return "per_share"
    for u in ("trillion", "billion", "million", "thousand"):
        if u in low:
            return u
    return default_unit


def _token_set(text: str) -> set:
    stop = {
        "what", "was", "were", "the", "in", "of", "and", "or", "to", "for", "a", "an",
        "between", "how", "much", "did", "by", "from", "is", "are", "with", "company",
        "percentage", "percent", "change", "increase", "decrease", "difference", "compare",
        "compared", "which", "segment", "largest", "contributed", "growth", "ratio",
        "fiscal", "year", "ended", "as", "apple", "apples", "microsoft", "microsofts",
        "nvidia", "nvidias", "product", "category", "geographic", "business", "reportable",
    }
    cleaned = re.sub(r"['’]s\b", "", text.lower())
    tokens = re.findall(r"[a-zA-Z]+", cleaned)
    return {t for t in tokens if t not in stop and len(t) > 1}


def _score_metric_match(q_tokens: set, question_low: str, metric_label: str, context_label: str) -> float:
    """Score metric alignment using token F1, exact phrase bonus, and subheader context."""
    m_tokens = _token_set(metric_label)
    ctx_tokens = _token_set(context_label)
    combined_tokens = m_tokens | ctx_tokens
    if not q_tokens or not m_tokens:
        return 0.0

    # Primary match on row label itself, secondary on row + table/subheader context
    row_hits = len(q_tokens & m_tokens)
    for qt in q_tokens:
        if qt not in m_tokens and any(qt[:5] == mt[:5] and len(qt) >= 5 for mt in m_tokens):
            row_hits += 0.6

    ctx_hits = len(q_tokens & combined_tokens)
    for qt in q_tokens:
        if qt not in combined_tokens and any(qt[:5] == ct[:5] and len(qt) >= 5 for ct in combined_tokens):
            ctx_hits += 0.5

    if row_hits == 0:
        return 0.0

    # F1-like precision penalty prevents "Other current assets" beating "Total assets"
    precision = row_hits / max(len(m_tokens), 1)
    recall = ctx_hits / max(len(q_tokens), 1)
    score = 0.65 * recall + 0.35 * precision

    m_clean = re.sub(r"\s*\(\d+\)", "", metric_label).strip().lower()
    if m_clean and m_clean in question_low:
        score += 0.45
    if "total" in question_low and "total" not in m_tokens and "total" not in ctx_tokens:
        score *= 0.65

    # If question does NOT name a segment/product, prefer consolidated/Total rows over individual segments
    segment_names = (
        "americas", "europe", "china", "japan", "asia pacific", "iphone", "mac", "ipad",
        "wearables", "services", "products", "intelligent cloud", "productivity",
        "more personal computing", "compute & networking", "graphics",
    )
    q_mentions_segment = any(seg in question_low for seg in segment_names)
    ctx_low = context_label.lower()
    if not q_mentions_segment:
        if "total" in m_tokens or "total" in ctx_low or "consolidated statements" in ctx_low or "income statements" in ctx_low:
            score += 0.30
        elif any(seg in ctx_low for seg in segment_names):
            score *= 0.65

    if "goodwill" in ctx_low and "goodwill" not in question_low:
        score *= 0.35
    return score


def _synthesize_from_evidence_blocks(
    question: str, ev_blocks: List[Tuple[str, str]]
) -> str:
    """Deterministically extract metric-period facts from evidence blocks and answer."""
    q_lower = question.lower()
    q_years = _YEAR_ONLY_RE.findall(question)
    q_tokens = _token_set(question)

    candidates: List[Dict[str, Any]] = []
    for ev_id, block_text in ev_blocks:
        ev_id = ev_id.strip()
        unit_banner = None
        u_match = re.search(r"Unit:\s*(trillion|billion|million|thousand|per_share)", block_text, re.I)
        if u_match:
            unit_banner = u_match.group(1).lower()

        table_title = ""
        t_match = re.search(r"\[Table:\s*([^|\]]+)", block_text)
        if t_match:
            table_title = t_match.group(1).strip()
        current_subgroup = ""

        for line in block_text.splitlines():
            line_s = line.strip()
            if not line_s or line_s.startswith("[Document:") or line_s.startswith("Columns:") or line_s.startswith("[Table:"):
                continue
            if line_s.startswith("[") and line_s.endswith("]"):
                current_subgroup = line_s.strip("[]").rstrip(":")
                continue

            if ":" in line_s and ("|" in line_s or "=" in line_s):
                metric_part, rest = line_s.split(":", 1)
                context_label = f"{table_title} {current_subgroup}".strip()
                m_score = _score_metric_match(q_tokens, q_lower, metric_part, context_label)
                display_metric = metric_part.strip()
                if current_subgroup and current_subgroup.lower() not in display_metric.lower() and "total" not in current_subgroup.lower():
                    display_metric = f"{current_subgroup} {display_metric}"
                if "net sales" in table_title.lower() and "sales" not in display_metric.lower() and "revenue" not in display_metric.lower():
                    display_metric = f"{display_metric} net sales"

                for seg in rest.split("|"):
                    pm = _PAIR_VAL_RE.search(seg.strip())
                    if not pm:
                        continue
                    period_raw = pm.group("period").strip()
                    val_raw = pm.group("val").strip()
                    num_val = _parse_num_str(val_raw)
                    if num_val is None:
                        continue
                    yrs = _YEAR_ONLY_RE.findall(period_raw)
                    period = yrs[0] if yrs else period_raw
                    unit = _extract_unit_str(val_raw, unit_banner)
                    candidates.append(
                        {
                            "evidence_id": ev_id,
                            "metric": display_metric,
                            "raw_metric": metric_part.strip(),
                            "table_title": table_title,
                            "period": period,
                            "value": num_val,
                            "raw": val_raw,
                            "unit": unit,
                            "metric_score": m_score,
                            "line": line_s,
                        }
                    )
            else:
                sent_tokens = _token_set(line_s)
                overlap = len(q_tokens & sent_tokens)
                if overlap >= 1:
                    yrs_in_line = _YEAR_ONLY_RE.findall(line_s)
                    for nm in _INLINE_NUM_RE.finditer(line_s):
                        num_str = nm.group("num")
                        if _YEAR_ONLY_RE.fullmatch(num_str) and not nm.group("curr") and not nm.group("unit"):
                            continue
                        val = float(num_str.replace(",", ""))
                        if nm.group("sign") == "-":
                            val = -val
                        unit = _extract_unit_str(nm.group(0), unit_banner)
                        candidates.append(
                            {
                                "evidence_id": ev_id,
                                "metric": " ".join(sorted(q_tokens & sent_tokens)),
                                "raw_metric": " ".join(sorted(q_tokens & sent_tokens)),
                                "period": yrs_in_line[0] if yrs_in_line else None,
                                "value": val,
                                "raw": nm.group(0).strip(),
                                "unit": unit,
                                "metric_score": (overlap / max(len(q_tokens), 1)) * 0.65,
                                "line": line_s,
                            }
                        )

    if not candidates:
        return json.dumps(
            {
                "answer": "Insufficient supporting evidence in the retrieved passages to answer this question reliably.",
                "numerical_claims": [],
                "evidence_ids": [b[0].strip() for b in ev_blocks[:2]],
                "calculation_steps": [],
                "uncertainty_notes": ["No matching financial metric values found in retrieved context."],
                "insufficient_evidence": True,
            }
        )

    # Filter to best matching metric candidates
    max_m_score = max(c["metric_score"] for c in candidates)
    if max_m_score <= 0:
        return json.dumps(
            {
                "answer": "Insufficient supporting evidence: the retrieved context does not contain the requested financial metric.",
                "numerical_claims": [],
                "evidence_ids": [b[0].strip() for b in ev_blocks[:2]],
                "calculation_steps": [],
                "uncertainty_notes": ["Retrieved passages lacked requested metric keywords."],
                "insufficient_evidence": True,
            }
        )

    # Special handling: segment/category comparison ("which segment/category ... largest increase")
    is_segment_q = any(w in q_lower for w in ("segment", "category")) and any(
        w in q_lower for w in ("largest", "highest", "increase", "growth", "most")
    )
    if is_segment_q and len(q_years) >= 2:
        y_old, y_new = sorted(q_years[:2])[0], sorted(q_years[:2])[-1]
        by_metric: Dict[str, Dict[str, Dict[str, Any]]] = {}
        prefers_cat = "category" in q_lower
        for c in candidates:
            t_low = c.get("table_title", "").lower()
            if prefers_cat and "segment" in t_low and "category" not in t_low:
                continue
            if not prefers_cat and "category" in t_low and "segment" not in t_low:
                continue
            if c["period"] in (y_old, y_new) and c["unit"] != "percent":
                by_metric.setdefault(c["metric"], {})[c["period"]] = c
        deltas = []
        for metric, yr_map in by_metric.items():
            if (
                y_old in yr_map
                and y_new in yr_map
                and "total" not in metric.lower()
                and "cost" not in metric.lower()
                and "expense" not in metric.lower()
            ):
                diff = yr_map[y_new]["value"] - yr_map[y_old]["value"]
                deltas.append((diff, metric, yr_map[y_old], yr_map[y_new]))
        if deltas:
            deltas.sort(key=lambda x: x[0], reverse=True)
            best_diff, best_metric, c_old, c_new = deltas[0]
            unit_lbl = c_new["unit"] or "million"
            ev_ids = list(dict.fromkeys([c_old["evidence_id"], c_new["evidence_id"]]))
            ans = (
                f"{best_metric} contributed the largest increase from {y_old} to {y_new}, "
                f"increasing by {best_diff:,.2f} {unit_lbl} "
                f"(from {c_old['raw']} in {y_old} to {c_new['raw']} in {y_new}) "
                f"[{', '.join(ev_ids)}]."
            )
            return json.dumps(
                {
                    "answer": ans,
                    "numerical_claims": [
                        {"metric": best_metric, "value": best_diff, "unit": unit_lbl, "period": f"{y_old}-{y_new}", "is_calculated": True},
                        {"metric": best_metric, "value": c_old["value"], "unit": unit_lbl, "period": y_old, "is_calculated": False},
                        {"metric": best_metric, "value": c_new["value"], "unit": unit_lbl, "period": y_new, "is_calculated": False},
                    ],
                    "evidence_ids": ev_ids,
                    "calculation_steps": [
                        f"{best_metric} change = {c_new['value']} - {c_old['value']} = {best_diff:.2f} {unit_lbl}"
                    ],
                    "uncertainty_notes": [],
                    "insufficient_evidence": False,
                }
            )

    # Special handling: YoY percentage change or difference between 2 years
    is_pct_change = any(
        k in q_lower for k in ("percentage change", "percent change", "pct change", "% change", "growth rate", "percentage did")
    )
    is_comparison = is_pct_change or (len(q_years) >= 2 and any(k in q_lower for k in ("compare", "change", "between", "increase", "decrease", "difference")))

    top_cands = sorted(
        [c for c in candidates if c["metric_score"] >= max_m_score * 0.90],
        key=lambda x: x["metric_score"],
        reverse=True,
    )

    if is_comparison and len(q_years) >= 2:
        y_old, y_new = sorted(q_years[:2])[0], sorted(q_years[:2])[-1]
        c_old = next((c for c in top_cands if c["period"] == y_old), None)
        c_new = next((c for c in top_cands if c["period"] == y_new), None)
        if not c_old or not c_new:
            missing = [y for y, c in ((y_old, c_old), (y_new, c_new)) if c is None]
            return json.dumps(
                {
                    "answer": f"Insufficient supporting evidence: missing data for reporting period(s) {', '.join(missing)}.",
                    "numerical_claims": [],
                    "evidence_ids": [c["evidence_id"] for c in top_cands[:2]],
                    "calculation_steps": [],
                    "uncertainty_notes": [f"Missing reporting period: {', '.join(missing)}"],
                    "insufficient_evidence": True,
                }
            )
        old_v, new_v = c_old["value"], c_new["value"]
        unit_lbl = c_new["unit"] or c_old["unit"] or ""
        ev_ids = list(dict.fromkeys([c_old["evidence_id"], c_new["evidence_id"]]))
        diff = new_v - old_v
        pct = ((new_v - old_v) / old_v) * 100.0 if old_v != 0 else 0.0
        metric_name = c_new["metric"]
        if is_pct_change:
            ans = (
                f"{metric_name} changed by {pct:.2f}% between {y_old} and {y_new}, "
                f"moving from {c_old['raw']} in {y_old} to {c_new['raw']} in {y_new} "
                f"[{', '.join(ev_ids)}]."
            )
        else:
            ans = (
                f"{metric_name} in {y_new} was {c_new['raw']} compared with {c_old['raw']} in {y_old}, "
                f"a change of {diff:+,.2f} {unit_lbl} ({pct:+.2f}%) [{', '.join(ev_ids)}]."
            )
        return json.dumps(
            {
                "answer": ans,
                "numerical_claims": [
                    {"metric": metric_name, "value": old_v, "unit": unit_lbl, "period": y_old, "is_calculated": False},
                    {"metric": metric_name, "value": new_v, "unit": unit_lbl, "period": y_new, "is_calculated": False},
                    {"metric": f"{metric_name} percentage change", "value": round(pct, 2), "unit": "percent", "period": f"{y_old}-{y_new}", "is_calculated": True},
                ],
                "evidence_ids": ev_ids,
                "calculation_steps": [
                    f"Change = ({new_v} - {old_v}) = {diff:.2f} {unit_lbl}",
                    f"Percentage change = (({new_v} - {old_v}) / {old_v}) * 100 = {pct:.2f}%",
                ],
                "uncertainty_notes": [],
                "insufficient_evidence": False,
            }
        )

    # Single-year or single-fact lookup
    if q_years:
        year_matched = [c for c in top_cands if c["period"] in q_years]
        if not year_matched:
            return json.dumps(
                {
                    "answer": f"Insufficient supporting evidence for reporting period {', '.join(q_years)}.",
                    "numerical_claims": [],
                    "evidence_ids": [top_cands[0]["evidence_id"]],
                    "calculation_steps": [],
                    "uncertainty_notes": [f"Requested period {', '.join(q_years)} not found for metric."],
                    "insufficient_evidence": True,
                }
            )
        best = year_matched[0]
    else:
        distinct_periods = {c["period"] for c in top_cands if c["period"]}
        if len(distinct_periods) >= 2:
            return json.dumps(
                {
                    "answer": "Ambiguous reporting period: multiple fiscal periods exist in the retrieved evidence and no reporting year was specified.",
                    "numerical_claims": [],
                    "evidence_ids": [top_cands[0]["evidence_id"]],
                    "calculation_steps": [],
                    "uncertainty_notes": ["Ambiguous reporting period in question."],
                    "insufficient_evidence": True,
                }
            )
        best = top_cands[0]

    unit_lbl = best["unit"] or ""
    period_lbl = f" in {best['period']}" if best["period"] else ""
    ans = (
        f"Based on the retrieved filing, {best['metric']}{period_lbl} was {best['raw']} "
        f"[{best['evidence_id']}]."
    )
    return json.dumps(
        {
            "answer": ans,
            "numerical_claims": [
                {
                    "metric": best["metric"],
                    "value": best["value"],
                    "unit": unit_lbl,
                    "period": best["period"],
                    "is_calculated": False,
                }
            ],
            "evidence_ids": [best["evidence_id"]],
            "calculation_steps": [],
            "uncertainty_notes": [],
            "insufficient_evidence": False,
        }
    )

