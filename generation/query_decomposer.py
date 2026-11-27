"""Query complexity detection and multi-hop financial query decomposition."""

import json
import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional

from config.logging_config import get_logger
from generation.llm_client import LLMClient
from generation.prompts import DECOMPOSITION_SYSTEM_PROMPT
from retrieval.hybrid import RetrievalMode, RetrievedPassage
from retrieval.index_manager import IndexManager

logger = get_logger(__name__)

_YEAR_RE = re.compile(r"\b(20\d{2}|19\d{2})\b")
_MULTI_HOP_CUES = re.compile(
    r"\b("
    r"percentage\s+change|percent\s+change|pct\s+change|%\s*change|growth\s+rate|"
    r"compare|compared\s+with|comparison|between\s+20\d{2}\s+and\s+20\d{2}|"
    r"which\s+segment|largest\s+increase|biggest\s+decline|margin|ratio|"
    r"free\s+cash\s+flow\s+margin|operating\s+margin|return\s+on|change\s+from"
    r")\b",
    re.I,
)


@dataclass
class DecompositionPlan:
    """Result of analyzing and optionally decomposing a financial question."""

    original_query: str
    is_complex: bool
    sub_questions: List[str] = field(default_factory=list)
    reason: str = ""


class QueryDecomposer:
    """Detects complex multi-hop financial questions and aggregates sub-query evidence."""

    def __init__(self, llm_client: Optional[LLMClient] = None) -> None:
        self.llm_client = llm_client

    def detect_complexity(self, query: str) -> bool:
        """Return True when query requires multi-period, multi-segment, or multi-metric retrieval."""
        years = set(_YEAR_RE.findall(query))
        if len(years) >= 2:
            return True
        if _MULTI_HOP_CUES.search(query):
            return True
        # Multiple financial metrics joined by 'and'
        if re.search(r"\b(and|versus|vs\.?)\b", query, re.I) and len(query.split()) >= 10:
            metric_hits = re.findall(
                r"\b(revenue|sales|operating income|net income|cash flow|capex|eps|assets|debt|margin|segment)\b",
                query,
                re.I,
            )
            if len({m.lower() for m in metric_hits}) >= 2:
                return True
        return False

    def decompose(self, query: str) -> DecompositionPlan:
        """Decompose complex queries into targeted retrieval sub-questions."""
        if not self.detect_complexity(query):
            return DecompositionPlan(
                original_query=query,
                is_complex=False,
                sub_questions=[query],
                reason="Simple single-hop query; decomposition skipped.",
            )

        # Deterministic financial rule-based decomposition (fast, zero-hallucination)
        rule_subs = self._rule_based_decompose(query)
        if rule_subs and len(rule_subs) >= 2:
            return DecompositionPlan(
                original_query=query,
                is_complex=True,
                sub_questions=rule_subs,
                reason="Rule-based financial multi-hop decomposition.",
            )

        # Optional LLM-based decomposition for unusual multi-hop phrasings
        if self.llm_client and self.llm_client.provider != "local_fallback":
            try:
                resp = self.llm_client.generate(
                    system_prompt=DECOMPOSITION_SYSTEM_PROMPT,
                    user_prompt=f"Question: {query}",
                    temperature=0.0,
                    max_tokens=256,
                )
                parsed = json.loads(resp.content.strip().strip("`").replace("json\n", "", 1))
                subs = [s.strip() for s in parsed.get("sub_questions", []) if s.strip()]
                if subs:
                    return DecompositionPlan(
                        original_query=query,
                        is_complex=bool(parsed.get("is_complex", True)),
                        sub_questions=subs[:4],
                        reason="LLM-assisted query decomposition.",
                    )
            except Exception as exc:
                logger.warning("LLM decomposition fallback triggered: %s", exc)

        return DecompositionPlan(
            original_query=query,
            is_complex=False,
            sub_questions=[query],
            reason="Fallback to single-query retrieval.",
        )

    def _rule_based_decompose(self, query: str) -> List[str]:
        years = sorted(set(_YEAR_RE.findall(query)))
        q_low = query.lower()

        # Segment comparison across years
        if "segment" in q_low and len(years) >= 2:
            return [
                f"segment revenue breakdown {years[0]}",
                f"segment revenue breakdown {years[-1]}",
                query,
            ]

        # Margin / ratio requiring two metrics (e.g. operating margin = operating income / revenue)
        if "operating margin" in q_low:
            yr_str = " ".join(years)
            return [
                f"operating income {yr_str}".strip(),
                f"total revenue net sales {yr_str}".strip(),
            ]
        if "free cash flow" in q_low and len(years) >= 2:
            return [
                f"operating cash flow capital expenditures free cash flow {years[0]}",
                f"operating cash flow capital expenditures free cash flow {years[-1]}",
            ]

        # Multi-year metric comparison / percentage change
        if len(years) >= 2:
            cleaned_metric = re.sub(
                r"\b(what|was|were|the|percentage|percent|change|in|between|and|from|to|compare|compared|with|how|much|did|by)\b",
                " ",
                q_low,
            )
            cleaned_metric = re.sub(r"\b20\d{2}\b", " ", cleaned_metric)
            cleaned_metric = re.sub(r"\s+", " ", cleaned_metric).strip(" ?.,")
            if cleaned_metric:
                return [f"{cleaned_metric} {y}" for y in years] + [query]

        return []

    def retrieve_with_decomposition(
        self,
        query: str,
        index_manager: IndexManager,
        top_k: int = 15,
        mode: RetrievalMode = "hybrid",
        document_ids: Optional[List[str]] = None,
    ) -> tuple[DecompositionPlan, List[RetrievedPassage], float]:
        """Execute retrieval across sub-questions and aggregate deduplicated passages."""
        plan = self.decompose(query)
        if not plan.is_complex or len(plan.sub_questions) <= 1:
            res = index_manager.retrieve(
                query=query, top_k=top_k, mode=mode, document_ids=document_ids
            )
            return plan, res.passages, res.latency_ms

        per_sub_k = max(5, top_k // len(plan.sub_questions) + 3)
        aggregated: Dict[str, RetrievedPassage] = {}
        total_latency = 0.0

        for sub_q in plan.sub_questions:
            res = index_manager.retrieve(
                query=sub_q, top_k=per_sub_k, mode=mode, document_ids=document_ids
            )
            total_latency += res.latency_ms
            for p in res.passages:
                cid = p.chunk.chunk_id
                if cid not in aggregated:
                    p.sub_query = sub_q
                    aggregated[cid] = p
                else:
                    # Boost passage found across multiple sub-queries
                    existing = aggregated[cid]
                    existing.score = max(existing.score, p.score) + 0.015

        if not aggregated:
            # Fallback to direct retrieval
            res = index_manager.retrieve(
                query=query, top_k=top_k, mode=mode, document_ids=document_ids
            )
            return plan, res.passages, total_latency + res.latency_ms

        merged = sorted(aggregated.values(), key=lambda x: x.score, reverse=True)[:top_k]
        for idx, p in enumerate(merged, start=1):
            p.rank = idx
        return plan, merged, total_latency
