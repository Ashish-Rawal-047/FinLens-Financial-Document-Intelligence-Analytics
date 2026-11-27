"""Structured LLM answer generation grounded in retrieved financial evidence."""

import json
import re
import time
from typing import List, Optional

from pydantic import BaseModel, Field

from config.logging_config import get_logger
from generation.llm_client import LLMClient, LLMResponse
from generation.prompts import (
    GENERATION_SYSTEM_PROMPT,
    LLM_ONLY_SYSTEM_PROMPT,
    build_generation_user_prompt,
)
from retrieval.hybrid import RetrievedPassage

logger = get_logger(__name__)


class ClaimedNumber(BaseModel):
    """Structured numerical claim declared by the LLM."""

    metric: str = "financial metric"
    value: Optional[float] = None
    unit: Optional[str] = None
    period: Optional[str] = None
    is_calculated: bool = False


class GeneratedAnswer(BaseModel):
    """Validated structured generation output with token and latency metrics."""

    answer: str
    numerical_claims: List[ClaimedNumber] = Field(default_factory=list)
    evidence_ids: List[str] = Field(default_factory=list)
    calculation_steps: List[str] = Field(default_factory=list)
    uncertainty_notes: List[str] = Field(default_factory=list)
    insufficient_evidence: bool = False
    model: str = ""
    provider: str = ""
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    estimated_cost_usd: Optional[float] = None
    latency_ms: float = 0.0
    parse_error: Optional[str] = None


def format_evidence_context(passages: List[RetrievedPassage]) -> str:
    """Format retrieved passages with stable [evidence_id] tags and source metadata."""
    blocks: List[str] = []
    for p in passages:
        c = p.chunk
        header = (
            f"[EVIDENCE_ID: {c.evidence_id}] "
            f"(Source: {c.source_location} | Type: {c.chunk_type})"
        )
        blocks.append(f"{header}\n{c.text}")
    return "\n\n".join(blocks)


def _extract_json_payload(raw_text: str) -> dict:
    """Parse JSON from LLM output, handling markdown fences robustly."""
    cleaned = raw_text.strip()
    fence = re.search(r"```(?:json)?\s*(\{.*\})\s*```", cleaned, re.S)
    if fence:
        cleaned = fence.group(1)
    else:
        brace = re.search(r"(\{.*\})", cleaned, re.S)
        if brace:
            cleaned = brace.group(1)
    return json.loads(cleaned)


class AnswerGenerator:
    """Generates structured, cited financial answers from retrieved evidence."""

    def __init__(self, llm_client: Optional[LLMClient] = None) -> None:
        self.llm_client = llm_client or LLMClient()

    def generate(
        self,
        question: str,
        passages: List[RetrievedPassage],
        llm_only: bool = False,
    ) -> GeneratedAnswer:
        """Generate a structured answer using retrieved passages (or no context for LLM-only)."""
        t0 = time.perf_counter()

        if llm_only:
            resp = self.llm_client.generate(
                system_prompt=LLM_ONLY_SYSTEM_PROMPT,
                user_prompt=f"QUESTION: {question}",
            )
            return self._parse_response(resp, default_latency_ms=(time.perf_counter() - t0) * 1000.0)

        if not passages:
            return GeneratedAnswer(
                answer="Insufficient supporting evidence: no relevant passages were retrieved.",
                insufficient_evidence=True,
                uncertainty_notes=["Empty retrieval result."],
                model=self.llm_client.model,
                provider=self.llm_client.provider,
                latency_ms=(time.perf_counter() - t0) * 1000.0,
            )

        context_str = format_evidence_context(passages)
        user_prompt = build_generation_user_prompt(question, context_str)
        resp = self.llm_client.generate(
            system_prompt=GENERATION_SYSTEM_PROMPT,
            user_prompt=user_prompt,
        )
        return self._parse_response(
            resp, default_latency_ms=(time.perf_counter() - t0) * 1000.0
        )

    def _parse_response(
        self, resp: LLMResponse, default_latency_ms: float
    ) -> GeneratedAnswer:
        parse_err: Optional[str] = None
        try:
            data = _extract_json_payload(resp.content)
            claims = []
            for item in data.get("numerical_claims", []) or []:
                if isinstance(item, dict):
                    claims.append(ClaimedNumber(**item))
            return GeneratedAnswer(
                answer=str(data.get("answer") or "").strip(),
                numerical_claims=claims,
                evidence_ids=[str(e) for e in (data.get("evidence_ids") or [])],
                calculation_steps=[str(s) for s in (data.get("calculation_steps") or [])],
                uncertainty_notes=[str(n) for n in (data.get("uncertainty_notes") or [])],
                insufficient_evidence=bool(data.get("insufficient_evidence", False)),
                model=resp.model,
                provider=resp.provider,
                prompt_tokens=resp.prompt_tokens,
                completion_tokens=resp.completion_tokens,
                total_tokens=resp.total_tokens,
                estimated_cost_usd=resp.estimated_cost_usd,
                latency_ms=resp.latency_ms or default_latency_ms,
            )
        except Exception as exc:
            parse_err = f"Invalid structured JSON from LLM: {exc}"
            logger.warning("%s", parse_err)
            # Keep raw answer text so verification layer can still inspect any numbers!
            cited = re.findall(r"\[([a-zA-Z0-9_]+_p\d+_c\d+)\]", resp.content)
            return GeneratedAnswer(
                answer=resp.content.strip(),
                evidence_ids=list(dict.fromkeys(cited)),
                uncertainty_notes=[parse_err],
                insufficient_evidence=False,
                model=resp.model,
                provider=resp.provider,
                prompt_tokens=resp.prompt_tokens,
                completion_tokens=resp.completion_tokens,
                total_tokens=resp.total_tokens,
                estimated_cost_usd=resp.estimated_cost_usd,
                latency_ms=resp.latency_ms or default_latency_ms,
                parse_error=parse_err,
            )

