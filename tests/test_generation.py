"""Tests for prompts, structured generation, error handling, retries, and decomposition."""

from types import SimpleNamespace
from unittest.mock import MagicMock

import httpx
import pytest
from openai import APITimeoutError

from config.settings import Settings
from generation.generator import AnswerGenerator, format_evidence_context
from generation.llm_client import LLMClient, LLMConfigurationError
from generation.prompts import GENERATION_SYSTEM_PROMPT, build_generation_user_prompt
from generation.query_decomposer import QueryDecomposer
from retrieval.index_manager import IndexManager


def test_missing_api_key_raises_configuration_error(isolated_settings: Settings):
    isolated_settings.llm_provider = "openai"
    isolated_settings.llm_api_key = None
    with pytest.raises(LLMConfigurationError):
        LLMClient(settings=isolated_settings)


def test_prompt_construction_includes_evidence_id(indexed_manager: IndexManager):
    passages = indexed_manager.retrieve("operating income 2024", top_k=2).passages
    ctx = format_evidence_context(passages)
    assert "[EVIDENCE_ID:" in ctx
    prompt = build_generation_user_prompt("What was operating income in 2024?", ctx)
    assert "QUESTION:" in prompt
    assert "Never invent" in GENERATION_SYSTEM_PROMPT or "NEVER invent" in GENERATION_SYSTEM_PROMPT


def test_structured_output_parsing_and_invalid_json_handling(indexed_manager: IndexManager):
    passages = indexed_manager.retrieve("operating income 2024", top_k=2).passages
    mock_client = MagicMock(spec=LLMClient)
    mock_client.provider = "openai"
    mock_client.model = "gpt-4o-mini"

    # Case 1: Markdown-fenced JSON response
    mock_client.generate.return_value = SimpleNamespace(
        content='```json\n{"answer": "Operating income in 2024 was $123,216 million.", "numerical_claims": [{"metric": "operating income", "value": 123216, "unit": "million", "period": "2024"}], "evidence_ids": ["ev1"], "calculation_steps": [], "uncertainty_notes": [], "insufficient_evidence": false}\n```',
        model="gpt-4o-mini",
        provider="openai",
        prompt_tokens=100,
        completion_tokens=40,
        total_tokens=140,
        estimated_cost_usd=0.0001,
        latency_ms=25.0,
    )
    gen = AnswerGenerator(llm_client=mock_client)
    out = gen.generate("What was operating income in 2024?", passages)
    assert out.parse_error is None
    assert "123,216" in out.answer
    assert len(out.numerical_claims) == 1

    # Case 2: Invalid non-JSON response does not crash and records parse_error
    mock_client.generate.return_value = SimpleNamespace(
        content="Operating income was $123,216 million [acme_p1_c0001].",
        model="gpt-4o-mini",
        provider="openai",
        prompt_tokens=50,
        completion_tokens=15,
        total_tokens=65,
        estimated_cost_usd=None,
        latency_ms=10.0,
    )
    bad = gen.generate("What was operating income in 2024?", passages)
    assert bad.parse_error is not None
    assert "123,216" in bad.answer
    assert "acme_p1_c0001" in bad.evidence_ids


def test_timeout_retry_behavior(isolated_settings: Settings):
    isolated_settings.llm_provider = "openai"
    isolated_settings.llm_api_key = "sk-test-dummy"
    isolated_settings.llm_max_retries = 2

    client = LLMClient(settings=isolated_settings)
    req = httpx.Request("POST", "https://api.openai.com/v1/chat/completions")
    ok_resp = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content='{"answer": "ok"}'))],
        usage=SimpleNamespace(prompt_tokens=10, completion_tokens=5, total_tokens=15),
    )
    mock_create = MagicMock(side_effect=[APITimeoutError(request=req), ok_resp])
    client._client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=mock_create))
    )

    res = client.generate("sys", "user")
    assert res.content == '{"answer": "ok"}'
    assert mock_create.call_count == 2


def test_query_decomposition_simple_vs_complex(indexed_manager: IndexManager):
    decomposer = QueryDecomposer()
    simple_plan = decomposer.decompose("What was total net sales in 2024?")
    assert simple_plan.is_complex is False
    assert len(simple_plan.sub_questions) == 1

    complex_plan = decomposer.decompose(
        "What was the percentage change in operating income between 2023 and 2024?"
    )
    assert complex_plan.is_complex is True
    assert len(complex_plan.sub_questions) >= 2

    plan, passages, _ = decomposer.retrieve_with_decomposition(
        "Which segment contributed the largest increase in net sales between 2023 and 2024?",
        indexed_manager,
        top_k=5,
    )
    assert plan.is_complex is True
    assert len(passages) > 0
