"""Calibration distinguishes disagreement, abstention and upstream outages."""

import asyncio
import json

import pytest
from victor.framework.review import ReviewerSpec
from victor.providers.base import CompletionResponse
from scripts.qualify_board_modes import qualify


async def test_single_glm_probe_is_not_a_review_board():
    from victor.framework.evidence_board import parse_board_routes, validate_panel

    specs = parse_board_routes(["zai:glm-5.3"])

    async def ask(spec, prompt):
        return CompletionResponse(model=spec.model, content="A")

    (row,) = await qualify(specs, ask=ask)
    assert row["correct"] + row["incorrect"] == 5
    with pytest.raises(ValueError):
        validate_panel(specs)
    with pytest.raises(ValueError):
        await qualify([ReviewerSpec("unknown", "bad")], ask=ask)


async def test_fixed_corpus_and_provenance():
    async def ask(spec, prompt):
        assert "password" not in prompt
        if spec.provider == "openai":
            raise RuntimeError("password")
        return CompletionResponse(model=spec.model, content="A")

    result = await qualify([ReviewerSpec("anthropic", "a"), ReviewerSpec("openai", "b")], ask=ask)
    assert all(
        set(row["cases"]) == {"build", "review", "plan", "explore", "delegate"} for row in result
    )
    assert 0 < result[0]["correct"] < 5
    assert result[1]["unavailable"] == 1 and result[1]["not_run"] == 4
    assert "password" not in json.dumps(result)


@pytest.mark.parametrize("kind", ["truncated", "tool", "model", "prose"])
async def test_invalid_answer_not_scored(kind):
    async def ask(spec, prompt):
        return CompletionResponse(
            model="wrong" if kind == "model" else spec.model,
            stop_reason="length" if kind == "truncated" else "stop",
            content="A plus B" if kind == "prose" else "A",
            tool_calls=[{}] if kind == "tool" else None,
        )

    result = await qualify([ReviewerSpec("anthropic", "a"), ReviewerSpec("openai", "b")], ask=ask)
    assert all(row["invalid"] == 5 and row["correct"] == 0 for row in result)


async def test_auth_failure_is_not_a_model_decision():
    from victor.core.errors import ProviderError

    async def ask(*args):
        raise ProviderError("private value", provider="test", status_code=401)

    result = await qualify([ReviewerSpec("anthropic", "a"), ReviewerSpec("openai", "b")], ask=ask)
    assert result[0]["failure_kind"] == "authentication"
    assert result[0]["not_run"] == 4
    assert "private value" not in json.dumps(result)


async def test_cancellation_propagates():
    async def ask(*args):
        raise asyncio.CancelledError

    with pytest.raises(asyncio.CancelledError):
        await qualify([ReviewerSpec("anthropic", "a"), ReviewerSpec("openai", "b")], ask=ask)
