"""Calibration distinguishes disagreement, abstention and upstream outages."""

import asyncio
import json

import pytest
from victor.framework.review import ReviewerSpec
from victor.providers.base import CompletionResponse
from scripts.qualify_board_modes import qualify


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


async def test_cancellation_propagates():
    async def ask(*args):
        raise asyncio.CancelledError

    with pytest.raises(asyncio.CancelledError):
        await qualify([ReviewerSpec("anthropic", "a"), ReviewerSpec("openai", "b")], ask=ask)
