"""Evidence is checked locally, not by an LLM chair."""

import asyncio
import json

import pytest

from victor.framework.evidence_board import run_board
from victor.framework.review import ReviewerSpec
from victor.providers.base import CompletionResponse

PANEL = [ReviewerSpec("openai", "a"), ReviewerSpec("anthropic", "b")]
PACKET = json.dumps(
    {
        "stage": "review",
        "subject": "commit 123",
        "criteria": {"C1": "passes tests"},
        "sources": {"ci": "pytest: 42 passed"},
    }
)


@pytest.mark.parametrize(
    "bad",
    [
        PACKET.replace('"stage":', '"stage":"plan","stage":'),
        PACKET.replace('"review"', '"execute"'),
        PACKET.replace('"C1"', '"invalid key"'),
        PACKET.replace("pytest: 42 passed", "  "),
        PACKET + " " * 65536,
    ],
)
async def test_reject_bad_packet_before_any_call(bad):
    with pytest.raises(ValueError):
        await run_board(bad, PANEL, ask=lambda *_: pytest.fail("invoked"))


def vote(status="support", quote="42 passed"):
    return json.dumps(
        {
            "analysis": "tests pass",
            "checks": {
                "C1": {"status": status, "source": "ci", "quote": quote, "reason": "test count"}
            },
        }
    )


@pytest.mark.parametrize(
    "reply, expected",
    [
        (vote(), "APPROVE"),
        (vote("oppose"), "REQUEST_CHANGES"),
        (vote("unknown"), "INCOMPLETE"),
        (vote(quote="43 passed"), "INCOMPLETE"),
        (vote().replace("C1", "C2"), "INCOMPLETE"),
        (vote().replace('"status":', '"status":"oppose","status":'), "INCOMPLETE"),
        ("not json", "INCOMPLETE"),
        (f"```json\n{vote()}\n```", "INCOMPLETE"),
        (RuntimeError("secret"), "INCOMPLETE"),
    ],
)
async def test_no_majority_override(reply, expected):
    prompts = []

    async def ask(spec, prompt):
        prompts.append(prompt)
        if spec == PANEL[1] and isinstance(reply, Exception):
            raise reply
        return CompletionResponse(model=spec.model, content=reply if spec == PANEL[1] else vote())

    result = await run_board(PACKET, PANEL, ask=ask)
    assert result["verdict"] == expected
    assert len(set(prompts)) == 2
    assert all("no Markdown" in prompt for prompt in prompts)
    assert all(
        prompt.endswith('Begin your response immediately with {"analysis":') for prompt in prompts
    )
    assert len(result["members"]) == 2
    assert "secret" not in json.dumps(result)


@pytest.mark.parametrize(
    "second",
    [ReviewerSpec("openai", "b"), ReviewerSpec("anthropic", "a"), ReviewerSpec("zhipu", "b")],
)
async def test_reject_duplicate_routes_before_call(second):
    first = ReviewerSpec("zai", "a") if second.provider == "zhipu" else PANEL[0]
    with pytest.raises(ValueError):
        await run_board(PACKET, [first, second], ask=lambda *_: pytest.fail("invoked"))


@pytest.mark.parametrize("stage", ["plan", "explore"])
async def test_options_are_not_approval(stage):
    async def ask(spec, prompt):
        return CompletionResponse(model=spec.model, content=vote())

    result = await run_board(PACKET.replace('"review"', json.dumps(stage)), PANEL, ask=ask)
    assert result["verdict"] == "CANDIDATES"


@pytest.mark.parametrize(
    "change", [{"model": "other"}, {"stop_reason": "length"}, {"tool_calls": [{}]}]
)
async def test_inconsistent_completion_cannot_vote(change):
    async def ask(spec, prompt):
        return CompletionResponse(model=spec.model, content=vote()).model_copy(update=change)

    assert (await run_board(PACKET, PANEL, ask=ask))["verdict"] == "INCOMPLETE"


@pytest.mark.parametrize(
    "code,reason",
    [
        (401, "authentication"),
        (403, "permission"),
        (429, "rate_limit"),
        (502, "upstream"),
        (None, "provider"),
    ],
)
async def test_classify_without_exposing_provider_body(code, reason):
    from victor.core.errors import ProviderError

    async def ask(*args):
        raise ProviderError("private body", provider="test", status_code=code)

    report = await run_board(PACKET, PANEL, ask=ask)
    assert report["verdict"] == "INCOMPLETE"
    assert all(m["failure_kind"] == reason for m in report["members"])
    assert "private body" not in json.dumps(report)


async def test_unpinned_markdown_reports_format_error():
    async def ask(spec, prompt):
        return CompletionResponse(model=spec.model, content=f"```json\n{vote()}\n```")

    report = await run_board(PACKET, PANEL, ask=ask)
    assert report["verdict"] == "INCOMPLETE"
    assert report["members"][0]["failure_kind"] == "unexpected_fence"


async def test_profile_routes_preserve_account_and_coding_endpoint(monkeypatch):
    from types import SimpleNamespace
    from unittest.mock import AsyncMock, Mock
    from victor.framework.evidence_board import _ask, parse_board_routes

    settings = Mock()
    extras = {"coding_plan": True, "gateway": None}
    settings.load_profiles.return_value = {
        "coding": SimpleNamespace(
            provider="zai", model="glm-5.3", account="named", __pydantic_extra__=extras
        )
    }
    settings.get_provider_settings.return_value = {"coding_plan": True}
    monkeypatch.setattr("victor.config.settings.load_settings", lambda: settings)
    client = AsyncMock()
    create = Mock(return_value=client)
    monkeypatch.setattr("victor.framework.evidence_board.ProviderRegistry.create", create)
    specs = parse_board_routes(["@coding", "anthropic:haiku"])
    assert specs[0].model == "glm-5.3"
    await _ask(specs[0], "synthetic")
    settings.get_provider_settings.assert_called_once_with("zai", extras, account_name="named")
    create.assert_called_once_with("zai", coding_plan=True)
    client.close.assert_awaited_once()
    with pytest.raises(ValueError):
        parse_board_routes(["@missing", "anthropic:haiku"])
    create.assert_called_once()


async def test_timeout_cannot_be_suppressed_by_transport():
    async def ask(spec, prompt):
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            return CompletionResponse(model=spec.model, content=vote())

    assert (await run_board(PACKET, PANEL, ask=ask, timeout_seconds=1))["verdict"] == "INCOMPLETE"


async def test_caller_cancellation_propagates():
    started = asyncio.Event()

    async def ask(spec, prompt):
        started.set()
        await asyncio.Event().wait()

    task = asyncio.create_task(run_board(PACKET, PANEL, ask=ask))
    await started.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task


async def test_timeout_preserves_blocker_and_cleans_pending_member():
    closed = asyncio.Event()

    async def ask(spec, prompt):
        if spec == PANEL[0]:
            return CompletionResponse(model=spec.model, content=vote("oppose"))
        try:
            await asyncio.Event().wait()
        finally:
            closed.set()

    result = await run_board(PACKET, PANEL, ask=ask, timeout_seconds=1)
    assert closed.is_set()
    assert result["verdict"] == "REQUEST_CHANGES"
