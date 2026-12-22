"""A reply reaches the user and the conversation as the model wrote it (FEP-0053)."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from victor.agent.tool_calling.registry import ToolCallingAdapterRegistry

from .parity_harness import (
    _FOOTER_RE,
    ScriptedProvider,
    TurnScript,
    build_streaming_orchestrator,
)

pytestmark = [pytest.mark.integration, pytest.mark.agents]

CODE = "```python\nresult = client.fetch(url, timeout=30, retries=3)\n```"
# The old clean-up damaged every one of these.
REPLIES = {
    "shell block": "Run:\n\n```bash\ngit status\ncat README.md\nls src\n```\n\nThen commit.",
    "only listed commands": "Run:\n\n```bash\ncat a.py\ncat b.py\nls src\n```",
    "call example": '{"name": "read", "arguments": {"path": "a.py"}}',
    "tag in prose": "Use the tag <function> in the XML file.",
    "call in prose": 'To save it, use write(path="notes.txt", content="hi") in your script.',
    "same code twice": f"Before:\n\n{CODE}\n\nThe call stays the same:\n\n{CODE}\n\nDone.",
    "words that looked broken": "JSON parsing is slow. Do NOT delete it.",
}


def _build(*replies):
    provider = ScriptedProvider([TurnScript(content=reply) for reply in replies])
    orch = build_streaming_orchestrator(provider, tool_names=["read", "write"])
    orch.provider_name = "openai"  # a vendor that labels every part of a reply
    return orch


async def _streamed(orch, message):
    parts = [chunk.content or "" async for chunk in orch.stream_chat(message)]
    return "".join(part for part in parts if not _FOOTER_RE.search(part))


async def _buffered(orch, message):
    return (await orch.chat(message)).content


def _stored_answers(orch):
    return [m.content for m in orch.conversation.messages if m.role == "assistant"]


@pytest.mark.parametrize("ask", [_buffered, _streamed], ids=["buffered", "streamed"])
@pytest.mark.parametrize("reply", REPLIES.values(), ids=REPLIES)
async def test_the_reply_is_kept_and_runs_nothing(ask, reply):
    orch = _build(reply)

    assert (await ask(orch, "What does this do?")).strip() == reply
    assert reply in _stored_answers(orch)
    assert orch._parity_tool_log == []


async def test_code_shown_earlier_can_be_shown_again():
    """A later answer lost its code because an earlier answer had shown the same code."""
    first, second = f"Here it is:\n\n{CODE}", f"To repeat the final call:\n\n{CODE}"
    orch = _build(first, second)

    assert (await _streamed(orch, "How do I fetch this?")).strip() == first
    assert (await _streamed(orch, "What was the call again?")).strip() == second


async def test_the_old_clean_up_can_be_restored():
    orch = _build(REPLIES["shell block"])
    orch.settings.tools.typed_replies = "off"

    assert "README.md" not in await _streamed(orch, "What does this do?")


async def test_a_change_of_provider_changes_the_rule():
    """The parser of the previous provider stayed in use after a switch."""
    from victor.agent.services.provider_management_runtime import ProviderManagementRuntime

    orch = _build("ok")
    before = orch.sanitizer.keeps_text
    manager = orch._provider_manager
    for name, kept in (("ollama", False), ("openai", True)):
        adapter = ToolCallingAdapterRegistry.get_adapter(name, "some-model")
        orch.provider_name = name
        switched = SimpleNamespace(capabilities=manager.capabilities, tool_adapter=adapter)
        ProviderManagementRuntime._resync_model_derived_state(
            orch, SimpleNamespace(_provider_manager=switched)
        )
        assert orch.tool_adapter is adapter and orch.sanitizer.keeps_text is kept
    assert before is True


@pytest.mark.parametrize("hide_reasoning", [True, False])
async def test_a_reasoning_tag_in_the_answer_is_shown_as_text(hide_reasoning):
    """The display took everything after the tag for reasoning and left the answer blank."""
    from victor.ui.rendering.handler import stream_response

    reply = "Put it in a <think> tag, then answer.\n\n<think>plan</think> is an example."
    shown, thoughts = [], []
    renderer = MagicMock()
    renderer.on_content.side_effect = shown.append
    renderer.on_thinking_content.side_effect = thoughts.append
    renderer.finalize.side_effect = lambda: "".join(shown)

    await stream_response(
        _build(reply), "What does this do?", renderer, suppress_thinking=hide_reasoning
    )

    assert reply in "".join(shown) and thoughts == []


async def test_the_first_line_keeps_its_indentation():
    reply = "    def f():\n        return 1"
    orch = _build(reply)

    assert (await _streamed(orch, "What does this do?")).rstrip() == reply


async def test_the_same_answer_to_a_new_question_is_shown():
    orch = _build("Yes, that is right.", "Yes, that is right.")

    assert (await _streamed(orch, "Is two even?")).strip() == "Yes, that is right."
    assert (await _streamed(orch, "Is four even?")).strip() == "Yes, that is right."


async def test_text_repeated_before_the_next_tool_is_shown_once_and_recorded_twice():
    def step(number, tool):
        call = {"id": f"c{number}", "name": tool, "arguments": {"path": "a.py", "content": "x"}}
        return TurnScript(content="Let me look at the file now.", tool_calls=[call])

    provider = ScriptedProvider(
        [step(1, "read"), step(2, "write"), TurnScript(content="The file is fine.")]
    )
    orch = build_streaming_orchestrator(provider, tool_names=["read", "write"])
    orch.provider_name = "openai"

    shown = await _streamed(orch, "Read a.py, then write it back.")

    assert shown.count("Let me look at the file now.") == 1 and "The file is fine." in shown
    assert orch._parity_tool_log == ["read", "write"]
    recorded = [m for m in orch.conversation.messages if m.role == "assistant" and m.tool_calls]
    assert [m.content for m in recorded] == ["Let me look at the file now."] * 2


async def test_a_planned_reply_is_shown_as_written_too():
    from victor.core.provider_messages import VERBATIM_METADATA_KEY, CompletionResponse

    orch = _build("unused")
    service = orch._chat_service
    service._route_to_planner = lambda *args, **kwargs: True
    service._planning_handler = AsyncMock(
        return_value=CompletionResponse(content="Use a <think> tag, then answer.")
    )

    (chunk,) = [chunk async for chunk in service.stream_chat("Plan it")]

    assert chunk.metadata[VERBATIM_METADATA_KEY] is True
