"""A reply reaches the user and the conversation as the model wrote it (FEP-0053)."""

from __future__ import annotations

import pytest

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
    return build_streaming_orchestrator(provider, tool_names=["read", "write"])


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
    orch = _build("ok")
    assert orch.sanitizer.keeps_text is True

    orch.provider_name = "ollama"
    assert orch.sanitizer.keeps_text is False


async def test_the_same_answer_to_a_new_question_is_shown():
    orch = _build("Yes, that is right.", "Yes, that is right.")

    assert (await _streamed(orch, "Is two even?")).strip() == "Yes, that is right."
    assert (await _streamed(orch, "Is four even?")).strip() == "Yes, that is right."
