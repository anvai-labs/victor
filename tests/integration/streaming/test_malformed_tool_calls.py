"""A malformed tool call runs nothing, and the model is told why (FEP-0053)."""

from __future__ import annotations

import json
from unittest.mock import patch

import pytest

from victor.framework import agentic_loop_executor
from victor.providers.openai_compat import build_openai_messages
from victor.providers.tool_call_reader import finish_tool_calls

from .parity_harness import (
    ScriptedProvider,
    TurnScript,
    build_streaming_orchestrator,
    capture_buffered_transcript,
    capture_transcript,
)

pytestmark = [pytest.mark.integration, pytest.mark.agents]

READ = {"id": "call_read", "name": "read", "arguments": '{"path": "a.py"}'}


class _RecordingProvider(ScriptedProvider):
    """Keep the messages of every request."""

    def __init__(self, turns):
        super().__init__(turns)
        self.requests = []

    async def chat(self, messages, **kwargs):
        self.requests.append(list(messages))
        return await super().chat(messages, **kwargs)

    async def stream(self, messages, **kwargs):
        self.requests.append(list(messages))
        async for chunk in super().stream(messages, **kwargs):
            yield chunk


@pytest.mark.parametrize("stategraph", [False, True], ids=["standard", "stategraph"])
@pytest.mark.parametrize(
    "capture", [capture_buffered_transcript, capture_transcript], ids=["buffered", "streamed"]
)
@pytest.mark.parametrize(
    ("write", "reason", "told"),
    [
        ('{"path": "b.py", "text":', "tool_calls", "complete JSON"),
        ('{"path": "b.py", "path": "c.py"}', "tool_calls", "appears twice"),
        ('{"path": "b.py"}', "length", "cut off"),
    ],
    ids=["unfinished", "duplicate key", "cut off reply"],
)
async def test_no_call_of_the_reply_runs(capture, stategraph, write, reason, told):
    calls = finish_tool_calls(
        [READ, {"id": "call_write", "name": "write", "arguments": write}], reason
    )
    provider = _RecordingProvider(
        [TurnScript(tool_calls=calls), TurnScript(content="The answer is 42.")]
    )
    orch = build_streaming_orchestrator(provider, tool_names=["read", "write"])
    with patch.object(
        agentic_loop_executor, "use_stategraph_executor", lambda _executor=None: stategraph
    ):
        transcript = await capture(orch, "Read a.py, then write b.py")

    assert transcript.error is None
    assert transcript.tool_calls == []  # neither tool ran
    assert "42" in transcript.content

    # The next request answers both calls, and carries none of Victor's own marks.
    sent = build_openai_messages(provider.requests[1])
    assert "_invalid" not in json.dumps(sent) and "_error" not in json.dumps(sent)
    asked = [call["id"] for message in sent for call in message.get("tool_calls") or ()]
    answers = {m["tool_call_id"]: str(m["content"]) for m in sent if m["role"] == "tool"}
    assert asked == ["call_read", "call_write"] and set(answers) == set(asked)
    assert told in answers["call_write"]
    # It is asked to send the calls again, so it must not also be told to stop.
    assert "no longer making progress" not in json.dumps(sent)
    assert "'retryable': False" not in json.dumps(sent)
    stored = [m.tool_calls for m in orch.conversation.messages if m.tool_calls]
    assert stored and not any(key.startswith("_") for c in stored for x in c for key in x)


@pytest.mark.parametrize(
    "capture", [capture_buffered_transcript, capture_transcript], ids=["buffered", "streamed"]
)
@pytest.mark.parametrize("stategraph", [False, True], ids=["standard", "stategraph"])
async def test_a_model_that_never_gets_it_right_still_leaves_an_answer(capture, stategraph):
    call = {"id": "call_write", "name": "write", "arguments": "{"}
    provider = _RecordingProvider([TurnScript(tool_calls=finish_tool_calls([call]))] * 20)
    orch = build_streaming_orchestrator(provider, tool_names=["read", "write"])
    with patch.object(
        agentic_loop_executor, "use_stategraph_executor", lambda _executor=None: stategraph
    ):
        transcript = await capture(orch, "Write b.py")

    assert transcript.tool_calls == []
    assert "could not finish" in transcript.content and "write: The arguments" in transcript.content
    assert "Send the call again" not in transcript.content  # advice for the model
    assert len(provider.requests) == 3  # the report is not written by the model
    assert "could not finish" in orch.conversation.messages[-1].content


async def test_a_refused_call_is_not_recorded_as_executed():
    from victor.agent.services.tool_execution_runtime import ToolExecutionRuntime
    from victor.agent.streaming.context import StreamingChatContext

    calls = finish_tool_calls([{"id": "c", "name": "write", "arguments": "{"}])
    provider = ScriptedProvider([TurnScript(tool_calls=calls), TurnScript(content="42.")])
    orch = build_streaming_orchestrator(provider, tool_names=["read", "write"])
    with patch.object(StreamingChatContext, "record_executed_tool_name") as record:
        await capture_transcript(orch, "Write b.py")

    record.assert_not_called()
    assert ToolExecutionRuntime._first_write_tool_call(calls) is None
