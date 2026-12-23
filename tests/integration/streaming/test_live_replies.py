"""An app that asks sees replies while they are written, unless a reply policy applies."""

import asyncio
import contextlib
import contextvars
from unittest.mock import patch

import pytest

from victor.agent.metrics_collector import MetricsCollector
from victor.agent.policies import (
    BlockPatternPolicy,
    MessagePolicyGate,
    Phase,
    PolicyEngine,
    RedactContentPolicy,
)
from victor.config.agentic_loop_settings import AgenticLoopSettings
from victor.core.errors import ProviderConnectionError
from victor.framework import agentic_loop_executor
from victor.framework._internal import stream_with_events
from victor.framework.agentic_loop import AgenticLoopConfig
from victor.framework.client import _to_stream_event
from victor.framework.wire_events import stream_wire_events
from victor.core.provider_messages import REPLY_METADATA_KEY, StreamChunk

from .parity_harness import ScriptedProvider, TurnScript, build_streaming_orchestrator

pytestmark = [pytest.mark.integration, pytest.mark.agents]

REPLY = "The function subtracts the second number, so it needs a plus sign instead."
QUESTION = "Explain briefly why the sum is wrong."


class _WordProvider(ScriptedProvider):
    """Send each scripted reply word by word; optionally wait or fail half way."""

    def __init__(
        self, *replies, wait_half_way=False, drops=0, reasoning="", stop_reason="stop", tools=()
    ):
        super().__init__([TurnScript(content=reply) for reply in replies])
        self.half_way = asyncio.Event() if wait_half_way else None
        self.drops, self.calls, self.closed = drops, 0, 0
        self.reasoning, self.stop_reason, self.tools = reasoning, stop_reason, tools

    async def stream(self, *args, **kwargs):
        self.calls += 1
        fail = self.calls <= self.drops
        words = self._turns[min(self.turn_index, len(self._turns) - 1)].content.split(" ")
        try:
            if self.reasoning:
                yield StreamChunk(metadata={"reasoning_content": self.reasoning})
            for index, word in enumerate(words):
                if index == len(words) // 2:
                    if fail:
                        raise ProviderConnectionError("dropped")
                    if self.half_way is not None:
                        await self.half_way.wait()
                yield StreamChunk(content=word if index == 0 else f" {word}")
            turn, self.turn_index = self.turn_index, self.turn_index + 1
            calls = None
            if turn < len(self.tools):
                calls = [
                    {
                        "id": f"c{turn}",
                        "name": self.tools[turn],
                        "arguments": {"path": f"{turn}.py"},
                    }
                ]
            yield StreamChunk(stop_reason=self.stop_reason, tool_calls=calls, is_final=True)
        finally:
            self.closed += 1


@pytest.fixture(params=[False, True], ids=["standard", "stategraph"], autouse=True)
def executor(request):
    with patch.object(
        agentic_loop_executor, "use_stategraph_executor", lambda _executor=None: request.param
    ):
        yield


def _build(provider, *policies, tools=None):
    """An agent of a vendor that labels every part of a reply."""
    if not policies:
        orch = build_streaming_orchestrator(provider, tools)
    else:
        gate = MessagePolicyGate(PolicyEngine(list(policies)))
        with patch(
            "victor.agent.factory.coordination_builders.build_message_policy_gate",
            return_value=gate,
        ):
            orch = build_streaming_orchestrator(provider, tools)
    orch.provider_name = "openai"
    return orch


async def _chunks(orch, message=QUESTION, **options):
    options.setdefault("live_replies", True)
    return [chunk async for chunk in orch.stream_chat(message, **options)]


def _reply_events(chunks):
    return [
        {**(chunk.metadata or {})[REPLY_METADATA_KEY], "text": chunk.content}
        for chunk in chunks
        if REPLY_METADATA_KEY in (chunk.metadata or {})
    ]


def _shape(events):
    """Event names, with a run of deltas counted once."""
    names = [event["event"] for event in events]
    return [
        name for i, name in enumerate(names) if i == 0 or name != "delta" or names[i - 1] != name
    ]


def _stored(orch):
    return [m.content for m in orch.messages if m.role == "assistant"][-1]


async def test_text_arrives_while_the_model_is_still_writing():
    provider = _WordProvider(REPLY, wait_half_way=True)
    seen = ""
    async for chunk in _build(provider).stream_chat(QUESTION, live_replies=True):
        seen += chunk.content
        if "subtracts" in seen and not provider.half_way.is_set():
            provider.half_way.set()  # the model had not finished yet

    assert seen == REPLY


async def test_the_reply_is_closed_with_the_text_that_is_stored():
    orch = _build(_WordProvider(REPLY))
    events = _reply_events(await _chunks(orch))

    assert _shape(events) == ["start", "delta", "end"]
    assert len(events) > 5 and len({event["id"] for event in events}) == 1
    assert events[-1]["outcome"] == "completed"
    assert events[-1]["content"] == _stored(orch) == REPLY


async def test_an_app_that_does_not_ask_gets_each_reply_whole():
    chunks = await _chunks(_build(_WordProvider(REPLY)), live_replies=False)

    assert _reply_events(chunks) == []
    assert [chunk.content for chunk in chunks if chunk.content][0] == REPLY


async def test_the_setting_turns_live_text_off():
    orch = _build(_WordProvider(REPLY))
    orch.settings.agentic_loop = AgenticLoopSettings(live_replies="off")

    assert _reply_events(await _chunks(orch)) == []


async def test_a_vendor_whose_text_is_still_cleaned_up_waits():
    orch = _build(_WordProvider(REPLY))
    orch.provider_name = "ollama"

    assert _reply_events(await _chunks(orch)) == []


async def test_a_reply_policy_holds_everything_until_it_is_checked():
    orch = _build(
        _WordProvider(REPLY, reasoning="I plan a plus sign."), RedactContentPolicy(["plus sign"])
    )
    chunks = await _chunks(orch)

    assert _reply_events(chunks) == []
    assert "plus sign" not in "".join(f"{c.content}{c.metadata}" for c in chunks)
    assert chunks[0].content == REPLY.replace("plus sign", "[REDACTED]")


async def test_a_blocked_reply_shows_nothing():
    policy = BlockPatternPolicy(["plus sign"], phases={Phase.RESPONSE})
    seen = ""
    with pytest.raises(Exception, match="block|withheld|polic"):
        async for chunk in _build(_WordProvider(REPLY), policy).stream_chat(
            QUESTION, live_replies=True
        ):
            seen += chunk.content
    assert "function subtracts" not in seen


async def test_a_policy_on_the_users_message_does_not_hold_replies():
    policy = BlockPatternPolicy(["forbidden"], phases={Phase.REQUEST})
    assert len(_reply_events(await _chunks(_build(_WordProvider(REPLY), policy)))) > 5


async def test_a_retry_replaces_what_the_dropped_connection_left():
    provider = _WordProvider(REPLY, drops=1)
    orch = _build(provider)
    events = _reply_events(await _chunks(orch))

    assert provider.calls == 2
    assert _shape(events) == ["start", "delta", "end", "start", "delta", "end"]
    first = events[0]["id"]
    ends = [event for event in events if event["event"] == "end"]
    starts = [event for event in events if event["event"] == "start"]
    assert ends[0]["outcome"] == "failed" and "content" not in ends[0]
    assert starts[1]["replaces"] == first != starts[1]["id"]
    assert ends[1]["content"] == _stored(orch) == REPLY


async def test_a_reply_that_never_recovers_is_closed_as_failed():
    provider = _WordProvider(REPLY, drops=99)
    seen = []
    with contextlib.suppress(ProviderConnectionError):
        async for chunk in _build(provider).stream_chat(QUESTION, live_replies=True):
            seen.append(chunk)
    events = _reply_events(seen)
    starts = [event["id"] for event in events if event["event"] == "start"]
    ends = [event["id"] for event in events if event["event"] == "end"]
    assert starts == ends and len(starts) >= 2
    assert {e["outcome"] for e in events if e["event"] == "end"} == {"failed"}


async def test_reasoning_arrives_apart_from_the_text():
    events = await _chunks(_build(_WordProvider(REPLY, reasoning="Look at the operator.")))
    thoughts = [c for c in events if (c.metadata or {}).get("reasoning_content")]

    assert [c.metadata["reasoning_content"] for c in thoughts] == ["Look at the operator."]
    assert all(c.content == "" for c in thoughts)


async def test_a_cut_off_reply_is_marked_incomplete():
    provider = _WordProvider(REPLY, stop_reason="length")
    ends = [e for e in _reply_events(await _chunks(_build(provider))) if e["event"] == "end"]
    assert ends[0]["outcome"] == "incomplete" and ends[0]["content"] == REPLY


async def test_text_repeated_before_the_next_tool_is_taken_back():
    note = "Let me look at the file now."
    provider = _WordProvider(note, note, REPLY, tools=["read", "read"])
    orch = _build(provider, tools=["read"])
    ends = [e for e in _reply_events(await _chunks(orch)) if e["event"] == "end"]

    assert [e["content"] for e in ends] == [note, "", REPLY]


async def test_control_markers_are_never_shown():
    orch = _build(_WordProvider(REPLY + "\nVICTOR_TASK_DONE:: all done now"))
    events = _reply_events(await _chunks(orch))

    assert "VICTOR" not in "".join(e["text"] + e.get("content", "") for e in events)
    assert events[-1]["content"].endswith("all done now")


async def test_an_exact_answer_is_not_shown_early():
    orch = _build(_WordProvider("Sure, here is the word you want: READY"))
    assert _reply_events(await _chunks(orch, "Reply with exactly READY")) == []


async def test_closing_the_stream_half_way_stops_the_model():
    provider = _WordProvider(REPLY, wait_half_way=True)
    stream = _build(provider).stream_chat(QUESTION, live_replies=True)
    async for chunk in stream:
        if chunk.content:
            break
    await stream.aclose()
    assert provider.closed == 1


async def test_the_provider_only_runs_while_the_reader_waits():
    """Values the reader sets around each read, such as a sub-agent's session, must hold."""
    owner = contextvars.ContextVar("owner", default="parent")
    seen = []
    provider = _WordProvider(REPLY, drops=1)
    scripted = provider.stream

    async def stream(*args, **kwargs):
        seen.append(owner.get())
        async for chunk in scripted(*args, **kwargs):
            yield chunk

    provider.stream = stream
    chunks = _build(provider).stream_chat(QUESTION, live_replies=True)
    while True:
        token = owner.set("child")
        try:
            await anext(chunks)
        except StopAsyncIteration:
            break
        finally:
            owner.reset(token)
        await asyncio.sleep(0.01)

    assert seen == ["child", "child"]


class _Client:
    """The part of the framework client that turns chunks into events."""

    def __init__(self, orch):
        self.orch = orch

    async def stream(self, message, **options):
        async for event in stream_with_events(self.orch, message, **options):
            yield _to_stream_event(event)


def _check_replies_are_closed(wires):
    """One end per start, and nothing belongs to a reply that is not open."""
    open_id = None
    for wire in wires:
        if wire["event"] == "reply_start":
            assert open_id is None
            open_id = wire["reply_id"]
        elif wire["event"] == "reply_end":
            assert wire["reply_id"] == open_id
            open_id = None
        elif wire["event"] in ("content", "thinking", "error", "stream_end"):
            assert wire.get("reply_id") == open_id
    assert open_id is None


@pytest.mark.parametrize("after", [1, 2, 5, 14, 15])
async def test_cancelling_the_run_closes_the_reply(after):
    orch, wires = _build(_WordProvider(REPLY)), []
    async for wire in stream_wire_events(_Client(orch), QUESTION, live_replies=True):
        wires.append(wire)
        if sum("reply_id" in item for item in wires) == after:
            orch.request_cancellation()

    assert any(wire["event"] == "reply_start" for wire in wires)
    _check_replies_are_closed(wires)


async def test_running_out_of_time_closes_the_reply():
    prepare = AgenticLoopConfig.__post_init__

    def with_deadline(config):
        prepare(config)
        config.total_timeout = 2.0

    orch = _build(_WordProvider(REPLY, wait_half_way=True))
    with patch.object(AgenticLoopConfig, "__post_init__", with_deadline):
        wires = [w async for w in stream_wire_events(_Client(orch), QUESTION, live_replies=True)]

    ends = [wire for wire in wires if wire["event"] == "reply_end"]
    assert [wire["outcome"] for wire in ends] == ["failed"]
    assert any("deadline" in wire.get("message", "") for wire in wires)
    _check_replies_are_closed(wires)


async def test_an_exact_answer_with_context_in_front_is_not_shown_early():
    orch = _build(_WordProvider("Sure, here is the word you want: READY"))
    question = "Reply with exactly READY"
    events = [
        event
        async for event in stream_with_events(
            orch, f"File: a.txt\n\n{question}", response_prompt=question, live_replies=True
        )
    ]
    kinds = [event.type.value for event in events]
    assert "reply_start" not in kinds and "reply_end" not in kinds
    assert "".join(event.content for event in events if event.type.value == "content") == "READY"


async def test_the_first_text_is_timed_before_a_slow_reader_takes_it():
    orch, order = _build(_WordProvider(REPLY)), []
    with patch.object(MetricsCollector, "record_first_token", lambda _self: order.append("timed")):
        async for chunk in orch.stream_chat(QUESTION, live_replies=True):
            if chunk.content:
                order.append("read")
    assert order[:2] == ["timed", "read"]


async def test_the_wire_contract_lets_an_app_rebuild_the_stored_text():
    orch = _build(_WordProvider(REPLY, drops=1, reasoning="Look."))

    replies, order = {}, []
    async for wire in stream_wire_events(_Client(orch), QUESTION, live_replies=True):
        if wire["event"] == "reply_start":
            replies.pop(wire.get("replaces"), None)
            replies[wire["reply_id"]] = ""
        elif wire["event"] == "content":
            replies[wire["reply_id"]] += wire["content"]
        elif wire["event"] == "reply_end":
            replies[wire["reply_id"]] = wire.get("content", "")
        order.append(wire["event"])

    assert list(replies.values()) == [_stored(orch)] == [REPLY]
    assert order.count("reply_start") == order.count("reply_end") == 2
    assert "thinking" in order and order[-1] == "stream_end"


@pytest.mark.parametrize("patterns", [["plus sign"], []], ids=["reply policy", "no policy"])
async def test_a_sub_agent_follows_its_parents_reply_policy(patterns):
    from victor.agent.subagents.base import SubAgent, SubAgentConfig, SubAgentRole
    from victor.agent.subagents.protocols import SubAgentContextAdapter
    from victor.core.feature_flags import FeatureFlag, is_feature_enabled

    parent = _build(_WordProvider(REPLY))
    parent.settings.governance.enabled = True
    parent.settings.governance.redact_patterns = patterns
    config = SubAgentConfig(
        role=SubAgentRole.RESEARCHER,
        task="Look into it",
        allowed_tools=["read"],
        tool_budget=5,
        context_limit=50000,
    )
    with patch(
        "victor.core.feature_flags.is_feature_enabled",
        lambda flag, *args, **kwargs: (
            flag is FeatureFlag.USE_POLICY_ENGINE or is_feature_enabled(flag, *args, **kwargs)
        ),
    ):
        child = SubAgent(config, SubAgentContextAdapter(parent))._create_constrained_orchestrator()

    gate = child._message_policy_gate
    assert (gate is not None and gate.inspects_response()) is bool(patterns)
