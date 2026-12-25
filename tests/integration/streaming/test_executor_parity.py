# Copyright 2026 Vijaykumar Singh <vijay@anvaiops.com>
#
# Licensed under the Apache License, Version 2.0 (the "License").

"""Both loop executors must behave the same (FEP-0052 phase 1).

``test_run_stream_parity`` compares buffered with streamed runs on whichever
executor is the default. This battery pins the executor and compares the two.
"""

import asyncio
import re
from unittest.mock import AsyncMock, patch

import pytest

from victor.agent.services.turn_execution_runtime import TurnResult
from victor.agent.search_novelty import synthesize_nudge_message
from victor.agent.turn_policy import TurnDecision
from victor.core.errors import ProviderConnectionError
from victor.framework import agentic_loop_executor
from victor.framework.agentic_loop import AgenticLoop
from victor.framework.evaluation_nodes import EvaluationDecision, EvaluationResult
from victor.providers.base import CompletionResponse, StreamChunk
from victor.tools.base import ToolResult
from victor.runtime.context import resolve_execution_context

from .parity_harness import (
    SCENARIOS,
    ScriptedProvider,
    ScriptedTool,
    TurnScript,
    build_streaming_orchestrator,
    capture_buffered_transcript,
    capture_transcript,
)

pytestmark = [pytest.mark.integration, pytest.mark.agents]

CAPTURE = {"buffered": capture_buffered_transcript, "streamed": capture_transcript}


class _FailingProvider(ScriptedProvider):
    """Raise ``error`` for the first ``failures`` calls."""

    def __init__(self, error, failures):
        super().__init__([TurnScript(content="The answer is 42.")])
        self.error, self.failures, self.calls = error, failures, 0

    def _maybe_fail(self):
        self.calls += 1
        if self.calls <= self.failures:
            raise self.error

    async def chat(self, *args, **kwargs):
        self._maybe_fail()
        return await super().chat(*args, **kwargs)

    async def stream(self, *args, **kwargs):
        self._maybe_fail()
        async for chunk in super().stream(*args, **kwargs):
            yield chunk


async def _run(stategraph, mode, provider, message, **build):
    orch = build_streaming_orchestrator(provider, **build)
    with patch.object(
        agentic_loop_executor, "use_stategraph_executor", lambda _executor=None: stategraph
    ):
        return await CAPTURE[mode](orch, message)


@pytest.mark.parametrize("mode", CAPTURE)
@pytest.mark.parametrize("scenario", SCENARIOS, ids=[s.id for s in SCENARIOS])
async def test_executors_agree(scenario, mode):
    results = []
    for stategraph in (False, True):
        provider = ScriptedProvider(list(scenario.turns))
        transcript = await _run(
            stategraph,
            mode,
            provider,
            scenario.message,
            tool_names=scenario.tools,
            max_iterations=scenario.max_iterations,
            failing_tool_names=scenario.failing_tools,
        )
        results.append(
            (transcript.tool_calls, transcript.content, transcript.error, provider.offer_sizes)
        )

    assert results[0] == results[1]


@pytest.mark.parametrize("stategraph", [False, True], ids=["standard", "stategraph"])
async def test_a_dropped_connection_is_retried(stategraph):
    """One dropped connection used to end a streamed StateGraph run with an internal error."""
    provider = _FailingProvider(ProviderConnectionError("dropped"), failures=1)

    transcript = await _run(stategraph, "streamed", provider, "What is 6 times 7?")

    assert transcript.error is None
    assert "42" in transcript.content
    assert provider.calls == 2


@pytest.mark.parametrize("stategraph", [False, True], ids=["standard", "stategraph"])
async def test_an_unexpected_error_stops_the_run(stategraph):
    """It used to be shown as an answer and repeated for 61 model calls."""
    provider = _FailingProvider(ValueError("bug"), failures=1000)

    transcript = await _run(stategraph, "streamed", provider, "What is 6 times 7?")

    assert transcript.error == "ValueError: bug"
    assert transcript.content == ""
    assert provider.calls == 1


@pytest.mark.parametrize("stategraph", [False, True], ids=["standard", "stategraph"])
async def test_a_failed_buffered_run_is_not_reported_as_success(stategraph):
    """The graph's failure flag was ignored, so a crash looked like an empty success."""
    provider = _FailingProvider(ValueError("bug"), failures=1000)
    orch = build_streaming_orchestrator(provider)
    with patch.object(
        agentic_loop_executor, "use_stategraph_executor", lambda _executor=None: stategraph
    ):
        response = await orch.chat("What is 6 times 7?")

    assert (response.metadata or {}).get("agentic_loop_success") is False


class _Port:
    """A streaming ACT port that yields fixed chunks and records when it is closed."""

    def __init__(self, chunks=1, delay=0.0):
        self.chunks, self.delay, self.turns, self.closed = chunks, delay, 0, 0

    async def stream_turn_act(self, *, outcome, **_):
        self.turns += 1
        try:
            for index in range(self.chunks):
                yield StreamChunk(content=f"c{index}")
                await asyncio.sleep(self.delay)
            outcome.turn_result = _turn()
        finally:
            self.closed += 1


def _turn():
    return TurnResult(response=CompletionResponse(content="abc", role="assistant"))


def _loop(executor, decisions, port=None, max_iterations=60):
    """Build a loop whose evaluation returns ``decisions`` in order."""
    orch = build_streaming_orchestrator(ScriptedProvider([TurnScript(content="x")]))
    loop = AgenticLoop(
        orchestrator=None,
        execution_context=resolve_execution_context(orch),
        turn_executor=orch.turn_executor,
        runtime_intelligence=orch._runtime_intelligence,
        max_iterations=max_iterations,
        streaming_act_port=port,
        config={"executor": executor},
        enable_fulfillment_check=False,
    )
    remaining = iter(enumerate(decisions))

    async def evaluate(*_):
        # Changing scores: the older loop also stops a buffered run whose score is flat.
        turn, decision = next(remaining)
        return EvaluationResult(decision=decision, score=turn % 2 / 2, reason="scripted")

    loop._evaluate = evaluate
    # The scripted decision is final: the turn controller must not replace it.
    go_on = TurnDecision()
    loop._apply_turn_controller = lambda _action, evaluation, _state, **_kw: (evaluation, go_on)
    return loop, orch


@pytest.mark.parametrize("executor", ["standard", "stategraph"])
@pytest.mark.parametrize("decision", [EvaluationDecision.CONTINUE, EvaluationDecision.RETRY])
async def test_a_long_run_ends_by_its_own_limit(decision, executor):
    """The graph's node-visit limit used to end a 60-turn run after 31 turns."""
    decisions = [decision] * 40 + [EvaluationDecision.COMPLETE]

    port = _Port()
    loop, _ = _loop(executor, decisions, port)
    chunks = [chunk async for chunk in loop.run_streaming("q")]
    assert port.turns == 41
    assert chunks[-1].metadata["agentic_loop_success"] is True

    loop, orch = _loop(executor, decisions)
    with patch.object(orch.turn_executor, "execute_turn", AsyncMock(return_value=_turn())):
        assert (await loop.run("q")).success is True


async def test_the_graph_runs_past_100_turns_and_stops_at_its_limit():
    """A limit above 100 used to fail validation before the first model call."""
    decisions = [EvaluationDecision.CONTINUE] * 200

    port = _Port()
    loop, _ = _loop("stategraph", decisions, port, max_iterations=150)
    async for _chunk in loop.run_streaming("q"):
        pass
    assert port.turns == 150

    loop, orch = _loop("stategraph", decisions, max_iterations=150)
    with patch.object(orch.turn_executor, "execute_turn", AsyncMock(return_value=_turn())) as turn:
        result = await loop.run("q")
    assert turn.await_count == 150
    assert result.metadata["termination_reason"] == "max_iterations"


async def test_a_chat_with_a_limit_above_100_answers():
    """``--max-iterations 150`` ended in a validation error instead of an answer."""
    provider = ScriptedProvider([TurnScript(content="They fit together well.")])

    transcript = await _run(
        True,
        "streamed",
        provider,
        "Explain how every module in this project fits together.",
        max_iterations=150,
    )

    assert transcript.error is None
    assert "fit together" in transcript.content


@pytest.mark.parametrize("executor", ["standard", "stategraph"])
async def test_closing_a_stream_waits_for_its_turn_to_stop(executor):
    port = _Port(chunks=3, delay=30)
    loop, _ = _loop(executor, [EvaluationDecision.COMPLETE], port)

    stream = loop.run_streaming("q")
    async for _chunk in stream:
        break
    await stream.aclose()

    assert port.closed == 1


async def test_a_crashed_buffered_graph_run_reports_its_cause():
    loop, orch = _loop("stategraph", [])
    with patch.object(orch.turn_executor, "execute_turn", AsyncMock(side_effect=ValueError("bug"))):
        result = await loop.run("q")

    assert result.success is False
    assert "bug" in result.metadata["error"]


class _ListeningProvider(ScriptedProvider):
    """Remember what the model was sent on each call."""

    def __init__(self, turns):
        super().__init__(turns)
        self.sent, self.roles = [], []

    def _listen(self, messages):
        self.sent.append([message.content for message in messages])
        self.roles.append([message.role for message in messages])

    async def chat(self, messages, **kwargs):
        self._listen(messages)
        return await super().chat(messages, **kwargs)

    async def stream(self, messages, **kwargs):
        self._listen(messages)
        async for chunk in super().stream(messages, **kwargs):
            yield chunk


def _looks(*paths):
    call = {"name": "read", "arguments": {"path": "a.py"}}
    return [
        TurnScript(tool_calls=[{**call, "id": path, "arguments": {"path": path}}]) for path in paths
    ]


def _count(sent, text):
    return sum(text in content for content in sent)


@pytest.mark.parametrize("mode", CAPTURE)
@pytest.mark.parametrize("stategraph", [False, True], ids=["standard", "stategraph"])
async def test_the_model_reads_the_message_of_the_turn_controller(stategraph, mode):
    """The StateGraph loop worked the message out and dropped it."""
    provider = _ListeningProvider([*_looks("a.py", "b.py"), TurnScript(content="Both are fine.")])
    decisions = iter([TurnDecision(nudge_message="NUDGE-1", nudge_role="user")])

    with patch(
        "victor.agent.turn_policy.TurnEvaluationController.evaluate",
        lambda *_args, **_kwargs: next(decisions, TurnDecision()),
    ):
        await _run(stategraph, mode, provider, "Check a.py and b.py.", tool_names=["read"])

    assert [_count(sent, "NUDGE-1") for sent in provider.sent] == [0, 1, 1]


@pytest.mark.parametrize("mode", CAPTURE)
@pytest.mark.parametrize("stategraph", [False, True], ids=["standard", "stategraph"])
async def test_the_model_is_told_why_its_completion_was_refused(stategraph, mode):
    provider = _ListeningProvider([TurnScript(content="I fixed a.py. The task is complete.")])
    refused = EvaluationResult(
        decision=EvaluationDecision.RETRY,
        score=0.5,
        reason="no effect",
        metadata={"completion_without_effect": True, "expected_effect_class": "file edit"},
    )
    accepted = EvaluationResult(decision=EvaluationDecision.COMPLETE, score=1.0, reason="done")
    with patch.object(AgenticLoop, "_evaluate", AsyncMock(side_effect=[refused, accepted])):
        await _run(stategraph, mode, provider, "Fix a.py.", tool_names=["read"])

    told = [_count(sent, "no verifiable effect on record") for sent in provider.sent]
    assert told == [0, 1]


@pytest.mark.parametrize("mode", CAPTURE)
async def test_no_message_is_left_behind_after_the_last_iteration(mode):
    """No model turn follows that could read it, but it would stay in the conversation."""
    provider = _ListeningProvider(_looks("a.py", "b.py", "c.py", "d.py"))
    orch = build_streaming_orchestrator(provider, tool_names=["read"], max_iterations=2)
    sent = []

    def _nudge(*_args, **_kwargs):
        sent.append(f"NUDGE-{len(sent)}")
        return TurnDecision(nudge_message=sent[-1], nudge_role="user")

    with patch("victor.agent.turn_policy.TurnEvaluationController.evaluate", _nudge):
        await CAPTURE[mode](orch, "Check the files.")

    history = " ".join(message.content or "" for message in orch.conversation.messages)
    stored = re.findall(r"NUDGE-\d+", history)
    assert sent and stored == sent[:-1]


@pytest.mark.parametrize("mode", CAPTURE)
@pytest.mark.parametrize("stategraph", [False, True], ids=["standard", "stategraph"])
async def test_the_advice_to_stop_searching_keeps_the_system_prompt(stategraph, mode):
    """It was a system message: streamed it was dropped, and Anthropic took it as the prompt."""
    searches = [
        TurnScript(
            tool_calls=[{"name": "code_search", "id": f"s{i}", "arguments": {"query": f"q{i}"}}]
        )
        for i in range(4)
    ]
    provider = _ListeningProvider([*searches, TurnScript(content="It is in a.py.")])
    found = {"results": [{"path": "a.py"}]}

    with patch.object(
        ScriptedTool, "execute", AsyncMock(return_value=ToolResult(success=True, output=found))
    ):
        await _run(
            stategraph,
            mode,
            provider,
            "Check the files.",
            tool_names=["code_search"],
        )

    advice = synthesize_nudge_message()
    assert [_count(sent, advice) for sent in provider.sent] == [0, 0, 0, 0, 1]
    assert all(roles.count("system") == 1 for roles in provider.roles)


@pytest.mark.parametrize("stategraph", [False, True], ids=["standard", "stategraph"])
async def test_a_run_that_hits_its_limit_still_answers(stategraph):
    """The StateGraph loop called it a success, so the user got a blank reply."""
    files = [f"{index}.py" for index in range(4)]  # four turns is the limit for this question
    provider = ScriptedProvider([*_looks(*files), TurnScript(content="It is in 3.py.")])
    orch = build_streaming_orchestrator(provider, tool_names=["read"])
    with patch.object(
        agentic_loop_executor, "use_stategraph_executor", lambda _executor=None: stategraph
    ):
        response = await orch.chat("Where is it?")

    assert response.content == "It is in 3.py."
    assert response.metadata["agentic_loop_success"] is False
    assert response.metadata["agentic_loop_error"].startswith("Stopped after 4 iterations")
