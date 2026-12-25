# Copyright 2026 Vijaykumar Singh <vijay@anvaiops.com>
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Offline tests for AgenticLoop.run_streaming (FEP-0007 Addendum A, step 2).

These drive ``run_streaming`` with a fake streaming ACT port and stubbed phase methods, so they
assert the shared loop wiring — that streaming reuses the same PERCEIVE/PLAN/EVALUATE/DECIDE phase
sequence as run() and differs only in the ACT (yielding chunks + producing a TurnResult). In
production the port is wired to the service-layer ``StreamingActAdapter`` via
``StreamingChatExecutor.run_unified``; these cover the framework loop in isolation.
"""

from types import SimpleNamespace

import asyncio

import pytest

from victor.agent.action_authorizer import ActionIntent
from victor.agent.turn_policy import (
    FulfillmentCriteriaBuilder,
    SpinDetector,
    TurnDecision,
    TurnEvaluationController,
)
from victor.framework.agentic_loop import AgenticLoop, AgenticLoopConfig
from victor.framework.effect_gate import EffectGate
from victor.framework.per_turn_auditor import PerTurnAuditor
from victor.framework.evaluation_nodes import EvaluationDecision, EvaluationResult
from victor.providers.base import StreamChunk


def _fake_port(turns):
    """A streaming ACT port: ``turns[i]`` is turn i+1's list of chunk strings.

    Each turn yields its chunks and stamps a TurnResult-shaped object onto the outcome holder.
    """

    class _Port:
        async def stream_turn_act(self, *, query, state, perception, plan, turn_index, outcome):
            chunks = turns[turn_index - 1] if turn_index - 1 < len(turns) else []
            for text in chunks:
                yield StreamChunk(content=text)
            outcome.turn_result = SimpleNamespace(content="".join(chunks), tag=f"turn{turn_index}")

    return _Port()


def _loop(port, *, evaluations, turn_executor=None):
    """A bare AgenticLoop with the run_streaming collaborators stubbed."""
    loop = AgenticLoop.__new__(AgenticLoop)
    loop._start_run = lambda: None  # no assembled settings to fix here
    loop.config = AgenticLoopConfig()
    # These tests exercise the legacy streaming path; pin STANDARD so the
    # USE_STATEGRAPH_AGENTIC_LOOP default flip does not reroute them through
    # the graph executor (the StateGraph streaming path has its own classes).
    from victor.config.agentic_loop_settings import AgenticLoopExecutor

    loop.config.executor = AgenticLoopExecutor.STANDARD
    loop.streaming_act_port = port
    loop.max_iterations = 5
    loop._progress_scores = []
    loop._last_perception = None
    loop.turn_executor = turn_executor
    # run_streaming now records per-turn spin (+ advances the temperature ratchet) like the buffered
    # _act path (ADR-013), so it needs a real SpinDetector rather than a bare stub.
    loop.spin_detector = SpinDetector()
    loop.turn_evaluation_controller = TurnEvaluationController(
        spin_detector=loop.spin_detector, enable_plateau_nudge=False, enable_budget_warning=False
    )
    # The run reset now saves and restores the memory of these three, so they are the real
    # (disabled) objects; a stand-in with only a reset would not do.
    loop.criteria_builder = FulfillmentCriteriaBuilder()
    loop.effect_gate = EffectGate()
    loop.per_turn_auditor = PerTurnAuditor()
    loop.nudge_policy = SimpleNamespace(
        evaluate=lambda spin: SimpleNamespace(should_inject=False),
        budget_warning=lambda i, m: SimpleNamespace(should_inject=False),
    )

    async def fake_analyze(query, context, history):
        return SimpleNamespace(
            intent=ActionIntent.READ_ONLY,
            to_dict=lambda: {"query": query},
            task_analysis=SimpleNamespace(task_type="qa"),
        )

    async def fake_plan(perception, state):
        return {"plan": "noop"}

    evals = iter(evaluations)

    async def fake_evaluate(perception, action_result, state):
        # Record what ACT produced so tests can assert the EVALUATE input.
        state["_seen_action_result"] = action_result
        return next(evals)

    loop._analyze_turn = fake_analyze
    loop._plan = fake_plan
    loop._evaluate = fake_evaluate
    loop._apply_backslide_guard = lambda evaluation: evaluation
    return loop


async def test_run_streaming_yields_chunks_and_completes_on_first_turn():
    port = _fake_port([["hello ", "world"]])
    loop = _loop(
        port,
        evaluations=[
            EvaluationResult(decision=EvaluationDecision.COMPLETE, score=1.0, reason="done")
        ],
    )

    chunks = [c async for c in loop.run_streaming("q")]

    assert [c.content for c in chunks if c.content] == ["hello ", "world"]
    assert loop._progress_scores == [1.0]
    assert chunks[-1].is_final is True
    assert chunks[-1].metadata == {"agentic_loop_success": True, "agentic_loop_iterations": 1}


async def test_run_streaming_iterates_until_complete():
    port = _fake_port([["a"], ["b"]])
    loop = _loop(
        port,
        evaluations=[
            EvaluationResult(decision=EvaluationDecision.CONTINUE, score=0.4, reason="more"),
            EvaluationResult(decision=EvaluationDecision.COMPLETE, score=0.9, reason="done"),
        ],
    )

    chunks = [c async for c in loop.run_streaming("q")]

    # Both turns' chunks stream through in order; progress recorded per turn.
    assert [c.content for c in chunks if c.content] == ["a", "b"]
    assert loop._progress_scores == [0.4, 0.9]


async def test_run_streaming_feeds_act_turn_result_to_evaluate():
    port = _fake_port([["payload"]])
    captured = {}

    loop = _loop(
        port,
        evaluations=[
            EvaluationResult(decision=EvaluationDecision.COMPLETE, score=1.0, reason="done")
        ],
    )

    original_evaluate = loop._evaluate

    async def spy_evaluate(perception, action_result, state):
        captured["action_result"] = action_result
        return await original_evaluate(perception, action_result, state)

    loop._evaluate = spy_evaluate

    _ = [c async for c in loop.run_streaming("q")]

    # The TurnResult the ACT port produced is exactly what EVALUATE consumed.
    assert captured["action_result"].tag == "turn1"
    assert captured["action_result"].content == "payload"


async def test_run_streaming_stops_on_fail():
    port = _fake_port([["x"]])
    loop = _loop(
        port,
        evaluations=[EvaluationResult(decision=EvaluationDecision.FAIL, score=0.0, reason="bad")],
    )

    chunks = [c async for c in loop.run_streaming("q")]

    assert [c.content for c in chunks if c.content] == ["x"]
    assert loop._progress_scores == [0.0]
    assert chunks[-1].is_final is True
    assert chunks[-1].metadata == {
        "agentic_loop_success": False,
        "agentic_loop_iterations": 1,
        "agentic_loop_error": "bad",
    }


async def test_run_streaming_requires_a_port():
    loop = _loop(None, evaluations=[])

    with pytest.raises(RuntimeError, match="streaming ACT port"):
        async for _ in loop.run_streaming("q"):
            pass


async def test_run_streaming_stops_repeated_content_and_resets_between_runs():
    # Use the real controller, and the same loop across runs: no additional ACT
    # after repetition, and no previous run's content history stopping the next.
    repeated = "Inspecting repository module dependencies before producing the final review."
    loop = _loop(None, evaluations=[])
    for _ in range(2):
        loop.streaming_act_port = _fake_port([[repeated]] * 5)
        seen = []

        async def evaluate(perception, action_result, state):
            seen.append(state)
            return EvaluationResult(EvaluationDecision.CONTINUE, 0.4, "more")

        loop._evaluate = evaluate
        chunks = [chunk async for chunk in loop.run_streaming("review")]

        assert len(seen) == 2
        assert len([chunk for chunk in chunks if chunk.content]) == 2
        assert chunks[-1].metadata["agentic_loop_success"] is False
        assert "content_repetition" in chunks[-1].metadata["agentic_loop_error"]
        assert seen[-1]["degradation_events"][0]["kind"] == "content_repetition"


def test_extract_turn_content_handles_empty_tool_turn():
    """Regression: a tool-only TurnResult has empty content; extraction must return "" (a str),
    never the CompletionResponse object (which crashed the content-repetition .strip() check).
    """
    from victor.agent.services.turn_execution_runtime import TurnResult
    from victor.providers.base import CompletionResponse

    tool_turn = TurnResult(
        response=CompletionResponse(content="", tool_calls=[{"name": "read", "arguments": {}}]),
        tool_results=[{"success": True, "name": "read"}],
        has_tool_calls=True,
        tool_calls_count=1,
    )
    assert AgenticLoop._extract_turn_content(tool_turn) == ""

    text_turn = TurnResult(response=CompletionResponse(content="done"))
    assert AgenticLoop._extract_turn_content(text_turn) == "done"

    # Raw string response and a bare CompletionResponse both coerce to a string.
    assert AgenticLoop._extract_turn_content("plain string") == "plain string"
    assert (
        AgenticLoop._extract_turn_content(SimpleNamespace(response=CompletionResponse(content="x")))
        == "x"
    )


def _nudge_loop(chat_ctx):
    loop = AgenticLoop.__new__(AgenticLoop)
    loop._start_run = lambda: None  # no assembled settings to fix here
    loop.turn_executor = SimpleNamespace(_chat_context=chat_ctx)
    # No policy or detector: dispatch must use the already-selected decision.
    return loop


@pytest.mark.parametrize("kind", ["plateau", "budget_warning"])
def test_inject_decide_nudges_adds_selected_message_on_continue(kind):
    added = []
    chat_ctx = SimpleNamespace(
        add_message=lambda role, message, metadata: added.append((role, message, metadata))
    )
    loop = _nudge_loop(chat_ctx)
    loop._inject_decide_nudges(
        EvaluationResult(decision=EvaluationDecision.CONTINUE, score=0.3, reason="x"),
        TurnDecision(nudge_message="use permitted evidence", nudge_role="system", nudge_kind=kind),
    )
    assert len(added) == 1
    assert added[0][:2] == ("system", "use permitted evidence")
    assert added[0][2]["interactive_history"] is False
    assert added[0][2]["internal_prompt_kind"] == (
        "budget_nudge" if kind == "budget_warning" else "nudge"
    )


@pytest.mark.parametrize(
    "terminal", [EvaluationDecision.COMPLETE, EvaluationDecision.FAIL, EvaluationDecision.ESCALATE]
)
def test_inject_decide_nudges_noop_on_terminal_decision(terminal):
    added = []
    loop = _nudge_loop(SimpleNamespace(add_message=lambda *a, **k: added.append(a)))
    loop._inject_decide_nudges(
        EvaluationResult(terminal, 1.0, metadata={"completion_without_effect": True}),
        TurnDecision(nudge_message="never publish"),
    )
    assert added == []


def test_inject_decide_nudges_noop_without_turn_executor():
    loop = AgenticLoop.__new__(AgenticLoop)
    loop._start_run = lambda: None  # no assembled settings to fix here
    loop.turn_executor = None
    loop._inject_decide_nudges(
        EvaluationResult(decision=EvaluationDecision.CONTINUE, score=0.2, reason="x"),
        TurnDecision(nudge_message="never publish"),
    )


@pytest.mark.parametrize("stop", [False, True])
def test_effect_retry_guidance_never_expands_scope(stop):
    added = []
    loop = _nudge_loop(
        SimpleNamespace(
            add_message=lambda role, message, metadata: added.append((message, metadata))
        )
    )
    loop._inject_decide_nudges(
        EvaluationResult(
            EvaluationDecision.RETRY,
            0.4,
            metadata={
                "completion_without_effect": True,
                "expected_effect_class": "workspace_write",
            },
        ),
        TurnDecision(stop=stop, nudge_message="generic guidance must not compete"),
    )
    if stop:
        assert added == []
    else:
        assert len(added) == 1
        assert "within the original request" in added[0][0]
        assert "ask the user before acting" in added[0][0]
        assert added[0][1]["interactive_history"] is False
        assert added[0][1]["internal_prompt_kind"] == "effect_gate_nudge"


@pytest.mark.parametrize("stop", [False, True])
def test_criteria_retry_downgrade_injects_guidance_nudge(stop):
    """A criteria-gate downgrade must reach the model as guidance.

    Regression: the gate rewrote COMPLETE to RETRY with a reason that reached
    neither the log nor the conversation, so the model kept repeating the same
    final answer without ever learning its completion had been refused for
    unmet caller-declared criteria.
    """
    added = []
    loop = _nudge_loop(
        SimpleNamespace(
            add_message=lambda role, message, metadata: added.append((message, metadata))
        )
    )
    loop._inject_decide_nudges(
        EvaluationResult(
            EvaluationDecision.RETRY,
            0.4,
            metadata={
                "criteria_gate": {"downgrade": 1, "unmet": ["findings"]},
            },
        ),
        TurnDecision(stop=stop, nudge_message="generic guidance must not compete"),
    )
    if stop:
        assert added == []
    else:
        assert len(added) == 1
        assert "findings" in added[0][0]
        assert "within the original request" in added[0][0]
        assert added[0][1]["interactive_history"] is False
        assert added[0][1]["internal_prompt_kind"] == "criteria_gate_nudge"


def test_criteria_retry_downgrade_nudge_lists_every_unmet_key():
    added = []
    loop = _nudge_loop(
        SimpleNamespace(
            add_message=lambda role, message, metadata: added.append((message, metadata))
        )
    )
    loop._inject_decide_nudges(
        EvaluationResult(
            EvaluationDecision.RETRY,
            0.4,
            metadata={
                "criteria_gate": {"downgrade": 2, "unmet": ["findings", "goals"]},
            },
        ),
        TurnDecision(nudge_message="generic guidance must not compete"),
    )
    assert len(added) == 1
    assert "findings" in added[0][0]
    assert "goals" in added[0][0]


def _terminal_loop(total_tool_calls=0):
    loop = AgenticLoop.__new__(AgenticLoop)
    loop._start_run = lambda: None  # no assembled settings to fix here
    loop.spin_detector = SimpleNamespace(total_tool_calls=total_tool_calls)
    return loop


def _turn(content, *, tool_calls=None):
    from victor.agent.services.turn_execution_runtime import TurnResult
    from victor.providers.base import CompletionResponse

    return TurnResult(
        response=CompletionResponse(content=content, tool_calls=tool_calls),
        has_tool_calls=bool(tool_calls),
    )


def test_is_terminal_answer_substantial_no_tools_true():
    assert _terminal_loop()._is_terminal_answer(_turn("x" * 150)) is True


def test_is_terminal_answer_short_after_prior_tools_true():
    # Short final answer counts once tools have already run this task.
    assert _terminal_loop(total_tool_calls=2)._is_terminal_answer(_turn("Done.")) is True


def test_is_terminal_answer_short_no_prior_tools_false():
    assert _terminal_loop()._is_terminal_answer(_turn("short")) is False


def test_is_terminal_answer_tool_call_turn_false():
    assert (
        _terminal_loop()._is_terminal_answer(_turn("x" * 150, tool_calls=[{"name": "read"}]))
        is False
    )


def test_is_terminal_answer_intent_only_false():
    # Prior tools satisfy the substance gate, but intent narration is not a final answer.
    loop = _terminal_loop(total_tool_calls=2)
    assert loop._is_terminal_answer(_turn("I'll now read the file and summarize it.")) is False


def test_is_terminal_answer_continuation_request_false():
    text = "Here is the summary so far. Would you like me to continue with the next file? " * 2
    assert _terminal_loop()._is_terminal_answer(_turn(text)) is False


def test_is_terminal_answer_refusal_false():
    # A refusal must not be treated as a delivered answer (would force a
    # high-confidence COMPLETE / success=True for a turn that declined the task),
    # even after prior tools ran.
    loop = _terminal_loop(total_tool_calls=2)
    refusal = (
        "I'm sorry, but I can't read any files right now, so I don't have the "
        "information needed to give a grounded review of this codebase."
    )
    assert loop._is_terminal_answer(_turn(refusal)) is False


def test_is_terminal_answer_findings_not_misclassified_as_refusal():
    # A genuine completion that merely contains "cannot find" is still terminal.
    loop = _terminal_loop(total_tool_calls=2)
    answer = "I reviewed the modules and cannot find any correctness bugs. " * 3
    assert loop._is_terminal_answer(_turn(answer)) is True


def test_is_refusal_response_patterns():
    loop = AgenticLoop.__new__(AgenticLoop)
    loop._start_run = lambda: None  # no assembled settings to fix here
    assert loop._is_refusal_response("I can't read any files right now")
    assert loop._is_refusal_response("I cannot access that path")
    assert loop._is_refusal_response("...don't have the information needed...")
    assert loop._is_refusal_response("I'm unable to complete this")
    # Negatives: legitimate findings / answers
    assert not loop._is_refusal_response("I cannot find any bugs in this file.")
    assert not loop._is_refusal_response("Here are three improvement areas: ...")
    assert not loop._is_refusal_response("")


def test_is_intent_only_response_meta_deliberation_narration_true():
    # Regression: the transcript failure mode. The model narrates imminent
    # action ("Executing now", "Going now", "Calling now", "no more
    # deliberation") without ever invoking a tool. The first line does NOT
    # start with an intent prefix, so the OLD first-line-only check let this
    # through as a "substantial answer" and exited the loop before any tool
    # ran. The full-response density check must now classify it as intent-only.
    loop = AgenticLoop.__new__(AgenticLoop)
    loop._start_run = lambda: None  # no assembled settings to fix here
    narration = (
        "Not yet — I hadn't started merging. Executing now.\n\n"
        "Final command: gh pr checks 435. Going. (Calling.)\n\n"
        "I need to stop the meta-deliberation loop from before and just execute. "
        "Making the call. (Done.)\n\n"
        "Executing with gh pr checks. Going. (Final.)\n\n"
        "Producing the call."
    )
    assert loop._is_intent_only_response(narration) is True


def test_is_intent_only_response_real_answer_with_code_false():
    # A real answer carrying a fenced code block must NOT be flagged as
    # intent-only, even if it happens to mention an action word.
    loop = AgenticLoop.__new__(AgenticLoop)
    loop._start_run = lambda: None  # no assembled settings to fix here
    answer = (
        "Here are the results:\n\n"
        "```bash\n"
        "$ gh pr view 435\n"
        "```()\n\n"
        "The PR is not yet merged and is mergeable. I recommend --squash."
    )
    assert loop._is_intent_only_response(answer) is False


def test_is_intent_only_response_real_answer_with_table_false():
    loop = AgenticLoop.__new__(AgenticLoop)
    loop._start_run = lambda: None  # no assembled settings to fix here
    answer = (
        "Checks summary:\n\n"
        "| Name | Status | Conclusion |\n"
        "|------|--------|------------|\n"
        "| CI   | pass   | success    |\n\n"
        "All checks are green."
    )
    assert loop._is_intent_only_response(answer) is False


def test_is_terminal_answer_meta_deliberation_not_terminal():
    # End-to-end guard: even after prior tools ran (which satisfies the
    # substance gate), meta-deliberation narration is NOT a terminal answer —
    # the loop must continue rather than exit before the tool is invoked.
    loop = _terminal_loop(total_tool_calls=2)
    narration = (
        "Executing now. Going. (Calling.) I need to stop the meta-deliberation "
        "loop and just execute. Making the call. (Done.) No more deliberation."
    )
    assert loop._is_terminal_answer(_turn(narration)) is False


async def test_run_streaming_emits_prompt_reward_on_completion(monkeypatch):
    """run_streaming attributes the terminal turn's outcome to served prompt
    candidates — streaming parity with run() (FEP-0017)."""
    port = _fake_port([["hello"]])
    loop = _loop(
        port,
        evaluations=[
            EvaluationResult(decision=EvaluationDecision.COMPLETE, score=0.9, reason="done")
        ],
    )
    loop.runtime_intelligence = SimpleNamespace(
        _last_served_prompt_identities=[
            SimpleNamespace(
                provider="zai",
                prompt_candidate_hash="h1",
                section_name="GROUNDING_RULES",
                prompt_section_name="GROUNDING_RULES",
            )
        ]
    )
    captured: list = []
    monkeypatch.setattr(
        "victor.agent.services.prompt_optimization_reward.emit_prompt_candidate_outcome",
        lambda identities, *, completion_score, **kw: captured.append(completion_score),
    )

    [c async for c in loop.run_streaming("q")]

    assert captured == [0.9]  # terminal evaluation score, once


async def test_run_streaming_emits_prompt_reward_on_exhaustion(monkeypatch):
    """Loop exhausting without a terminal decision still attributes the final
    turn's evaluation (mirrors run()'s epilogue)."""
    port = _fake_port([["a"], ["b"]])
    loop = _loop(
        port,
        evaluations=[
            EvaluationResult(decision=EvaluationDecision.CONTINUE, score=0.3, reason="more"),
            EvaluationResult(decision=EvaluationDecision.CONTINUE, score=0.5, reason="more"),
        ],
    )
    loop.max_iterations = 2  # exhaust after two CONTINUE turns (no terminal return)
    loop.runtime_intelligence = SimpleNamespace(
        _last_served_prompt_identities=[
            SimpleNamespace(
                provider="zai",
                prompt_candidate_hash="h1",
                section_name="GROUNDING_RULES",
                prompt_section_name="GROUNDING_RULES",
            )
        ]
    )
    captured: list = []
    monkeypatch.setattr(
        "victor.agent.services.prompt_optimization_reward.emit_prompt_candidate_outcome",
        lambda identities, *, completion_score, **kw: captured.append(completion_score),
    )

    chunks = [c async for c in loop.run_streaming("q")]

    assert chunks[-1].is_final is True
    assert chunks[-1].metadata == {
        "agentic_loop_success": False,
        "agentic_loop_iterations": 2,
        "agentic_loop_error": "Maximum iterations (2) reached without completion",
    }
    assert captured == [0.5]  # final evaluation score (not the mid-loop 0.3), once


async def test_run_streaming_verify_gate_fires_and_reenters():
    """FEP-0018: when a verifier is set and the agent claims COMPLETE, the loop
    verifies; on failure it injects feedback + re-enters. On the next COMPLETE,
    verify passes -> exits."""
    from victor.framework.verification import VerificationResult

    port = _fake_port([["hello"], ["fixed"]])
    loop = _loop(
        port,
        evaluations=[
            EvaluationResult(decision=EvaluationDecision.COMPLETE, score=1.0, reason="done"),
            EvaluationResult(decision=EvaluationDecision.COMPLETE, score=1.0, reason="done"),
        ],
    )

    call_count = [0]

    class _MockVerifier:
        async def verify(self, **kwargs):
            call_count[0] += 1
            if call_count[0] == 1:
                return VerificationResult(
                    passed=9,
                    total=10,
                    raw_output="test_x failed",
                    feedback="9/10 - fix test_x",
                )
            return VerificationResult(
                passed=10,
                total=10,
                raw_output="all passed",
            )

    loop._verifier = _MockVerifier()
    loop._max_verify_retries = 2
    loop._verify_retries = 0
    loop.turn_executor = SimpleNamespace(
        _chat_context=SimpleNamespace(add_message=lambda **kw: None)
    )

    chunks = [c async for c in loop.run_streaming("q")]

    assert [c.content for c in chunks if c.content] == ["hello", "fixed"]  # both turns ran
    assert call_count[0] == 2  # verify called twice (fail -> re-enter -> pass)


async def test_run_streaming_close_awaits_act_port_cleanup():
    started, release = asyncio.Event(), asyncio.Event()

    class Port:
        async def stream_turn_act(self, **kwargs):
            try:
                yield StreamChunk(content="partial")
            finally:
                started.set()
                await release.wait()

    loop = _loop(Port(), evaluations=[])
    stream = loop.run_streaming("q")
    await anext(stream)
    closing = asyncio.create_task(stream.aclose())
    try:
        await asyncio.wait_for(started.wait(), 2)
        assert not closing.done()
    finally:
        release.set()
        await asyncio.wait_for(closing, 2)


async def test_run_streaming_accepts_plain_async_iterator_without_aclose():
    class PlainAsyncIterator:
        def __init__(self):
            self._chunk = StreamChunk(content="plain")

        def __aiter__(self):
            return self

        async def __anext__(self):
            if self._chunk is None:
                raise StopAsyncIteration
            chunk, self._chunk = self._chunk, None
            return chunk

    class Port:
        def stream_turn_act(self, **kwargs):
            kwargs["outcome"].turn_result = SimpleNamespace(content="plain")
            return PlainAsyncIterator()

    loop = _loop(
        Port(),
        evaluations=[
            EvaluationResult(decision=EvaluationDecision.COMPLETE, score=1.0, reason="done")
        ],
    )

    chunks = [chunk async for chunk in loop.run_streaming("q")]

    assert [chunk.content for chunk in chunks if chunk.content] == ["plain"]


async def test_streaming_deadline_interrupts_act_and_preserves_partial_output():
    from victor.framework.agentic_loop import AgenticLoopConfig
    from victor.framework.loop.guards import current_guards

    cleaned = asyncio.Event()
    calls = []

    class Port:
        async def stream_turn_act(self, **kwargs):
            calls.append(kwargs["turn_index"])
            try:
                assert current_guards() is not None
                yield StreamChunk(content="partial")
                await asyncio.Event().wait()
            finally:
                cleaned.set()

    loop = _loop(Port(), evaluations=[])
    from victor.config.agentic_loop_settings import AgenticLoopExecutor

    loop.config = AgenticLoopConfig(total_timeout=0.03)
    loop.config.executor = AgenticLoopExecutor.STANDARD

    async def consume():
        return [chunk async for chunk in loop.run_streaming("q")]

    chunks = await asyncio.wait_for(consume(), timeout=1)
    assert [chunk.content for chunk in chunks if chunk.content] == ["partial"]
    assert chunks[-1].metadata["agentic_loop_success"] is False
    assert "deadline" in chunks[-1].metadata["agentic_loop_error"]
    assert calls == [1]
    assert cleaned.is_set()
    assert current_guards() is None


async def test_stream_deadline_counts_consumer_pause_without_cancelling_consumer():
    from victor.framework.loop.guards import current_guards

    resumed = []
    cleaned = asyncio.Event()

    class Port:
        async def stream_turn_act(self, **kwargs):
            try:
                yield StreamChunk(content="partial")
                resumed.append(True)
                yield StreamChunk(content="late")
            finally:
                cleaned.set()

    loop = _loop(Port(), evaluations=[])
    loop.config.total_timeout = 0.03
    stream = loop.run_streaming("q")
    first = await asyncio.create_task(anext(stream))
    assert first.content == "partial"
    assert current_guards() is None
    # No timeout or ContextVar can stay active while control belongs to the consumer.
    await asyncio.sleep(0.06)
    terminal = await asyncio.create_task(anext(stream))
    assert terminal.metadata["agentic_loop_success"] is False
    assert "deadline" in terminal.metadata["agentic_loop_error"]
    assert resumed == []
    assert cleaned.is_set()
    await asyncio.create_task(stream.aclose())
    assert current_guards() is None


async def test_streaming_external_cancellation_waits_for_cleanup():
    entered, cleanup_started, release = asyncio.Event(), asyncio.Event(), asyncio.Event()

    class Port:
        async def stream_turn_act(self, **kwargs):
            try:
                yield StreamChunk(content="partial")
                entered.set()
                await asyncio.Event().wait()
            finally:
                cleanup_started.set()
                await release.wait()

    loop = _loop(Port(), evaluations=[])
    loop.config.total_timeout = 60
    stream = loop.run_streaming("q")
    await anext(stream)
    advancing = asyncio.create_task(anext(stream))
    await entered.wait()
    advancing.cancel()
    try:
        await asyncio.wait_for(cleanup_started.wait(), 1)
        assert not advancing.done()
    finally:
        release.set()
    with pytest.raises(asyncio.CancelledError):
        await advancing
    await stream.aclose()


@pytest.mark.parametrize("disposition", ["recovery_exhausted", "budget_exhausted", "forced_stop"])
@pytest.mark.parametrize("decision", [EvaluationDecision.CONTINUE, EvaluationDecision.COMPLETE])
async def test_real_adapter_terminal_act_cannot_retry_or_claim_success(disposition, decision):
    from victor.agent.services.turn_execution_runtime import TurnDisposition, TurnResult
    from victor.agent.services.streaming_act_adapter import StreamActSession, StreamingActAdapter
    from victor.providers.base import CompletionResponse

    turns = []

    async def execute(*args, result, **kwargs):
        turns.append(1)
        yield StreamChunk(content="partial")
        result.turn_result = TurnResult(
            response=CompletionResponse(content="partial"), disposition=TurnDisposition(disposition)
        )

    adapter = StreamingActAdapter(
        SimpleNamespace(execute_turn_streaming=execute),
        StreamActSession(None, None, SimpleNamespace(total_iterations=0), None, None, None),
    )
    loop = _loop(adapter, evaluations=[EvaluationResult(decision=decision, score=1.0)] * 5)
    chunks = [chunk async for chunk in loop.run_streaming("q")]
    assert len(turns) == 1
    assert chunks[-1].metadata["agentic_loop_success"] is False
    assert disposition in chunks[-1].metadata["agentic_loop_error"]


async def test_recovery_status_cannot_complete_but_next_answer_can():
    from victor.agent.services.turn_execution_runtime import TurnDisposition, TurnResult
    from victor.agent.services.streaming_act_adapter import StreamActSession, StreamingActAdapter
    from victor.providers.base import CompletionResponse

    turns = []

    async def execute(*args, result, **kwargs):
        turns.append(1)
        retry = len(turns) == 1
        result.turn_result = TurnResult(
            response=CompletionResponse(content="" if retry else "actual answer"),
            disposition=TurnDisposition.RECOVERY_RETRY if retry else TurnDisposition.CONTINUE,
        )
        yield StreamChunk(content="retrying" if retry else "actual answer")

    adapter = StreamingActAdapter(
        SimpleNamespace(execute_turn_streaming=execute),
        StreamActSession(None, None, SimpleNamespace(total_iterations=0), None, None, None),
    )
    loop = _loop(adapter, evaluations=[EvaluationResult(EvaluationDecision.COMPLETE, 1.0)] * 2)
    chunks = [c async for c in loop.run_streaming("q")]
    assert len(turns) == 2
    assert chunks[-1].metadata["agentic_loop_success"] is True
    assert chunks[-1].metadata["agentic_loop_iterations"] == 2


async def test_run_streaming_criteria_gate_downgrades_unmet_complete_then_budget_yields():
    """FEP-0043 streaming parity: the criteria gate is ACTIVE on the shared
    EVALUATE seam during run_streaming — an ungrounded COMPLETE with unmet
    caller minimums downgrades to RETRY, and the budget-exhausted terminal
    COMPLETE stands (same contract as the buffered run)."""
    from types import SimpleNamespace as NS
    from unittest.mock import AsyncMock, MagicMock

    from victor.agent.action_authorizer import ActionIntent
    from victor.agent.services.turn_execution_runtime import TurnResult
    from victor.config.agentic_loop_settings import AgenticLoopExecutor
    from victor.framework.perception_integration import Perception
    from victor.framework.task.protocols import TaskComplexity

    class Port:
        async def stream_turn_act(self, *, query, state, perception, plan, turn_index, outcome):
            yield StreamChunk(content="thin")
            outcome.turn_result = TurnResult(
                response=MagicMock(content="thin"),
                tool_results=[{"tool_name": "t", "args": {}, "success": True, "findings": ["f1"]}],
                has_tool_calls=True,
                tool_calls_count=1,
            )

    executor = NS(execute_turn=AsyncMock())
    loop = AgenticLoop(
        orchestrator=MagicMock(spec=[]),
        turn_executor=executor,
        max_iterations=2,
        enable_adaptive_iterations=False,
        enable_fulfillment_check=False,
        streaming_act_port=Port(),
        config={
            "disable_enhanced_completion": True,
            "enable_criteria_gate": True,
            "executor": AgenticLoopExecutor.STANDARD,
        },
    )
    loop._analyze_turn = AsyncMock(
        return_value=Perception(
            intent=ActionIntent.WRITE_ALLOWED,
            complexity=TaskComplexity.MEDIUM,
            task_analysis=MagicMock(task_type="code_generation"),
            confidence=0.8,
        )
    )
    loop._plan = AsyncMock(return_value={})
    decisions = []
    real_gate_apply = loop.criteria_gate.apply

    async def spying_apply(evaluation, action_result, state):
        gated = await real_gate_apply(evaluation, action_result, state)
        decisions.append((gated.decision, dict(gated.metadata)))
        return gated

    loop.criteria_gate.apply = spying_apply
    loop._evaluate_core = AsyncMock(
        return_value=EvaluationResult(
            decision=EvaluationDecision.COMPLETE, score=0.9, reason="done"
        )
    )

    chunks = [c async for c in loop.run_streaming("collect", context={"criteria": {"findings": 5}})]

    # Iteration 1: downgrade 1/2; iteration 2 (budget exhausted): COMPLETE stands.
    assert [d[0] for d in decisions] == [EvaluationDecision.RETRY, EvaluationDecision.COMPLETE]
    assert decisions[0][1]["criteria_gate"]["downgrade"] == 1
    assert decisions[1][1]["criteria_gate"]["budget_exhausted"] is True
    # The caller's declared criteria seeded the streaming loop state (the
    # final budget-exhausted COMPLETE stands annotated — last_unmet retains
    # the floor, mirroring the buffered best-effort contract).
    assert loop.criteria_gate.last_unmet == ["findings"]
    assert chunks[-1].is_final is True
    assert chunks[-1].metadata["agentic_loop_success"] is True


# --- post-loop presentation recovery (shared rule with the buffered run() epilogue) ---

from victor.agent.services.turn_execution_runtime import (  # noqa: E402
    TurnDisposition,
    TurnExecutor,
    TurnResult,
)
from victor.framework.agentic_loop import POST_LOOP_RECOVERY_KEY  # noqa: E402
from victor.providers.base import CompletionResponse  # noqa: E402


class _RuleExecutor:
    """The real shared rule (TurnExecutor statics); synthesis belongs to the consumer."""

    post_loop_recovery_allowed = staticmethod(TurnExecutor.post_loop_recovery_allowed)
    post_loop_recovery_kind = staticmethod(TurnExecutor.post_loop_recovery_kind)
    turn_has_successful_tool_evidence = staticmethod(TurnExecutor.turn_has_successful_tool_evidence)


def _turn_port(results):
    """Port whose turn i stamps ``results[i]`` (a TurnResult) and streams its content."""

    class _Port:
        async def stream_turn_act(self, *, query, state, perception, plan, turn_index, outcome):
            result = results[turn_index - 1]
            if result.response is not None and result.response.content:
                yield StreamChunk(content=result.response.content)
            outcome.turn_result = result

    return _Port()


def _tool_turn(content=""):
    return TurnResult(
        response=CompletionResponse(content=content),
        tool_results=[{"name": "code_search", "success": True}],
        has_tool_calls=True,
        tool_calls_count=1,
    )


def _text_turn(content=""):
    return TurnResult(response=CompletionResponse(content=content), tool_results=[])


_CONTINUE = EvaluationResult(decision=EvaluationDecision.CONTINUE, score=0.2, reason="more")
_FAIL = EvaluationResult(decision=EvaluationDecision.FAIL, score=0.1, reason="gave up")


async def _terminal(turns, evaluations, executor=None):
    loop = _loop(
        _turn_port(turns),
        evaluations=evaluations,
        turn_executor=_RuleExecutor() if executor is None else executor,
    )
    chunks = [c async for c in loop.run_streaming("q")]
    assert chunks[-1].is_final is True
    return chunks[-1]


async def test_failed_run_with_tool_evidence_requests_recovery_on_the_terminal_outcome():
    final = await _terminal([_tool_turn(), _text_turn()], [_CONTINUE, _FAIL])

    assert final.metadata[POST_LOOP_RECOVERY_KEY] == {"kind": "synthesize", "reason": "gave up"}
    # The request never changes the verdict.
    assert final.metadata["agentic_loop_success"] is False
    assert final.metadata["agentic_loop_error"] == "gave up"


async def test_exhausted_run_requests_recovery_with_the_last_evaluation_reason():
    final = await _terminal([_tool_turn()] * 5, [_CONTINUE] * 5)

    assert final.metadata[POST_LOOP_RECOVERY_KEY] == {"kind": "synthesize", "reason": "more"}


@pytest.mark.parametrize(
    "turns, evaluations",
    [
        # Success: the run's own answer stands.
        (
            [_tool_turn(), _text_turn("done")],
            [_CONTINUE, EvaluationResult(decision=EvaluationDecision.COMPLETE, score=1.0)],
        ),
        # Failure that already has text on its last turn.
        ([_tool_turn(), _text_turn("partial answer")], [_CONTINUE, _FAIL]),
        # Earlier turn already streamed an answer; the last turn is text-less.
        ([_tool_turn("Here is what I found."), _tool_turn()], [_CONTINUE, _FAIL]),
        # Failure without any successful tool evidence.
        ([_text_turn(), _text_turn()], [_CONTINUE, _FAIL]),
        # ESCALATE is a structured stop: no generated text.
        (
            [_tool_turn(), _text_turn()],
            [_CONTINUE, EvaluationResult(decision=EvaluationDecision.ESCALATE, score=0.1)],
        ),
    ],
    ids=["success", "failed-with-text", "text-streamed-earlier", "no-tool-evidence", "escalate"],
)
async def test_no_recovery_request_outside_the_rule(turns, evaluations):
    final = await _terminal(turns, evaluations)

    assert POST_LOOP_RECOVERY_KEY not in final.metadata


def _status_port(results):
    """Port that streams a status line as content on every turn (like "[tool] ...")."""
    inner = _turn_port(results)

    class _Port:
        async def stream_turn_act(self, **kwargs):
            yield StreamChunk(content="[tool] Progress detected; extending tool budget\n")
            async for chunk in inner.stream_turn_act(**kwargs):
                yield chunk

    return _Port()


async def test_status_lines_are_not_mistaken_for_a_streamed_answer():
    loop = _loop(
        _status_port([_tool_turn(), _text_turn()]),
        evaluations=[_CONTINUE, _FAIL],
        turn_executor=_RuleExecutor(),
    )
    chunks = [c async for c in loop.run_streaming("q")]

    assert chunks[-1].metadata[POST_LOOP_RECOVERY_KEY]["kind"] == "synthesize"


async def test_run_stopping_disposition_is_not_recovered():
    stopped = _text_turn()
    stopped.disposition = next(d for d in TurnDisposition if d.stops_run)
    final = await _terminal([_tool_turn(), stopped], [_CONTINUE, _FAIL])

    assert POST_LOOP_RECOVERY_KEY not in final.metadata


async def test_executor_without_the_rule_keeps_the_old_terminal_outcome():
    final = await _terminal(
        [_tool_turn(), _text_turn()], [_CONTINUE, _FAIL], executor=SimpleNamespace()
    )

    assert final.metadata == {
        "agentic_loop_success": False,
        "agentic_loop_iterations": 2,
        "agentic_loop_error": "gave up",
    }


@pytest.mark.parametrize(
    "allowed, success, response, evidence, expected",
    [
        (True, False, CompletionResponse(content=""), True, "synthesize"),
        (True, False, None, False, "complete"),
        (True, True, None, False, "complete"),
        (True, True, CompletionResponse(content=""), True, None),
        (True, False, CompletionResponse(content="text"), True, None),
        (True, False, CompletionResponse(content=""), False, None),
        (False, False, CompletionResponse(content=""), True, None),
        (False, False, None, True, None),
    ],
)
def test_post_loop_recovery_kind_table(allowed, success, response, evidence, expected):
    assert (
        TurnExecutor.post_loop_recovery_kind(
            recovery_allowed=allowed,
            success=success,
            response=response,
            has_tool_evidence=evidence,
        )
        == expected
    )


# --- intentional run()/run_streaming() difference: unexpected errors fail fast ---


async def test_unexpected_error_propagates_from_the_stream():
    """A recoverable exception escapes run_streaming (run() returns a failed LoopResult).

    Deliberate: stream_with_events renders the sanitized cause + recovery hint,
    BackgroundAgent marks the run ERROR on the raise, and no post-loop recovery
    re-calls a provider that just failed. Converting it (buffered parity) was
    reviewed and rejected; see the run_streaming docstring.
    """
    from victor.core.errors import ProviderConnectionError

    class _Port:
        async def stream_turn_act(self, *, turn_index, outcome, **kwargs):
            if turn_index == 2:
                raise ProviderConnectionError("connection refused")
            yield StreamChunk(content="")
            outcome.turn_result = _tool_turn()

    loop = _loop(_Port(), evaluations=[_CONTINUE], turn_executor=_RuleExecutor())
    seen = []
    with pytest.raises(ProviderConnectionError, match="connection refused"):
        async for chunk in loop.run_streaming("q"):
            seen.append(chunk)

    # No terminal verdict chunk and no recovery request are fabricated on the way out.
    assert not any(c.is_final for c in seen)


class TestStategraphExecutorStreaming:
    """FOU-D5c: run_streaming parity for the StateGraph executor.

    The graph ACT node executes turns buffered today, so chunks arrive at
    turn granularity (one per completed ACT turn) instead of token
    granularity — a documented limitation until the streaming ACT adapter is
    threaded through the graph node. The terminal verdict contract (final
    chunk metadata) is identical to the legacy path.
    """

    @staticmethod
    def _stategraph_loop(**kwargs):
        from unittest.mock import MagicMock

        from victor.config.agentic_loop_settings import AgenticLoopExecutor
        from victor.framework.agentic_loop import AgenticLoop

        kwargs.setdefault("enable_fulfillment_check", False)
        loop = AgenticLoop(orchestrator=MagicMock(spec=[]), **kwargs)
        loop.config.executor = AgenticLoopExecutor.STATEGRAPH
        return loop

    @staticmethod
    def _turn(content):
        from victor.agent.services.turn_execution_runtime import TurnResult
        from victor.providers.base import CompletionResponse

        return TurnResult(response=CompletionResponse(content=content))

    async def _feed(self, loop, turns):
        from victor.framework.agentic_loop import LoopIteration, LoopStage

        async def graph_stream(**kwargs):
            from victor.framework.evaluation_nodes import EvaluationDecision, EvaluationResult

            for i, content in enumerate(turns, start=1):
                yield LoopIteration(
                    iteration=i, stage=LoopStage.ACT, action_result=self._turn(content)
                )
                yield LoopIteration(
                    iteration=i,
                    stage=LoopStage.EVALUATE,
                    evaluation=EvaluationResult(
                        decision=EvaluationDecision.COMPLETE,
                        score=1.0,
                        reason="done",
                    ),
                )

        loop._stream_with_stategraph = graph_stream

    async def test_run_streaming_yields_turn_chunks_and_terminal_verdict(self):
        from victor.framework.agentic_loop import POST_LOOP_RECOVERY_KEY

        loop = self._stategraph_loop()
        await self._feed(loop, ["hello ", "world"])

        chunks = [chunk async for chunk in loop.run_streaming("task")]

        assert [c.content for c in chunks[:-1]] == ["hello ", "world"]
        final = chunks[-1]
        assert final.is_final is True
        assert final.metadata["agentic_loop_success"] is True
        assert final.metadata["agentic_loop_iterations"] == 2
        assert POST_LOOP_RECOVERY_KEY not in final.metadata

    async def test_run_streaming_under_deadline_emits_error_verdict(self):
        import asyncio

        loop = self._stategraph_loop(config={"total_timeout": 0.05})

        async def slow_stream(**kwargs):
            await asyncio.sleep(5)
            yield None  # pragma: no cover - never reached
            yield None  # pragma: no cover - never reached

        loop._stream_with_stategraph = slow_stream

        chunks = [chunk async for chunk in loop.run_streaming("task")]

        assert len(chunks) == 1
        final = chunks[-1]
        assert final.is_final is True
        assert final.metadata["agentic_loop_success"] is False
        assert "agentic_loop_error" in final.metadata

    async def test_run_streaming_spin_error_inside_stream_is_terminal_verdict(self):
        from victor.framework.agentic_loop import LoopIteration, LoopStage
        from victor.framework.loop.guards import LoopSpinError

        loop = self._stategraph_loop(config={"total_timeout": 0.05})

        # A real generator that yields one iteration then hits a guard stop.
        async def stream_then_fail(**kwargs):
            yield LoopIteration(
                iteration=1, stage=LoopStage.ACT, action_result=self._turn("partial")
            )
            raise LoopSpinError("perception backstop exceeded")

        loop._stream_with_stategraph = stream_then_fail

        chunks = [chunk async for chunk in loop.run_streaming("task")]

        assert chunks[0].content == "partial"
        final = chunks[-1]
        assert final.is_final is True
        assert final.metadata["agentic_loop_success"] is False
        assert "agentic_loop_error" in final.metadata

    async def test_run_streaming_with_verifier_applies_gate_and_bounded_reentry(self):
        """FOU-D5b parity: a configured verifier gates the graph streaming path
        too — failed verification re-enters the graph once per remaining retry,
        and exhaustion publishes a failed verdict."""
        from unittest.mock import AsyncMock, MagicMock

        from victor.framework.agentic_loop import LoopIteration, LoopStage
        from victor.framework.verification import VerificationResult

        verifier = MagicMock(
            verify=AsyncMock(return_value=VerificationResult(0, 1, feedback="tests failed"))
        )
        loop = self._stategraph_loop(config={"max_verify_retries": 1})
        loop._verifier = verifier
        loop._max_verify_retries = 1
        loop._verify_retries = 0

        seen_feedback = []

        async def graph_stream(**kwargs):
            seen_feedback.append((kwargs.get("context") or {}).get("verification_feedback"))
            yield LoopIteration(
                iteration=1, stage=LoopStage.ACT, action_result=self._turn("attempt")
            )

        loop._stream_with_stategraph = graph_stream

        chunks = [chunk async for chunk in loop.run_streaming("task")]

        # Initial stream + one bounded re-entry with the verifier's feedback.
        assert seen_feedback[0] is None
        assert seen_feedback[1] == "tests failed"
        final = chunks[-1]
        assert final.is_final is True
        assert final.metadata["agentic_loop_success"] is False
        assert "verification retry budget exhausted" in final.metadata["agentic_loop_error"]


class TestStategraphStreamingDictActionResult:
    """FOU-D5f final seam: the graph ACT node stores response TEXT in the
    action_result dict; the streaming branch must extract content from the
    dict shape (it only read the legacy TurnResult-object shape and yielded
    nothing — 'stream_response returned empty content')."""

    async def test_dict_action_result_yields_content_chunk(self):
        from unittest.mock import MagicMock

        from victor.framework.agentic_loop import AgenticLoop, LoopIteration, LoopStage
        from victor.config.agentic_loop_settings import AgenticLoopExecutor

        loop = AgenticLoop(
            orchestrator=MagicMock(spec=[]),
            enable_fulfillment_check=False,
        )
        loop.config.executor = AgenticLoopExecutor.STATEGRAPH

        async def graph_stream(**kwargs):
            yield LoopIteration(
                iteration=1,
                stage=LoopStage.ACT,
                action_result={"response": "SOAK-OK", "tool_results": []},
            )

        loop._stream_with_stategraph = graph_stream

        chunks = [chunk async for chunk in loop.run_streaming("task")]
        assert [c.content for c in chunks if not c.is_final] == ["SOAK-OK"]
        assert chunks[-1].is_final is True


class TestQaShortcutPriorToolsGuard:
    """Handoff fix: the Q&A shortcut fired whenever the turn had content and
    is_qa_response — including turns AFTER tools ran, terminating the loop
    before the question was actually answered. The shortcut now requires NO
    prior tool calls (spin_detector.total_tool_calls == 0)."""

    @staticmethod
    def _evaluator_with_spin(total_tool_calls: int):
        from unittest.mock import MagicMock

        from victor.framework.enhanced_completion_evaluation import (
            EnhancedCompletionEvaluator,
        )

        spin = MagicMock(total_tool_calls=total_tool_calls)
        return EnhancedCompletionEvaluator(), spin

    @staticmethod
    def _turn(content):
        from victor.agent.services.turn_execution_runtime import TurnResult
        from victor.providers.base import CompletionResponse

        return TurnResult(response=CompletionResponse(content=content), is_qa_response=True)

    def test_shortcut_skipped_when_tools_were_used(self):
        evaluator, spin = self._evaluator_with_spin(total_tool_calls=2)
        result = evaluator._check_qa_shortcut(self._turn("here is the answer"), spin)
        assert result is None  # falls through to evidence-based evaluation

    def test_shortcut_fires_when_no_tools_were_used(self):
        evaluator, spin = self._evaluator_with_spin(total_tool_calls=0)
        result = evaluator._check_qa_shortcut(self._turn("direct answer"), spin)
        assert result is not None
        assert result.decision.value == "complete"

    def test_shortcut_fires_without_spin_detector(self):
        evaluator, _ = self._evaluator_with_spin(0)
        result = evaluator._check_qa_shortcut(self._turn("direct answer"), None)
        assert result is not None


async def test_graph_evaluation_keeps_its_counters_between_turns():
    """The graph's state is a value object, so the retry budget restarted every turn."""
    from victor.framework.agentic_graph.state import create_initial_state

    loop = AgenticLoop(orchestrator=None, enable_fulfillment_check=False)
    state = create_initial_state(
        query="q",
        context={"runtime_context_overrides": {"tool_budget": 3}},
    ).model_copy(update={"perception": {"intent": "ambiguous", "confidence": 0.1}})
    seen = []

    async def evaluate(perception, action_result, live_state, **_kwargs):
        seen.append(live_state.get("low_confidence_retries", 0))
        live_state["low_confidence_retries"] = seen[-1] + 1
        live_state["iteration"] = 99  # owned by the graph, must not leak into later turns
        return SimpleNamespace(
            evaluation=EvaluationResult(EvaluationDecision.RETRY, 0.1, "low"),
            turn_decision=TurnDecision(),
        )

    loop.evaluate_completed_turn = evaluate
    for _ in range(3):
        await loop.evaluate_graph_turn(state.perception, None, state.to_dict())

    assert seen == [0, 1, 2]
    assert loop._graph_evaluation_state == {"low_confidence_retries": 3}

    loop._reset_run_state()
    await loop.evaluate_graph_turn(state.perception, None, state.to_dict())
    assert seen[-1] == 0


@pytest.mark.parametrize(
    "context", [{}, {"max_iterations": 2}, {"iteration": 0}, {"iteration": 9, "max_iterations": 9}]
)
async def test_a_message_is_added_only_when_the_graph_runs_another_turn(context):
    """A caller's context may use the names of the graph's own counters."""
    from victor.framework.agentic_graph.nodes import decide_edge
    from victor.framework.agentic_graph.state import create_initial_state

    loop = AgenticLoop(orchestrator=None, enable_fulfillment_check=False)
    evaluation = EvaluationResult(EvaluationDecision.RETRY, 0.1, "low")
    seen, added = [], []

    async def evaluate(*_args, iteration, max_iterations, **_kwargs):
        seen.append((iteration, max_iterations))
        return SimpleNamespace(evaluation=evaluation, turn_decision=TurnDecision())

    loop.evaluate_completed_turn = evaluate
    loop._inject_decide_nudges = lambda *_args: added.append(seen[-1][0])
    state = create_initial_state(query="q", context=context, max_iterations=4)
    continued = []
    for turn in range(1, 5):
        state = state.model_copy(
            update={"iteration": turn, "perception": {"intent": "ambiguous", "confidence": 0.1}}
        )
        await loop.evaluate_graph_turn(state.perception, None, state.to_dict())
        if decide_edge(state) == "perceive":
            continued.append(turn)

    assert seen == [(1, 4), (2, 4), (3, 4), (4, 4)]
    assert added == continued == [1, 2, 3]
