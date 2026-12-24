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

"""What one run collects stays with that run.

Evaluation adds to the state it is given. The lists in that state may belong to the
caller's run context or to a graph state, which is a value object. Editing them in place
let a second run with the same context complete on what the first one had found.
"""

from __future__ import annotations

import copy
from typing import Any

import pytest

from victor.agent.services.turn_execution_runtime import TurnResult
from victor.framework.agentic_graph.nodes import evaluate_node
from victor.framework.agentic_graph.state import AgenticLoopStateModel, create_initial_state
from victor.framework.agentic_loop import AgenticLoop, _GraphEvaluatorAdapter
from victor.framework.criteria_gate import (
    CriteriaGate,
    CriteriaGateConfig,
    mirror_criteria_state,
)
from victor.framework.evaluation_nodes import EvaluationDecision, EvaluationResult
from victor.providers.base import CompletionResponse


def _found(*bugs: str) -> list[dict[str, Any]]:
    return [{"success": True, "name": "scan", "result": {"bugs": list(bugs)}}]


def _loop(monkeypatch: pytest.MonkeyPatch) -> AgenticLoop:
    """A loop whose evaluator always says the task is complete; only the gate can object."""
    loop = AgenticLoop(orchestrator=None, enable_fulfillment_check=False)
    loop.criteria_gate = CriteriaGate(CriteriaGateConfig(enabled=True))

    async def complete(*_args: Any, **_kwargs: Any) -> EvaluationResult:
        return EvaluationResult(EvaluationDecision.COMPLETE, 0.9, "done")

    monkeypatch.setattr(loop, "_evaluate_core", complete)
    return loop


def _state(context: dict[str, Any]) -> AgenticLoopStateModel:
    return create_initial_state(query="find the bugs", context=context).model_copy(
        update={"perception": {"intent": "ambiguous", "confidence": 0.9}, "iteration": 1}
    )


async def _turn(
    loop: AgenticLoop,
    state: AgenticLoopStateModel,
    tools: list[dict[str, Any]],
    *,
    fails: bool = False,
) -> AgenticLoopStateModel:
    """One EVALUATE step through the graph's node, as a run takes it."""
    turn = TurnResult(
        response=CompletionResponse(content="Everything is done, the list is complete."),
        tool_results=tools,
        has_tool_calls=bool(tools),
        tool_calls_count=len(tools),
    )
    adapter = _GraphEvaluatorAdapter(loop.evaluate_graph_turn, _live_action_result=lambda: turn)
    result = await evaluate_node(state, evaluator=adapter, enable_fulfillment_check=False)
    assert ("error" in result.evaluation) is fails, result.evaluation
    return result


@pytest.mark.parametrize("seed", [[], ["known"]], ids=["empty-list", "seeded-list"])
async def test_a_second_run_with_the_same_context_starts_without_the_first_ones_entries(
    monkeypatch, seed
):
    context = {"criteria": {"bugs": len(seed) + 2}, "bugs": seed}
    before = copy.deepcopy(context)

    first = await _turn(_loop(monkeypatch), _state(context), _found("a", "b"))
    second = await _turn(_loop(monkeypatch), _state(context), [])

    assert first.evaluation["decision"] == "complete"
    assert second.evaluation["decision"] == "retry", "completed on what another run had found"
    assert context == before, "a run changed its caller's context"


@pytest.mark.parametrize("key", ["bugs", "plan", "topology_events"])
@pytest.mark.parametrize("seeded", [True, False])
async def test_entries_add_up_over_the_turns_of_one_run(monkeypatch, key, seeded):
    """Also under a name the graph's own state uses."""
    loop = _loop(monkeypatch)
    state = _state({"criteria": {key: 2}, **({key: []} if seeded else {})})

    state = await _turn(loop, state, [{"success": True, key: ["a"]}])
    assert state.evaluation["decision"] == "retry"
    state = await _turn(loop, state, [{"success": True, key: ["b"]}])

    assert state.evaluation["decision"] == "complete"


@pytest.mark.parametrize("context", [{}, {"bugs": []}], ids=["unseeded", "seeded"])
async def test_a_failed_evaluation_keeps_what_the_turn_found(monkeypatch, context):
    loop = _loop(monkeypatch)
    state = _state({"criteria": {"bugs": 2}, **context})
    core = loop._evaluate_core

    async def broken(*_args: Any, **_kwargs: Any) -> EvaluationResult:
        raise RuntimeError("evaluator down")

    monkeypatch.setattr(loop, "_evaluate_core", broken)
    state = await _turn(loop, state, _found("a"), fails=True)
    monkeypatch.setattr(loop, "_evaluate_core", core)
    state = await _turn(loop, state, _found("b"))

    assert state.evaluation["decision"] == "complete"
    assert [e["failure_type"] for e in state.degradation_events] == ["EVALUATION_ERROR"]


@pytest.mark.parametrize("context", [{}, {"degradation_events": [{"turn": "the caller's"}]}])
async def test_a_degradation_event_is_in_the_next_state_and_not_in_the_last(monkeypatch, context):
    loop = _loop(monkeypatch)

    async def degraded(_perception: Any, _action: Any, state: dict[str, Any], *_a: Any, **_k: Any):
        from victor.framework.agentic_loop import _add_event

        _add_event(state, "degradation_events", {"kind": "stuck", "turn": state["iteration"]})
        return EvaluationResult(EvaluationDecision.RETRY, 0.1, "stuck")

    monkeypatch.setattr(loop, "_evaluate_core", degraded)
    first = _state(context)
    second = await _turn(loop, first, [])
    third = await _turn(loop, second.model_copy(update={"iteration": 2}), [])

    assert first.degradation_events == [], "evaluation changed a frozen state"
    assert [event["turn"] for event in second.degradation_events] == [1]
    assert [event["turn"] for event in third.degradation_events] == [1, 2]
    assert len(context.get("degradation_events", [])) <= 1, "the caller's list was changed"


@pytest.mark.parametrize(
    ("held", "reported", "collected"),
    [(["a"], ["a", "b", "b"], ["a", "b"]), ({"a": 1}, {"a": 2, "b": 3}, {"a": 2, "b": 3})],
    ids=["list", "dict"],
)
def test_mirroring_leaves_the_held_collection_alone(held, reported, collected):
    before = copy.deepcopy(held)
    state = {"criteria": {"bugs": 1}, "bugs": held}

    assert mirror_criteria_state(state, [{"success": True, "bugs": reported}]) == {"bugs": 2}

    assert state["bugs"] == collected
    assert held == before


@pytest.mark.parametrize("reported", [["a"], {"a": 1}], ids=["list", "dict"])
def test_a_field_that_is_not_set_yet_collects_entries(reported):
    state = {"criteria": {"plan": 1}, "plan": None}

    assert mirror_criteria_state(state, [{"success": True, "plan": reported}]) == {"plan": 1}

    assert state["plan"] == reported
