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

"""What evaluation adds to a run's state can be saved, without the text tools returned."""

from __future__ import annotations

import copy
import json
import logging
from typing import Any

import pytest
from pydantic import ValidationError

from victor.agent.services.turn_execution_runtime import TurnResult
from victor.framework.agentic_loop import AgenticLoop
from victor.framework.criteria_gate import (
    CriteriaGate,
    CriteriaGateConfig,
    mirror_criteria_state,
)
from victor.framework.evaluation_nodes import EvaluationDecision, EvaluationResult
from victor.framework.loop_state import LoopState
from victor.framework.run_evidence import (
    CollectedEntries,
    RunEvidence,
    SavedEntry,
    add_entries,
    add_fields,
    fingerprint,
)
from victor.providers.base import CompletionResponse

GITHUB_KEY = "ghp_" + "a1B2" * 9
COMMIT = "11f6ad8ec52a2984abaafd7c3b516503785c2072"


def _found(**fields: Any) -> list[dict[str, Any]]:
    return [{"success": True, "name": "scan", "result": fields}]


class _Run:
    """A run of the graph's EVALUATE step, saved as JSON and continued before every turn."""

    def __init__(self, context, *, core, saves=True, forget=None):
        self.context, self.core, self.saves, self.forget = context, core, saves, forget
        self.loop = self._new_loop()
        self.iteration = 0

    def _new_loop(self):
        loop = AgenticLoop(orchestrator=None, enable_fulfillment_check=False)
        loop.criteria_gate = CriteriaGate(CriteriaGateConfig(enabled=True, max_downgrades=9))

        async def core(perception, action_result, state):
            return self.core(loop, state)

        loop._evaluate_core = core
        return loop

    def save_and_continue(self) -> str:
        saved = self.loop.snapshot_loop_state()
        text = saved.model_dump_json()
        if self.forget:
            blank = {self.forget: getattr(RunEvidence(), self.forget)}
            evidence = saved.run_evidence.model_copy(update=blank)
            saved = saved.model_copy(update={"run_evidence": evidence})
        self.loop = self._new_loop()
        self.loop.restore_loop_state(LoopState.model_validate_json(saved.model_dump_json()))
        return text

    async def turn(self, tools=()):
        if self.saves:
            self.save_and_continue()
        self.iteration += 1
        result = TurnResult(
            response=CompletionResponse(content=f"Turn {self.iteration}."),
            tool_results=list(tools),
            has_tool_calls=bool(tools),
            tool_calls_count=len(tools),
        )
        evaluation = await self.loop.evaluate_graph_turn(
            {"intent": "ambiguous", "confidence": 0.9},
            result,
            {"context": self.context, "iteration": self.iteration, "max_iterations": 20},
        )
        return evaluation.decision.name, evaluation.reason


def _done(loop, state):
    return EvaluationResult(EvaluationDecision.COMPLETE, 0.9, "done")


def _going(loop, state):
    return EvaluationResult(EvaluationDecision.CONTINUE, 0.5, "going on")


def _unsure(loop, state):
    unsure = EvaluationResult(EvaluationDecision.RETRY, 0.01, "unsure")
    return loop._evaluation_policy.apply_retry_budget(unsure, state, retry_limit=2)


def _reads_tool_evidence(loop, state):
    return _done(loop, state) if state.get("_successful_tool_evidence") else _going(loop, state)


# Field of the evidence -> the run's context, evaluator, tools of each turn, and decisions.
RUNS = {
    "collected": (
        {"criteria": {"bugs": 2}},
        _done,
        [_found(bugs=["a"]), _found(bugs=["a"]), _found(bugs=["b"])],
        ["RETRY", "RETRY", "COMPLETE"],
    ),
    "completion_marker": (
        {"complete_on_key": "admitted"},
        _going,
        [[], _found(admitted=True), []],
        ["CONTINUE", "COMPLETE", "COMPLETE"],
    ),
    "low_confidence_retries": ({}, _unsure, [[], [], []], ["RETRY", "RETRY", "FAIL"]),
    "tool_evidence": (
        {},
        _reads_tool_evidence,
        [[], _found(x=1), []],
        ["CONTINUE", "COMPLETE", "COMPLETE"],
    ),
}


async def _decisions(field, **options):
    context, core, turns, _ = RUNS[field]
    run = _Run(context, core=core, **options)
    return [await run.turn(tools) for tools in turns]


@pytest.mark.parametrize("field", sorted(RUNS))
async def test_a_run_continued_before_every_turn_decides_the_same(field):
    whole = await _decisions(field, saves=False)

    assert [decision for decision, _ in whole] == RUNS[field][3]
    assert await _decisions(field) == whole


@pytest.mark.parametrize("field", sorted(RUNS))
async def test_forgetting_a_field_changes_a_decision(field):
    whole = await _decisions(field, saves=False)

    assert await _decisions(field, forget=field) != whole


def test_every_field_has_a_run_above():
    assert set(RUNS) == set(RunEvidence.model_fields)


@pytest.mark.parametrize("seed", [["known"], ["known", "known"], {"known": 1}], ids=str)
async def test_entries_the_caller_gave_are_counted_once_in_a_continued_run(seed):
    """The context of a continued run still holds them, and so does the saved evidence."""
    found = ["a"] if isinstance(seed, list) else {"a": 1}
    context = {"criteria": {"bugs": len(seed) + 2}, "bugs": seed}
    before = copy.deepcopy(context)
    run = _Run(context, core=_done)

    assert (await run.turn(_found(bugs=found)))[0] == "RETRY"
    decision, reason = await run.turn(_found(bugs=type(seed)(seed)))

    assert decision == "RETRY"
    assert f"bugs: {len(seed) + 1}/{len(seed) + 2}" in reason
    assert context == before


async def test_an_evaluator_that_counts_entries_sees_the_same_number():
    seen = []

    def counts(loop, state):
        seen.append(len(state.get("sources") or []))
        return _going(loop, state)

    run = _Run({"criteria": {"sources": 9}}, core=counts)
    await run.turn(_found(sources=["a", "b"]))
    await run.turn()

    assert seen == [2, 2]


async def test_a_saved_run_holds_no_text_of_an_entry():
    run = _Run({"criteria": {"bugs": 9, "plan": 9}}, core=_going)
    await run.turn(_found(bugs=["patient 4711 is ill"], plan={"visit ward": "at nine"}))

    text = run.save_and_continue()

    assert not [word for word in ("4711", "ward", "nine") if word in text]
    assert [part["kind"] for part in json.loads(text)["run_evidence"]["collected"]] == [
        "list",
        "dict",
    ]


async def test_a_withheld_entry_is_missing_until_it_is_collected_again(caplog):
    run = _Run({"criteria": {"bugs": 2}}, core=_done, saves=False)
    secret = {"password": "hunter2"}
    assert (await run.turn(_found(bugs=["a", secret])))[0] == "COMPLETE"

    with caplog.at_level(logging.WARNING, logger="victor.framework.run_evidence"):
        saved = json.loads(run.save_and_continue())

    (bugs,) = saved["run_evidence"]["collected"]
    assert (len(bugs["fingerprints"]), bugs["withheld"]) == (1, 1)
    assert fingerprint(secret) not in json.dumps(saved["run_evidence"])
    assert "1 collected entries were not saved" in caplog.text
    assert "hunter2" not in caplog.text
    assert (await run.turn())[0] == "RETRY"
    assert (await run.turn(_found(bugs=[secret])))[0] == "COMPLETE"


async def test_a_second_run_does_not_keep_the_first_ones_evidence():
    run = _Run({"criteria": {"bugs": 1}}, core=_done, saves=False)
    await run.turn(_found(bugs=["a"]))

    run.loop._reset_run_state()

    assert run.loop.snapshot_loop_state() == LoopState.empty()
    assert (await run.turn())[0] == "RETRY"


async def test_a_value_the_caller_did_not_declare_is_not_saved():
    def notes(loop, state):
        state["notes"] = ["scratch"]
        state["ready"] = True
        return _going(loop, state)

    run = _Run({"criteria": {"bugs": 1}}, core=notes, saves=False)
    await run.turn()

    assert run.loop.snapshot_loop_state().run_evidence == RunEvidence()


@pytest.mark.parametrize(
    "entry",
    [
        {"password": "hunter2"},
        {"finding": {"headers": [["Authorization", "Basic abc"]]}},
        f"leaked key {GITHUB_KEY}",
        {"line": f"key {GITHUB_KEY}"},
        "password: hunter2222",
        "postgres://user:pw@host/db",
        float("nan"),
        {1: "a"},
        object(),
        "lone surrogate \ud800",
    ],
    ids=repr,
)
def test_an_entry_that_may_be_a_credential_or_cannot_be_stored_is_withheld(entry):
    part = CollectedEntries.of("bugs", ["fine", entry])

    assert (part.fingerprints, part.withheld) == ([fingerprint("fine")], 1)


@pytest.mark.parametrize(
    "entry",
    ["src/auth.py:12 no check", COMMIT, {"usage": {"total_tokens": 5}}, 3, 0.5, None, ["a", 1]],
    ids=repr,
)
def test_an_ordinary_entry_is_saved(entry):
    part = CollectedEntries.of("bugs", [entry])

    assert (part.fingerprints, part.withheld) == ([fingerprint(entry)], 0)


def test_under_a_name_that_says_credential_nothing_is_saved():
    assert CollectedEntries.of("api_keys", ["hunter2"]).withheld == 1
    assert CollectedEntries.of("passwords", {"hunter2": 1}).fingerprints == []


def test_saving_a_continued_run_again_keeps_its_entries():
    first = CollectedEntries.of("bugs", ["a", {"b": 1}])

    assert CollectedEntries.of("bugs", first.held()) == first


@pytest.mark.parametrize(
    ("left", "right"),
    [(1, 1.0), (1, True), (0.0, -0.0), ({"a": 1, "b": 2}, {"b": 2.0, "a": 1})],
    ids=repr,
)
def test_entries_the_live_run_calls_equal_have_one_fingerprint(left, right):
    assert left == right
    assert fingerprint(left) == fingerprint(right)


@pytest.mark.parametrize(
    ("left", "right"),
    [(1, "1"), (0, None), (0.1, 0.1 + 2**-56), ("é", "e\u0301"), (["a"], "a"), ([], {})],
    ids=repr,
)
def test_entries_the_live_run_tells_apart_have_two(left, right):
    assert left != right
    assert fingerprint(left) != fingerprint(right)


def test_the_fingerprint_does_not_change():
    """A saved run is read by later releases and by the shared core."""
    entry = {"b": [1, 0.1, None, True], "a": "é\n"}

    assert fingerprint(entry) == "39cb1cb9695e017ded95461cc132a0163434597c8b36511ab74bd7afec316d55"


def test_a_reported_entry_takes_its_saved_place():
    held = CollectedEntries.of("bugs", ["a", "b", "a"]).held()

    assert add_entries(held, ["b", "c"]) == [fingerprint("a"), "b", fingerprint("a"), "c"]
    assert all(isinstance(entry, SavedEntry) for entry in held)

    fields = CollectedEntries.of("bugs", {"a": 1, "b": 2}).held()
    assert add_fields(fields, {"b": 3, "c": 4}) == {fingerprint("a"): None, "b": 3, "c": 4}


def test_a_continued_list_still_ignores_a_dict():
    state = {"criteria": {"bugs": 2}, "bugs": CollectedEntries.of("bugs", ["a"]).held()}

    assert mirror_criteria_state(state, _found(bugs={"b": 1})) == {}
    assert len(state["bugs"]) == 1


@pytest.mark.parametrize(
    "damage",
    [
        {"fingerprints": ["the entry itself"]},
        {"fingerprints": ["A" * 64]},
        {"kind": "set"},
        {"withheld": -1},
        {"text": ["a"]},
    ],
    ids=str,
)
def test_damaged_entries_are_refused(damage):
    data = CollectedEntries.of("bugs", ["a"]).model_dump()

    with pytest.raises(ValidationError):
        CollectedEntries.model_validate({**data, **damage})
