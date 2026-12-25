"""What the loop itself remembers about a run, as one saved record (FEP-0052 phase 1)."""

from __future__ import annotations

import json
from functools import lru_cache, partial
from typing import NamedTuple
from unittest.mock import MagicMock

import pytest
from pydantic import ValidationError

from victor.agent.services.turn_execution_runtime import TurnResult
from victor.agent.turn_policy import TurnObservation
from victor.framework.agentic_loop import AgenticLoop
from victor.framework.criteria_gate import CriteriaGateHistory
from victor.framework.effect_gate import (
    EffectClass,
    EffectGate,
    EffectGateConfig,
    EffectGateHistory,
    EffectLedgerHistory,
    EffectRecord,
)
from victor.framework.evaluation_nodes import EvaluationDecision, EvaluationResult
from victor.framework.loop_state import LOOP_STATE_SCHEMA_VERSION, LoopState
from victor.providers.base import CompletionResponse

WRITE = {"tool_name": "write", "args": {"file_path": "a.py"}, "success": True}
GUIDE = {"tool_name": "write", "args": {"file_path": "guide.md"}, "success": True}
EDIT = {"tool_name": "edit", "args": {"file_path": "a.py"}, "success": True}
REFUSED = {
    "tool_name": "edit",
    "args": {"file_path": "b.py"},
    "success": False,
    "error": "Permission denied: token-do-not-log",
}
READ = {"tool_name": "read", "args": {"file_path": "src/x.py"}, "success": True}
TESTS = {"tool_name": "shell", "args": {"cmd": "pytest tests/test_a.py"}, "success": True}


def _turn(content="", tools=()):
    tools = list(tools)
    return TurnResult(
        response=CompletionResponse(content=content, metadata={}),
        tool_results=tools,
        has_tool_calls=bool(tools),
        tool_calls_count=len(tools),
    )


def _complete(score=0.9):
    return EvaluationResult(decision=EvaluationDecision.COMPLETE, score=score, reason="core done")


def _continue(score=0.5):
    return EvaluationResult(decision=EvaluationDecision.CONTINUE, score=score, reason="keep going")


def _loop(config):
    # A stand-in for the runtime intelligence service: building the real one reads every
    # saved feedback payload, which has nothing to do with these tests.
    return AgenticLoop(
        orchestrator=MagicMock(spec=[]),
        runtime_intelligence=MagicMock(spec=["perception_integration"]),
        enable_fulfillment_check=False,
        plateau_window=2,
        config=dict(config),
    )


def _listed(makers):
    """A stand-in for the completion cascade: the result each callable makes, one per turn.

    Each turn gets a result of its own, because the gates annotate the result they are given.
    ``make`` starts the list over, once per run.
    """

    def make():
        pending = iter(makers)

        async def evaluate(loop, perception, action_result, state):
            return next(pending)()

        return evaluate

    return make


def _once_everything_is_collected():
    """A stand-in that, like the real cascade's auto-derived criteria, reads the builder."""

    def make():
        async def evaluate(loop, perception, action_result, state):
            built = loop.criteria_builder.build()
            collected = (
                {"a.py", "guide.md"} <= set(built.file_paths)
                and bool(built.test_files)
                and bool(built.doc_files)
                and bool(built.original_error)
            )
            if not collected:
                return _continue()
            # The third turn collects the last piece; later turns only remember it.
            return _complete(0.8 if len(loop._progress_scores) == 2 else 0.9)

        return evaluate

    return make


def _finding(name):
    return {"tool_name": "lookup", "args": {"query": "q"}, "success": True, "findings": [name]}


EFFECT, CRITERIA, AUDITOR = (
    {"enable_effect_gate": True},
    {"enable_criteria_gate": True},
    {"enable_per_turn_auditor": True},
)
ALL_GATES = {**EFFECT, **CRITERIA, **AUDITOR}

# Each scenario: the loop's config and state, its turns and what the stand-in cascade
# returns for each. Claims are short and unlike each other, so the turn decision's own
# repetition and search rules stay out of the way of the parts under test.
SCENARIOS = {
    "effect": {
        "config": ALL_GATES,
        "state": {"task_type": "bug_fix"},
        "core": _listed([_complete] * 5),
        "turns": [
            _turn("Fixed it (1)."),
            _turn("Fixed it (2).", [READ]),
            _turn("Fixed it (3)."),
            _turn("Ran the tests.", [TESTS]),
            _turn("All green now."),
        ],
        "decisions": ["RETRY", "RETRY", "COMPLETE", "COMPLETE", "COMPLETE"],
    },
    "grounded": {
        "config": EFFECT,
        "state": {"task_type": "question"},
        "core": _listed([_complete, _complete, _continue, _complete, _complete]),
        "turns": [
            _turn("The answer is four."),
            _turn("Still four.", [REFUSED]),
            _turn("Looking it up.", [READ]),
            _turn("It is four, as the source shows."),
            _turn("Four, confirmed."),
        ],
        "decisions": ["COMPLETE", "RETRY", "CONTINUE", "COMPLETE", "COMPLETE"],
    },
    "criteria": {
        "config": CRITERIA,
        "state": {"task_type": "question", "criteria": {"findings": 2}},
        "core": _listed([_complete] * 3),
        "turns": [
            _turn("Found the first.", [_finding("a")]),
            _turn("Found it again.", [_finding("a")]),
            _turn("Found the second.", [_finding("b")]),
        ],
        "decisions": ["RETRY", "RETRY", "COMPLETE"],
    },
    "auditor": {
        "config": AUDITOR,
        "state": {"task_type": "question"},
        "core": _listed([_complete, _continue, _complete, _continue, _complete]),
        "turns": [
            _turn(),
            _turn("Reading.", [READ]),
            _turn(),
            _turn("Reading more.", [READ]),
            _turn(),
        ],
        "decisions": ["RETRY", "CONTINUE", "RETRY", "CONTINUE", "COMPLETE"],
    },
    "builder": {
        "config": {},
        "state": {"task_type": "bug_fix"},
        "core": _once_everything_is_collected(),
        "turns": [
            _turn("Could not edit it.", [REFUSED]),
            _turn("Wrote the guide.", [GUIDE]),
            _turn("Edited and tested.", [EDIT, TESTS]),
            _turn("Summing up."),
            _turn("Done here."),
        ],
        "decisions": ["CONTINUE", "CONTINUE", "COMPLETE", "COMPLETE", "COMPLETE"],
    },
    "backslide": {
        "config": {},
        "state": {"task_type": "question"},
        "core": _listed(
            [partial(_complete, 0.9), partial(_complete, 0.5), partial(_complete, 0.6)]
        ),
        "turns": [
            _turn("Surely done.", [READ]),
            _turn("Mostly done."),
            _turn("Done after all.", [READ]),
        ],
        "decisions": ["COMPLETE", "CONTINUE", "COMPLETE"],
    },
    "spin": {
        "config": {},
        "state": {"task_type": "question"},
        "core": _listed([_complete] * 3),
        "turns": [_turn("Done (1)."), _turn("Done (2)."), _turn("Done (3).")],
        "decisions": ["COMPLETE", "COMPLETE", "COMPLETE"],
    },
}

# What the loop decides on, and the scenario above that shows it. A field is listed
# only where forgetting it changes an outcome.
DECIDED = {
    "turn": ["spin"],
    "effect_gate.downgrades": ["effect"],
    "effect_gate.turn_index": ["effect"],
    "effect_gate.ledger.evidence": ["effect"],
    "effect_gate.ledger.attempted_tool_calls": ["grounded"],
    "effect_gate.ledger.successful_tool_calls": ["grounded"],
    "criteria_gate.downgrades": ["criteria"],
    "per_turn_auditor.alarms": ["auditor"],
    "criteria_builder.errors": ["builder"],
    "criteria_builder.written_files": ["builder"],
    "criteria_builder.edited_files": ["builder"],
    "criteria_builder.test_files": ["builder"],
    "criteria_builder.doc_files": ["builder"],
    "counters.progress_scores": ["effect"],
    "counters.score_history": ["backslide"],
}

# Saved and restored with the rest, though nothing in these scenarios reads them. The retry
# count and the signature are read where a failed verification re-enters the loop and where
# LSP context is injected. The unmet list and the auditor's turn count are written, but
# nothing reads them today.
CARRIED = {
    "criteria_gate.last_unmet",
    "per_turn_auditor.turn_index",
    "counters.verify_retries",
    "counters.last_lsp_signature",
}

# Decided on through the graph's EVALUATE step, which these scenarios do not take:
# test_run_evidence.py shows these.
SHOWN_ELSEWHERE = {
    "run_evidence.low_confidence_retries",
    "run_evidence.tool_evidence",
    "run_evidence.completion_marker",
    "run_evidence.collected",
}

SECTIONS = (
    "effect_gate",
    "criteria_gate",
    "per_turn_auditor",
    "criteria_builder",
    "counters",
    "run_evidence",
)
# A directory that does not exist, so the effect gate judges no file against this checkout.
NOWHERE = "/nonexistent-loop-state-workspace"


class RecordedTurn(NamedTuple):
    """What the loop concluded about one turn."""

    decision: str
    score: float
    reason: str
    metadata: dict
    nudge: str | None
    adaptive: str | None
    spin: str


async def _run(scenario, *, continue_from_saved, forget=None):
    """Evaluate every turn, optionally continuing each turn from the saved loop state.

    Returns, for each turn, everything the loop concluded (the evaluation, the turn
    decision's nudge, the adaptive-termination verdict and the spin state) and the state
    saved after it.
    The run's own state travels with the caller, as the graph's state does.
    """
    loop = _loop(scenario["config"])
    state = {"workspace": NOWHERE, **scenario["state"]}
    evaluate = scenario["core"]()
    outcomes, states = [], []
    for iteration, turn in enumerate(scenario["turns"], start=1):
        if continue_from_saved:
            saved = loop.snapshot_loop_state()
            if forget:
                saved = _blank(saved, LoopState.empty(), forget.split("."))
            loop = _loop(scenario["config"])
            loop.restore_loop_state(LoopState.model_validate_json(saved.model_dump_json()))
        loop._evaluate_core = partial(evaluate, loop)
        outcome = await loop.evaluate_completed_turn(
            None, turn, state, iteration=iteration, max_iterations=20
        )
        evaluation = outcome.evaluation
        adaptive = loop._check_adaptive_termination(iteration, evaluation, state, turn)
        outcomes.append(
            RecordedTurn(
                evaluation.decision.name,
                evaluation.score,
                evaluation.reason,
                evaluation.metadata,
                outcome.turn_decision.nudge_kind,
                adaptive and adaptive.name,
                loop.spin_detector.state.name,
            )
        )
        states.append(loop.snapshot_loop_state())
    return outcomes, states


def _blank(node, empty, parts):
    """A copy of ``node`` with the value at ``parts`` taken from its empty twin."""
    head, rest = parts[0], parts[1:]
    start = getattr(empty, head)
    value = start if not rest else _blank(getattr(node, head), start, rest)
    return node.model_copy(update={head: value})


_BASELINE = {}


async def _whole(name):
    """The uninterrupted run of a scenario, evaluated once per test session.

    Building a loop is slow enough that recomputing it for every parameter would dominate
    this file. A finished run is not touched again, so keeping its result changes nothing.
    """
    if name not in _BASELINE:
        _BASELINE[name] = await _run(SCENARIOS[name], continue_from_saved=False)
    return _BASELINE[name]


def _decisions(outcomes):
    return [outcome.decision for outcome in outcomes]


def _grounding(outcomes, turn):
    return outcomes[turn - 1].metadata["effect_gate"]["satisfied_by"]["grounding"]


# --- the scenarios reach what they list -----------------------------------------------------------


@pytest.mark.parametrize("name", sorted(SCENARIOS))
async def test_the_runs_reach_the_decisions_they_list(name):
    outcomes, _ = await _whole(name)

    assert _decisions(outcomes) == SCENARIOS[name]["decisions"]


async def test_the_scenarios_show_the_parts_they_are_used_for():
    outcomes, _ = await _whole("effect")
    assert outcomes[2].metadata["effect_gate_exhausted"] is True
    check = outcomes[3].metadata["effect_gate"]["satisfied_by"]["effects"][0]
    assert (check["effect_class"], check["turn_index"]) == ("verified_check", 4)
    # The last claim is satisfied by the test run an earlier turn made.
    assert outcomes[4].metadata["effect_gate"]["satisfied_by"]["effects"] == [check]
    assert [outcome.adaptive for outcome in outcomes] == [
        None,
        None,
        "EXTEND",
        None,
        "PLATEAU",  # two equal scores and no tool activity
    ]

    outcomes, _ = await _whole("grounded")
    assert [_grounding(outcomes, turn) for turn in (1, 4, 5)] == [
        "direct_answer_no_tools",
        "read_evidence_or_file_references",
        "read_evidence_or_file_references",
    ]

    outcomes, _ = await _whole("criteria")
    assert [outcome.metadata["criteria_gate"] for outcome in outcomes[:2]] == [
        {"downgrade": 1, "unmet": ["findings"]},
        {"downgrade": 2, "unmet": ["findings"]},
    ]

    outcomes, _ = await _whole("auditor")
    assert outcomes[4].metadata["per_turn_auditor_exhausted"] is True

    outcomes, _ = await _whole("spin")
    # The spin state is reached; turning it into a stop is the real cascade's job.
    assert [outcome.spin for outcome in outcomes] == ["NORMAL", "WARNING", "TERMINATED"]


# --- a run continued from its saved state decides the same ----------------------------------------


@pytest.mark.parametrize("name", sorted(SCENARIOS))
async def test_a_run_continued_from_its_saved_state_decides_the_same(name):
    scenario = SCENARIOS[name]

    whole, whole_states = await _whole(name)
    resumed, resumed_states = await _run(scenario, continue_from_saved=True)

    assert resumed == whole
    assert resumed_states == whole_states


@pytest.mark.parametrize(
    "field,scenario", sorted((field, name) for field, names in DECIDED.items() for name in names)
)
async def test_forgetting_a_decided_field_changes_what_the_loop_decides(field, scenario):
    """So a part that kept such a value outside the saved state would be caught above."""
    resumed, _ = await _run(SCENARIOS[scenario], continue_from_saved=True, forget=field)
    whole, _ = await _whole(scenario)

    assert resumed != whole


def test_every_field_is_known_to_be_decided_on_or_only_carried():
    state = LoopState.empty()
    fields = {"turn"}
    for section in SECTIONS:
        part = getattr(state, section)
        fields.update(
            f"{section}.{field}" for field in type(part).model_fields if field != "ledger"
        )
    fields.update(
        f"effect_gate.ledger.{field}" for field in type(state.effect_gate.ledger).model_fields
    )

    assert set(DECIDED) | CARRIED | SHOWN_ELSEWHERE == fields


async def test_that_comparison_fails_when_the_saved_state_is_dropped(monkeypatch):
    """Otherwise the tests above would pass for a loop that saves nothing."""
    monkeypatch.setattr(AgenticLoop, "restore_loop_state", lambda self, state: None)

    for name in ("spin", "builder", "auditor"):
        resumed, _ = await _run(SCENARIOS[name], continue_from_saved=True)
        whole, _ = await _whole(name)
        assert resumed != whole, name


# --- saving ---------------------------------------------------------------------------------------


@pytest.mark.parametrize("config", [{}, ALL_GATES], ids=["gates-off", "gates-on"])
def test_a_new_loop_starts_from_the_empty_state(config):
    assert _loop(config).snapshot_loop_state() == LoopState.empty()


async def test_state_round_trips_through_json():
    loop = _loop(ALL_GATES)
    loop.effect_gate.record(
        _turn("Ran the tests.", [TESTS, REFUSED, WRITE]), {"task_type": "bug_fix"}
    )
    loop.criteria_builder.record_tool_result(
        {"tool_name": "write", "args": {"file_path": "résumé.md"}, "success": True}
    )
    loop.criteria_builder.record_tool_result(REFUSED)
    loop.criteria_builder.record_tool_result(EDIT)
    loop.per_turn_auditor.apply(_complete(), _turn())
    await loop.criteria_gate.apply(_complete(), _turn(), {"criteria": {"findings": 2}})
    loop.turn_evaluation_controller.evaluate(
        TurnObservation(content="A long enough answer to be kept word for word.", iteration=1),
        record_spin=True,
    )
    loop.spin_detector.record_turn(has_tool_calls=True, tool_count=1, tool_signatures={"read:x"})
    loop._progress_scores.extend([0.25, 0.5])
    loop._score_history.append(0.75)
    loop._verify_retries = 2
    loop._last_lsp_signature = "sha256:abc"

    saved = loop.snapshot_loop_state()
    text = saved.model_dump_json()
    loaded = LoopState.model_validate_json(text)

    assert loaded == saved
    data = json.loads(text)
    assert data["schema_version"] == LOOP_STATE_SCHEMA_VERSION == "victor.loop.state.v1"
    assert [item["effect_class"] for item in data["effect_gate"]["ledger"]["evidence"]] == [
        "verified_check",
        "workspace_delta",
    ]
    assert loaded.effect_gate.ledger.attempted_tool_calls == 3
    assert loaded.effect_gate.ledger.successful_tool_calls == 2
    assert loaded.criteria_gate.downgrades == 1
    assert loaded.criteria_gate.last_unmet == ["findings"]
    assert loaded.per_turn_auditor.alarms == 1
    # Kept word for word, which is why the record must be filtered before it is written.
    assert loaded.criteria_builder.errors == ["Permission denied: token-do-not-log"]
    assert loaded.criteria_builder.doc_files == ["résumé.md"]
    assert loaded.counters.model_dump() == {
        "progress_scores": [0.25, 0.5],
        "score_history": [0.75],
        "verify_retries": 2,
        "last_lsp_signature": "sha256:abc",
    }
    assert loaded.turn.spin.turn_signatures == [{"read:x"}]
    assert loaded.turn.content_repetition.previous_content.startswith("A long enough")

    other = _loop(ALL_GATES)
    other.restore_loop_state(loaded)

    assert other.snapshot_loop_state() == saved
    # The evidence is live again: the gate can still tell a check from a delta.
    assert [e.effect_class for e in other.effect_gate.ledger.candidate_effects()] == [
        EffectClass.VERIFIED_CHECK,
        EffectClass.WORKSPACE_DELTA,
    ]


def test_a_saved_state_does_not_change_when_the_run_goes_on():
    loop = _loop(ALL_GATES)
    loop.effect_gate.record(_turn("Wrote it.", [WRITE]), {"task_type": "bug_fix"})
    saved = loop.snapshot_loop_state()

    loop.effect_gate.record(_turn("Ran the tests.", [TESTS]), {"task_type": "bug_fix"})
    loop._progress_scores.append(0.9)
    loop.criteria_builder.record_tool_result(REFUSED)

    assert len(saved.effect_gate.ledger.evidence) == 1
    assert saved.effect_gate.ledger.attempted_tool_calls == 1
    assert saved.counters.progress_scores == []
    assert saved.criteria_builder.errors == []
    assert len(loop.snapshot_loop_state().effect_gate.ledger.evidence) == 2


async def test_restore_keeps_the_loops_own_settings():
    spent = _loop(ALL_GATES)
    claim = _turn("Fixed it.")
    for _ in range(2):
        await spent.effect_gate.apply(_complete(), claim, {"task_type": "bug_fix"})
    await spent.criteria_gate.apply(_complete(), claim, {"criteria": {"findings": 2}})
    saved = spent.snapshot_loop_state()

    roomier = _loop(
        {**ALL_GATES, "effect_gate_max_downgrades": 5, "criteria_gate_max_downgrades": 7}
    )
    roomier.restore_loop_state(saved)

    assert saved.effect_gate.downgrades == 2
    assert saved.criteria_gate.downgrades == 1
    assert roomier.effect_gate.config.max_downgrades == 5
    assert roomier.criteria_gate.config.max_downgrades == 7
    # The next claim spends the third of five, where the saved loop's budget was spent.
    outcome = await roomier.effect_gate.apply(_complete(), claim, {"task_type": "bug_fix"})
    assert outcome.decision == EvaluationDecision.RETRY
    assert outcome.metadata["completion_without_effect"] is True
    assert roomier.effect_gate.snapshot().downgrades == 3


def test_a_disabled_effect_gate_has_no_memory_to_restore():
    gate = EffectGate(EffectGateConfig(enabled=False))
    spent = EffectGateHistory(
        ledger=EffectLedgerHistory(
            evidence=[EffectRecord(effect_class="verified_check", tool_name="test")]
        ),
        downgrades=1,
        turn_index=3,
    )

    gate.restore(spent)

    assert gate.snapshot() == EffectGateHistory(ledger=EffectLedgerHistory())


@pytest.mark.parametrize("scores", ["_progress_scores", "_score_history"])
def test_a_score_json_cannot_carry_is_refused_when_the_state_is_saved(scores):
    """Refused where it is saved, not when the saved state is read back later."""
    loop = _loop({})
    getattr(loop, scores).append(float("nan"))

    with pytest.raises(ValidationError):
        loop.snapshot_loop_state()


def test_a_loop_built_without_the_criteria_gate_is_saved_with_an_empty_section():
    loop = _loop(ALL_GATES)
    del loop.criteria_gate

    loop._reset_run_state()  # what every run start does

    assert loop.snapshot_loop_state().criteria_gate == CriteriaGateHistory()


def test_the_saved_turn_state_is_the_one_the_loop_decides_with():
    loop = _loop({})
    loop.spin_detector.record_turn(has_tool_calls=False)
    loop.spin_detector.record_turn(has_tool_calls=False)

    saved = loop.snapshot_loop_state()

    assert saved.turn.spin.consecutive_no_tool_turns == 2
    assert saved.turn == loop.turn_evaluation_controller.snapshot()
    assert loop.turn_evaluation_controller.spin_detector is loop.spin_detector


# --- a new run ------------------------------------------------------------------------------------


@pytest.mark.parametrize("config", [{}, ALL_GATES], ids=["gates-off", "gates-on"])
async def test_a_reset_and_an_empty_restore_leave_the_same_memory(config):
    loop = _loop(config)
    loop.effect_gate.record(_turn("Ran the tests.", [TESTS]), {"task_type": "bug_fix"})
    await loop.criteria_gate.apply(_complete(), _turn(), {"criteria": {"findings": 2}})
    loop.per_turn_auditor.apply(_complete(), _turn())
    loop.criteria_builder.record_tool_result(REFUSED)
    loop._progress_scores.append(0.4)
    loop._score_history.append(0.4)
    loop._verify_retries = 1
    loop._last_lsp_signature = "sha256:abc"
    loop._graph_evaluation_state = {"low_confidence_retries": 1}

    loop._reset_run_state()

    assert loop.snapshot_loop_state() == LoopState.empty()
    assert loop._graph_evaluation_state == {}

    loop._progress_scores.append(0.4)
    loop._graph_evaluation_state = {"low_confidence_retries": 1}
    loop.restore_loop_state(LoopState.empty())

    assert loop.snapshot_loop_state() == LoopState.empty()
    assert loop._graph_evaluation_state == {}


# --- a damaged record is refused, not read as an empty memory -------------------------------------


@lru_cache(maxsize=1)
def _saved_text():
    loop = _loop(ALL_GATES)
    loop.effect_gate.record(_turn("Ran the tests.", [TESTS]), {"task_type": "bug_fix"})
    return loop.snapshot_loop_state().model_dump_json()


def _data():
    """A fresh copy of one saved state, as the dictionary JSON turns it into."""
    return json.loads(_saved_text())


def _refused(data):
    with pytest.raises(ValidationError):
        LoopState.model_validate(data)


@pytest.mark.parametrize("section", ["turn", *SECTIONS])
def test_a_missing_section_is_refused(section):
    data = _data()
    del data[section]

    _refused(data)


def test_an_unknown_key_version_or_effect_class_is_refused():
    data = _data()
    data["spinner"] = {}
    _refused(data)

    data = _data()
    data["criteria_gate"]["budget"] = 3
    _refused(data)

    data = _data()
    data["schema_version"] = "victor.loop.state.v2"
    _refused(data)

    data = _data()
    data["effect_gate"]["ledger"]["evidence"][0]["effect_class"] = "made_up"
    _refused(data)


@pytest.mark.parametrize("value", [True, 1.0, -1, "1"])
def test_a_counter_must_be_a_whole_non_negative_number(value):
    data = _data()
    data["counters"]["verify_retries"] = value

    _refused(data)
