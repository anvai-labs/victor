"""The settings a run decides with are fixed when it starts (FEP-0052 phase 1)."""

from __future__ import annotations

import contextlib
import json
import sys
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from pydantic import ValidationError

from victor.config.exploration_settings import ExplorationSettings
from victor.core.feature_flags import FeatureFlag, get_feature_flag_manager
from victor.core.runtime_evaluation_policy import RuntimeEvaluationPolicy
from victor.framework.agentic_loop import AgenticLoop
from victor.framework.evaluation_nodes import EvaluationDecision, EvaluationResult
from victor.framework.run_config import RUN_CONFIG_SCHEMA_VERSION, RunConfig


@pytest.fixture
def edge_model():
    """Switch USE_EDGE_MODEL, and put it back afterwards."""
    manager = get_feature_flag_manager()
    before = manager.is_enabled(FeatureFlag.USE_EDGE_MODEL)

    def switch(on: bool) -> None:
        (manager.enable if on else manager.disable)(FeatureFlag.USE_EDGE_MODEL)

    yield switch
    switch(before)


def _loop(config=None, policy=None, **kwargs):
    # The real service reads every saved feedback payload; these tests do not need it.
    intelligence = MagicMock(spec=["perception_integration", "evaluation_policy"])
    intelligence.evaluation_policy = policy
    return AgenticLoop(
        orchestrator=MagicMock(spec=[]),
        runtime_intelligence=intelligence,
        config=config,
        **kwargs,
    )


def test_it_survives_json_unchanged():
    config = RunConfig.of(_loop({"total_timeout": 12.5, "enable_effect_gate": True}))
    assert RunConfig.model_validate_json(config.model_dump_json()) == config


def test_it_records_what_the_loop_decides_with():
    loop = _loop(
        {
            "total_timeout": 30.0,
            "completion_strategy": "rubric",
            "enable_calibrated_completion": True,
            "enable_effect_gate": True,
            "effect_gate_max_downgrades": 4,
            "enable_criteria_gate": True,
            "criteria_gate_max_downgrades": 3,
            "enable_per_turn_auditor": True,
            "per_turn_auditor_max_alarms": 5,
        },
        max_iterations=17,
        max_verify_retries=2,
        verifier=MagicMock(),
        enable_fulfillment_check=False,
    )
    config = RunConfig.of(loop)
    assert config.schema_version == RUN_CONFIG_SCHEMA_VERSION
    assert config.limits.model_dump() == {
        "max_iterations": 17,
        "total_timeout_seconds": 30.0,
        "max_verify_retries": 2,
    }
    assert config.completion.strategy == "enhanced"  # no judge was given
    assert config.completion.calibrated is True
    assert config.completion.fulfillment_check is False
    assert config.gates.effect.model_dump() == {"enabled": True, "limit": 4}
    assert config.gates.criteria.model_dump() == {"enabled": True, "limit": 3}
    assert config.gates.auditor.model_dump() == {"enabled": True, "limit": 5}


def test_it_records_the_thresholds_of_the_service_not_of_the_callers_config():
    """A supplied service replaces the policy built from the config, so it must win here too."""
    policy = RuntimeEvaluationPolicy(completion_threshold=0.61, low_confidence_retry_limit=9)
    config = RunConfig.of(_loop({"completion_threshold": 0.99}, policy=policy))
    assert config.evaluation.completion_threshold == 0.61
    assert config.evaluation.low_confidence_retry_limit == 9


async def _judge(prompt):
    return ""


def test_a_rubric_strategy_with_a_judge_is_recorded():
    loop = _loop({"completion_strategy": "hybrid"}, rubric_complete_fn=_judge)
    assert RunConfig.of(loop).completion.strategy == "hybrid"


INF = float("inf")
MAX = sys.maxsize
FLOAT = sys.float_info.max


@pytest.mark.parametrize(
    "kwargs, section, field, expected",
    [
        ({"max_verify_retries": None}, "limits", "max_verify_retries", 0),
        ({"max_verify_retries": INF, "verifier": object()}, "limits", "max_verify_retries", MAX),
        ({"max_verify_retries": 2.5, "verifier": object()}, "limits", "max_verify_retries", 3),
        ({"config": {"low_confidence_retry_limit": 2.5}}, "evaluation", None, 2),
        ({"config": {"completion_threshold": INF}}, "evaluation", "completion_threshold", FLOAT),
        ({"config": {"effect_gate_max_downgrades": None}}, "gates", "effect", (False, 0)),
        ({"config": {"per_turn_auditor_max_alarms": None}}, "gates", "auditor", (False, 0)),
        (
            {"config": {"enable_effect_gate": True, "effect_gate_max_downgrades": 2.5}},
            "gates",
            "effect",
            (True, 2),
        ),
        (
            {"config": {"enable_criteria_gate": True, "criteria_gate_max_downgrades": 2.5}},
            "gates",
            "criteria",
            (True, 2),
        ),
        (
            {"exploration_settings": SimpleNamespace(min_iterations_before_fulfillment=4.5)},
            "turn",
            "min_iterations_before_fulfillment",
            5,
        ),
    ],
)
def test_a_value_the_loop_accepts_never_stops_a_run(kwargs, section, field, expected):
    """It is recorded as the plain value that decides the same, and it survives JSON."""
    loop = _loop(**kwargs)
    loop._start_run()
    recorded = getattr(getattr(loop.run_config, section), field or "low_confidence_retry_limit")
    if isinstance(expected, tuple):
        recorded = (recorded.enabled, recorded.limit)
    assert recorded == expected
    assert RunConfig.model_validate_json(loop.run_config.model_dump_json()) == loop.run_config


@pytest.mark.parametrize(
    "setting, value, recorded, expected",
    [
        ("min_iterations_before_fulfillment", INF, "min_iterations_before_fulfillment", MAX),
        ("novelty_consecutive_low_limit", INF, "consecutive_low_novelty_limit", MAX),
        ("novelty_min_search_turns", 2.5, "min_search_turns", 2),
    ],
)
def test_an_odd_turn_threshold_is_recorded_as_it_is_compared(setting, value, recorded, expected):
    turn = RunConfig.of(_loop(exploration_settings=SimpleNamespace(**{setting: value}))).turn
    assert getattr(turn if hasattr(turn, recorded) else turn.novelty, recorded) == expected


def test_a_threshold_that_is_not_a_number_is_refused():
    """Recorded as any number, it would decide the opposite of what the loop decides."""
    settings = ExplorationSettings(novelty_ratio_threshold=float("nan"))
    with pytest.raises(ValueError, match="not NaN"):
        RunConfig.of(_loop(exploration_settings=settings))


def test_an_unreachable_novelty_threshold_survives_json():
    settings = ExplorationSettings(novelty_ratio_threshold=INF)
    config = RunConfig.of(_loop(exploration_settings=settings))
    assert RunConfig.model_validate_json(config.model_dump_json()) == config


def test_a_supplied_verifier_and_judge_are_recorded():
    plain = RunConfig.of(_loop({"enable_per_turn_auditor": True})).completion
    full = RunConfig.of(
        _loop({"enable_per_turn_auditor": True}, verifier=object(), per_turn_judge=object())
    ).completion
    assert (plain.verification, plain.auditor_judge) == (False, False)
    assert (full.verification, full.auditor_judge) == (True, True)


def test_disabled_enhanced_completion_is_recorded():
    config = RunConfig.of(_loop({"disable_enhanced_completion": True}))
    assert config.completion.enhanced is False
    assert config.completion.calibrated is False


def test_every_numeric_policy_field_is_recorded():
    """A threshold added to the policy must be added to the saved settings too."""
    from dataclasses import fields

    numeric = {f.name for f in fields(RuntimeEvaluationPolicy) if not isinstance(f.default, str)}
    assert set(RunConfig.of(_loop()).evaluation.model_dump()) == numeric


def test_nothing_the_caller_put_beside_the_settings_is_saved():
    text = RunConfig.of(_loop({"api_key": "token-do-not-log"})).model_dump_json()
    assert "token-do-not-log" not in text
    assert "api_key" not in text


def test_it_cannot_be_changed():
    config = RunConfig.of(_loop())
    with pytest.raises(ValidationError):
        config.limits.max_iterations = 1
    with pytest.raises(ValidationError):
        config.limits = config.limits


def _saved(**changes):
    data = json.loads(RunConfig.of(_loop()).model_dump_json())
    data.update(changes)
    return data


def _with(section, **changes):
    data = _saved()
    data[section].update(changes)
    return data


@pytest.mark.parametrize(
    "data",
    [
        _saved(surprise=1),
        _saved(schema_version="victor.run.config.v2"),
        _saved(limits={"max_iterations": 5}),
        _saved(
            limits={"max_iterations": -1, "total_timeout_seconds": None, "max_verify_retries": 0}
        ),
        _saved(
            limits={
                "max_iterations": 5,
                "total_timeout_seconds": float("nan"),
                "max_verify_retries": 0,
            }
        ),
        _with("limits", total_timeout_seconds=-1),
        _with("evaluation", low_confidence_retry_limit="3"),
        _with("evaluation", completion_threshold=True),
        {k: v for k, v in _saved().items() if k != "gates"},
        {k: v for k, v in _saved().items() if k != "schema_version"},
    ],
    ids=[
        "unknown",
        "newer",
        "partial",
        "negative",
        "nan",
        "past",
        "text",
        "bool",
        "no-gates",
        "no-version",
    ],
)
def test_malformed_saved_settings_are_refused(data):
    with pytest.raises(ValidationError):
        RunConfig.model_validate(data)


def test_a_missing_turn_threshold_is_not_filled_with_a_default():
    data = _saved()
    del data["turn"]["min_iterations_before_force_complete"]
    with pytest.raises(ValidationError, match="min_iterations_before_force_complete"):
        RunConfig.model_validate(data)


class _Decisions:
    """A decision service that always says the task is complete, and counts the questions."""

    def __init__(self):
        self.asked = 0

    async def decide_async(self, **_):
        self.asked += 1
        verdict = MagicMock(is_complete=True, confidence=0.9, phase="done")
        return MagicMock(result=verdict, source="edge", confidence=0.9)


@pytest.fixture
def decisions(monkeypatch):
    service = _Decisions()
    monkeypatch.setattr(
        "victor.agent.services.protocols.decision_service.get_decision_service",
        lambda container: service,
    )
    return service


def _unsure():
    return EvaluationResult(decision=EvaluationDecision.CONTINUE, score=0.6, reason="unsure")


async def _refine(loop):
    return await loop._refine_with_llm(_unsure(), MagicMock(content="done"), {})


@pytest.mark.parametrize("at_start", [True, False])
async def test_a_flag_changed_during_a_run_does_not_change_that_run(
    edge_model, decisions, at_start
):
    edge_model(at_start)
    loop = _loop()
    loop._start_run()
    edge_model(not at_start)
    result = await _refine(loop)
    assert decisions.asked == (1 if at_start else 0)
    assert (result.decision == EvaluationDecision.COMPLETE) is at_start


async def test_the_next_run_uses_the_new_value(edge_model, decisions):
    edge_model(False)
    loop = _loop()
    loop._start_run()
    await _refine(loop)
    edge_model(True)
    loop._start_run()
    await _refine(loop)
    assert decisions.asked == 1


async def test_two_loops_keep_their_own_settings(edge_model, decisions):
    edge_model(True)
    first = _loop()
    first._start_run()
    edge_model(False)
    second = _loop()
    second._start_run()
    await _refine(second)
    assert decisions.asked == 0
    await _refine(first)
    assert decisions.asked == 1


class _Observed(Exception):
    """Ends a run once its settings have been seen."""


async def _drive(loop, entry):
    if entry == "run":
        await loop.run("q")
    else:
        async for _ in getattr(loop, entry)("q"):
            pass


@pytest.mark.parametrize("entry", ["run", "run_streaming", "stream"])
@pytest.mark.parametrize("executor", ["stategraph", "standard"])
async def test_every_way_to_run_fixes_the_settings_before_the_first_turn(
    edge_model, entry, executor
):
    edge_model(True)
    port = MagicMock() if entry == "run_streaming" else None
    loop = _loop({"executor": executor}, max_iterations=3, streaming_act_port=port)
    seen = []

    async def first_step(*args, **kwargs):
        seen.append(loop.run_config)
        raise _Observed

    def graph_is_built(*args, **kwargs):
        seen.append(loop.run_config)
        raise _Observed

    loop._analyze_turn = AsyncMock(side_effect=first_step)
    loop._create_stategraph_executor = graph_is_built
    assert loop.run_config is None
    with contextlib.suppress(_Observed):  # the buffered entry reports it as a failed run
        await _drive(loop, entry)
    assert seen and seen[0] is not None
    assert seen[0].limits.max_iterations == 3
    assert seen[0].completion.edge_refinement is True
