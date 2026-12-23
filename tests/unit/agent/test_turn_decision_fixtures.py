"""The turn decisions on record: what they must cover, and that the loop still makes them.

See ``turn_decision_corpus.py`` for the file and how to record it.
"""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path

import pytest

from victor.agent.turn_policy import (
    TurnConfig,
    TurnState,
    decision_to_json,
    decide,
    note_log_line,
    observation_from_json,
)

from .turn_decision_corpus import (
    COMPARED,
    CORPUS,
    RECORD_VARIABLE,
    controller_with,
    observation_to_json,
    parity_rows,
    read_corpus,
    record_turn,
    row_name,
    seeded_rows,
    write_corpus,
)
from .turn_decision_edges import edge_rows

KINDS = ("parity", "seeded", "edge")
#: The kinds this file can make again on its own, exactly.
GENERATED = {"seeded": seeded_rows, "edge": edge_rows}
STOPS = {"content_repetition", "search_saturated", "fulfilled"}
REPETITION_ACTIONS = {"exact_repeat", "near_duplicate", "high_overlap"}
# "use_tools" is not among them: the policy answers with it only from a WARNING state that
# has fewer than two tool-less turns behind it, and a state is WARNING only from two.
NUDGES = {
    None,
    "repetition_break",
    "different_tools",
    "code_search",
    "synthesize",
    "plateau",
    "budget_warning",
}


def _given(row):
    """What one recorded decision was given."""
    return (
        TurnState.model_validate(row["state"]),
        observation_from_json(row["observation"]),
        TurnConfig.model_validate(row["config"]),
        row["spin_recorded"],
    )


def _recorded_battery(directory: Path):
    """The battery's rows from ``directory``, which must hold every case of it."""
    from integration.streaming.parity_harness import SCENARIOS
    from integration.streaming.test_turn_decision_corpus import CAPTURE, EXECUTORS

    wanted = {
        f"{executor}-{mode}-{scenario.id}.json"
        for executor in EXECUTORS
        for mode in CAPTURE
        for scenario in SCENARIOS
    }
    missing = wanted - {path.name for path in directory.glob("*.json")}
    assert not missing, (
        "record all of tests/integration/streaming/test_turn_decision_corpus.py first; "
        f"missing: {sorted(missing)}"
    )
    return parity_rows(
        [json.loads((directory / name).read_text(encoding="utf-8")) for name in sorted(wanted)]
    )


def _record(kind: str) -> None:
    """Replace the rows of ``kind`` with ones recorded now; keep the other kinds."""
    if kind == "parity":
        rows = _recorded_battery(Path(os.environ[RECORD_VARIABLE]))
    else:
        rows = GENERATED[kind]()
    kept = {}
    if CORPUS.exists():
        corpus = read_corpus()
        kept = {name: getattr(corpus, name) for name in KINDS}
    write_corpus(CORPUS, **{**{name: [] for name in KINDS}, **kept, kind: rows})


@pytest.mark.parametrize("kind", KINDS)
def test_decide_reproduces_each_recorded_decision(kind):
    for row in getattr(read_corpus(), kind):
        state, observation, config, spin_recorded = _given(row)
        name = row_name(row)

        result = decide(state, observation, config, spin_recorded=spin_recorded)

        assert result.state.model_dump(mode="json") == row["next_state"], name
        assert decision_to_json(result.decision) == row["decision"], name
        # What the loop logged comes back as notes, and it logs them to the same lines.
        logged = [
            [logging.getLevelName(level).lower(), line]
            for level, line in map(note_log_line, result.notes)
        ]
        assert logged == row["log"], name


def test_decide_changes_nothing_it_is_given_and_logs_nothing(caplog):
    caplog.set_level(logging.DEBUG, logger="victor.agent.turn_policy")
    for row in read_corpus().rows:
        state, observation, config, spin_recorded = _given(row)
        before = (
            state.model_dump_json(),
            observation_to_json(observation),
            config.model_dump_json(),
        )
        caplog.clear()

        decide(state, observation, config, spin_recorded=spin_recorded)

        after = (
            state.model_dump_json(),
            observation_to_json(observation),
            config.model_dump_json(),
        )
        assert after == before, row_name(row)
        assert caplog.records == [], row_name(row)


@pytest.mark.parametrize("kind", KINDS)
def test_the_live_controller_makes_each_recorded_decision(kind):
    if os.environ.get(RECORD_VARIABLE):
        _record(kind)
        pytest.skip(f"recorded the {kind} rows; run again without {RECORD_VARIABLE} to compare")

    rows = getattr(read_corpus(), kind)
    assert rows, f"the corpus has no {kind} rows"
    for row in rows:
        state, observation, config, spin_recorded = _given(row)
        controller = controller_with(config)
        controller.restore(state)

        live = record_turn(controller, observation, record_spin=not spin_recorded)

        for name in COMPARED:
            assert live[name] == row[name], f"{row_name(row)}: {name} differs from the corpus"


@pytest.mark.parametrize("kind", GENERATED)
def test_the_generated_rows_come_out_the_same(kind):
    """Otherwise recording again would change rows although the policy did not."""
    assert json.loads(json.dumps(GENERATED[kind]())) == getattr(read_corpus(), kind)


def test_a_partly_recorded_battery_is_refused(tmp_path):
    (tmp_path / "standard-buffered-S1.json").write_text("[]", encoding="utf-8")
    with pytest.raises(AssertionError, match="missing: .*stategraph-streamed-S1"):
        _recorded_battery(tmp_path)


def test_the_seeded_runs_alone_reach_every_stop_and_every_nudge():
    rows = read_corpus().seeded
    decisions = [row["decision"] for row in rows]
    stops = [decision for decision in decisions if decision["stop"]]

    assert {decision["stop_reason"] for decision in stops} == STOPS
    assert {
        decision["metadata"]["repetition_action"]
        for decision in stops
        if decision["stop_reason"] == "content_repetition"
    } == REPETITION_ACTIONS
    assert {decision["nudge_kind"] for decision in decisions} == NUDGES
    # A repeated answer is not proof of completion; the other two are convergence.
    repeated = [d for d in stops if d["stop_reason"] == "content_repetition"]
    assert {decision["terminal_success"] for decision in repeated} == {False}
    assert {
        decision["terminal_success"]
        for decision in stops
        if decision["stop_reason"] != "content_repetition"
    } == {True}
    # Some providers let a later system message replace the root prompt.
    assert "system" not in {decision["nudge_role"] for decision in decisions}
    assert {decision["metadata"]["plateau"] for decision in decisions if not decision["stop"]} == {
        True,
        False,
    }
    # Both ways of deciding are recorded: the loop's, which feeds the spin history first.
    assert {row["spin_recorded"] for row in rows} == {True, False}
    logged = {line[1].partition("]")[0] + "]" for row in rows for line in row["log"]}
    assert logged == {"[content-repetition]", "[search-novelty]", "[fulfillment]"}
