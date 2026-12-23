"""The parity battery's turn decisions, kept as data for the shared core (FEP-0052 phase 1).

Every decision the loop makes while the battery runs is written down in
``tests/fixtures/turn_decision/decisions.json``. ``tests/unit/agent/turn_decision_corpus.py``
says how to record it and what else the file holds. This test only makes sure the battery
still makes exactly those decisions.
"""

from __future__ import annotations

import json
import os
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List
from unittest.mock import patch

import pytest

from unit.agent.turn_decision_corpus import (
    COMPARED,
    RECORD_VARIABLE,
    TurnRecording,
    read_corpus,
)
from victor.agent.turn_policy import TurnEvaluationController
from victor.framework import agentic_loop_executor

from .parity_harness import (
    SCENARIOS,
    ScriptedProvider,
    build_streaming_orchestrator,
    capture_buffered_transcript,
    capture_transcript,
)

pytestmark = [pytest.mark.integration, pytest.mark.agents]

CAPTURE = {"buffered": capture_buffered_transcript, "streamed": capture_transcript}
EXECUTORS = {"standard": False, "stategraph": True}


@lru_cache(maxsize=None)
def _recorded() -> Dict[str, Dict[str, Any]]:
    return {key: row for row in read_corpus().parity for key in row["keys"]}


async def _decisions(executor: str, mode: str, scenario: Any) -> List[Dict[str, Any]]:
    """Run one scripted conversation; return a row for each turn decision it makes."""
    rows: List[Dict[str, Any]] = []
    evaluate = TurnEvaluationController.evaluate

    def recording(self, observation, *, record_spin=True):
        done = TurnRecording(self, observation, record_spin=record_spin)
        decision = done.decide(evaluate=evaluate)
        rows.append(done.row)
        return decision

    orchestrator = build_streaming_orchestrator(
        ScriptedProvider(list(scenario.turns)),
        scenario.tools,
        max_iterations=scenario.max_iterations,
        failing_tool_names=scenario.failing_tools,
    )
    with (
        patch.object(
            agentic_loop_executor,
            "use_stategraph_executor",
            lambda _executor=None: EXECUTORS[executor],
        ),
        patch.object(TurnEvaluationController, "evaluate", recording),
    ):
        await CAPTURE[mode](orchestrator, scenario.message)
    for index, row in enumerate(rows, start=1):
        row["key"] = f"{executor}|{mode}|{scenario.id}|{index}"
    return rows


@pytest.mark.parametrize("mode", CAPTURE)
@pytest.mark.parametrize("scenario", SCENARIOS, ids=[s.id for s in SCENARIOS])
@pytest.mark.parametrize("executor", EXECUTORS)
async def test_the_battery_still_makes_the_recorded_decisions(executor, scenario, mode):
    rows = await _decisions(executor, mode, scenario)
    assert rows, f"{executor}/{mode}/{scenario.id}: the loop made no turn decision"

    directory = os.environ.get(RECORD_VARIABLE)
    if directory:
        Path(directory, f"{executor}-{mode}-{scenario.id}.json").write_text(
            json.dumps(rows), encoding="utf-8"
        )
        pytest.skip("recorded; tests/unit/agent/test_turn_decision_fixtures.py writes the corpus")

    recorded = _recorded()
    for row in rows:
        key = row["key"]
        assert key in recorded, f"{key} is not in the turn decision corpus; record it"
        for name in COMPARED:
            assert row[name] == recorded[key][name], f"{key}: {name} differs from the corpus"
