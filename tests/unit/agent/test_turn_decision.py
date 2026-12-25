"""The turn decision as one pure function over saved state (FEP-0052 phase 1)."""

from __future__ import annotations

from types import SimpleNamespace

from victor.agent.action_authorizer import ActionIntent
from victor.agent.turn_policy import (
    TurnConfig,
    TurnEvaluationController,
    TurnObservation,
    decide,
    observation_from_json,
    observation_to_json,
)


def _empty_state():
    return TurnEvaluationController.from_config(TurnConfig()).snapshot()


def _search_turn(**changes):
    observation = TurnObservation(
        has_tool_calls=True,
        tool_names={"code_search", "read"},
        tool_count=2,
        tool_signatures={"code_search:q", "read:f"},
        intent=ActionIntent.WRITE_ALLOWED,
        iteration=5,
        max_iterations=8,
        tool_results=[
            {
                "name": "code_search",
                "success": True,
                "elapsed": 0.31,
                "args": {"query": "q"},
                "output": "<untrusted>a page of matches</untrusted>",
                "result_items": [{"path": "a.py", "line": 3}, {"file_path": "b.py"}, "no path", 7],
            },
            {"tool_name": "read", "success": True, "result_items": None, "content": "x" * 10_000},
            "a result that is not a dict",
            SimpleNamespace(success=True),
            {"tool_name": "grep", "success": False, "result_items": [{"path": "seen.py"}]},
            {"result_items": [{"path": "c.py"}, {"line": 3}]},
        ],
    )
    return TurnObservation(**{**observation.__dict__, **changes})


def test_the_saved_form_of_an_observation_decides_the_same():
    """A saved observation carries an intent's value and reduced tool results. Neither can
    change a decision, or what it remembers."""
    state = _empty_state()
    full = _search_turn()

    from_full = decide(state, full)
    saved = observation_from_json(observation_to_json(full))
    from_saved = decide(state, saved)

    assert (from_saved.state, from_saved.decision, from_saved.notes) == (
        from_full.state,
        from_full.decision,
        from_full.notes,
    )
    # Only what succeeded, which tool it was, and which files it returned.
    assert saved.tool_results == [
        {
            "tool_name": "code_search",
            "success": True,
            "result_items": [{"path": "a.py"}, {"path": "b.py"}],
        },
        {"tool_name": "read", "success": True, "result_items": []},
        {"tool_name": "grep", "success": False, "result_items": [{"path": "seen.py"}]},
        # Neither a name nor an outcome: the policy counts it as a search that worked.
        {"tool_name": "", "success": True, "result_items": [{"path": "c.py"}]},
    ]
    assert from_saved.state.search_novelty.seen_files == {"a.py", "b.py", "c.py"}
    # The intent is read from its value alone.
    assert from_saved.decision.nudge_kind == "budget_warning"
    assert "Make your edits NOW." in from_saved.decision.nudge_message
    asked_only = decide(state, _search_turn(intent=ActionIntent.READ_ONLY))
    assert "Conclude from available evidence" in asked_only.decision.nudge_message


def test_deciding_in_one_step_equals_feeding_the_spin_history_first():
    """The loop records the turn in its own spin history, then decides. Deciding from the
    state before that turn gives the same answer."""
    config = TurnConfig()
    observation = TurnObservation(
        has_tool_calls=True,
        tool_names={"read"},
        tool_count=1,
        tool_signatures={"read:a"},
        tool_results=[{"tool_name": "read", "success": True}],
    )
    loop = TurnEvaluationController.from_config(config)
    loop.spin_detector.record_turn(
        has_tool_calls=True,
        tool_names={"read"},
        tool_count=1,
        tool_signatures={"read:a"},
    )

    two_steps = decide(loop.snapshot(), observation, config, spin_recorded=True)
    one_step = decide(_empty_state(), observation, config)

    assert one_step.state == two_steps.state
    assert one_step.decision == two_steps.decision
    assert one_step.notes == two_steps.notes
    assert one_step.state.spin.total_tool_calls == 1
    # Told the turn was already recorded, the decision takes its word for it.
    trusting = decide(_empty_state(), observation, config, spin_recorded=True)
    assert trusting.state.spin.total_tool_calls == 0
    assert trusting.state.spin.turn_signatures == []


def test_the_state_a_decision_returns_belongs_to_the_decision():
    state = _empty_state()
    observation = TurnObservation(content="An answer without tools, long enough to be kept.")

    result = decide(state, observation)

    assert result.state is not state
    assert result.state.content_repetition.previous_content == observation.content
    assert state.content_repetition.previous_content == ""
    result.state.content_repetition.previous_content = "changed"
    result.state.spin.turn_signatures.append({"changed"})
    assert state.content_repetition.previous_content == ""
    assert state.spin.turn_signatures == []


def test_a_decision_made_twice_is_the_same_decision():
    state = _empty_state()
    observation = _search_turn()

    first = decide(state, observation)
    second = decide(state, observation)

    assert (second.state, second.decision, second.notes) == (
        first.state,
        first.decision,
        first.notes,
    )


def test_a_live_controller_counts_the_turn_unless_told_it_was_counted():
    turn = TurnObservation(has_tool_calls=True, tool_names={"read"}, tool_count=1)
    controller = TurnEvaluationController.from_config(TurnConfig())

    controller.evaluate(turn)
    assert controller.spin_detector.total_tool_calls == 1
    controller.evaluate(turn, record_spin=False)
    assert controller.spin_detector.total_tool_calls == 1
