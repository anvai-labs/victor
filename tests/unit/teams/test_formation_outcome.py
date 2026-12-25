"""Per-formation aggregation of member results and the paused-run status."""

from __future__ import annotations

import pytest

from victor.teams.formation_outcome import (
    aggregate_member_results,
    apply_pause_status,
    team_control_metadata,
)
from victor.teams.types import MemberResult, TeamFormation


def _r(member_id, success=True, output="", tool_calls=0, error=None, **metadata):
    return MemberResult(
        member_id=member_id,
        success=success,
        output=output,
        error=error,
        metadata=metadata,
        tool_calls_used=tool_calls,
    )


def _turn(content, done, handoff_to=None):
    import json

    return json.dumps({"content": content, "done": done, "handoff_to": handoff_to})


class _Member:
    """Local member; ``output=None`` reports a failed run."""

    def __init__(self, member_id, output):
        self.id, self.persona, self._output = member_id, None, output

    async def execute_task(self, task, context):
        if self._output is None:
            return {"success": False, "output": "", "error": "boom", "tool_calls_used": 1}
        return {"success": True, "output": self._output, "tool_calls_used": 1}

    async def receive_message(self, message):
        return None


class TestAggregation:
    def test_no_members_is_a_failure(self):
        assert aggregate_member_results(TeamFormation.SEQUENTIAL, [], {}) == (
            False,
            "",
            0,
            "Team produced no member results",
        )

    def test_sequential_needs_every_member_and_joins_outputs(self):
        results = [_r("a", output="one", tool_calls=2), _r("b", output="two", tool_calls=3)]
        assert aggregate_member_results(TeamFormation.SEQUENTIAL, results, {}) == (
            True,
            "one\n\ntwo",
            5,
            None,
        )
        results.append(_r("c", success=False, output="ignored"))
        success, output, _, error = aggregate_member_results(TeamFormation.SEQUENTIAL, results, {})
        assert success is False and output == "one\n\ntwo" and error == "c: execution failed"

    def test_pipeline_keeps_only_the_last_stage(self):
        results = [_r("a", output="draft"), _r("b", output="final")]
        assert aggregate_member_results(TeamFormation.PIPELINE, results, {})[1] == "final"

    def test_parallel_succeeds_on_any_member_and_lists_failures(self):
        results = [_r("a", output="ok"), _r("b", success=False, error="boom"), _r("c", False)]
        success, output, _, error = aggregate_member_results(TeamFormation.PARALLEL, results, {})
        assert success is True and error is None
        assert output == "ok\n\nMember failures:\n- b: boom\n- c: execution failed"
        all_failed = [_r("a", False, error="x")]
        assert aggregate_member_results(TeamFormation.PARALLEL, all_failed, {}) == (
            False,
            "Member failures:\n- a: x",
            0,
            "a: x",
        )

    @pytest.mark.parametrize(
        "metadata,expected",
        [
            ({"consensus_achieved": True, "consensus_decision": "ship"}, (True, "ship")),
            ({"consensus_achieved": False}, (False, "x")),
            ({"consensus_decision": "maybe"}, (True, "maybe")),
        ],
    )
    def test_consensus_requires_agreement(self, metadata, expected):
        results = [_r("a", output="x", **metadata)]
        success, output, _, _ = aggregate_member_results(TeamFormation.CONSENSUS, results, {})
        assert (success, output) == expected

    def test_ensemble_and_conversation_metadata_override_output(self):
        ens = [
            _r("a", output="x", ensemble_success=True, ensemble_decision="d", ensemble_error="e")
        ]
        assert aggregate_member_results(TeamFormation.SEQUENTIAL, ens, {})[:2] == (True, "d")
        ens_fail = [
            _r("a", output="x", ensemble_success=False, ensemble_decision="d", ensemble_error="e")
        ]
        # A failure reason is an error, never content.
        assert aggregate_member_results(TeamFormation.SEQUENTIAL, ens_fail, {}) == (
            False,
            "",
            0,
            "e",
        )
        conv = [_r("a", conversation_success=True, conversation_output="chat")]
        assert aggregate_member_results(TeamFormation.SEQUENTIAL, conv, {})[:2] == (True, "chat")

    def test_reflection_metadata_only_counts_with_usage_capture(self):
        results = [_r("a", output="x", reflection_success=True, reflection_output="refined")]
        off = aggregate_member_results(TeamFormation.REFLECTION, results, {})
        on = aggregate_member_results(
            TeamFormation.REFLECTION, results, {"capture_member_usage": True}
        )
        assert off[1] == "x" and on[1] == "refined"


class TestPauseStatus:
    def test_terminal_status_is_not_reopened_by_stale_approval_data(self):
        result = {"status": "cancelled", "paused_member_id": "one", "thread_id": "ab"}
        assert team_control_metadata(result) == result

    def test_non_durable_concurrent_members_preserve_each_request(self):
        members = {
            key: {"metadata": {"awaiting_approval": True, "approval_request": {"id": key}}}
            for key in ("one", "two")
        }
        control = team_control_metadata({"member_results": members})
        assert control["status"] == "awaiting_approval"
        assert control["paused_member_ids"] == ["one", "two"]
        assert [item["approval_request"]["id"] for item in control["awaiting_approvals"]] == [
            "one",
            "two",
        ]

    def test_single_member_pause(self):
        result = {"success": True}
        apply_pause_status(
            result,
            {"__awaiting_approval__": {"member_id": "m1", "approval_request": {"tool": "w"}}},
            "t-1",
        )
        assert result == {
            "success": False,
            "status": "awaiting_approval",
            "paused_member_id": "m1",
            "approval_request": {"tool": "w"},
            "thread_id": "t-1",
        }

    def test_multi_member_pause_without_thread(self):
        result = {"success": True}
        apply_pause_status(
            result, {"__awaiting_approvals__": [{"member_id": "a"}, {"member_id": "b"}]}, None
        )
        assert result["paused_member_ids"] == ["a", "b"] and "thread_id" not in result
        assert result["success"] is False and result["status"] == "awaiting_approval"

    def test_no_pause_leaves_result_untouched(self):
        result = {"success": True}
        apply_pause_status(result, {}, "t")
        assert result == {"success": True}


class TestFailureReporting:
    """Failed outcomes always explain themselves in ``error`` and never as output."""

    @pytest.mark.parametrize(
        "formation,results,error",
        [
            (
                TeamFormation.SEQUENTIAL,
                [_r("a", output="ok"), _r("b", success=False, error="boom")],
                "b: boom",
            ),
            (TeamFormation.PIPELINE, [_r("a", success=False)], "a: execution failed"),
            (
                TeamFormation.PARALLEL,
                [_r("a", success=False, error="x"), _r("b", success=False, error="y")],
                "a: x; b: y",
            ),
            (TeamFormation.CONSENSUS, [_r("a", output="x")], "Consensus was not achieved"),
            (TeamFormation.SEQUENTIAL, [], "Team produced no member results"),
        ],
    )
    def test_failure_has_an_error(self, formation, results, error):
        success, _, _, reported = aggregate_member_results(formation, results, {})
        assert not success and reported == error

    def test_success_has_no_error(self):
        assert aggregate_member_results(TeamFormation.SEQUENTIAL, [_r("a", output="ok")], {}) == (
            True,
            "ok",
            0,
            None,
        )

    @pytest.mark.parametrize("termination", ["done", "judge", "some_future_reason"])
    def test_member_failure_is_reported_even_when_the_conversation_completed(self, termination):
        results = [
            _r(
                "a",
                output="turn",
                conversation_success=termination != "some_future_reason",
                conversation_output="real turn content",
                conversation_termination=termination,
            ),
            _r("b", success=False, error="crashed", conversation_success=True),
        ]
        success, output, _, error = aggregate_member_results(TeamFormation.HANDOFF, results, {})
        assert (success, output, error) == (False, "", "b: crashed")

    @pytest.mark.parametrize(
        "termination,output,error",
        [
            (
                "max_turns",
                "last partial turn",
                "Conversation ended at max_turns without completion",
            ),
            ("error", "Expecting value: line 1", "Expecting value: line 1"),
            ("capture_error", "bad capture", "bad capture"),
        ],
    )
    def test_failed_conversation_reports_reason_not_content(self, termination, output, error):
        results = [
            _r(
                "a",
                output="partial",
                conversation_success=False,
                conversation_output=output,
                conversation_termination=termination,
            )
        ]
        assert aggregate_member_results(TeamFormation.HANDOFF, results, {}) == (
            False,
            "",
            0,
            error,
        )


class TestCoordinatorFailureReporting:
    """The same contract through the real coordinator and formation strategies."""

    @staticmethod
    async def _run(formation, members, context):
        from victor.core.shared_types import SubAgentRole
        from victor.teams import UnifiedTeamCoordinator
        from victor.teams.types import TeamConfig, TeamMember

        config = TeamConfig(
            name="team",
            goal="decide",
            formation=formation,
            members=[
                TeamMember(id=m.id, role=SubAgentRole.EXECUTOR, name=m.id, goal="g")
                for m in members
            ],
            shared_context=context,
        )
        return await UnifiedTeamCoordinator(None).execute_team_config(config, members=members)

    @pytest.mark.parametrize(
        "formation,outputs,context,error",
        [
            (
                TeamFormation.HANDOFF,
                {"a": _turn("a work", False, "b"), "b": _turn("b work", False, "a")},
                {"conversation_max_turns": 2},
                "Conversation ended at max_turns without completion",
            ),
            (
                TeamFormation.HANDOFF,
                {"a": "not json", "b": _turn("b", True)},
                {"conversation_max_turns": 2},
                "Expecting value",
            ),
            (
                TeamFormation.DEBATE,
                {
                    "a": None,
                    "b": _turn("con", False),
                    "j": '{"selected_member_id":"b","verdict":"b"}',
                },
                {"conversation_max_turns": 2, "conversation_judge_id": "j"},
                "boom",
            ),
            (TeamFormation.DYNAMIC_ROUTER, {"a": None, "b": "fine"}, {}, "a: boom"),
        ],
    )
    async def test_failed_team_reports_error_without_partial_output(
        self, formation, outputs, context, error
    ):
        members = [_Member(member_id, output) for member_id, output in outputs.items()]
        result = await self._run(formation, members, context)
        assert not result.success
        assert result.final_output == ""
        assert error in (result.error or "")
