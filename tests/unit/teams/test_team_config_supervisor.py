"""``execute_team_config`` must honor the supervisor declared by a validated TeamConfig.

These run the real coordinator and HierarchicalFormation with recording members.
"""

from __future__ import annotations

from typing import Any, Dict, List

import pytest

from victor.core.shared_types import SubAgentRole
from victor.teams import UnifiedTeamCoordinator
from victor.teams.types import TeamConfig, TeamFormation, TeamMember


class _Member:
    """Prebuilt participant. ``delegates`` mimics a worker advertising delegation."""

    def __init__(self, member_id: str, log: List[tuple], *, delegates: bool = False) -> None:
        self.id = member_id
        self.is_supervisor = delegates
        self.can_delegate = delegates
        self.persona = None
        self._log = log

    async def execute_task(self, task: str, context: Dict[str, Any]) -> Dict[str, Any]:
        self._log.append((self.id, context.get("explicit_supervisor_id")))
        return {"success": True, "output": f"{self.id} done", "tool_calls_used": 1}

    async def receive_message(self, message: Any) -> None:
        return None


def _config(order: List[str], formation=TeamFormation.HIERARCHICAL) -> TeamConfig:
    return TeamConfig(
        name="team",
        goal="Do the work",
        formation=formation,
        members=[
            TeamMember(
                id=member_id,
                role=SubAgentRole.PLANNER if member_id == "mgr" else SubAgentRole.EXECUTOR,
                name=member_id,
                goal="goal",
                is_manager=member_id == "mgr",
                can_delegate=member_id == "mgr",
            )
            for member_id in order
        ],
    )


@pytest.mark.parametrize(
    "order,delegating",
    [
        (["w1", "mgr"], set()),  # supervisor not first, advertises nothing
        (["mgr", "w1", "w2"], {"mgr", "w2"}),  # two candidates: one was silently dropped
        (["mgr", "w1"], {"w1"}),  # worker advertising delegation inverted roles
    ],
)
async def test_config_supervisor_leads_and_no_member_is_dropped(order, delegating):
    log: List[tuple] = []
    members = [_Member(mid, log, delegates=mid in delegating) for mid in order]

    result = await UnifiedTeamCoordinator(None).execute_team_config(_config(order), members=members)

    assert result.success
    assert log[0][0] == "mgr"
    assert sorted(mid for mid, _ in log) == sorted(order)
    assert {sup for _, sup in log} == {"mgr"}
    assert set(result.member_results) == set(order)


@pytest.mark.parametrize("worker_delegates", [False, True])
async def test_matches_execute_task_supervisor_context(worker_delegates):
    order = ["mgr", "w1"]
    via_task: List[tuple] = []
    coordinator = UnifiedTeamCoordinator(None)
    coordinator.set_formation(TeamFormation.HIERARCHICAL)
    coordinator.set_supervisor(_Member("mgr", via_task))
    coordinator.add_member(_Member("w1", via_task, delegates=worker_delegates))
    await coordinator.execute_task("Do the work", {})

    via_config: List[tuple] = []
    members = [
        _Member(mid, via_config, delegates=worker_delegates and mid == "w1") for mid in order
    ]
    await UnifiedTeamCoordinator(None).execute_team_config(_config(order), members=members)
    assert via_config == via_task == [("mgr", "mgr"), ("w1", "mgr")]


@pytest.mark.parametrize("ids", [["mgr"], ["mgr", "w1", "intruder"], ["mgr", "other"]])
async def test_prebuilt_roster_must_match_config_before_dispatch(ids):
    log: List[tuple] = []
    with pytest.raises(ValueError, match="roster"):
        await UnifiedTeamCoordinator(None).execute_team_config(
            _config(["mgr", "w1"]), members=[_Member(mid, log) for mid in ids]
        )
    assert not log


async def test_non_hierarchical_config_does_not_gain_a_supervisor():
    log: List[tuple] = []
    order = ["w1", "w2"]
    config = TeamConfig(
        name="team",
        goal="g",
        formation=TeamFormation.SEQUENTIAL,
        members=[TeamMember(id=m, role=SubAgentRole.EXECUTOR, name=m, goal="g") for m in order],
    )
    result = await UnifiedTeamCoordinator(None).execute_team_config(
        config, members=[_Member(m, log) for m in order]
    )
    assert result.success and [m for m, _ in log] == order
    assert {sup for _, sup in log} == {None}
