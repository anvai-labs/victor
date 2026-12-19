"""Context-driven formations must not treat a failed member run as delivered work.

Real coordinator and ReflectionFormation; members are local and deterministic.
"""

from __future__ import annotations

from typing import Any, Dict, List

from victor.core.shared_types import SubAgentRole
from victor.teams import UnifiedTeamCoordinator
from victor.teams.types import TeamConfig, TeamFormation, TeamMember

SATISFIED = '{"verdict":"satisfied","feedback":"Meets the task."}'


class _Member:
    def __init__(self, member_id: str, role: str, log: List[str], *, ok: bool, output: str):
        self.id, self.formation_role, self.persona = member_id, role, None
        self._log, self._ok, self._output = log, ok, output

    async def execute_task(self, task: str, context: Dict[str, Any]) -> Dict[str, Any]:
        self._log.append(self.id)
        return {
            "success": self._ok,
            "output": self._output,
            "error": None if self._ok else "subagent crashed",
            "tool_calls_used": 1,
        }

    async def receive_message(self, message: Any) -> None:
        return None


def _config(verdict_format: str = "json") -> TeamConfig:
    return TeamConfig(
        name="team",
        goal="Fix the parser",
        formation=TeamFormation.REFLECTION,
        members=[
            TeamMember(id="gen", role=SubAgentRole.EXECUTOR, name="g", goal="g"),
            TeamMember(id="crit", role=SubAgentRole.REVIEWER, name="c", goal="c"),
        ],
        shared_context={
            "reflection_max_iterations": 2,
            "reflection_verdict_format": verdict_format,
        },
    )


async def test_failed_generator_is_not_critiqued_or_accepted():
    log: List[str] = []
    members = [
        _Member("gen", "generator", log, ok=False, output="partial patch"),
        _Member("crit", "critic", log, ok=True, output=SATISFIED),
    ]
    result = await UnifiedTeamCoordinator(None).execute_team_config(_config(), members=members)
    assert log == ["gen"]
    assert not result.success
    assert "subagent crashed" in (result.member_results["gen"].error or "")


async def test_failed_critic_cannot_approve_the_candidate():
    log: List[str] = []
    members = [
        _Member("gen", "generator", log, ok=True, output="patch"),
        _Member("crit", "critic", log, ok=False, output=SATISFIED),
    ]
    result = await UnifiedTeamCoordinator(None).execute_team_config(_config(), members=members)
    assert log == ["gen", "crit"]
    assert not result.success


async def test_legacy_format_records_a_failed_critic_as_not_satisfied():
    """Legacy best-attempt semantics: no acceptance, every round runs, nothing approved."""
    log: List[str] = []
    members = [
        _Member("gen", "generator", log, ok=True, output="patch"),
        _Member("crit", "critic", log, ok=False, output="VERDICT: SATISFIED"),
    ]
    result = await UnifiedTeamCoordinator(None).execute_team_config(
        _config("legacy"), members=members
    )
    assert log == ["gen", "crit", "gen", "crit"]
    aggregate = result.member_results["reflection_formation"]
    assert aggregate.metadata["satisfied"] is False
    assert "Critique unavailable" in aggregate.metadata["final_feedback"]
