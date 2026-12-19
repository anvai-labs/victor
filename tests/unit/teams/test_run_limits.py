"""TeamConfig limits are part of the execute_team_config contract, not documentation.

Real coordinator and formation strategies; only member work is local and deterministic.
"""

from __future__ import annotations

import asyncio
from typing import Any, Dict, List, Optional

import pytest

from victor.core.shared_types import SubAgentRole
from victor.teams import UnifiedTeamCoordinator
from victor.teams.types import TeamConfig, TeamFormation, TeamMember


class _Worker:
    """Uses ``calls`` tools, or fewer when the coordinator supplies a cap."""

    def __init__(
        self,
        member_id: str,
        log: List[Any],
        *,
        calls: int = 5,
        sleep: float = 0.0,
        honors_cap: bool = True,
        budget: int = 5,
    ) -> None:
        self.id = member_id
        self.persona = None
        self.tool_budget = budget
        self._log, self._calls, self._sleep, self._honors = log, calls, sleep, honors_cap

    async def execute_task(self, task: str, context: Dict[str, Any]) -> Dict[str, Any]:
        cap: Optional[int] = context.get("team_tool_budget_cap")
        self._log.append((self.id, cap))
        try:
            await asyncio.sleep(self._sleep)
        except asyncio.CancelledError:
            self._log.append((self.id, "cancelled"))
            raise
        used = min(self._calls, cap) if (self._honors and cap is not None) else self._calls
        return {"success": True, "output": f"{self.id} done", "tool_calls_used": used}

    async def receive_message(self, message: Any) -> None:
        return None


def _config(ids: List[str], formation=TeamFormation.SEQUENTIAL, **limits) -> TeamConfig:
    return TeamConfig(
        name="team",
        goal="Do the work",
        formation=formation,
        members=[
            TeamMember(id=i, role=SubAgentRole.EXECUTOR, name=i, goal="g", tool_budget=5)
            for i in ids
        ],
        **limits,
    )


async def _run(config: TeamConfig, workers: List[_Worker]):
    return await UnifiedTeamCoordinator(None).execute_team_config(config, members=workers)


@pytest.mark.parametrize("formation", [TeamFormation.SEQUENTIAL, TeamFormation.PARALLEL])
async def test_total_tool_budget_bounds_member_grants_and_refuses_when_exhausted(formation):
    log: List[Any] = []
    ids = ["a", "b", "c"]
    result = await _run(
        _config(ids, formation, total_tool_budget=8), [_Worker(i, log) for i in ids]
    )

    granted = [cap for _, cap in log]
    assert sum(granted) <= 8 and all(cap >= 1 for cap in granted)
    assert result.total_tool_calls <= 8
    refused = [r for r in result.member_results.values() if r.error == "Team tool budget exhausted"]
    assert len(refused) == 3 - len(log)
    assert not result.success


async def test_unused_grant_is_refunded_to_later_members():
    log: List[Any] = []
    workers = [_Worker("a", log, calls=1), _Worker("b", log), _Worker("c", log)]
    result = await _run(_config(["a", "b", "c"], total_tool_budget=11), workers)
    assert log == [("a", 5), ("b", 5), ("c", 5)]
    assert result.success and result.total_tool_calls == 11


async def test_member_ignoring_the_cap_cannot_report_success():
    log: List[Any] = []
    workers = [_Worker("a", log, calls=9, honors_cap=False)]
    result = await _run(_config(["a"], total_tool_budget=4), workers)
    assert not result.success
    assert result.error == "Team tool budget exceeded"


async def test_max_iterations_bounds_member_runs():
    log: List[Any] = []
    ids = ["a", "b", "c"]
    result = await _run(_config(ids, max_iterations=2), [_Worker(i, log) for i in ids])
    assert [member for member, _ in log] == ["a", "b"]
    assert result.member_results["c"].error == "Team member run limit reached"
    assert not result.success


@pytest.mark.parametrize("formation", [TeamFormation.SEQUENTIAL, TeamFormation.PARALLEL])
async def test_timeout_cancels_members_and_fails_the_team(formation):
    log: List[Any] = []
    workers = [_Worker("a", log, sleep=30), _Worker("b", log, sleep=30)]
    loop = asyncio.get_running_loop()
    start = loop.time()
    result = await _run(_config(["a", "b"], formation, timeout_seconds=1), workers)
    assert loop.time() - start < 5
    assert not result.success and result.error == "Team timed out after 1s"
    assert ("a", "cancelled") in log


async def test_generous_limits_preserve_existing_results():
    log: List[Any] = []
    ids = ["a", "b"]
    result = await _run(_config(ids), [_Worker(i, log) for i in ids])
    assert result.success and result.total_tool_calls == 10
    assert log == [("a", 5), ("b", 5)]


@pytest.mark.parametrize(
    "limits",
    [
        {"total_tool_budget": 0},
        {"total_tool_budget": True},
        {"max_iterations": 0},
        {"timeout_seconds": -1},
        {"timeout_seconds": "600"},
    ],
)
async def test_invalid_limits_fail_before_dispatch(limits):
    log: List[Any] = []
    with pytest.raises(ValueError, match="positive"):
        await _run(_config(["a"], **limits), [_Worker("a", log)])
    assert not log


async def test_coordinator_adapted_members_spawn_with_their_grant(monkeypatch):
    """The coordinator's own sub-agent adapter must honor the grant, not only report it."""
    from types import SimpleNamespace

    budgets: List[int] = []

    class _Orchestrator:
        def __init__(self, parent: Any) -> None:
            pass

        async def spawn(self, **request: Any) -> Any:
            budgets.append(request["tool_budget"])
            return SimpleNamespace(
                success=True,
                summary="done",
                details={},
                error=None,
                tool_calls_used=request["tool_budget"],
                duration_seconds=0.0,
            )

    monkeypatch.setattr("victor.agent.subagents.orchestrator.SubAgentOrchestrator", _Orchestrator)
    coordinator = UnifiedTeamCoordinator(SimpleNamespace(provider=None, model=""))
    result = await coordinator.execute_team_config(_config(["a", "b"], total_tool_budget=7))
    assert budgets == [5, 2]
    assert result.success and result.total_tool_calls == 7


async def test_unreported_usage_is_charged_the_full_grant():
    """Refunding an unreported count would leave the team total unbounded."""

    class _Silent(_Worker):
        async def execute_task(self, task: str, context: Dict[str, Any]) -> Any:
            await super().execute_task(task, context)
            return f"{self.id} done"

    log: List[Any] = []
    ids = ["a", "b", "c"]
    result = await _run(_config(ids, total_tool_budget=10), [_Silent(i, log) for i in ids])
    assert log == [("a", 5), ("b", 5)]
    assert result.member_results["c"].error == "Team tool budget exhausted"
    assert not result.success


async def test_member_that_swallows_cancellation_cannot_finish_after_the_deadline():
    class _Stubborn(_Worker):
        async def execute_task(self, task: str, context: Dict[str, Any]) -> Any:
            try:
                await asyncio.sleep(30)
            except asyncio.CancelledError:
                pass  # misbehaving member: ignores cancellation and reports success
            return {"success": True, "output": "late", "tool_calls_used": 1}

    result = await _run(_config(["a"], timeout_seconds=1), [_Stubborn("a", [])])
    assert not result.success
    assert result.error == "Team timed out after 1s"
    assert result.final_output == ""


async def test_fractional_timeout_is_a_valid_deadline():
    log: List[Any] = []
    result = await _run(_config(["a"], timeout_seconds=0.5), [_Worker("a", log, sleep=30)])
    assert not result.success and result.error == "Team timed out after 0.5s"


async def test_reflection_context_agents_are_bounded_by_the_team_budget():
    """Reflection reads generator/critic from context; those runs must be guarded too."""
    log: List[Any] = []

    class _Role(_Worker):
        def __init__(self, member_id: str, role: str) -> None:
            super().__init__(member_id, log)
            self.formation_role = role

        async def execute_task(self, task: str, context: Dict[str, Any]) -> Any:
            result = await super().execute_task(task, context)
            if self.formation_role == "critic":
                result["output"] = "Needs revision: missing tests."
            return result

    config = TeamConfig(
        name="team",
        goal="Write it",
        formation=TeamFormation.REFLECTION,
        members=[
            TeamMember(id="gen", role=SubAgentRole.EXECUTOR, name="g", goal="g", tool_budget=5),
            TeamMember(id="crit", role=SubAgentRole.REVIEWER, name="c", goal="c", tool_budget=5),
        ],
        shared_context={"reflection_max_iterations": 3},
        total_tool_budget=12,
    )
    result = await _run(config, [_Role("gen", "generator"), _Role("crit", "critic")])

    assert [cap for _, cap in log] == [5, 5, 2]
    assert not result.success


async def test_limit_violation_outranks_the_member_error_it_caused():
    """Budget exhaustion is the root cause even when the formation also reports a failure."""
    log: List[Any] = []
    ids = ["a", "b"]
    result = await _run(_config(ids, total_tool_budget=5), [_Worker(i, log) for i in ids])
    assert result.member_results["b"].error == "Team tool budget exhausted"
    assert not result.success and result.error == "Team tool budget exhausted"
