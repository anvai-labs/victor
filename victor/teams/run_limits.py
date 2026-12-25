"""Per-run enforcement of ``TeamConfig`` limits.

``UnifiedTeamCoordinator.execute_team_config`` wraps every member executor with
``TeamRunLimits.guard`` so that the advertised ``total_tool_budget`` and
``max_iterations`` hold for every formation without strategy-specific code.
The deadline (``timeout_seconds``) is applied by the coordinator around the
whole formation.

Budget accounting reserves ``min(member budget, remaining)`` when a member run
starts and settles the reported usage when it ends, so concurrent members can
never jointly be granted more than the team budget. The grant is passed to the
executor as ``team_tool_budget_cap``; executors that spawn sub-agents must not
exceed it. A member that reports more calls than it was granted makes the team
fail rather than succeed. Runs whose usage is unknown (no integer
``tool_calls_used``, an exception or cancellation) are charged their full grant.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from collections.abc import Mapping
from typing import Any, Awaitable, Callable, Dict, List, Optional, Union

TOOL_BUDGET_CAP_KEY = "team_tool_budget_cap"
BUDGET_EXHAUSTED = "Team tool budget exhausted"
BUDGET_EXCEEDED = "Team tool budget exceeded"
RUN_LIMIT_REACHED = "Team member run limit reached"

Executor = Callable[[Any, Dict[str, Any]], Awaitable[Any]]


def _positive_int(name: str, value: Any) -> int:
    if type(value) is not int or value < 1:
        raise ValueError(f"TeamConfig.{name} must be a positive integer")
    return value


def _positive_seconds(value: Any) -> Union[int, float]:
    if type(value) not in (int, float) or not value > 0:
        raise ValueError("TeamConfig.timeout_seconds must be a positive number")
    return value


def _reported_calls(result: Any) -> Optional[int]:
    """Tool calls a run reported, or None when it did not report a count."""
    raw = (
        result.get("tool_calls_used", result.get("tool_calls"))
        if isinstance(result, Mapping)
        else getattr(result, "tool_calls_used", None)
    )
    return raw if type(raw) is int and raw >= 0 else None


def capped_budget(budget: int, context: Dict[str, Any]) -> int:
    """Return ``budget`` reduced to the coordinator's grant, if one was supplied."""
    cap = context.get(TOOL_BUDGET_CAP_KEY)
    if type(cap) is int and cap >= 0:
        return min(budget, cap)
    return budget


def _declared_budget(member: Any) -> Optional[int]:
    for owner in (member, getattr(member, "member", None)):
        budget = getattr(owner, "tool_budget", None)
        if type(budget) is int and budget > 0:
            return budget
    return None


@dataclass
class TeamRunLimits:
    """Mutable accounting for one team run. Not shared between runs."""

    total_tool_budget: int
    max_member_runs: int
    timeout_seconds: Union[int, float]
    refusals: List[str] = field(default_factory=list)
    exceeded: bool = False
    _used: int = 0
    _reserved: int = 0
    _runs: int = 0

    @classmethod
    def from_config(cls, config: Any) -> "TeamRunLimits":
        return cls(
            total_tool_budget=_positive_int("total_tool_budget", config.total_tool_budget),
            max_member_runs=_positive_int("max_iterations", config.max_iterations),
            timeout_seconds=_positive_seconds(config.timeout_seconds),
        )

    @property
    def tool_calls(self) -> int:
        """Calls charged so far, including runs still holding a reservation."""
        return self._used + self._reserved

    @property
    def violation(self) -> Optional[str]:
        """The first reason this run cannot count as complete, if any."""
        if self.exceeded:
            return BUDGET_EXCEEDED
        return self.refusals[0] if self.refusals else None

    def guard(self, member: Any, executor: Executor) -> Executor:
        """Wrap ``executor`` so each run is admitted, capped and settled."""
        requested = _declared_budget(member)

        async def run(task: Any, context: Dict[str, Any]) -> Any:
            if self._runs >= self.max_member_runs:
                return self._refuse(RUN_LIMIT_REACHED)
            remaining = self.total_tool_budget - self._used - self._reserved
            grant = remaining if requested is None else min(requested, remaining)
            if grant < 1:
                return self._refuse(BUDGET_EXHAUSTED)
            # Admission is synchronous, so concurrent members cannot over-reserve.
            self._runs += 1
            self._reserved += grant
            used = grant
            try:
                result = await executor(task, {**context, TOOL_BUDGET_CAP_KEY: grant})
                reported = _reported_calls(result)
                used = grant if reported is None else reported
                return result
            finally:
                self._reserved -= grant
                self._used += used
                if used > grant:
                    self.exceeded = True

        return run

    def _refuse(self, reason: str) -> Dict[str, Any]:
        self.refusals.append(reason)
        return {"success": False, "output": "", "error": reason, "tool_calls_used": 0}
