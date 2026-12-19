"""Shared planning-intent helpers for chat runtimes."""

from __future__ import annotations

EXPLICIT_PLANNING_MARKERS: tuple[str, ...] = (
    "plan mode",
    "use planning",
    "show a plan",
    "make a plan",
    "create a plan",
    "give me a plan",
    "checklist first",
    "first checklist",
    "show me a checklist first",
    "show me the checklist first",
    "create a checklist first",
    "creating a checklist first",
    "make a checklist first",
    "give me a checklist first",
)


def is_explicit_planning_request(user_message: str) -> bool:
    """Return whether the user explicitly asked to see planning output first."""
    message_lower = user_message.lower()
    if message_lower.split(maxsplit=1)[:1] == ["/plan"]:
        return True
    return any(marker in message_lower for marker in EXPLICIT_PLANNING_MARKERS)


def should_route_to_planner(
    message: str, use_planning: bool | None, *, streaming: bool, available: bool
) -> bool:
    """Route a turn without duplicating the planner's complexity heuristics.

    Forced turns must reach the handler guard even when unbound. In AUTO,
    preserve live streams unless the user explicitly requested planning.
    """
    if use_planning is not None:
        if type(use_planning) is not bool:
            raise TypeError("use_planning must be a boolean or None")
        return use_planning
    return available and (not streaming or is_explicit_planning_request(message))
