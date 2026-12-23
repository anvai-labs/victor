"""Victor demo templates.

One runnable, self-checking problem per domain and per team formation. Every demo
ships an independent oracle and a negative control, runs offline against scripted
replies, and runs live with ``python -m examples.demos run --live``.
"""

from typing import Any

from victor.teams import TeamFormation

from .harness.runner import Demo
from .single import DEMOS as SINGLE
from .teams import DEMOS as TEAMS

DEMOS: dict[str, Demo] = {demo.id: demo for demo in (*SINGLE, *TEAMS)}

# Every formation in TeamFormation has exactly one template that drives it.
BY_FORMATION: dict[TeamFormation, str] = {
    TeamFormation.SEQUENTIAL: "team-sequential",
    TeamFormation.PARALLEL: "team-parallel",
    TeamFormation.HIERARCHICAL: "team-hierarchical",
    TeamFormation.PIPELINE: "team-pipeline",
    TeamFormation.CONSENSUS: "team-consensus",
    TeamFormation.REFLECTION: "team-reflection",
    TeamFormation.GROUP_CHAT: "team-group-chat",
    TeamFormation.DEBATE: "team-debate",
    TeamFormation.HANDOFF: "team-handoff",
    TeamFormation.ADAPTIVE: "team-adaptive",
    TeamFormation.DYNAMIC_ROUTER: "team-dynamic-router",
    TeamFormation.MULTI_LEVEL_HIERARCHY: "team-multi-level-hierarchy",
}
VARIANTS: dict[str, str] = {
    "team-ensemble-vote": "PARALLEL with ensemble_mode=vote (strict majority)",
    "team-human-in-the-loop": "SEQUENTIAL with a durable approval pause and a human decision",
}


def catalogue() -> list[dict[str, Any]]:
    return [
        {
            "id": demo.id,
            "title": demo.title,
            "domain": demo.domain,
            "capability": demo.capability,
            "problem": demo.problem,
            "shows": demo.shows,
        }
        for demo in DEMOS.values()
    ]


__all__ = ["DEMOS", "BY_FORMATION", "VARIANTS", "catalogue"]
