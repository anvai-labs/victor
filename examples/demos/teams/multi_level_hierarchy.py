"""MULTI_LEVEL_HIERARCHY: four stores, two regional managers, one director, one total."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import json
from ..harness.model import ContractError, parse_json
from ..harness.oracle import amount
from ..harness.runner import Check, DemoBase, Env, Inputs
from ..harness.team import JsonMember, run_team
from ..harness.world import COMPANY_TOTAL, STORE_LINES
from victor.teams import TeamFormation

SYSTEM = (
    "You handle one part of a sales roll-up. If the objective lists one store's orders, return "
    "that store's total. If you are given findings from your reports, add their totals. "
    'Return only JSON: {"total": <number in dollars, for example 18400>}.'
)
TREE = {
    "member_id": "director",
    "children": [
        {
            "member_id": "north_manager",
            "children": [
                {"member_id": "northgate_clerk", "children": []},
                {"member_id": "eastbrook_clerk", "children": []},
            ],
        },
        {
            "member_id": "south_manager",
            "children": [
                {"member_id": "southport_clerk", "children": []},
                {"member_id": "westfield_clerk", "children": []},
            ],
        },
    ],
}
MEMBERS = [
    "director",
    "north_manager",
    "south_manager",
    "northgate_clerk",
    "eastbrook_clerk",
    "southport_clerk",
    "westfield_clerk",
]
TASK = "Roll up last week's sales:\n" + "\n".join(STORE_LINES)
_TOTALS = {
    "northgate_clerk": 18_400,
    "eastbrook_clerk": 9_250,
    "southport_clerk": 12_075,
    "westfield_clerk": 7_600,
    "north_manager": 27_650,
    "south_manager": 19_675,
    "director": 47_325,
}


def _amount(output: str) -> float | None:
    """The total a member reported; 47325, 47325.0 and "$47,325.00" are the same amount."""
    try:
        return amount(parse_json(output).get("total"))
    except ContractError:
        return None


class MultiLevelRollUp(DemoBase):
    id = "team-multi-level-hierarchy"
    title = "Multi-level hierarchy: stores → regional managers → director"
    domain = "business operations"
    capability = "MULTI_LEVEL_HIERARCHY formation (explicit member tree)"
    problem = (
        "Weekly sales from four stores are summed by clerks, rolled up by two regional managers "
        "and totaled by a director. The expected total is $47,325."
    )
    shows = ["explicit hierarchy tree", "divide and synthesize upward", "every node runs once"]

    def prompts(self) -> dict[str, str]:
        return {"member": SYSTEM, "task": TASK}

    def prepare(self) -> Inputs:
        return Inputs(
            scripted={name: json.dumps({"total": total}) for name, total in _TOTALS.items()}
        )

    async def run(self, inputs: Inputs, sandbox: Path, env: Env) -> dict[str, Any]:
        members = [JsonMember(name, env.model, SYSTEM, require=("total",)) for name in MEMBERS]
        result = await run_team(
            TeamFormation.MULTI_LEVEL_HIERARCHY, members, TASK, context={"hierarchy": TREE}
        )
        return {
            "success": result["success"],
            "amounts": {
                key: _amount(value.output) for key, value in result["member_results"].items()
            },
            "runs": {member.id: member.invocations for member in members},
        }

    def check(self, outcome: dict[str, Any], inputs: Inputs) -> list[Check]:
        wrong = sorted(name for name in MEMBERS if outcome["amounts"].get(name) != _TOTALS[name])
        return [
            Check("team succeeded", outcome["success"] is True),
            Check(
                "every node ran exactly once",
                all(outcome["runs"].get(name) == 1 for name in MEMBERS),
                str(outcome["runs"]),
            ),
            Check(
                "every level reports the right amount",
                not wrong,
                ", ".join(f"{name}={outcome['amounts'].get(name)}" for name in wrong),
            ),
            Check(
                "director totals $47,325",
                outcome["amounts"].get("director") == COMPANY_TOTAL,
                str(outcome["amounts"].get("director")),
            ),
        ]

    async def controls(self, inputs: Inputs, sandbox: Path, env: Env) -> list[Check]:
        broken = {
            **TREE,
            "children": [
                {
                    **TREE["children"][0],
                    "children": [
                        {"member_id": "ghost_clerk", "children": []},
                        *TREE["children"][0]["children"],
                    ],
                }
            ],
        }
        members = [JsonMember(name, env.model, SYSTEM) for name in MEMBERS]
        try:
            result = await run_team(
                TeamFormation.MULTI_LEVEL_HIERARCHY, members, TASK, context={"hierarchy": broken}
            )
            refused = result["success"] is False
        except ValueError as exc:
            refused = "unknown or duplicate member" in str(exc)
        return [
            Check(
                "a tree naming an unknown member is refused before any model call",
                refused and not any(member.tasks for member in members),
            )
        ]


demo = MultiLevelRollUp()
