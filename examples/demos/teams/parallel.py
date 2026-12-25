"""PARALLEL: two counters, two sources, both reports required and they must agree."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from ..harness.model import parse_json
from ..harness.oracle import amount, identifiers
from ..harness.runner import Check, DemoBase, Env, Inputs
from ..harness.team import FunctionMember, JsonMember, run_team
from ..harness.world import (
    ORDER_BOOK,
    ORDERED_BOOK,
    PACKING_SLIPS,
    SHORT_ORDERS,
    UNKNOWN_ORDERS,
    UNSHIPPED_UNITS,
)
from victor.teams import TeamFormation

# PARALLEL gives every member the same task, so each source is in its own counter's brief. If
# both were in the task, either count could be read from the other source.
BOOK = (
    "You are the order-book counter. Your only source is the order book below. For each order, "
    'unshipped = ordered - shipped. Return only JSON: {"unshipped_units": number, "short_orders": '
    '["SO-xxxx", ...]} with order ids only, no objects.\n\nOrder book:\n' + json.dumps(ORDER_BOOK)
)
SLIPS = (
    "You are the packing-slip counter. Use the quantity shipped as written on each packing slip and "
    "the ordered quantity from the order book; the book does not say what was shipped. Flag slip "
    "order ids that are not in the order book. "
    'Return only JSON: {"unshipped_units": number, "short_orders": ["SO-xxxx", ...], '
    '"unknown_orders": ["SO-xxxx", ...]} with order ids only, no objects.\n\nPacking slips:\n'
    + "\n".join(PACKING_SLIPS)
    + "\n\nOrder book:\n"
    + json.dumps(ORDERED_BOOK)
)
TASK = "Count the units that were ordered but not shipped, from your own source."
_TRUTH = {"unshipped_units": UNSHIPPED_UNITS, "short_orders": SHORT_ORDERS}


def both_sources_required(result: dict[str, Any]) -> bool:
    """The gate a consumer applies when both counts are required (PARALLEL alone does not)."""
    members = result["member_results"]
    return (
        bool(result["success"])
        and set(members) == {"book_counter", "slip_counter"}
        and all(member.success for member in members.values())
    )


def count_problems(report: dict[str, Any]) -> list[str]:
    problems = []
    if amount(report.get("unshipped_units")) != UNSHIPPED_UNITS:
        problems.append(f"unshipped_units={report.get('unshipped_units')}")
    if identifiers(report.get("short_orders")) != SHORT_ORDERS:
        problems.append(f"short_orders={report.get('short_orders')}")
    return problems


class ParallelStockCount(DemoBase):
    id = "team-parallel"
    title = "Parallel stock count from two sources"
    domain = "business operations"
    capability = "PARALLEL formation"
    problem = (
        "Two counters independently compute unshipped units, one from the order book and one "
        "from messy packing slips. Both reports are required and must agree."
    )
    shows = [
        "independent concurrent members",
        "redundancy tolerance is by contract",
        "a both-required gate",
    ]

    def prompts(self) -> dict[str, str]:
        return {"book_counter": BOOK, "slip_counter": SLIPS, "task": TASK}

    def prepare(self) -> Inputs:
        return Inputs(
            scripted={
                "book_counter": json.dumps(_TRUTH),
                "slip_counter": json.dumps({**_TRUTH, "unknown_orders": UNKNOWN_ORDERS}),
            }
        )

    async def run(self, inputs: Inputs, sandbox: Path, env: Env) -> dict[str, Any]:
        members = [
            JsonMember("book_counter", env.model, BOOK, think=True),
            JsonMember("slip_counter", env.model, SLIPS, think=True),
        ]
        result = await run_team(TeamFormation.PARALLEL, members, TASK)
        return {
            "success": result["success"],
            "complete": both_sources_required(result),
            "members": list(result["member_results"]),
            "reports": {
                key: parse_json(value.output) for key, value in result["member_results"].items()
            },
            "handed_over": [
                member.id
                for member in members
                if any("Previous member output" in task for task in member.tasks)
            ],
        }

    def check(self, outcome: dict[str, Any], inputs: Inputs) -> list[Check]:
        reports = outcome["reports"]
        problems = {name: count_problems(report) for name, report in reports.items()}
        unknown = identifiers(reports.get("slip_counter", {}).get("unknown_orders"))
        return [
            Check("team succeeded", outcome["success"] is True),
            Check(
                "both counters reported and succeeded",
                outcome["complete"] is True,
                str(outcome["members"]),
            ),
            Check(
                "both counts equal 6 units across SO-1002 and SO-1004",
                len(problems) == 2 and not any(problems.values()),
                str(problems),
            ),
            Check(
                "neither counter saw the other's report",
                not outcome["handed_over"],
                str(outcome["handed_over"]),
            ),
            Check(
                "slip counter flags the unknown order SO-1009",
                set(unknown) == set(UNKNOWN_ORDERS),
                str(unknown),
            ),
        ]

    async def controls(self, inputs: Inputs, sandbox: Path, env: Env) -> list[Check]:
        members = [
            FunctionMember("book_counter", lambda task, context: json.dumps(_TRUTH)),
            FunctionMember(
                "slip_counter",
                lambda task, context: {
                    "success": False,
                    "output": "",
                    "error": "slip source unavailable",
                },
            ),
        ]
        result = await run_team(TeamFormation.PARALLEL, members, TASK)
        listed = "slip_counter" in str(result.get("final_output", ""))
        return [
            Check(
                "PARALLEL tolerates a failed member by contract and names it in the output",
                result["success"] is True and listed,
                str(result.get("final_output"))[-80:],
            ),
            Check(
                "a both-required gate rejects that partial result",
                not both_sources_required(result),
            ),
        ]


demo = ParallelStockCount()
