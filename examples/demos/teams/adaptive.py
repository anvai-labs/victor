"""ADAPTIVE: parallel fails because the checker needs the loader's report; the team switches to sequential."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from ..harness.model import parse_json
from ..harness.oracle import entries
from ..harness.runner import Check, DemoBase, Env, Inputs
from ..harness.team import FunctionMember, JsonMember, run_team
from ..harness.world import ORDER_BOOK, PACKING_SLIPS, SHORT_ORDERS, UNSHIPPED_UNITS
from victor.teams import TeamFormation

LOADER = (
    "You are the loader. From the packing slips compute the unshipped units and the short orders; "
    'flag order ids that are not in the order book. Return only JSON: {"unshipped_units": number, '
    '"short_orders": [...], "unknown_orders": [...]}.'
)
TASK = "Packing slips:\n" + "\n".join(PACKING_SLIPS) + "\n\nOrder book:\n" + json.dumps(ORDER_BOOK)


def checker(task: Any, context: dict[str, Any]) -> dict[str, Any]:
    """A verifier that can only work after the loader: it needs the previous member's output."""
    previous = context.get("previous_output")
    if not previous:
        return {
            "success": False,
            "output": "",
            "error": "no report to check",
            "metadata": {"quality_score": 0.0},
        }
    try:
        report = parse_json(previous)
    except Exception:  # noqa: BLE001 - any unreadable report is a low-quality result
        return {
            "success": False,
            "output": "",
            "error": "unreadable report",
            "metadata": {"quality_score": 0.1},
        }
    ok = (
        report.get("unshipped_units") == UNSHIPPED_UNITS
        and sorted(str(item) for item in entries(report.get("short_orders"))) == SHORT_ORDERS
    )
    return {
        "success": ok,
        "output": "report verified" if ok else "totals disagree",
        "error": None if ok else "totals disagree",
        "metadata": {"quality_score": 1.0 if ok else 0.2},
    }


def options(switches: int) -> dict[str, Any]:
    return {
        "adaptive_options": {
            "formation_cycle": ["parallel", "sequential"],
            "max_switches": switches,
            "performance_threshold": 0.5,
        },
        "initial_formation_hint": "parallel",
    }


class AdaptiveFallback(DemoBase):
    id = "team-adaptive"
    title = "Adaptive: parallel fails, the team switches to sequential"
    domain = "business operations"
    capability = "ADAPTIVE formation (bounded switching driven by member quality scores)"
    problem = (
        "A loader and a checker verify the stock count. In parallel the checker has nothing to "
        "check and fails; the team must switch once to sequential and succeed within its budget."
    )
    shows = [
        "quality_score feedback",
        "bounded topology switching",
        "costs are kept across switches",
    ]

    def prompts(self) -> dict[str, str]:
        return {"loader": LOADER, "task": TASK}

    def prepare(self) -> Inputs:
        return Inputs(
            scripted={
                "loader": [
                    json.dumps(
                        {
                            "unshipped_units": 6,
                            "short_orders": SHORT_ORDERS,
                            "unknown_orders": ["SO-1009"],
                        }
                    )
                ]
                * 2
            }
        )

    async def run(self, inputs: Inputs, sandbox: Path, env: Env) -> dict[str, Any]:
        members = [
            JsonMember(
                "loader", env.model, LOADER, lift=lambda reply: {"quality_score": 1.0}, think=True
            ),
            FunctionMember("checker", checker),
        ]
        result = await run_team(TeamFormation.ADAPTIVE, members, TASK, context=options(1))
        latest = next(iter(result["member_results"].values()))
        history = latest.metadata.get("formation_history") or []
        return {
            "success": result["success"],
            "switches": latest.metadata.get("formation_switches"),
            "current": latest.metadata.get("current_formation"),
            "history": [entry["formation"] for entry in history],
        }

    def check(self, outcome: dict[str, Any], inputs: Inputs) -> list[Check]:
        return [
            Check("team succeeded after switching", outcome["success"] is True),
            Check(
                "exactly one topology switch",
                outcome["switches"] == 1 and outcome["history"] == ["parallel", "sequential"],
                f"switches={outcome['switches']} history={outcome['history']}",
            ),
            Check(
                "finished in sequential",
                outcome["current"] == "sequential",
                str(outcome["current"]),
            ),
        ]

    async def controls(self, inputs: Inputs, sandbox: Path, env: Env) -> list[Check]:
        members = [
            FunctionMember(
                "loader",
                lambda task, context: json.dumps(
                    {"unshipped_units": 6, "short_orders": SHORT_ORDERS}
                ),
            ),
            FunctionMember("checker", checker),
        ]
        result = await run_team(TeamFormation.ADAPTIVE, members, TASK, context=options(0))
        latest = next(iter(result["member_results"].values()))
        return [
            Check(
                "with no switch budget the team stays parallel and fails honestly",
                result["success"] is False
                and latest.metadata.get("formation_switches") == 0
                and latest.metadata.get("current_formation") == "parallel",
            ),
        ]


demo = AdaptiveFallback()
