"""PIPELINE with an approval gate: a live analyst, a live reviewer, and a graph that says no."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from ..harness.model import parse_json
from ..harness.oracle import amount, entries, flag, identifier, identifiers
from ..harness.runner import Check, DemoBase, Env, Inputs
from ..harness.team import FunctionMember, JsonMember
from ..harness.world import (
    ORDER_BOOK,
    ORDERED_BOOK,
    PACKING_SLIPS,
    SHORT_ORDERS,
    SLIP_QUANTITIES,
    UNKNOWN_ORDERS,
    UNSHIPPED_UNITS,
)
from victor.framework.graph import END, StateGraph
from victor.teams import TeamFormation, UnifiedTeamCoordinator

ANALYST = (
    "You are the shipment analyst. Read the packing slips. Return only JSON: "
    '{"shipments": [{"order_id": "SO-xxxx", "shipped": <quantity as written on the slip>}], '
    '"unknown_orders": [<order ids on slips that are not in the order book>]}. '
    "Give every slip one entry in shipments, also when its order is not in the order book. "
    "Normalize order ids to uppercase."
)
REVIEWER = (
    "You are the reviewer. You receive the analyst's actual report. Verify it against the order "
    "book and the packing slips. Approve only when all of these hold: every slip's order id "
    "appears in the report with the quantity shipped exactly as the slip states; the unknown "
    "list equals the slip ids that are absent from the order book; the short orders and the "
    "total unshipped units you recompute match. A correct report must be approved. "
    'Return only JSON: {"approved": boolean, "short_orders": ["SO-xxxx", ...], '
    '"unshipped_units": number, "unknown_orders": ["SO-xxxx", ...]}.'
)
TASK = (
    "Packing slips:\n" + "\n".join(PACKING_SLIPS) + "\n\nOrder book:\n" + json.dumps(ORDERED_BOOK)
)


class ReconciliationState(dict):
    pass


def load_orders(_: dict[str, Any]) -> dict[str, Any]:
    return {"task": TASK}


def check_review(state: dict[str, Any]) -> dict[str, Any]:
    """The gate: publish an audit only when the reviewer verified the real report."""
    team = state["team_output"]
    members = team["member_results"]
    if not team["success"] or list(members) != ["analyst", "reviewer"]:
        raise RuntimeError("pipeline did not deliver both reports")
    review = parse_json(members["reviewer"].output)
    if not members["reviewer"].success or flag(review.get("approved")) is not True:
        raise RuntimeError("reconciliation report was not verified")
    return {"audit": {"formation": team["formation"], **review}}


async def run_pipeline(members: list[Any]) -> dict[str, Any]:
    coordinator = UnifiedTeamCoordinator(enable_observability=False, enable_rl=False)
    coordinator.set_formation(TeamFormation.PIPELINE)
    for member in members:
        coordinator.add_member(member)
    graph = StateGraph(ReconciliationState)
    graph.add_node("load_orders", load_orders)
    graph.add_node("reconcile", coordinator)
    graph.add_node("check_review", check_review)
    graph.set_entry_point("load_orders")
    graph.add_edge("load_orders", "reconcile")
    graph.add_edge("reconcile", "check_review")
    graph.add_edge("check_review", END)
    try:
        result = await graph.compile().invoke({"task": TASK})
        gate_error = getattr(result, "error", None)
        if gate_error or "audit" not in result.state:
            team = result.state.get("team_output") or {}
            members = {
                key: {"success": value.success, "error": (value.error or "")[:200]}
                for key, value in (team.get("member_results") or {}).items()
            }
            return {
                "audit": None,
                "error": str(gate_error or "gate produced no audit"),
                "members": members,
            }
        return {"audit": result.state["audit"], "error": None, "members": {}}
    except RuntimeError as exc:
        return {"audit": None, "error": str(exc)}


def _strict_review(task: Any, context: dict[str, Any]) -> str:
    """A deterministic reviewer: recompute from the slips and compare with the analyst."""
    report = json.loads(context["previous_output"])
    shipped = {item["order_id"]: item["shipped"] for item in report["shipments"]}
    short = sorted(
        row["id"] for row in ORDER_BOOK if shipped.get(row["id"], row["shipped"]) < row["ordered"]
    )
    units = sum(
        max(row["ordered"] - shipped.get(row["id"], row["shipped"]), 0) for row in ORDER_BOOK
    )
    known = {row["id"] for row in ORDER_BOOK}
    return json.dumps(
        {
            "approved": short == SHORT_ORDERS
            and units == UNSHIPPED_UNITS
            and set(report["unknown_orders"]) == set(UNKNOWN_ORDERS)
            and set(shipped) <= known | set(UNKNOWN_ORDERS),
            "short_orders": short,
            "unshipped_units": units,
            "unknown_orders": sorted(set(shipped) - known),
        }
    )


def slip_problems(report: dict[str, Any]) -> list[str]:
    """Compare the analyst's quantities with the slips, whatever the reviewer said of them."""
    read: dict[str, float | None] = {}
    problems = []
    for item in entries(report.get("shipments")):
        order = identifier(item)
        if order in read:
            problems.append(f"{order} listed twice")
        read[order] = amount(item.get("shipped")) if isinstance(item, dict) else None
    for order in sorted(set(read) | set(SLIP_QUANTITIES)):
        if read.get(order) != SLIP_QUANTITIES.get(order):
            problems.append(f"{order}={read.get(order)}, slip says {SLIP_QUANTITIES.get(order)}")
    return problems


class PipelineOrderGate(DemoBase):
    id = "team-pipeline"
    title = "Pipeline with an approval gate: analyst, reviewer, audit"
    domain = "business operations"
    capability = "PIPELINE formation plus a graph-level approval gate"
    problem = (
        "A live analyst extracts shipments from messy packing slips and hands its report to a "
        "live reviewer, who checks it against the order book. The audit publishes only on approval."
    )
    shows = [
        "real handoff between members",
        "reviewer verifies the actual report",
        "gate rejects a wrong report",
    ]

    def prompts(self) -> dict[str, str]:
        return {"analyst": ANALYST, "reviewer": REVIEWER, "task": TASK}

    def prepare(self) -> Inputs:
        return Inputs(
            scripted={
                "analyst": json.dumps(
                    {
                        "shipments": [
                            {"order_id": "SO-1001", "shipped": 12},
                            {"order_id": "SO-1002", "shipped": 5},
                            {"order_id": "SO-1003", "shipped": 10},
                            {"order_id": "SO-1004", "shipped": 3},
                            {"order_id": "SO-1005", "shipped": 4},
                            {"order_id": "SO-1006", "shipped": 9},
                            {"order_id": "SO-1009", "shipped": 3},
                        ],
                        "unknown_orders": UNKNOWN_ORDERS,
                    }
                ),
                "reviewer": json.dumps(
                    {
                        "approved": True,
                        "short_orders": SHORT_ORDERS,
                        "unshipped_units": UNSHIPPED_UNITS,
                        "unknown_orders": UNKNOWN_ORDERS,
                    }
                ),
            }
        )

    async def run(self, inputs: Inputs, sandbox: Path, env: Env) -> dict[str, Any]:
        analyst = JsonMember("analyst", env.model, ANALYST)
        reviewer = JsonMember("reviewer", env.model, REVIEWER)
        outcome = await run_pipeline([analyst, reviewer])
        return {
            **outcome,
            "analyst_report": analyst.outputs[-1] if analyst.outputs else "",
            "reviewer_prompt": reviewer.tasks[0] if reviewer.tasks else "",
        }

    def check(self, outcome: dict[str, Any], inputs: Inputs) -> list[Check]:
        audit = outcome.get("audit") or {}
        report = parse_json(outcome["analyst_report"]) if outcome["analyst_report"] else {}
        return [
            Check(
                "reviewer approved and the audit was published",
                outcome["error"] is None,
                str(outcome["error"]),
            ),
            Check(
                "audit names SO-1002 and SO-1004 with 6 unshipped units",
                identifiers(audit.get("short_orders")) == SHORT_ORDERS
                and amount(audit.get("unshipped_units")) == UNSHIPPED_UNITS,
                json.dumps(audit)[:120],
            ),
            Check(
                "the analyst flags the unknown order SO-1009",
                identifiers(report.get("unknown_orders")) == UNKNOWN_ORDERS,
                str(report.get("unknown_orders")),
            ),
            Check(
                "so does the reviewer's audit",
                identifiers(audit.get("unknown_orders")) == UNKNOWN_ORDERS,
                str(audit.get("unknown_orders")),
            ),
            Check(
                "the approved report has every slip with its own quantity",
                not slip_problems(report),
                "; ".join(slip_problems(report)),
            ),
            Check(
                "the reviewer received the analyst's actual output",
                bool(outcome["analyst_report"])
                and outcome["analyst_report"] in outcome["reviewer_prompt"],
            ),
        ]

    async def controls(self, inputs: Inputs, sandbox: Path, env: Env) -> list[Check]:
        wrong = FunctionMember(
            "analyst",
            lambda task, context: json.dumps(
                {
                    "shipments": [
                        {"order_id": "SO-1001", "shipped": 12},
                        {"order_id": "SO-1002", "shipped": 6},
                        {"order_id": "SO-1004", "shipped": 3},
                    ],
                    "unknown_orders": [],
                }
            ),
        )
        outcome = await run_pipeline([wrong, FunctionMember("reviewer", _strict_review)])
        return [
            Check(
                "a 5-unit analyst report is rejected",
                outcome["error"] == "reconciliation report was not verified",
                str(outcome["error"]),
            ),
            Check("no audit is published on rejection", outcome["audit"] is None),
        ]


demo = PipelineOrderGate()
