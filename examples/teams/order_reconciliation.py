"""Offline order reconciliation through StateGraph and a two-member PIPELINE.

Run from the repository root: python examples/teams/order_reconciliation.py
The order book is synthetic. No API keys, model calls, tools, or writes are needed.
"""

from __future__ import annotations

import asyncio
import json
from typing import Any, TypedDict

from victor.framework.graph import END, StateGraph
from victor.teams import AgentMessage, TeamFormation, UnifiedTeamCoordinator


class Order(TypedDict):
    id: str
    ordered: int
    shipped: int


class ReconciliationState(TypedDict, total=False):
    task: str
    orders: list[Order]
    team_output: dict[str, Any]
    audit: dict[str, Any]


class ReconciliationMember:
    """A scripted team member; the reviewer receives the real pipeline handoff."""

    role = None

    def __init__(self, member_id: str) -> None:
        self.id = member_id

    async def receive_message(self, message: AgentMessage) -> None:
        return None

    async def execute_task(self, task: str, context: dict[str, Any]) -> str:
        orders: list[Order] = context["orders"]
        if self.id == "analyst":
            short = {row["id"]: row["ordered"] - row["shipped"] for row in orders}
            outstanding = {key: amount for key, amount in short.items() if amount > 0}
            return json.dumps(
                {
                    "order_ids": sorted(outstanding),
                    "total_unshipped_units": sum(outstanding.values()),
                }
            )

        prior = json.loads(context["previous_output"])
        review = {
            "order_ids": sorted(row["id"] for row in orders if row["shipped"] < row["ordered"]),
            "total_unshipped_units": sum(max(row["ordered"] - row["shipped"], 0) for row in orders),
        }
        return json.dumps({"approved": prior == review, **review})


def load_orders(_: ReconciliationState) -> dict[str, Any]:
    return {
        "orders": [
            {"id": "DEMO-100", "ordered": 4, "shipped": 4},
            {"id": "DEMO-101", "ordered": 7, "shipped": 4},
            {"id": "DEMO-102", "ordered": 5, "shipped": 2},
            {"id": "DEMO-103", "ordered": 2, "shipped": 2},
        ]
    }


def check_review(state: ReconciliationState) -> dict[str, Any]:
    team = state["team_output"]
    members = team["member_results"]
    if not team["success"] or list(members) != ["analyst", "reviewer"]:
        raise RuntimeError("reconciliation pipeline did not deliver both reports")
    review = json.loads(members["reviewer"].output)
    if not members["reviewer"].success or review.get("approved") is not True:
        raise RuntimeError("reconciliation report was not verified")
    return {"audit": {"formation": team["formation"], "members": list(members), **review}}


async def main() -> None:
    coordinator = UnifiedTeamCoordinator(enable_observability=False, enable_rl=False)
    coordinator.set_formation(TeamFormation.PIPELINE)
    coordinator.add_member(ReconciliationMember("analyst"))
    coordinator.add_member(ReconciliationMember("reviewer"))

    graph = StateGraph(ReconciliationState)
    graph.add_node("load_orders", load_orders)
    graph.add_node("reconcile", coordinator)
    graph.add_node("check_review", check_review)
    graph.set_entry_point("load_orders")
    graph.add_edge("load_orders", "reconcile")
    graph.add_edge("reconcile", "check_review")
    graph.add_edge("check_review", END)
    result = await graph.compile().invoke({"task": "Reconcile the synthetic order book"})
    print(json.dumps(result.state["audit"], indent=2))


if __name__ == "__main__":
    asyncio.run(main())
