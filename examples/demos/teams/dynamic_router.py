"""DYNAMIC_ROUTER: each ticket reaches exactly one specialist by an explicit keyword route."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from ..harness.runner import Check, DemoBase, Env, Inputs
from ..harness.team import LiveMember, run_team
from ..harness.world import TICKETS
from victor.teams import TeamFormation

ROUTES = {
    "refund": "billing",
    "invoice": "billing",
    "login": "technical",
    "error": "technical",
    "breach": "security",
    "data leak": "security",
}
MEMBERS = ["generalist", "billing", "technical", "security"]  # first = default route
SYSTEM = (
    "You are {queue} support. Reply in one or two sentences with the likely cause and the next "
    "step. Plain text only."
)


def specialist(name: str, model: Any) -> LiveMember:
    return LiveMember(name, model, SYSTEM.format(queue=name))


class DynamicRouterTickets(DemoBase):
    id = "team-dynamic-router"
    title = "Dynamic router: six tickets, one specialist each"
    domain = "customer support"
    capability = "DYNAMIC_ROUTER formation (keyword routes, default member)"
    problem = (
        "Route six support tickets to billing, technical, security or the generalist. Each ticket "
        "reaches exactly one member and the routing reason is recorded."
    )
    shows = [
        "explicit route table",
        "default route for unmatched tasks",
        "literal, order-dependent matching",
    ]

    control_calls_model = True

    def prompts(self) -> dict[str, str]:
        return {
            **{name: SYSTEM.format(queue=name) for name in MEMBERS},
            "tickets": json.dumps(TICKETS),
        }

    def prepare(self) -> Inputs:
        return Inputs(
            scripted={
                "generalist": "Yes, we ship to Puerto Rico by USPS; duties may apply.",
                "billing": [
                    "Void the duplicate charge and credit the customer.",
                    "The refund is scheduled for the next billing run.",
                ],
                "technical": [
                    "Clear the stale session cookie and re-issue the reset link.",
                    "The 500s come from the latest deploy; roll it back.",
                ],
                "security": "Escalate to the security on-call and restrict search results now.",
            }
        )

    async def route(self, subject: str, env: Env) -> dict[str, Any]:
        members = [specialist(name, env.model) for name in MEMBERS]
        result = await run_team(
            TeamFormation.DYNAMIC_ROUTER, members, subject, context={"router_routes": ROUTES}
        )
        routed = list(result["member_results"])
        routed = routed[0] if len(routed) == 1 else ",".join(routed)
        reason = str(next(iter(result["member_results"].values())).metadata.get("routing_reason"))
        return {"routed": routed, "reason": reason, "success": result["success"]}

    async def run(self, inputs: Inputs, sandbox: Path, env: Env) -> dict[str, Any]:
        routed = {
            row["id"]: await self.route(f"{row['id']}: {row['subject']}", env) for row in TICKETS
        }
        return routed

    def check(self, outcome: dict[str, Any], inputs: Inputs) -> list[Check]:
        expected = {row["id"]: row["queue"] for row in TICKETS}
        wrong = [
            f"{ticket}→{run['routed']} (expected {expected[ticket]})"
            for ticket, run in outcome.items()
            if run["routed"] != expected[ticket]
        ]
        reasons_ok = all(
            (
                run["reason"].startswith("Keyword match")
                if expected[ticket] != "generalist"
                else run["reason"].startswith("No matching route")
            )
            for ticket, run in outcome.items()
        )
        return [
            Check(
                "all six tickets routed to the right member",
                not wrong and len(outcome) == 6,
                "; ".join(wrong),
            ),
            Check(
                "every route records its reason",
                reasons_ok and all(run["success"] for run in outcome.values()),
                "; ".join(run["reason"] for run in outcome.values())[:160],
            ),
        ]

    async def controls(self, inputs: Inputs, sandbox: Path, env: Env) -> list[Check]:
        ambiguous = await self.route("T-9: Error charging my invoice", env)
        unmatched = await self.route("T-10: Thanks for the quick delivery!", env)
        return [
            Check(
                "two matching keywords: the first listed wins (invoice → billing)",
                ambiguous["routed"] == "billing",
                ambiguous["reason"],
            ),
            Check(
                "no matching keyword: the default generalist, never a specialist",
                unmatched["routed"] == "generalist",
                unmatched["reason"],
            ),
        ]


demo = DynamicRouterTickets()
