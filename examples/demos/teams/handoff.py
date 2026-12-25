"""HANDOFF: triage passes the ticket to the right specialist, who passes it to QA."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from ..harness.runner import Check, DemoBase, Env, Inputs
from ..harness.team import FunctionMember, JsonMember, run_team
from ..harness.world import TICKETS
from victor.teams import TeamFormation

CONTRACT = (
    ' Return only JSON: {"content": "...", "done": boolean, "handoff_to": "<peer id>" or null}.'
)
TRIAGE = (
    "You are triage. You never finish a ticket. Summarize it in one sentence and hand it to the "
    "right specialist with done=false: billing for invoice, refund or payment issues; technical "
    "for errors, logins or bugs." + CONTRACT
)
BILLING = (
    "You are billing support. State the fix for the ticket, then hand off to qa with done=false."
    + CONTRACT[:-2]
    + ', "action": "...", "target": "..."}. action is what the fix does: refund (give money back or '
    "void a charge), collect (charge the customer), resend (send a document again) or none. target "
    "is what it does that to: duplicate_charge, whole_invoice, invoice_copy or none."
)
TECHNICAL = (
    "You are technical support. State the fix for the ticket, then hand off to qa with done=false."
    + CONTRACT[:-2]
    + ', "action": "...", "target": "..."}. action is what the fix does: clear (delete, revoke or '
    "invalidate), change (set a new one), restart or none. target is what it does that to: sessions "
    "(also their cookies and tokens), password, server or none."
)
QA = (
    "You are QA. Check that the proposed fix is specific and matches the ticket type. If it is, "
    "reply 'Verified: ...' with done=true and handoff_to null. If not, hand it back to the "
    "specialist with done=false." + CONTRACT
)
CONTEXT = {"handoff_start_id": "triage", "conversation_max_turns": 5}
CASES = {"T-1": ["triage", "billing", "qa"], "T-3": ["triage", "technical", "qa"]}
# The fix each ticket needs, in the specialists' own two fields. QA's word is not enough,
# because a QA member that approves anything would pass a ticket without a fix.
BILLING_FIX = {
    "action": ("refund", "collect", "resend", "none"),
    "target": ("duplicate_charge", "whole_invoice", "invoice_copy", "none"),
}
TECHNICAL_FIX = {
    "action": ("clear", "change", "restart", "none"),
    "target": ("sessions", "password", "server", "none"),
}
FIXES = {
    "T-1": {"action": "refund", "target": "duplicate_charge"},
    "T-3": {"action": "clear", "target": "sessions"},
}
_TICKETS = {row["id"]: row["subject"] for row in TICKETS}


class HandoffTicketRelay(DemoBase):
    id = "team-handoff"
    title = "Handoff relay: triage → specialist → QA"
    domain = "customer support"
    capability = "HANDOFF formation (a member names the next speaker)"
    problem = (
        "A billing ticket and a login ticket each travel from triage to the right specialist and "
        "then to QA, which closes the ticket only when the fix is specific."
    )
    shows = ["explicit handoff_to", "each unfinished turn must name a peer", "QA closes"]

    def prompts(self) -> dict[str, str]:
        return {
            "triage": TRIAGE,
            "billing": BILLING,
            "technical": TECHNICAL,
            "qa": QA,
            "tickets": json.dumps(_TICKETS),
        }

    def prepare(self) -> Inputs:
        return Inputs(
            scripted={
                "triage": [
                    json.dumps(
                        {
                            "content": "Duplicate charge on INV-2210.",
                            "done": False,
                            "handoff_to": "billing",
                        }
                    ),
                    json.dumps(
                        {
                            "content": "Login loop after a password reset.",
                            "done": False,
                            "handoff_to": "technical",
                        }
                    ),
                ],
                "billing": [
                    json.dumps(
                        {
                            "content": "Void the second charge and credit the customer.",
                            "done": False,
                            "handoff_to": "qa",
                            **FIXES["T-1"],
                        }
                    )
                ],
                "technical": [
                    json.dumps(
                        {
                            "content": "Clear the stale session cookie and re-issue the reset link.",
                            "done": False,
                            "handoff_to": "qa",
                            **FIXES["T-3"],
                        }
                    )
                ],
                "qa": [
                    json.dumps(
                        {
                            "content": "Verified: the fix is specific to the ticket.",
                            "done": True,
                            "handoff_to": None,
                        }
                    )
                ]
                * 2,
            }
        )

    async def run(self, inputs: Inputs, sandbox: Path, env: Env) -> dict[str, Any]:
        runs: dict[str, dict[str, Any]] = {}
        for ticket_id, expected in CASES.items():
            order: list[str] = []
            members = [
                JsonMember("triage", env.model, TRIAGE, log=order),
                JsonMember("billing", env.model, BILLING, log=order, choices=BILLING_FIX),
                JsonMember("technical", env.model, TECHNICAL, log=order, choices=TECHNICAL_FIX),
                JsonMember("qa", env.model, QA, log=order),
            ]
            result = await run_team(
                TeamFormation.HANDOFF,
                members,
                f"{ticket_id}: {_TICKETS[ticket_id]}",
                context=dict(CONTEXT),
            )
            runs[ticket_id] = {
                "expected": expected,
                "order": list(order),
                "fix": next(
                    (
                        item.reports[-1]
                        for item in members
                        if item.id == expected[1] and item.reports
                    ),
                    None,
                ),
                "success": result["success"],
                "termination": sorted(
                    {
                        str(value.metadata.get("conversation_termination"))
                        for value in result["member_results"].values()
                    }
                ),
            }
        return runs

    def check(self, outcome: dict[str, Any], inputs: Inputs) -> list[Check]:
        checks: list[Check] = []
        for ticket_id, run in outcome.items():
            expected = run["expected"]
            checks.append(
                Check(
                    f"{ticket_id} went {' → '.join(expected[:2])} and was closed by QA",
                    run["order"][:2] == expected[:2]
                    and run["order"][-1] == "qa"
                    and set(run["order"]) <= set(expected)
                    and len(run["order"]) <= 6,
                    " → ".join(run["order"]),
                )
            )
            checks.append(
                Check(
                    f"{ticket_id} closed by QA with done",
                    run["success"] and run["termination"] == ["done"],
                    str(run["termination"]),
                )
            )
            checks.append(
                Check(
                    f"{ticket_id} got a fix that fits the ticket",
                    run["fix"] == FIXES[ticket_id],
                    f"{run['fix']}, needed {FIXES[ticket_id]}",
                )
            )
        return checks

    async def controls(self, inputs: Inputs, sandbox: Path, env: Env) -> list[Check]:
        self_handoff = FunctionMember(
            "triage",
            lambda task, context: json.dumps(
                {"content": "I will handle it.", "done": False, "handoff_to": "triage"}
            ),
        )
        members = [
            self_handoff,
            FunctionMember("billing", lambda task, context: "{}"),
            FunctionMember("qa", lambda task, context: "{}"),
        ]
        result = await run_team(
            TeamFormation.HANDOFF, members, "T-1: anything", context=dict(CONTEXT)
        )
        return [
            Check(
                "a self-handoff is refused by the formation",
                result["success"] is False,
                str(result.get("error", ""))[:80],
            ),
            Check(
                "no later member ran after the refused handoff",
                all(not member.tasks for member in members[1:]),
            ),
        ]


demo = HandoffTicketRelay()
