"""SEQUENTIAL: intake → policy clerk → reply writer, each handing its real output onward."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from ..harness.model import parse_json
from ..harness.oracle import DENIES, GRANTS, REFUSES, affirms, amount, cites_rule, rows
from ..harness.runner import Check, DemoBase, Env, Inputs
from ..harness.team import JsonMember, outputs, run_team
from ..harness.world import REFUND_EMAILS, REFUND_POLICY, REFUND_TRUTH, REFUNDS
from victor.teams import TeamFormation

INTAKE = (
    "You are intake at Harbor Parts Co. From each refund request email extract one record. "
    'Return only JSON: {"requests": [{"id": "RR-xxx", "amount": number, "days": number, '
    '"kind": "parts" or "services", "reason": "..."}]}.'
)
POLICY = (
    "You are the refunds policy clerk. Apply this policy to the requests you receive:\n"
    + REFUND_POLICY
    + '\nReturn only JSON: {"decisions": [{"id": "RR-xxx", "decision": "approve" or "deny", '
    '"refund_amount": number, "rule": <policy rule number>}]}'
)
WRITER = (
    "You write customer replies. For each decision write a short email (subject, body). State "
    "the decision; when approved give the exact refund amount; when denied cite the policy rule "
    'number. Return only JSON: {"emails": [{"id": "RR-xxx", "subject": "...", "body": "..."}]}.'
)
TASK = "Process these refund requests:\n" + "\n".join(REFUND_EMAILS)
ORDER = ["intake", "policy_clerk", "writer"]
REQUEST_IDS = ["RR-501", "RR-503"]


def _decisions(ids: list[str]) -> dict[str, Any]:
    return {
        "decisions": [
            {
                "id": identifier,
                "decision": REFUND_TRUTH[identifier][0],
                "refund_amount": REFUND_TRUTH[identifier][1],
                "rule": REFUND_TRUTH[identifier][2],
            }
            for identifier in ids
        ]
    }


_SCRIPTED_INTAKE = {
    "requests": [
        {"id": "RR-501", "amount": 84.00, "days": 20, "kind": "parts", "reason": "wrong fit"},
        {"id": "RR-503", "amount": 45.00, "days": 10, "kind": "services", "reason": "not needed"},
    ]
}
_SCRIPTED_DECISIONS = _decisions(["RR-501", "RR-503"])
_SCRIPTED_EMAILS = {
    "emails": [
        {
            "id": "RR-501",
            "subject": "Your return RR-501",
            "body": "Approved: we will refund $84.00 (rule 1).",
        },
        {
            "id": "RR-503",
            "subject": "Your request RR-503",
            "body": "Denied: performed services are non-refundable (rule 3).",
        },
    ]
}


def intake_problems(requests: Any) -> list[str]:
    """Compare the extracted records with the emails."""
    truth = {row["id"]: row for row in REFUNDS if row["id"] in REQUEST_IDS}
    found = rows(requests, "requests")
    problems = []
    if sorted(str(item.get("id")) for item in found) != REQUEST_IDS:
        problems.append(f"requests {[item.get('id') for item in found]}")
    for item in found:
        row = truth.get(str(item.get("id")), {})
        for name in ("amount", "days"):
            if row and amount(item.get(name)) != row[name]:
                problems.append(f"{item['id']}.{name}={item.get(name)!r}")
        if row and not str(item.get("kind")).casefold().startswith(row["kind"].rstrip("s")):
            problems.append(f"{item['id']}.kind={item.get('kind')!r}")
    return problems


def decision_problems(decisions: Any) -> list[str]:
    """Compare the clerk's decisions with the policy; each request needs exactly one."""
    problems = []
    found = rows(decisions, "decisions")
    if sorted(str(item.get("id")) for item in found) != REQUEST_IDS:
        problems.append(f"decided {[item.get('id') for item in found]}")
    for item in found:
        truth = REFUND_TRUTH.get(str(item.get("id")))
        given = (
            str(item.get("decision")).casefold(),
            amount(item.get("refund_amount") or 0),
            amount(item.get("rule")),
        )
        if truth is None or given != truth:
            problems.append(
                f"{item.get('id')}={item.get('decision')}/{item.get('refund_amount')}"
                f"/rule {item.get('rule')}"
            )
    return problems


def email_problems(emails: Any) -> list[str]:
    """What a customer would misunderstand: each email must say its decision, and only that."""
    found = rows(emails, "emails")
    bodies = {str(item.get("id")).upper(): str(item.get("body") or "") for item in found}
    problems = []
    if sorted(bodies) != REQUEST_IDS or len(found) != len(REQUEST_IDS):
        problems.append(f"emails for {sorted(bodies)}")
    approved, denied = bodies.get("RR-501", ""), bodies.get("RR-503", "")
    if not affirms(approved, GRANTS):
        problems.append("RR-501 does not say the refund is approved")
    if affirms(approved, REFUSES):
        problems.append("RR-501 also denies the refund")
    if not affirms(approved, r"\$?\b84(?:\.00)?\b"):
        problems.append("RR-501 does not state $84.00")
    if not affirms(denied, DENIES):
        problems.append("RR-503 does not say the refund is denied")
    if affirms(denied, GRANTS):
        problems.append("RR-503 also promises a refund")
    if not cites_rule(denied, 3):
        problems.append("RR-503 does not cite rule 3")
    return problems


class SequentialRefundChain(DemoBase):
    id = "team-sequential"
    title = "Sequential chain: intake, policy clerk, customer reply"
    domain = "business operations"
    capability = "SEQUENTIAL formation"
    problem = (
        "Two refund emails flow through intake, a policy clerk and a reply writer. Each member "
        "must build on the previous member's actual output."
    )
    shows = [
        "ordered execution",
        "context chaining via previous_output",
        "a denial survives to the customer",
    ]

    def prompts(self) -> dict[str, str]:
        return {"intake": INTAKE, "policy_clerk": POLICY, "writer": WRITER, "task": TASK}

    def prepare(self) -> Inputs:
        return Inputs(
            scripted={
                "intake": json.dumps(_SCRIPTED_INTAKE),
                "policy_clerk": json.dumps(_SCRIPTED_DECISIONS),
                "writer": json.dumps(_SCRIPTED_EMAILS),
            }
        )

    async def run(self, inputs: Inputs, sandbox: Path, env: Env) -> dict[str, Any]:
        members = [
            JsonMember("intake", env.model, INTAKE),
            JsonMember("policy_clerk", env.model, POLICY),
            JsonMember("writer", env.model, WRITER),
        ]
        result = await run_team(
            TeamFormation.SEQUENTIAL,
            members,
            TASK,
        )
        out = outputs(result)
        return {
            "success": result["success"],
            "order": list(result["member_results"]),
            "intake": parse_json(out["intake"]),
            "decisions": parse_json(out["policy_clerk"]).get("decisions"),
            "emails": parse_json(out["writer"]).get("emails"),
            "handoffs": [
                out["intake"] in members[1].tasks[0] if members[1].tasks else False,
                out["policy_clerk"] in members[2].tasks[0] if members[2].tasks else False,
            ],
        }

    def check(self, outcome: dict[str, Any], inputs: Inputs) -> list[Check]:
        extracted = intake_problems(outcome["intake"].get("requests"))
        problems = decision_problems(outcome["decisions"])
        unclear = email_problems(outcome["emails"])
        return [
            Check("team succeeded", outcome["success"] is True),
            Check(
                "members ran in order intake → policy_clerk → writer",
                outcome["order"] == ORDER,
                str(outcome["order"]),
            ),
            Check(
                "intake extracted both requests with amount, days and kind",
                not extracted,
                "; ".join(extracted),
            ),
            Check(
                "policy decisions match the truth (RR-501 approved $84.00, RR-503 denied)",
                not problems,
                "; ".join(problems),
            ),
            Check(
                "each member received the previous member's actual output",
                all(outcome["handoffs"]),
                str(outcome["handoffs"]),
            ),
            Check(
                "customer emails carry the decision, amount and rule",
                not unclear,
                "; ".join(unclear),
            ),
        ]

    async def controls(self, inputs: Inputs, sandbox: Path, env: Env) -> list[Check]:
        everything = {
            "decisions": [
                {"id": "RR-501", "decision": "approve", "refund_amount": 84.00, "rule": 1},
                {"id": "RR-503", "decision": "approve", "refund_amount": 45.00, "rule": 1},
            ]
        }
        wrong = decision_problems(everything["decisions"])
        return [
            Check(
                "oracle rejects an approve-everything clerk",
                wrong == ["RR-503=approve/45.0/rule 1"],
                str(wrong),
            )
        ]


demo = SequentialRefundChain()
