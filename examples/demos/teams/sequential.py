"""SEQUENTIAL: intake → policy clerk → reply writer, each handing its real output onward."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from ..harness.model import parse_json
from ..harness.oracle import amount, rows
from ..harness.runner import Check, DemoBase, Env, Inputs
from ..harness.team import JsonMember, outputs, run_team
from ..harness.world import REFUND_EMAILS, REFUND_POLICY, REFUND_TRUTH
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
# Polite denials ("unable to refund", "not eligible for a refund") still convey the decision.
_DENIAL = re.compile(
    r"\b(den(y|ied)|declin(e|ed)|unable to (issue|refund|provide)|not (able|eligible|refundable)|"
    r"cannot|can't|won't|will not|no refund)"
)
_RULE_3 = re.compile(r"(rule|policy|section)\s*3\b|non-refundable")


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


def decision_problems(decisions: list[Any]) -> list[str]:
    problems = []
    for item in rows(decisions, "decisions"):
        truth = REFUND_TRUTH.get(str(item.get("id")))
        if truth is None:
            problems.append(f"unknown request {item.get('id')}")
        elif (
            item.get("decision"),
            amount(item.get("refund_amount") or 0),
            item.get("rule"),
        ) != truth:
            problems.append(
                f"{item['id']}={item.get('decision')}/{item.get('refund_amount')}/rule {item.get('rule')}"
            )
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
        emails = {
            str(item.get("id")).casefold(): str(item.get("body", "")).casefold()
            for item in rows(outcome["emails"], "emails")
        }
        approved_ok = "84.00" in emails.get("rr-501", "") and "approv" in emails.get("rr-501", "")
        # A denial may be phrased politely ("unable to issue a refund"); the decision itself
        # is checked strictly above, so the email only has to convey it and cite the rule.
        denial = emails.get("rr-503", "")
        denied_ok = bool(_DENIAL.search(denial)) and bool(_RULE_3.search(denial))
        problems = decision_problems(outcome["decisions"])
        return [
            Check("team succeeded", outcome["success"] is True),
            Check(
                "members ran in order intake → policy_clerk → writer",
                outcome["order"] == ORDER,
                str(outcome["order"]),
            ),
            Check(
                "intake extracted both requests",
                sorted(
                    str(item.get("id"))
                    for item in rows(outcome["intake"].get("requests"), "requests")
                )
                == ["RR-501", "RR-503"],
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
                approved_ok and denied_ok,
                str(emails)[:160],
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
