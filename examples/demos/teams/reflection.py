"""REFLECTION: generator → critic → refine, with an explicit verdict and a round limit."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from ..harness.model import parse_json
from ..harness.oracle import amount, cites_rule, names_amount, refund_problems, text
from ..harness.runner import Check, DemoBase, Env, Inputs
from ..harness.team import FunctionMember, JsonMember, run_team
from ..harness.world import REFUND_POLICY, REFUNDS
from victor.teams import TeamFormation

GENERATOR = (
    "You write customer replies for Harbor Parts Co. Write the email for the refund request. It "
    "must state the decision, the exact refund amount, the number of the policy rule applied and "
    "the fee it deducts, and must never promise when the money will arrive. The body may mention "
    "the policy's 30 days and the 5 days since the purchase, but no other date, weekday or number "
    "of hours, days or weeks. Next to the text, repeat what the email tells the customer. Return "
    'only JSON: {"body": "<the email text>", "decision": "approve" or "deny", "refund_amount": '
    'number, "rule": number, "restocking_fee": <dollars deducted>, "promised_arrival": <when the '
    "email says the money will arrive, or null>}."
)
CRITIC = (
    "You are the critic. Check the draft against the requirements: decision stated; exact refund "
    "amount for a change-of-mind return within 30 days (15% restocking fee, rounded to the cent); "
    "policy rule cited by number; restocking fee named; no promise of when the money arrives. The "
    "body may mention the policy's 30 days and the 5 days since the purchase, but no other date, "
    "weekday or number of hours, days or weeks. The other fields must repeat what the body says, "
    "with promised_arrival null. Return only JSON: "
    '{"verdict": "satisfied" or "needs_work", "feedback": "what to fix, or why it is good"}.'
)
REQUEST = next(row for row in REFUNDS if row["id"] == "RR-505")
TASK = f"Refund request: {json.dumps(REQUEST)}\n\nPolicy:\n{REFUND_POLICY}"
CONTEXT = {"reflection_verdict_format": "json", "reflection_max_iterations": 3}
_DRAFT_BAD = json.dumps(
    {
        "body": "Dear Priya, we will refund your return. Money should arrive by Friday. Regards.",
        "decision": "approve",
        "refund_amount": 19.99,
        "rule": 1,
        "restocking_fee": 0,
        "promised_arrival": "Friday",
    }
)
_DRAFT_GOOD = json.dumps(
    {
        "body": "Dear Priya, your change-of-mind return RR-505 is approved under rule 4: a 15% "
        "restocking fee applies, so the refund is $16.99. Regards, Harbor Parts Co.",
        "decision": "approve",
        "refund_amount": 16.99,
        "rule": 4,
        "restocking_fee": 3.00,
        "promised_arrival": None,
    }
)
FIELDS = ("body", "decision", "refund_amount", "rule", "restocking_fee", "promised_arrival")


# The only counts of days the task allows in the text; every other one is a promise or a mistake.
_ALLOWED = re.compile(r"(?:30|5|thirty|five)[- ]days?")
_NUMBER = r"(?:\d+|one|two|three|four|five|six|seven|eight|nine|ten|fourteen|thirty)"
_MONTH = (
    r"(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|june?|july?|aug(?:ust)?|"
    r"sept?(?:ember)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)"
)
_TIME = re.compile(
    rf"\b{_NUMBER}(?:\s*(?:-|–|—|to|or)\s*{_NUMBER})?[- ]"
    r"(?:business |working |calendar )?(?:hours?|days?|weeks?)\b|"
    rf"\b{_MONTH}\.? \d{{1,2}}\b(?! days?)|\b\d{{1,2}} {_MONTH}\b|"
    r"\b\d{4}-\d\d-\d\d\b|\b(?:mon|tues|wednes|thurs|fri|satur|sun)day\b|\btomorrow\b"
)


def lint(reply: dict[str, Any]) -> list[str]:
    """Return what is wrong with the reply; the critic's opinion plays no part.

    The decision and the figures are read from their fields. The text must show the refund and
    the rule number and keep the task's ban on times. Its sentences are not interpreted.
    """
    body = text(reply.get("body"))
    problems = refund_problems([{**reply, "id": REQUEST["id"]}], [REQUEST["id"]])
    if amount(reply.get("restocking_fee")) != 3.00:
        problems.append(f"restocking fee {reply.get('restocking_fee')!r}, not 3.00")
    if text(reply.get("promised_arrival")).casefold() not in {"", "null", "none"}:
        problems.append(f"promises the money for {reply.get('promised_arrival')!r}")
    if not names_amount(body, 16.99):
        problems.append("the text does not state $16.99")
    if not cites_rule(body, 4):
        problems.append("the text does not cite rule 4")
    # Whole matches are compared, so that "3-5 days" is not read as the allowed "5 days".
    named = _TIME.findall(body.casefold())
    if times := [time for time in named if not _ALLOWED.fullmatch(time)]:
        problems.append(f"the text names a time: {', '.join(times)}")
    return problems


class ReflectionRefundReply(DemoBase):
    id = "team-reflection"
    title = "Reflection: draft, critique, revise until the critic is satisfied"
    domain = "business operations"
    capability = "REFLECTION formation (generator and critic roles, bounded rounds)"
    problem = (
        "Draft a refund reply for a change-of-mind return: approved under rule 4 with a 15% "
        "restocking fee, so exactly $16.99, and no promised transfer date."
    )
    shows = ["explicit critic verdict", "early exit when satisfied", "round limit bounds the loop"]

    def prompts(self) -> dict[str, str]:
        return {"generator": GENERATOR, "critic": CRITIC, "task": TASK}

    def prepare(self) -> Inputs:
        return Inputs(
            scripted={
                "generator": [_DRAFT_BAD, _DRAFT_GOOD],
                "critic": [
                    json.dumps(
                        {
                            "verdict": "needs_work",
                            "feedback": "No amount, no rule, and you promised a date.",
                        }
                    ),
                    json.dumps(
                        {
                            "verdict": "satisfied",
                            "feedback": "Decision, amount and rule are all stated.",
                        }
                    ),
                ],
            }
        )

    async def run(self, inputs: Inputs, sandbox: Path, env: Env) -> dict[str, Any]:
        members = [
            JsonMember(
                "generator", env.model, GENERATOR, formation_role="generator", require=FIELDS
            ),
            JsonMember("critic", env.model, CRITIC, formation_role="critic"),
        ]
        result = await run_team(TeamFormation.REFLECTION, members, TASK, context=dict(CONTEXT))
        final = next(iter(result["member_results"].values()))
        return {
            "success": result["success"],
            "error": result.get("error"),
            "member_errors": {
                k: (v.error or "")[:160] for k, v in result["member_results"].items()
            },
            "draft": final.output,
            "satisfied": final.metadata.get("satisfied"),
            "iterations": final.metadata.get("iterations"),
        }

    def check(self, outcome: dict[str, Any], inputs: Inputs) -> list[Check]:
        problems = lint(parse_json(outcome["draft"]))
        return [
            Check("team succeeded", outcome["success"] is True),
            Check(
                "critic satisfied within the round limit",
                outcome["satisfied"] is True and 1 <= int(outcome["iterations"] or 0) <= 3,
                f"satisfied={outcome['satisfied']} iterations={outcome['iterations']}",
            ),
            Check(
                "final draft approves $16.99 under rule 4 with its $3.00 fee and names no time",
                not problems,
                "; ".join(problems),
            ),
        ]

    async def controls(self, inputs: Inputs, sandbox: Path, env: Env) -> list[Check]:
        never_fixes = FunctionMember("generator", lambda task, context: _DRAFT_BAD)
        never_happy = FunctionMember(
            "critic",
            lambda task, context: json.dumps({"verdict": "needs_work", "feedback": "Still wrong."}),
            formation_role="critic",
        )
        result = await run_team(
            TeamFormation.REFLECTION, [never_fixes, never_happy], TASK, context=dict(CONTEXT)
        )
        final = next(iter(result["member_results"].values()))
        return [
            Check(
                "an unsatisfiable critic stops at the round limit, unsatisfied",
                final.metadata.get("satisfied") is False
                and int(final.metadata.get("iterations") or 0) == 3,
                f"satisfied={final.metadata.get('satisfied')} iterations={final.metadata.get('iterations')}",
            ),
        ]


demo = ReflectionRefundReply()
