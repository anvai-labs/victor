"""REFLECTION: generator → critic → refine, with an explicit verdict and a round limit."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from ..harness.runner import Check, DemoBase, Env, Inputs
from ..harness.team import FunctionMember, JsonMember, LiveMember, run_team
from ..harness.world import REFUND_POLICY, REFUNDS
from victor.teams import TeamFormation

GENERATOR = (
    "You write customer replies for Harbor Parts Co. Write the email for the refund request. It "
    "must state the decision, the exact refund amount, the policy rule applied, and must never "
    "promise a date for the money to arrive. Return only the email text."
)
CRITIC = (
    "You are the critic. Check the draft against the requirements: decision stated; exact refund "
    "amount for a change-of-mind return within 30 days (15% restocking fee, rounded to the cent); "
    "policy rule cited; no promised transfer date. Return only JSON: "
    '{"verdict": "satisfied" or "needs_work", "feedback": "what to fix, or why it is good"}.'
)
REQUEST = next(row for row in REFUNDS if row["id"] == "RR-505")
TASK = f"Refund request: {json.dumps(REQUEST)}\n\nPolicy:\n{REFUND_POLICY}"
CONTEXT = {"reflection_verdict_format": "json", "reflection_max_iterations": 3}
_DRAFT_BAD = "Dear Priya, we will refund your return. Money should arrive by Friday. Regards."
_DRAFT_GOOD = (
    "Dear Priya, your change-of-mind return RR-505 is approved under rule 4: a 15% "
    "restocking fee applies, so the refund is $16.99. Regards, Harbor Parts Co."
)


def lint(draft: str) -> list[str]:
    low = draft.casefold()
    problems = []
    if "16.99" not in low:
        problems.append("missing exact amount 16.99")
    if not ("15%" in low or "restocking" in low):
        problems.append("restocking fee not cited")
    if any(
        phrase in low
        for phrase in ("by friday", "tomorrow", "within 24 hours", "within 3 days", "next week")
    ):
        problems.append("promises a transfer date")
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
            LiveMember("generator", env.model, GENERATOR, formation_role="generator"),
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
        problems = lint(str(outcome["draft"]))
        return [
            Check("team succeeded", outcome["success"] is True),
            Check(
                "critic satisfied within the round limit",
                outcome["satisfied"] is True and 1 <= int(outcome["iterations"] or 0) <= 3,
                f"satisfied={outcome['satisfied']} iterations={outcome['iterations']}",
            ),
            Check(
                "final draft states $16.99, cites the fee and promises no date",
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
