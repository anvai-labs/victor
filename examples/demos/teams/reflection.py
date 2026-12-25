"""REFLECTION: generator → critic → refine, with an explicit verdict and a round limit."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from ..harness.oracle import GRANTS, REFUSES, affirms, cites_rule
from ..harness.runner import Check, DemoBase, Env, Inputs
from ..harness.team import FunctionMember, JsonMember, LiveMember, run_team
from ..harness.world import REFUND_POLICY, REFUNDS
from victor.teams import TeamFormation

GENERATOR = (
    "You write customer replies for Harbor Parts Co. Write the email for the refund request. It "
    "must state the decision, the exact refund amount, the number of the policy rule applied and "
    "the fee it deducts, and must never promise when the money will arrive, neither as a date nor "
    "as a number of days. Return only the email text."
)
CRITIC = (
    "You are the critic. Check the draft against the requirements: decision stated; exact refund "
    "amount for a change-of-mind return within 30 days (15% restocking fee, rounded to the cent); "
    "policy rule cited by number; restocking fee named; no promise of when the money arrives, "
    "neither a date nor a number of days. Return only JSON: "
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


_COUNT = r"(?:\d+|an?|one|two|three|four|five|six|seven|ten|a few|a couple of|several)"
_WHEN = re.compile(
    rf"\b(?:within|in|after|takes?|take up to|up to|allow)\s+(?:the next\s+|about\s+)?{_COUNT}"
    rf"(?:\s*(?:-|–|to|or)\s*{_COUNT})?\s+(?:business |working |calendar )?"
    r"(?:hours?|days?|weeks?)\b(?!\s+(?:of|after|since|from|ago))|"
    r"\b(?:by|on|before|this|next)\s+(?:\w+\s+)?(?:mon|tues|wednes|thurs|fri|satur|sun)day\b|"
    r"\b(?:tomorrow|today|tonight|next week|this week|end of the week|next month)\b|"
    r"\b(?:by|on|before)\s+(?:\d{4}-\d\d|(?:january|february|march|april|may|june|july|august|"
    r"september|october|november|december)\s+\d|\d{1,2}(?:st|nd|rd|th)?\s+(?:january|february|"
    r"march|april|may|june|july|august|september|october|november|december))"
)
_ARRIVAL = re.compile(
    r"\b(?:arrive|receive|reach|refunded|process|issue|credit|transfer|paid|pay|sent|send|post|"
    r"appear|see|show|deposit|land|expect|complete|(?:will|'ll) (?:\w+ )?(?:refund|be)|have)"
)


def promises_a_time(draft: str) -> bool:
    """Whether the draft says when the money comes.

    "A return within 30 days" states the policy, so a time counts only near a word about the
    money's arrival: up to eight words before it or five after.
    """
    low = draft.casefold().replace("’", "'")
    for sentence in re.split(r"[.!?;](?=\s|$)|\n+", low):
        for match in _WHEN.finditer(sentence):
            before = " ".join(sentence[: match.start()].split()[-8:])
            after = " ".join(sentence[match.end() :].split()[:5])
            if _ARRIVAL.search(before) or _ARRIVAL.search(after):
                return True
    return False


def lint(draft: str) -> list[str]:
    """Return what the reply lacks or must not say; the critic's opinion plays no part."""
    problems = []
    if not affirms(draft, GRANTS) or affirms(draft, REFUSES):
        problems.append("does not clearly approve the refund")
    if not affirms(draft, r"\b16\.99\b"):
        problems.append("missing exact amount 16.99")
    if not cites_rule(draft, 4):
        problems.append("rule 4 not cited")
    if not affirms(draft, r"\b15 ?(?:%|percent)|restocking"):
        problems.append("restocking fee not named")
    if promises_a_time(draft):
        problems.append("promises when the money arrives")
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
                "final draft approves $16.99, cites rule 4 and its fee, and promises no date",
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
