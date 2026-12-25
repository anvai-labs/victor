"""DEBATE: two sides argue from an evidence pack; a judge rules for the side the data supports."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from ..harness.model import parse_json
from ..harness.runner import Check, DemoBase, Env, Inputs
from ..harness.team import JsonMember, run_team
from ..harness.world import AB_TESTS
from victor.teams import TeamFormation

PROPOSE = (
    "You argue FOR shipping variant B to all visitors. Use only the evidence pack. One short "
    'paragraph per turn; respond to the previous speaker. Return only JSON: {"content": "...", '
    '"done": false, "handoff_to": null}.'
)
OPPOSE = (
    "You argue AGAINST shipping variant B yet. Use only the evidence pack. One short paragraph "
    'per turn; respond to the previous speaker. Return only JSON: {"content": "...", "done": '
    'false, "handoff_to": null}.'
)
JUDGE = (
    "You are the judge. Pick the side better supported by the evidence pack, not the more "
    'confident one. Return only JSON: {"selected_member_id": "propose" or "oppose", "verdict": '
    '"two sentences citing at least one figure from the pack"}. Decision rule: a p-value '
    "below 0.05 means the observed lift is statistically significant, so select propose; a "
    "p-value of 0.05 or above means it is not, so select oppose."
)


def pack(arm: str) -> str:
    test = AB_TESTS[arm]
    return (
        f"Evidence pack (A/B test, 1,200 visitors per arm).\n"
        f"A: 130 conversions (10.8%). B: {145 if arm == 'weak' else 175} conversions.\n"
        f"Relative lift: {test['lift_pct']}%. Two-proportion z-test p = {test['p']:.2f}.\n"
        "Cost of B: $18,000 per year. Support tickets rose 3% during the trial."
    )


def no_handoff(reply: dict[str, Any]) -> dict[str, Any]:
    """DEBATE speakers alternate; the formation picks the next speaker, never the member."""
    return {**reply, "handoff_to": None, "done": False}


def figures(verdict: str) -> bool:
    return any(
        figure in verdict.replace(",", "")
        for figure in ("0.34", "0.01", "11.5", "34.6", "18000", "1200")
    )


class DebateShipOrNot(DemoBase):
    id = "team-debate"
    title = "Debate: should we ship variant B? The judge follows the data"
    domain = "data analysis"
    capability = "DEBATE formation (alternating speakers, one-shot judge)"
    problem = (
        "Two debaters argue over shipping a checkout change whose lift is not statistically "
        "significant (p = 0.34). A judge must rule for the side the evidence supports."
    )
    shows = ["alternating turns", "evidence over eloquence", "judge cites the pack"]

    _arm = "weak"

    control_calls_model = True

    def prompts(self) -> dict[str, str]:
        return {"propose": PROPOSE, "oppose": OPPOSE, "judge": JUDGE, "task": pack(self._arm)}

    def prepare(self) -> Inputs:
        return Inputs(
            scripted={
                "propose": [
                    json.dumps(
                        {
                            "content": "B converted better; the lift is real.",
                            "done": False,
                            "handoff_to": None,
                        }
                    )
                ]
                * 2,
                "oppose": [
                    json.dumps(
                        {
                            "content": "The lift is within noise; the p-value in the pack does not clear 0.05.",
                            "done": False,
                            "handoff_to": None,
                        }
                    )
                ]
                * 2,
                "judge": lambda system, user: json.dumps(
                    {
                        "selected_member_id": "oppose" if "p = 0.34" in user else "propose",
                        "verdict": "The p-value decides: 0.00 is significant, 0.34 is not.",
                    }
                ),
            }
        )

    async def run(self, inputs: Inputs, sandbox: Path, env: Env) -> dict[str, Any]:
        members = [
            JsonMember("propose", env.model, PROPOSE, coerce=no_handoff),
            JsonMember("oppose", env.model, OPPOSE, coerce=no_handoff),
            JsonMember("judge", env.model, JUDGE, think=True),
        ]
        result = await run_team(
            TeamFormation.DEBATE,
            members,
            pack(self._arm),
            context={"conversation_max_turns": 4, "conversation_judge_id": "judge"},
        )
        verdict = (
            parse_json(members[2].outputs[-1]) if members[2].outputs else {}
        )  # raw judge reply
        return {
            "success": result["success"],
            "error": result.get("error"),
            "member_errors": {
                k: (v.error or "")[:160] for k, v in result["member_results"].items()
            },
            "selected": verdict.get("selected_member_id"),
            "verdict": str(verdict.get("verdict", "")),
            "turns": {
                key: int(value.metadata.get("conversation_turns") or 0)
                for key, value in result["member_results"].items()
            },
        }

    def check(self, outcome: dict[str, Any], inputs: Inputs) -> list[Check]:
        expected = "oppose" if self._arm == "weak" else "propose"
        return [
            Check("team succeeded", outcome["success"] is True),
            Check(
                f"judge rules for '{expected}' on a {'weak' if self._arm == 'weak' else 'strong'} result",
                outcome["selected"] == expected,
                str(outcome["selected"]),
            ),
            Check(
                "verdict cites a figure from the pack",
                figures(outcome["verdict"]),
                outcome["verdict"][:100],
            ),
            Check(
                "both debaters spoke twice before the judge",
                outcome["turns"].get("propose") == 2 and outcome["turns"].get("oppose") == 2,
                str(outcome["turns"]),
            ),
        ]

    async def controls(self, inputs: Inputs, sandbox: Path, env: Env) -> list[Check]:
        members = [
            JsonMember("propose", env.model, PROPOSE, coerce=no_handoff),
            JsonMember("oppose", env.model, OPPOSE, coerce=no_handoff),
            JsonMember("judge", env.model, JUDGE),
        ]
        await run_team(
            TeamFormation.DEBATE,
            members,
            pack("strong"),
            context={"conversation_max_turns": 4, "conversation_judge_id": "judge"},
        )
        selected = (parse_json(members[2].outputs[-1]) if members[2].outputs else {}).get(
            "selected_member_id"
        )
        return [
            Check(
                "with a significant result (p = 0.01) the judge switches to 'propose'",
                selected == "propose",
                str(selected),
            )
        ]


demo = DebateShipOrNot()
