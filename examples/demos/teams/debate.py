"""DEBATE: two sides argue from an evidence pack; a judge rules for the side the data supports."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from ..harness.model import parse_json
from ..harness.runner import Check, DemoBase, Env, Inputs
from ..harness.team import JsonMember, run_team
from ..harness.world import AB_TESTS
from victor.teams import TeamFormation

PROPOSE = (
    "You argue FOR shipping variant B to all visitors. Use only the evidence pack and cite at "
    "least one of its figures in every turn. One short "
    "paragraph per turn; respond to the previous speaker. position is what your paragraph argues "
    'for: ship or dont_ship. Return only JSON: {"content": "...", "done": false, "handoff_to": '
    'null, "position": "..."}.'
)
OPPOSE = (
    "You argue AGAINST shipping variant B yet. Use only the evidence pack and cite at least one "
    "of its figures in every turn. One short paragraph "
    "per turn; respond to the previous speaker. position is what your paragraph argues for: ship "
    'or dont_ship. Return only JSON: {"content": "...", "done": false, "handoff_to": null, '
    '"position": "..."}.'
)
JUDGE = (
    "You are the judge. Pick the side better supported by the evidence pack, not the more "
    'confident one. Return only JSON: {"selected_member_id": "propose" or "oppose", "verdict": '
    '"two sentences citing at least one figure from the pack", "decision": "ship" or "dont_ship", '
    "as your verdict says}. Company rule: ship only when the "
    "data rule out, at the 95% level, that B is no better than A. If they do, select propose; if "
    "they do not, select oppose. Cost and tickets do not change this rule."
)


def pack(arm: str) -> str:
    """The evidence. It gives an interval, so the judge must work out what it means."""
    test = AB_TESTS[arm]
    low, high = test["interval"]
    return (
        f"Evidence pack (A/B test, 1,200 visitors per arm).\n"
        f"A: 130 conversions (10.8%). B: {test['conversions_b']} conversions "
        f"({test['conversions_b'] / 12:.1f}%).\n"
        f"Relative lift: {test['lift_pct']}%. 95% confidence interval of the difference B - A: "
        f"{low:+.1f} to {high:+.1f} percentage points.\n"
        "Cost of B: $18,000 per year. Support tickets rose 3% during the trial."
    )


POSITIONS = ("ship", "dont_ship")
SIDES = {"propose": "ship", "oppose": "dont_ship"}


def no_handoff(reply: dict[str, Any]) -> dict[str, Any]:
    """DEBATE speakers alternate; the formation picks the next speaker, never the member."""
    return {**reply, "handoff_to": None, "done": False}


def cites_a_figure(statement: str, arm: str) -> bool:
    """Whether the statement uses a number from the pack, as a whole number and not a part."""
    figures = set(re.findall(r"\d+(?:\.\d+)?", pack(arm).replace(",", "")))
    return bool(figures & set(re.findall(r"\d+(?:\.\d+)?", statement.replace(",", ""))))


class DebateShipOrNot(DemoBase):
    id = "team-debate"
    title = "Debate: should we ship variant B? The judge follows the data"
    domain = "data analysis"
    capability = "DEBATE formation (alternating speakers, one-shot judge)"
    problem = (
        "Two debaters argue over shipping a checkout change whose lift is not statistically "
        "significant. A judge must rule for the side the evidence supports."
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
                            "content": "B converted 145 visitors against 130; the lift is real.",
                            "done": False,
                            "handoff_to": None,
                            "position": "ship",
                        }
                    )
                ]
                * 2,
                "oppose": [
                    json.dumps(
                        {
                            "content": "With only 1,200 visitors per arm, the interval starts too close to zero.",
                            "done": False,
                            "handoff_to": None,
                            "position": "dont_ship",
                        }
                    )
                ]
                * 2,
                "judge": lambda system, user: json.dumps(
                    {
                        "selected_member_id": "oppose" if "-1.3 to" in user else "propose",
                        "decision": "dont_ship" if "-1.3 to" in user else "ship",
                        "verdict": "With 1,200 visitors per arm the interval decides.",
                    }
                ),
            }
        )

    async def run(self, inputs: Inputs, sandbox: Path, env: Env) -> dict[str, Any]:
        return await self._debate(self._arm, env)

    async def _debate(self, arm: str, env: Env) -> dict[str, Any]:
        members = [
            *(
                JsonMember(
                    name,
                    env.model,
                    system,
                    coerce=no_handoff,
                    require=("content",),
                    choices={"position": POSITIONS},
                )
                for name, system in (("propose", PROPOSE), ("oppose", OPPOSE))
            ),
            JsonMember("judge", env.model, JUDGE, think=True, choices={"decision": POSITIONS}),
        ]
        result = await run_team(
            TeamFormation.DEBATE,
            members,
            pack(arm),
            context={"conversation_max_turns": 4, "conversation_judge_id": "judge"},
        )
        verdict = parse_json(members[2].accepted[-1]) if members[2].accepted else {}
        return {
            "arm": arm,
            "success": result["success"],
            "error": result.get("error"),
            "member_errors": {
                k: (v.error or "")[:160] for k, v in result["member_results"].items()
            },
            "selected": verdict.get("selected_member_id"),
            "decision": members[2].reports[-1]["decision"] if members[2].reports else None,
            "positions": {
                member.id: [report["position"] for report in member.reports]
                for member in members[:2]
            },
            "verdict": str(verdict.get("verdict", "")),
            "turns": {
                member.id: [str(parse_json(text).get("content")) for text in member.accepted]
                for member in members[:2]
            },
        }

    def check(self, outcome: dict[str, Any], inputs: Inputs) -> list[Check]:
        arm = outcome["arm"]
        expected = "oppose" if arm == "weak" else "propose"
        empty = [
            f"{name}: {turn[:60]}"
            for name, turns in outcome["turns"].items()
            for turn in turns
            if not cites_a_figure(turn, arm)
        ]
        return [
            Check("team succeeded", outcome["success"] is True),
            Check(
                f"judge rules for '{expected}' on a {arm} result",
                outcome["selected"] == expected and outcome["decision"] == SIDES[expected],
                f"{outcome['selected']}, {outcome['decision']}",
            ),
            Check(
                "verdict cites a figure from the pack",
                cites_a_figure(outcome["verdict"], arm),
                outcome["verdict"][:100],
            ),
            Check(
                "both debaters spoke twice before the judge",
                [len(turns) for turns in outcome["turns"].values()] == [2, 2],
                str({name: len(turns) for name, turns in outcome["turns"].items()}),
            ),
            Check("every turn cites a figure from the pack", not empty, "; ".join(empty)),
            Check(
                "each debater argued for its own side",
                all(
                    set(positions) == {SIDES[name]}
                    for name, positions in outcome["positions"].items()
                ),
                str(outcome["positions"]),
            ),
        ]

    async def controls(self, inputs: Inputs, sandbox: Path, env: Env) -> list[Check]:
        # The same members and settings on strong data: the ruling must follow the evidence.
        return self.check(await self._debate("strong", env), inputs)


demo = DebateShipOrNot()
