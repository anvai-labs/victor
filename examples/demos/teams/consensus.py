"""CONSENSUS: three reviewers vote on expense violations until enough agree; a split committee does not."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any

from ..harness.oracle import identifiers
from ..harness.runner import Check, DemoBase, Env, Inputs
from ..harness.team import FunctionMember, JsonMember, run_team
from ..harness.world import EXPENSE_POLICY, EXPENSES, EXPENSE_VIOLATIONS
from victor.teams import TeamFormation

REVIEWER = (
    "You are an expense auditor. Find every claim that violates the policy.\n"
    + EXPENSE_POLICY
    + '\nReturn only JSON: {"violations": [claim ids in ascending order]}. Use exactly this '
    "format every round so votes can be compared. In later rounds you see the other reviewers' "
    "answers: change yours only if the evidence shows they are right."
)
TASK = "Audit these expense claims:\n" + json.dumps(EXPENSES)
TRUTH = sorted(EXPENSE_VIOLATIONS)
CONTEXT = {"consensus_agreement_threshold": 0.66, "consensus_max_rounds": 3}


def _key(reply: dict[str, Any]) -> dict[str, Any]:
    return {"consensus_key": json.dumps(identifiers(reply.get("violations")))}


class ConsensusCommittee(DemoBase):
    id = "team-consensus"
    title = "Consensus committee: three auditors, one violation list"
    domain = "business operations"
    capability = "CONSENSUS formation (rounds with feedback, explicit agreement threshold)"
    problem = (
        "Three auditors independently list the expense claims that break policy. Agreement needs "
        "two of three; later rounds show the other votes."
    )
    shows = ["explicit consensus keys", "bounded rounds", "a split committee reports no consensus"]

    def prompts(self) -> dict[str, str]:
        return {"reviewer": REVIEWER, "task": TASK}

    def prepare(self) -> Inputs:
        return Inputs(
            scripted={
                "reviewer_1": json.dumps({"violations": TRUTH}),
                "reviewer_2": json.dumps({"violations": sorted(set(TRUTH) - {"EC-06"})}),
                "reviewer_3": json.dumps({"violations": TRUTH}),
            }
        )

    async def run(self, inputs: Inputs, sandbox: Path, env: Env) -> dict[str, Any]:
        members = [
            JsonMember(f"reviewer_{index}", env.model, REVIEWER, lift=_key) for index in (1, 2, 3)
        ]
        result = await run_team(TeamFormation.CONSENSUS, members, TASK, context=dict(CONTEXT))
        results = result["member_results"]
        return {
            "success": result["success"],
            "achieved": [
                bool(value.metadata.get("consensus_achieved")) for value in results.values()
            ],
            "rounds": sorted(
                {int(value.metadata.get("consensus_rounds") or 0) for value in results.values()}
            ),
            "keys": sorted(value.metadata.get("consensus_key", "") for value in results.values()),
        }

    def check(self, outcome: dict[str, Any], inputs: Inputs) -> list[Check]:
        # The list most members voted for. One right member who is outvoted is not agreement.
        ranked = Counter(outcome["keys"]).most_common(1)
        agreed, votes = ranked[0] if ranked else ("", 0)
        return [
            Check("team succeeded", outcome["success"] is True),
            Check(
                "consensus reached within three rounds",
                all(outcome["achieved"]) and len(outcome["rounds"]) == 1,
                f"achieved={outcome['achieved']} rounds={outcome['rounds']}",
            ),
            Check(
                "the agreed list is exactly the four violating claims",
                agreed == json.dumps(TRUTH) and votes >= 2,
                f"{votes} vote(s) for {agreed}; all: {outcome['keys']}",
            ),
        ]

    async def controls(self, inputs: Inputs, sandbox: Path, env: Env) -> list[Check]:
        faction_a = json.dumps(TRUTH)
        faction_b = json.dumps(["EC-02", "EC-04"])
        members = [
            FunctionMember(
                f"voter_{index}",
                lambda task, context, reply=reply: {
                    "output": reply,
                    "metadata": _key({"violations": json.loads(reply)}),
                },
            )
            for index, reply in enumerate((faction_a, faction_a, faction_b, faction_b), start=1)
        ]
        result = await run_team(TeamFormation.CONSENSUS, members, TASK, context=dict(CONTEXT))
        achieved = [
            bool(value.metadata.get("consensus_achieved"))
            for value in result["member_results"].values()
        ]
        return [
            Check("a 2-2 committee never reports consensus", not any(achieved), str(achieved)),
            Check(
                "it stops at the round limit instead of picking a winner",
                all(
                    int(value.metadata.get("consensus_rounds") or 0) == 3
                    for value in result["member_results"].values()
                ),
            ),
        ]


demo = ConsensusCommittee()
