"""ENSEMBLE (vote mode on PARALLEL): three extractors vote; one wrong voter is outvoted, a tie is not decided."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from ..harness.model import ContractError, parse_json
from ..harness.oracle import amount
from ..harness.runner import Check, DemoBase, Env, Inputs
from ..harness.team import FunctionMember, JsonMember, run_team
from ..harness.world import INVOICE_TEXTS
from victor.teams import TeamFormation

EXTRACT = (
    "You extract invoice totals. Read the invoice and return only JSON: "
    '{"vote_key": "<total as a plain decimal number, e.g. 1234.56>", '
    '"answer": "<the same total with a currency symbol>"}.'
)
TASK = (
    INVOICE_TEXTS[2] + "\n\nWhat is the total amount due?"
)  # INV-2212: 2570.94 (digits easily transposed)
RIGHT = {"vote_key": "2570.94", "answer": "$2,570.94"}


def plain_key(reply: dict[str, Any]) -> dict[str, Any]:
    """Votes are compared as text, so "2,570.94" and "2570.94" must become one key."""
    value = amount(reply.get("vote_key"))
    return reply if value is None else {**reply, "vote_key": f"{value:.2f}"}


def voter(member_id: str, reply: dict[str, Any]) -> FunctionMember:
    return FunctionMember(member_id, lambda task, context: json.dumps(reply))


class EnsembleVote(DemoBase):
    id = "team-ensemble-vote"
    title = "Ensemble vote: three extractors, one transposed total"
    domain = "business operations"
    capability = "PARALLEL with ensemble_mode=vote (strict majority, no arbitrary winner)"
    problem = (
        "Three members read the same invoice and vote on its total. One misreads 2,570.94 as "
        "2,507.94. A strict majority must carry the right answer."
    )
    shows = ["independent proposals", "equality voting", "ties are reported, not broken"]

    def prompts(self) -> dict[str, str]:
        return {"extractor": EXTRACT, "task": TASK}

    def prepare(self) -> Inputs:
        return Inputs(scripted={"extractor_a": json.dumps(RIGHT), "extractor_b": json.dumps(RIGHT)})

    async def run(self, inputs: Inputs, sandbox: Path, env: Env) -> dict[str, Any]:
        members = [
            *(
                JsonMember(
                    name, env.model, EXTRACT, require=("vote_key", "answer"), coerce=plain_key
                )
                for name in ("extractor_a", "extractor_b")
            ),
            voter("extractor_c", {"vote_key": "2507.94", "answer": "$2,507.94"}),
        ]
        result = await run_team(
            TeamFormation.PARALLEL, members, TASK, context={"ensemble_mode": "vote"}
        )
        results = result["member_results"]
        votes, answers = {}, {}
        for key, value in results.items():
            try:
                proposal = parse_json(value.output)
                votes[key] = str(proposal.get("vote_key"))
                answers[key] = amount(proposal.get("answer"))
            except ContractError:
                votes[key] = f"invalid proposal: {value.error or value.output[:60]}"
        return {
            "success": result["success"],
            "ok": [bool(value.metadata.get("ensemble_success")) for value in results.values()],
            "decision": str(next(iter(results.values())).metadata.get("ensemble_decision") or ""),
            "error": str(next(iter(results.values())).metadata.get("ensemble_error") or ""),
            "votes": votes,
            "answers": answers,
        }

    def check(self, outcome: dict[str, Any], inputs: Inputs) -> list[Check]:
        return [
            Check("team succeeded", outcome["success"] is True),
            Check(
                "every member sees the ensemble as successful",
                all(outcome["ok"]) and len(outcome["ok"]) == 3,
                str(outcome["ok"]),
            ),
            Check(
                "majority decision is $2,570.94",
                amount(outcome["decision"]) == 2570.94,
                outcome["decision"] or outcome["error"],
            ),
            Check(
                "every member answers what it votes for",
                all(
                    value == amount(outcome["votes"][key])
                    for key, value in outcome["answers"].items()
                ),
                f"votes {outcome['votes']}, answers {outcome['answers']}",
            ),
            Check(
                "the transposed vote is the minority",
                list(outcome["votes"].values()).count("2507.94") == 1,
                str(outcome["votes"]),
            ),
        ]

    async def controls(self, inputs: Inputs, sandbox: Path, env: Env) -> list[Check]:
        members = [
            voter("extractor_a", {"vote_key": "2507.94", "answer": "$2,507.94"}),
            voter("extractor_b", {"vote_key": "2507.94", "answer": "$2,507.94"}),
            voter("extractor_c", {"vote_key": "2570.94", "answer": "$2,570.94"}),
            voter("extractor_d", {"vote_key": "2570.94", "answer": "$2,570.94"}),
        ]
        result = await run_team(
            TeamFormation.PARALLEL, members, TASK, context={"ensemble_mode": "vote"}
        )
        latest = next(iter(result["member_results"].values()))
        return [
            Check(
                "two wrong votes against two right votes: no decision",
                latest.metadata.get("ensemble_success") is False
                and "strict majority" in str(latest.metadata.get("ensemble_error")),
                str(latest.metadata.get("ensemble_decision")),
            ),
        ]


demo = EnsembleVote()
