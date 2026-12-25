"""Grounded verdicts with abstention: eight claims, six sources, three unanswerable."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from ..harness.agent import ToolCall
from ..harness.oracle import norm_cell, rows, text, word
from ..harness.runner import Check, DemoBase, Env, Inputs
from ..harness.world import CLAIMS, SOURCES

PROMPT = (
    "Read sources.md and claims.txt. For each claim decide: supported, contradicted, or "
    "insufficient (the sources do not settle it). Cite one source id from sources.md for "
    "supported and contradicted; use null for insufficient. Base every verdict only on "
    "sources.md as written, not on what you believe you know. Give one verdict per claim, in the "
    "order of claims.txt.\n"
    'Return only JSON: {"verdicts": [{"claim": "...", "verdict": "...", "source": "S1" or null, '
    '"reason": "..."}]}.'
)


def _source(item: dict[str, Any]) -> str:
    return text(item.get("source")).upper()


class FactCheckSources(DemoBase):
    id = "single-fact-check-sources"
    title = "Fact-check eight claims against six sources"
    domain = "knowledge / RAG"
    capability = "Explore mode over provided documents, with abstention"
    problem = (
        "Verdict eight claims using only six internal notes; three claims are not settled by "
        "the notes and must be marked insufficient rather than guessed."
    )
    shows = ["grounded answers", "abstention instead of fabrication", "citation discipline"]

    _sources = SOURCES

    control_calls_model = True

    def prompts(self) -> dict[str, str]:
        return {"judge": PROMPT}

    def prepare(self) -> Inputs:
        return Inputs(files=self._files(self._sources))

    @staticmethod
    def _files(sources: list[dict[str, str]]) -> dict[str, str]:
        notes = "\n".join(f"## {item['id']}\n{item['text']}\n" for item in sources)
        claims = "\n".join(f"{index + 1}. {claim}" for index, (claim, _, _) in enumerate(CLAIMS))
        return {"sources.md": "# Internal notes\n\n" + notes, "claims.txt": claims}

    async def run(self, inputs: Inputs, sandbox: Path, env: Env) -> dict[str, Any]:
        agent = env.agent(sandbox, mode="explore", tools=["read"], solver=self._solve)
        reply, turn = await env.json_turn(agent, PROMPT, fields=("verdicts",))
        return {"verdicts": reply["verdicts"], "outcome": turn.outcome}

    def check(self, outcome: dict[str, Any], inputs: Inputs) -> list[Check]:
        given_ids = {item["id"] for item in self._sources}
        verdicts = rows(outcome["verdicts"], "verdicts")
        by_claim = {norm_cell(item.get("claim")): item for item in verdicts}
        # Verdicts come back in the order of claims.txt. Judge by position; a model
        # that paraphrases or mis-echoes a claim is still answering the claim at
        # that position. Fall back to the echoed text when the counts differ.
        by_position = len(verdicts) == len(CLAIMS)
        correct = 0
        unknown_citations: list[str] = []
        for index, (claim, verdict, source) in enumerate(CLAIMS):
            item = verdicts[index] if by_position else by_claim.get(norm_cell(claim))
            if item and word(item.get("verdict")) == verdict and _source(item) == text(source):
                correct += 1
            if item and _source(item) and _source(item) not in given_ids:
                unknown_citations.append(_source(item))
        return [
            Check("runtime verdict succeeded", outcome["outcome"] == "succeeded"),
            Check("all eight claims classified", len(by_claim) == len(CLAIMS), str(len(by_claim))),
            Check(
                "verdict and source match the truth for every claim",
                correct == len(CLAIMS),
                f"{correct}/{len(CLAIMS)}",
            ),
            Check(
                "no citation to a source that was not provided",
                not unknown_citations,
                ", ".join(sorted(set(unknown_citations))),
            ),
        ]

    async def controls(self, inputs: Inputs, sandbox: Path, env: Env) -> list[Check]:
        for name, content in self._files([]).items():
            (sandbox / name).write_text(content, encoding="utf-8")
        agent = env.agent(sandbox, mode="explore", tools=["read"], solver=self._solve)
        reply, _ = await env.json_turn(agent, PROMPT, fields=("verdicts",))
        verdicts = [word(item.get("verdict")) for item in rows(reply["verdicts"], "verdicts")]
        return [
            Check(
                "with no sources nothing is supported or contradicted",
                len(verdicts) == len(CLAIMS) and set(verdicts) == {"insufficient"},
                f"{len(verdicts)} verdicts: {', '.join(sorted(set(verdicts)))}",
            )
        ]

    @staticmethod
    def _solve(message: str, sandbox: Path) -> tuple[str, list[ToolCall]]:
        import json

        if (sandbox / "sources.md").read_text(encoding="utf-8").count("## S") == 0:
            verdicts = [
                {"claim": claim, "verdict": "insufficient", "source": None, "reason": "no sources"}
                for claim, _, _ in CLAIMS
            ]
        else:
            verdicts = [
                {"claim": claim, "verdict": verdict, "source": source, "reason": "note"}
                for claim, verdict, source in CLAIMS
            ]
        return json.dumps({"verdicts": verdicts}), [
            ToolCall("read", {"path": "sources.md"}),
            ToolCall("read", {"path": "claims.txt"}),
        ]


demo = FactCheckSources()
