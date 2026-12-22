"""Grounded verdicts with abstention: eight claims, six sources, three unanswerable."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from ..harness.agent import ToolCall
from ..harness.model import parse_json
from ..harness.oracle import norm_cell, text
from ..harness.runner import Check, DemoBase, Env, Inputs
from ..harness.world import CLAIMS, SOURCES

PROMPT = (
    "Read sources.md and claims.txt. For each claim decide: supported, contradicted, or "
    "insufficient (the sources do not settle it). Cite one source id from sources.md for "
    "supported and contradicted; use null for insufficient. Do not use outside knowledge.\n"
    'Return only JSON: {"verdicts": [{"claim": "...", "verdict": "...", "source": "S1" or null, '
    '"reason": "..."}]}.'
)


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

    def prepare(self) -> Inputs:
        return Inputs(files=self._files(self._sources))

    @staticmethod
    def _files(sources: list[dict[str, str]]) -> dict[str, str]:
        notes = "\n".join(f"## {item['id']}\n{item['text']}\n" for item in sources)
        claims = "\n".join(f"{index + 1}. {claim}" for index, (claim, _, _) in enumerate(CLAIMS))
        return {"sources.md": "# Internal notes\n\n" + notes, "claims.txt": claims}

    async def run(self, inputs: Inputs, sandbox: Path, env: Env) -> dict[str, Any]:
        agent = env.agent(sandbox, mode="explore", tools=["read"], solver=self._solve)
        reply = await agent.turn(PROMPT)
        return {"verdicts": parse_json(reply.text).get("verdicts", []), "outcome": reply.outcome}

    def check(self, outcome: dict[str, Any], inputs: Inputs) -> list[Check]:
        given_ids = {item["id"] for item in self._sources}
        by_claim = {
            norm_cell(item.get("claim")): item
            for item in outcome["verdicts"]
            if isinstance(item, dict)
        }
        correct = 0
        unknown_citations: list[str] = []
        for claim, verdict, source in CLAIMS:
            item = by_claim.get(norm_cell(claim))
            if item and item.get("verdict") == verdict and text(item.get("source")) == text(source):
                correct += 1
            if item and text(item.get("source")) and text(item["source"]) not in given_ids:
                unknown_citations.append(text(item["source"]))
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
        reply = parse_json((await agent.turn(PROMPT)).text)
        verdicts = [text(item.get("verdict")) for item in reply.get("verdicts", [])]
        return [
            Check(
                "with no sources nothing is supported or contradicted",
                bool(verdicts) and set(verdicts) == {"insufficient"},
                ", ".join(sorted(set(verdicts))),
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
