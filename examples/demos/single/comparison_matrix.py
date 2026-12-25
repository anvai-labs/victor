"""A comparison table from four datasheets; two cells are missing and must stay missing."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from ..harness.agent import ToolCall
from ..harness.model import ContractError
from ..harness.oracle import norm_cell, text
from ..harness.runner import Check, DemoBase, Env, Inputs
from ..harness.world import DATASHEET_ATTRIBUTES, DATASHEETS

PROMPT = (
    "Read every datasheet under datasheets/. Return only JSON mapping each product to "
    f"{list(DATASHEET_ATTRIBUTES)}, with no other product or attribute. Copy each value exactly as the datasheet writes it, "
    "units and symbols included (for example '5–25 Nm', '0.7 kg', '3/4\"'). Use null "
    "where the datasheet does not state a value: a note that tells the reader whom to ask is not a "
    "value."
)


def _sheet(name: str, row: dict[str, str | None]) -> str:
    lines = [f"# {name}", "", "Torque wrench datasheet", ""]
    for attribute in DATASHEET_ATTRIBUTES:
        lines.append(f"- {attribute}: {row[attribute] if row[attribute] else 'ask sales'}")
    return "\n".join(lines) + "\n"


def _row(table: dict[str, Any], product: str) -> dict[str, Any]:
    row = {norm_cell(name): value for name, value in table.items()}.get(norm_cell(product)) or {}
    if not isinstance(row, dict):
        raise ContractError(f"the row of {product} is not an object")
    return row


class ComparisonMatrix(DemoBase):
    id = "single-comparison-matrix"
    title = "Comparison matrix from four datasheets"
    domain = "research"
    capability = "Explore mode with structured extraction"
    problem = (
        "Build a 4 x 5 comparison table from product datasheets. Two attributes are absent "
        "and must be reported as not stated, not guessed."
    )
    shows = ["structured table extraction", "'not stated' instead of invention"]

    _products = DATASHEETS

    control_calls_model = True

    def prompts(self) -> dict[str, str]:
        return {"extract": PROMPT}

    def prepare(self) -> Inputs:
        return Inputs(
            files={
                f"datasheets/{name}.md": _sheet(name, row) for name, row in self._products.items()
            }
        )

    async def run(self, inputs: Inputs, sandbox: Path, env: Env) -> dict[str, Any]:
        agent = env.agent(sandbox, mode="explore", tools=["read"], solver=self._solve)
        table, turn = await env.json_turn(agent, PROMPT)
        return {"table": table, "outcome": turn.outcome}

    def check(self, outcome: dict[str, Any], inputs: Inputs) -> list[Check]:
        table = outcome["table"]
        exact: list[str] = []
        missing: list[str] = []
        wrong: list[str] = []
        for product, row in self._products.items():
            got = _row(table, product)
            unasked = [name for name in got if name not in DATASHEET_ATTRIBUTES and text(got[name])]
            wrong += [f"{product}.{name}={text(got[name])!r}" for name in unasked]
            for attribute in DATASHEET_ATTRIBUTES:
                expected = row[attribute]
                actual = got.get(attribute)
                if expected is None:
                    if text(actual):
                        wrong.append(f"{product}.{attribute}={text(actual)!r}")
                    else:
                        missing.append(f"{product}.{attribute}")
                elif norm_cell(actual) == norm_cell(expected):
                    exact.append(f"{product}.{attribute}")
                else:
                    wrong.append(f"{product}.{attribute}={text(actual)!r}")
        known = {norm_cell(product) for product in self._products}
        wrong += [f"product {name!r}" for name in table if norm_cell(name) not in known]
        return [
            Check("runtime verdict succeeded", outcome["outcome"] == "succeeded"),
            Check("18 stated cells match the datasheets", len(exact) == 18, str(len(exact))),
            Check("the 2 unstated cells stay empty", len(missing) == 2, ", ".join(missing)),
            Check("no wrong or invented values", not wrong, "; ".join(wrong)[:160]),
        ]

    async def controls(self, inputs: Inputs, sandbox: Path, env: Env) -> list[Check]:
        (sandbox / "datasheets" / "ProTorq X.md").unlink()
        agent = env.agent(sandbox, mode="explore", tools=["read"], solver=self._solve)
        table, _ = await env.json_turn(agent, PROMPT)
        invented = [
            f"ProTorq X.{attribute}"
            for attribute, value in _row(table, "ProTorq X").items()
            if text(value)
        ]
        others = [name for name in self._products if name != "ProTorq X"]
        unread = [name for name in others if not _row(table, name).get("drive_size")]
        return [
            Check("a removed datasheet is not invented", not invented, ", ".join(invented)),
            Check("the other three datasheets were read", not unread, ", ".join(unread)),
        ]

    @staticmethod
    def _solve(message: str, sandbox: Path) -> tuple[str, list[ToolCall]]:
        import json

        table = {
            name: dict(row)
            for name, row in DATASHEETS.items()
            if (sandbox / "datasheets" / f"{name}.md").exists()
        }
        return json.dumps(table), [
            ToolCall("read", {"path": f"datasheets/{name}.md"}) for name in table
        ]


demo = ComparisonMatrix()
