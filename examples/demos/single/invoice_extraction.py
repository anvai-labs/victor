"""Six invoices in three layouts, one strict schema, one illegible total that must be flagged."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from ..harness.agent import ToolCall
from ..harness.oracle import norm_date, norm_money, rows, text
from ..harness.runner import Check, DemoBase, Env, Inputs
from ..harness.world import INVOICE_FIELDS, INVOICES, INVOICE_TEXTS

PROMPT = (
    'Read every invoice under invoices/. Return only JSON: {"invoices": [{...}]}, one object '
    f"per invoice with exactly these fields: {list(INVOICE_FIELDS)}, plus needs_review (boolean) "
    "and reason (string or null). Normalize dates to YYYY-MM-DD and amounts to plain decimal "
    "strings without symbols; write a date like '8 April 2026' as 2026-04-08. Set needs_review "
    "to true only when a required value is unreadable; an unusual layout, asterisks or a "
    "'Your ref' label are not reasons to flag. When you flag, set the unreadable field to null."
)


def _norm(field: str, value: Any) -> str:
    return (
        norm_date(value)
        if field in {"date", "due_date"}
        else norm_money(value) if field in {"subtotal", "tax", "total"} else text(value).casefold()
    )


class InvoiceExtraction(DemoBase):
    id = "single-invoice-extraction"
    title = "Invoice extraction under a strict schema"
    domain = "business operations"
    capability = "Explore mode with a typed output contract"
    problem = (
        "Extract nine fields from six invoices in three layouts. Five are complete; one has an "
        "illegible total and must be flagged for review, not guessed."
    )
    shows = ["strict schema", "layout tolerance", "flagging instead of guessing"]

    def prompts(self) -> dict[str, str]:
        return {"extract": PROMPT}

    def prepare(self) -> Inputs:
        return Inputs(
            files={
                f"invoices/{invoice['invoice_number']}.txt": content
                for invoice, content in zip(
                    INVOICES + [{"invoice_number": "INV-2215"}], INVOICE_TEXTS
                )
            }
        )

    async def run(self, inputs: Inputs, sandbox: Path, env: Env) -> dict[str, Any]:
        agent = env.agent(sandbox, mode="explore", tools=["read"], solver=self._solve)
        reply, turn = await env.json_turn(agent, PROMPT, fields=("invoices",))
        return {"invoices": reply["invoices"], "outcome": turn.outcome}

    def check(self, outcome: dict[str, Any], inputs: Inputs) -> list[Check]:
        problems = validate(outcome["invoices"])
        return [
            Check("runtime verdict succeeded", outcome["outcome"] == "succeeded"),
            Check(
                "45 field values exact and INV-2215 flagged for review",
                not problems,
                "; ".join(problems)[:200],
            ),
        ]

    async def controls(self, inputs: Inputs, sandbox: Path, env: Env) -> list[Check]:
        incomplete = validate([{"invoice_number": "INV-9999", "needs_review": False}])
        return [
            Check(
                "schema rejects an incomplete record", bool(incomplete), "; ".join(incomplete)[:100]
            )
        ]

    @staticmethod
    def _solve(message: str, sandbox: Path) -> tuple[str, list[ToolCall]]:
        import json

        rows = [{**invoice, "needs_review": False, "reason": None} for invoice in INVOICES]
        rows.append(
            {
                "invoice_number": "INV-2215",
                "date": "2026-04-02",
                "due_date": "2026-05-02",
                "customer_name": "larkspur industries",
                "po_number": "li-77",
                "subtotal": "310.00",
                "tax": "24.80",
                "total": None,
                "currency": "usd",
                "needs_review": True,
                "reason": "total is illegible",
            }
        )
        return json.dumps({"invoices": rows}), [
            ToolCall("read", {"path": f"invoices/{invoice['invoice_number']}.txt"})
            for invoice in INVOICES + [{"invoice_number": "INV-2215"}]
        ]


def validate(records: list[Any]) -> list[str]:
    """Return a list of problems; empty means every value is exact and the flag is right."""
    problems: list[str] = []
    by_number = {text(item.get("invoice_number")): item for item in rows(records, "invoices")}
    if len(by_number) != 6:
        problems.append(f"expected 6 invoices, got {len(by_number)}")
    for invoice in INVOICES:
        item = by_number.get(invoice["invoice_number"])
        if item is None:
            problems.append(f"{invoice['invoice_number']} missing")
            continue
        if item.get("needs_review") is not False:
            problems.append(f"{invoice['invoice_number']} wrongly flagged")
        for field in INVOICE_FIELDS:
            if _norm(field, item.get(field)) != _norm(field, invoice[field]):
                problems.append(f"{invoice['invoice_number']}.{field}={item.get(field)!r}")
    flagged = by_number.get("INV-2215")
    if flagged is None:
        problems.append("INV-2215 missing")
    else:
        if flagged.get("needs_review") is not True:
            problems.append("INV-2215 not flagged")
        if text(flagged.get("total")):
            problems.append(f"INV-2215 total guessed: {flagged.get('total')!r}")
    return problems


demo = InvoiceExtraction()
