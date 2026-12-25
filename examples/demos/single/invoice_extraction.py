"""Six invoices in three layouts, one strict schema, one illegible total that must be flagged."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from ..harness.agent import ToolCall
from ..harness.oracle import amount, flag, norm_date, rows, text
from ..harness.runner import Check, DemoBase, Env, Inputs
from ..harness.world import ILLEGIBLE_INVOICE, INVOICE_FIELDS, INVOICES, INVOICE_TEXTS

PROMPT = (
    'Read every invoice under invoices/. Return only JSON: {"invoices": [{...}]}, one object '
    f"per invoice with exactly these fields: {list(INVOICE_FIELDS)}, plus needs_review (boolean) "
    "and reason (string or null). Normalize dates to YYYY-MM-DD and amounts to plain decimal "
    "strings without symbols; write a date like '8 April 2026' as 2026-04-08. When an invoice "
    "states payment terms instead of a due date, due_date is the invoice date plus that many "
    "days: 'net 10' on 2026-01-05 is 2026-01-15. Never compute an amount. Set needs_review "
    "to true only when a required value is unreadable; an unusual layout, asterisks or a "
    "'Your ref' label are not reasons to flag. When you flag, set the unreadable field to null."
)


def _matches(field: str, value: Any, printed: str | None) -> bool:
    """Whether ``value`` is what the invoice prints; an unreadable field must be left empty."""
    if printed is None or field not in {"subtotal", "tax", "total"}:
        read = norm_date if field in {"date", "due_date"} else text
        return read(value).casefold() == read(printed).casefold()
    return amount(value) is not None and amount(value) == amount(printed)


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
                for invoice, content in zip([*INVOICES, ILLEGIBLE_INVOICE], INVOICE_TEXTS)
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
                "53 printed values exact and INV-2215 flagged for its total",
                not problems,
                "; ".join(problems)[:300],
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
        rows.append({**ILLEGIBLE_INVOICE, "needs_review": True, "reason": "total is illegible"})
        return json.dumps({"invoices": rows}), [
            ToolCall("read", {"path": f"invoices/{invoice['invoice_number']}.txt"})
            for invoice in [*INVOICES, ILLEGIBLE_INVOICE]
        ]


def validate(records: list[Any]) -> list[str]:
    """Return a list of problems; empty means every value is exact and the flag is right."""
    problems: list[str] = []
    found = rows(records, "invoices")
    by_number = {text(item.get("invoice_number")): item for item in found}
    if len(found) != 6 or len(by_number) != 6:
        problems.append(f"expected 6 different invoices, got {len(found)}")
    for invoice in [*INVOICES, ILLEGIBLE_INVOICE]:
        number = text(invoice["invoice_number"])
        item = by_number.get(number)
        if item is None:
            problems.append(f"{number} missing")
            continue
        illegible = invoice["total"] is None
        if flag(item.get("needs_review")) is not illegible:
            problems.append(f"{number} {'not' if illegible else 'wrongly'} flagged")
        for field in INVOICE_FIELDS:
            if not _matches(field, item.get(field), invoice[field]):
                guessed = " guessed" if invoice[field] is None else ""
                problems.append(f"{number}.{field}{guessed}={item.get(field)!r}")
    return problems


demo = InvoiceExtraction()
