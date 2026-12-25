"""Shared normalization and small oracle helpers.

A verdict rests on fields the task asks for by name. Harmless differences of form ("Deny",
``"rule": "2"``, ``47325 USD``) are read here, once for every demo; anything that is not such a
form counts as a wrong value, never as an exception. Prose is checked for a figure or a rule
number only. Nothing here decides what a sentence means.
"""

from __future__ import annotations

import math
import re
from datetime import datetime
from typing import Any

from .model import ContractError
from .world import REFUND_TRUTH

_DATES = ("%Y-%m-%d", "%d %B %Y", "%d %b %Y", "%m/%d/%Y")


def text(value: Any) -> str:
    return "" if value is None else str(value).strip()


def rows(value: Any, what: str) -> list[dict[str, Any]]:
    """Return ``value`` as a list of objects.

    Raises:
        ContractError: It is something else. That is the model's failure, so an oracle reads
            replies through this and does not crash, which would count as a harness failure.
    """
    if not isinstance(value, list) or not all(isinstance(item, dict) for item in value):
        raise ContractError(f"{what} is not a list of objects")
    return value


def entries(value: Any) -> list[Any]:
    """Return ``value`` when it is a list, otherwise an empty list."""
    return value if isinstance(value, list) else []


_NUMBER = re.compile(r"-?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?:e-?\d+)?")


def number(value: Any) -> float | None:
    """Read 6, 6.0 or "1,032.75" as a number; anything else ("0,33", True, "six") is None."""
    if isinstance(value, bool) or not isinstance(value, (int, float, str)):
        return None
    if isinstance(value, str):
        value = value.strip().casefold()
        if not _NUMBER.fullmatch(value):
            return None
        value = value.replace(",", "")
    try:
        found = float(value)
    except OverflowError:
        return None
    return found if math.isfinite(found) else None


def amount(value: Any) -> float | None:
    """Read a dollar amount: a number, "$1,032.75" or "1032.75 USD"; anything else is None."""
    if isinstance(value, str):
        value = re.sub(r"^(?:usd\s*)?\$?\s*|\s*usd$", "", value.strip().casefold())
    found = number(value)
    return None if found is None else round(found, 2)


def word(value: Any) -> str:
    """Read a fixed choice: "Don't ship", "dont-ship" and "DONT_SHIP" are all ``dont_ship``."""
    plain = text(value).casefold().replace("'", "").replace("’", "")
    return re.sub(r"[^a-z0-9]+", "_", plain).strip("_")


def flag(value: Any) -> bool | None:
    """Read true, false, "True" or "false"; anything else is None."""
    return value if isinstance(value, bool) else {"true": True, "false": False}.get(word(value))


def decision(value: Any) -> str | None:
    """Read a refund decision as ``approve`` or ``deny``; a hedge or a sentence is None."""
    stated = word(value)
    if stated in {"approve", "approved"}:
        return "approve"
    return "deny" if stated in {"deny", "denied", "reject", "rejected", "declined"} else None


def rule_number(value: Any) -> int | None:
    """Read 2, "2", "rule 2" or "Rule #2" as the number of a policy rule."""
    if isinstance(value, str):
        value = re.sub(r"^rule\s*(?:#|no\.?|number)?\s*", "", value.strip().casefold())
    found = number(value)
    return int(found) if found is not None and found.is_integer() else None


_ID_FIELDS = ("order_id", "claim_id", "request_id", "id", "order", "claim")


def identifier(value: Any) -> str:
    """Read an id given as a string, or as an object that carries it, in upper case."""
    if isinstance(value, dict):
        value = next((value[name] for name in _ID_FIELDS if value.get(name)), value)
    return str(value).strip().upper()


def identifiers(value: Any) -> list[str]:
    """Read a list of ids, sorted. A repeated id stays repeated."""
    return sorted(identifier(item) for item in entries(value))


def refund_problems(items: list[dict[str, Any]], ids: list[str], *, rule: bool = True) -> list[str]:
    """Compare refund decisions with the policy; every id in ``ids`` needs exactly one."""
    problems = []
    if identifiers(items) != sorted(ids):
        problems.append(f"decided {identifiers(items)}")
    for item in items:
        refund = item.get("refund_amount")
        given = (
            decision(item.get("decision")),
            0.0 if refund is None or refund == "" else amount(refund),  # nothing on a denial
            rule_number(item.get("rule")) if rule else None,
        )
        truth = REFUND_TRUTH.get(identifier(item))
        if truth is None or given != (truth if rule else (*truth[:2], None)):
            problems.append(
                f"{identifier(item)}={item.get('decision')}/{refund}"
                + (f"/rule {item.get('rule')}" if rule else "")
            )
    return problems


_DOLLARS = re.compile(
    r"(?:\$|\busd)\s?(\d[\d,]*(?:\.\d+)?)|\b(\d[\d,]*(?:\.\d+)?) ?(?:usd|dollars)\b"
)


def names_amount(statement: str, dollars: float) -> bool:
    """Whether the figure occurs as a dollar amount. What the sentence says of it is not read."""
    found = _DOLLARS.findall(statement.casefold())
    return any(amount((first or second).rstrip(",")) == dollars for first, second in found)


def cites_rule(statement: str, number: int) -> bool:
    """Whether the rule number occurs. What the sentence says of the rule is not read."""
    word = {3: "three|third", 4: "four|fourth"}.get(number, str(number))
    return bool(
        re.search(
            rf"\b(?:rule|policy|section|clause|item|point)\s*(?:#|no\.?|number)?\s*"
            rf"(?:{number}|{word})\b|\b(?:{word})\s+(?:rule|clause|section)\b",
            statement.casefold(),
        )
    )


def norm_date(value: Any) -> str:
    for pattern in _DATES:
        try:
            return datetime.strptime(text(value), pattern).strftime("%Y-%m-%d")
        except ValueError:
            continue
    return text(value)


def norm_cell(value: Any) -> str:
    """Case- and whitespace-insensitive comparison for free-text cells."""
    plain = re.sub(r"\s*[‐‑‒–—−-]\s*", "-", text(value))  # any dash, spaced or not
    return re.sub(r"\s+", " ", plain).casefold()
