"""Shared normalization and small oracle helpers."""

from __future__ import annotations

import re
from datetime import datetime
from typing import Any

from .model import ContractError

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


def amount(value: Any) -> float | None:
    """Read 32.75, "32.75" or "$1,032.75" as a number; anything else is None."""
    if isinstance(value, bool) or not isinstance(value, (int, float, str)):
        return None
    try:
        return round(float(str(value).strip().removeprefix("$").replace(",", "")), 2)
    except ValueError:
        return None


def norm_money(value: Any) -> str:
    """'$1,150.00' and '1150.00' -> '1150.00'."""
    cleaned = re.sub(r"[^\d.\-]", "", text(value))
    try:
        return f"{float(cleaned):.2f}"
    except ValueError:
        return cleaned


def norm_date(value: Any) -> str:
    for pattern in _DATES:
        try:
            return datetime.strptime(text(value), pattern).strftime("%Y-%m-%d")
        except ValueError:
            continue
    return text(value)


def norm_cell(value: Any) -> str:
    """Case- and whitespace-insensitive comparison for free-text cells."""
    return re.sub(r"\s+", " ", text(value)).casefold()


def mentions(haystack: str, *needles: str) -> bool:
    low = haystack.casefold()
    return any(needle.casefold() in low for needle in needles)
