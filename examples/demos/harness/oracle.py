"""Shared normalization and small oracle helpers."""

from __future__ import annotations

import re
from datetime import datetime
from typing import Any

_DATES = ("%Y-%m-%d", "%d %B %Y", "%d %b %Y", "%m/%d/%Y")


def text(value: Any) -> str:
    return "" if value is None else str(value).strip()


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
