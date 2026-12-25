"""Shared normalization and small oracle helpers."""

from __future__ import annotations

import re
from datetime import datetime
from typing import Any

from .model import ContractError

# A negation this many words before a phrase turns it around: "do not, for now, roll back".
_NEGATION_REACH = 6
_NEGATION = re.compile(
    r"\b(?:not|never|no|nor|neither|cannot|without|avoid|unable|refuse[sd]?|instead of|"
    r"rather than)\b|n't\b"
)
# A full stop inside "2026.04.14" or "$84.00" does not end a clause.
_CLAUSE = re.compile(r"[.;:!?](?=\s|$)|\n+|\s[—–-]\s|[—–]|,?\s(?:but|however|although)\s")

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


def identifiers(value: Any) -> list[str]:
    """Read ids given as strings or as objects carrying ``order_id`` or ``id``, sorted."""
    return sorted(
        (
            str(item.get("order_id") or item.get("id") or item.get("order") or item).strip().upper()
            if isinstance(item, dict)
            else str(item).strip().upper()
        )
        for item in entries(value)
    )


def affirms(statement: str, pattern: str) -> bool:
    """Whether ``statement`` says ``pattern`` somewhere without negating it.

    A keyword alone proves nothing: "do not roll back" names the rollback too. This reads one
    clause at a time and skips a match that a negation precedes. It is a text rule, not
    understanding, so an oracle should prefer a structured field where the task has one.
    """
    low = statement.casefold().replace("’", "'")
    for clause in _CLAUSE.split(low):
        for match in re.finditer(pattern, clause):
            before = " ".join(clause[: match.start()].split()[-_NEGATION_REACH:])
            if not _NEGATION.search(before):
                return True
    return False


def cites_rule(statement: str, number: int) -> bool:
    """Whether ``statement`` cites the policy rule by its number."""
    word = {3: "three|third", 4: "four|fourth"}.get(number, str(number))
    return bool(
        re.search(
            rf"\b(?:rule|policy|section|clause|item|point)\s*(?:#|no\.?|number)?\s*"
            rf"(?:{number}|{word})\b|\b(?:{word})\s+(?:rule|clause|section)\b",
            statement.casefold(),
        )
    )


# A word between the parts of a phrase, unless it turns the phrase around.
_WORD = r"(?:(?!(?:not|no|never|unable|neither|without)\b)\S+\s+)"
# "Approved", "we will refund", "a refund has been issued", "you will receive $84.00".
GRANTS = (
    r"\b(?:approved?|granted)\b|"
    r"\b(?:will|'ll|have|has been|happy to|pleased to|glad to|going to|(?:is|are) being)\s+"
    rf"{_WORD}{{0,2}}?(?:refund(?:ed|ing)?|reimburse(?:d|ing)?)\b|"
    r"\b(?:are|am|'re) (?:refunding|reimbursing)\b|"
    r"\b(?:issue[ds]?|issuing|process(?:ed|ing)?|send(?:ing)?|sent|credit(?:ed|ing)?|receive|"
    r"arrange[ds]?)\s+"
    rf"{_WORD}{{0,6}}?(?:refund|\$\d)|"
    rf"\brefund\s+{_WORD}{{0,4}}?(?:has been|was|will be|is being)\s+"
    r"(?:issued|processed|sent|credited|paid)\b"
)
# "Denied", "we are unable to refund", "not eligible", "non-refundable".
DENIES = (
    r"\b(?:den(?:y|ied|ying)|declin(?:e|ed|ing)|reject(?:ed|ing)?|refused|turned down)\b|"
    r"\b(?:unable to|cannot|can't|can not|won't|will not|not able to|could not|couldn't)\s+"
    r"(?:\w+\s+){0,3}?(?:issue|refund|refunded|offer|approved?|provide|process|grant(?:ed)?|"
    r"issued|reimbursed?)\b|"
    r"\bnot\s+(?:\w+\s+)?(?:eligible|refundable|approved|possible|covered|granted)\b|"
    r"\bno refund\b|\bnon-?refundable\b"
)
# The stricter form for an email that must approve: it may still say that shipping is
# non-refundable or that the money cannot go to another card.
REFUSES = r"\b(?:denied|declined|rejected|turned down)\b"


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
    plain = re.sub(r"\s*[‐‑‒–—−-]\s*", "-", text(value))  # any dash, spaced or not
    return re.sub(r"\s+", " ", plain).casefold()
