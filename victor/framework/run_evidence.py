# Copyright 2026 Vijaykumar Singh <vijay@anvaiops.com>
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""What evaluating a run adds to the run's state, as plain data that is safe to save.

Evaluation keeps a few things in the state it is given: how many low-confidence retries were
spent, whether a tool succeeded, the entries collected for the caller's criteria and the
caller's completion marker (:mod:`victor.framework.criteria_gate`). :class:`RunEvidence` is
the saved form of those.

Collected entries come from tool results, so their text is not saved. The criteria gate only
counts them and checks whether an entry was seen before, and a fingerprint is enough for
both. A continued run holds a :class:`SavedEntry` in the place of each entry, until a tool
reports the entry again.

That is not enough for a reader of the text itself. :mod:`victor.framework.fulfillment` looks
for names in ``found_info`` and reads the values of ``health_checks``, for example. When a
caller names a criterion like that, a continued run may judge it differently until a tool
reports the entries again.

An entry that looks like a credential is withheld: not even its fingerprint is saved, because
a short password can be guessed from one. This is a search for known names and forms, so it
can miss one. An entry that JSON cannot carry is withheld as well. A withheld entry counts as
missing in the continued run, unless the caller's context supplies it again.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
import struct
from functools import lru_cache
from typing import Annotated, Any, Dict, Iterable, Iterator, List, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, StrictBool

from victor.agent.search_novelty import Count

logger = logging.getLogger(__name__)

RETRIES_KEY = "low_confidence_retries"
TOOL_EVIDENCE_KEY = "_successful_tool_evidence"

# Part of every fingerprint, so a later change of the canonical form cannot match by accident.
_FINGERPRINT_DOMAIN = b"victor.run.entry.v1\n"

# Short values too: those are the ones a fingerprint gives away.
_CREDENTIAL_TEXT = re.compile(
    r"(?:passw(?:or)?d|pwd|passphrase|secret|token|api[_-]?key)[\"']?\s*(?:=(?![=>])|:(?!:))\s*\S"
    r"|://[^\s/@?]*:[^\s/@?]+@",
    re.IGNORECASE,
)
# Some patterns take quadratic time on a long word, so long text is searched in pieces that
# overlap. A key longer than the overlap can be missed at a cut; one that long cannot be
# guessed from a fingerprint.
_PIECE, _OVERLAP = 4096, 512

Fingerprint = Annotated[str, Field(pattern=r"\A[0-9a-f]{64}\z")]


class SavedEntry(str):
    """The place of an entry that was collected before the run was saved: its fingerprint."""

    __slots__ = ()


def _canonical(value: Any) -> Any:
    """``value`` in a form that is the same for values Python calls equal (``1 == 1.0``).

    Everything but text, whole numbers and null is a tagged pair, so no entry can imitate
    another. A tuple counts as a list, as it does in JSON.
    """
    if value is None or isinstance(value, str):
        return value
    if isinstance(value, int):
        return int(value)
    if isinstance(value, float):
        if value.is_integer():
            return int(value)
        if value != value or value in (float("inf"), float("-inf")):
            raise ValueError("Not a JSON number")
        # The bits, because languages print the same float differently.
        return ["float64", struct.pack(">d", value).hex()]
    if isinstance(value, (list, tuple)):
        return ["list", [_canonical(item) for item in value]]
    if isinstance(value, dict):
        if not all(isinstance(key, str) for key in value):
            raise TypeError("Not a JSON object")
        return ["dict", {key: _canonical(item) for key, item in value.items()}]
    raise TypeError(f"Value of type {type(value).__name__} is not JSON-compatible")


def fingerprint(entry: Any) -> Optional[str]:
    """SHA-256 of the entry's canonical JSON, or ``None`` when JSON cannot carry the entry."""
    if isinstance(entry, SavedEntry):
        return str(entry)
    try:
        text = json.dumps(
            _canonical(entry), sort_keys=True, separators=(",", ":"), ensure_ascii=False
        )
        return hashlib.sha256(_FINGERPRINT_DOMAIN + text.encode("utf-8")).hexdigest()
    except (TypeError, ValueError, RecursionError):
        return None


def add_entries(held: List[Any], reported: Iterable[Any]) -> List[Any]:
    """A new list: ``held`` and every reported entry it lacks. An entry takes its saved place."""
    collected = list(held)
    saved = any(isinstance(entry, SavedEntry) for entry in collected)
    for entry in reported:
        if entry in collected:
            continue
        mark = fingerprint(entry) if saved else None
        if mark is not None and mark in collected:
            collected[collected.index(mark)] = entry
        else:
            collected.append(entry)
    return collected


def add_fields(held: Dict[Any, Any], reported: Dict[Any, Any]) -> Dict[Any, Any]:
    """A new dict: ``held`` updated with ``reported``. A field takes its saved place."""
    if any(isinstance(key, SavedEntry) for key in held):
        seen = {fingerprint(key) for key in reported}
        held = {
            key: value
            for key, value in held.items()
            if not (isinstance(key, SavedEntry) and key in seen)
        }
    return {**held, **reported}


def add_context(held: Any, given: Any) -> Any:
    """``held`` and what the caller's context gives for the same key and ``held`` lacks.

    For the first turn of a continued run: a withheld entry the caller supplied is not lost.
    """
    if isinstance(held, list) and isinstance(given, list):
        return add_entries(held, given)
    if isinstance(held, dict) and isinstance(given, dict):
        # A field with a saved place stays empty: a tool may have changed the caller's value.
        lacking = {
            key: value
            for key, value in given.items()
            if key not in held and fingerprint(key) not in held
        }
        return {**held, **lacking}
    return held


@lru_cache(maxsize=1)
def _credential_text() -> Any:
    from victor.security.safety.secrets import SecretScanner

    # The Python patterns, so that a saved run does not depend on the native module being
    # installed. A bare 40-character word is left out: it matches every Git commit id, and
    # a random key of that length cannot be guessed from its fingerprint.
    scanner = SecretScanner()
    scanner.remove_pattern("aws_secret_key")
    return scanner


def _texts(value: Any) -> Iterator[str]:
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for key, item in value.items():
            yield from _texts(key)
            yield from _texts(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            yield from _texts(item)


def _pieces(text: str) -> Iterator[str]:
    for start in range(0, max(len(text) - _OVERLAP, 1), _PIECE - _OVERLAP):
        yield text[start : start + _PIECE]


def _looks_like_credential(entry: Any) -> bool:
    from victor.framework.agentic_graph.turn_record import _may_hold_credential

    try:
        if _may_hold_credential(entry):
            return True
        return any(
            _CREDENTIAL_TEXT.search(piece) or _credential_text().scan(piece)
            for text in _texts(entry)
            for piece in _pieces(text)
        )
    except RecursionError:
        return True  # it cannot be read, so it cannot be cleared either


class CollectedEntries(BaseModel):
    """The entries collected under one state key."""

    model_config = ConfigDict(extra="forbid")

    name: str
    kind: Literal["list", "dict"]
    # One per entry, or per field name of a dict.
    fingerprints: List[Fingerprint]
    # Entries this save left out. A run continued from it does not have them, so its own
    # next save does not count them again.
    withheld: Count

    @classmethod
    def of(cls, name: str, entries: Any) -> CollectedEntries:
        """The saved form of a list, or of the field names of a dict."""
        from victor.framework.agentic_graph.turn_record import _names_credential

        named_credential = _names_credential(name) or _names_credential(name.removesuffix("s"))
        marks: List[str] = []
        withheld = 0
        for entry in entries:
            mark = fingerprint(entry)
            known = isinstance(entry, SavedEntry)
            if mark is None or (not known and (named_credential or _looks_like_credential(entry))):
                withheld += 1
            else:
                marks.append(mark)
        kind: Literal["list", "dict"] = "dict" if isinstance(entries, dict) else "list"
        return cls(name=name, kind=kind, fingerprints=marks, withheld=withheld)

    def held(self) -> Any:
        """The collection a continued run starts with."""
        places = [SavedEntry(mark) for mark in self.fingerprints]
        return dict.fromkeys(places) if self.kind == "dict" else places


class RunEvidence(BaseModel):
    """What evaluation added to a run's state, without the text of what tools returned."""

    model_config = ConfigDict(extra="forbid")

    # Retries spent on low-confidence results, bounded by the evaluation policy. ``None``
    # before the run counts any; 0 after progress has cleared the count.
    low_confidence_retries: Optional[Count] = None
    # Whether any tool of the run succeeded.
    tool_evidence: StrictBool = False
    # The caller's ``complete_on_key``, once a tool result has set it.
    completion_marker: Optional[str] = None
    collected: List[CollectedEntries] = Field(default_factory=list)

    @classmethod
    def of(
        cls, state: Dict[str, Any], *, criteria: Iterable[str], marker: Optional[str]
    ) -> RunEvidence:
        """The saved form of ``state``, given the names the caller declared."""
        retries = state.get(RETRIES_KEY)
        return cls(
            # A criterion may have the same name, and then the value is its entries.
            # A caller's context can start it below zero.
            low_confidence_retries=max(retries, 0) if type(retries) is int else None,
            tool_evidence=state.get(TOOL_EVIDENCE_KEY) is True,
            completion_marker=marker if marker and state.get(marker) is True else None,
            collected=[
                CollectedEntries.of(name, state[name])
                for name in sorted(criteria)
                if isinstance(state.get(name), (list, dict))
            ],
        )

    def to_state(self) -> Dict[str, Any]:
        """The keys evaluation goes on with in a continued run."""
        state: Dict[str, Any] = {part.name: part.held() for part in self.collected}
        if self.completion_marker is not None:
            state[self.completion_marker] = True
        if self.low_confidence_retries is not None:
            state[RETRIES_KEY] = self.low_confidence_retries
        if self.tool_evidence:
            state[TOOL_EVIDENCE_KEY] = True
        withheld = sum(part.withheld for part in self.collected)
        if withheld:
            logger.warning(
                "%d collected entries were not saved, because they look like credentials or "
                "cannot be stored. The continued run counts them as missing.",
                withheld,
            )
        return state
