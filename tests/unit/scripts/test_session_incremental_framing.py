"""Bounded incremental reference for a finite v2 corpus; not a consumer SDK."""

from decimal import Decimal, InvalidOperation
import json
from pathlib import Path
import re

import pytest
from jsonschema import Draft202012Validator


def _unique_names(pairs):
    names = {}
    for key, value in pairs:
        if key in names:
            raise ValueError("repeated decoded member name")
        names[key] = value
    return names


def _invalid_constant(value):
    raise ValueError(f"not JSON: {value}")


class _ReferenceReceiver:
    """One bounded record buffer with a terminal/fault latch, for tests only."""

    def __init__(self, schema, limit):
        self.schema = schema
        self.limit = limit
        self.record = bytearray()
        self.line_size = 0
        self.skip_lf = False
        self.outcome = None
        self.peak = 0

    def feed(self, chunk):
        for byte in chunk:
            if self.outcome is not None:
                return  # The test models classification, not the HTTP drain.
            if self.skip_lf:
                self.skip_lf = False
                if byte == 10:
                    continue
            if byte in (10, 13):
                self.skip_lf = byte == 13
                if self.line_size == 0:
                    self._complete_record()
                    self.record.clear()
                    continue
                byte = 10
                self.line_size = 0
            else:
                self.line_size += 1
            if len(self.record) == self.limit:
                self.outcome = "unknown"
                self.record.clear()
                return
            self.record.append(byte)
            self.peak = max(self.peak, len(self.record))

    def _complete_record(self):
        try:
            decoded = self.record.decode("utf-8", errors="strict")
            lines = []
            for row in decoded.split("\n"):
                field, _, value = row.partition(":")
                if field == "data":
                    lines.append(value.removeprefix(" "))
            if not lines:
                return
            frame = json.loads(
                "\n".join(lines),
                object_pairs_hook=_unique_names,
                parse_constant=_invalid_constant,
                parse_float=Decimal,
            )
        except (ValueError, InvalidOperation, RecursionError):
            self.outcome = "unknown"
            return
        event = frame.get("event") if isinstance(frame, dict) else None
        if (
            isinstance(event, str)
            and frame.get("v") == 2
            and re.fullmatch(r"[a-z][a-z0-9_]{0,63}", event)
            and event not in {"content", "turn_end"}
        ):
            return  # A bounded unknown observation, not a terminal.
        if not self.schema.is_valid(frame):
            self.outcome = "unknown"
        elif event == "turn_end":
            self.outcome = frame["outcome"]

    def finish(self):
        # Missing or partial records cannot turn EOF into an outcome.
        return self.outcome or "unknown"


@pytest.fixture(scope="module")
def schema():
    root = Path(__file__).resolve().parents[3]
    content = (root / "docs/architecture/contracts/session-stream-preview.schema.json").read_text(
        encoding="utf-8"
    )
    return Draft202012Validator(json.loads(content))


_OK = b'data: {"v":2,"event":"turn_end","outcome":"succeeded"}\n\n'
_FAILED = b'data: {"v":2,"event":"turn_end","outcome":"failed"}\n\n'
_RECORD_LIMIT = 192


def _padded_terminal(size):
    line = _OK.rstrip(b"\n")
    # The data line's normalized newline counts; the blank delimiter does not.
    return line + b" " * (size - len(line) - 1) + b"\r\n\r\n"


_CASES = [
    pytest.param(
        b': notice\r\ndata: {"v":2,"event":"content",\r\ndata: "content":"\xc3\xa9"}\r\n\r\n'
        + _OK.replace(b"\n", b"\r"),
        "succeeded",
        id="utf8-and-mixed-record-delimiters",
    ),
    pytest.param(_OK[:-1], "unknown", id="valid-json-without-complete-record"),
    pytest.param(_FAILED + _OK, "failed", id="contradictory-late-terminal"),
    pytest.param(
        b'data: {"v":2,"event":"turn_end","outcome":"failed","outc\\u006fme":"succeeded"}\n\n'
        + _OK,
        "unknown",
        id="decoded-name-collision",
    ),
    pytest.param(_OK + b"data: \xff\n\n", "succeeded", id="invalid-utf8-after-terminal"),
    pytest.param(b"data: \xff\n\n" + _OK, "unknown", id="invalid-utf8-before-terminal"),
    pytest.param(
        b'data: {"v":3,"event":"future_observation"}\n\n' + _OK,
        "unknown",
        id="future-version-is-not-additive",
    ),
    pytest.param(
        _OK.replace(b'"v":2', b'"v":2.0000000000000001') + _OK,
        "unknown",
        id="nearby-decimal-is-not-v2-terminal",
    ),
    pytest.param(
        b'data: {"v":2.0000000000000001,"event":"future_observation"}\n\n' + _OK,
        "unknown",
        id="nearby-decimal-is-not-additive-v2",
    ),
    pytest.param(_OK.replace(b'"v":2', b'"v":2.0'), "succeeded", id="exact-v2-decimal"),
    pytest.param(
        b'data: {"v":2,"event":"content","content":3}\n\n' + _OK,
        "unknown",
        id="malformed-known-frame-cannot-be-ignored",
    ),
    pytest.param(_padded_terminal(_RECORD_LIMIT), "succeeded", id="exact-record-limit"),
    pytest.param(_padded_terminal(_RECORD_LIMIT + 1) + _OK, "unknown", id="record-limit-plus-one"),
    pytest.param(b"data: " + b"x" * 300 + b"\n\n" + _OK, "unknown", id="oversized-record"),
    pytest.param(
        b'data: {"v":2,"event":"future_observation","outcome":"succeeded"}\n\n' + _FAILED,
        "failed",
        id="additive-observation-cannot-set-outcome",
    ),
]


@pytest.mark.parametrize("wire,expected", _CASES)
def test_reference_has_same_outcome_at_every_two_fragment_split(schema, wire, expected):
    for split in range(len(wire) + 1):
        decoder = _ReferenceReceiver(schema, limit=_RECORD_LIMIT)
        decoder.feed(wire[:split])
        decoder.feed(wire[split:])
        assert decoder.finish() == expected, split
        assert decoder.peak <= decoder.limit
    decoder = _ReferenceReceiver(schema, limit=_RECORD_LIMIT)
    for byte in wire:
        decoder.feed(bytes([byte]))
    assert decoder.finish() == expected
    assert decoder.peak <= decoder.limit
