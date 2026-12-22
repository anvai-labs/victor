"""Bounded incremental reference for a finite v2 corpus; not a consumer SDK."""

import pytest

from fixtures.session_conformance.reference_receiver import ReferenceReceiver, load_schema


@pytest.fixture(scope="module")
def schema():
    return load_schema()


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
        decoder = ReferenceReceiver(schema, limit=_RECORD_LIMIT)
        decoder.feed(wire[:split])
        decoder.feed(wire[split:])
        assert decoder.finish() == expected, split
        assert decoder.peak <= decoder.limit
    decoder = ReferenceReceiver(schema, limit=_RECORD_LIMIT)
    for byte in wire:
        decoder.feed(bytes([byte]))
    assert decoder.finish() == expected
    assert decoder.peak <= decoder.limit
