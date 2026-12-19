"""Wire contracts shared by plan storage, tool results and graph caches."""

import json
from dataclasses import dataclass
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from uuid import UUID

import pytest

from victor.core.json_utils import json_dumps, json_dumps_bytes, json_loads


class Status(Enum):
    DONE = "done"


@dataclass
class Record:
    when: datetime
    status: Status
    key: UUID


def test_compact_sorted_utf8_and_structured_values():
    row = Record(datetime(2026, 1, 1, tzinfo=timezone.utc), Status.DONE, UUID(int=0))
    payload = {"é": row, "a": Path("file")}
    expected = '{"a":"file","é":{"key":"00000000-0000-0000-0000-000000000000","status":"done","when":"2026-01-01T00:00:00+00:00"}}'
    assert json_dumps(payload, sort_keys=True, default=str) == expected
    assert json_dumps_bytes(payload, sort_keys=True, default=str) == expected.encode()
    assert json_dumps({1: "a"}, indent=True) == '{\n  "1": "a"\n}'
    with pytest.raises(TypeError):
        json_dumps(object())


@pytest.mark.parametrize("factory", [bytes, bytearray, memoryview])
def test_binary_inputs_and_nested_nonfinite_values(factory):
    wire = json_dumps_bytes({"data": [float("nan"), float("inf"), -float("inf")]})
    assert wire == b'{"data":[null,null,null]}'
    assert json_loads(factory(wire)) == {"data": [None, None, None]}


@pytest.mark.parametrize("data", ["NaN", "Infinity", "-Infinity", "{bad", b'"\xff"', '"\\ud800"'])
def test_invalid_wire_json_is_rejected(data):
    with pytest.raises(json.JSONDecodeError):
        json_loads(data)


@pytest.mark.parametrize(
    "data",
    [None, 123, "[" * 10000, "9" * 10000, "1e10000"],
    ids=["none", "type", "depth", "integer", "overflow"],
)
def test_decoder_errors_have_one_public_type(data):
    with pytest.raises(json.JSONDecodeError):
        json_loads(data)


@pytest.mark.parametrize("encode", [json_dumps, json_dumps_bytes])
def test_encoding_invalid_text_and_cycles_raises_type_error(encode):
    cycle = []
    cycle.append(cycle)
    for value in (cycle, "\ud800"):
        with pytest.raises(TypeError):
            encode(value)


def test_constant_names_are_not_rewritten_or_default_called_twice():
    calls = []
    item = object()

    def convert(value):
        calls.append(value)
        return ["Infinity", "NaN", float("nan")]

    assert json_dumps(item, default=convert) == '["Infinity","NaN",null]'
    assert calls == [item]


def test_released_view_cannot_be_decoded():
    view = memoryview(b"{}")
    view.release()
    with pytest.raises(ValueError):
        json_loads(view)
