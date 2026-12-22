"""Characterize existing SSE seams and validate a dormant outcome contract."""

import asyncio
import re
from pathlib import Path
from types import SimpleNamespace

import pytest
from jsonschema import Draft202012Validator, ValidationError

from victor.core.json_utils import json_loads
from victor.framework.wire_events import encode_sse, stream_wire_events
from victor.integrations.api.chat_sse_response import ChatSSEResponse
from victor.ui.chat_app.remote_client import _parse_sse


@pytest.fixture(scope="module")
def schema():
    path = Path(__file__).resolve().parents[3] / (
        "docs/architecture/contracts/session-stream-preview.schema.json"
    )
    spec = json_loads(path.read_text(encoding="utf-8"))
    Draft202012Validator.check_schema(spec)
    assert spec["x-victor-status"] == "review-only"
    return Draft202012Validator(spec)


@pytest.mark.parametrize(
    "frame,valid",
    [
        ({"v": 2, "event": "content", "content": "fixture"}, True),
        ({"v": 2, "event": "turn_end", "outcome": "succeeded"}, True),
        ({"v": 2, "event": "turn_end", "outcome": "failed"}, True),
        ({"v": 2, "event": "turn_end", "outcome": "cancelled"}, True),
        ({"v": 2, "event": "turn_end", "outcome": "unknown"}, True),
        ({"v": 1, "event": "stream_end"}, False),
        ({"v": 3, "event": "turn_end", "outcome": "succeeded"}, False),
        ({"v": 2, "event": "turn_end"}, False),
        ({"v": 2, "event": "turn_end", "outcome": "paused"}, False),
        ({"v": 2, "event": "turn_end", "outcome": "succeeded", "receipt": "not-a-proof"}, False),
        ({"v": 2, "event": "tool_result", "content": "not-in-initial-projection"}, False),
    ],
)
def test_preview_frame_examples(schema, frame, valid):
    assert schema.is_valid(frame) is valid


@pytest.mark.parametrize(
    "records,outcome",
    [
        ([(True, {"v": 2, "event": "content", "content": "partial"})], "unknown"),
        ([(False, {"v": 2, "event": "turn_end", "outcome": "succeeded"})], "unknown"),
        ([(True, {"v": 1, "event": "stream_end"})], "unknown"),
        (
            [
                (True, {"v": 3, "event": "turn_end", "outcome": "failed"}),
                (True, {"v": 2, "event": "turn_end", "outcome": "succeeded"}),
            ],
            "unknown",
        ),
        (
            [
                (True, {"v": 2, "event": "turn_end", "outcome": "failed"}),
                (True, {"v": 2, "event": "turn_end", "outcome": "succeeded"}),
            ],
            "failed",
        ),
        (
            [
                (True, {"v": 2, "event": "future_observation", "outcome": "succeeded"}),
                (True, {"v": 2, "event": "turn_end", "outcome": "failed"}),
            ],
            "failed",
        ),
        ([(True, {"v": 2, "event": "turn_end", "outcome": "cancelled"})], "cancelled"),
        ([(True, {"v": 2, "event": "turn_end", "outcome": "succeeded"})], "succeeded"),
    ],
)
def test_experiment_only_a_complete_first_terminal_can_set_the_outcome(schema, records, outcome):
    # A finite decision oracle for framed records, not a candidate SSE parser.
    observed = "unknown"
    for complete_frame, frame in records:
        if not complete_frame:
            break
        event = frame.get("event")
        if (
            frame.get("v") == 2
            and isinstance(event, str)
            and re.fullmatch(r"[a-z][a-z0-9_]{0,63}", event)
            and event not in {"content", "turn_end"}
        ):
            continue  # Unknown bounded same-version observation conveys no outcome.
        try:
            schema.validate(frame)
        except ValidationError:
            break
        if frame["event"] == "turn_end":
            observed = frame["outcome"]
            break
    assert observed == outcome


async def test_experiment_legacy_mapper_synthesizes_an_end_on_source_exhaustion():
    class Source:
        async def stream(self, _message):
            yield SimpleNamespace(event_type="content", content="fixture")
            # No terminal evidence from this source.

    observations = [record async for record in stream_wire_events(Source(), "fixture")]
    assert observations == [
        {"v": 1, "event": "content", "content": "fixture"},
        {"v": 1, "event": "stream_end"},
    ]


async def test_experiment_legacy_parser_accepts_a_json_tail_without_sse_framing():
    terminal = {"v": 1, "event": "stream_end"}

    async def bytes_from_dropped_connection():
        yield encode_sse(terminal).encode("utf-8").removesuffix(b"\n\n")

    assert [frame async for frame in _parse_sse(bytes_from_dropped_connection())] == [terminal]


@pytest.mark.parametrize("last_byte,expected", [(b"\xa9", "é"), (b"!", "�!")])
async def test_experiment_legacy_fragmented_utf8_and_replacement(last_byte, expected):
    async def chunks():
        yield b'data: {"v":1,"event":"content","content":"\xc3'
        yield last_byte + b'"}\r'
        yield b"\n\r\n"

    frames = [frame async for frame in _parse_sse(chunks())]
    assert [frame["content"] for frame in frames] == [expected]


@pytest.mark.parametrize("spec_version", ["2.3", "2.4"])
async def test_experiment_existing_response_drains_after_observed_disconnect(spec_version):
    pulling = asyncio.Event()
    peer_left = asyncio.Event()
    events = []
    frames = []

    async def body():
        try:
            yield encode_sse({"v": 2, "event": "content", "content": "preview"})
            pulling.set()
            await asyncio.Event().wait()
        finally:
            await asyncio.sleep(0)
            events.append("body drained")

    async def receive():
        await peer_left.wait()
        return {"type": "http.disconnect"}

    async def send(frame):
        frames.append(frame)

    async def release():
        events.append("released")

    response = ChatSSEResponse(body(), on_close=release)
    scope = {"type": "http", "asgi": {"spec_version": spec_version}}
    serving = asyncio.create_task(response(scope, receive, send))
    try:
        async with asyncio.timeout(3):
            await pulling.wait()
            peer_left.set()
            await serving
    finally:
        if not serving.done():
            serving.cancel()
        await asyncio.gather(serving, return_exceptions=True)
    assert events == ["body drained", "released"]
    assert any(b"preview" in f.get("body", b"") for f in frames)
    assert all(b"turn_end" not in f.get("body", b"") for f in frames)
