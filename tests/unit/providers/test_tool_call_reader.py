"""One rule for every provider path: a reply with a bad tool call runs none of its calls."""

from __future__ import annotations

import json
import random

import pytest

from victor.providers.tool_call_reader import ToolCallBuffer, finish_tool_calls, parse_arguments


def _call(arguments, name="write", call_id="c1"):
    return {"id": call_id, "name": name, "arguments": arguments}


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ('{"path": "a.py", "nested": {"path": "b"}}', {"path": "a.py", "nested": {"path": "b"}}),
        ({"path": "a.py"}, {"path": "a.py"}),
        ("", {}),
        ("  ", {}),
        (None, {}),
        ("null", {}),
        ("{}", {}),
        ('{"text": "one\ntwo"}', {"text": "one\ntwo"}),  # an unescaped line break is clear
        ('{"text": "caf\u00e9 \U0001f600"}', {"text": "caf\u00e9 \U0001f600"}),
    ],
)
def test_complete_arguments_are_read_unchanged(raw, expected):
    assert parse_arguments(raw) == expected


@pytest.mark.parametrize(
    "raw",
    [
        '{"path":',
        '{"path": "a.py"',
        '{"path": "a.py"} {"path": "b.py"}',
        '{"path": "a.py", "path": "b.py"}',
        '{"edit": {"old": 1, "old": 2}}',
        "{'path': 'a.py'}",
        '{"n": NaN}',
        '["a.py"]',
        '[{"path": "a.py"}]',
        '"a.py"',
        "1e999",
        '{"n": 1e999}',
        "rm -rf build",
        ["a.py"],
        7,
        "[" * 100_000,
    ],
)
def test_other_arguments_are_refused_and_never_repaired(raw):
    with pytest.raises(ValueError):
        parse_arguments(raw)

    (call,) = finish_tool_calls([_call(raw)])
    assert call["_invalid"] is True and call["arguments"] == {}
    assert "'write'" in call["_error"]


def test_one_malformed_call_stops_the_whole_reply():
    good, bad = finish_tool_calls([_call('{"path": "a"}'), _call('{"path":', call_id="c2")])

    assert good["_invalid"] and "another call" in good["_error"]
    assert good["arguments"] == {"path": "a"}  # history still shows what the model asked for
    assert bad["_invalid"] and "complete JSON" in bad["_error"]


@pytest.mark.parametrize("reason", ["length", "max_tokens", "MAX_TOKENS", "content_filter"])
def test_a_cut_off_reply_runs_nothing_even_when_its_calls_look_complete(reason):
    (call,) = finish_tool_calls([_call('{"path": "a"}')], reason)
    assert call["_invalid"] and "cut off" in call["_error"]


@pytest.mark.parametrize("reason", ["tool_calls", "stop", "tool_use", "end_turn", "unknown", None])
def test_a_finished_reply_runs(reason):
    assert finish_tool_calls([_call('{"path": "a"}')], reason) == [_call({"path": "a"})]


def test_a_call_without_a_name_is_reported_but_padding_is_ignored():
    padding = {"id": "", "name": "", "arguments": ""}
    assert finish_tool_calls([padding]) is None
    assert finish_tool_calls([padding, _call("{}")]) == [_call({})]
    (call,) = finish_tool_calls([_call('{"path": "a"}', name="")])
    assert call["_invalid"] and "no tool name" in call["_error"]


def test_where_a_stream_is_split_does_not_change_the_calls():
    rng = random.Random(53)
    raw = json.dumps({"text": 'a "quoted" caf\u00e9 \U0001f600 \\ {"x": 1}', "n": [1, 2]})
    whole = finish_tool_calls([_call(raw), _call(raw, call_id="c2")])
    for _ in range(200):
        buffer = ToolCallBuffer()
        for index, call_id in ((1, "c2"), (0, "c1")):  # calls may arrive interleaved
            buffer.start(index, call_id, "write")
        rest = {0: raw, 1: raw}
        while any(rest.values()):
            index = rng.choice([key for key, text in rest.items() if text])
            size = rng.randint(1, len(rest[index]))
            buffer.append(index, rest[index][:size])
            rest[index] = rest[index][size:]
        assert buffer.finish("tool_calls") == whole


SCRIPTS = [
    ('{"path": "a.py"}', "tool_calls", False),
    ('{"path": "a.py", "path": "b.py"}', "tool_calls", True),
    ('{"path":', "tool_calls", True),
    ('{"path": "a.py"}', "length", True),
]


@pytest.mark.parametrize(("arguments", "reason", "refused"), SCRIPTS)
async def test_streamed_and_whole_replies_agree(arguments, reason, refused):
    from test_sandhi_event_conformance import _Host

    events = [
        {"event": "tool_call_start", "index": 0, "id": "c1", "name": "read"},
        *(
            {"event": "tool_call_arguments_delta", "index": 0, "delta": part}
            for part in (arguments[:5], arguments[5:])
        ),
        {"event": "tool_call_end", "index": 0},
        {"event": "finish", "reason": reason},
    ]
    host = _Host(events)
    host._gateway_overrides = lambda: None
    host._client_protocol = lambda: "chat_completions"
    streamed = [chunk async for chunk in host._sandhi_stream({"model": "m"})][-1]
    whole = host._completion_from_typed(
        {
            "output": {"tool_calls": [{"id": "c1", "name": "read", "arguments": arguments}]},
            "finish_reason": reason,
        },
        "m",
    )

    assert streamed.tool_calls == whole.tool_calls
    assert bool(streamed.tool_calls[0].get("_invalid")) is refused


async def test_done_line_does_not_revive_a_call_that_was_cut_off():
    """The closing line used to resend the unfinished call as if the model had stopped."""
    from victor.providers.base import StreamChunk
    from victor.providers.openai_compat import (
        iter_provider_sse_chunks,
        parse_provider_stream_chunk,
    )

    delta = {"tool_calls": [{"index": 0, "id": "c1", "function": {"name": "write"}}]}
    cut = {"tool_calls": [{"index": 0, "function": {"arguments": '{"path": "a"}'}}]}

    class Response:
        async def aiter_lines(self):
            for choice in (
                {"delta": delta, "finish_reason": None},
                {"delta": cut, "finish_reason": "length"},
            ):
                yield "data: " + json.dumps({"choices": [choice]})
            yield "data: [DONE]"

    chunks = [
        chunk
        async for chunk in iter_provider_sse_chunks(
            Response(),
            lambda data, calls: parse_provider_stream_chunk(
                data, calls, lambda kwargs: StreamChunk(**kwargs)
            ),
            StreamChunk,
        )
    ]
    calls = [call for chunk in chunks for call in chunk.tool_calls or ()]
    assert calls and all(call.get("_invalid") for call in calls)
    assert chunks[-1].stop_reason == "length"
