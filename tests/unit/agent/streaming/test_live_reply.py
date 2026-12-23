"""Rules of a reply that is shown while it is written."""

import random

import pytest

from victor.agent.streaming.live_reply import LiveReply, _MarkerHold, close_open_replies
from victor.core.completion_markers import ACTIVE_COMPLETION_MARKERS
from victor.core.provider_messages import REPLY_METADATA_KEY, StreamChunk


def _reply(event, reply_id="a", content="", **details):
    details = {"event": event, "id": reply_id, **details}
    return StreamChunk(content=content, metadata={REPLY_METADATA_KEY: details})


def _hold(pieces):
    hold = _MarkerHold()
    return "".join(hold.feed(piece) for piece in pieces)


@pytest.mark.parametrize("marker", ACTIVE_COMPLETION_MARKERS)
def test_a_marker_line_is_held_wherever_it_is_split(marker):
    text = f"Done.\n  {marker.lower()} all good\nNext line\n"
    for cut in range(len(text) + 1):
        assert _hold([text[:cut], text[cut:]]) == "Done.\nNext line\n"


def test_random_splits_do_not_change_the_text_shown():
    rng = random.Random(7)
    parts = ["VICTOR", "_", "VICTOR_TASK_DONE::", " ", "\n", "\r\n", "x", "Vi", "answer ", "::"]
    for _ in range(2000):
        text = "".join(rng.choices(parts, k=12)) + "\n"
        cuts = sorted(rng.choices(range(len(text) + 1), k=4))
        pieces = [text[a:b] for a, b in zip([0, *cuts], [*cuts, len(text)])]
        shown = _hold(pieces).replace("\r", "")
        assert shown == _hold([text]).replace("\r", "")
        # Markers count only at the start of a line; elsewhere they are ordinary text.
        lines = [line.strip().upper() for line in shown.split("\n")]
        assert not any(line.startswith(ACTIVE_COMPLETION_MARKERS) for line in lines)


async def _closed(chunks, error=None):
    async def run():
        for chunk in chunks:
            yield chunk
        if error is not None:
            raise error

    seen = []
    try:
        async for chunk in close_open_replies(run()):
            seen.append(chunk)
    except Exception as raised:
        assert raised is error
    names = []
    for chunk in seen:
        details = (chunk.metadata or {}).get(REPLY_METADATA_KEY)
        names.append((details["event"], details["id"]) if details else chunk.content or "other")
    return names


OPEN = [_reply("start"), _reply("delta", content="x")]
SHOWN = [("start", "a"), ("delta", "a")]


@pytest.mark.parametrize(
    ("then", "error", "expected"),
    [
        ([_reply("end", outcome="completed")], None, [("end", "a")]),
        ([], None, [("end", "a")]),
        ([], ValueError("x"), [("end", "a")]),
        ([StreamChunk(content="[Cancelled]")], None, [("end", "a"), "[Cancelled]"]),
        ([StreamChunk(metadata={"agentic_loop_success": False})], None, [("end", "a"), "other"]),
        # A status line is no reason to give up on the reply.
        (
            [StreamChunk(metadata={"status": "busy"}), _reply("end")],
            None,
            ["other", ("end", "a")],
        ),
        (
            [_reply("start", "b"), _reply("end", "b")],
            None,
            [("end", "a"), ("start", "b"), ("end", "b")],
        ),
    ],
)
async def test_every_reply_gets_one_end(then, error, expected):
    assert await _closed([*OPEN, *then], error) == SHOWN + expected


async def test_other_streams_pass_unchanged():
    assert await _closed([StreamChunk(content="a"), StreamChunk(content="b")]) == ["a", "b"]


async def test_the_result_of_the_turn_is_returned_and_its_error_raised():
    async def turn(live, fail):
        await live.begin_attempt()
        await live.push(StreamChunk(content="hello"))
        if fail:
            raise ValueError("bad")
        return 42

    for fail in (False, True):
        live, result = LiveReply(), []
        try:
            texts = [chunk.content async for chunk in live.run(turn(live, fail), result)]
            assert not fail and texts == ["", "hello"] and result == [42]
        except ValueError:
            assert fail and result == []
        assert live.is_open
