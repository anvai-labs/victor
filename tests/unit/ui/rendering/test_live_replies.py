"""Each display ends with the finished reply, whatever it showed on the way."""

import io
from types import SimpleNamespace

import pytest
from rich.console import Console

from victor.core.provider_messages import REPLY_METADATA_KEY, StreamChunk
from victor.framework._internal import stream_with_events
from victor.framework.events import EventType
from victor.ui.chat_app.event_mapping import RenderKind, map_event, map_wire_event
from victor.ui.rendering.buffered import BufferedRenderer
from victor.ui.rendering.handler import stream_response
from victor.ui.rendering.live_renderer import LiveDisplayRenderer
from victor.ui.rendering.live_replies import RESTARTED_NOTE, live_reply_options
from victor.ui.theme import get_adaptive_theme
from victor.ui.tui.wire_timeline import WireTimelineState


def _event(kind, details, content="", reasoning=None):
    metadata = {REPLY_METADATA_KEY: {"id": "r", **details}}
    if reasoning:
        metadata["reasoning_content"] = reasoning
    return SimpleNamespace(
        type=kind, event_type=kind.value, content=content, metadata=metadata, tool_name=None
    )


def start(**reply):
    return _event(EventType.REPLY_START, {"event": "start", **reply})


def text(content):
    return _event(EventType.CONTENT, {"event": "delta"}, content)


def thought(content):
    return _event(EventType.THINKING, {"event": "delta"}, content, reasoning=content)


def end(content=None, outcome="completed"):
    details = {"event": "end", "outcome": outcome}
    if content is not None:
        details["content"] = content
    return _event(EventType.REPLY_END, details, content or "")


class Recorder(BufferedRenderer):
    """The smallest display that can take text back."""

    shows_live_replies = True

    def replace_reply(self, shown, final):
        self._content_chunks = ["".join(self._content_chunks).removesuffix(shown), final]


class _Agent:
    def __init__(self, events):
        self.events, self.asked = events, None

    async def stream(self, message, *, live_replies=False):
        self.asked = live_replies
        for event in self.events:
            yield event


CASES = {
    "as shown": ([start(), text("a "), text("a "), text("b"), end("a a b")], "a a b"),
    "a marker's message is added": (
        [start(), text("Fixed.\n"), end("Fixed.\nall ok")],
        "Fixed.\nall ok",
    ),
    "a repeat is taken back": ([start(), text("Let me look."), end("")], ""),
    "a retry replaces": (
        [
            start(),
            text("The bu"),
            end(outcome="failed"),
            start(replaces="r"),
            text("The bug"),
            end("The bug"),
        ],
        "The bug",
    ),
    "earlier replies stay": (
        [start(), text("one\n"), end("one\n"), start(), text("tw"), end("three")],
        "one\nthree",
    ),
    "a tag stays text": (
        [start(), text("Use <think> "), text("here"), end("Use <think> here")],
        "Use <think> here",
    ),
}


def _renderers():
    console = Console(file=io.StringIO(), force_terminal=True, width=100)
    return [Recorder(), LiveDisplayRenderer(console)]


@pytest.mark.parametrize("index", [0, 1], ids=["buffered", "live"])
@pytest.mark.parametrize("name", CASES)
async def test_the_terminal_ends_with_the_finished_reply(name, index):
    events, final = CASES[name]
    agent = _Agent(events)

    shown = await stream_response(agent, "q", _renderers()[index])

    assert agent.asked is True
    assert shown.strip() == final


async def test_a_lost_connection_is_mentioned_once():
    renderer = Recorder()
    await stream_response(_Agent(CASES["a retry replaces"][0]), "q", renderer)
    assert renderer.statuses() == [RESTARTED_NOTE]


@pytest.mark.parametrize("hidden", [True, False])
async def test_live_reasoning_keeps_its_spaces_and_repeats(hidden):
    renderer = Recorder(show_reasoning=True)
    pieces = ["so", " ", "so", "\n\n", "good"]
    events = [start(), *map(thought, pieces), text("Done"), end("Done")]

    shown = await stream_response(_Agent(events), "q", renderer, suppress_thinking=hidden)

    assert shown == "Done"
    assert "".join(renderer._reasoning_chunks) == ("" if hidden else "".join(pieces))


async def test_a_display_that_cannot_take_text_back_does_not_ask():
    renderer = BufferedRenderer()
    agent = _Agent([])
    await stream_response(agent, "q", renderer)
    assert agent.asked is False


def test_an_older_client_is_not_given_the_option():
    async def stream(message):
        yield message

    assert live_reply_options(stream) == {}


@pytest.mark.parametrize("name", CASES)
def test_the_log_of_the_textual_app_only_receives_finished_text(name, monkeypatch):
    monkeypatch.setattr(
        "victor.ui.rendering.markdown.render_markdown_with_hooks", lambda text: (text,)
    )
    events, final = CASES[name]
    state, written = WireTimelineState(), []
    for event in events:
        lines = state.advance(map_event(event))
        assert not lines or event.type is not EventType.CONTENT
        written += [line for line in lines if not isinstance(line, str)]

    assert "\n".join(text for (text,) in written) == final
    assert state.live_text() == ""


def test_the_textual_app_can_show_what_has_arrived():
    state = WireTimelineState()
    for event in (start(), thought("hm"), thought(" ok")):
        state.advance(map_event(event))
    assert state.live_text() == "hm ok"
    state.advance(map_event(text("The answer")))
    assert state.live_text() == "The answer"
    lines = state.advance(map_event(end("The answer.")))
    assert "hm ok" in lines[1] and state.live_text() == ""


def test_events_and_wire_events_mean_the_same():
    wire = {"event": "reply_start", "reply_id": "b", "replaces": "a"}
    assert map_wire_event(wire) == map_event(start(replaces="a"))
    wire = {"event": "reply_end", "reply_id": "b", "outcome": "completed", "content": "x"}
    assert map_wire_event(wire) == map_event(end("x"))
    assert map_wire_event(wire).kind is RenderKind.REPLY_END


async def test_the_answer_starts_on_a_line_of_its_own_after_reasoning():
    out = io.StringIO()
    renderer = LiveDisplayRenderer(
        Console(file=out, force_terminal=True, width=60, theme=get_adaptive_theme())
    )
    events = [start(), thought("First thought."), text("The answer"), end("The answer")]

    await stream_response(_Agent(events), "q", renderer)

    after = out.getvalue().split("First thought.")[1]
    assert "\n" in after[: after.index("The answer")]


@pytest.mark.parametrize(
    ("extra", "event"),
    [
        ({"metadata": {"status": "busy"}}, "milestone"),
        ({"metadata": {"reasoning_content": "hm"}}, "thinking"),
        ({"tool_calls": [{"id": "1", "name": "read", "arguments": {}}]}, "tool_call"),
    ],
)
async def test_what_else_the_last_chunk_carries_does_not_repeat_the_reply(extra, event):
    def chunk(text="", *, metadata=None, tool_calls=None, **reply):
        metadata = {**(metadata or {}), REPLY_METADATA_KEY: {"id": "r", **reply}}
        return StreamChunk(content=text, metadata=metadata, tool_calls=tool_calls)

    class Runtime:
        async def stream_chat(self, message, *, live_replies=False):
            yield chunk(event="start")
            yield chunk("Hello", event="delta")
            yield chunk(event="end", outcome="completed", content="Hello", **extra)

    events = [e async for e in stream_with_events(Runtime(), "q", live_replies=True)]
    shown = await stream_response(_Agent(events), "q", Recorder())

    assert shown == "Hello"
    (other,) = [e for e in events if e.type.value == event]
    assert REPLY_METADATA_KEY not in other.metadata


async def test_a_thinking_event_outside_a_live_reply_is_not_part_of_the_answer():
    event = SimpleNamespace(
        type=EventType.THINKING, content="hm", metadata={"reasoning_content": "hm"}, tool_name=None
    )
    renderer = BufferedRenderer(show_reasoning=True)

    assert await stream_response(_Agent([event]), "q", renderer) == ""
    assert renderer._reasoning_chunks == ["hm"]
