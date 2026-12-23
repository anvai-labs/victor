# Copyright 2026 Vijaykumar Singh <vijay@anvaiops.com>
#
# Licensed under the Apache License, Version 2.0 (the "License").

"""Tests for delivering ACT chunks from inside a graph node."""

import asyncio
import contextvars
import threading
from types import SimpleNamespace

import pytest

from victor.agent.approval_pause import ApprovalPause
from victor.framework.agentic_graph.state import create_initial_state
from victor.framework.agentic_graph.streaming_act import StreamingActBridge
from victor.framework.loop.guards import LoopGuards, LoopSpinError, current_guards


class _Port:
    """Yield ``chunks`` for each turn, then raise ``error`` if one is set."""

    def __init__(self, chunks=("a", "b"), error=None, delay=0.0):
        self.chunks, self.error, self.delay = chunks, error, delay
        self.sent, self.turns, self.closed = [], [], False

    async def stream_turn_act(self, *, turn_index, outcome, **_kwargs):
        self.turns.append(turn_index)
        try:
            for chunk in self.chunks:
                self.sent.append(chunk)
                yield chunk
                await asyncio.sleep(self.delay)
            if self.error is not None:
                raise self.error
            outcome.turn_result = SimpleNamespace(turn=turn_index)
        finally:
            self.closed = True


def _graph(bridge, *, turns=1, wrap_errors=True):
    """Stand in for the graph: run ACT, then report the node as complete."""

    async def events():
        for _ in range(turns):
            try:
                # The real graph runs its nodes in a task with a copied context.
                result = await asyncio.create_task(bridge.execute(create_initial_state(query="q")))
            except Exception as error:
                if not wrap_errors:
                    raise
                raise RuntimeError(f"node failed: {error}") from None
            yield result

    return events()


async def _collect(bridge, events, guards=None):
    return [item async for item in bridge.merge(events, guards or LoopGuards())]


async def test_chunks_arrive_before_their_node_event_and_turns_are_numbered():
    port = _Port()
    bridge = StreamingActBridge(port)

    items = await _collect(bridge, _graph(bridge, turns=2))

    assert [kind for kind, _ in items] == ["chunk", "chunk", "event"] * 2
    assert [item.turn for kind, item in items if kind == "event"] == [1, 2]


async def test_the_graph_waits_for_the_consumer():
    """Work behind a chunk must not run ahead of a consumer that may cancel."""
    port = _Port(chunks=("a", "b", "c"))
    bridge = StreamingActBridge(port)
    items = bridge.merge(_graph(bridge), LoopGuards())

    assert await anext(items) == ("chunk", "a")
    await asyncio.sleep(0.02)
    assert port.sent == ["a"]

    await items.aclose()
    assert port.closed


async def test_taking_a_node_event_does_not_release_the_turn():
    """The real graph starts ACT while its previous node event is still undelivered."""
    port = _Port(chunks=("a", "b", "c"))
    bridge = StreamingActBridge(port)

    async def events():
        turn = asyncio.create_task(bridge.execute(create_initial_state(query="q")))
        await asyncio.sleep(0)
        yield "perceive"
        yield await turn

    ahead = []
    async for kind, item in bridge.merge(events(), LoopGuards()):
        await asyncio.sleep(0.01)
        if kind == "chunk" and port.sent[-1] != item:
            ahead.append(item)

    assert port.sent == ["a", "b", "c"]
    assert ahead == []


async def test_a_provider_error_keeps_its_identity():
    """The graph reports failures as text; callers need the original type."""
    error = ValueError("bug")
    bridge = StreamingActBridge(_Port(error=error))

    with pytest.raises(ValueError) as caught:
        await _collect(bridge, _graph(bridge))

    assert caught.value is error


async def test_an_approval_pause_passes_through():
    pause = ApprovalPause(SimpleNamespace(title="run", to_dict=dict))
    bridge = StreamingActBridge(_Port(error=pause))

    with pytest.raises(ApprovalPause) as caught:
        await _collect(bridge, _graph(bridge))

    assert caught.value is pause


async def test_a_graph_error_outside_act_is_raised():
    bridge = StreamingActBridge(_Port())

    async def events():
        yield "perceive"
        raise RuntimeError("evaluate broke")

    with pytest.raises(RuntimeError, match="evaluate broke"):
        await _collect(bridge, events())


async def test_a_cancellation_raised_inside_the_graph_does_not_hang():
    bridge = StreamingActBridge(_Port(error=asyncio.CancelledError()))

    with pytest.raises(asyncio.CancelledError):
        async with asyncio.timeout(5):
            await _collect(bridge, _graph(bridge))


async def test_the_run_deadline_stops_a_stalled_turn():
    port = _Port(delay=30)
    bridge = StreamingActBridge(port)

    with pytest.raises(LoopSpinError):
        async with asyncio.timeout(5):
            await _collect(bridge, _graph(bridge), LoopGuards(total_timeout=0.05))

    assert port.closed


async def test_cancelling_the_consumer_closes_the_turn():
    port = _Port(delay=30)
    bridge = StreamingActBridge(port)
    task = asyncio.create_task(_collect(bridge, _graph(bridge)))
    await asyncio.sleep(0.02)

    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    assert port.closed


async def test_context_is_shared_with_the_consumer():
    """A turn id set by ACT is read by the consumer; guards are visible to ACT."""
    turn_id = contextvars.ContextVar("turn_id", default=None)
    guards = LoopGuards()
    seen = []

    class Port(_Port):
        async def stream_turn_act(self, *, outcome, **_kwargs):
            turn_id.set("t1")
            seen.append(current_guards())
            yield "a"

    bridge = StreamingActBridge(Port())
    await _collect(bridge, _graph(bridge), guards)

    assert turn_id.get() == "t1"
    assert seen == [guards]
    assert current_guards() is None


def test_a_loop_that_starts_tasks_at_once_does_not_hang_the_turn():
    """Textual sets such a task factory; its app then never showed an answer."""
    turn_id = contextvars.ContextVar("turn_id", default=None)
    results = []

    class Port(_Port):
        async def stream_turn_act(self, **kwargs):
            turn_id.set("t1")
            async for chunk in super().stream_turn_act(**kwargs):
                yield chunk

    async def turns():
        asyncio.get_running_loop().set_task_factory(asyncio.eager_task_factory)
        bridge = StreamingActBridge(Port())
        items = await _collect(bridge, _graph(bridge, turns=2))
        results.append(([kind for kind, _ in items], turn_id.get()))

    # In a thread of its own, because the old behaviour never ended.
    def run():
        try:
            asyncio.run(turns())
        except Exception as error:
            results.append(error)

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    thread.join(timeout=10)

    assert not thread.is_alive()
    assert results == [(["chunk", "chunk", "event"] * 2, "t1")]
