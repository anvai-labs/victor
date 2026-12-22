# Copyright 2026 Vijaykumar Singh <vijay@anvaiops.com>
#
# Licensed under the Apache License, Version 2.0 (the "License").

"""Deliver a streaming ACT's chunks from inside a graph node.

A graph node returns one state, so it cannot yield the chunks its turn produces.
The bridge runs the graph beside the consumer and merges both sources in order:
chunks as ACT produces them, and node events as nodes complete.
"""

from __future__ import annotations

import asyncio
import contextvars
from types import SimpleNamespace
from typing import Any, AsyncIterator, Literal, Optional, Tuple

from victor.core.async_utils import aclosing_if_supported
from victor.framework.loop.guards import LoopGuards

BridgeItem = Tuple[Literal["chunk", "event"], Any]

_END: Any = object()


class StreamingActBridge:
    """Run one loop's ACT turns through a streaming port, for one consumer."""

    def __init__(self, port: Any) -> None:
        self._port = port
        self._items: asyncio.Queue[Any] = asyncio.Queue()
        self._taken = asyncio.Event()
        self._turns = 0
        self._error: Optional[BaseException] = None

    async def execute(self, state: Any) -> Any:
        """Run one ACT turn, delivering its chunks, and return its ``TurnResult``."""
        self._turns += 1
        outcome = SimpleNamespace(turn_result=None)
        try:
            async with aclosing_if_supported(
                self._port.stream_turn_act(
                    query=state.query,
                    state=state.context or {},
                    perception=state.perception,
                    plan=state.plan,
                    turn_index=self._turns,
                    outcome=outcome,
                )
            ) as chunks:
                async for chunk in chunks:
                    await self._deliver("chunk", chunk)
        except asyncio.CancelledError:
            raise
        except BaseException as error:
            # The graph reports a failed node as text. Keep the original so callers
            # still see its type, including approval pauses (a BaseException).
            self._error = error
            raise
        return outcome.turn_result

    async def merge(self, events: AsyncIterator[Any], guards: LoopGuards) -> AsyncIterator[Any]:
        """Yield ``("chunk", chunk)`` and ``("event", event)`` in the order they occur.

        The graph advances only when the consumer asks for the next item, so a
        consumer that stops after a chunk also stops the work behind it.
        """

        async def pump() -> None:
            async with aclosing_if_supported(events) as stream:
                async for event in stream:
                    await self._deliver("event", event)

        # Share the consumer's context, as a plain async generator would: the turn id
        # and run guards set on either side stay visible to the other.
        current = asyncio.current_task()
        context = current.get_context() if current is not None else contextvars.copy_context()
        task = asyncio.get_running_loop().create_task(pump(), context=context)
        task.add_done_callback(lambda _task: self._items.put_nowait(_END))
        try:
            while True:
                item = await guards.run(self._items.get)
                if item is _END:
                    break
                yield item
                self._taken.set()
            if self._error is not None:
                raise self._error
            await task
        finally:
            if not task.done():
                task.cancel()
                await asyncio.wait({task})
            if not task.cancelled():
                task.exception()  # retrieved: reported above or superseded by our exit

    async def _deliver(self, kind: Literal["chunk", "event"], payload: Any) -> None:
        self._taken.clear()
        self._items.put_nowait((kind, payload))
        await self._taken.wait()
