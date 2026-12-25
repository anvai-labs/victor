# Copyright 2026 Vijaykumar Singh <vijay@anvaiops.com>
#
# Licensed under the Apache License, Version 2.0 (the "License").

"""Show a reply while the model writes it, for an app that asked (FEP-0053).

Each attempt at a reply has its own id. What arrives while it is open is provisional;
the text that closes it is the one that counts and the one that is stored. A retry
closes the attempt it replaces as failed, so an app never joins the two.
"""

from __future__ import annotations

import asyncio
import uuid
from typing import Any, AsyncIterator, Coroutine, List, Optional, Tuple

from victor.core.completion_markers import ACTIVE_COMPLETION_MARKERS
from victor.core.provider_messages import (
    REPLY_METADATA_KEY,
    VERBATIM_METADATA_KEY,
    StreamChunk,
)


def may_show_live(settings: Any, delivery: Any, governance: Any, user_message: str) -> bool:
    """Whether this turn's reply may leave before it is complete.

    A reply policy decides first and no setting overrides it. Text that is still
    cleaned up afterwards, or cut down to an exact answer, has to wait as well.
    """
    from victor.config.agentic_loop_settings import AgenticLoopSettings, LiveReplies
    from victor.core.task.direct_response import classify_direct_response_prompt

    config = getattr(settings, "agentic_loop", None)
    return (
        not governance.holds_response()
        and delivery.keeps_text
        and isinstance(config, AgenticLoopSettings)
        and config.live_replies is LiveReplies.AUTO
        and not classify_direct_response_prompt(user_message or "").is_exact_response
    )


def reply_was_cut_off(stream_ctx: Any) -> bool:
    """Whether the provider stopped before the model reached the end of its reply."""
    from victor.providers.tool_call_reader import is_cut_off

    return is_cut_off(getattr(stream_ctx, "last_stop_reason", None))


async def close_open_replies(chunks: AsyncIterator[StreamChunk]) -> AsyncIterator[StreamChunk]:
    """Give every reply that starts its end, however the run stops.

    A cancelled, timed out or failed turn cannot close its own reply, but the run still
    has something to say afterwards.
    """
    open_id: Optional[str] = None

    def void() -> StreamChunk:
        end = {"event": "end", "id": open_id, "outcome": "failed"}
        return StreamChunk(metadata={REPLY_METADATA_KEY: end})

    try:
        async for chunk in chunks:
            metadata = chunk.metadata or {}
            reply = metadata.get(REPLY_METADATA_KEY)
            if isinstance(reply, dict):
                if reply["event"] == "start":
                    if open_id is not None:
                        yield void()
                    open_id = reply["id"]
                elif reply["event"] == "end":
                    open_id = None
            elif open_id is not None and (chunk.content or "agentic_loop_success" in metadata):
                yield void()
                open_id = None
            yield chunk
    except Exception:
        if open_id is not None:
            yield void()
        raise
    if open_id is not None:
        yield void()


class _MarkerHold:
    """Keep back a line that is, or may become, a completion marker."""

    def __init__(self) -> None:
        self._line = ""  # the current line, as far as it is held
        self._passing = False  # the current line is known to be ordinary text

    def feed(self, text: str) -> str:
        out = []
        for piece in text.splitlines(keepends=True):
            if self._passing:
                out.append(piece)
            else:
                self._line += piece
                start = self._line.lstrip().upper()
                if any(start.startswith(marker) for marker in ACTIVE_COMPLETION_MARKERS):
                    pass  # never shown early; the closing text carries its message
                elif piece.endswith("\n") or not any(
                    marker.startswith(start) for marker in ACTIVE_COMPLETION_MARKERS
                ):
                    out.append(self._line)
                    self._line, self._passing = "", True
            if piece.endswith("\n"):
                self._line, self._passing = "", False
        return "".join(out)


class LiveReply:
    """The reply of one turn, across its attempts."""

    def __init__(self) -> None:
        self._chunks: asyncio.Queue[Optional[Tuple[StreamChunk, asyncio.Event]]] = asyncio.Queue()
        self._id: Optional[str] = None
        self._replaces: Optional[str] = None
        self._hold = _MarkerHold()

    @property
    def is_open(self) -> bool:
        """Whether part of a reply is showing that has not been closed."""
        return self._id is not None

    async def begin_attempt(self) -> None:
        """The provider is asked (again); what an earlier attempt showed is void."""
        if self._id is not None:
            self._replaces = self._id
            await self._send(self.close("failed"))
        self._hold = _MarkerHold()

    async def push(self, chunk: StreamChunk) -> None:
        """Show what one provider chunk adds, once the reader has taken it."""
        reasoning = (chunk.metadata or {}).get("reasoning_content")
        text = self._hold.feed(chunk.content) if chunk.content else ""
        if reasoning:
            await self._show(reasoning_content=str(reasoning))
        if text:
            await self._show(text)

    async def _show(self, content: str = "", **metadata: Any) -> None:
        if self._id is None:
            self._id = uuid.uuid4().hex
            start = {"event": "start", "id": self._id}
            if self._replaces is not None:
                start["replaces"] = self._replaces
            await self._send(StreamChunk(metadata={REPLY_METADATA_KEY: start}))
        metadata[REPLY_METADATA_KEY] = {"event": "delta", "id": self._id}
        metadata[VERBATIM_METADATA_KEY] = True
        await self._send(StreamChunk(content=content, metadata=metadata))

    def close(
        self, outcome: str, content: Optional[str] = None, chunk: Optional[StreamChunk] = None
    ) -> StreamChunk:
        """End the open attempt; ``chunk`` is the whole-reply chunk this one stands for."""
        end = {"event": "end", "id": self._id, "outcome": outcome}
        if content is not None:
            end["content"] = content
        self._id = None
        if chunk is None:
            return StreamChunk(metadata={REPLY_METADATA_KEY: end})
        metadata = {**(chunk.metadata or {}), REPLY_METADATA_KEY: end}
        return chunk.model_copy(update={"content": "", "metadata": metadata})

    async def _send(self, chunk: StreamChunk) -> None:
        taken = asyncio.Event()
        self._chunks.put_nowait((chunk, taken))
        await taken.wait()

    async def run(
        self, turn: Coroutine[Any, Any, Any], result: List[Any]
    ) -> AsyncIterator[StreamChunk]:
        """Run ``turn``, yield what it shows, and append its return value to ``result``.

        The turn runs in the reader's context and only while the reader waits for the
        next chunk. Closing this iterator stops the turn before it returns.
        """
        current = asyncio.current_task()
        # Built directly: a task factory may start tasks at once (Textual's does), inside
        # the context that is still in use here.
        task = asyncio.Task(
            turn,
            loop=asyncio.get_running_loop(),
            context=current.get_context() if current is not None else None,
        )
        task.add_done_callback(lambda _task: self._chunks.put_nowait(None))
        try:
            while (item := await self._chunks.get()) is not None:
                chunk, taken = item
                yield chunk
                taken.set()
            result.append(await task)
        finally:
            if not task.done():
                task.cancel()
                await asyncio.wait({task})
            if not task.cancelled():
                task.exception()  # retrieved: raised above or superseded by our exit
