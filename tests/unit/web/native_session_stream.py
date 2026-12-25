"""Versioned output and one request-to-response adoption transition, fixture only."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncGenerator, AsyncIterator, Callable, Coroutine
from dataclasses import dataclass
from typing import Any, Literal, TypeVar

from anyio import CancelScope
from starlette.types import Message, Receive, Scope, Send

from victor.integrations.api.chat_sse_response import ChatSSEResponse
from web.server.session_store import InMemorySessionStore, SessionMutationLease

_T = TypeVar("_T")
Outcome = Literal["succeeded", "failed", "cancelled", "unknown"]
_OUTCOMES = {"succeeded", "failed", "cancelled", "unknown"}
_MAX_SOURCE_EVENTS = 1024
_CHECKPOINT_INTERVAL = 32


@dataclass(frozen=True, slots=True)
class Content:
    text: str


@dataclass(frozen=True, slots=True)
class End:
    outcome: Outcome


async def finish(task: asyncio.Task[_T]) -> _T:
    """Wait for accepted cleanup without forwarding repeated requester cancellation."""
    cancelled = None
    with CancelScope(shield=True):
        while not task.done():
            try:
                await asyncio.wait((task,))
            except asyncio.CancelledError as exc:
                cancelled = exc
    result = task.result()
    if cancelled is not None:
        raise cancelled
    return result


async def cleanup(work: Coroutine[Any, Any, _T]) -> _T:
    return await finish(asyncio.create_task(work))


@dataclass(slots=True)
class RequestClaim:
    store: InMemorySessionStore
    lease: SessionMutationLease | None = None

    async def release_unadopted(self) -> None:
        if self.lease is not None:
            await cleanup(self.store.release_mutation(self.lease))

    def adopt(self) -> SessionMutationLease:
        lease = self.lease
        if lease is None:
            raise RuntimeError("response needs an unadopted request claim")
        self.lease = None
        return lease


def _frame(**payload: str) -> str:
    return (
        "data: "
        + json.dumps({"v": 2, **payload}, ensure_ascii=False, separators=(",", ":"))
        + "\n\n"
    )


@dataclass(slots=True)
class TurnProgress:
    in_runtime: bool = False
    cleanup_confirmed: bool = True


async def frames(
    source_factory: Callable[[], AsyncGenerator[Content | End, None]],
    authorized: Callable[[], bool],
    progress: TurnProgress,
) -> AsyncIterator[str]:
    """Never synthesize success on exhaustion or leak an internal event/exception."""
    # Sending headers can suspend. Recheck before calling the runtime even
    # if the request was authorized when the mutation was admitted.
    if not authorized():
        return
    outcome: Outcome = "unknown"
    remaining = 256 * 1024 - 128  # Leave budget for one terminal.
    source = None
    try:
        source = source_factory()
        for index in range(_MAX_SOURCE_EVENTS):
            # Empty observations consume work even when they do not write
            # any bytes. A hot iterator may finish an await synchronously.
            if index and index % _CHECKPOINT_INTERVAL == 0:
                await asyncio.sleep(0)
            if not authorized():
                return
            progress.in_runtime = True
            try:
                event = await anext(source)
            except StopAsyncIteration:
                break
            except (Exception, asyncio.CancelledError):
                progress.cleanup_confirmed = False
                raise
            finally:
                progress.in_runtime = False
            if isinstance(event, End):
                if event.outcome in _OUTCOMES:
                    outcome = event.outcome
                break
            if isinstance(event, Content) and event.text:
                if len(event.text) > 32 * 1024:
                    break
                record = _frame(event="content", content=event.text)
                size = len(record.encode("utf-8"))
                if size > 32 * 1024 or size > remaining:
                    break
                remaining -= size
                yield record
    except Exception:
        outcome = "unknown"
    finally:
        if source is not None:
            progress.in_runtime = True
            try:
                await source.aclose()
            except (Exception, asyncio.CancelledError):
                progress.cleanup_confirmed = False
                outcome = "unknown"
            finally:
                progress.in_runtime = False
    yield _frame(event="turn_end", outcome=outcome)


class OwnedFixtureResponse(ChatSSEResponse):
    """Use the existing ASGI sender/close owner without handing it raw caller cancellation."""

    def __init__(
        self,
        content: AsyncIterator[str],
        claim: RequestClaim,
        revoked: asyncio.Event,
        budget: float,
        progress: TurnProgress,
    ) -> None:
        lease = claim.lease
        if lease is None:
            raise RuntimeError("no response claim")

        async def release() -> None:
            if progress.cleanup_confirmed:
                await claim.store.release_mutation(lease)
            else:
                await claim.store.quarantine_mutation(lease)

        super().__init__(content, headers={"Cache-Control": "no-store"}, on_close=release)
        self._claim = claim
        self._lease = lease
        self._progress = progress
        self._revoked = revoked
        self._budget = budget

    def _cancel_sender(self, sender: asyncio.Task[None]) -> None:
        self._lease.stop_requested.set()
        if not self._progress.in_runtime:
            super()._cancel_sender(sender)
        # The source sees the stop event. Never raw-cancel a pull that might
        # already be inside its finalizer, or an explicit close in progress.

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        lease = self._claim.adopt()

        async def interruptible_receive() -> Message:
            incoming = asyncio.ensure_future(receive())
            stopped = asyncio.create_task(lease.stop_requested.wait())
            revoked = asyncio.create_task(self._revoked.wait())
            tasks = (incoming, stopped, revoked)
            try:
                await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
                if lease.stop_requested.is_set() or self._revoked.is_set():
                    return {"type": "http.disconnect"}
                return incoming.result()
            finally:
                for task in tasks:
                    if not task.done():
                        task.cancel()
                await asyncio.gather(*tasks, return_exceptions=True)

        async def authorized_send(message: Message) -> None:
            if lease.stop_requested.is_set() or self._revoked.is_set():
                raise BrokenPipeError("fixture delivery stopped")
            await send(message)

        sender = asyncio.create_task(
            super().__call__(scope, interruptible_receive, authorized_send)
        )
        try:
            async with asyncio.timeout(self._budget):
                await asyncio.shield(sender)
        except TimeoutError:
            lease.stop_requested.set()
            await finish(sender)
        except asyncio.CancelledError:
            lease.stop_requested.set()
            await finish(sender)
            raise
