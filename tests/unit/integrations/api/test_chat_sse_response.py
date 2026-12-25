"""Task lifetime when the server or peer interrupts a request-owned response."""

from __future__ import annotations

import asyncio

import pytest
from anyio import create_task_group

from victor.integrations.api.chat_sse_response import ChatSSEResponse


async def test_server_cancellation_awaits_cleanup_outside_level_cancellation():
    pulling = asyncio.Event()
    cleanup_order = []

    async def chunks():
        try:
            pulling.set()
            await asyncio.Event().wait()
            yield "unreachable"
        finally:
            await asyncio.sleep(0)
            cleanup_order.append("turn")

    async def receive():
        await asyncio.Event().wait()

    async def send(_message):
        pass

    async def release():
        await asyncio.sleep(0)
        cleanup_order.append("lease")

    response = ChatSSEResponse(chunks(), on_close=release)
    async with asyncio.timeout(5), create_task_group() as group:
        group.start_soon(response, {"type": "http"}, receive, send)
        await pulling.wait()
        group.cancel_scope.cancel()

    assert cleanup_order == ["turn", "lease"]


async def test_disconnected_send_does_not_hide_an_error_in_body_cleanup():
    async def chunks():
        try:
            yield "fixture frame"
        finally:
            await asyncio.sleep(0)
            raise RuntimeError("fixture cleanup failed")

    async def receive():
        await asyncio.Event().wait()

    async def send(message):
        if message["type"] == "http.response.body":
            raise BrokenPipeError("fixture disconnected")

    response = ChatSSEResponse(chunks())
    async with asyncio.timeout(5):
        with pytest.raises(RuntimeError, match="fixture cleanup failed"):
            await response({"type": "http"}, receive, send)
