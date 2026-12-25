"""Review-only ASGI experiments for an admitted claim, not a session implementation."""

import asyncio

import pytest

from victor.integrations.api.chat_sse_response import ChatSSEResponse


@pytest.mark.parametrize("request_owns_unadopted_claim", [False, True])
async def test_cancellation_after_response_construction_before_adoption(
    request_owns_unadopted_claim,
):
    prepared = asyncio.Event()
    adoption = asyncio.Event()
    trace = []

    async def body():
        trace.append("dispatch")
        yield "data: fixture\n\n"

    async def release(owner):
        await asyncio.sleep(0)
        trace.append(f"release:{owner}")

    async def response_release():
        await release("response")

    async def receive():
        await asyncio.Event().wait()

    async def send(_frame):
        trace.append("send")

    async def app():
        trace.append("claim")
        response = ChatSSEResponse(body(), on_close=response_release)
        adopted = False
        try:
            prepared.set()
            await adoption.wait()
            # No await between transferring responsibility and entering the response.
            adopted = True
            await response({"type": "http"}, receive, send)
        finally:
            if request_owns_unadopted_claim and not adopted:
                await release("request")

    serving = asyncio.create_task(app())
    try:
        async with asyncio.timeout(3):
            await prepared.wait()
            serving.cancel()
            with pytest.raises(asyncio.CancelledError):
                await serving
    finally:
        if not serving.done():
            serving.cancel()
        await asyncio.gather(serving, return_exceptions=True)
    # In the response-only design the existing hook is unreachable: no ASGI
    # send or dispatch ran, but the trace is missing a release.
    expected = ["claim", "release:request"] if request_owns_unadopted_claim else ["claim"]
    assert trace == expected


@pytest.mark.parametrize("fail_first_send", [False, True])
async def test_adopted_response_owns_the_release_even_if_first_send_fails(fail_first_send):
    trace = ["claim"]
    adopted = False

    async def body():
        trace.append("dispatch")
        yield "data: fixture\n\n"

    async def release():
        await asyncio.sleep(0)
        trace.append("release:response")

    async def receive():
        await asyncio.Event().wait()

    async def send(frame):
        if frame["type"] == "http.response.start":
            trace.append("first_send")
            if fail_first_send:
                raise BrokenPipeError("fixture")

    response = ChatSSEResponse(body(), on_close=release)
    try:
        adopted = True
        async with asyncio.timeout(3):
            await response({"type": "http", "asgi": {"spec_version": "2.4"}}, receive, send)
    finally:
        if not adopted:
            trace.append("release:request")
    expected = ["claim", "first_send"]
    if not fail_first_send:
        expected.append("dispatch")
    assert trace == [*expected, "release:response"]
