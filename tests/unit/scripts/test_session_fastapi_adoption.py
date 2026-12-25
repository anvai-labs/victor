"""Fault injection at the actual FastAPI route/response boundary, fixture only."""

import asyncio

import pytest
from fastapi import APIRouter, FastAPI
from fastapi.routing import APIRoute

from victor.integrations.api.chat_sse_response import ChatSSEResponse


@pytest.mark.parametrize(
    "phase,fallback,expected",
    [
        ("pre_adoption", False, ["claim", "returned"]),
        ("pre_adoption", True, ["claim", "returned", "release:request"]),
        ("first_send", True, ["claim", "returned", "adopted", "start", "release:response"]),
        (
            "complete",
            True,
            ["claim", "returned", "adopted", "start", "dispatch", "release:response"],
        ),
    ],
)
async def test_fastapi_handler_return_does_not_prove_response_adoption(phase, fallback, expected):
    trace = []
    owner = None
    returned = asyncio.Event()

    class InjectGap(APIRoute):
        def get_route_handler(self):
            handle = super().get_route_handler()

            async def wrapper(request):
                response = await handle(request)
                trace.append("returned")
                returned.set()
                if phase == "pre_adoption":
                    # The endpoint has constructed/returned its response, but
                    # the actual ASGI response invocation has not happened.
                    await asyncio.Event().wait()
                return response

            return wrapper

    async def release(expected_owner):
        nonlocal owner
        assert owner == expected_owner, "wrong or duplicate release"
        await asyncio.sleep(0)
        trace.append(f"release:{owner}")
        owner = None

    async def response_release():
        await release("response")

    class AdoptingResponse(ChatSSEResponse):
        async def __call__(self, scope, receive, send):
            nonlocal owner
            assert owner == "request"
            owner = "response"
            trace.append("adopted")
            await super().__call__(scope, receive, send)

    async def body():
        trace.append("dispatch")
        yield "data: fixture\n\n"

    router = APIRouter(route_class=InjectGap)

    @router.post("/fixture")
    async def endpoint():
        nonlocal owner
        owner = "request"
        trace.append("claim")
        return AdoptingResponse(body(), on_close=response_release)

    app = FastAPI()
    app.include_router(router)
    scope = {
        "type": "http",
        "asgi": {"version": "3.0", "spec_version": "2.4"},
        "scheme": "http",
        "http_version": "1.1",
        "method": "POST",
        "path": "/fixture",
        "headers": [],
        "query_string": b"",
    }

    async def receive():
        await asyncio.Event().wait()

    async def send(frame):
        if frame["type"] == "http.response.start":
            trace.append("start")
            if phase == "first_send":
                raise BrokenPipeError("fixture first send")

    async def request_task():
        try:
            await app(scope, receive, send)
        finally:
            if fallback and owner == "request":
                await release("request")

    request = asyncio.create_task(request_task())
    try:
        async with asyncio.timeout(3):
            await returned.wait()
            if phase == "pre_adoption":
                request.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await request
            else:
                await request
    finally:
        if not request.done():
            request.cancel()
        await asyncio.gather(request, return_exceptions=True)
    assert trace == expected
    assert owner == (None if fallback else "request")
