"""ASGI probes shared by the scripted and framework-backed fixture tests."""

import asyncio
import json
import socket
from collections.abc import AsyncIterator, Awaitable, Callable, Iterator
from contextlib import asynccontextmanager, contextmanager
from dataclasses import dataclass
from typing import TypedDict, Unpack

import httpx
import uvicorn
from fastapi.routing import APIRoute
from fixtures.session_conformance.reference_receiver import ReferenceReceiver, load_schema
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from .native_session_fixture import ReadOnlyRuntime, create_fixture
from .native_session_profile import LoopbackProfile

BASE = "/v1/workspaces/workspace/sessions"
ORIGIN = "http://127.0.0.1:8031"
KEY = b"fixture_not_a_real_secret_001"
AUTH = [("Authorization", "vIcToRkEy " + KEY.decode())]


@asynccontextmanager
async def system(
    runtime: ReadOnlyRuntime, *, route_class: type[APIRoute] = APIRoute, timeout: float = 2.0
) -> AsyncIterator[tuple[ASGIApp, httpx.AsyncClient, LoopbackProfile, list[ReadOnlyRuntime]]]:
    profile = LoopbackProfile("127.0.0.1:8031", "workspace", KEY)
    constructed: list[ReadOnlyRuntime] = []

    def build() -> ReadOnlyRuntime:
        constructed.append(runtime)
        return runtime

    app = create_fixture(profile, build, capacity=1, budget=timeout, route_class=route_class)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url=ORIGIN) as client:
        yield app, client, profile, constructed


class _LoopbackServer(uvicorn.Server):
    # Uvicorn versions supported by the test extra use one of these two hooks.
    def install_signal_handlers(self) -> None:
        pass

    @contextmanager
    def capture_signals(self) -> Iterator[None]:
        yield


async def _start(server: uvicorn.Server, serving: asyncio.Task[None]) -> None:
    async with asyncio.timeout(10):
        while not server.started:
            if serving.done():
                serving.result()
                raise RuntimeError("fixture server exited before startup")
            await asyncio.sleep(0.01)


@asynccontextmanager
async def wire_system(
    build: Callable[[], ReadOnlyRuntime],
    *,
    budget: float = 20.0,
    before_turn_eof: Callable[[], Awaitable[None]] | None = None,
) -> AsyncIterator[tuple[httpx.AsyncClient, list[str], asyncio.Event]]:
    """Real local HTTP/1.1 with the test fixture's lifespan; no proxy or WS."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
        listener.bind(("127.0.0.1", 0))
        authority = f"127.0.0.1:{listener.getsockname()[1]}"
        profile = LoopbackProfile(authority, "workspace", KEY)
        app = create_fixture(profile, build, capacity=1, budget=budget)
        post_turns: list[str] = []
        turn_returned = asyncio.Event()

        async def observed(scope: Scope, receive: Receive, send: Send) -> None:
            if scope["type"] != "http" or not (
                scope["method"] == "POST" and scope["path"].endswith("/turns")
            ):
                await app(scope, receive, send)
                return
            post_turns.append(scope["path"])

            async def observed_send(message: Message) -> None:
                if (
                    before_turn_eof is not None
                    and message["type"] == "http.response.body"
                    and not message.get("more_body", False)
                ):
                    await before_turn_eof()
                await send(message)

            try:
                await app(scope, receive, observed_send)
            finally:
                turn_returned.set()

        server = _LoopbackServer(
            uvicorn.Config(
                observed,
                http="h11",
                lifespan="on",
                ws="none",
                proxy_headers=False,
                access_log=False,
                log_level="warning",
                timeout_graceful_shutdown=5,
            )
        )
        serving = asyncio.create_task(server.serve(sockets=[listener]))
        try:
            await _start(server, serving)
            async with httpx.AsyncClient(
                base_url=f"http://{authority}", trust_env=False, timeout=15
            ) as client:
                yield client, post_turns, turn_returned
        finally:
            server.should_exit = True
            await asyncio.wait_for(serving, 10)
            if server.lifespan.shutdown_failed:
                raise RuntimeError("fixture server did not confirm lifespan shutdown")


@dataclass(frozen=True)
class ObservedStream:
    outcome: str
    transport: str
    data: bytes


async def observe_body(
    response: httpx.Response, *, seconds: float = 10, max_bytes: int = 256 * 1024
) -> ObservedStream:
    """Read one open response. The caller owns its HTTP context and any next action."""
    assert response.status_code == 200
    assert response.headers["content-type"].partition(";")[0] == "text/event-stream"
    assert "content-encoding" not in response.headers
    receiver = ReferenceReceiver(load_schema(), limit=32 * 1024)
    data = bytearray()
    transport = "eof"
    try:
        async with asyncio.timeout(seconds):
            async for chunk in response.aiter_raw():
                remaining = max_bytes - len(data)
                prefix = chunk[:remaining]
                data.extend(prefix)
                receiver.feed(prefix)
                if len(chunk) > remaining:
                    transport = "byte_limit"
                    break
                # A hot source may deliver multiple chunks without suspending.
                await asyncio.sleep(0)
    except (TimeoutError, httpx.TimeoutException):
        transport = "deadline"
    except httpx.RemoteProtocolError as exc:
        # Test witness for HTTPX's h11 mapping, not a portable error contract.
        transport = (
            "incomplete_chunked"
            if response.headers.get("transfer-encoding", "").lower() == "chunked"
            and str(exc).endswith("(incomplete chunked read)")
            else "transport_error"
        )
    except httpx.TransportError:
        transport = "transport_error"
    return ObservedStream(receiver.finish(), transport, bytes(data))


async def open_session(client: httpx.AsyncClient) -> tuple[str, str]:
    reply = await client.post(BASE, json={"definition_id": "read-only"}, headers=AUTH)
    assert reply.status_code == 201, reply.text
    assert reply.headers["cache-control"] == "no-store"
    return reply.headers["location"], reply.json()["revision"]


def turn_body(revision: str, message: str = "read the fixture") -> dict[str, str]:
    return {"expected_revision": revision, "message": message}


class _CaptureOptions(TypedDict, total=False):
    fail_start: bool
    after_start: Callable[[], None]
    disconnect: asyncio.Event


async def capture_turn(
    app: ASGIApp,
    path: str,
    revision: str,
    *,
    message: str = "read the fixture",
    **options: Unpack[_CaptureOptions],
) -> list[Message]:
    return await capture_post(app, f"{path}/turns", turn_body(revision, message), **options)


async def capture_post(
    app: ASGIApp,
    path: str,
    body: dict[str, str],
    *,
    fail_start: bool = False,
    after_start: Callable[[], None] | None = None,
    disconnect: asyncio.Event | None = None,
) -> list[Message]:
    request: Message = {"type": "http.request", "body": json.dumps(body).encode()}
    sent: list[Message] = []

    async def receive() -> Message:
        if request:
            frame = dict(request)
            request.clear()
            return frame
        await (disconnect if disconnect is not None else asyncio.Event()).wait()
        return {"type": "http.disconnect"}

    async def send(frame: Message) -> None:
        if fail_start and frame["type"] == "http.response.start":
            raise BrokenPipeError("fixture")
        sent.append(frame)
        if after_start and frame["type"] == "http.response.start":
            after_start()

    await app(
        {
            "type": "http",
            "asgi": {"version": "3.0", "spec_version": "2.4"},
            "http_version": "1.1",
            "scheme": "http",
            "method": "POST",
            "client": ("127.0.0.1", 12345),
            "path": path,
            "headers": [
                (b"host", b"127.0.0.1:8031"),
                (b"authorization", AUTH[0][1].encode()),
                (b"content-type", b"application/json"),
            ],
            "query_string": b"",
        },
        receive,
        send,
    )
    return sent
