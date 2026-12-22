"""ASGI probes shared by the scripted and framework-backed fixture tests."""

import asyncio
import json
from contextlib import asynccontextmanager

import httpx
from fastapi.routing import APIRoute

from .native_session_fixture import LoopbackProfile, create_fixture

BASE = "/v1/workspaces/workspace/sessions"
ORIGIN = "http://127.0.0.1:8031"
KEY = b"fixture_not_a_real_secret_001"
AUTH = [("Authorization", "vIcToRkEy " + KEY.decode())]


@asynccontextmanager
async def system(runtime, *, route_class=APIRoute, timeout=2.0):
    profile = LoopbackProfile("127.0.0.1:8031", "workspace", KEY)
    constructed = []

    def build():
        constructed.append(runtime)
        return runtime

    app = create_fixture(profile, build, capacity=1, budget=timeout, route_class=route_class)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url=ORIGIN) as client:
        yield app, client, profile, constructed


async def open_session(client):
    reply = await client.post(BASE, json={"definition_id": "read-only"}, headers=AUTH)
    assert reply.status_code == 201, reply.text
    assert reply.headers["cache-control"] == "no-store"
    return reply.headers["location"], reply.json()["revision"]


def turn_body(revision, message="read the fixture"):
    return {"expected_revision": revision, "message": message}


async def capture_turn(app, path, revision, *, message="read the fixture", **options):
    return await capture_post(app, f"{path}/turns", turn_body(revision, message), **options)


async def capture_post(app, path, body, *, fail_start=False, after_start=None, disconnect=None):
    request = {"type": "http.request", "body": json.dumps(body).encode()}
    sent = []

    async def receive():
        if request:
            frame = request.copy()
            request.clear()
            return frame
        await (disconnect if disconnect is not None else asyncio.Event()).wait()
        return {"type": "http.disconnect"}

    async def send(frame):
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
