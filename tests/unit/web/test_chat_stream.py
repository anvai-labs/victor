"""ASGI disconnect behavior of the repo-local web service's chat route."""

from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace

import pytest
from anyio import create_task_group
from httpx import ASGITransport, AsyncClient

from web.server.session_store import InMemorySessionStore, SessionLimitReached, WebSession


@pytest.fixture
def web_app(monkeypatch):
    from web.server import main

    store = InMemorySessionStore(max_sessions=4)
    monkeypatch.setattr(main, "API_KEY", "web-test-key")
    monkeypatch.setattr(main, "SESSION_STORE", store)
    return main.app, store


def _scope(spec_version):
    return {
        "type": "http",
        "asgi": {"version": "3.0", "spec_version": spec_version},
        "http_version": "1.1",
        "scheme": "http",
        "method": "POST",
        "path": "/chat/stream",
        "query_string": b"",
        "headers": [
            (b"content-type", b"application/json"),
            (b"authorization", b"Bearer web-test-key"),
        ],
        "client": ("127.0.0.1", 12345),
        "server": ("test", 80),
    }


@pytest.mark.parametrize("spec_version", ["2.3", "2.4"])
@pytest.mark.parametrize("stage", ["headers", "body_send", "model_pull"])
async def test_disconnect_releases_only_its_connection_after_draining(web_app, spec_version, stage):
    app, store = web_app
    entered = asyncio.Event()
    peer_left = asyncio.Event()
    cleanup_started = asyncio.Event()
    release_cleanup = asyncio.Event()
    cleaned = asyncio.Event()
    model_called = False
    request_sent = False
    frames = []

    class Agent:
        async def stream(self, _message):
            nonlocal model_called
            model_called = True
            try:
                if stage == "model_pull":
                    entered.set()
                    await asyncio.Event().wait()
                yield SimpleNamespace(event_type="content", content="fixture answer")
            finally:
                cleanup_started.set()
                await release_cleanup.wait()
                cleaned.set()

    session = WebSession(session_id="s1", agent=Agent(), connection_count=1)
    await store.add(session)

    async def receive():
        nonlocal request_sent
        if not request_sent:
            request_sent = True
            return {
                "type": "http.request",
                "body": b'{"message":"fixture","session_id":"s1"}',
                "more_body": False,
            }
        if spec_version == "2.4" and stage != "model_pull":
            # Model servers can first report a closed transport via send failure.
            await asyncio.Event().wait()
        await peer_left.wait()
        return {"type": "http.disconnect"}

    async def send(message):
        if stage == "headers" and message["type"] == "http.response.start":
            entered.set()
        elif stage == "body_send" and b"fixture answer" in message.get("body", b""):
            entered.set()
        else:
            frames.append(message.get("body", b""))
            return
        await peer_left.wait()
        if spec_version == "2.4":
            raise BrokenPipeError("fixture peer closed")
        await asyncio.Event().wait()

    request = asyncio.create_task(app(_scope(spec_version), receive, send))
    try:
        async with asyncio.timeout(5):
            await entered.wait()
            assert session.connection_count == 2
            peer_left.set()
            if stage != "headers":
                await cleanup_started.wait()
                assert not request.done()
                assert session.connection_count == 2, "connection released before cleanup"
                release_cleanup.set()
            await request
        assert model_called is (stage != "headers")
        assert cleaned.is_set() is (stage != "headers")
        assert session.connection_count == 1
        assert not any(b"stream_end" in frame for frame in frames)
        assert await store.get("s1") is session
    finally:
        release_cleanup.set()
        if not request.done():
            request.cancel()
        await asyncio.gather(request, return_exceptions=True)


async def test_failed_first_send_releases_new_session_connection(web_app, monkeypatch):
    from web.server import main

    app, store = web_app

    class Agent:
        initialized = False

        async def initialize(self):
            self.initialized = True

    client = Agent()
    monkeypatch.setattr(main, "VictorClient", lambda _config: client)
    request_sent = False
    session_id = None

    async def receive():
        nonlocal request_sent
        if not request_sent:
            request_sent = True
            return {"type": "http.request", "body": b'{"message":"fixture"}', "more_body": False}
        await asyncio.Event().wait()

    async def send(message):
        nonlocal session_id
        assert message["type"] == "http.response.start"
        assert message["status"] == 200
        session_id = dict(message["headers"])[b"x-session-id"].decode()
        created = await store.get(session_id)
        assert created is not None and created.connection_count == 1
        raise BrokenPipeError("fixture peer closed before headers")

    async with asyncio.timeout(5):
        await app(_scope("2.4"), receive, send)
    assert client.initialized
    assert session_id is not None
    session = await store.get(session_id)
    assert session is not None and session.agent is client
    assert session.connection_count == 0


async def test_capacity_race_closes_unadmitted_client(web_app, monkeypatch):
    from web.server import main

    app, store = web_app
    lifecycle = []

    class Agent:
        async def initialize(self):
            lifecycle.append("initialize")

        async def close(self):
            lifecycle.append("close")

    async def reject(_session):
        raise SessionLimitReached("another request took the slot")

    monkeypatch.setattr(main, "VictorClient", lambda _config: Agent())
    monkeypatch.setattr(store, "add", reject)
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as http:
        response = await http.post(
            "/chat/stream",
            json={"message": "fixture"},
            headers={"Authorization": "Bearer web-test-key"},
        )
    assert response.status_code == 429
    assert lifecycle == ["initialize", "close"]
    assert await store.count() == 0


async def test_host_cancellation_during_initialization_closes_unadmitted_client(
    web_app, monkeypatch
):
    from web.server import main

    app, store = web_app
    initializing = asyncio.Event()
    closed = asyncio.Event()

    class Agent:
        async def initialize(self):
            initializing.set()
            await asyncio.Event().wait()

        async def close(self):
            await asyncio.sleep(0)
            closed.set()

    monkeypatch.setattr(main, "VictorClient", lambda _config: Agent())
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as http:

        async def request():
            await http.post(
                "/chat/stream",
                json={"message": "fixture"},
                headers={"Authorization": "Bearer web-test-key"},
            )

        async with asyncio.timeout(5), create_task_group() as group:
            group.start_soon(request)
            await initializing.wait()
            group.cancel_scope.cancel()

    assert closed.is_set()
    assert await store.count() == 0


async def test_stream_auth_and_natural_eof_leave_session_available(web_app):
    app, store = web_app
    messages = []

    class Agent:
        async def stream(self, message):
            messages.append(message)
            yield SimpleNamespace(event_type="content", content="fixture answer")

    session = WebSession(session_id="s1", agent=Agent())
    await store.add(session)
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as http:
        payload = {"message": "fixture", "session_id": "s1"}
        denied = await http.post("/chat/stream", json=payload)
        assert denied.status_code == 401
        assert not messages
        response = await http.post(
            "/chat/stream", json=payload, headers={"Authorization": "Bearer web-test-key"}
        )
    assert response.status_code == 200
    assert response.headers["X-Session-Id"] == "s1"
    assert [json.loads(line[6:])["event"] for line in response.text.splitlines() if line] == [
        "content",
        "stream_end",
    ]
    assert messages == ["fixture"]
    assert session.connection_count == 0
    assert await store.get("s1") is session
