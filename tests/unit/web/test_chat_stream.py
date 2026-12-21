"""ASGI disconnect behavior of the repo-local web service's chat route."""

from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace
from urllib.parse import urlencode

import pytest
from anyio import create_task_group
from fastapi import WebSocketDisconnect
from httpx import ASGITransport, AsyncClient

from web.server.session_store import InMemorySessionStore, SessionScope, WebSession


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


_AUTH = {"Authorization": "Bearer web-test-key"}


async def _websocket(app, frames, *, token=None, on_send=None, messages=(), keyed=True):
    query = urlencode({"session_token": token}).encode() if token else b""
    scope = {
        **_scope("2.4"),
        "type": "websocket",
        "scheme": "ws",
        "path": "/ws",
        "query_string": query,
        "headers": _scope("2.4")["headers"] if keyed else [],
        "subprotocols": [],
    }
    incoming = iter(
        [
            {"type": "websocket.connect"},
            *({"type": "websocket.receive", "text": text} for text in messages),
            {"type": "websocket.disconnect", "code": 1000},
        ]
    )

    async def receive():
        return next(incoming)

    async def send(frame):
        frames.append(frame)
        if on_send is not None:
            await on_send(frame)

    await app(scope, receive, send)


@pytest.mark.parametrize("keyed", [False, True])
@pytest.mark.parametrize("axis", ["principal", "workspace"])
async def test_http_session_routes_use_exact_compatibility_scope(web_app, monkeypatch, keyed, axis):
    from web.server import main

    app, store = web_app
    if not keyed:
        monkeypatch.setattr(main, "API_KEY", None)
    headers = _AUTH if keyed else {}
    calls = []

    class Agent:
        async def stream(self, message):
            calls.append(message)
            yield SimpleNamespace(event_type="content", content=message)

        stream_chat = stream

        async def get_session_metrics(self):
            calls.append("metrics")
            return {"fixture": 1}

    scope = SessionScope(
        "other" if axis == "principal" else "legacy:shared",
        "other" if axis == "workspace" else "legacy:default",
        "out-of-scope",
    )
    outside, _ = await store.add(WebSession(scope.session_id, Agent(), scope=scope))
    inside, _ = await store.add(WebSession("compatible", Agent()))
    async with AsyncClient(
        transport=ASGITransport(app=app), base_url="http://test", headers=headers
    ) as http:

        async def requests(session_id):
            return [
                await http.post("/chat/stream", json={"message": "turn", "session_id": session_id}),
                await http.get(f"/session/{session_id}/metrics"),
                await http.post("/session/token", json={"session_id": session_id}),
            ]

        absent = await requests("missing")
        denied = await requests(outside.session_id)
        assert (
            [(r.status_code, r.json() if r.status_code != 200 else None) for r in denied]
            == [(r.status_code, r.json()) for r in absent]
            == [(404, {"detail": "Session not found"})] * 3
        )
        assert calls == []
        assert outside.connection_count == 0
        assert (await store.get_scoped(scope)) is outside
        streamed, metrics, reissued = await requests(inside.session_id)
        assert streamed.status_code == metrics.status_code == reissued.status_code == 200
        assert streamed.headers["X-Session-Id"] == inside.session_id
        assert metrics.json()["metrics"] == {"fixture": 1}
        assert reissued.json()["session_id"] == inside.session_id
        await _websocket(
            app, [], token=reissued.json()["session_token"], messages=("resumed",), keyed=keyed
        )
        assert inside.connection_count == 0
        assert calls == ["turn", "metrics", "resumed"]

        provisional = await http.post("/session/token", json={})
        assert provisional.status_code == 200
        assert await store.active_count() == await store.count() == 2
        assert not await store.contains(provisional.json()["session_id"])


@pytest.mark.parametrize("keyed", [False, True])
async def test_websocket_resolves_token_session_in_compatibility_scope(web_app, monkeypatch, keyed):
    from web.server import main

    app, store = web_app
    if not keyed:
        monkeypatch.setattr(main, "API_KEY", None)
    calls = []

    class Agent:
        def __init__(self, label):
            self.label = label

        async def initialize(self):
            pass

        async def start_embedding_preload(self):
            pass

        async def stream_chat(self, prompt):
            calls.append((self.label, prompt))
            yield SimpleNamespace(content="fixture")

    scope = SessionScope("other", "legacy:default", "existing-id")
    outside, _ = await store.add(WebSession(scope.session_id, Agent("outside"), scope=scope))
    monkeypatch.setattr(main, "VictorClient", lambda _config: Agent("new"))
    # This test starts after token verification; it exercises only the store lookup.
    token = "fixture-verified-token"
    real_parse = main._parse_session_token
    monkeypatch.setattr(
        main,
        "_parse_session_token",
        lambda value: (scope.session_id, 0) if value == token else real_parse(value),
    )
    frames = []
    await _websocket(app, frames, token=token, messages=("turn",), keyed=keyed)
    assert calls == [("new", "turn")]
    assert outside.connection_count == 0
    new_token = json.loads(frames[2]["text"])["token"]
    new_id, _ = real_parse(new_token)
    assert new_id != scope.session_id
    resumed = []
    await _websocket(app, resumed, token=new_token, messages=("resumed",), keyed=keyed)
    assert calls == [("new", "turn"), ("new", "resumed")]
    assert resumed[1]["text"] == frames[1]["text"]
    active = await store.get(new_id)
    assert active is not None and active.connection_count == 0


@pytest.mark.parametrize("first_ws", [False, True])
async def test_cold_sse_and_websocket_share_capacity_before_construction(
    web_app, monkeypatch, first_ws
):
    from web.server import main

    app, _ = web_app
    store = InMemorySessionStore(max_sessions=2)
    monkeypatch.setattr(main, "SESSION_STORE", store)
    entered = asyncio.Event()
    release = asyncio.Event()
    constructions = []
    prompts = []

    class Agent:
        def __init__(self, _config):
            constructions.append(self)
            self.first = len(constructions) == 1

        async def initialize(self):
            if self.first:
                entered.set()
                await release.wait()

        async def start_embedding_preload(self):
            pass

        async def close(self):
            pass

        async def stream(self, prompt):
            prompts.append(prompt)
            yield SimpleNamespace(event_type="content", content="fixture")

        stream_chat = stream

    active = WebSession(session_id="existing", agent=object.__new__(Agent))
    await store.add(active)
    monkeypatch.setattr(main, "VictorClient", Agent)
    frames = []
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as http:

        async def sse(prompt, session_id=None):
            return await http.post(
                "/chat/stream", json={"message": prompt, "session_id": session_id}, headers=_AUTH
            )

        first = asyncio.create_task(
            _websocket(app, frames, messages=("accepted",)) if first_ws else sse("accepted")
        )
        try:
            async with asyncio.timeout(5):
                await entered.wait()
                # Existing-session work does not need a new slot or a cold-start lock.
                assert (await sse("existing", "existing")).status_code == 200
                assert active.connection_count == 0
                if first_ws:
                    rejected = await sse("rejected")
                    assert rejected.status_code == 429
                else:
                    await _websocket(app, frames, messages=("rejected",))
                    assert [f["type"] for f in frames] == [
                        "websocket.accept",
                        "websocket.send",
                        "websocket.close",
                    ]
                    assert frames[-1]["code"] == 1013
                assert len(constructions) == 1
                release.set()
                response = await first
        finally:
            release.set()
            await asyncio.gather(first, return_exceptions=True)

    if first_ws:
        token = frames[1]["text"].removeprefix("[session] ")
        assert json.loads(frames[2]["text"]) == {"type": "session", "token": token}
        session_id = main._parse_session_token(token)[0]
        reconnected = []
        await _websocket(app, reconnected, token=token, messages=("resumed",))
        assert reconnected[1]["text"] == frames[1]["text"]
        assert [f["text"] for f in reconnected[3:]] == ["fixture", ""]
    else:
        assert response.status_code == 200
        session_id = response.headers["X-Session-Id"]
    session = await store.get(session_id)
    assert session is not None and session.agent is constructions[0]
    assert session.connection_count == 0
    assert prompts == ["existing", "accepted"] + (["resumed"] if first_ws else [])
    assert len(constructions) == 1


async def test_websocket_preload_failure_closes_client_and_does_not_publish(web_app, monkeypatch):
    from web.server import main

    app, store = web_app
    lifecycle = []

    class Agent:
        async def initialize(self):
            lifecycle.append("initialize")

        async def start_embedding_preload(self):
            raise RuntimeError("fixture preload failed")

        async def close(self):
            lifecycle.append("close")

    monkeypatch.setattr(main, "VictorClient", lambda _config: Agent())
    frames = []
    await _websocket(app, frames)
    assert frames[-1]["code"] == 1011
    assert lifecycle == ["initialize", "close"]
    assert await store.count() == 0


@pytest.mark.parametrize("existing", [False, True])
async def test_websocket_first_token_send_failure_releases_claim(web_app, monkeypatch, existing):
    from web.server import main

    app, store = web_app
    token = None
    if existing:
        token = main._issue_session_token("existing")
        session, _ = await store.add(WebSession(session_id="existing", agent=object()))

    def unexpected_client(_config):
        pytest.fail("a failed handshake must not construct a client")

    async def fail_send(frame):
        if frame["type"] == "websocket.send":
            raise WebSocketDisconnect(code=1006)

    monkeypatch.setattr(main, "VictorClient", unexpected_client)
    await _websocket(app, [], token=token, on_send=fail_send)
    assert await store.count() == int(existing)
    if existing:
        assert session.connection_count == 0


@pytest.mark.parametrize("websocket", [False, True])
@pytest.mark.parametrize("repeat_raw_cancel", [False, True])
async def test_host_cancellation_during_initialization_closes_unadmitted_client(
    web_app, monkeypatch, websocket, repeat_raw_cancel
):
    from web.server import main

    app, _ = web_app
    store = InMemorySessionStore(max_sessions=1)
    monkeypatch.setattr(main, "SESSION_STORE", store)
    initializing = asyncio.Event()
    closing = asyncio.Event()
    release_close = asyncio.Event()
    closed = asyncio.Event()
    constructions = []

    class Agent:
        def __init__(self, _config):
            constructions.append(self)

        async def initialize(self):
            if self is constructions[0]:
                initializing.set()
                await asyncio.Event().wait()

        async def stream(self, prompt):
            yield SimpleNamespace(event_type="content", content=prompt)

        async def close(self):
            closing.set()
            await release_close.wait()
            closed.set()

    monkeypatch.setattr(main, "VictorClient", Agent)
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as http:

        async def sse():
            return await http.post("/chat/stream", json={"message": "fixture"}, headers=_AUTH)

        async def request():
            if websocket:
                await _websocket(app, [])
            else:
                await sse()

        async def cancellable_group():
            async with create_task_group() as group:
                group.start_soon(request)
                await initializing.wait()
                group.cancel_scope.cancel()

        cancelled = asyncio.create_task(request() if repeat_raw_cancel else cancellable_group())
        try:
            async with asyncio.timeout(5):
                await initializing.wait()
                if repeat_raw_cancel:
                    cancelled.cancel()
                await closing.wait()
                if repeat_raw_cancel:
                    cancelled.cancel()
                    await asyncio.sleep(0)
                    assert not cancelled.done()
                health = await http.get("/health", headers=_AUTH)
                assert health.json()["active_sessions"] == 0
                assert (await sse()).status_code == 429
                assert len(constructions) == 1
                release_close.set()
                if repeat_raw_cancel:
                    with pytest.raises(asyncio.CancelledError):
                        await cancelled
                else:
                    await cancelled
                assert closed.is_set()
                assert await store.count() == 0
                assert (await sse()).status_code == 200
                assert len(constructions) == 2
        finally:
            release_close.set()
            if not cancelled.done():
                cancelled.cancel()
            await asyncio.gather(cancelled, return_exceptions=True)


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
