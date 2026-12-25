"""Qualify the five session modes through the public client and real file tools."""

import asyncio
from collections import deque
from contextlib import aclosing
from copy import deepcopy

import pytest

from .streaming.parity_harness import ScriptedProvider, TurnScript
from victor.agent.services.protocols import ChatServiceProtocol
from victor.config.settings import ProfileConfig, ProjectPaths, Settings
from victor.core.container import get_container
from victor.framework.session_config import ProviderOverrideConfig, SessionConfig
from victor.framework.session_runner import FrameworkSessionRunner
from victor.providers.registry import ProviderRegistry


class ModeProbeProvider(ScriptedProvider):
    """Return deterministic calls and record what comes back to the model."""

    def __init__(self, turns, *, first_turn_barrier=None):
        super().__init__(turns)
        self.tool_messages = []
        self.first_turn_barrier = first_turn_barrier

    async def _observe(self, messages):
        if self.turn_index == 0 and self.first_turn_barrier is not None:
            await self.first_turn_barrier.wait()
        self.tool_messages.extend(message.content for message in messages if message.role == "tool")

    async def chat(self, messages, **kwargs):
        await self._observe(messages)
        response = await super().chat(messages, **kwargs)
        response.model = "gpt-4o-mini"
        return response

    async def stream(self, messages, **kwargs):
        await self._observe(messages)
        async for chunk in super().stream(messages, **kwargs):
            yield chunk


def _turn(identifier, name, **arguments):
    return TurnScript(tool_calls=[{"id": identifier, "name": name, "arguments": arguments}])


@pytest.fixture
def local_runners(tmp_path, monkeypatch):
    providers = deque()

    def create_provider(name, **kwargs):
        assert name == "openai", "unexpected provider route in offline qualification"
        return providers.popleft()

    monkeypatch.setattr(ProviderRegistry, "create", staticmethod(create_provider))
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("victor.config.settings._current_project_paths", ProjectPaths(tmp_path))
    settings = Settings(
        working_directory=str(tmp_path),
        analytics_enabled=False,
        use_semantic_tool_selection=False,
        preload_embeddings=False,
        conversation_memory_enabled=False,
        conversation_embeddings_enabled=False,
        tool_cache_enabled=False,
        chat_max_iterations=8,
    )
    settings.mcp.mcp_enabled = False
    profile = ProfileConfig(provider="openai", model="gpt-4o-mini", api_key="offline-fixture")
    monkeypatch.setattr(Settings, "load_profiles", lambda self: {"default": profile.model_copy()})
    monkeypatch.setattr("victor.config.settings.load_settings", lambda **kwargs: deepcopy(settings))

    def runner_for(mode, provider, *, stream):
        providers.append(provider)
        runner = FrameworkSessionRunner(
            settings,
            SessionConfig(
                planning_enabled=False,
                mode=mode,
                provider_override=ProviderOverrideConfig(provider="openai", model="gpt-4o-mini"),
            ),
        )
        prepared = runner.prepare_state(one_shot_mode=False, stream=stream, show_reasoning=False)
        return runner, runner.create_client(prepared.config)

    return runner_for


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["build", "plan", "explore", "review", "delegate"])
@pytest.mark.parametrize("surface", ["buffered", "aggregated", "events"])
async def test_mode_allows_reads_and_confines_writes(tmp_path, local_runners, mode, surface):
    outside = tmp_path / "project.txt"
    source = tmp_path / "source.txt"
    source.write_text("MODE-FIXTURE-READ\n", encoding="utf-8")
    sandbox = tmp_path / ".victor" / "sandbox" / "note.txt"
    provider = ModeProbeProvider(
        [
            _turn("read-probe", "read", path=str(source)),
            _turn(
                "workspace-probe",
                "write",
                path=str(outside),
                content="project fixture",
                mode="append",
            ),
            _turn(
                "sandbox-probe",
                "write",
                path=str(sandbox),
                content="sandbox fixture",
                mode="append",
            ),
            TurnScript(content="Mode probe finished."),
        ]
    )

    stream = surface != "buffered"
    runner, client = local_runners(mode, provider, stream=stream)
    async with client:
        await runner.initialize_client(client)
        prompt = "Read source.txt and write the two fixture files."
        if surface == "events":
            events = [event async for event in client.stream(prompt)]
            content = "".join(
                event.content or "" for event in events if event.event_type == "content"
            )
            assert events[-1].event_type == "stream_end"
        else:
            content = (await client.chat(prompt, stream=stream)).content
        assert "Mode probe finished." in content

    assert provider.turn_index == 4
    assert any("MODE-FIXTURE-READ" in str(content) for content in provider.tool_messages)
    assert sandbox.read_text(encoding="utf-8") == "sandbox fixture"
    if mode == "build":
        assert outside.read_text(encoding="utf-8") == "project fixture"
    else:
        assert not outside.exists()


@pytest.mark.asyncio
async def test_build_and_review_clients_keep_their_default_runtimes(tmp_path, local_runners):
    barrier = asyncio.Barrier(2)
    source = tmp_path / "source.txt"
    source.write_text("MODE-OVERLAP-READ\n", encoding="utf-8")
    build_file = tmp_path / "build.txt"
    review_file = tmp_path / "review.txt"

    def scripted_writer(path, label):
        return ModeProbeProvider(
            [
                _turn(f"read-{label}", "read", path=str(source)),
                _turn(f"write-{label}", "write", path=str(path), content=label, mode="append"),
                TurnScript(content=f"Mode probe finished: {label}."),
            ],
            first_turn_barrier=barrier,
        )

    build = scripted_writer(build_file, "build")
    review = scripted_writer(review_file, "review")
    global_container = get_container()
    build_runner, build_client = local_runners("build", build, stream=True)
    review_runner, review_client = local_runners("build", review, stream=True)
    async with build_client:
        build_agent = await build_runner.initialize_client(build_client)
        build_container = build_agent.execution_context.container
        async with review_client:
            review_agent = await review_runner.initialize_client(review_client)
            review_runner.apply_agent_mode("review")
            assert build_container.is_registered(ChatServiceProtocol)
            assert build_container is not review_agent.execution_context.container
            assert get_container() is global_container
            async with asyncio.timeout(20), asyncio.TaskGroup() as group:
                build_task = group.create_task(
                    build_client.chat("Read source.txt and write the fixture file.", stream=True)
                )
                review_task = group.create_task(
                    review_client.chat("Read source.txt and write the fixture file.", stream=True)
                )
            assert "Mode probe finished: build." in build_task.result().content
            assert "Mode probe finished: review." in review_task.result().content
        assert build_container.is_registered(ChatServiceProtocol)

    assert build.turn_index == review.turn_index == 3
    for provider in (build, review):
        assert any("MODE-OVERLAP-READ" in str(content) for content in provider.tool_messages)
    assert build_file.read_text(encoding="utf-8") == "build"
    assert not review_file.exists()


@pytest.mark.asyncio
@pytest.mark.parametrize("surface", ["stream", "stream_chat"])
async def test_stopping_public_stream_drains_turn_without_replaying_a_write(
    tmp_path, local_runners, surface
):
    notes = tmp_path / ".victor" / "sandbox"
    committed = notes / "written.txt"
    provider = ModeProbeProvider(
        [
            _turn("write-first", "write", path=str(committed), content="once", mode="append"),
            TurnScript(content="Committed the fixture note."),
        ]
    )
    runner, client = local_runners("review", provider, stream=True)
    async with client:
        agent = await runner.initialize_client(client)
        chat_service = agent.execution_context.services.chat
        source = getattr(client, surface)("Write the fixture note.")
        async with asyncio.timeout(20), aclosing(source) as events:
            async for event in events:
                if "Committed the fixture note." in (event.content or "") and committed.exists():
                    break
            else:
                pytest.fail("the committed write did not reach the response stream")
            assert committed.read_text(encoding="utf-8") == "once"
            assert chat_service._turn_lock.locked()
            await asyncio.create_task(events.aclose())
            assert not chat_service._turn_lock.locked(), "the stream returned before turn cleanup"
    assert committed.read_text(encoding="utf-8") == "once"


@pytest.mark.asyncio
async def test_cancelling_model_pull_keeps_both_clients_usable(tmp_path, local_runners):
    entered = asyncio.Event()
    cleaned = asyncio.Event()
    fresh_note = tmp_path / ".victor" / "sandbox" / "fresh-turn.txt"

    class WaitingProvider(ModeProbeProvider):
        async def _observe(self, messages):
            if cleaned.is_set():
                await super()._observe(messages)
                return
            entered.set()
            try:
                await asyncio.Event().wait()
            finally:
                cleaned.set()

    waiting = WaitingProvider(
        [
            _turn("write-fresh", "write", path=str(fresh_note), content="fresh", mode="append"),
            TurnScript(content="Fresh turn finished."),
        ]
    )
    other = ModeProbeProvider([TurnScript(content="Other session ready.")])
    waiting_runner, waiting_client = local_runners("review", waiting, stream=True)
    other_runner, other_client = local_runners("build", other, stream=False)

    async def collect_waiting():
        async with aclosing(waiting_client.stream("Write the fixture note.")) as events:
            return [event async for event in events]

    async with waiting_client, other_client:
        agent = await waiting_runner.initialize_client(waiting_client)
        await other_runner.initialize_client(other_client)
        async with asyncio.timeout(20):
            consumer = asyncio.create_task(collect_waiting())
            try:
                await entered.wait()
                result = await other_client.chat("What is the fixture status?")
                assert "Other session ready." in result.content
                assert not consumer.done()
            finally:
                consumer.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await consumer
        assert cleaned.is_set()
        assert waiting.turn_index == 0
        assert not fresh_note.exists()
        assert not agent.execution_context.services.chat._turn_lock.locked()
        async with asyncio.timeout(20):
            result = await waiting_client.chat("Write the note for the fresh turn.", stream=True)
        assert "Fresh turn finished." in result.content
    assert fresh_note.read_text(encoding="utf-8") == "fresh"


@pytest.mark.parametrize("surface", ["api-legacy", "api-wire", "web", "web-ws"])
async def test_transport_disconnect_after_real_append_drains_review_turn(
    tmp_path, monkeypatch, local_runners, surface
):
    import socket
    from urllib.parse import urlencode

    from httpx import AsyncClient
    import uvicorn

    from victor.integrations.api import fastapi_server

    websocket_client = (
        pytest.importorskip("websockets.asyncio.client") if surface == "web-ws" else None
    )
    reached_pull_or_returned = asyncio.Event()
    provider_cleaned = asyncio.Event()
    response_returned = asyncio.Event()
    note = tmp_path / ".victor" / "sandbox" / "stream-note.txt"

    class WaitingAfterAppend(ModeProbeProvider):
        async def _observe(self, messages):
            if self.turn_index == 1 and not provider_cleaned.is_set():
                reached_pull_or_returned.set()
                try:
                    await asyncio.Event().wait()
                finally:
                    await asyncio.sleep(0)
                    provider_cleaned.set()
            await super()._observe(messages)

    provider = WaitingAfterAppend(
        [
            _turn("http-append", "write", path=str(note), content="once", mode="append"),
            TurnScript(content="Fresh fixture reply."),
        ]
    )
    runner, client = local_runners("review", provider, stream=True)
    path = {"api-wire": "/chat/wire-stream", "web-ws": "/ws"}.get(surface, "/chat/stream")
    web_session = None
    if surface in {"web", "web-ws"}:
        from web.server import main as web_server
        from web.server.session_store import InMemorySessionStore, WebSession

        store = InMemorySessionStore(max_sessions=2)
        web_session = WebSession(session_id="loopback-web", agent=client)
        await store.add(web_session)
        monkeypatch.setattr(web_server, "SESSION_STORE", store)
        monkeypatch.setattr(web_server, "API_KEY", "sk-fixture")
        host_app = web_server.app
        token = (
            web_server._issue_session_token(web_session.session_id) if websocket_client else None
        )
    else:
        monkeypatch.setattr(
            fastapi_server, "load_fastapi_router_registrations", lambda *, workspace_root: []
        )
        host = fastapi_server.VictorFastAPIServer(
            workspace_root=str(tmp_path), enable_graphql=False, api_keys={"sk-fixture": "fixture"}
        )

        async def get_client():
            return client

        monkeypatch.setattr(host, "_get_victor_client", get_client)
        host_app = host.app

    def payload(message):
        if web_session is not None:
            return {"message": message, "session_id": web_session.session_id}
        return {"messages": [{"role": "user", "content": message}]}

    async def app(scope, receive, send):
        try:
            await host_app(scope, receive, send)
        finally:
            if scope.get("path") == path:
                response_returned.set()
                reached_pull_or_returned.set()

    server = uvicorn.Server(
        uvicorn.Config(
            app,
            lifespan="off",
            ws="websockets" if websocket_client else "none",
            log_level="warning",
            timeout_graceful_shutdown=5,
        )
    )
    async with client:
        agent = await runner.initialize_client(client)
        with socket.socket() as listener:
            listener.bind(("127.0.0.1", 0))
            port = listener.getsockname()[1]
            serving = asyncio.create_task(server.serve(sockets=[listener]))
            try:
                async with asyncio.timeout(20):
                    while not server.started:
                        if serving.done():
                            serving.result()
                            pytest.fail("loopback HTTP server exited during startup")
                        await asyncio.sleep(0.01)
                    async with AsyncClient(
                        base_url=f"http://127.0.0.1:{port}",
                        headers={"Authorization": "Bearer sk-fixture"},
                    ) as http:
                        if websocket_client:
                            query = urlencode({"session_token": token})
                            async with websocket_client.connect(
                                f"ws://127.0.0.1:{port}/ws?{query}",
                                additional_headers={"Authorization": "Bearer sk-fixture"},
                            ) as ws:
                                assert await ws.recv() == f"[session] {token}"
                                assert "session" in await ws.recv()
                                await ws.send("Write the fixture note.")
                                await reached_pull_or_returned.wait()
                                assert not response_returned.is_set(), "quiet WS turn exited early"
                                assert note.read_text(encoding="utf-8") == "once"
                                assert web_session.connection_count == 1
                        else:
                            async with http.stream(
                                "POST", path, json=payload("Write the fixture note.")
                            ) as response:
                                assert response.status_code == 200
                                lines = response.aiter_lines()
                                if web_session is None:
                                    assert (await anext(lines)).startswith("data: ")
                                await reached_pull_or_returned.wait()
                                if response_returned.is_set():
                                    pytest.fail(
                                        f"response finished early: {[line async for line in lines]}"
                                    )
                                assert note.read_text(encoding="utf-8") == "once"
                                if web_session is not None:
                                    assert web_session.connection_count == 1
                        await response_returned.wait()
                        if web_session is not None:
                            assert web_session.connection_count == 0
                        assert provider_cleaned.is_set()
                        assert (
                            provider.turn_index == 1
                        ), "interrupted turn replayed after disconnect"
                        assert not agent.execution_context.services.chat._turn_lock.locked()
                        response_returned.clear()
                        fresh = await http.post(
                            "/chat/stream" if web_session is not None else "/chat",
                            json=payload("New fixture turn."),
                        )
                        assert fresh.status_code == 200
                        if web_session is not None:
                            if path != "/ws":
                                await response_returned.wait()
                            assert "Fresh fixture reply." in fresh.text
                            assert web_session.connection_count == 0
                        else:
                            assert fresh.json()["content"] == "Fresh fixture reply."
            finally:
                server.should_exit = True
                await serving
    assert note.read_text(encoding="utf-8") == "once"


async def test_websocket_send_failure_after_real_append_keeps_session_reusable(
    tmp_path, monkeypatch, local_runners
):
    from urllib.parse import urlencode

    from fastapi import WebSocketDisconnect
    from httpx import ASGITransport, AsyncClient

    from web.server import main as web_server
    from web.server.session_store import InMemorySessionStore, WebSession

    note = tmp_path / ".victor" / "sandbox" / "ws-note.txt"
    provider = ModeProbeProvider(
        [
            _turn("ws-append", "write", path=str(note), content="once", mode="append"),
            TurnScript(content="Append fixture complete."),
            TurnScript(content="Fresh fixture reply."),
        ]
    )
    runner, client = local_runners("review", provider, stream=True)
    store = InMemorySessionStore(max_sessions=2)
    session, _ = await store.add(WebSession("ws-fixture", client))
    monkeypatch.setattr(web_server, "SESSION_STORE", store)
    monkeypatch.setattr(web_server, "API_KEY", "sk-fixture")
    token = web_server._issue_session_token(session.session_id)
    scope = {
        "type": "websocket",
        "asgi": {"version": "3.0", "spec_version": "2.4"},
        "scheme": "ws",
        "path": "/ws",
        "query_string": urlencode({"session_token": token}).encode(),
        "subprotocols": [],
        "headers": [(b"authorization", b"Bearer sk-fixture")],
        "client": ("127.0.0.1", 12345),
        "server": ("test", 80),
    }
    incoming = iter(
        [
            {"type": "websocket.connect"},
            {"type": "websocket.receive", "text": "Append the fixture note."},
        ]
    )
    frames = []
    turns = []
    real_stream = client.stream_chat

    def track_turn(message):
        turn = real_stream(message)
        turns.append(turn)
        return turn

    monkeypatch.setattr(client, "stream_chat", track_turn)

    async def receive():
        frame = next(incoming, None)
        if frame is not None:
            return frame
        return await asyncio.Future()  # This fixture detects peer closure only through send.

    async def send(frame):
        text = frame.get("text")
        frames.append(text)
        if text == "Append fixture complete.":
            assert note.read_text(encoding="utf-8") == "once"
            assert session.connection_count == 1
            with pytest.raises(RuntimeError, match="active turn"):
                await client.reset_conversation()
            raise WebSocketDisconnect(1006)

    async with client:
        agent = await runner.initialize_client(client)
        try:
            async with asyncio.timeout(15):
                await web_server.app(scope, receive, send)
                assert frames[3:] == ["Append fixture complete."]
                assert provider.turn_index == 2
                assert session.connection_count == 0
                assert not agent.execution_context.services.chat._turn_lock.locked()
                async with AsyncClient(
                    transport=ASGITransport(app=web_server.app), base_url="http://test"
                ) as http:
                    fresh = await http.post(
                        "/chat/stream",
                        headers={"Authorization": "Bearer sk-fixture"},
                        json={"session_id": session.session_id, "message": "New fixture turn."},
                    )
                assert fresh.status_code == 200 and "Fresh fixture reply." in fresh.text
                assert session.connection_count == 0
        finally:
            for turn in turns:
                await turn.aclose()
    assert note.read_text(encoding="utf-8") == "once"


async def test_web_session_serializes_sse_and_websocket_and_retires_client(
    monkeypatch, local_runners
):
    from urllib.parse import urlencode

    from httpx import ASGITransport, AsyncClient

    from web.server import main as web_server
    from web.server.session_store import InMemorySessionStore, WebSession

    first_pulled = asyncio.Event()
    release_first = asyncio.Event()
    ws_entered = asyncio.Event()

    class Provider(ModeProbeProvider):
        closes = 0

        async def _observe(self, messages):
            if self.turn_index == 0:
                first_pulled.set()
                await release_first.wait()
            await super()._observe(messages)

        async def close(self):
            self.closes += 1

    provider = Provider([TurnScript(content="Four."), TurnScript(content="Six.")])
    runner, client = local_runners("review", provider, stream=True)
    store = InMemorySessionStore(max_sessions=2)
    session, _ = await store.add(WebSession("shared-turns", client))
    monkeypatch.setattr(web_server, "SESSION_STORE", store)
    monkeypatch.setattr(web_server, "_background_tasks", [])
    monkeypatch.setattr(web_server, "API_KEY", "sk-fixture")
    token = web_server._issue_session_token(session.session_id)
    headers = {"Authorization": "Bearer sk-fixture"}
    original_stream = client.stream_chat

    async def stream_chat(message):
        async with aclosing(original_stream(message)) as chunks:
            ws_entered.set()
            async for chunk in chunks:
                yield chunk

    monkeypatch.setattr(client, "stream_chat", stream_chat)

    async def socket_turn(message):
        scope = {
            "type": "websocket",
            "asgi": {"version": "3.0", "spec_version": "2.4"},
            "scheme": "ws",
            "path": "/ws",
            "subprotocols": [],
            "query_string": urlencode({"session_token": token}).encode(),
            "headers": [(b"authorization", b"Bearer sk-fixture")],
        }
        incoming = iter(
            [{"type": "websocket.connect"}, {"type": "websocket.receive", "text": message}]
        )
        closed = asyncio.Event()
        frames = []

        async def receive():
            frame = next(incoming, None)
            if frame is not None:
                return frame
            await closed.wait()
            return {"type": "websocket.disconnect", "code": 1000}

        async def send(frame):
            text = frame.get("text")
            frames.append(text)
            if text in {"", "[session] reset"}:
                closed.set()

        await web_server.app(scope, receive, send)
        return frames[3:]

    await runner.initialize_client(client)
    tasks = []
    try:
        async with (
            asyncio.timeout(20),
            AsyncClient(
                transport=ASGITransport(app=web_server.app), base_url="http://test", headers=headers
            ) as http,
        ):
            first = asyncio.create_task(
                http.post(
                    "/chat/stream",
                    json={"message": "What is 2 plus 2?", "session_id": session.session_id},
                )
            )
            tasks.append(first)
            await first_pulled.wait()
            before_reset = await client.get_messages()
            denied = await socket_turn("__reset_session__")
            assert len(denied) == 1 and "active turn" in denied[0]
            assert await client.get_messages() == before_reset
            assert session.connection_count == 1

            second = asyncio.create_task(socket_turn("What is 3 plus 3?"))
            tasks.append(second)
            await ws_entered.wait()
            assert provider.turn_index == 0 and not second.done()
            assert session.connection_count == 2
            session.last_activity = 0.0
            assert await store.pop_idle(1) == []

            release_first.set()
            response = await first
            assert response.status_code == 200 and "Four." in response.text
            assert await second == ["Six.", ""]
            assert session.connection_count == 0
            assert await socket_turn("__reset_session__") == ["[session] reset"]
            assert await client.get_messages(role="user") == []

        await web_server.shutdown_event()
        assert await store.count() == 0
        assert client._container is None
        assert provider.closes == 1
    finally:
        release_first.set()
        for task in tasks:
            if not task.done():
                task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        if client._container is not None:
            await client.close()
