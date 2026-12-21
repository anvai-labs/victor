from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from httpx import ASGITransport, AsyncClient

from victor.framework.session_config import SessionConfig
from victor.integrations.api.routes.config_routes import create_router


class _Server:
    def __init__(self) -> None:
        self._settings = SimpleNamespace(
            provider=SimpleNamespace(default_provider="ollama", default_model="qwen"),
            load_profiles=lambda: {
                "default": SimpleNamespace(
                    provider="ollama",
                    model="qwen",
                    description="local",
                ),
                "cloud": SimpleNamespace(
                    provider="anthropic",
                    model="claude",
                    description="cloud",
                ),
            },
        )
        self._session_config = SessionConfig.from_cli_flags(agent_profile="default")
        self.updates: list[SessionConfig] = []

    async def update_session_config(self, session_config: SessionConfig) -> None:
        self._session_config = session_config
        self.updates.append(session_config)


@pytest.fixture
def client_and_server():
    server = _Server()
    app = FastAPI()
    app.include_router(create_router(server))  # type: ignore[arg-type]
    return TestClient(app), server


def test_effective_config_profiles_and_modes(client_and_server) -> None:
    client, _server = client_and_server

    response = client.get("/config/effective")

    assert response.status_code == 200
    payload = response.json()
    assert payload["profile"] == "default"
    assert payload["provider"] == "ollama"
    assert {mode["name"] for mode in payload["modes"]} >= {
        "build",
        "review",
        "delegate",
    }
    assert {profile["name"] for profile in payload["profiles"]} == {"default", "cloud"}


def test_switch_mode_updates_server_session_config(client_and_server) -> None:
    client, server = client_and_server

    response = client.post("/mode/switch", json={"mode": "review"})

    assert response.status_code == 200
    assert response.json() == {"success": True, "mode": "review"}
    assert server.updates[-1].mode == "review"


def test_switch_model_updates_provider_override(client_and_server) -> None:
    client, server = client_and_server

    response = client.post("/model/switch", json={"provider": "openai", "model": "gpt-4o"})

    assert response.status_code == 200
    assert server.updates[-1].provider_override.provider == "openai"
    assert server.updates[-1].provider_override.model == "gpt-4o"


def test_switch_profile_updates_session_profile_and_clears_provider_override(
    client_and_server,
) -> None:
    client, server = client_and_server
    server._session_config = SessionConfig.from_cli_flags(
        agent_profile="default",
        provider="openai",
        model="gpt-4o",
    )

    response = client.post("/profile/switch", json={"profile": "cloud"})

    assert response.status_code == 200
    assert response.json() == {"success": True, "profile": "cloud"}
    assert server.updates[-1].agent_profile == "cloud"
    assert not server.updates[-1].provider_override.is_active


def test_switch_profile_rejects_unknown_profile(client_and_server) -> None:
    client, server = client_and_server

    response = client.post("/profile/switch", json={"profile": "missing"})

    assert response.status_code == 404
    assert response.json()["success"] is False
    assert server.updates == []


_OWNER = {"Authorization": "Bearer config-owner-fixture"}
_OTHER = {"Authorization": "Bearer config-other-fixture"}


@pytest.fixture
def real_server(tmp_path, monkeypatch):
    from victor.config.settings import ProfileConfig, Settings
    from victor.core import bootstrap
    from victor.core.container import ServiceContainer
    from victor.core.events import InMemoryEventBackend, ObservabilityBus
    from victor.integrations.api import fastapi_server

    stable = ServiceContainer()
    bus = ObservabilityBus(backend=InMemoryEventBackend())
    stable.register_instance(ObservabilityBus, bus)
    monkeypatch.setattr(bootstrap, "ensure_bootstrapped", lambda _settings: stable)
    monkeypatch.setattr(fastapi_server, "get_observability_bus", lambda: bus)
    monkeypatch.setattr("victor.observability.integration.get_observability_bus", lambda: bus)
    monkeypatch.setattr(fastapi_server, "load_fastapi_router_registrations", lambda **_: [])
    monkeypatch.setattr(
        Settings,
        "load_profiles",
        lambda *_: {
            "fixture-review": ProfileConfig(provider="openai", model="fixture-review-model")
        },
    )
    server = fastapi_server.VictorFastAPIServer(
        workspace_root=str(tmp_path),
        enable_graphql=False,
        api_keys={"config-owner-fixture": "owner", "config-other-fixture": "other"},
        single_operator_mode=False,
    )
    return server, stable, bus


@asynccontextmanager
async def _http(server):
    async with AsyncClient(
        transport=ASGITransport(app=server.app, raise_app_exceptions=False), base_url="http://test"
    ) as client:
        try:
            yield client
        finally:
            if server._victor_client is not None:
                await asyncio.gather(server._victor_client.close(), return_exceptions=True)


async def _chat(client, text, headers=_OWNER):
    return await client.post(
        "/chat", headers=headers, json={"messages": [{"role": "user", "content": text}]}
    )


@pytest.mark.parametrize(
    ("path", "body", "expected"),
    [
        ("/mode/switch", {"mode": "review"}, ("mode", "review")),
        (
            "/model/switch",
            {"provider": "openai", "model": "fixture-model"},
            ("model", "fixture-model"),
        ),
        ("/profile/switch", {"profile": "fixture-review"}, ("profile", "fixture-review")),
    ],
)
async def test_switch_dispatches_through_a_fresh_runtime_without_reassigning_owner(
    real_server, monkeypatch, path, body, expected
):
    from victor.agent.orchestrator import AgentOrchestrator
    from victor.core.events import ObservabilityBus
    from victor.framework.agent import Agent
    from victor.framework.task import TaskResult
    from victor.observability.integration import ObservabilityIntegration

    server, stable, bus = real_server
    constructions = []

    async def create(*, _container, session_config, profile, model, **_):
        orchestrator = SimpleNamespace(
            _lifecycle_manager=SimpleNamespace(shutdown=AsyncMock()),
            observability=ObservabilityIntegration(),
        )

        async def close():
            await AgentOrchestrator.shutdown(orchestrator)

        agent = SimpleNamespace(
            close=AsyncMock(side_effect=close),
            run=AsyncMock(return_value=TaskResult(content="ready")),
        )
        constructions.append(
            (
                _container,
                _container.get_optional(ObservabilityBus),
                agent,
                {"mode": session_config.mode, "profile": profile, "model": model},
            )
        )
        return agent

    monkeypatch.setattr(Agent, "create", AsyncMock(side_effect=create))
    observed = asyncio.Queue()
    disconnect = AsyncMock(wraps=bus.disconnect)
    monkeypatch.setattr(bus, "disconnect", disconnect)
    await bus.connect()
    try:
        await bus.subscribe("fixture.runtime", observed.put)
        async with _http(server) as client:
            assert (await _chat(client, "before")).status_code == 200
            assert (await _chat(client, "not owner", _OTHER)).status_code == 409
            await constructions[0][1].emit("fixture.runtime", {"phase": "before"})
            switched = await client.post(path, headers=_OWNER, json=body)
            assert switched.status_code == 200, switched.text
            assert not stable._disposed, "a configuration change disposed the application services"
            disconnect.assert_not_awaited()
            assert (await _chat(client, "still not owner", _OTHER)).status_code == 409
            assert (await _chat(client, "after")).status_code == 200
            first, second = constructions
            assert first[0] is not second[0] and first[0]._disposed and not second[0]._disposed
            assert first[1] is bus and second[1] is bus
            first[2].run.assert_awaited_once_with("before")
            second[2].run.assert_awaited_once_with("after")
            assert second[3][expected[0]] == expected[1]
            await second[1].emit("fixture.runtime", {"phase": "after"})
            async with asyncio.timeout(5):
                assert [(await observed.get()).data["phase"] for _ in range(2)] == [
                    "before",
                    "after",
                ]
        first[2].close.assert_awaited_once()
        disconnect.assert_not_awaited()
    finally:
        await bus.disconnect()


async def test_retiring_runtime_drains_buffered_turn_and_blocks_conflicting_switch(
    real_server, monkeypatch
):
    from victor.framework.agent import Agent
    from victor.framework.task import TaskResult

    server, _, _ = real_server
    running = asyncio.Event()
    switching = asyncio.Event()
    finish_chat = asyncio.Event()
    tasks = []

    async def run(prompt):
        if prompt == "in flight":
            running.set()
            await finish_chat.wait()
        return TaskResult(content="ready")

    old = SimpleNamespace(run=AsyncMock(side_effect=run), close=AsyncMock())
    new = SimpleNamespace(run=AsyncMock(side_effect=run), close=AsyncMock())
    monkeypatch.setattr(Agent, "create", AsyncMock(side_effect=[old, new]))
    original_switch = server.update_session_config

    async def observe_switch(config):
        switching.set()
        await original_switch(config)

    monkeypatch.setattr(server, "update_session_config", observe_switch)
    async with _http(server) as client:
        try:
            async with asyncio.timeout(5):
                chat = asyncio.create_task(_chat(client, "in flight"))
                tasks.append(chat)
                await running.wait()
                change = asyncio.create_task(
                    client.post("/mode/switch", headers=_OWNER, json={"mode": "review"})
                )
                tasks.append(change)
                await switching.wait()
                await asyncio.sleep(0)
                old.close.assert_not_awaited()
                assert not change.done()
                refused = await _chat(client, "must not dispatch")
                assert refused.status_code == 503
                competing = await client.post("/mode/switch", headers=_OWNER, json={"mode": "plan"})
                assert competing.status_code == 503
                assert server._session_config.mode != "review"
                finish_chat.set()
                assert (await chat).status_code == 200
                assert (await change).status_code == 200
                assert (await _chat(client, "after switch")).status_code == 200
                assert server._session_config.mode == "review"
        finally:
            finish_chat.set()
            await asyncio.gather(*tasks, return_exceptions=True)
    old.run.assert_awaited_once_with("in flight")
    old.close.assert_awaited_once()
    new.run.assert_awaited_once_with("after switch")


async def test_cancelled_config_request_does_not_interrupt_accepted_retirement(
    real_server, monkeypatch
):
    from victor.framework.agent import Agent
    from victor.framework.task import TaskResult

    server, _, _ = real_server
    retiring = asyncio.Event()
    release = asyncio.Event()
    retired = asyncio.Event()
    interrupted = asyncio.Event()
    change = None

    async def close():
        retiring.set()
        try:
            await release.wait()
        except asyncio.CancelledError:
            interrupted.set()
            raise
        retired.set()

    run = AsyncMock(return_value=TaskResult(content="ready"))
    old = SimpleNamespace(run=run, close=AsyncMock(side_effect=close))
    new = SimpleNamespace(run=run, close=AsyncMock())
    monkeypatch.setattr(Agent, "create", AsyncMock(side_effect=[old, new]))
    async with _http(server) as client:
        try:
            async with asyncio.timeout(5):
                assert (await _chat(client, "before")).status_code == 200
                change = asyncio.create_task(
                    client.post("/mode/switch", headers=_OWNER, json={"mode": "review"})
                )
                await retiring.wait()
                change.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await change
                assert not interrupted.is_set()
                assert not retired.is_set() and server._session_config.mode != "review"
                assert (await _chat(client, "must not dispatch")).status_code == 503
                release.set()
                await retired.wait()
                assert (await _chat(client, "after")).status_code == 200
                assert server._session_config.mode == "review"
        finally:
            release.set()
            if change is not None:
                await asyncio.gather(change, return_exceptions=True)
    old.close.assert_awaited_once()
    assert [call.args[0] for call in run.await_args_list] == ["before", "after"]


async def test_switch_rejects_the_interrupted_cold_request_and_never_dispatches_it(
    real_server, monkeypatch
):
    from victor.framework.agent import Agent
    from victor.framework.task import TaskResult

    server, _, _ = real_server
    starting = asyncio.Event()
    stopping = asyncio.Event()
    release = asyncio.Event()
    old = SimpleNamespace(run=AsyncMock(), close=AsyncMock())
    new = SimpleNamespace(
        run=AsyncMock(return_value=TaskResult(content="fresh")), close=AsyncMock()
    )
    tasks = []

    async def create(*, session_config, **_):
        if session_config.mode == "review":
            return new
        starting.set()
        try:
            await release.wait()
        except asyncio.CancelledError:
            stopping.set()
            await release.wait()
        return old

    monkeypatch.setattr(Agent, "create", AsyncMock(side_effect=create))
    async with _http(server) as client:
        try:
            async with asyncio.timeout(5):
                cold = asyncio.create_task(_chat(client, "abandoned"))
                tasks.append(cold)
                await starting.wait()
                change = asyncio.create_task(
                    client.post("/mode/switch", headers=_OWNER, json={"mode": "review"})
                )
                tasks.append(change)
                await stopping.wait()
                assert not change.done()
                assert (await _chat(client, "not yet")).status_code == 503
                release.set()
                assert (await cold).status_code == 503
                assert (await change).status_code == 200
                response = await _chat(client, "explicit fresh request")
                assert response.status_code == 200 and response.json()["content"] == "fresh"
        finally:
            release.set()
            await asyncio.gather(*tasks, return_exceptions=True)
    old.run.assert_not_awaited()
    old.close.assert_awaited_once()
    new.run.assert_awaited_once_with("explicit fresh request")


async def test_failed_retirement_never_publishes_new_config_or_reuses_old_client(
    real_server, monkeypatch
):
    from victor.framework.agent import Agent
    from victor.framework.task import TaskResult

    server, _, _ = real_server
    old = SimpleNamespace(
        run=AsyncMock(return_value=TaskResult(content="ready")),
        close=AsyncMock(side_effect=RuntimeError("PRIVATE teardown detail")),
    )
    create = AsyncMock(return_value=old)
    monkeypatch.setattr(Agent, "create", create)
    async with _http(server) as client:
        assert (await _chat(client, "before")).status_code == 200
        initial = server._session_config
        failed = await client.post("/mode/switch", headers=_OWNER, json={"mode": "review"})
        assert failed.status_code == 503 and "PRIVATE" not in failed.text
        assert server._session_config is initial
        assert (await _chat(client, "do not reuse")).status_code == 503
        assert (await _chat(client, "still not owner", _OTHER)).status_code == 409
        repeated = await client.post("/mode/switch", headers=_OWNER, json={"mode": "review"})
        assert repeated.status_code == 503
        old.close.assert_awaited_once()
        create.assert_awaited_once()
        old.run.assert_awaited_once_with("before")


async def test_lifespan_error_does_not_abandon_accepted_retirement(real_server, monkeypatch):
    from dataclasses import replace

    from victor.framework.agent import Agent
    from victor.integrations.api import fastapi_server

    server, stable, _ = real_server
    retiring = asyncio.Event()
    release = asyncio.Event()
    stopping = asyncio.Event()
    exiting = asyncio.Event()
    serving = asyncio.Event()
    tasks = []
    monkeypatch.setattr(
        fastapi_server,
        "EventBridge",
        lambda _bus: SimpleNamespace(async_start=AsyncMock(), async_stop=AsyncMock()),
    )
    monkeypatch.setattr(
        fastapi_server,
        "WorkflowEventBridge",
        lambda _bus: SimpleNamespace(start=AsyncMock(), stop=AsyncMock()),
    )

    async def close():
        retiring.set()
        await release.wait()

    old = SimpleNamespace(close=AsyncMock(side_effect=close))
    monkeypatch.setattr(Agent, "create", AsyncMock(return_value=old))

    async def lifespan():
        async with server._lifespan(server.app):
            serving.set()
            await stopping.wait()
            exiting.set()
            raise RuntimeError("fixture lifespan failure")

    lifecycle = asyncio.create_task(lifespan())
    tasks.append(lifecycle)
    try:
        async with asyncio.timeout(5):
            await serving.wait()
            await server._get_victor_client()
            switch = asyncio.create_task(
                server.update_session_config(replace(server._session_config, mode="review"))
            )
            tasks.append(switch)
            await retiring.wait()
            stopping.set()
            await exiting.wait()
            assert not lifecycle.done(), "lifespan exited before retirement drained"
            release.set()
            with pytest.raises(RuntimeError, match="fixture lifespan failure"):
                await lifecycle
            await switch
        assert server._victor_client is None
        assert not stable._disposed
        old.close.assert_awaited_once()
    finally:
        stopping.set()
        release.set()
        await asyncio.gather(*tasks, return_exceptions=True)


async def test_configuration_switch_retires_legacy_adapter_and_its_alias_once(real_server):
    server, stable, _ = real_server
    shutdown = AsyncMock()
    server._orchestrator = SimpleNamespace(graceful_shutdown=shutdown)
    await server._get_victor_client()  # Cache the adapter alongside its orchestrator alias.
    async with _http(server) as client:
        response = await client.post("/mode/switch", headers=_OWNER, json={"mode": "review"})
    assert response.status_code == 200
    shutdown.assert_awaited_once()
    assert server._victor_client is None and server._orchestrator is None
    assert not stable._disposed
