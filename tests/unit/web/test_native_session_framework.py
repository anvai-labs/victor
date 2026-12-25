"""Unexposed ASGI session qualification through the real VictorClient turn owner."""

from __future__ import annotations

import asyncio
from contextlib import AsyncExitStack, aclosing
from copy import deepcopy
import json
from types import SimpleNamespace

import pytest

from integration.offline_intelligence import make_offline_task_analyzer
from integration.streaming.parity_harness import ScriptedProvider, TurnScript
from victor.agent.perception_integration import PerceptionIntegration
from victor.agent.services.chat_stream_executor import StreamingChatExecutor
from victor.agent.services.runtime_intelligence import RuntimeIntelligenceService
from victor.config.agentic_loop_settings import AgenticLoopSettings
from victor.config.settings import ProfileConfig, ProjectPaths, Settings
from victor.framework.session_config import ProviderOverrideConfig, SessionConfig
from victor.framework.session_runner import FrameworkSessionRunner
from victor.providers.registry import ProviderRegistry

from .native_session_framework import FrameworkFixtureRuntime
from .native_session_probe import (
    AUTH,
    BASE,
    capture_turn,
    observe_body,
    open_session,
    system,
    turn_body,
    wire_system,
)


class ProviderProbe(ScriptedProvider):
    """Only the provider boundary is scripted; hold a real pull and finalizer."""

    def __init__(self, turns, *, block_first=False):
        super().__init__(turns)
        self.block_first = block_first
        self.calls = 0
        self.active = 0
        self.closes = 0
        self.receipts = []
        self.entered = asyncio.Event()
        self.resume = asyncio.Event()
        self.finalizing = asyncio.Event()
        self.finish = asyncio.Event()
        self.drained = asyncio.Event()

    async def stream(self, messages, **kwargs):
        self.calls += 1
        self.active += 1
        self.receipts.extend(message.content for message in messages if message.role == "tool")
        try:
            if self.block_first and self.calls == 1:
                self.entered.set()
                try:
                    await self.resume.wait()
                finally:
                    self.finalizing.set()
                    await self.finish.wait()
                return
            async with aclosing(super().stream(messages, **kwargs)) as chunks:
                async for chunk in chunks:
                    yield chunk
        finally:
            self.active -= 1
            self.drained.set()

    async def close(self):
        assert self.active == 0, "provider close raced with local execution"
        self.closes += 1


@pytest.fixture
def runtime_for(tmp_path, monkeypatch):
    # Profile resolution can require this variable before the registry boundary.
    monkeypatch.setenv("OPENAI_API_KEY", "offline-fixture")
    monkeypatch.chdir(tmp_path)
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setattr("victor.config.secure_paths.get_secure_home", lambda: home)
    monkeypatch.setattr("victor.config.settings.GLOBAL_VICTOR_DIR", home / ".victor")
    monkeypatch.setattr("victor.config.settings._current_project_paths", ProjectPaths(tmp_path))

    # Keep the actual runtime service, but don't load semantic checkpoints or
    # use external intelligence to classify the synthetic requests.
    initialize_intelligence = RuntimeIntelligenceService.__init__

    def offline_intelligence(self, task_analyzer=None, perception_integration=None, **kwargs):
        initialize_intelligence(
            self,
            task_analyzer=make_offline_task_analyzer(),
            perception_integration=PerceptionIntegration(
                task_analyzer=make_offline_task_analyzer()
            ),
            **kwargs,
        )

    monkeypatch.setattr(RuntimeIntelligenceService, "__init__", offline_intelligence)
    settings = Settings(
        working_directory=str(tmp_path),
        analytics_enabled=False,
        use_semantic_tool_selection=False,
        preload_embeddings=False,
        conversation_memory_enabled=False,
        conversation_embeddings_enabled=False,
        tool_cache_enabled=False,
        chat_max_iterations=6,
    )
    settings.mcp.mcp_enabled = False
    profile = ProfileConfig(provider="openai", model="gpt-4o-mini", api_key="offline-fixture")
    monkeypatch.setattr(Settings, "load_profiles", lambda self: {"default": profile.model_copy()})
    monkeypatch.setattr("victor.config.settings.load_settings", lambda **kwargs: deepcopy(settings))

    def build(provider):
        def scripted_provider(name, **kwargs):
            assert name == "openai", "unexpected provider route in offline qualification"
            return provider

        monkeypatch.setattr(ProviderRegistry, "create", staticmethod(scripted_provider))
        runner = FrameworkSessionRunner(
            settings,
            SessionConfig(
                planning_enabled=False,
                mode="explore",
                agentic_loop=AgenticLoopSettings(executor="standard"),
                provider_override=ProviderOverrideConfig(provider="openai", model="gpt-4o-mini"),
            ),
        )
        prepared = runner.prepare_state(one_shot_mode=False, stream=True, show_reasoning=False)
        client = runner.create_client(prepared.config)
        return FrameworkFixtureRuntime(client), client

    return build


def _events(response):
    assert response.status_code == 200, response.text
    assert response.headers["content-type"].startswith("text/event-stream")
    assert response.text.endswith("\n\n")
    return [
        json.loads(record.removeprefix("data: ")) for record in response.text.split("\n\n")[:-1]
    ]


def _read_script(path, receipt):
    return [
        TurnScript(tool_calls=[{"id": "read-1", "name": "read", "arguments": {"path": str(path)}}]),
        TurnScript(content=f"The fixture contains {receipt}."),
    ]


@pytest.mark.parametrize("withhold_verdict", [False, True])
async def test_framework_read_uses_explicit_turn_outcome_not_legacy_terminator(
    tmp_path, monkeypatch, runtime_for, withhold_verdict
):
    source = tmp_path / "source.txt"
    source.write_text("NATIVE-READ-RECEIPT\n", encoding="utf-8")
    provider = ProviderProbe(_read_script(source, "NATIVE-READ-RECEIPT"))
    omitted = []
    if withhold_verdict:
        original = StreamingChatExecutor.run_unified

        async def drop_outcome(self, *args, **kwargs):
            async with aclosing(original(self, *args, **kwargs)) as chunks:
                async for chunk in chunks:
                    if "agentic_loop_success" in (chunk.metadata or {}):
                        omitted.append(chunk.metadata["agentic_loop_success"])
                    else:
                        yield chunk

        monkeypatch.setattr(StreamingChatExecutor, "run_unified", drop_outcome)
    runtime, client = runtime_for(provider)
    try:
        async with system(runtime, timeout=20.0) as (_, http, _, _):
            path, revision = await open_session(http)
            response = await http.post(
                f"{path}/turns",
                json=turn_body(revision, f"Read {source} and report the value."),
                headers=AUTH,
            )
            frames = _events(response)
            assert any("NATIVE-READ-RECEIPT" in str(receipt) for receipt in provider.receipts), (
                provider.calls,
                provider.turn_index,
                provider.receipts,
                frames,
            )
            assert "NATIVE-READ-RECEIPT" in "".join(frame.get("content", "") for frame in frames)
            assert [frame for frame in frames if frame["event"] == "turn_end"] == [
                {
                    "v": 2,
                    "event": "turn_end",
                    "outcome": "unknown" if withhold_verdict else "succeeded",
                }
            ]
            assert omitted == ([True] if withhold_verdict else [])
            assert provider.calls == 2 and provider.active == 0
            assert source.read_text(encoding="utf-8") == "NATIVE-READ-RECEIPT\n"
            assert (await http.delete(path, headers=AUTH)).status_code == 204
    finally:
        await client.close()
    assert provider.closes == 1


@pytest.mark.parametrize("terminal_index, expected_pulls", [(None, 1_024), (0, 2), (1_023, 1_024)])
async def test_framework_bridge_bounds_even_filtered_upstream_events(
    runtime_for, monkeypatch, terminal_index, expected_pulls
):
    provider = ProviderProbe([])
    runtime, client = runtime_for(provider)
    consumed = 0
    closed = asyncio.Event()

    async def flood(_message):
        nonlocal consumed
        try:
            for index in range(1_500):
                consumed += 1
                if index == terminal_index:
                    yield SimpleNamespace(
                        event_type="stream_end",
                        success=True,
                        metadata={"agentic_loop_success": True},
                    )
                else:
                    yield SimpleNamespace(event_type="thinking", metadata={}, content="internal")
        finally:
            closed.set()

    # Inject at the client-event boundary only for this bound test. Other cases
    # use the actual framework iterator and real tool/loop dispatch.
    monkeypatch.setattr(client, "stream", flood)
    try:
        async with system(runtime, timeout=20.0) as (_, http, _, _):
            path, revision = await open_session(http)
            reply = await http.post(f"{path}/turns", json=turn_body(revision), headers=AUTH)
            assert _events(reply) == [{"v": 2, "event": "turn_end", "outcome": "unknown"}]
            assert consumed == expected_pulls and closed.is_set() and provider.calls == 0
            assert (await http.get(path, headers=AUTH)).json()["state"] == "ready"
            assert (await http.delete(path, headers=AUTH)).status_code == 204
    finally:
        await client.close()


async def test_live_peer_gets_explicit_framework_cancelled_outcome(runtime_for):
    provider = ProviderProbe([], block_first=True)
    runtime, client = runtime_for(provider)
    try:
        async with system(runtime, timeout=20.0) as (_, http, _, _):
            path, revision = await open_session(http)
            owner = (await client.initialize()).get_orchestrator()
            async with asyncio.TaskGroup() as group:
                request = group.create_task(
                    http.post(f"{path}/turns", json=turn_body(revision), headers=AUTH)
                )
                try:
                    await asyncio.wait_for(provider.entered.wait(), 12)
                    owner.request_cancellation()
                finally:
                    provider.resume.set()
                    provider.finish.set()
            assert _events(request.result()) == [
                {"v": 2, "event": "turn_end", "outcome": "cancelled"}
            ]
            assert provider.calls == 1 and provider.drained.is_set()
            assert (await http.delete(path, headers=AUTH)).status_code == 204
    finally:
        await client.close()


async def test_runtime_repetition_stop_is_failed_even_with_partial_content(runtime_for):
    # Repeating a claim without fulfilling the read request triggers the real
    # loop's content-repetition guard. Visible output is not evidence of success.
    provider = ProviderProbe([TurnScript(content="Fixture response completed.")])
    runtime, client = runtime_for(provider)
    try:
        async with system(runtime, timeout=20.0) as (_, http, _, _):
            path, revision = await open_session(http)
            reply = await http.post(f"{path}/turns", json=turn_body(revision), headers=AUTH)
            assert _events(reply)[-1] == {"v": 2, "event": "turn_end", "outcome": "failed"}
            assert "Fixture response completed." in reply.text
            assert "repetition detected" not in reply.text.lower()
            assert provider.calls > 1 and provider.active == 0
            assert (await http.delete(path, headers=AUTH)).status_code == 204
    finally:
        await client.close()


@pytest.mark.parametrize("phase", ["quiet_pull", "awaited_finalizer"])
async def test_real_framework_turn_keeps_claim_until_provider_drains(
    runtime_for, monkeypatch, tmp_path, phase
):
    source = tmp_path / "fresh.txt"
    source.write_text("FRESH-READ-RECEIPT\n", encoding="utf-8")
    provider = ProviderProbe(_read_script(source, "FRESH-READ-RECEIPT"), block_first=True)
    runtime, client = runtime_for(provider)
    try:
        async with system(runtime, timeout=20.0) as (app, http, _, _):
            path, revision = await open_session(http)
            agent = await client.initialize()  # Borrow the exact runtime prepared by create.
            orchestrator = agent.get_orchestrator()
            turn_lock = agent.execution_context.services.chat._turn_lock
            actual_stop = orchestrator.request_cancellation
            seen = asyncio.Event()

            def observe_stop():
                actual_stop()
                assert orchestrator._check_cancellation()
                seen.set()

            monkeypatch.setattr(orchestrator, "request_cancellation", observe_stop)
            disconnect = asyncio.Event()
            async with asyncio.TaskGroup() as group:
                stream = group.create_task(capture_turn(app, path, revision, disconnect=disconnect))
                try:
                    await asyncio.wait_for(provider.entered.wait(), 12)
                    if phase == "awaited_finalizer":
                        provider.resume.set()
                        await asyncio.wait_for(provider.finalizing.wait(), 3)
                    disconnect.set()
                    await asyncio.wait_for(seen.wait(), 3)
                    busy = (await http.get(path, headers=AUTH)).json()
                    assert busy["state"] == "busy" and turn_lock.locked()
                    assert not stream.done() and provider.active == 1
                    reset = await http.post(
                        f"{path}/reset", json={"expected_revision": busy["revision"]}, headers=AUTH
                    )
                    assert reset.status_code == 409 and reset.json()["code"] == "session_busy"
                    provider.resume.set()
                    await asyncio.wait_for(provider.finalizing.wait(), 3)
                    assert not provider.drained.is_set() and provider.active == 1
                    assert turn_lock.locked()
                    retry = await http.post(
                        f"{path}/turns", json=turn_body(busy["revision"]), headers=AUTH
                    )
                    assert retry.status_code == 409 and provider.calls == 1
                finally:
                    provider.resume.set()
                    provider.finish.set()
            assert provider.drained.is_set() and provider.active == 0
            assert not turn_lock.locked()
            assert not any(b"turn_end" in frame.get("body", b"") for frame in stream.result())
            ready = (await http.get(path, headers=AUTH)).json()
            assert ready["state"] == "ready" and ready["revision"] != busy["revision"]
            reset = await http.post(
                f"{path}/reset", json={"expected_revision": ready["revision"]}, headers=AUTH
            )
            assert reset.status_code == 200 and await client.get_messages(role="user") == []
            fresh = await http.post(
                f"{path}/turns",
                json=turn_body(reset.json()["revision"], f"Read {source} and report the value."),
                headers=AUTH,
            )
            assert _events(fresh)[-1] == {"v": 2, "event": "turn_end", "outcome": "succeeded"}
            assert "FRESH-READ-RECEIPT" in fresh.text and provider.calls == 3
            assert any("FRESH-READ-RECEIPT" in str(receipt) for receipt in provider.receipts)
            assert (await http.delete(path, headers=AUTH)).status_code == 204
    finally:
        await client.close()
    assert provider.closes == 1


async def test_loopback_deadline_does_not_release_or_replay_a_framework_turn(
    tmp_path, monkeypatch, runtime_for
):
    source = tmp_path / "wire.txt"
    source.write_text("LOOPBACK-réceipt\n", encoding="utf-8")
    provider = ProviderProbe(_read_script(source, "LOOPBACK-réceipt"), block_first=True)
    runtime, client = runtime_for(provider)
    async with wire_system(lambda: runtime) as (http, posts, turn_returned):
        path, initial_revision = await open_session(http)
        owner = (await client.initialize()).get_orchestrator()
        cancel = owner.request_cancellation
        requested = asyncio.Event()

        def observe_cancellation():
            cancel()
            requested.set()

        monkeypatch.setattr(owner, "request_cancellation", observe_cancellation)
        try:
            async with http.stream(
                "POST", f"{path}/turns", json=turn_body(initial_revision), headers=AUTH
            ) as response:
                assert response.http_version == "HTTP/1.1"
                await asyncio.wait_for(provider.entered.wait(), 5)
                observed = await observe_body(response, seconds=0.15)
                assert (observed.outcome, observed.transport, observed.data) == (
                    "unknown",
                    "deadline",
                    b"",
                )
            await asyncio.wait_for(requested.wait(), 5)
            provider.resume.set()
            await asyncio.wait_for(provider.finalizing.wait(), 5)
            busy = (await http.get(path, headers=AUTH)).json()
            assert busy["state"] == "busy" and busy["revision"] != initial_revision
            assert not turn_returned.is_set() and provider.active == 1
            rejected = await http.post(
                f"{path}/reset", json={"expected_revision": initial_revision}, headers=AUTH
            )
            assert rejected.status_code == 409 and rejected.json()["code"] == "session_busy"
            assert posts == [f"{path}/turns"] and provider.calls == 1
        finally:
            provider.resume.set()
            provider.finish.set()

        await asyncio.wait_for(turn_returned.wait(), 5)
        assert provider.drained.is_set() and provider.active == 0
        ready = (await http.get(path, headers=AUTH)).json()
        assert ready["state"] == "ready" and ready["revision"] != busy["revision"]
        stale = await http.post(
            f"{path}/reset", json={"expected_revision": busy["revision"]}, headers=AUTH
        )
        assert stale.status_code == 409 and stale.json()["code"] == "session_changed"
        reset = await http.post(
            f"{path}/reset", json={"expected_revision": ready["revision"]}, headers=AUTH
        )
        assert reset.status_code == 200
        # Deliberate new intent and the revision from the admitted reset, never
        # automatic replay of the ambiguous POST or a guessed next revision.
        async with http.stream(
            "POST",
            f"{path}/turns",
            json=turn_body(reset.json()["revision"], f"Read {source} and report the value."),
            headers=AUTH,
        ) as fresh:
            observed = await observe_body(fresh)
        assert (observed.outcome, observed.transport) == ("succeeded", "eof")
        assert "LOOPBACK-réceipt".encode() in observed.data
        assert any("LOOPBACK-réceipt" in str(receipt) for receipt in provider.receipts)
        assert posts == [f"{path}/turns"] * 2 and provider.calls == 3
    assert provider.closes == 1


async def test_loopback_terminal_survives_a_body_deadline_but_is_not_handback(
    tmp_path, runtime_for
):
    source = tmp_path / "terminal.txt"
    source.write_text("TERMINAL-RECEIPT\n", encoding="utf-8")
    provider = ProviderProbe(_read_script(source, "TERMINAL-RECEIPT"))
    runtime, _ = runtime_for(provider)
    eof_waiting = asyncio.Event()
    allow_eof = asyncio.Event()

    async def hold_eof():
        eof_waiting.set()
        await allow_eof.wait()

    async with wire_system(lambda: runtime, before_turn_eof=hold_eof) as (
        http,
        posts,
        turn_returned,
    ):
        path, revision = await open_session(http)
        try:
            async with http.stream(
                "POST",
                f"{path}/turns",
                json=turn_body(revision, f"Read {source} and report the value."),
                headers=AUTH,
            ) as response:
                # Hold only the empty ASGI body marking HTTP completion, not
                # the runtime terminal. Its bytes already went to the socket.
                await asyncio.wait_for(eof_waiting.wait(), 10)
                busy = (await http.get(path, headers=AUTH)).json()
                assert busy["state"] == "busy" and not turn_returned.is_set()
                refused = await http.post(
                    f"{path}/reset", json={"expected_revision": busy["revision"]}, headers=AUTH
                )
                assert refused.status_code == 409 and refused.json()["code"] == "session_busy"
                # Cancelling the read can itself close the HTTPX socket, so
                # check busy before the deadline and classify the body after it.
                observed = await observe_body(response, seconds=0.5)
                assert (observed.outcome, observed.transport) == ("succeeded", "deadline")
                assert b"TERMINAL-RECEIPT" in observed.data and provider.active == 0
        finally:
            allow_eof.set()
        await asyncio.wait_for(turn_returned.wait(), 5)
        ready = (await http.get(path, headers=AUTH)).json()
        assert ready["state"] == "ready" and ready["revision"] != busy["revision"]
        assert posts == [f"{path}/turns"] and provider.calls == 2
    assert provider.closes == 1


async def test_loopback_delete_conceals_session_and_holds_capacity_until_close(runtime_for):
    closing = asyncio.Event()
    allow_close = asyncio.Event()
    finished_http = asyncio.Event()

    async def note_eof():
        finished_http.set()

    class DelayedCloseProvider(ProviderProbe):
        async def close(self):
            closing.set()
            await allow_close.wait()
            await super().close()

    stopped = DelayedCloseProvider([], block_first=True)
    replacement = ProviderProbe([])
    builds = []

    def build():
        provider = (stopped, replacement)[len(builds)]
        builds.append(provider)
        return runtime_for(provider)[0]

    async with (
        wire_system(build, before_turn_eof=note_eof) as (http, posts, turn_returned),
        AsyncExitStack() as gates,
    ):
        # Even a create/stream-entry failure must unblock lifespan cleanup.
        gates.callback(allow_close.set)
        gates.callback(stopped.finish.set)
        gates.callback(stopped.resume.set)
        path, revision = await open_session(http)
        # Independent socket for DELETE while the first HTTP response remains open.
        async with http.stream(
            "POST", f"{path}/turns", json=turn_body(revision), headers=AUTH
        ) as response:
            async with asyncio.TaskGroup() as group:
                try:
                    await asyncio.wait_for(stopped.entered.wait(), 5)
                    stopped.resume.set()
                    await asyncio.wait_for(stopped.finalizing.wait(), 5)
                    read = group.create_task(observe_body(response))
                    delete = group.create_task(http.delete(path, headers=AUTH))
                    async with asyncio.timeout(5):
                        while (hidden := await http.get(path, headers=AUTH)).status_code == 200:
                            await asyncio.sleep(0.01)
                    missing = await http.get(f"{BASE}/missing", headers=AUTH)
                    assert (hidden.status_code, hidden.json()) == (404, missing.json())
                    assert not closing.is_set() and not delete.done() and not read.done()
                    full = await http.post(BASE, json={"definition_id": "read-only"}, headers=AUTH)
                    assert full.status_code == 429 and builds == [stopped]
                    assert not read.done() and not turn_returned.is_set()

                    stopped.finish.set()
                    await asyncio.wait_for(closing.wait(), 5)
                    await asyncio.wait_for(turn_returned.wait(), 5)
                    assert stopped.drained.is_set() and not delete.done()
                    full = await http.post(BASE, json={"definition_id": "read-only"}, headers=AUTH)
                    assert full.status_code == 429 and builds == [stopped]
                finally:
                    await gates.aclose()  # Unblock both owned tasks before TaskGroup exits.
            assert delete.result().status_code == 204
            observed = read.result()
            assert observed.outcome == "unknown" and b"turn_end" not in observed.data
            assert observed.transport == "incomplete_chunked" and not finished_http.is_set()
        next_path, _ = await open_session(http)
        assert next_path != path and builds == [stopped, replacement]
        assert posts == [f"{path}/turns"] and stopped.calls == 1 and replacement.calls == 0
    assert stopped.closes == 1 and replacement.closes == 1
