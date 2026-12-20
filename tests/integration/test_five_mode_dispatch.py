"""Qualify the five session modes through the public client and real file tools."""

import asyncio
from collections import deque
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
