from __future__ import annotations

import importlib
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from victor.config.sandbox_settings import SandboxSettings
from victor.framework.agent import Agent
from victor.framework.client import VictorClient
from victor.framework.events import AgentExecutionEvent, EventType
from victor.framework.session_config import SessionConfig
from victor.framework.task import TaskResult
from victor.providers.base import CompletionResponse


class AgentOrchestratorMock(MagicMock):
    """MagicMock subclass whose type name satisfies Agent.__init__ validation."""


def _make_orchestrator() -> AgentOrchestratorMock:
    orchestrator = AgentOrchestratorMock()
    orchestrator.model = "test-model"
    orchestrator.provider = MagicMock()
    orchestrator.provider.name = "test-provider"
    orchestrator.get_stage = MagicMock(return_value=SimpleNamespace(value="INITIAL"))
    orchestrator._container = MagicMock()
    orchestrator.settings = SimpleNamespace(
        governance=SimpleNamespace(durable=False), sandbox=SandboxSettings()
    )
    return orchestrator


@pytest.mark.parametrize("enabled", [True, False])
async def test_explicit_planning_does_not_run_unsupported_runtime(enabled):
    from victor.framework.message_execution import execute_message, stream_message_events

    calls = []

    class Legacy:
        async def chat(self, message):
            calls.append(message)
            return CompletionResponse(content="direct", role="assistant")

        async def stream_chat(self, message):
            calls.append(message)
            yield None

    options = {
        "orchestrator": _make_orchestrator(),
        "execution_context": SimpleNamespace(services=SimpleNamespace(chat=Legacy())),
        "user_message": "hello",
        "use_planning": enabled,
    }
    result = await execute_message(**options)
    assert not result.success and "planning" in result.error
    events = [event async for event in stream_message_events(**options)]
    assert events[-1].type is EventType.STREAM_END and events[-1].success is False
    assert not calls

    client = VictorClient(SessionConfig(planning_enabled=enabled), container=object())
    client._initialized = True
    client._agent = SimpleNamespace(run=AsyncMock(), stream=Legacy().stream_chat)
    with pytest.raises(RuntimeError, match="planning"):
        await client.chat("hello")
    with pytest.raises(RuntimeError, match="planning"):
        await anext(client.stream("hello"))
    client._agent.run.assert_not_awaited()
    assert not calls


def test_prepare_message_prepends_context_but_preserves_response_message() -> None:
    from victor.framework.message_execution import prepare_message

    prepared = prepare_message("Fix the bug", {"file": "auth.py"})

    assert "File: auth.py" in prepared.runtime_message
    assert prepared.runtime_message.endswith("Fix the bug")
    assert prepared.response_message == "Fix the bug"


def test_message_execution_does_not_expose_runtime_resolution_helpers() -> None:
    import victor.framework.message_execution as message_execution

    assert not hasattr(message_execution, "resolve_chat_runtime")
    assert not hasattr(message_execution, "resolve_chat_service")
    assert not hasattr(message_execution, "resolve_execution_context")
    assert not hasattr(message_execution, "resolve_runtime_services")


@pytest.mark.asyncio
@pytest.mark.parametrize("shape", ["response", "mapping", "object"])
@pytest.mark.parametrize("verdict", [True, False, None, "false", 1])
async def test_execute_message_preserves_explicit_loop_verdict(shape, verdict):
    from victor.framework.message_execution import execute_message

    metadata = {"agentic_loop_success": verdict, "agentic_loop_error": "criterion unmet"}
    values = {"content": "Recovered presentation", "metadata": metadata}
    response = (
        CompletionResponse(**values)
        if shape == "response"
        else values if shape == "mapping" else SimpleNamespace(**values)
    )
    runtime = SimpleNamespace(chat=AsyncMock(return_value=response))
    result = await execute_message(
        orchestrator=_make_orchestrator(),
        execution_context=SimpleNamespace(services=SimpleNamespace(chat=runtime)),
        user_message="task",
    )
    assert result.success is (verdict is True)
    assert result.error is None if verdict is True else bool(result.error)
    assert result.content == "Recovered presentation"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "calls",
    [[], [{"id": "done", "tool": "write", "arguments": {"path": "proof"}, "success": True}]],
)
async def test_execute_message_uses_run_evidence_instead_of_pending_calls(calls):
    from victor.framework.message_execution import execute_message

    response = CompletionResponse(
        content="done",
        tool_calls=[{"id": "pending", "name": "write", "arguments": {"path": "never-executed"}}],
        metadata={"agentic_loop_success": True, "agentic_loop_tool_calls": calls},
    )
    runtime = SimpleNamespace(chat=AsyncMock(return_value=response))
    result = await execute_message(
        orchestrator=_make_orchestrator(),
        execution_context=SimpleNamespace(services=SimpleNamespace(chat=runtime)),
        user_message="task",
    )
    assert result.tool_calls == calls
    assert result.files_modified == (["proof"] if calls else [])
    assert response.tool_calls[0]["id"] == "pending"


@pytest.mark.asyncio
@pytest.mark.parametrize("success", [False, None, "false", 1])
async def test_unconfirmed_write_is_not_a_modified_file(success):
    from victor.framework.message_execution import execute_message

    response = CompletionResponse(
        content="task resolved",
        metadata={
            "agentic_loop_success": True,
            "agentic_loop_tool_calls": [
                {"tool": "write", "arguments": {"path": "unconfirmed"}, "success": success}
            ],
        },
    )
    runtime = SimpleNamespace(chat=AsyncMock(return_value=response))
    result = await execute_message(
        orchestrator=_make_orchestrator(),
        execution_context=SimpleNamespace(services=SimpleNamespace(chat=runtime)),
        user_message="task",
    )
    assert result.files_modified == []
    assert result.tool_calls[0]["success"] is False


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "evidence",
    [
        None,
        {},
        [None],
        [{"tool": "write", "arguments": "bad", "success": True}],
        [{"tool": [], "arguments": {}, "success": True}],
    ],
)
async def test_malformed_execution_evidence_fails_closed(evidence):
    from victor.framework.message_execution import execute_message

    response = CompletionResponse(
        content="claimed done",
        metadata={"agentic_loop_success": True, "agentic_loop_tool_calls": evidence},
    )
    runtime = SimpleNamespace(chat=AsyncMock(return_value=response))
    result = await execute_message(
        orchestrator=_make_orchestrator(),
        execution_context=SimpleNamespace(services=SimpleNamespace(chat=runtime)),
        user_message="task",
    )
    assert result.success is False and result.error
    assert result.tool_calls == []


@pytest.mark.asyncio
async def test_invalid_receipt_does_not_discard_another_confirmed_effect():
    from victor.framework.message_execution import execute_message

    response = CompletionResponse(
        content="partial",
        metadata={
            "agentic_loop_success": True,
            "agentic_loop_tool_calls": [
                {"tool": "write", "arguments": {"path": "confirmed"}, "success": True},
                None,
            ],
        },
    )
    runtime = SimpleNamespace(chat=AsyncMock(return_value=response))
    result = await execute_message(
        orchestrator=_make_orchestrator(),
        execution_context=SimpleNamespace(services=SimpleNamespace(chat=runtime)),
        user_message="task",
    )
    assert result.success is False and result.error
    assert result.files_modified == ["confirmed"]


def test_effect_helpers_do_not_return_non_string_paths_or_commands():
    result = TaskResult(
        content="result",
        tool_calls=[
            {"tool": name, "arguments": {"path": ["bad"], "command": ["bad"]}, "success": True}
            for name in ("write", "read", "bash")
        ],
    )
    assert (
        result.files_modified == [] and result.files_read == [] and result.commands_executed == []
    )


def test_skipped_tool_records_do_not_claim_file_or_command_effects():
    result = TaskResult(
        content="cached",
        tool_calls=[
            {
                "tool": name,
                "arguments": {"path": "old-file", "command": "echo old"},
                "success": True,
                "skipped": True,
            }
            for name in ("write", "read", "bash")
        ],
    )
    assert (
        result.files_modified == [] and result.files_read == [] and result.commands_executed == []
    )


@pytest.mark.asyncio
async def test_execute_message_normalizes_direct_response_output() -> None:
    from victor.framework.message_execution import execute_message

    orchestrator = _make_orchestrator()
    chat_service = SimpleNamespace(chat=AsyncMock(return_value="READY"))
    execution_context = SimpleNamespace(services=SimpleNamespace(chat=chat_service))

    result = await execute_message(
        orchestrator=orchestrator,
        execution_context=execution_context,
        user_message="Reply with exactly READY",
    )

    chat_service.chat.assert_awaited_once_with("Reply with exactly READY")
    assert result.success is True
    assert result.content == "READY"
    assert result.metadata["stage"] == "INITIAL"


@pytest.mark.asyncio
async def test_execute_message_can_forward_stream_flag_when_requested() -> None:
    from victor.framework.message_execution import execute_message

    orchestrator = _make_orchestrator()
    response = CompletionResponse(
        content="Streamed response",
        role="assistant",
        tool_calls=[],
        stop_reason="stop",
        usage=None,
        model="test-model",
    )
    chat_service = SimpleNamespace(chat=AsyncMock(return_value=response))
    execution_context = SimpleNamespace(services=SimpleNamespace(chat=chat_service))

    await execute_message(
        orchestrator=orchestrator,
        execution_context=execution_context,
        user_message="hello",
        stream=True,
        forward_stream_option=True,
    )

    chat_service.chat.assert_awaited_once_with("hello", stream=True)


@pytest.mark.asyncio
async def test_execute_message_forwards_runtime_context_overrides_when_supported() -> None:
    from victor.framework.message_execution import execute_message

    orchestrator = _make_orchestrator()
    response = CompletionResponse(
        content="Overlay response",
        role="assistant",
        tool_calls=[],
        stop_reason="stop",
        usage=None,
        model="test-model",
    )
    chat_service = SimpleNamespace(chat=AsyncMock(return_value=response))
    execution_context = SimpleNamespace(services=SimpleNamespace(chat=chat_service))
    runtime_context_overrides = {
        "prompt_overlays": [
            {
                "name": "decorator.doc_agent.system_prompt",
                "content": "You are a documentation writer.",
                "placement": "turn_prefix",
            }
        ]
    }

    await execute_message(
        orchestrator=orchestrator,
        execution_context=execution_context,
        user_message="write docs",
        runtime_context_overrides=runtime_context_overrides,
    )

    chat_service.chat.assert_awaited_once_with(
        "write docs",
        runtime_context_overrides=runtime_context_overrides,
    )


@pytest.mark.asyncio
async def test_execute_message_preserves_tool_calls_from_completion_like_objects() -> None:
    from victor.framework.message_execution import execute_message

    orchestrator = _make_orchestrator()
    tool_calls = [{"id": "call_1", "name": "read", "arguments": {"path": "a.py"}}]
    completion_like = SimpleNamespace(
        content="done",
        role="assistant",
        tool_calls=tool_calls,
        usage={"total_tokens": 1},
        stop_reason="stop",
        model="test-model",
    )
    chat_service = SimpleNamespace(chat=AsyncMock(return_value=completion_like))
    execution_context = SimpleNamespace(services=SimpleNamespace(chat=chat_service))

    result = await execute_message(
        orchestrator=orchestrator,
        execution_context=execution_context,
        user_message="Read a.py",
    )

    assert result.success is True
    assert result.tool_calls == tool_calls


@pytest.mark.asyncio
async def test_execute_message_attaches_task_report_metrics() -> None:
    from victor.framework.message_execution import execute_message

    orchestrator = _make_orchestrator()
    orchestrator.get_last_task_report = MagicMock(
        return_value={
            "task_id": "task-123",
            "api_prompt_tokens": 32,
            "api_completion_tokens": 14,
            "api_total_tokens": 46,
            "request_count": 3,
            "cache_read_tokens": 8,
            "cache_hit_rate": 0.2,
            "tool_schema_tokens": 144,
            "compaction_saved_tokens": 21,
            "compaction_messages_removed": 2,
            "total_cost_usd": 0.0042,
            "metadata": {
                "continuation_ledger": "Intent: fix auth; Plan: inspect tests; patch parser",
            },
        }
    )
    response = CompletionResponse(
        content="done",
        role="assistant",
        tool_calls=[],
        usage={"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
        stop_reason="stop",
        model="test-model",
    )
    chat_service = SimpleNamespace(chat=AsyncMock(return_value=response))
    execution_context = SimpleNamespace(services=SimpleNamespace(chat=chat_service))

    result = await execute_message(
        orchestrator=orchestrator,
        execution_context=execution_context,
        user_message="Fix auth flow",
    )

    assert result.metadata["tokens_input"] == 32
    assert result.metadata["tokens_output"] == 14
    assert result.metadata["tokens_used"] == 46
    assert result.metadata["turns"] == 3
    assert result.metadata["cached_tokens"] == 8
    assert result.metadata["cache_hit_rate"] == pytest.approx(0.2)
    assert result.metadata["tool_schema_tokens"] == 144
    assert result.metadata["compaction_saved_tokens"] == 21
    assert result.metadata["compaction_messages_removed"] == 2
    assert result.metadata["cost_usd_micros"] == 4200
    assert result.metadata["task_report"]["task_id"] == "task-123"


@pytest.mark.asyncio
async def test_iter_runtime_stream_events_uses_stream_with_events_for_chat_runtime() -> None:
    from victor.framework.message_execution import iter_runtime_stream_events

    runtime = SimpleNamespace(stream_chat=MagicMock())

    async def fake_stream_with_events(runtime_obj, prompt, **kwargs):
        assert runtime_obj is runtime
        assert prompt == "ping"
        assert kwargs["response_prompt"] == "ping"
        yield AgentExecutionEvent(type=EventType.CONTENT, content="pong")

    with patch("victor.framework._internal.stream_with_events", fake_stream_with_events):
        events = [event async for event in iter_runtime_stream_events(runtime, "ping")]

    assert len(events) == 1
    assert events[0].content == "pong"


@pytest.mark.asyncio
async def test_agent_run_delegates_to_shared_message_executor() -> None:
    orchestrator = _make_orchestrator()
    agent = Agent(orchestrator)
    expected = TaskResult(content="READY", success=True)
    agent_module = importlib.import_module("victor.framework.agent")

    with patch.object(
        agent_module, "execute_message", new=AsyncMock(return_value=expected)
    ) as mock_execute:
        result = await agent.run("Reply with exactly READY", context={"file": "auth.py"})

    assert result is expected
    executed_kwargs = mock_execute.await_args.kwargs
    # Consolidation PR 4: Agent.run always builds the structured
    # CallerRunContext from (overrides, context, settings).
    assert executed_kwargs["caller_run_context"].extra == {"file": "auth.py"}
    executed_kwargs.pop("caller_run_context")
    assert executed_kwargs == {
        "orchestrator": orchestrator,
        "execution_context": None,
        "user_message": "Reply with exactly READY",
        "context": {"file": "auth.py"},
    }


@pytest.mark.asyncio
async def test_agent_run_builds_caller_run_context_from_kwargs() -> None:
    """Consolidation PR 4: Agent.run/Agent.stream construct the structured
    CallerRunContext from (runtime_context_overrides, context, settings)."""
    from types import SimpleNamespace

    orchestrator = _make_orchestrator()
    orchestrator.settings = SimpleNamespace()
    agent = Agent(orchestrator)
    expected = TaskResult(content="READY", success=True)
    agent_module = importlib.import_module("victor.framework.agent")

    overrides = {"tool_budget": 134, "iteration_budget": 64}
    context = {"criteria": {"findings": 30}, "complete_on_key": "corpus_closed"}

    with patch.object(
        agent_module, "execute_message", new=AsyncMock(return_value=expected)
    ) as mock_execute:
        await agent.run("funded research", context=context, runtime_context_overrides=overrides)

    ctx = mock_execute.await_args.kwargs["caller_run_context"]
    assert ctx.tool_budget == 134
    assert ctx.iteration_budget == 64
    assert ctx.criteria == {"findings": 30}
    assert ctx.complete_on_key == "corpus_closed"


@pytest.mark.asyncio
async def test_victor_client_chat_delegates_to_shared_message_executor() -> None:
    config = SessionConfig.from_cli_flags(tool_budget=4, enable_smart_routing=True)
    client = VictorClient(config, container=object())
    orchestrator = _make_orchestrator()
    execution_context = SimpleNamespace(services=SimpleNamespace(chat=MagicMock()))

    class _FakeAgent:
        def __init__(self):
            self.execution_context = execution_context

        def get_orchestrator(self):
            return orchestrator

    client._agent = _FakeAgent()
    client._context = execution_context

    expected = TaskResult(
        content="Service response",
        tool_calls=[{"name": "read"}],
        success=True,
        metadata={"stage": "INITIAL"},
    )

    with patch(
        "victor.framework.client.execute_message",
        new=AsyncMock(return_value=expected),
    ) as mock_execute:
        result = await client.chat("ping", stream=True)

    assert isinstance(result, TaskResult)
    assert result.content == "Service response"
    assert result.tool_count == 1
    assert result.metadata["tool_budget"] == 4
    assert result.metadata["smart_routing"] is True
    mock_execute.assert_awaited_once_with(
        orchestrator=orchestrator,
        execution_context=execution_context,
        user_message="ping",
        stream=True,
        forward_stream_option=True,
        use_planning=None,
    )


def test_build_task_result_metadata_propagates_agentic_loop_iterations():
    """The real loop iteration count must reach TaskResult.metadata (A/B turn-count fix)."""
    from victor.framework.message_execution import _build_task_result_metadata

    response = SimpleNamespace(
        usage={}, model="m", stop_reason="stop", metadata={"agentic_loop_iterations": 6}
    )
    md = _build_task_result_metadata(SimpleNamespace(), response)
    assert md["agentic_loop_iterations"] == 6
    # absent on the response → 0 (harness then falls back to "turns"/proxy)
    md2 = _build_task_result_metadata(
        SimpleNamespace(),
        SimpleNamespace(usage={}, model="m", stop_reason="stop", metadata={}),
    )
    assert md2["agentic_loop_iterations"] == 0


@pytest.mark.asyncio
async def test_execute_message_forwards_run_context_when_supported() -> None:
    """FEP-0043: the structured caller context reaches the loop seam alongside
    the flattened prompt text, so state-seeded criteria gate the run."""
    from victor.framework.message_execution import execute_message

    orchestrator = _make_orchestrator()
    response = CompletionResponse(
        content="done",
        role="assistant",
        tool_calls=[],
        stop_reason="stop",
        usage=None,
        model="test-model",
    )
    chat_service = SimpleNamespace(chat=AsyncMock(return_value=response))
    execution_context = SimpleNamespace(services=SimpleNamespace(chat=chat_service))
    run_context = {"criteria": {"findings": 4}, "coverage": {"findings": [4, 8]}}

    await execute_message(
        orchestrator=orchestrator,
        execution_context=execution_context,
        user_message="research",
        context=run_context,
    )

    assert chat_service.chat.await_count == 1
    kwargs = chat_service.chat.await_args.kwargs
    assert kwargs["run_context"] == run_context


@pytest.mark.asyncio
async def test_stream_message_events_forwards_overrides_and_run_context_when_supported() -> None:
    """FEP-0043 streaming parity: Agent.stream's context and scoped runtime
    overrides reach the chat-stream seam alongside the flattened prompt."""
    from victor.framework.message_execution import stream_message_events

    captured = {}

    async def fake_stream_with_events(runtime_obj, prompt, **kwargs):
        captured["runtime"] = runtime_obj
        captured["prompt"] = prompt
        captured["kwargs"] = dict(kwargs)
        yield AgentExecutionEvent(type=EventType.STREAM_END, success=True)

    chat_service = SimpleNamespace(stream_chat=MagicMock())
    execution_context = SimpleNamespace(services=SimpleNamespace(chat=chat_service))
    run_context = {"criteria": {"findings": 4}}
    overrides = {"iteration_budget": 32}

    events = []
    with patch("victor.framework._internal.stream_with_events", fake_stream_with_events):
        async for event in stream_message_events(
            orchestrator=_make_orchestrator(),
            execution_context=execution_context,
            user_message="research",
            context=run_context,
            runtime_context_overrides=overrides,
        ):
            events.append(event)

    assert len(events) == 1
    assert captured["kwargs"]["run_context"] == run_context
    assert captured["kwargs"]["runtime_context_overrides"] == overrides
    assert captured["kwargs"]["response_prompt"] == "research"


async def test_stream_start_leaves_consumer_outside_run_and_member_scopes():
    from contextlib import aclosing

    from victor.framework.approval_pause import current_durable_pause_enabled
    from victor.framework.member_event_sink import current_member_sink
    from victor.framework.message_execution import stream_message_events
    from victor.runtime.policy_snapshot import current_run_policy_snapshot

    class Runtime:
        async def stream_chat(self, message):
            pytest.fail("closing at stream_start must not start the runtime")
            yield  # pragma: no cover

    orchestrator = _make_orchestrator()
    orchestrator.settings.governance.durable = True
    context = SimpleNamespace(services=SimpleNamespace(chat=Runtime()))
    before = (
        current_run_policy_snapshot(),
        current_member_sink.get(),
        current_durable_pause_enabled.get(),
    )
    async with aclosing(
        stream_message_events(
            orchestrator=orchestrator, execution_context=context, user_message="fixture"
        )
    ) as events:
        assert (await anext(events)).type is EventType.STREAM_START
        during = (
            current_run_policy_snapshot(),
            current_member_sink.get(),
            current_durable_pause_enabled.get(),
        )
    assert during == before
    assert (
        current_run_policy_snapshot(),
        current_member_sink.get(),
        current_durable_pause_enabled.get(),
    ) == before


@pytest.mark.asyncio
async def test_stream_with_events_sniffs_stream_chat_signature() -> None:
    """Legacy stream_chat(message-only) runtimes silently drop the new kwargs;
    keyword-aware runtimes receive them (same compatibility guard as chat())."""
    from victor.framework._internal import stream_with_events
    from victor.providers.base import StreamChunk

    modern_captured = {}
    legacy_captured = {}

    class ModernRuntime:
        async def stream_chat(self, message, **kwargs):
            modern_captured.update(kwargs)
            yield StreamChunk(content="ok", is_final=True, metadata={"agentic_loop_success": True})

    class LegacyRuntime:
        async def stream_chat(self, message):
            legacy_captured["message"] = message
            yield StreamChunk(content="ok", is_final=True, metadata={"agentic_loop_success": True})

    overrides = {"iteration_budget": 32}
    run_context = {"criteria": {"findings": 4}}

    events = [
        event
        async for event in stream_with_events(
            ModernRuntime(),
            "q",
            runtime_context_overrides=overrides,
            run_context=run_context,
        )
    ]
    assert events[-1].success is True
    assert modern_captured["runtime_context_overrides"] == overrides
    assert modern_captured["run_context"] == run_context

    events = [
        event
        async for event in stream_with_events(
            LegacyRuntime(),
            "q",
            runtime_context_overrides=overrides,
            run_context=run_context,
        )
    ]
    assert events[-1].success is True
    assert legacy_captured == {"message": "q"}


@pytest.mark.asyncio
async def test_iter_runtime_stream_events_forwards_overrides_and_run_context() -> None:
    from victor.framework.message_execution import iter_runtime_stream_events

    captured = {}

    async def fake_stream_with_events(runtime_obj, prompt, **kwargs):
        captured["kwargs"] = dict(kwargs)
        yield AgentExecutionEvent(type=EventType.CONTENT, content="pong")

    runtime = SimpleNamespace(stream_chat=MagicMock())

    with patch("victor.framework._internal.stream_with_events", fake_stream_with_events):
        events = [
            event
            async for event in iter_runtime_stream_events(
                runtime,
                "ping",
                runtime_context_overrides={"iteration_budget": 32},
                run_context={"criteria": {"findings": 4}},
            )
        ]

    assert len(events) == 1
    assert captured["kwargs"]["runtime_context_overrides"] == {"iteration_budget": 32}
    assert captured["kwargs"]["run_context"] == {"criteria": {"findings": 4}}


@pytest.mark.asyncio
async def test_execute_message_forwards_caller_run_context_object_when_supported() -> None:
    """Consolidation PR 4: execute_message passes the structured
    CallerRunContext object through to runtimes that accept it."""
    from victor.core.caller_run_context import CallerRunContext
    from victor.framework.message_execution import execute_message

    orchestrator = _make_orchestrator()
    response = CompletionResponse(
        content="done",
        role="assistant",
        tool_calls=[],
        stop_reason="stop",
        usage=None,
        model="test-model",
    )
    chat_service = SimpleNamespace(chat=AsyncMock(return_value=response))
    execution_context = SimpleNamespace(services=SimpleNamespace(chat=chat_service))
    caller_ctx = CallerRunContext.from_overrides_and_context(
        {"tool_budget": 134}, {"criteria": {"findings": 30}}, None
    )

    await execute_message(
        orchestrator=orchestrator,
        execution_context=execution_context,
        user_message="research",
        context={"criteria": {"findings": 30}},
        runtime_context_overrides={"tool_budget": 134},
        caller_run_context=caller_ctx,
    )

    kwargs = chat_service.chat.await_args.kwargs
    assert kwargs["caller_run_context"] is caller_ctx


@pytest.mark.asyncio
async def test_execute_message_drops_caller_run_context_object_on_legacy_runtime() -> None:
    """Legacy chat(message-only) runtimes silently drop the object (signature
    sniffing); no TypeError is raised."""
    from victor.core.caller_run_context import CallerRunContext
    from victor.framework.message_execution import execute_message

    orchestrator = _make_orchestrator()
    response = CompletionResponse(
        content="done",
        role="assistant",
        tool_calls=[],
        stop_reason="stop",
        usage=None,
        model="test-model",
    )

    class LegacyChatService:
        async def chat(self, message):
            return response

    execution_context = SimpleNamespace(services=SimpleNamespace(chat=LegacyChatService()))
    caller_ctx = CallerRunContext.from_overrides_and_context(
        {"tool_budget": 134}, {"criteria": {"findings": 30}}, None
    )

    result = await execute_message(
        orchestrator=orchestrator,
        execution_context=execution_context,
        user_message="research",
        caller_run_context=caller_ctx,
    )

    assert result.success is True


@pytest.mark.asyncio
async def test_stream_message_events_forwards_caller_run_context_object() -> None:
    """The structured object reaches stream_with_events alongside the raw
    kwargs when the caller supplied it."""
    from victor.core.caller_run_context import CallerRunContext
    from victor.framework.message_execution import stream_message_events

    captured = {}

    async def fake_stream_with_events(runtime_obj, prompt, **kwargs):
        captured["kwargs"] = dict(kwargs)
        yield AgentExecutionEvent(type=EventType.STREAM_END, success=True)

    chat_service = SimpleNamespace(stream_chat=MagicMock())
    execution_context = SimpleNamespace(services=SimpleNamespace(chat=chat_service))
    caller_ctx = CallerRunContext.from_overrides_and_context(
        {"iteration_budget": 32}, {"criteria": {"findings": 4}}, None
    )

    with patch("victor.framework._internal.stream_with_events", fake_stream_with_events):
        async for _ in stream_message_events(
            orchestrator=_make_orchestrator(),
            execution_context=execution_context,
            user_message="research",
            runtime_context_overrides={"iteration_budget": 32},
            caller_run_context=caller_ctx,
        ):
            pass

    assert captured["kwargs"]["caller_run_context"] is caller_ctx
    assert captured["kwargs"]["runtime_context_overrides"] == {"iteration_budget": 32}


def test_gateway_unknown_price_survives_framework_metadata_without_fallback_to_native_cost():
    from victor.framework.message_execution import _build_task_result_metadata

    report = {"total_cost_usd": None, "metadata": {"pricing_coverage": {"unavailable": 1}}}
    orchestrator = SimpleNamespace(get_last_task_report=lambda: report)
    response = CompletionResponse(
        content="reply",
        role="assistant",
        usage={"prompt_tokens": 8, "completion_tokens": 4, "cost_in_usd_ticks": 999},
    )
    metadata = _build_task_result_metadata(orchestrator, response)
    assert metadata["cost_usd_micros"] is None
    assert metadata["pricing_status"] == "unavailable"
    assert metadata["task_report"] == report


@pytest.mark.parametrize("vendor_cost", [None, 999])
def test_gateway_response_without_task_report_retains_unavailable_price(vendor_cost):
    from victor.framework.message_execution import _build_task_result_metadata

    usage = {"prompt_tokens": 2, "completion_tokens": 1}
    if vendor_cost is not None:
        usage["cost_in_usd_ticks"] = vendor_cost
    response = CompletionResponse(
        content="reply",
        role="assistant",
        usage=usage,
        metadata={"sandhi_usage": {"usage_basis": "gateway_client_projection"}},
    )
    metadata = _build_task_result_metadata(SimpleNamespace(), response)
    assert metadata["cost_usd_micros"] is None
    assert metadata["pricing_status"] == "unavailable"


@pytest.mark.asyncio
async def test_graph_paused_turn_becomes_a_paused_task_result() -> None:
    """FEP-0032/FOU-D4: metadata["paused"] promotes to status="paused" with
    the resume thread, instead of an ordinary (failed) verdict."""
    from types import SimpleNamespace
    from unittest.mock import AsyncMock

    from victor.framework.message_execution import execute_message

    metadata = {"paused": {"thread_id": "run-42", "next_node": "act"}}
    response = CompletionResponse(content="partial output", metadata=metadata)
    runtime = SimpleNamespace(chat=AsyncMock(return_value=response))
    result = await execute_message(
        orchestrator=_make_orchestrator(),
        execution_context=SimpleNamespace(services=SimpleNamespace(chat=runtime)),
        user_message="task",
    )
    assert result.status == "paused"
    assert result.resume_thread_id == "run-42"


@pytest.mark.asyncio
async def test_turn_without_pause_keeps_default_status() -> None:
    from types import SimpleNamespace
    from unittest.mock import AsyncMock

    from victor.framework.message_execution import execute_message

    response = CompletionResponse(content="done", metadata={})
    runtime = SimpleNamespace(chat=AsyncMock(return_value=response))
    result = await execute_message(
        orchestrator=_make_orchestrator(),
        execution_context=SimpleNamespace(services=SimpleNamespace(chat=runtime)),
        user_message="task",
    )
    assert result.status == "ok"
    assert result.resume_thread_id is None
