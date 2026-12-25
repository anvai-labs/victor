# Copyright 2025 Vijaykumar Singh <vijay@anvaiops.com>
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Tests for ChatService implementation."""

import asyncio
import inspect
from unittest import mock

import pytest

from victor.agent.runtime.context import AgentRuntimeContext
from victor.agent.session_cost_tracker import SessionCostTracker
from victor.agent.services.chat_service import ChatService, ChatServiceConfig
from victor.agent.services.metrics_service import AgentMetricsService
from victor.providers.base import CompletionResponse, StreamChunk

# =============================================================================
# Mock Dependencies
# =============================================================================


class _BoundTurnRuntime:
    """Small callback-backed turn runtime for ChatService boundary tests."""

    def __init__(self, *, enter=None, exit=None, start=None, finish=None, runtime_context=None):
        self.runtime_context = runtime_context or (
            lambda: AgentRuntimeContext("root_agent", "Test Root", "supervisor", "test-session")
        )
        self._enter = enter
        self._exit = exit
        self._start = start
        self._finish = finish

    def resolve_runtime_context(self):
        return self.runtime_context()

    def enter(self, *args, **kwargs):
        return self._enter(*args, **kwargs) if self._enter is not None else None

    def exit(self, *args, **kwargs):
        return self._exit(*args, **kwargs) if self._exit is not None else None

    def start_task_report(self, *args, **kwargs):
        return self._start(*args, **kwargs) if self._start is not None else None

    def finish_task_report(self, *args, **kwargs):
        return self._finish(*args, **kwargs) if self._finish is not None else None


class MockProviderService:
    """Mock provider service."""

    def __init__(self):
        self.healthy = True
        self.current_provider = self

    def is_healthy(self):
        return self.healthy

    def get_current_provider(self):
        return self

    async def chat_completion(self, messages, **kwargs):
        from victor.providers.base import CompletionResponse

        return CompletionResponse(
            content="Mock response",
            stop_reason="stop",
            usage={"prompt_tokens": 10, "completion_tokens": 20},
        )

    async def stream_completion(self, messages, **kwargs):
        from victor.providers.base import StreamChunk

        yield StreamChunk(content="Mock chunk")

    async def check_provider_health(self, provider=None):
        return True


class MockToolService:
    """Mock tool service."""

    def __init__(self):
        self.healthy = True
        self.tools_executed = []
        self.turn_resets = 0

    def is_healthy(self):
        return self.healthy

    def start_new_turn(self):
        self.turn_resets += 1

    def reset_tool_budget(self):
        self.turn_resets += 1

    async def execute_tool(self, tool_name, arguments):
        from victor.tools.base import ToolResult

        self.tools_executed.append((tool_name, arguments))
        return ToolResult(success=True, output=f"Executed {tool_name}")


class MockContextService:
    """Mock context service."""

    def __init__(self):
        self.healthy = True
        self.messages = []
        self.overflow = False

    def is_healthy(self):
        return self.healthy

    async def check_context_overflow(self):
        return self.overflow

    async def compact_context(self):
        self.messages = self.messages[-6:]

    def get_messages(self):
        return self.messages

    def add_message(self, message):
        self.messages.append(message)

    def clear_messages(self, retain_system=True):
        self.messages.clear()


class MockRecoveryService:
    """Mock recovery service."""

    def __init__(self):
        self.recovery_attempts = 0

    def is_healthy(self):
        return True

    async def execute_recovery(self, context):
        self.recovery_attempts += 1
        return False  # Recovery fails by default


class MockConversationController:
    """Mock conversation controller."""

    def __init__(self):
        self.reset_count = 0

    def reset(self):
        self.reset_count += 1


class MockStreamingCoordinator:
    """Mock streaming coordinator."""

    pass


class FailingMemoryManager:
    def __init__(self, close_failure=False):
        self.close_calls = 0
        self.close_failure = close_failure

    def add_message(self, **kwargs):
        raise RuntimeError("database is locked")

    def close_thread_connection(self):
        self.close_calls += 1
        if self.close_failure:
            raise RuntimeError("injected close failure")


@pytest.mark.asyncio
@pytest.mark.parametrize("close_failure", [False, True])
async def test_persist_message_background_failure_is_consumed(close_failure, caplog):
    """Background persistence failures should not surface as event-loop errors."""
    loop = asyncio.get_running_loop()
    exceptions = []
    memory = FailingMemoryManager(close_failure)
    previous_handler = loop.get_exception_handler()
    loop.set_exception_handler(lambda _loop, context: exceptions.append(context))

    try:
        ChatService.persist_message(
            "assistant",
            "hello",
            memory,
            "session-1",
            usage_logger=None,
        )
        await asyncio.sleep(0.05)
    finally:
        loop.set_exception_handler(previous_handler)

    assert exceptions == []
    assert memory.close_calls == 1
    assert ("connection cleanup failed" in caplog.text) is close_failure


async def test_background_cleanup_preserves_propagating_cancellation(monkeypatch):
    loop = asyncio.get_running_loop()
    callbacks = []
    cancelled = asyncio.CancelledError("primary cancellation")
    memory = mock.Mock()
    memory.add_message.side_effect = cancelled
    memory.close_thread_connection.side_effect = OSError("cleanup failed")

    def capture(_executor, callback):
        callbacks.append(callback)
        future = loop.create_future()
        future.set_result(None)
        return future

    monkeypatch.setattr(loop, "run_in_executor", capture)
    ChatService.persist_message("assistant", "message", memory, "session", usage_logger=None)
    with pytest.raises(asyncio.CancelledError) as caught:
        callbacks[0]()
    assert caught.value is cancelled
    assert any("OSError" in note for note in cancelled.__notes__)
    memory.close_thread_connection.assert_called_once()


@pytest.mark.parametrize("write_failure", [False, True])
async def test_background_persistence_releases_worker_connection_only(
    tmp_path, monkeypatch, write_failure
):
    """Real SQLite handles close after each worker job; the caller stays usable."""
    import sqlite3
    from concurrent.futures import ThreadPoolExecutor
    from victor.agent.conversation.store import ConversationStore

    store = ConversationStore(db_path=tmp_path / "conversation.db")
    session = store.create_session(project_path=str(tmp_path))
    caller = store._get_connection()
    worker_connections = []
    futures = []
    add_message = store.add_message
    loop = asyncio.get_running_loop()

    def write(**kwargs):
        worker_connections.append(store._get_connection())
        if write_failure:
            raise RuntimeError("injected write failure")
        return add_message(**kwargs)

    monkeypatch.setattr(store, "add_message", write)
    with ThreadPoolExecutor(max_workers=1) as executor:

        def submit(_executor, callback):
            future = asyncio.wrap_future(executor.submit(callback))
            futures.append(future)
            return future

        monkeypatch.setattr(loop, "run_in_executor", submit)
        try:
            for index in range(3):
                ChatService.persist_message(
                    "assistant", f"message-{index}", store, session.session_id, usage_logger=None
                )
                await asyncio.wait_for(futures[-1], timeout=5)
            assert caller.execute("SELECT COUNT(*) FROM messages").fetchone()[0] == (
                0 if write_failure else 3
            )
            for connection in worker_connections:
                with pytest.raises(sqlite3.ProgrammingError, match="closed"):
                    connection.execute("SELECT 1")
        finally:
            for connection in worker_connections:
                connection.close()
            store.close_thread_connection()
            store.close_thread_connection()


# =============================================================================
# Base Test Class with Helper Methods
# =============================================================================


class BaseChatServiceTest:
    """Base class for ChatService tests with helper methods."""

    def _create_test_service(self, config=None):
        """Create a test ChatService with mocked dependencies."""
        if config is None:
            config = ChatServiceConfig()

        provider = MockProviderService()
        tools = MockToolService()
        context = MockContextService()
        recovery = MockRecoveryService()
        conversation = MockConversationController()
        streaming = MockStreamingCoordinator()

        service = ChatService(
            config=config,
            provider_service=provider,
            tool_service=tools,
            context_service=context,
            recovery_service=recovery,
            conversation_controller=conversation,
            streaming_coordinator=streaming,
        )
        service.bind_runtime_components(turn_runtime=_BoundTurnRuntime())

        return service


# =============================================================================
# Tests
# =============================================================================


class TestChatServiceConfig(BaseChatServiceTest):
    """Tests for ChatServiceConfig."""

    def test_default_config(self):
        """Test default configuration values."""
        config = ChatServiceConfig()

        assert config.max_iterations == 1000  # 5x'd 2026-10-31 stamina budgets
        assert config.max_continuation_prompts == 3
        assert config.stream_chunk_size == 100
        assert config.enable_response_caching is True

    def test_custom_config(self):
        """Test custom configuration values."""
        config = ChatServiceConfig(
            max_iterations=100,
            max_continuation_prompts=5,
            stream_chunk_size=200,
            enable_response_caching=False,
        )

        assert config.max_iterations == 100
        assert config.max_continuation_prompts == 5
        assert config.stream_chunk_size == 200
        assert config.enable_response_caching is False


class TestChatServiceInit(BaseChatServiceTest):
    """Tests for ChatService initialization."""

    def test_initialization(self):
        """Test service initialization with all dependencies."""
        config = ChatServiceConfig()
        provider = MockProviderService()
        tools = MockToolService()
        context = MockContextService()
        recovery = MockRecoveryService()
        conversation = MockConversationController()
        streaming = MockStreamingCoordinator()

        service = ChatService(
            config=config,
            provider_service=provider,
            tool_service=tools,
            context_service=context,
            recovery_service=recovery,
            conversation_controller=conversation,
            streaming_coordinator=streaming,
        )
        service.bind_runtime_components(turn_runtime=_BoundTurnRuntime())

        assert service._config is config
        assert service._provider is provider
        assert service._tools is tools
        assert service._context is context
        assert service._recovery is recovery
        assert service._conversation is conversation
        assert service._streaming is streaming


class TestChatServiceHealth(BaseChatServiceTest):
    """Tests for ChatService health checks."""

    def test_is_healthy_all_services_healthy(self):
        """Test health check when all services are healthy."""
        service = self._create_test_service()
        assert service.is_healthy() is True

    def test_is_healthy_provider_unhealthy(self):
        """Test health check when provider is unhealthy."""
        service = self._create_test_service()
        service._provider.healthy = False
        assert service.is_healthy() is False

    def test_is_healthy_tools_unhealthy(self):
        """Test health check when tools are unhealthy."""
        service = self._create_test_service()
        service._tools.healthy = False
        assert service.is_healthy() is False

    def test_is_healthy_context_unhealthy(self):
        """Test health check when context is unhealthy."""
        service = self._create_test_service()
        service._context.healthy = False
        assert service.is_healthy() is False


class TestChatServiceReset(BaseChatServiceTest):
    """Tests for ChatService.reset_conversation method."""

    def test_reset_conversation(self):
        """Test conversation reset."""
        service = self._create_test_service()

        # Add some context
        service._context.messages = [{"role": "user", "content": "test"}]

        service.reset_conversation()

        assert service._context.messages == []
        assert service._conversation.reset_count == 1
        assert service.get_last_task_report() is None

    def test_conversation_trace_is_bounded_and_flattens_tool_calls(self):
        service = self._create_test_service()
        service._context.messages = [
            {"role": "user", "content": "x" * 600},
            {
                "role": "assistant",
                "content": "done",
                "tool_calls": [
                    {
                        "function": {
                            "name": "read_file",
                            "arguments": {"path": "a" * 600},
                        }
                    }
                ],
            },
        ]

        trace = service.get_conversation_trace()

        assert len(trace["messages"][0]["content"]) == 500
        assert trace["tool_calls"][0]["name"] == "read_file"
        assert len(trace["tool_calls"][0]["arguments"]) == 500
        assert trace["turns"] == 1


class TestChatServiceDictBasedContext(BaseChatServiceTest):
    """Bound runtimes should support dict-based ContextServiceProtocol writes."""

    @pytest.mark.asyncio
    async def test_chat_records_user_and_assistant_messages_in_dict_based_context(self):
        service = self._create_test_service()
        response = CompletionResponse(content="done", role="assistant", stop_reason="stop")

        class _TurnExecutor:
            async def execute_agentic_loop(self, user_message):
                service._context.add_message({"role": "user", "content": user_message})
                service._context.add_message({"role": "assistant", "content": response.content})
                return response

        service.bind_runtime_components(turn_executor=_TurnExecutor())

        result = await service.chat("hello")

        assert result is response
        assert [message["role"] for message in service._context.messages] == [
            "user",
            "assistant",
        ]
        assert [message["content"] for message in service._context.messages] == [
            "hello",
            "done",
        ]

    @pytest.mark.asyncio
    async def test_chat_passes_runtime_context_overrides_to_bound_executor(self):
        service = self._create_test_service()
        response = CompletionResponse(content="done", role="assistant", stop_reason="stop")
        observed = {}

        class _TurnExecutor:
            async def execute_agentic_loop(self, user_message, runtime_context_overrides=None):
                observed["user_message"] = user_message
                observed["runtime_context_overrides"] = runtime_context_overrides
                return response

        service.bind_runtime_components(turn_executor=_TurnExecutor())
        runtime_context_overrides = {
            "prompt_overlays": [
                {
                    "name": "test.scoped_prompt",
                    "content": "Scoped prompt",
                    "placement": "turn_prefix",
                }
            ]
        }

        result = await service.chat(
            "hello",
            runtime_context_overrides=runtime_context_overrides,
        )

        assert result is response
        assert observed == {
            "user_message": "hello",
            "runtime_context_overrides": runtime_context_overrides,
        }

    @pytest.mark.asyncio
    async def test_chat_passes_run_context_to_bound_executor(self):
        """FEP-0043: the structured caller run context survives the chat seam
        and reaches the bound executor alongside the flattened prompt text."""
        service = self._create_test_service()
        response = CompletionResponse(content="done", role="assistant", stop_reason="stop")
        observed = {}

        class _TurnExecutor:
            async def execute_agentic_loop(self, user_message, run_context=None):
                observed["user_message"] = user_message
                observed["run_context"] = run_context
                return response

        service.bind_runtime_components(turn_executor=_TurnExecutor())
        run_context = {"criteria": {"findings": 4}}

        result = await service.chat("hello", run_context=run_context)

        assert result is response
        assert observed == {"user_message": "hello", "run_context": run_context}

    def test_add_tool_result_supports_dict_based_context_protocol(self):
        service = self._create_test_service()
        result = mock.MagicMock(output="tool output", error=None)

        service._add_tool_result_to_context(
            "read",
            result,
            tool_call_id="call-1",
            formatted_content="formatted output",
        )

        tool_message = service._context.messages[-1]
        assert tool_message["role"] == "tool"
        assert tool_message["content"] == "formatted output"
        assert tool_message["tool_call_id"] == "call-1"
        assert tool_message["name"] == "read"


class TestChatServiceControllerBackedContext(BaseChatServiceTest):
    """Bound runtimes should share conversation state with controller-backed context."""

    def _create_controller_backed_service(self):
        from victor.agent.conversation.controller import ConversationController
        from victor.agent.services.adapters.context_adapter import ContextServiceAdapter

        config = ChatServiceConfig()
        provider = MockProviderService()
        tools = MockToolService()
        controller = ConversationController()
        context = ContextServiceAdapter(controller)
        recovery = MockRecoveryService()
        streaming = MockStreamingCoordinator()

        service = ChatService(
            config=config,
            provider_service=provider,
            tool_service=tools,
            context_service=context,
            recovery_service=recovery,
            conversation_controller=controller,
            streaming_coordinator=streaming,
        )
        service.bind_runtime_components(turn_runtime=_BoundTurnRuntime())
        return service, controller

    @pytest.mark.asyncio
    async def test_chat_records_user_and_assistant_messages_in_controller_backed_context(
        self,
    ):
        service, controller = self._create_controller_backed_service()
        response = CompletionResponse(content="done", role="assistant", stop_reason="stop")

        class _TurnExecutor:
            async def execute_agentic_loop(self, user_message):
                controller.add_message("user", user_message)
                controller.add_message("assistant", response.content)
                return response

        service.bind_runtime_components(turn_executor=_TurnExecutor())

        result = await service.chat("hello")

        assert result is response
        assert [message.role for message in controller.messages] == [
            "user",
            "assistant",
        ]
        assert [message.content for message in controller.messages] == ["hello", "done"]

    def test_add_tool_result_supports_controller_backed_context_adapter(self):
        service, controller = self._create_controller_backed_service()
        result = mock.MagicMock(output="tool output", error=None)

        service._add_tool_result_to_context(
            "read",
            result,
            tool_call_id="call-1",
            formatted_content="formatted output",
        )

        tool_message = controller.messages[-1]
        assert tool_message.role == "tool"
        assert tool_message.content == "formatted output"
        assert tool_message.tool_call_id == "call-1"
        assert tool_message.name == "read"

    def test_reset_conversation_preserves_system_prompt_without_double_reset(self):
        service, controller = self._create_controller_backed_service()
        controller.set_system_prompt("system prompt")
        controller.ensure_system_message()
        controller.add_message("user", "hello")
        controller.reset = mock.MagicMock(wraps=controller.reset)

        service.reset_conversation()

        assert controller.reset.call_count == 1
        assert [message.role for message in controller.messages] == ["system"]
        assert [message.content for message in controller.messages] == ["system prompt"]

    @pytest.mark.asyncio
    async def test_chat_replenishes_tool_budget_per_prompt_and_preserves_usage_stats(
        self,
    ):
        from victor.agent.services.tool_service import ToolService, ToolServiceConfig
        from victor.tools.base import ToolResult

        tool_executor = mock.Mock()
        tool_executor.execute = mock.AsyncMock(return_value=ToolResult(success=True, output="ok"))
        tool_service = ToolService(
            config=ToolServiceConfig(default_tool_budget=1, enable_caching=False),
            tool_selector=mock.Mock(),
            tool_executor=tool_executor,
            tool_registrar=mock.Mock(),
        )

        service = ChatService(
            config=ChatServiceConfig(),
            provider_service=MockProviderService(),
            tool_service=tool_service,
            context_service=MockContextService(),
            recovery_service=MockRecoveryService(),
            conversation_controller=MockConversationController(),
            streaming_coordinator=MockStreamingCoordinator(),
        )
        service.bind_runtime_components(turn_runtime=_BoundTurnRuntime())

        class _TurnExecutor:
            async def execute_agentic_loop(self, user_message):
                await tool_service.execute_tool("read", {"prompt": user_message})
                return CompletionResponse(
                    content=f"done:{user_message}",
                    role="assistant",
                    stop_reason="stop",
                )

        service.bind_runtime_components(turn_executor=_TurnExecutor())

        first = await service.chat("first prompt")
        second = await service.chat("second prompt")

        assert first.content == "done:first prompt"
        assert second.content == "done:second prompt"
        assert tool_service.budget_used == 1
        assert tool_service.get_tool_usage_stats()["total_calls"] == 2
        assert tool_executor.execute.await_count == 2

    @pytest.mark.asyncio
    async def test_stream_chat_replenishes_tool_budget_per_prompt_and_preserves_usage_stats(
        self,
    ):
        from victor.agent.services.tool_service import ToolService, ToolServiceConfig
        from victor.tools.base import ToolResult

        tool_executor = mock.Mock()
        tool_executor.execute = mock.AsyncMock(return_value=ToolResult(success=True, output="ok"))
        tool_service = ToolService(
            config=ToolServiceConfig(default_tool_budget=1, enable_caching=False),
            tool_selector=mock.Mock(),
            tool_executor=tool_executor,
            tool_registrar=mock.Mock(),
        )

        service = ChatService(
            config=ChatServiceConfig(),
            provider_service=MockProviderService(),
            tool_service=tool_service,
            context_service=MockContextService(),
            recovery_service=MockRecoveryService(),
            conversation_controller=MockConversationController(),
            streaming_coordinator=MockStreamingCoordinator(),
        )
        service.bind_runtime_components(turn_runtime=_BoundTurnRuntime())

        async def _stream_handler(user_message, **kwargs):
            await tool_service.execute_tool("read", {"prompt": user_message})
            yield StreamChunk(content=f"done:{user_message}", is_final=True)

        service.bind_runtime_components(stream_chat_handler=_stream_handler)

        first = [chunk async for chunk in service.stream_chat("first prompt")]
        second = [chunk async for chunk in service.stream_chat("second prompt")]

        assert [chunk.content for chunk in first] == ["done:first prompt"]
        assert [chunk.content for chunk in second] == ["done:second prompt"]
        assert tool_service.budget_used == 1
        assert tool_service.get_tool_usage_stats()["total_calls"] == 2
        assert tool_executor.execute.await_count == 2

    def test_chat_service_declares_single_keyword_based_context_helpers(self):
        source = inspect.getsource(ChatService)

        assert source.count("def _add_user_message_to_context(") == 1
        assert source.count("def _add_assistant_message_to_context(") == 1
        assert "self._context.add_message(msg)" not in source


class TestChatServicePlanningStreaming(BaseChatServiceTest):
    """Tests for planning-aware streaming behavior."""

    @pytest.mark.asyncio
    @pytest.mark.parametrize("success", [True, False])
    @pytest.mark.parametrize("delivery", ["chunks", "buffered", "events"])
    @pytest.mark.parametrize("reported_usage", [True, False])
    async def test_stream_chat_auto_detects_plan_mode_requests(
        self, success, delivery, reported_usage
    ):
        from victor.agent.planning.base import PlanResult
        from victor.agent.planning.readable_schema import ReadableTaskPlan, TaskComplexity
        from victor.agent.services.planning_runtime import PlanningRuntimeService
        from victor.framework._internal import stream_with_events
        from victor.framework.events import EventType

        service = self._create_test_service()
        planning_response = CompletionResponse(
            content="planned",
            role="assistant",
            stop_reason="length" if reported_usage else None,
            usage=(
                {"prompt_tokens": 7, "completion_tokens": 3, "total_tokens": 10}
                if reported_usage
                else None
            ),
            metadata={"agentic_loop_success": True},
        )
        plan = ReadableTaskPlan(
            name="Audit",
            desc="Inspect code",
            complexity=TaskComplexity.COMPLEX,
            steps=[["1", "research", "Inspect code", "read"]],
        )
        PlanningRuntimeService._attach_planning_response_metadata(
            planning_response,
            plan,
            PlanResult(plan_id="audit", success=success, total_steps=2, steps_completed=1),
        )
        planning_handler = mock.AsyncMock(return_value=planning_response)
        finished = []

        async def unused_stream(user_message, **kwargs):
            raise AssertionError("Planning must not replay through direct streaming")
            yield

        service.bind_runtime_components(
            planning_handler=planning_handler,
            stream_chat_handler=unused_stream,
            turn_runtime=_BoundTurnRuntime(
                finish=lambda ok, **kwargs: finished.append(ok),
            ),
        )
        prompt = "continue addressing the findings in plan mode"
        if delivery == "events":
            events = [event async for event in stream_with_events(service, prompt)]
            terminal = events[-1]
            assert terminal.type is EventType.STREAM_END
            assert terminal.success is success
            assert any(event.type is EventType.ERROR for event in events) is (not success)
        else:
            if delivery == "buffered":
                response = await service.chat(prompt, stream=True, use_planning=True)
            else:
                chunks = [chunk async for chunk in service.stream_chat(prompt)]
                assert len(chunks) == 1 and chunks[0].is_final
                response = chunks[0]
            assert response.content == "planned"
            assert response.metadata == planning_response.metadata
            assert response.usage == planning_response.usage
            assert response.stop_reason == planning_response.stop_reason
        assert finished == [success]
        if delivery == "buffered":
            planning_handler.assert_awaited_once_with(prompt, force=True)
        else:
            planning_handler.assert_awaited_once_with(prompt)

    @pytest.mark.asyncio
    async def test_stream_chat_preserves_live_streaming_for_auto_complexity_requests(
        self,
    ):
        service = self._create_test_service()
        planning_response = CompletionResponse(content="planned", role="assistant")
        planning_handler = mock.AsyncMock(return_value=planning_response)
        streamed_messages = []

        async def _stream_handler(user_message, **kwargs):
            streamed_messages.append(user_message)
            yield StreamChunk(content=f"stream:{user_message}", is_final=True)

        service.bind_runtime_components(
            planning_handler=planning_handler,
            stream_chat_handler=_stream_handler,
        )

        chunks = [
            chunk
            async for chunk in service.stream_chat(
                "Review the graph related codebase and identify structural design weaknesses."
            )
        ]

        assert [chunk.content for chunk in chunks] == [
            "stream:Review the graph related codebase and identify structural design weaknesses."
        ]
        planning_handler.assert_not_awaited()
        assert streamed_messages == [
            "Review the graph related codebase and identify structural design weaknesses."
        ]

    @pytest.mark.asyncio
    async def test_stream_chat_auto_detects_checklist_first_requests(self):
        service = self._create_test_service()
        planning_response = CompletionResponse(content="checklist", role="assistant")
        planning_handler = mock.AsyncMock(return_value=planning_response)
        stream_handler_called = False

        async def _stream_handler(user_message, **kwargs):
            nonlocal stream_handler_called
            stream_handler_called = True
            yield StreamChunk(content=f"stream:{user_message}", is_final=True)

        service.bind_runtime_components(
            planning_handler=planning_handler,
            stream_chat_handler=_stream_handler,
        )

        prompt = (
            "Review this Rust workspace by creating a checklist first and showing me, "
            "then go module by module."
        )
        chunks = [chunk async for chunk in service.stream_chat(prompt)]

        assert [chunk.content for chunk in chunks] == ["checklist"]
        assert chunks[0].is_final is True
        planning_handler.assert_awaited_once_with(prompt)
        assert stream_handler_called is False

    @pytest.mark.asyncio
    async def test_chat_stream_forwards_use_planning_to_stream_runtime(self):
        service = self._create_test_service()
        planning_response = CompletionResponse(content="planned", role="assistant")
        planning_handler = mock.AsyncMock(return_value=planning_response)
        stream_handler_called = False

        async def _stream_handler(user_message, **kwargs):
            nonlocal stream_handler_called
            stream_handler_called = True
            yield StreamChunk(content=f"stream:{user_message}", is_final=True)

        service.bind_runtime_components(
            planning_handler=planning_handler,
            stream_chat_handler=_stream_handler,
        )

        response = await service.chat(
            "quick prompt",
            stream=True,
            use_planning=True,
        )

        assert response.content == "planned"
        planning_handler.assert_awaited_once_with("quick prompt", force=True)
        assert stream_handler_called is False

    @pytest.mark.parametrize("verdicts", [[False, True], [True, False], ["false"], [None], [1]])
    @pytest.mark.parametrize("delivery", ["chunks", "buffered", "aggregate"])
    async def test_stream_rejects_invalid_verdicts_before_reporting_success(
        self, verdicts, delivery
    ):
        service = self._create_test_service()
        finished = []
        chunks = [
            StreamChunk(is_final=True, metadata={"agentic_loop_success": verdict})
            for verdict in verdicts
        ]

        async def handler(*args, **kwargs):
            for chunk in chunks:
                yield chunk

        service.bind_runtime_components(
            stream_chat_handler=handler,
            turn_runtime=_BoundTurnRuntime(finish=lambda ok, **kwargs: finished.append(ok)),
        )
        with pytest.raises(ValueError, match="Duplicate|must be a boolean"):
            if delivery == "aggregate":
                service._aggregate_chunks(chunks)
            elif delivery == "buffered":
                await service.chat("hello", stream=True)
            else:
                _ = [chunk async for chunk in service.stream_chat("hello")]
        assert finished == ([] if delivery == "aggregate" else [False])

    @pytest.mark.parametrize("delivery", ["chat", "planning_stream"])
    @pytest.mark.parametrize("verdict", ["false", None, 1])
    async def test_invalid_response_finalizes_failure_once(self, delivery, verdict):
        service = self._create_test_service()
        finished = []
        response = CompletionResponse(content="summary", metadata={"agentic_loop_success": verdict})
        service.bind_runtime_components(
            planning_handler=mock.AsyncMock(return_value=response),
            turn_runtime=_BoundTurnRuntime(finish=lambda ok, **kwargs: finished.append(ok)),
        )
        with pytest.raises(ValueError, match="must be a boolean"):
            if delivery == "chat":
                await service.chat("plan this", use_planning=True)
            else:
                _ = [chunk async for chunk in service.stream_chat("plan this", use_planning=True)]
        assert finished == [False]


class TestChatServiceTaskReporting(BaseChatServiceTest):
    """Tests for canonical per-task reporting hooks."""

    @pytest.mark.asyncio
    async def test_chat_invokes_task_report_handlers_on_success(self):
        service = self._create_test_service()
        response = CompletionResponse(content="done", role="assistant", stop_reason="stop")
        started = []
        finished = []

        class _TurnExecutor:
            async def execute_agentic_loop(self, user_message):
                return response

        service.bind_runtime_components(
            turn_executor=_TurnExecutor(),
            turn_runtime=_BoundTurnRuntime(
                start=lambda user_message, **kwargs: started.append((user_message, kwargs)),
                finish=lambda success, **kwargs: finished.append((success, kwargs)),
            ),
        )

        result = await service.chat("hello")

        assert result is response
        assert started == [("hello", {"stream": False, "metadata": {"use_planning": False}})]
        assert finished[0][0] is True
        assert finished[0][1]["user_message"] == "hello"
        assert finished[0][1]["response"] is response

    @pytest.mark.asyncio
    async def test_chat_retains_copy_of_returned_task_report(self):
        service = self._create_test_service()
        response = CompletionResponse(content="done", role="assistant", stop_reason="stop")
        report = {"api_total_tokens": 42, "metadata": {"source": "canonical"}}

        class _TurnExecutor:
            async def execute_agentic_loop(self, user_message):
                return response

        service.bind_runtime_components(
            turn_executor=_TurnExecutor(),
            turn_runtime=_BoundTurnRuntime(finish=lambda success, **kwargs: report),
        )

        await service.chat("hello")
        captured = service.get_last_task_report()
        report["api_total_tokens"] = 0

        assert captured == {"api_total_tokens": 42, "metadata": {"source": "canonical"}}
        assert service.get_last_task_report()["api_total_tokens"] == 42

    @pytest.mark.asyncio
    async def test_chat_invokes_task_report_finish_on_failure(self):
        service = self._create_test_service()
        started = []
        finished = []

        class _TurnExecutor:
            async def execute_agentic_loop(self, user_message):
                raise RuntimeError("boom")

        service.bind_runtime_components(
            turn_executor=_TurnExecutor(),
            turn_runtime=_BoundTurnRuntime(
                start=lambda user_message, **kwargs: started.append((user_message, kwargs)),
                finish=lambda success, **kwargs: finished.append((success, kwargs)),
            ),
        )

        with pytest.raises(RuntimeError, match="boom"):
            await service.chat("explode")

        assert started == [("explode", {"stream": False, "metadata": {"use_planning": False}})]
        assert finished[0][0] is False
        assert str(finished[0][1]["error"]) == "boom"

    @pytest.mark.asyncio
    async def test_chat_marks_agentic_loop_metadata_failure_as_task_failure(self):
        service = self._create_test_service()
        response = CompletionResponse(content="stopped", role="assistant")
        response.metadata = {
            "agentic_loop_success": False,
            "agentic_loop_error": "Insufficient progress",
        }
        finished = []

        class _TurnExecutor:
            async def execute_agentic_loop(self, user_message):
                return response

        service.bind_runtime_components(
            turn_executor=_TurnExecutor(),
            turn_runtime=_BoundTurnRuntime(
                finish=lambda success, **kwargs: finished.append((success, kwargs))
            ),
        )

        result = await service.chat("inventory")

        assert result is response
        assert finished[0][0] is False
        assert finished[0][1]["response"] is response

    @pytest.mark.asyncio
    async def test_stream_chat_invokes_task_report_handlers(self):
        service = self._create_test_service()
        started = []
        finished = []

        async def _stream_handler(user_message, **kwargs):
            yield StreamChunk(content=f"done:{user_message}", is_final=True)

        service.bind_runtime_components(
            stream_chat_handler=_stream_handler,
            turn_runtime=_BoundTurnRuntime(
                start=lambda user_message, **kwargs: started.append((user_message, kwargs)),
                finish=lambda success, **kwargs: finished.append((success, kwargs)),
            ),
        )

        chunks = [chunk async for chunk in service.stream_chat("stream me")]

        assert [chunk.content for chunk in chunks] == ["done:stream me"]
        assert started == [("stream me", {"stream": True, "metadata": {"use_planning": None}})]
        assert finished[0][0] is True
        assert finished[0][1]["stream"] is True

    @pytest.mark.asyncio
    @pytest.mark.parametrize("trailing_chunk", [False, True])
    async def test_stream_chat_marks_cancellation_signal_as_task_failure(self, trailing_chunk):
        service = self._create_test_service()
        finished = []

        async def _stream_handler(user_message, **kwargs):
            yield StreamChunk(
                content="[Cancelled by user]",
                is_final=True,
                metadata={"agentic_loop_success": False, "cancelled": True},
            )
            if trailing_chunk:
                yield StreamChunk(content="", is_final=True)

        service.bind_runtime_components(
            stream_chat_handler=_stream_handler,
            turn_runtime=_BoundTurnRuntime(
                finish=lambda success, **kwargs: finished.append((success, kwargs))
            ),
        )

        chunks = [chunk async for chunk in service.stream_chat("cancel me")]

        assert chunks[0].metadata["cancelled"] is True
        assert len(finished) == 1 and finished[0][0] is False
        assert finished[0][1]["response"] is chunks[-1]

    @pytest.mark.asyncio
    async def test_overlapping_streams_keep_task_reports_and_usage_attributed(self):
        service = self._create_test_service()
        cumulative = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
        metrics = AgentMetricsService(mock.MagicMock(), SessionCostTracker(), cumulative)
        first_started = asyncio.Event()
        second_started = asyncio.Event()
        release_first = asyncio.Event()
        usage_by_message = {
            "first": {"prompt_tokens": 2, "completion_tokens": 3, "total_tokens": 5},
            "second": {"prompt_tokens": 7, "completion_tokens": 11, "total_tokens": 18},
        }

        async def _stream_handler(user_message, **_kwargs):
            if user_message == "first":
                first_started.set()
                await release_first.wait()
            else:
                second_started.set()
            for key, value in usage_by_message[user_message].items():
                cumulative[key] += value
            yield StreamChunk(content=user_message, is_final=True)

        service.bind_runtime_components(
            stream_chat_handler=_stream_handler,
            turn_runtime=_BoundTurnRuntime(
                start=lambda user_message, **kwargs: metrics.start_task_report(
                    user_message, metadata=kwargs.get("metadata")
                ),
                finish=lambda success, **kwargs: metrics.finish_task_report(
                    success, metadata=kwargs.get("metadata")
                ),
            ),
        )

        async def consume(message):
            return [chunk async for chunk in service.stream_chat(message)]

        first_task = asyncio.create_task(consume("first"))
        await first_started.wait()
        second_task = asyncio.create_task(consume("second"))
        await asyncio.sleep(0)
        await asyncio.sleep(0)
        assert not second_started.is_set()

        release_first.set()
        first_chunks, second_chunks = await asyncio.gather(first_task, second_task)

        assert [chunk.content for chunk in first_chunks] == ["first"]
        assert [chunk.content for chunk in second_chunks] == ["second"]
        reports = metrics.get_task_report_history()
        assert [(report["description"], report["api_total_tokens"]) for report in reports] == [
            ("first", 5),
            ("second", 18),
        ]
        assert cumulative == {
            "prompt_tokens": 9,
            "completion_tokens": 14,
            "total_tokens": 23,
        }

    @pytest.mark.asyncio
    async def test_explicit_close_finalizes_runtime_before_report_and_next_turn(self):
        service = self._create_test_service()
        events = []

        async def _stream_handler(user_message, **_kwargs):
            events.append((user_message, "runtime-start"))
            try:
                yield StreamChunk(content=user_message, is_final=True)
            finally:
                events.append((user_message, "runtime-finalize"))

        async def _turn_setup(user_message, **_kwargs):
            events.append((user_message, "setup"))

        async def _turn_teardown(user_message, **_kwargs):
            events.append((user_message, "teardown"))

        service.bind_runtime_components(
            stream_chat_handler=_stream_handler,
            turn_runtime=_BoundTurnRuntime(
                enter=_turn_setup,
                exit=_turn_teardown,
                start=lambda user_message, **_kwargs: events.append((user_message, "report-start")),
                finish=lambda _success, **kwargs: events.append(
                    (kwargs["user_message"], "report-finish")
                ),
            ),
        )

        first_stream = service.stream_chat("first")
        assert (await anext(first_stream)).content == "first"
        events.append(("first", "caller-close"))
        await first_stream.aclose()
        second_chunks = [chunk async for chunk in service.stream_chat("second")]

        assert [chunk.content for chunk in second_chunks] == ["second"]
        assert events == [
            ("first", "setup"),
            ("first", "report-start"),
            ("first", "runtime-start"),
            ("first", "caller-close"),
            ("first", "runtime-finalize"),
            ("first", "report-finish"),
            ("first", "teardown"),
            ("second", "setup"),
            ("second", "report-start"),
            ("second", "runtime-start"),
            ("second", "runtime-finalize"),
            ("second", "report-finish"),
            ("second", "teardown"),
        ]


class TestChatServiceTurnScope(BaseChatServiceTest):
    """Tests for canonical per-turn setup/teardown hooks."""

    @pytest.mark.asyncio
    async def test_chat_invokes_turn_scope_handlers_with_constraints(self):
        service = self._create_test_service()
        response = CompletionResponse(content="done", role="assistant", stop_reason="stop")
        events = []

        class _TurnExecutor:
            async def execute_agentic_loop(self, user_message):
                assert user_message == "hello"
                events.append(("execute", user_message))
                return response

        async def _turn_setup(user_message, **kwargs):
            events.append(("setup", user_message, kwargs))

        async def _turn_teardown(user_message, **kwargs):
            events.append(("teardown", user_message, kwargs))

        service.bind_runtime_components(
            turn_executor=_TurnExecutor(),
            turn_runtime=_BoundTurnRuntime(enter=_turn_setup, exit=_turn_teardown),
        )

        constraints = object()
        result = await service.chat("hello", constraints=constraints, vertical="review")

        assert result is response
        assert events == [
            (
                "setup",
                "hello",
                {"stream": False, "constraints": constraints, "vertical": "review"},
            ),
            ("execute", "hello"),
            (
                "teardown",
                "hello",
                {"stream": False, "constraints": constraints, "vertical": "review"},
            ),
        ]

    @pytest.mark.asyncio
    async def test_stream_chat_invokes_turn_scope_handlers_and_passes_kwargs(self):
        service = self._create_test_service()
        events = []

        async def _stream_handler(user_message, **kwargs):
            events.append(("execute", user_message, kwargs))
            yield StreamChunk(content="chunk", is_final=True)

        async def _turn_setup(user_message, **kwargs):
            events.append(("setup", user_message, kwargs))

        async def _turn_teardown(user_message, **kwargs):
            events.append(("teardown", user_message, kwargs))

        service.bind_runtime_components(
            stream_chat_handler=_stream_handler,
            turn_runtime=_BoundTurnRuntime(enter=_turn_setup, exit=_turn_teardown),
        )

        constraints = object()
        chunks = [
            chunk
            async for chunk in service.stream_chat(
                "stream me",
                constraints=constraints,
                vertical="coding",
                mode="compat",
            )
        ]

        assert [chunk.content for chunk in chunks] == ["chunk"]
        assert events == [
            (
                "setup",
                "stream me",
                {"stream": True, "constraints": constraints, "vertical": "coding"},
            ),
            ("execute", "stream me", {"mode": "compat"}),
            (
                "teardown",
                "stream me",
                {"stream": True, "constraints": constraints, "vertical": "coding"},
            ),
        ]

    @pytest.mark.asyncio
    async def test_chat_turn_teardown_runs_after_execution_failure(self):
        service = self._create_test_service()
        events = []

        class _TurnExecutor:
            async def execute_agentic_loop(self, user_message):
                events.append(("execute", user_message))
                raise RuntimeError("boom")

        async def _turn_setup(user_message, **kwargs):
            events.append(("setup", user_message, kwargs))

        async def _turn_teardown(user_message, **kwargs):
            events.append(("teardown", user_message, kwargs))

        service.bind_runtime_components(
            turn_executor=_TurnExecutor(),
            turn_runtime=_BoundTurnRuntime(enter=_turn_setup, exit=_turn_teardown),
        )

        constraints = object()
        with pytest.raises(RuntimeError, match="boom"):
            await service.chat("hello", constraints=constraints)

        assert events == [
            (
                "setup",
                "hello",
                {"stream": False, "constraints": constraints, "vertical": None},
            ),
            ("execute", "hello"),
            (
                "teardown",
                "hello",
                {"stream": False, "constraints": constraints, "vertical": None},
            ),
        ]

    @pytest.mark.asyncio
    async def test_chat_cancellation_reports_failure_before_teardown_and_unlocks(self):
        service = self._create_test_service()
        started = asyncio.Event()
        release = asyncio.Event()
        events = []
        response = CompletionResponse(content="done", role="assistant", stop_reason="stop")

        class _TurnExecutor:
            async def execute_agentic_loop(self, user_message):
                events.append((user_message, "execute"))
                if user_message == "first":
                    started.set()
                    await release.wait()
                return response

        service.bind_runtime_components(
            turn_executor=_TurnExecutor(),
            turn_runtime=_BoundTurnRuntime(
                enter=lambda message, **_: events.append((message, "setup")),
                finish=lambda success, **kwargs: events.append(
                    (kwargs["user_message"], "report", success, type(kwargs["error"]))
                ),
                exit=lambda message, **_: events.append((message, "teardown")),
            ),
        )

        first = asyncio.create_task(service.chat("first"))
        await started.wait()
        first.cancel()
        with pytest.raises(asyncio.CancelledError):
            await first

        assert await service.chat("second") is response
        assert events == [
            ("first", "setup"),
            ("first", "execute"),
            ("first", "report", False, asyncio.CancelledError),
            ("first", "teardown"),
            ("second", "setup"),
            ("second", "execute"),
            ("second", "report", True, type(None)),
            ("second", "teardown"),
        ]


class TestStreamingExecutorIntegration:
    """Tests verifying the canonical streaming executor owns loop behavior."""

    def test_pipeline_accepts_perception(self):
        """StreamingChatExecutor constructor accepts perception parameter."""
        from unittest.mock import MagicMock
        from victor.agent.services.chat_stream_executor import StreamingChatExecutor

        mock_coord = MagicMock()
        mock_perception = MagicMock()
        pipeline = StreamingChatExecutor(mock_coord, perception=mock_perception)
        assert pipeline._perception is mock_perception

    def test_pipeline_accepts_fulfillment(self):
        """StreamingChatExecutor constructor accepts fulfillment parameter."""
        from unittest.mock import MagicMock
        from victor.agent.services.chat_stream_executor import StreamingChatExecutor

        mock_coord = MagicMock()
        mock_fulfillment = MagicMock()
        pipeline = StreamingChatExecutor(mock_coord, fulfillment=mock_fulfillment)
        assert pipeline._fulfillment is mock_fulfillment

    def test_pipeline_has_progress_tracking(self):
        """Progress/plateau tracking is the shared PlateauDetector (consolidated from the
        per-executor _progress_scores list into victor.agent.turn_policy)."""
        from victor.agent.turn_policy import PlateauDetector

        detector = PlateauDetector()
        detector.record(0, 100)
        detector.record(0, 100)
        # Three unproductive low-score turns -> productivity-weighted plateau detected.
        assert detector.record(0, 100).is_plateau

    def test_factory_passes_components(self):
        """create_streaming_chat_executor passes perception and fulfillment."""
        from unittest.mock import MagicMock
        from victor.agent.services.chat_stream_executor import (
            create_streaming_chat_executor,
        )

        mock_perception = MagicMock()
        mock_fulfillment = MagicMock()
        pipeline = create_streaming_chat_executor(
            MagicMock(), perception=mock_perception, fulfillment=mock_fulfillment
        )
        assert pipeline._perception is mock_perception
        assert pipeline._fulfillment is mock_fulfillment


# =============================================================================
# Test Helpers
# =============================================================================
class TestToolService:
    """Tests for ToolService implementation."""

    def test_initialization(self):
        """Test service initialization."""
        from victor.agent.services.tool_service import ToolService, ToolServiceConfig

        config = ToolServiceConfig()
        selector = mock.Mock()
        executor = mock.Mock()
        registrar = mock.Mock()

        service = ToolService(
            config=config,
            tool_selector=selector,
            tool_executor=executor,
            tool_registrar=registrar,
        )

        assert service._config is config
        assert service._selector is selector
        assert service._executor is executor
        assert service._registrar is registrar

    @pytest.mark.asyncio
    async def test_execute_tool_success(self):
        """Test successful tool execution."""
        from victor.agent.services.tool_service import ToolService, ToolServiceConfig
        from victor.tools.base import ToolResult

        config = ToolServiceConfig()
        selector = mock.Mock()
        executor = mock.Mock()
        executor.execute = mock.AsyncMock(return_value=ToolResult(success=True, output="Success"))
        registrar = mock.Mock()

        service = ToolService(
            config=config,
            tool_selector=selector,
            tool_executor=executor,
            tool_registrar=registrar,
        )

        result = await service.execute_tool("test_tool", {"arg": "value"})

        assert result.success is True
        assert result.output == "Success"
        executor.execute.assert_called_once_with("test_tool", {"arg": "value"})

    @pytest.mark.asyncio
    async def test_tool_budget(self):
        """Test tool budget management."""
        from victor.agent.services.tool_service import (
            ToolService,
            ToolServiceConfig,
            ToolBudgetExceededError,
        )
        from victor.tools.base import ToolResult

        config = ToolServiceConfig(default_tool_budget=2)
        selector = mock.Mock()
        executor = mock.Mock()
        executor.execute = mock.AsyncMock(return_value=ToolResult(success=True, output="Success"))
        registrar = mock.Mock()

        service = ToolService(
            config=config,
            tool_selector=selector,
            tool_executor=executor,
            tool_registrar=registrar,
        )

        # Initial budget
        assert service.get_tool_budget() == 2

        # Execute tool
        await service.execute_tool("test", {})

        # Budget decreased
        assert service.get_tool_budget() == 1

        # Execute another tool
        await service.execute_tool("test", {})

        # Budget exhausted
        assert service.get_tool_budget() == 0

        # Next execution should fail
        with pytest.raises(ToolBudgetExceededError):
            await service.execute_tool("test", {})

    def test_get_tool_usage_stats(self):
        """Test getting tool usage statistics."""
        from victor.agent.services.tool_service import ToolService, ToolServiceConfig

        config = ToolServiceConfig()
        selector = mock.Mock()
        executor = mock.Mock()
        registrar = mock.Mock()

        service = ToolService(
            config=config,
            tool_selector=selector,
            tool_executor=executor,
            tool_registrar=registrar,
        )

        # Track some usage
        service._track_tool_usage("read", True)
        service._track_tool_usage("read", True)
        service._track_tool_usage("write", True)
        service._track_tool_usage("error:grep", False)

        stats = service.get_tool_usage_stats()

        assert stats["total_calls"] == 4
        assert stats["successful_calls"] == 3
        assert stats["failed_calls"] == 1
        assert stats["success_rate"] == 0.75


@pytest.mark.parametrize("missing", ["store", "session", "failure"])
def test_required_message_persistence_fails_closed(missing):
    memory = mock.Mock()
    memory.add_message.side_effect = RuntimeError("storage unavailable")
    with pytest.raises(RuntimeError):
        ChatService.persist_message(
            "tool",
            "result",
            None if missing == "store" else memory,
            None if missing == "session" else "session",
            None,
            require_persistence=True,
        )
    assert memory.add_message.call_count == (1 if missing == "failure" else 0)


async def test_required_message_persistence_is_synchronous_in_running_loop():
    memory = mock.Mock()
    ChatService.persist_message("tool", "result", memory, "session", None, require_persistence=True)
    memory.add_message.assert_called_once()


class TestRuntimeIdentityScope(BaseChatServiceTest):
    """Provider/lifecycle correlation belongs to the service, including bare roots."""

    @pytest.mark.parametrize("entry", ["chat", "aggregate", "planning", "facade"])
    async def test_memory_disabled_root_and_resume_share_provider_identity(self, entry):
        from functools import partial
        from types import SimpleNamespace
        from victor.agent.orchestrator import AgentOrchestrator
        from victor.agent.runtime.context import RuntimeIdentity
        from victor.core.context import get_session_id, session_id

        state = (
            AgentOrchestrator.__new__(AgentOrchestrator) if entry == "facade" else SimpleNamespace()
        )
        state.active_session_id = None
        state._memory_session_id = None
        identity = RuntimeIdentity(state)
        service = self._create_test_service()
        service._turn_runtime.runtime_context = identity.resolve
        observed = []

        async def execute(message):
            observed.append(get_session_id())
            return CompletionResponse(content=message, role="assistant")

        async def stream(message, **kwargs):
            observed.append(get_session_id())
            yield StreamChunk(content=message, is_final=True)

        service.bind_runtime_components(
            turn_executor=SimpleNamespace(execute_agentic_loop=execute),
            stream_chat_handler=stream,
            planning_handler=execute if entry == "planning" else None,
            turn_runtime=_BoundTurnRuntime(
                finish=lambda *a, **k: observed.append(get_session_id()),
                runtime_context=identity.resolve,
            ),
        )
        invoke = (
            service.chat_with_planning
            if entry == "planning"
            else partial(service.chat, stream=entry == "aggregate")
        )
        if entry == "facade":
            # Keep the real identity-owning service behind the compatibility facade.
            state._chat_service = service
            invoke = state.chat
        caller = session_id.set("unrelated-caller")
        try:
            initial = identity.resolve().session_id
            await invoke("first")
            count = 2
            assert observed == [initial] * count
            assert get_session_id() == "unrelated-caller"
            state.active_session_id = "resumed-session"
            await invoke("second")
            assert observed[-count:] == ["resumed-session"] * count
            assert get_session_id() == "unrelated-caller"
        finally:
            session_id.reset(caller)

    @pytest.mark.parametrize("termination", ["exhaust", "close", "error", "cancel"])
    async def test_stream_scopes_each_advance_and_cleanup_without_leaking(self, termination):
        from types import SimpleNamespace
        from victor.agent.runtime.context import RuntimeIdentity
        from victor.core.context import get_session_id, session_id

        identity = RuntimeIdentity(SimpleNamespace(active_session_id=None, _memory_session_id=None))
        service = self._create_test_service()
        service._turn_runtime.runtime_context = identity.resolve
        expected = identity.resolve().session_id
        observed = []
        waiting = asyncio.Event()

        async def stream(message, **kwargs):
            try:
                observed.append(get_session_id())
                yield StreamChunk(content="first")
                observed.append(get_session_id())
                if termination == "error":
                    raise ValueError("provider failed")
                if termination == "cancel":
                    waiting.set()
                    await asyncio.Event().wait()
                yield StreamChunk(content="last", is_final=True)
            finally:
                observed.append(get_session_id())

        service.bind_runtime_components(stream_chat_handler=stream)
        caller = session_id.set("caller-first")
        result = service.stream_chat("hello")
        try:
            assert (await anext(result)).content == "first"
            assert get_session_id() == "caller-first"
            session_id.set("caller-second")
            if termination == "close":
                # Cleanup may run in another task; no cross-context token reset.
                await asyncio.create_task(result.aclose())
            elif termination == "cancel":
                task = asyncio.create_task(anext(result))
                await asyncio.wait_for(waiting.wait(), 2)
                task.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await task
            elif termination == "error":
                with pytest.raises(ValueError, match="provider failed"):
                    await anext(result)
            else:
                assert (await anext(result)).content == "last"
                with pytest.raises(StopAsyncIteration):
                    await anext(result)
            assert get_session_id() == "caller-second"
            assert observed and set(observed) == {expected}
            assert not service._turn_lock.locked()
        finally:
            await result.aclose()
            session_id.reset(caller)

    @pytest.mark.parametrize("streaming", [False, True])
    async def test_missing_identity_blocks_before_turn_mutation(self, streaming):
        service = self._create_test_service()
        service._turn_runtime = None
        with pytest.raises(RuntimeError, match="identity resolver"):
            if streaming:
                await anext(service.stream_chat("hello"))
            else:
                await service.chat("hello")
        assert service._tools.turn_resets == 0

    @pytest.mark.parametrize("termination", ["error", "cancel"])
    async def test_buffered_failure_restores_caller_and_unlocks(self, termination):
        from types import SimpleNamespace
        from victor.core.context import get_session_id, session_id

        service = self._create_test_service()
        entered = asyncio.Event()
        observed = []

        async def execute(message):
            observed.append(get_session_id())
            entered.set()
            if termination == "cancel":
                await asyncio.Event().wait()
            raise ValueError("provider failed")

        service.bind_runtime_components(turn_executor=SimpleNamespace(execute_agentic_loop=execute))

        async def invoke():
            caller = session_id.set("caller")
            try:
                with pytest.raises(
                    asyncio.CancelledError if termination == "cancel" else ValueError
                ):
                    await service.chat("hello")
                assert get_session_id() == "caller"
            finally:
                session_id.reset(caller)

        task = asyncio.create_task(invoke())
        await asyncio.wait_for(entered.wait(), 2)
        if termination == "cancel":
            task.cancel()
        await task
        assert observed == ["test-session"]
        assert not service._turn_lock.locked()

    async def test_concurrent_roots_and_bound_member_keep_distinct_sessions(self):
        from types import SimpleNamespace
        from victor.agent.runtime.context import RuntimeIdentity
        from victor.core.context import get_session_id, session_id

        gate = asyncio.Event()
        observed = {}
        identities = [
            RuntimeIdentity(SimpleNamespace(active_session_id=None, _memory_session_id=None))
            for _ in range(3)
        ]
        member = (
            identities[0]
            .resolve()
            .derive_child(agent_id="member", display_name="Member", role="member", member_id="m1")
        )
        identities[2].bind_member(member)

        async def invoke(index):
            service = self._create_test_service()
            service.bind_runtime_components(
                turn_runtime=_BoundTurnRuntime(runtime_context=identities[index].resolve)
            )

            async def execute(message):
                observed[index] = [get_session_id()]
                if len(observed) == 3:
                    gate.set()
                await asyncio.wait_for(gate.wait(), 2)
                observed[index].append(get_session_id())
                return CompletionResponse(content="done", role="assistant")

            service.bind_runtime_components(
                turn_executor=SimpleNamespace(execute_agentic_loop=execute)
            )
            await service.chat("hello")
            assert get_session_id() == "parent"

        caller = session_id.set("parent")
        try:
            await asyncio.gather(*(invoke(index) for index in range(3)))
            assert len({values[0] for values in observed.values()}) == 3
            assert observed == {
                i: [owner.resolve().session_id] * 2 for i, owner in enumerate(identities)
            }
            assert observed[2] == [member.session_id] * 2
        finally:
            session_id.reset(caller)


class TestOwnedPlanningFallback(BaseChatServiceTest):
    @pytest.mark.parametrize("entry", ["chat", "aggregate", "stream"])
    @pytest.mark.parametrize("enabled", [True, False, None])
    async def test_client_planning_selection_reaches_execution(self, entry, enabled):
        from types import SimpleNamespace
        from victor.agent.services.planning_chat_runtime import PlanningChatRuntime
        from victor.agent.services.planning_runtime import PlanningRuntimeService
        from victor.agent.planning.readable_schema import ReadableTaskPlan, TaskComplexity
        from victor.config.sandbox_settings import SandboxSettings
        from victor.framework.client import VictorClient
        from victor.framework.session_config import SessionConfig
        from victor.providers.base import StreamChunk

        service = self._create_test_service()
        host = SimpleNamespace(
            settings=SimpleNamespace(
                governance=SimpleNamespace(durable=False), sandbox=SandboxSettings()
            ),
            _chat_service=service,
            task_analyzer=SimpleNamespace(analyze=lambda _: None),
            _get_conversation_message_count=lambda: 1,
            _system_added=True,
            add_message=mock.Mock(),
        )
        planner = host._service_planning_coordinator = PlanningRuntimeService(
            host, direct_chat=service.execute_direct_in_turn
        )
        plan = ReadableTaskPlan(
            name="Inspect",
            desc="Review",
            complexity=TaskComplexity.SIMPLE,
            steps=[["1", "research", "Inspect victor/framework/client.py", "read"]],
        )
        host.chat = service.chat
        host.tool_calls_used = 0
        planner._create_plan_progress_display = mock.Mock(return_value=mock.Mock())
        planner._compact_context_if_needed = mock.AsyncMock()
        planner._generate_plan = mock.AsyncMock(return_value=plan)
        planner._show_plan_to_user = mock.AsyncMock(
            return_value=SimpleNamespace(proceed=True, user_approved_execution=False)
        )
        planner._execute_plan = mock.AsyncMock(wraps=planner._execute_plan)
        planner._generate_final_response = mock.AsyncMock(
            return_value=CompletionResponse(content="planned", role="assistant")
        )

        async def direct_stream(message, **kwargs):
            yield StreamChunk(content="direct", is_final=True)

        async def execute_step(message, **kwargs):
            host.tool_calls_used += 1
            return CompletionResponse(
                content=(
                    "victor/framework/client.py:559 defines VictorClient.chat and delegates to execute_message."
                    if enabled
                    else "direct"
                ),
                role="assistant",
            )

        execute = mock.AsyncMock(side_effect=execute_step)
        service.bind_runtime_components(
            planning_handler=PlanningChatRuntime(host).run,
            turn_executor=SimpleNamespace(execute_agentic_loop=execute),
            stream_chat_handler=direct_stream,
        )
        client = VictorClient(SessionConfig(planning_enabled=enabled), container=object())
        client._agent = SimpleNamespace(get_orchestrator=lambda: host)
        client._initialized = True
        client._context = SimpleNamespace(services=SimpleNamespace(chat=service))
        message = "Give me a plan" if enabled is False else "hello"
        async with asyncio.timeout(3):
            if entry == "stream":
                events = [event async for event in client.stream(message)]
                assert not any(e.event_type == "error" for e in events)
                content = "".join(e.content or "" for e in events if e.event_type == "content")
            else:
                result = await client.chat(message, stream=entry == "aggregate")
                assert result.success, result.error
                content = result.content
        if enabled:
            planner._execute_plan.assert_awaited_once_with(plan, user_approved=False)
            execute.assert_awaited_once()
            assert "Inspect victor/framework/client.py" in execute.await_args.args[0]
            overrides = execute.await_args.kwargs["runtime_context_overrides"]
            assert overrides["prompt_overlays"][0]["name"] == "planner.research_step"
            assert content == "planned"
        else:
            planner._generate_plan.assert_not_awaited()
            assert content == "direct"

    @pytest.mark.parametrize("entry", ["chat", "planning", "stream", "aggregate"])
    @pytest.mark.parametrize("fallback", ["simple", "generation_failure"])
    async def test_planning_fallback_uses_one_owned_turn(self, entry, fallback, monkeypatch):
        from types import SimpleNamespace
        from victor.agent.services.planning_chat_runtime import PlanningChatRuntime
        from victor.agent.services.planning_runtime import PlanningRuntimeService

        service = self._create_test_service()
        events = []
        response = CompletionResponse(content="direct result", role="assistant")
        executor = SimpleNamespace(execute_agentic_loop=mock.AsyncMock(return_value=response))
        host = SimpleNamespace(
            _chat_service=service,
            chat=service.chat,
            task_analyzer=SimpleNamespace(analyze=lambda _: None),
            _get_conversation_message_count=lambda: 1,
            _system_added=True,
            add_message=mock.Mock(),
        )
        monkeypatch.setattr(
            PlanningRuntimeService, "_should_use_planning", lambda *a: fallback != "simple"
        )
        monkeypatch.setattr(PlanningRuntimeService, "_compact_context_if_needed", mock.AsyncMock())
        monkeypatch.setattr(
            PlanningRuntimeService,
            "_generate_plan",
            mock.AsyncMock(side_effect=ValueError("invalid plan")),
        )
        service.bind_runtime_components(
            turn_executor=executor,
            planning_handler=PlanningChatRuntime(host).run,
            turn_runtime=_BoundTurnRuntime(
                enter=lambda *a, **k: events.append("enter"),
                exit=lambda *a, **k: events.append("exit"),
                start=lambda *a, **k: events.append("start"),
                finish=lambda *a, **k: events.append("finish"),
            ),
        )

        options = {"tool_budget": 3}

        async def invoke():
            if entry == "stream":
                return "".join(
                    [
                        c.content
                        async for c in service.stream_chat(
                            "make a plan", use_planning=None, runtime_context_overrides=options
                        )
                    ]
                )
            if entry == "planning":
                return (await service.chat_with_planning("make a plan")).content
            return (
                await service.chat(
                    "make a plan",
                    stream=entry == "aggregate",
                    use_planning=None,
                    runtime_context_overrides=options,
                )
            ).content

        assert await asyncio.wait_for(invoke(), 1) == "direct result"
        expected = {} if entry == "planning" else {"runtime_context_overrides": options}
        executor.execute_agentic_loop.assert_awaited_once_with("make a plan", **expected)
        assert events == ["enter", "start", "finish", "exit"]
        assert service._tools.turn_resets == 1
        assert not service._turn_lock.locked()

    @pytest.mark.parametrize("outcome", ["success", "error", "cancel"])
    async def test_owned_fallback_rejects_other_tasks_and_releases_capability(self, outcome):
        from types import SimpleNamespace

        service = self._create_test_service()
        calls = []
        options = {"tool_budget": 3}

        async def execute(message, *, runtime_context_overrides):
            calls.append((message, runtime_context_overrides))
            if outcome == "error":
                raise ValueError("executor failed")
            if outcome == "cancel":
                raise asyncio.CancelledError()
            return CompletionResponse(content="ok", role="assistant")

        async def planning(message, *, force):
            assert force
            with pytest.raises(RuntimeError, match="owning task"):
                await asyncio.create_task(service.execute_direct_in_turn("intruder"))
            return await service.execute_direct_in_turn(message)

        service.bind_runtime_components(
            turn_executor=SimpleNamespace(execute_agentic_loop=execute), planning_handler=planning
        )
        with pytest.raises(RuntimeError, match="owning task"):
            await service.execute_direct_in_turn("before")
        operation = service.chat("owned", use_planning=True, runtime_context_overrides=options)
        if outcome == "success":
            assert (await operation).content == "ok"
        else:
            with pytest.raises(ValueError if outcome == "error" else asyncio.CancelledError):
                await operation
        assert calls == [("owned", options)]
        with pytest.raises(RuntimeError, match="owning task"):
            await service.execute_direct_in_turn("after")
        assert not service._turn_lock.locked()

    async def test_step_overlays_are_local_and_cannot_expand_turn_budget(self):
        from types import SimpleNamespace

        service = self._create_test_service()
        options = {"tool_budget": 3, "prompt_overlays": [{"name": "caller"}]}
        executor = mock.AsyncMock(return_value=CompletionResponse(content="ok", role="assistant"))

        async def planning(message, *, force):
            assert force
            await service.execute_direct_in_turn(
                "research",
                runtime_context_overrides={
                    "tool_budget": 100,
                    "prompt_overlays": [{"name": "step"}],
                    "deterministic_fast_path": True,
                },
            )
            return await service.execute_direct_in_turn("report")

        service.bind_runtime_components(
            turn_executor=SimpleNamespace(execute_agentic_loop=executor), planning_handler=planning
        )
        await service.chat("inspect", use_planning=True, runtime_context_overrides=options)
        first, second = executor.await_args_list
        assert first.kwargs["runtime_context_overrides"] == {
            "tool_budget": 3,
            "prompt_overlays": [{"name": "caller"}, {"name": "step"}],
            "deterministic_fast_path": True,  # an inline plan step may still ask for it
        }
        assert second.kwargs["runtime_context_overrides"] == options
        assert options["prompt_overlays"] == [{"name": "caller"}]

    @pytest.mark.parametrize("stream", [True, False])
    async def test_missing_forced_planner_does_not_execute_directly(self, stream):
        service = self._create_test_service()
        with pytest.raises(RuntimeError, match="Planning handler"):
            await service.chat("hello", stream=stream, use_planning=True)
        assert not service._turn_lock.locked()

    async def test_legacy_planner_only_handles_auto_mode(self):
        service = self._create_test_service()
        calls = []

        async def legacy(message):
            calls.append(message)
            return CompletionResponse(content="legacy", role="assistant")

        service.bind_runtime_components(planning_handler=legacy)
        with pytest.raises(TypeError, match="force"):
            await service.chat("forced", use_planning=True)
        await service.chat_with_planning("auto")
        assert calls == ["auto"]

    async def test_planning_alias_waits_for_existing_turn(self):
        service = self._create_test_service()
        planner = mock.AsyncMock(return_value=CompletionResponse(content="plan", role="assistant"))
        service.bind_runtime_components(planning_handler=planner)
        async with service._turn_lock:
            task = asyncio.create_task(service.chat_with_planning("plan"))
            await asyncio.sleep(0)
            planner.assert_not_awaited()
            assert service._tools.turn_resets == 0
        assert (await asyncio.wait_for(task, 2)).content == "plan"
        planner.assert_awaited_once()


class TestChatServiceCriteriaGateEndToEnd(BaseChatServiceTest):
    """FEP-0043 chain test: the caller's structured run context must reach the
    real agentic loop intact on the buffered path.

    Replicates the SDK buffered call shape ``run(prompt,
    runtime_context_overrides=..., context={...})`` end to end — ChatService
    chat seam, the bound canonical turn executor, and the real AgenticLoop
    construction — and asserts the criteria gate engages and the criteria
    declaration lands in loop state.
    """

    def _make_turn_executor(self):
        from types import SimpleNamespace as _Namespace
        from unittest.mock import AsyncMock as _AsyncMock
        from unittest.mock import MagicMock as _MagicMock

        from victor.agent.services.turn_execution_runtime import TurnExecutor
        from victor.config.agentic_loop_settings import AgenticLoopExecutor, AgenticLoopSettings

        chat_context = _MagicMock()
        chat_context.settings = _MagicMock()
        # Pin the standard loop executor: these tests stub the buffered turn
        # primitives, so the USE_STATEGRAPH_AGENTIC_LOOP default (AUTO resolves
        # to STATEGRAPH once the flag graduates) must not reroute admission.
        chat_context.settings.agentic_loop = AgenticLoopSettings(
            executor=AgenticLoopExecutor.STANDARD
        )
        chat_context.settings.agent.effect_gated_completion = False
        chat_context.settings.exploration = None
        chat_context.settings.chat_max_iterations = 8
        chat_context.add_message = _MagicMock()
        chat_context.conversation = _MagicMock()
        chat_context._orchestrator = None

        tool_context = _Namespace(tool_calls_used=0, tool_budget=50)
        provider_context = _MagicMock()
        provider_context.provider_name = "ollama"
        provider_context.model = "test-model"
        provider_context.task_classifier = _MagicMock(
            classify=_MagicMock(return_value=_Namespace(tool_budget=2))
        )

        executor = TurnExecutor(
            chat_context=chat_context,
            tool_context=tool_context,
            provider_context=provider_context,
            execution_provider=_MagicMock(),
        )
        executor._check_context_compaction = _AsyncMock(return_value=None)
        executor._maybe_execute_deterministic_tool_turn = _AsyncMock(return_value=None)
        executor._select_tools_for_turn = _AsyncMock(return_value=None)
        # The turn primitive: one model call that answers with no pending tools.
        executor._execute_model_turn = _AsyncMock(
            return_value=CompletionResponse(
                content="done",
                role="assistant",
                tool_calls=[],
                metadata={"forced_task_completion": True},
            )
        )
        return executor

    @pytest.mark.asyncio
    async def test_run_context_reaches_real_loop_and_enables_criteria_gate(self):
        from unittest.mock import MagicMock as _MagicMock
        from unittest.mock import patch

        from victor.agent.action_authorizer import ActionIntent
        from victor.framework.agentic_loop import AgenticLoop
        from victor.framework.perception_integration import Perception
        from victor.framework.task.protocols import TaskComplexity

        captured = {}

        perception = Perception(
            intent=ActionIntent.WRITE_ALLOWED,
            complexity=TaskComplexity.MEDIUM,
            task_analysis=_MagicMock(task_type="code_generation"),
            confidence=0.8,
        )

        class _RecordingLoop(AgenticLoop):
            """Real loop; records build config, state, and iteration decisions."""

            def __init__(self, *args, **kwargs):
                captured["config"] = dict(kwargs.get("config") or {})
                super().__init__(*args, **kwargs)

            async def _analyze_turn(self, query, context=None, conversation_history=None):
                return perception

            async def run(self, query, **kwargs):
                result = await super().run(query, **kwargs)
                captured["final_state"] = result.final_state
                captured["iterations"] = result.iterations
                return result

            async def _plan(self, query, state):
                return {"steps": ["respond"]}

        service = self._create_test_service()
        service.bind_runtime_components(turn_executor=self._make_turn_executor())

        runtime_context_overrides = {"iteration_budget": 64, "tool_budget": 134}
        run_context = {
            "criteria": {"findings": 30},
            "coverage": {"findings": [30, 40]},
            "complete_on_key": "corpus_closed",
        }

        with patch("victor.framework.agentic_loop.AgenticLoop", _RecordingLoop):
            response = await service.chat(
                "hello",
                runtime_context_overrides=runtime_context_overrides,
                run_context=run_context,
            )

        assert response.content == "done"
        # The caller's declaration turns the gate on for this run.
        assert captured["config"].get("enable_criteria_gate") is True
        assert captured["config"].get("executor") is not None
        final_state = captured["final_state"]
        # The structured run context lands in loop state intact.
        assert final_state["criteria"] == {"findings": 30}
        assert final_state["complete_on_key"] == "corpus_closed"
        merged_overrides = final_state["runtime_context_overrides"]
        for key, value in runtime_context_overrides.items():
            assert merged_overrides[key] == value
        # And the gate actually engaged: the first COMPLETE the model claimed
        # while its declared minimum was unmet was downgraded to RETRY.
        decisions = [iteration.evaluation.decision for iteration in captured["iterations"]]
        assert decisions, "loop produced no iterations"
        downgraded = [
            iteration.evaluation
            for iteration in captured["iterations"]
            if iteration.evaluation.metadata
            and iteration.evaluation.metadata.get("criteria_gate", {}).get("downgrade")
        ]
        assert downgraded, "criteria gate never downgraded an unmet COMPLETE"

    async def test_caller_run_context_object_enables_gate_and_binds_budget(self):
        """Consolidation PR 4: the structured CallerRunContext object threaded
        from Agent.run reaches the same real loop and produces the same
        outcomes as the raw kwargs shape — criteria gate on, caller iteration
        budget bound over the default ceiling, overrides seeded into state."""
        from unittest.mock import MagicMock as _MagicMock
        from unittest.mock import patch

        from victor.agent.action_authorizer import ActionIntent
        from victor.core.caller_run_context import CallerRunContext
        from victor.framework.agentic_loop import AgenticLoop
        from victor.framework.perception_integration import Perception
        from victor.framework.task.protocols import TaskComplexity

        captured = {}

        perception = Perception(
            intent=ActionIntent.WRITE_ALLOWED,
            complexity=TaskComplexity.MEDIUM,
            task_analysis=_MagicMock(task_type="code_generation"),
            confidence=0.8,
        )

        class _RecordingLoop(AgenticLoop):
            def __init__(self, *args, **kwargs):
                captured["config"] = dict(kwargs.get("config") or {})
                captured["max_iterations"] = kwargs.get("max_iterations")
                super().__init__(*args, **kwargs)

            async def _analyze_turn(self, query, context=None, conversation_history=None):
                return perception

            async def run(self, query, **kwargs):
                result = await super().run(query, **kwargs)
                captured["final_state"] = result.final_state
                return result

            async def _plan(self, query, state):
                return {"steps": ["respond"]}

        service = self._create_test_service()
        service.bind_runtime_components(turn_executor=self._make_turn_executor())

        caller_ctx = CallerRunContext.from_overrides_and_context(
            {"iteration_budget": 64, "tool_budget": 134},
            {
                "criteria": {"findings": 30},
                "complete_on_key": "corpus_closed",
            },
            None,
        )

        with patch("victor.framework.agentic_loop.AgenticLoop", _RecordingLoop):
            response = await service.chat("hello", caller_run_context=caller_ctx)

        assert response.content == "done"
        assert captured["config"].get("enable_criteria_gate") is True
        # The caller's funded iteration budget binds over the default ceiling.
        assert captured["max_iterations"] == 64
        final_state = captured["final_state"]
        assert final_state["criteria"] == {"findings": 30}
        assert final_state["complete_on_key"] == "corpus_closed"
        merged_overrides = final_state["runtime_context_overrides"]
        assert merged_overrides["tool_budget"] == 134
        assert merged_overrides["iteration_budget"] == 64
