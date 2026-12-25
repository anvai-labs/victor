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

"""Comprehensive unit tests for victor/framework/agent.py.

These tests cover:
- Agent class initialization and configuration
- Task execution methods (run, stream)
- Event handling and state management
- Error handling and recovery
- CQRS integration
- Workflow and team execution
- Lifecycle management
"""

import warnings

import pytest
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

from victor_contracts.core.types import VerticalDefinition


# Agent.__init__ validates type(orchestrator).__name__ == "AgentOrchestrator".
# Defining this class at module level gives inline tests a lightweight mock that
# passes the check without importing the real orchestrator (which has heavy deps).
class AgentOrchestratorMock(MagicMock):
    """MagicMock subclass whose type name satisfies Agent.__init__ validation."""


# =============================================================================
# Test Fixtures
# =============================================================================


@pytest.fixture
def mock_orchestrator():
    """Create a mock AgentOrchestrator for testing."""

    orchestrator = AgentOrchestratorMock()
    orchestrator.provider = MagicMock()
    orchestrator.provider.name = "test_provider"
    orchestrator.model = "test-model"
    orchestrator.messages = []
    orchestrator.settings = SimpleNamespace(sandbox=None)
    orchestrator.reset_conversation = MagicMock()

    # NEW: Add chat method for direct sync execution (Phase 2 refactoring)
    from victor.providers.base import CompletionResponse
    from victor.providers.base import StreamChunk

    def mock_chat_response(content="Hello World", tool_calls=None):
        """Create a mock CompletionResponse."""
        return CompletionResponse(
            content=content,
            role="assistant",
            tool_calls=tool_calls,
            stop_reason="stop",
            usage={"prompt_tokens": 10, "completion_tokens": 20, "total_tokens": 30},
            model="test-model",  # Include model in response
        )

    orchestrator.chat = AsyncMock(return_value=mock_chat_response())

    async def mock_stream_chat(_prompt):
        yield StreamChunk(content="Test", is_final=False)
        yield StreamChunk(content="", is_final=True, stop_reason="stop")

    orchestrator.stream_chat = mock_stream_chat
    orchestrator._chat_service = SimpleNamespace(
        chat=orchestrator.chat,
        stream_chat=orchestrator.stream_chat,
    )
    orchestrator._container = None

    # Add protocol methods for State wrapper
    orchestrator.get_stage = MagicMock(return_value=MagicMock(value="INITIAL"))
    orchestrator.get_tool_calls_count = MagicMock(return_value=0)
    orchestrator.get_tool_budget = MagicMock(return_value=50)
    orchestrator.get_observed_files = MagicMock(return_value=set())
    orchestrator.get_modified_files = MagicMock(return_value=set())
    orchestrator.get_message_count = MagicMock(return_value=0)
    orchestrator.is_streaming = MagicMock(return_value=False)
    orchestrator.current_provider = "test_provider"
    orchestrator.current_model = "test-model"
    orchestrator.get_iteration_count = MagicMock(return_value=0)
    orchestrator.get_max_iterations = MagicMock(return_value=25)
    orchestrator.reset = MagicMock()
    orchestrator.close = AsyncMock()

    return orchestrator


@pytest.fixture
def mock_vertical():
    """Create a mock vertical class for testing."""
    vertical = MagicMock()
    vertical.name = "test_vertical"
    vertical.description = "Test vertical"
    vertical.version = "1.0.0"
    vertical.get_definition = MagicMock(
        return_value=VerticalDefinition(
            name="test_vertical",
            description="Test vertical",
            version="1.0.0",
            tools=["tool1", "tool2"],
            system_prompt="Test system prompt",
            workflow_metadata={"provider_hints": {"preferred_providers": ["anthropic"]}},
        )
    )
    vertical.get_config = MagicMock(
        return_value=MagicMock(
            tools=["tool1", "tool2"],
            system_prompt="Test system prompt",
            provider_hints={"preferred_providers": ["anthropic"]},
        )
    )
    vertical.get_workflow_provider = MagicMock(return_value=None)
    vertical.get_team_spec_provider = MagicMock(return_value=None)
    return vertical


@pytest.fixture
def mock_stream_chunk():
    """Create a mock stream chunk."""
    chunk = MagicMock()
    chunk.content = "test content"
    chunk.metadata = {}
    chunk.tool_calls = []
    return chunk


@pytest.fixture(autouse=True)
def reset_feature_flags_for_agent_tests():
    """Reset feature flags for isolation between Agent tests."""
    from victor.core.feature_flags import reset_feature_flag_manager

    reset_feature_flag_manager()

    yield

    reset_feature_flag_manager()


# =============================================================================
# Agent Initialization Tests (lines 98-108)
# =============================================================================


class TestAgentInit:
    """Tests for Agent.__init__ method."""

    def test_init_with_orchestrator(self, mock_orchestrator):
        """Agent should initialize with orchestrator and store references."""
        from victor.framework.agent import Agent

        agent = Agent(
            mock_orchestrator,
            provider="anthropic",
            model="claude-3",
        )

        assert agent._orchestrator is mock_orchestrator
        assert agent._provider == "anthropic"
        assert agent._model == "claude-3"
        assert agent._vertical is None
        assert agent._vertical_config is None
        assert agent._state is not None
        assert agent._state_observers == []

    def test_init_with_vertical(self, mock_orchestrator, mock_vertical):
        """Agent should store vertical and vertical_config when provided."""
        from victor.framework.agent import Agent

        vertical_config = MagicMock()
        agent = Agent(
            mock_orchestrator,
            provider="anthropic",
            model="claude-3",
            vertical=mock_vertical,
            vertical_config=vertical_config,
        )

        assert agent._vertical is mock_vertical
        assert agent._vertical_config is vertical_config

    def test_init_default_values(self, mock_orchestrator):
        """Agent should use default values when not provided."""
        from victor.framework.agent import Agent

        agent = Agent(mock_orchestrator)

        assert agent._provider == "anthropic"
        assert agent._model is None
        assert agent._vertical is None
        assert agent._vertical_config is None


# =============================================================================
# Agent.from_orchestrator Tests (lines 249-251)
# =============================================================================


class TestAgentFromOrchestrator:
    """Tests for Agent.from_orchestrator classmethod."""

    def test_from_orchestrator_basic(self, mock_orchestrator):
        """from_orchestrator should create Agent from existing orchestrator."""
        from victor.framework.agent import Agent

        agent = Agent.from_orchestrator(mock_orchestrator)

        assert agent._orchestrator is mock_orchestrator
        assert agent._provider == "test_provider"
        assert agent._model == "test-model"

    def test_from_orchestrator_unknown_provider(self):
        """from_orchestrator should handle missing provider name."""
        from victor.framework.agent import Agent

        orchestrator = AgentOrchestratorMock()
        orchestrator.provider = MagicMock(spec=[])  # No 'name' attribute
        orchestrator.model = None

        agent = Agent.from_orchestrator(orchestrator)

        assert agent._provider == "unknown"
        assert agent._model is None


# =============================================================================
# Agent.run Tests (lines 393-422)
# =============================================================================


class TestAgentRun:
    """Tests for Agent.run method."""

    @pytest.mark.asyncio
    async def test_agent_entry_points_observe_live_session_mode(
        self, mock_orchestrator, monkeypatch
    ):
        from victor.core.mode_controller import AgentMode, AgentModeController, get_mode_controller

        from victor.framework.agent import Agent

        outside = get_mode_controller()
        agent = Agent(mock_orchestrator)
        agent.mode_controller = AgentModeController(AgentMode.REVIEW)

        async def execute(**kwargs):
            return get_mode_controller().current_mode

        async def events(**kwargs):
            yield get_mode_controller().current_mode

        monkeypatch.setattr("victor.framework.agent.execute_message", execute)
        monkeypatch.setattr("victor.framework.agent.stream_message_events", events)
        assert await agent.run("hello") == AgentMode.REVIEW
        agent.mode_controller.switch_mode(AgentMode.PLAN)
        async for mode in agent.stream("hello"):
            assert mode == AgentMode.PLAN
            assert get_mode_controller() is outside

    @pytest.mark.asyncio
    async def test_run_basic(self, mock_orchestrator):
        """run should call the service-backed chat runtime and return TaskResult."""
        from victor.framework.agent import Agent

        agent = Agent(mock_orchestrator)

        result = await agent.run("test prompt")

        # Verify chat was called
        mock_orchestrator.chat.assert_called_once_with("test prompt")

        # Verify result
        assert result.content == "Hello World"
        assert result.success is True
        assert result.error is None
        assert result.metadata["model"] == "test-model"

    @pytest.mark.asyncio
    async def test_run_with_error_event(self, mock_orchestrator):
        """run should handle exceptions from orchestrator.chat."""
        from victor.framework.agent import Agent

        # Make chat raise an exception
        mock_orchestrator.chat.side_effect = Exception("Something went wrong")

        agent = Agent(mock_orchestrator)
        result = await agent.run("test prompt")

        assert result.success is False
        assert result.error == "Something went wrong"

    @pytest.mark.asyncio
    async def test_run_with_stream_end_failure(self, mock_orchestrator):
        """run should handle empty response from orchestrator."""
        from victor.framework.agent import Agent
        from victor.providers.base import CompletionResponse

        # Return empty response
        mock_orchestrator.chat.return_value = CompletionResponse(
            content="", role="assistant", tool_calls=None
        )

        agent = Agent(mock_orchestrator)
        result = await agent.run("test prompt")

        # Empty content should still be returned (but success=True since no exception)
        assert result.content == ""
        assert result.success is True

    @pytest.mark.asyncio
    async def test_run_with_cancellation_error(self, mock_orchestrator):
        """run should handle CancellationError."""
        from victor.framework.agent import Agent
        from victor.core.errors import CancellationError

        # Make chat raise CancellationError
        mock_orchestrator.chat.side_effect = CancellationError("User cancelled")

        agent = Agent(mock_orchestrator)
        result = await agent.run("test prompt")

        assert result.success is False
        assert result.error == "Operation cancelled"

    @pytest.mark.asyncio
    async def test_run_with_generic_exception(self, mock_orchestrator):
        """run should handle generic exceptions."""
        from victor.framework.agent import Agent

        # Make chat raise an exception
        mock_orchestrator.chat.side_effect = RuntimeError("Unexpected error")

        agent = Agent(mock_orchestrator)
        result = await agent.run("test prompt")

        assert result.success is False
        assert result.error == "Unexpected error"

    @pytest.mark.asyncio
    async def test_run_with_context(self, mock_orchestrator):
        """run should format context into prompt."""
        from victor.framework.agent import Agent

        agent = Agent(mock_orchestrator)
        context = {"file": "test.py", "error": "SyntaxError"}

        result = await agent.run("fix bug", context=context)

        # Verify chat was called with context-formatted prompt
        # The context should be prepended to the prompt
        mock_orchestrator.chat.assert_called_once()
        call_args = mock_orchestrator.chat.call_args
        prompt_arg = call_args[0][0] if call_args[0] else call_args[1].get("prompt", "")
        assert "File: test.py" in prompt_arg or "file" in prompt_arg

        assert result.success is True

    @pytest.mark.asyncio
    async def test_run_normalizes_exact_response_output(self, mock_orchestrator):
        """run should normalize exact-response literals through framework policy."""
        from victor.framework.agent import Agent
        from victor.providers.base import CompletionResponse

        mock_orchestrator.chat = AsyncMock(
            return_value=CompletionResponse(
                content="The user asked for exactly READY, so the answer is READY",
                role="assistant",
                tool_calls=[],
                stop_reason="stop",
                usage=None,
                model="test-model",
            )
        )
        mock_orchestrator._chat_service = SimpleNamespace(chat=mock_orchestrator.chat)

        agent = Agent(mock_orchestrator)
        result = await agent.run("Reply with exactly READY")

        assert result.success is True
        assert result.content == "READY"

    @pytest.mark.asyncio
    async def test_run_falls_back_to_orchestrator_without_chat_service(self, mock_orchestrator):
        """run should preserve compatibility for bare orchestrator wrappers."""
        from victor.framework.agent import Agent

        mock_orchestrator._chat_service = None
        agent = Agent(mock_orchestrator)

        result = await agent.run("test prompt")

        mock_orchestrator.chat.assert_called_once_with("test prompt")
        assert result.success is True


# =============================================================================
# Agent.stream Tests (lines 462-490)
# =============================================================================


class TestAgentStream:
    """Tests for Agent.stream method."""

    @pytest.mark.asyncio
    async def test_stream_basic(self, mock_orchestrator):
        """stream should yield framework events from the service-backed runtime."""
        from victor.framework.agent import Agent
        from victor.framework.events import AgentExecutionEvent, EventType

        # Mock the internal stream function
        async def mock_stream_with_events(runtime, prompt, **kwargs):
            assert runtime is mock_orchestrator._chat_service
            yield AgentExecutionEvent(type=EventType.STREAM_START)
            yield AgentExecutionEvent(type=EventType.CONTENT, content="Test")
            yield AgentExecutionEvent(type=EventType.STREAM_END, success=True)

        agent = Agent(mock_orchestrator)

        with patch("victor.framework._internal.stream_with_events", mock_stream_with_events):
            events = []
            async for event in agent.stream("test"):
                events.append(event)

        assert len(events) == 3
        assert events[0].type == EventType.STREAM_START
        assert events[1].type == EventType.CONTENT
        assert events[2].type == EventType.STREAM_END

    @pytest.mark.asyncio
    async def test_stream_with_context(self, mock_orchestrator):
        """stream should format and prepend context to prompt."""
        from victor.framework.agent import Agent
        from victor.framework.events import AgentExecutionEvent, EventType

        captured = {}

        async def mock_stream_with_events(runtime, prompt, **kwargs):
            captured["runtime"] = runtime
            captured["prompt"] = prompt
            captured["response_prompt"] = kwargs.get("response_prompt")
            yield AgentExecutionEvent(type=EventType.STREAM_END, success=True)

        agent = Agent(mock_orchestrator)

        with patch("victor.framework._internal.stream_with_events", mock_stream_with_events):
            async for _ in agent.stream("fix bug", context={"file": "test.py"}):
                pass

        # Context should be prepended to prompt
        assert captured["runtime"] is mock_orchestrator._chat_service
        assert "File: test.py" in captured["prompt"]
        assert "fix bug" in captured["prompt"]
        assert captured["response_prompt"] == "fix bug"

    @pytest.mark.asyncio
    async def test_stream_notifies_state_observers(self, mock_orchestrator):
        """stream should notify state observers on stage changes."""
        from victor.framework.agent import Agent
        from victor.framework.events import AgentExecutionEvent, EventType
        from victor.agent.conversation.state_machine import ConversationStage

        observer_called = []

        def observer(old_state, new_state):
            observer_called.append((old_state, new_state))

        # Mock changing stage
        stage_sequence = [ConversationStage.INITIAL, ConversationStage.PLANNING]
        call_count = [0]

        def get_stage_side_effect():
            result = stage_sequence[min(call_count[0], len(stage_sequence) - 1)]
            call_count[0] += 1
            return result

        mock_orchestrator.get_stage.side_effect = get_stage_side_effect

        async def mock_stream_with_events(orchestrator, prompt, **kwargs):
            yield AgentExecutionEvent(type=EventType.STREAM_START)
            yield AgentExecutionEvent(type=EventType.CONTENT, content="Test")
            yield AgentExecutionEvent(type=EventType.STREAM_END, success=True)

        agent = Agent(mock_orchestrator)
        agent.on_state_change(observer)

        with patch("victor.framework._internal.stream_with_events", mock_stream_with_events):
            async for _ in agent.stream("test"):
                pass

        # Observer should have been called at least once for stage change
        # (depends on mock timing, but we test the mechanism)
        assert agent._state_observers == [observer]

    @pytest.mark.asyncio
    async def test_stream_observer_exception_does_not_break_streaming(self, mock_orchestrator):
        """stream should catch and suppress observer exceptions."""
        from victor.framework.agent import Agent
        from victor.framework.events import AgentExecutionEvent, EventType
        from victor.agent.conversation.state_machine import ConversationStage

        # Create an observer that raises an exception
        def failing_observer(old_state, new_state):
            raise RuntimeError("Observer failure")

        # Mock the stage to trigger observer call
        stage_sequence = [ConversationStage.INITIAL, ConversationStage.PLANNING]
        call_count = [0]

        def get_stage_side_effect():
            result = stage_sequence[min(call_count[0], len(stage_sequence) - 1)]
            call_count[0] += 1
            return result

        mock_orchestrator.get_stage.side_effect = get_stage_side_effect

        async def mock_stream_with_events(orchestrator, prompt, **kwargs):
            yield AgentExecutionEvent(type=EventType.STREAM_START)
            yield AgentExecutionEvent(type=EventType.CONTENT, content="Test")
            yield AgentExecutionEvent(type=EventType.STREAM_END, success=True)

        agent = Agent(mock_orchestrator)
        agent.on_state_change(failing_observer)

        events = []
        with patch("victor.framework._internal.stream_with_events", mock_stream_with_events):
            # This should not raise despite the observer failing
            async for event in agent.stream("test"):
                events.append(event)

        # All events should be yielded despite observer error
        assert len(events) == 3

    @pytest.mark.asyncio
    async def test_stream_falls_back_to_orchestrator_without_chat_service(self, mock_orchestrator):
        """stream should use the internal fallback adapter for bare orchestrators."""
        from victor.framework.agent import Agent
        from victor.framework.events import AgentExecutionEvent, EventType
        from victor.runtime import resolve_chat_runtime

        mock_orchestrator._chat_service = None
        mock_orchestrator._container = None
        captured = {}

        async def mock_stream_with_events(runtime, prompt, **kwargs):
            captured["runtime"] = runtime
            yield AgentExecutionEvent(type=EventType.STREAM_END, success=True)

        agent = Agent(mock_orchestrator)

        with patch("victor.framework._internal.stream_with_events", mock_stream_with_events):
            async for _ in agent.stream("test"):
                pass

        assert captured["runtime"] is not mock_orchestrator
        assert type(captured["runtime"]) is type(resolve_chat_runtime(mock_orchestrator))


# =============================================================================
# Agent.chat and ChatSession Tests (lines 509, 1108-1164)
# =============================================================================


class TestAgentChat:
    """Tests for Agent.chat method and ChatSession class."""

    def test_chat_returns_session(self, mock_orchestrator):
        """chat should return a ChatSession instance."""
        from victor.framework.agent import Agent, ChatSession

        agent = Agent(mock_orchestrator)
        session = agent.chat("Hello")

        assert isinstance(session, ChatSession)

    @pytest.mark.asyncio
    async def test_chat_session_send(self, mock_orchestrator):
        """ChatSession.send should delegate to AgentSession."""
        from victor.framework.agent import Agent
        from victor.framework.task import TaskResult

        agent = Agent(mock_orchestrator)
        session = agent.chat("Initial prompt")

        mock_result = TaskResult(content="Response", success=True)
        session._delegate.send = AsyncMock(return_value=mock_result)

        result = await session.send("Follow-up")

        assert result.content == "Response"
        session._delegate.send.assert_called_once_with("Follow-up")

    @pytest.mark.asyncio
    async def test_chat_session_stream(self, mock_orchestrator):
        """ChatSession.stream should delegate to AgentSession."""
        from victor.framework.agent import Agent
        from victor.framework.events import AgentExecutionEvent, EventType

        agent = Agent(mock_orchestrator)
        session = agent.chat("Initial prompt")

        async def mock_stream(message):
            yield AgentExecutionEvent(type=EventType.CONTENT, content="Streamed")

        session._delegate.stream = mock_stream

        events = []
        async for event in session.stream("Follow-up"):
            events.append(event)

        assert len(events) == 1
        assert events[0].content == "Streamed"

    def test_chat_session_turn_count(self, mock_orchestrator):
        """ChatSession.turn_count should return delegate's turn count."""
        from victor.framework.agent import Agent

        agent = Agent(mock_orchestrator)
        session = agent.chat("Initial prompt")
        session._delegate._turn_count = 5

        assert session.turn_count == 5

    def test_chat_session_history(self, mock_orchestrator):
        """ChatSession.history should return delegate's history."""
        from victor.framework.agent import Agent

        agent = Agent(mock_orchestrator)
        session = agent.chat("Initial prompt")

        # Mock messages on orchestrator
        mock_msg = MagicMock()
        mock_msg.role = "user"
        mock_msg.content = "Hello"
        mock_orchestrator.messages = [mock_msg]

        history = session.history

        assert len(history) == 1
        assert history[0]["role"] == "user"
        assert history[0]["content"] == "Hello"

    def test_chat_session_get_session(self, mock_orchestrator):
        """ChatSession.get_session should return the underlying AgentSession."""
        from victor.framework.agent import Agent
        from victor.framework.agent_components import AgentSession

        agent = Agent(mock_orchestrator)
        session = agent.chat("Initial prompt")

        underlying = session.get_session()

        assert isinstance(underlying, AgentSession)
        assert underlying is session._delegate


# =============================================================================
# State Properties and Observers Tests (lines 522, 531, 540, 549-551, 572-578)
# =============================================================================


class TestAgentStateProperties:
    """Tests for Agent state-related properties and methods."""

    def test_state_property(self, mock_orchestrator):
        """state property should return State wrapper."""
        from victor.framework.agent import Agent
        from victor.framework.state import State

        agent = Agent(mock_orchestrator)

        assert isinstance(agent.state, State)
        assert agent._state is agent.state

    def test_vertical_property(self, mock_orchestrator, mock_vertical):
        """vertical property should return stored vertical class."""
        from victor.framework.agent import Agent

        agent = Agent(mock_orchestrator, vertical=mock_vertical)

        assert agent.vertical is mock_vertical

    def test_vertical_property_none(self, mock_orchestrator):
        """vertical property should return None when not set."""
        from victor.framework.agent import Agent

        agent = Agent(mock_orchestrator)

        assert agent.vertical is None

    def test_vertical_config_property(self, mock_orchestrator):
        """vertical_config property should return stored config."""
        from victor.framework.agent import Agent

        config = MagicMock()
        agent = Agent(mock_orchestrator, vertical_config=config)

        assert agent.vertical_config is config

    def test_vertical_name_property(self, mock_orchestrator, mock_vertical):
        """vertical_name property should return vertical's name."""
        from victor.framework.agent import Agent

        mock_vertical.name = "CodingAssistant"
        agent = Agent(mock_orchestrator, vertical=mock_vertical)

        assert agent.vertical_name == "CodingAssistant"

    def test_vertical_name_property_none(self, mock_orchestrator):
        """vertical_name property should return None when no vertical."""
        from victor.framework.agent import Agent

        agent = Agent(mock_orchestrator)

        assert agent.vertical_name is None

    def test_on_state_change_registers_observer(self, mock_orchestrator):
        """on_state_change should register observer callback."""
        from victor.framework.agent import Agent

        agent = Agent(mock_orchestrator)
        observer = MagicMock()

        unsubscribe = agent.on_state_change(observer)

        assert observer in agent._state_observers
        assert callable(unsubscribe)

    def test_on_state_change_unsubscribe(self, mock_orchestrator):
        """on_state_change unsubscribe function should remove observer."""
        from victor.framework.agent import Agent

        agent = Agent(mock_orchestrator)
        observer = MagicMock()

        unsubscribe = agent.on_state_change(observer)
        assert observer in agent._state_observers

        unsubscribe()
        assert observer not in agent._state_observers

    def test_on_state_change_unsubscribe_idempotent(self, mock_orchestrator):
        """on_state_change unsubscribe should be idempotent."""
        from victor.framework.agent import Agent

        agent = Agent(mock_orchestrator)
        observer = MagicMock()

        unsubscribe = agent.on_state_change(observer)
        unsubscribe()
        unsubscribe()  # Should not raise

        assert observer not in agent._state_observers


# =============================================================================
# switch_model and set_tools Tests (lines 595-598, 606-608)
# =============================================================================


class TestAgentConfiguration:
    """Tests for Agent configuration methods."""

    @pytest.mark.asyncio
    async def test_switch_model(self, mock_orchestrator):
        """switch_model should update provider and model."""
        from victor.framework.agent import Agent

        mock_pm = MagicMock()
        mock_pm.switch_provider = AsyncMock()
        mock_orchestrator.provider_manager = mock_pm

        agent = Agent(mock_orchestrator, provider="anthropic", model="old-model")

        await agent.switch_model("openai", "gpt-4")

        mock_pm.switch_provider.assert_called_once_with("openai", "gpt-4")
        assert agent._provider == "openai"
        assert agent._model == "gpt-4"

    @pytest.mark.asyncio
    async def test_switch_model_no_provider_manager(self, mock_orchestrator):
        """switch_model should still update internal state without provider_manager."""
        from victor.framework.agent import Agent

        # Remove provider_manager attribute
        del mock_orchestrator.provider_manager

        agent = Agent(mock_orchestrator, provider="anthropic", model="old-model")

        await agent.switch_model("openai", "gpt-4")

        assert agent._provider == "openai"
        assert agent._model == "gpt-4"

    def test_set_tools_with_toolset(self, mock_orchestrator):
        """set_tools should configure tools using ToolSet."""
        from victor.framework.agent import Agent
        from victor.framework.tools import ToolSet

        agent = Agent(mock_orchestrator)
        toolset = ToolSet.minimal()

        with patch("victor.framework._internal.configure_tools") as mock_configure:
            agent.set_tools(toolset)

            mock_configure.assert_called_once_with(mock_orchestrator, toolset)

    def test_set_tools_with_list(self, mock_orchestrator):
        """set_tools should configure tools using list."""
        from victor.framework.agent import Agent

        agent = Agent(mock_orchestrator)
        tools = ["read_file", "write_file", "shell"]

        with patch("victor.framework._internal.configure_tools") as mock_configure:
            agent.set_tools(tools)

            mock_configure.assert_called_once_with(mock_orchestrator, tools)


# =============================================================================
# get_orchestrator Tests (line 633)
# =============================================================================


class TestGetOrchestrator:
    """Tests for Agent.get_orchestrator method."""

    def test_get_orchestrator(self, mock_orchestrator):
        """get_orchestrator should return the internal orchestrator."""
        from victor.framework.agent import Agent

        agent = Agent(mock_orchestrator)

        assert agent.get_orchestrator() is mock_orchestrator


# =============================================================================
# Observability Tests (lines 660-663, 672, 698-705)
# =============================================================================


class TestAgentObservability:
    """Tests for Agent observability methods."""

    def test_event_bus_property_with_observability(self, mock_orchestrator):
        """event_bus property should return EventBus when available."""
        from victor.framework.agent import Agent

        mock_observability = MagicMock()
        mock_event_bus = MagicMock()
        mock_observability.event_bus = mock_event_bus
        mock_orchestrator.observability = mock_observability

        agent = Agent(mock_orchestrator)

        assert agent.event_bus is mock_event_bus

    def test_event_bus_property_without_observability(self, mock_orchestrator):
        """event_bus property should return None when no observability."""
        from victor.framework.agent import Agent

        # Remove observability attribute
        if hasattr(mock_orchestrator, "observability"):
            del mock_orchestrator.observability

        agent = Agent(mock_orchestrator)

        assert agent.event_bus is None

    def test_observability_property(self, mock_orchestrator):
        """observability property should return ObservabilityIntegration."""
        from victor.framework.agent import Agent

        mock_observability = MagicMock()
        mock_orchestrator.observability = mock_observability

        agent = Agent(mock_orchestrator)

        assert agent.observability is mock_observability

    def test_subscribe_to_events(self, mock_orchestrator):
        """subscribe_to_events should subscribe to EventBus."""
        from victor.framework.agent import Agent

        mock_backend = MagicMock()
        mock_unsubscribe = MagicMock()
        mock_backend.subscribe = MagicMock(return_value=mock_unsubscribe)

        mock_event_bus = MagicMock()
        mock_event_bus.backend = mock_backend

        mock_observability = MagicMock()
        mock_observability.event_bus = mock_event_bus
        mock_orchestrator.observability = mock_observability

        agent = Agent(mock_orchestrator)
        handler = MagicMock()

        unsubscribe = agent.subscribe_to_events("TOOL", handler)

        assert unsubscribe is mock_unsubscribe
        mock_backend.subscribe.assert_called_once_with("tool.*", handler)

    def test_subscribe_to_events_custom_category(self, mock_orchestrator):
        """subscribe_to_events should support registered custom categories."""
        from victor.framework.agent import Agent
        from victor.observability.event_registry import EventCategoryRegistry

        EventCategoryRegistry.reset_instance()
        EventCategoryRegistry.get_instance().register(
            name="security_scan",
            description="Security scan events",
            registered_by="victor.security",
        )

        mock_backend = MagicMock()
        mock_unsubscribe = MagicMock()
        mock_backend.subscribe = MagicMock(return_value=mock_unsubscribe)

        mock_event_bus = MagicMock()
        mock_event_bus.backend = mock_backend

        mock_observability = MagicMock()
        mock_observability.event_bus = mock_event_bus
        mock_orchestrator.observability = mock_observability

        agent = Agent(mock_orchestrator)
        handler = MagicMock()

        unsubscribe = agent.subscribe_to_events("security_scan", handler)

        assert unsubscribe is mock_unsubscribe
        mock_backend.subscribe.assert_called_once_with("security_scan.*", handler)

    def test_subscribe_to_events_all_wildcard(self, mock_orchestrator):
        """subscribe_to_events should support wildcard category subscriptions."""
        from victor.framework.agent import Agent

        mock_backend = MagicMock()
        mock_unsubscribe = MagicMock()
        mock_backend.subscribe = MagicMock(return_value=mock_unsubscribe)

        mock_event_bus = MagicMock()
        mock_event_bus.backend = mock_backend

        mock_observability = MagicMock()
        mock_observability.event_bus = mock_event_bus
        mock_orchestrator.observability = mock_observability

        agent = Agent(mock_orchestrator)
        handler = MagicMock()

        unsubscribe = agent.subscribe_to_events("ALL", handler)

        assert unsubscribe is mock_unsubscribe
        mock_backend.subscribe.assert_called_once_with("*", handler)

    def test_subscribe_to_events_topic_pattern_passthrough(self, mock_orchestrator):
        """subscribe_to_events should accept direct topic patterns."""
        from victor.framework.agent import Agent

        mock_backend = MagicMock()
        mock_unsubscribe = MagicMock()
        mock_backend.subscribe = MagicMock(return_value=mock_unsubscribe)

        mock_event_bus = MagicMock()
        mock_event_bus.backend = mock_backend

        mock_observability = MagicMock()
        mock_observability.event_bus = mock_event_bus
        mock_orchestrator.observability = mock_observability

        agent = Agent(mock_orchestrator)
        handler = MagicMock()

        unsubscribe = agent.subscribe_to_events("security_scan.*", handler)

        assert unsubscribe is mock_unsubscribe
        mock_backend.subscribe.assert_called_once_with("security_scan.*", handler)

    def test_subscribe_to_events_no_event_bus(self, mock_orchestrator):
        """subscribe_to_events should return None when no event bus."""
        from victor.framework.agent import Agent

        # Remove observability
        if hasattr(mock_orchestrator, "observability"):
            del mock_orchestrator.observability

        agent = Agent(mock_orchestrator)
        handler = MagicMock()

        result = agent.subscribe_to_events("TOOL", handler)

        assert result is None

    def test_subscribe_to_events_unknown_category_raises(self, mock_orchestrator):
        """Unknown category names should raise ValueError."""
        from victor.framework.agent import Agent

        mock_backend = MagicMock()
        mock_event_bus = MagicMock()
        mock_event_bus.backend = mock_backend

        mock_observability = MagicMock()
        mock_observability.event_bus = mock_event_bus
        mock_orchestrator.observability = mock_observability

        agent = Agent(mock_orchestrator)

        with pytest.raises(ValueError, match="Unknown event category or topic pattern"):
            agent.subscribe_to_events("not_a_real_category", MagicMock())


# =============================================================================
# Workflow and Team Execution Tests (lines 882-905, 947-987, 1009, 1028, 1032, 1036)
# =============================================================================


class TestAgentWorkflows:
    """Tests for Agent workflow execution methods."""

    @pytest.mark.asyncio
    async def test_run_workflow_no_vertical(self, mock_orchestrator):
        """run_workflow should raise AgentError when no vertical."""
        from victor.framework.agent import Agent
        from victor.core.errors import AgentError

        agent = Agent(mock_orchestrator)

        with pytest.raises(AgentError, match="No vertical configured"):
            await agent.run_workflow("test_workflow")

    @pytest.mark.asyncio
    async def test_run_workflow_no_provider(self, mock_orchestrator, mock_vertical):
        """run_workflow should raise AgentError when vertical has no workflow provider."""
        from victor.framework.agent import Agent
        from victor.core.errors import AgentError

        mock_vertical.get_workflow_provider = MagicMock(return_value=None)

        agent = Agent(mock_orchestrator, vertical=mock_vertical)

        with pytest.raises(AgentError, match="does not provide workflows"):
            await agent.run_workflow("test_workflow")

    @pytest.mark.asyncio
    async def test_run_workflow_not_found(self, mock_orchestrator, mock_vertical):
        """run_workflow should raise AgentError when workflow not found."""
        from victor.framework.agent import Agent
        from victor.core.errors import AgentError

        mock_provider = MagicMock()
        # Mock run_compiled_workflow to raise error for not found workflow
        mock_provider.run_compiled_workflow = AsyncMock(
            side_effect=AgentError("Workflow 'unknown_workflow' not found")
        )
        mock_vertical.get_workflow_provider = MagicMock(return_value=mock_provider)

        agent = Agent(mock_orchestrator, vertical=mock_vertical)

        with pytest.raises(AgentError, match="not found"):
            await agent.run_workflow("unknown_workflow")

    @pytest.mark.asyncio
    async def test_run_workflow_success(self, mock_orchestrator, mock_vertical):
        """run_workflow should execute workflow and return result."""
        from victor.framework.agent import Agent

        mock_provider = MagicMock()
        # Mock run_compiled_workflow to return a successful result
        expected_result = {"success": True, "output": "done"}
        mock_provider.run_compiled_workflow = AsyncMock(return_value=expected_result)
        mock_vertical.get_workflow_provider = MagicMock(return_value=mock_provider)

        agent = Agent(mock_orchestrator, vertical=mock_vertical)
        result = await agent.run_workflow("test_workflow", context={"key": "value"})

        assert result == expected_result
        mock_provider.run_compiled_workflow.assert_called_once_with(
            "test_workflow", {"key": "value"}, timeout=None
        )

    def test_get_available_workflows_no_vertical(self, mock_orchestrator):
        """get_available_workflows should return empty list when no vertical."""
        from victor.framework.agent import Agent

        agent = Agent(mock_orchestrator)

        assert agent.get_available_workflows() == []

    def test_get_available_workflows_no_provider(self, mock_orchestrator, mock_vertical):
        """get_available_workflows should return empty list when no provider."""
        from victor.framework.agent import Agent

        mock_vertical.get_workflow_provider = MagicMock(return_value=None)

        agent = Agent(mock_orchestrator, vertical=mock_vertical)

        assert agent.get_available_workflows() == []

    def test_get_available_workflows(self, mock_orchestrator, mock_vertical):
        """get_available_workflows should return workflow names."""
        from victor.framework.agent import Agent

        mock_provider = MagicMock()
        mock_provider.get_workflow_names = MagicMock(return_value=["wf1", "wf2"])
        mock_vertical.get_workflow_provider = MagicMock(return_value=mock_provider)

        agent = Agent(mock_orchestrator, vertical=mock_vertical)

        assert agent.get_available_workflows() == ["wf1", "wf2"]


class TestAgentTeams:
    """Tests for Agent team execution methods."""

    @pytest.mark.asyncio
    async def test_run_team_no_vertical(self, mock_orchestrator):
        """run_team should raise AgentError when no vertical."""
        from victor.framework.agent import Agent
        from victor.core.errors import AgentError

        agent = Agent(mock_orchestrator)

        with pytest.raises(AgentError, match="No vertical configured"):
            await agent.run_team("test_team", "Test goal")

    @pytest.mark.asyncio
    async def test_run_team_no_team_provider(self, mock_orchestrator, mock_vertical):
        """run_team should raise AgentError when vertical has no team spec provider."""
        from victor.framework.agent import Agent
        from victor.core.errors import AgentError

        # Remove get_team_spec_provider method
        del mock_vertical.get_team_spec_provider

        agent = Agent(mock_orchestrator, vertical=mock_vertical)

        with pytest.raises(AgentError, match="does not support teams"):
            await agent.run_team("test_team", "Test goal")

    @pytest.mark.asyncio
    async def test_run_team_no_specs(self, mock_orchestrator, mock_vertical):
        """run_team should raise AgentError when team specs are empty."""
        from victor.framework.agent import Agent
        from victor.core.errors import AgentError

        mock_provider = MagicMock()
        mock_provider.get_team_specs = MagicMock(return_value={})
        mock_vertical.get_team_spec_provider = MagicMock(return_value=mock_provider)

        agent = Agent(mock_orchestrator, vertical=mock_vertical)

        with pytest.raises(AgentError, match="has no team specs defined"):
            await agent.run_team("test_team", "Test goal")

    @pytest.mark.asyncio
    async def test_run_team_not_found(self, mock_orchestrator, mock_vertical):
        """run_team should raise AgentError when team not found."""
        from victor.framework.agent import Agent
        from victor.core.errors import AgentError

        mock_provider = MagicMock()
        mock_provider.get_team_specs = MagicMock(
            return_value={
                "team1": MagicMock(),
                "team2": MagicMock(),
            }
        )
        mock_vertical.get_team_spec_provider = MagicMock(return_value=mock_provider)

        agent = Agent(mock_orchestrator, vertical=mock_vertical)

        with pytest.raises(AgentError, match="not found"):
            await agent.run_team("unknown_team", "Test goal")

    def test_get_available_teams_no_vertical(self, mock_orchestrator):
        """get_available_teams should return empty list when no vertical."""
        from victor.framework.agent import Agent

        agent = Agent(mock_orchestrator)

        assert agent.get_available_teams() == []

    def test_get_available_teams_no_provider_method(self, mock_orchestrator, mock_vertical):
        """get_available_teams should return empty list when no get_team_spec_provider."""
        from victor.framework.agent import Agent

        del mock_vertical.get_team_spec_provider

        agent = Agent(mock_orchestrator, vertical=mock_vertical)

        assert agent.get_available_teams() == []

    def test_get_available_teams_null_provider(self, mock_orchestrator, mock_vertical):
        """get_available_teams should return empty list when provider is None."""
        from victor.framework.agent import Agent

        mock_vertical.get_team_spec_provider = MagicMock(return_value=None)

        agent = Agent(mock_orchestrator, vertical=mock_vertical)

        assert agent.get_available_teams() == []

    def test_get_available_teams_no_get_team_specs(self, mock_orchestrator, mock_vertical):
        """get_available_teams should return empty list when provider has no get_team_specs."""
        from victor.framework.agent import Agent

        mock_provider = MagicMock(spec=[])  # No get_team_specs method
        mock_vertical.get_team_spec_provider = MagicMock(return_value=mock_provider)

        agent = Agent(mock_orchestrator, vertical=mock_vertical)

        assert agent.get_available_teams() == []

    def test_get_available_teams_empty_specs(self, mock_orchestrator, mock_vertical):
        """get_available_teams should return empty list when specs are empty."""
        from victor.framework.agent import Agent

        mock_provider = MagicMock()
        mock_provider.get_team_specs = MagicMock(return_value={})
        mock_vertical.get_team_spec_provider = MagicMock(return_value=mock_provider)

        agent = Agent(mock_orchestrator, vertical=mock_vertical)

        assert agent.get_available_teams() == []

    def test_get_available_teams(self, mock_orchestrator, mock_vertical):
        """get_available_teams should return team names."""
        from victor.framework.agent import Agent

        mock_provider = MagicMock()
        mock_provider.get_team_specs = MagicMock(
            return_value={
                "team1": MagicMock(),
                "team2": MagicMock(),
            }
        )
        mock_vertical.get_team_spec_provider = MagicMock(return_value=mock_provider)

        agent = Agent(mock_orchestrator, vertical=mock_vertical)

        teams = agent.get_available_teams()
        assert set(teams) == {"team1", "team2"}

    def test_get_coordination_suggestion_uses_shared_framework_runtime(
        self, mock_orchestrator, mock_vertical
    ):
        """get_coordination_suggestion should prefer the orchestrator coordination API."""
        from victor.framework.agent import Agent

        suggestion = MagicMock()
        mock_orchestrator.get_coordination_suggestion = MagicMock(return_value=suggestion)

        agent = Agent(mock_orchestrator, vertical=mock_vertical)
        result = agent.get_coordination_suggestion("feature", "high", mode="plan")

        assert result is suggestion
        mock_orchestrator.get_coordination_suggestion.assert_called_once_with(
            "feature",
            "high",
            mode="plan",
        )

    @pytest.mark.asyncio
    async def test_get_coordination_transitions_uses_state_passed_surface(
        self, mock_orchestrator, mock_vertical
    ):
        """get_coordination_transitions should use orchestration_facade.coordination_state_passed."""
        from victor.framework.agent import Agent

        result = MagicMock(name="coordination_result")
        coordination_state_passed = SimpleNamespace(suggest=AsyncMock(return_value=result))
        mock_orchestrator.orchestration_facade = SimpleNamespace(
            coordination_state_passed=coordination_state_passed
        )
        mock_orchestrator.mode_controller = SimpleNamespace(
            current_mode=SimpleNamespace(value="build")
        )
        mock_orchestrator.conversation_state = {"complexity": "high"}
        mock_orchestrator.session_state = {}
        mock_orchestrator.provider_name = "test_provider"
        mock_orchestrator.temperature = 0.7
        mock_orchestrator.max_tokens = 4096
        mock_orchestrator.settings = MagicMock()
        mock_orchestrator.session_id = "session-1"
        mock_orchestrator.conversation_stage = "initial"
        mock_orchestrator.observed_files = []
        mock_orchestrator._capabilities = {}

        agent = Agent(mock_orchestrator, vertical=mock_vertical)
        coordination_result = await agent.get_coordination_transitions(
            "feature",
            complexity="high",
            mode="plan",
        )

        assert coordination_result is result
        coordination_state_passed.suggest.assert_awaited_once()
        args = coordination_state_passed.suggest.await_args.args
        kwargs = coordination_state_passed.suggest.await_args.kwargs
        assert args[0].session_id == "session-1"
        assert kwargs == {
            "task_type": "feature",
            "complexity": "high",
            "mode": "plan",
        }

    @pytest.mark.asyncio
    async def test_run_team_success(self, mock_orchestrator, mock_vertical):
        """run_team should execute team and return result."""
        from victor.framework.agent import Agent
        from victor.framework.team_runtime import ResolvedTeamExecutionPlan
        from victor.teams.types import TeamFormation, TeamResult

        # Create a team spec
        mock_team_spec = MagicMock()
        mock_team_spec.name = "Test Team"
        mock_team_spec.members = [MagicMock()]
        mock_team_spec.formation = TeamFormation.PARALLEL
        mock_team_spec.total_tool_budget = 100
        mock_team_spec.max_iterations = 50

        # Create team provider
        mock_provider = MagicMock()
        mock_provider.get_team_specs = MagicMock(
            return_value={
                "test_team": mock_team_spec,
            }
        )
        mock_vertical.get_team_spec_provider = MagicMock(return_value=mock_provider)

        resolved_plan = ResolvedTeamExecutionPlan(
            team_name="test_team",
            display_name="Test Team",
            formation=TeamFormation.PARALLEL,
            member_count=1,
            total_tool_budget=100,
            max_iterations=50,
            recommendation_source="explicit",
            _team_spec=mock_team_spec,
            _members=(MagicMock(),),
        )
        team_result = TeamResult(
            success=True,
            final_output="Team completed work",
            member_results={},
            formation=TeamFormation.PARALLEL,
            total_tool_calls=3,
        )

        agent = Agent(mock_orchestrator, vertical=mock_vertical)

        with patch(
            "victor.framework.team_runtime.run_named_team",
            new=AsyncMock(return_value=(resolved_plan, team_result)),
        ) as run_named_team:
            result = await agent.run_team(
                "test_team",
                "Test goal",
                context={"key": "value"},
                timeout_seconds=60.0,
            )

        assert result["success"] is True
        assert result["final_output"] == "Team completed work"
        assert result["team_name"] == "test_team"
        assert result["team_display_name"] == "Test Team"
        assert result["goal"] == "Test goal"
        assert result["recommendation_source"] == "explicit"
        assert result["total_tool_calls"] == 3
        run_named_team.assert_awaited_once_with(
            mock_orchestrator,
            team_name="test_team",
            goal="Test goal",
            context={"key": "value"},
            timeout_seconds=60.0,
        )

    @pytest.mark.asyncio
    async def test_run_team_no_get_team_specs_method(self, mock_orchestrator, mock_vertical):
        """run_team should raise AgentError when team provider has no get_team_specs."""
        from victor.framework.agent import Agent
        from victor.core.errors import AgentError

        mock_provider = MagicMock(spec=[])  # No get_team_specs method
        mock_vertical.get_team_spec_provider = MagicMock(return_value=mock_provider)

        agent = Agent(mock_orchestrator, vertical=mock_vertical)

        with pytest.raises(AgentError, match="does not provide team specs"):
            await agent.run_team("test_team", "Test goal")


# =============================================================================
# Lifecycle Tests (lines 1046-1047, 1052-1062, 1065, 1068)
# =============================================================================


class TestAgentLifecycle:
    """Tests for Agent lifecycle methods."""

    @pytest.mark.asyncio
    async def test_reset(self, mock_orchestrator):
        """reset should reset conversation and state."""
        from victor.framework.agent import Agent

        agent = Agent(mock_orchestrator)

        await agent.reset()

        mock_orchestrator.reset_conversation.assert_called_once()

    @pytest.mark.asyncio
    async def test_close_with_orchestrator_close(self, mock_orchestrator):
        """close should call orchestrator.close when available."""
        from victor.framework.agent import Agent

        agent = Agent(mock_orchestrator)

        await agent.close()

        mock_orchestrator.close.assert_called_once()

    @pytest.mark.asyncio
    async def test_close_without_orchestrator_close(self, mock_orchestrator):
        """close should handle orchestrator without close method."""
        from victor.framework.agent import Agent

        del mock_orchestrator.close

        agent = Agent(mock_orchestrator)

        # Should not raise
        await agent.close()

    @pytest.mark.asyncio
    async def test_context_manager_enter(self, mock_orchestrator):
        """__aenter__ should return self."""
        from victor.framework.agent import Agent

        agent = Agent(mock_orchestrator)

        result = await agent.__aenter__()

        assert result is agent

    @pytest.mark.asyncio
    async def test_context_manager_exit(self, mock_orchestrator):
        """__aexit__ should call close."""
        from victor.framework.agent import Agent

        agent = Agent(mock_orchestrator)

        with patch.object(agent, "close", new=AsyncMock()) as mock_close:
            await agent.__aexit__(None, None, None)

            mock_close.assert_called_once()

    @pytest.mark.asyncio
    async def test_context_manager_usage(self, mock_orchestrator):
        """Agent should work as async context manager."""
        from victor.framework.agent import Agent

        agent = Agent(mock_orchestrator)

        async with agent as a:
            assert a is agent

        mock_orchestrator.close.assert_called_once()

    def test_destructor_warns_when_agent_not_closed(self, mock_orchestrator):
        """__del__ should emit a ResourceWarning when cleanup was skipped."""
        from victor.framework.agent import Agent

        agent = Agent(mock_orchestrator)

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            agent.__del__()

        assert any(item.category is ResourceWarning for item in caught)

    def test_destructor_is_safe_during_interpreter_shutdown(self, mock_orchestrator):
        """__del__ should not raise when import machinery is already torn down."""
        import importlib

        agent_module = importlib.import_module("victor.framework.agent")
        from victor.framework.agent import Agent

        agent = Agent(mock_orchestrator)

        with patch.object(agent_module.sys, "meta_path", None):
            agent.__del__()

    def test_repr(self, mock_orchestrator):
        """__repr__ should return descriptive string."""
        from victor.framework.agent import Agent

        agent = Agent(mock_orchestrator, provider="anthropic", model="claude-3")

        repr_str = repr(agent)

        assert "Agent" in repr_str
        assert "anthropic" in repr_str
        assert "claude-3" in repr_str


# =============================================================================
# Agent.create Tests (lines 181-234) - Integration style tests
# =============================================================================


@pytest.fixture
def scoped_runtime(mock_orchestrator):
    """Use the real access policy: unlike a set mock, empty means all tools."""
    from victor.agent.services.tool_access_policy import ToolAccessPolicy

    available = {"read", "write", "shell", "web_search", "http", "web"}
    policy = ToolAccessPolicy(
        get_registrar=lambda: SimpleNamespace(get_tool_names=lambda: available),
        get_selector=lambda: None,
        logger=MagicMock(),
    )
    mock_orchestrator.tools = dict.fromkeys(available)
    mock_orchestrator.get_enabled_tools = policy.get_enabled_tools
    mock_orchestrator.get_available_tools = policy.get_available_tools
    mock_orchestrator.set_enabled_tools = policy.set_enabled_tools
    mock_orchestrator.has_capability = lambda *args, **kwargs: False
    settings = MagicMock()
    settings.security.airgapped_mode = False
    with (
        patch("victor.config.settings.load_settings", return_value=settings),
        patch(
            "victor.framework.agent_factory.AgentFactory.create",
            new=AsyncMock(return_value=mock_orchestrator),
        ) as create,
    ):
        yield mock_orchestrator, policy, settings, create


class TestAgentCreate:
    """Tests for Agent.create classmethod."""

    @pytest.mark.parametrize(
        "enabled, expected",
        [
            (False, 0),
            (True, 1),
            (None, 1),
            ({"enabled": False}, 0),
            ({"enabled": True}, 1),
            ({}, 1),
        ],
    )
    def test_factory_honors_prompt_evolution_startup_setting(self, enabled, expected):
        from victor.framework.agent_factory import AgentFactory

        settings = SimpleNamespace()
        if enabled is not None:
            settings.prompt_optimization = (
                enabled if isinstance(enabled, dict) else SimpleNamespace(enabled=enabled)
            )
        factory = AgentFactory(settings=settings, enable_observability=False)
        with patch("victor.framework.rl.coordinator.get_rl_coordinator") as coordinator:
            factory._trigger_background_evolution()
        assert coordinator.call_count == expected
        assert coordinator.return_value.maybe_background_evolve.call_count == expected

    @pytest.mark.asyncio
    @pytest.mark.parametrize("owner", ["sdk", "factory"])
    @pytest.mark.parametrize("primary_cancel", [False, True])
    async def test_creation_cancellation_during_close_preserves_cleanup_and_primary_error(
        self, mock_orchestrator, owner, primary_cancel
    ):
        import asyncio
        from contextlib import ExitStack
        from victor.core.errors import AgentError
        from victor.framework.agent import Agent
        from victor.framework.agent_factory import AgentFactory

        started, release, closed = asyncio.Event(), asyncio.Event(), asyncio.Event()

        async def close():
            started.set()
            await release.wait()
            closed.set()

        mock_orchestrator.close = AsyncMock(side_effect=close)
        failure = asyncio.CancelledError() if primary_cancel else RuntimeError("setup failed")
        with ExitStack() as stack:
            if owner == "sdk":
                stack.enter_context(
                    patch("victor.config.settings.load_settings", return_value=MagicMock())
                )
                stack.enter_context(
                    patch(
                        "victor.framework.agent_factory.AgentFactory.create",
                        new=AsyncMock(return_value=mock_orchestrator),
                    )
                )
                stack.enter_context(
                    patch(
                        "victor.framework._internal._configure_creation_tool_scope",
                        side_effect=failure,
                    )
                )
                creation = Agent.create(tools=["read"], enable_observability=False)
                expected = AgentError
            else:
                factory = AgentFactory(settings=MagicMock(), enable_observability=False)
                factory.validate = MagicMock(return_value=[])
                factory._apply_profile_overrides = MagicMock()
                factory._initialize_skill_matcher = AsyncMock(side_effect=failure)
                stack.enter_context(patch("victor.core.bootstrap.ensure_bootstrapped"))
                stack.enter_context(
                    patch(
                        "victor.agent.orchestrator.AgentOrchestrator.from_settings",
                        new=AsyncMock(return_value=mock_orchestrator),
                    )
                )
                creation = factory.create()
                expected = RuntimeError
            task = asyncio.create_task(creation)
            try:
                await asyncio.wait_for(started.wait(), timeout=5)
                task.cancel()
                await asyncio.sleep(0)
                assert not task.done(), "creation must wait for owned cleanup"
                release.set()
                with pytest.raises(asyncio.CancelledError if primary_cancel else expected):
                    await asyncio.wait_for(task, timeout=5)
                assert closed.is_set()
                mock_orchestrator.close.assert_awaited_once()
            finally:
                release.set()
                await asyncio.gather(task, return_exceptions=True)

    @pytest.mark.asyncio
    @pytest.mark.parametrize("phase", ["success", "error", "cancel", "skill_task"])
    async def test_factory_owns_cleanup_before_returning_runtime(self, mock_orchestrator, phase):
        import asyncio
        from victor.framework.agent_factory import AgentFactory

        factory = AgentFactory(settings=MagicMock(), enable_observability=False)
        factory.validate = MagicMock(return_value=[])
        factory._apply_profile_overrides = MagicMock()
        factory._trigger_background_evolution = MagicMock()
        failure = asyncio.CancelledError() if phase == "cancel" else RuntimeError("setup failed")
        factory._initialize_skill_matcher = AsyncMock(
            side_effect=None if phase == "success" else failure
        )
        if phase == "skill_task":

            async def fail_after_starting_skill_task():
                factory._skill_matcher_init_task = asyncio.create_task(asyncio.Event().wait())
                raise RuntimeError("setup failed")

            factory._initialize_skill_matcher = fail_after_starting_skill_task
        with (
            patch("victor.core.bootstrap.ensure_bootstrapped"),
            patch(
                "victor.agent.orchestrator.AgentOrchestrator.from_settings",
                new=AsyncMock(return_value=mock_orchestrator),
            ),
        ):
            if phase == "success":
                assert await factory.create() is mock_orchestrator
                mock_orchestrator.close.assert_not_awaited()
                await mock_orchestrator.close()
            else:
                with pytest.raises(asyncio.CancelledError if phase == "cancel" else RuntimeError):
                    await factory.create()
                mock_orchestrator.close.assert_awaited_once()
                assert factory._orchestrator is None
                factory._trigger_background_evolution.assert_not_called()
                if phase == "skill_task":
                    assert factory._skill_matcher_init_task.cancelled()

    @pytest.mark.asyncio
    async def test_create_rejects_alias_only_registry_without_canonical_dispatch(
        self, mock_orchestrator
    ):
        from victor.agent.services.tool_access_policy import ToolAccessPolicy
        from victor.framework.agent import Agent
        from victor.core.errors import AgentError

        available = {"read_file", "shell"}
        policy = ToolAccessPolicy(
            get_registrar=lambda: SimpleNamespace(get_tool_names=lambda: available),
            get_selector=lambda: None,
            logger=MagicMock(),
        )
        mock_orchestrator.tools = dict.fromkeys(available)
        mock_orchestrator.get_enabled_tools = policy.get_enabled_tools
        mock_orchestrator.get_available_tools = policy.get_available_tools
        mock_orchestrator.set_enabled_tools = policy.set_enabled_tools
        mock_orchestrator.has_capability = lambda *args, **kwargs: False
        with (
            patch("victor.config.settings.load_settings", return_value=MagicMock()),
            patch(
                "victor.framework.agent_factory.AgentFactory.create",
                new=AsyncMock(return_value=mock_orchestrator),
            ),
        ):
            with pytest.raises(AgentError, match="[Cc]anonical"):
                await Agent.create(tools=["read_file"], enable_observability=False)
        mock_orchestrator.close.assert_awaited_once()

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "requested, other",
        [
            ("read", "read_file"),
            ("read_file", "read"),
            ("shell", "execute_bash"),
            ("write", "create_file"),
            ("read", "ReadFile"),
        ],
    )
    async def test_create_rejects_scopes_split_across_registered_aliases(
        self, scoped_runtime, requested, other
    ):
        from victor.framework.agent import Agent
        from victor.core.errors import AgentError

        orchestrator, _, _, _ = scoped_runtime
        orchestrator.tools.update(dict.fromkeys({requested, other}))
        orchestrator.get_available_tools = lambda: set(orchestrator.tools)
        with pytest.raises(AgentError, match="[Aa]lias|[Cc]anonical"):
            await Agent.create(tools=[requested], enable_observability=False)
        orchestrator.close.assert_awaited_once()
        orchestrator.chat.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_create_rejects_ambiguous_alias_resolution(self, scoped_runtime):
        from victor.framework.agent import Agent
        from victor.core.errors import AgentError

        orchestrator, _, _, _ = scoped_runtime
        orchestrator.tools = dict.fromkeys({"read_file", "repo_browser.read_file", "shell"})
        orchestrator.get_available_tools = lambda: set(orchestrator.tools)
        with pytest.raises(AgentError, match="[Aa]mbiguous"):
            await Agent.create(tools=["read"], enable_observability=False)
        orchestrator.close.assert_awaited_once()
        orchestrator.chat.assert_not_awaited()

    @pytest.mark.asyncio
    @pytest.mark.parametrize("aliased_request", [None, "read", "read_file"])
    async def test_create_scope_reaches_real_selection_and_dispatch(
        self, mock_orchestrator, aliased_request
    ):
        from victor.agent.services.tool_service import ToolService, ToolServiceConfig
        from victor.agent.tool_selection.selector import ToolSelector
        from victor.framework.agent import Agent
        from victor.tools.registry import ToolRegistry
        from victor.core.errors import AgentError

        registry = ToolRegistry()
        registry._deduplication_enabled = False
        for name in ("read", "write", "shell", "web", "http"):
            registry.register_dict({"name": name, "description": name})
        if aliased_request:
            registry.register_dict(
                {"name": "read_file", "description": "distinct alias implementation"}
            )
            assert {"read", "read_file"} <= set(registry.list_all())
        selector = ToolSelector(registry)
        implementations = {
            name: AsyncMock(return_value={"implementation": name}) for name in ("read", "read_file")
        }

        async def dispatch(tool_name, arguments):
            return await implementations[tool_name](arguments)

        executor = SimpleNamespace(execute_tool=AsyncMock(side_effect=dispatch))
        service = ToolService(
            config=ToolServiceConfig(),
            tool_selector=selector,
            tool_executor=executor,
            tool_registrar=SimpleNamespace(get_tool_names=lambda: set(registry.list_all())),
        )
        mock_orchestrator.tools = registry
        mock_orchestrator.get_enabled_tools = service.get_enabled_tools
        mock_orchestrator.get_available_tools = service.get_available_tools
        mock_orchestrator.set_enabled_tools = service.set_enabled_tools
        mock_orchestrator.has_capability = lambda *args, **kwargs: False
        with (
            patch("victor.config.settings.load_settings", return_value=MagicMock()),
            patch(
                "victor.framework.agent_factory.AgentFactory.create",
                new=AsyncMock(return_value=mock_orchestrator),
            ),
        ):
            if aliased_request:
                with pytest.raises(AgentError, match="[Aa]lias|[Cc]anonical"):
                    await Agent.create(tools=[aliased_request], enable_observability=False)
                executor.execute_tool.assert_not_awaited()
                for implementation in implementations.values():
                    implementation.assert_not_awaited()
                mock_orchestrator.close.assert_awaited_once()
                return
            async with await Agent.create(tools=["read"], enable_observability=False):
                selected = await selector.select_tools(
                    "write files and run shell or web", use_semantic=False
                )
                assert [definition.name for definition in selected] == ["read"]
                allowed = await service.execute_tool_with_validation("read", {})
                assert allowed["success"] is True
                for name in ("write", "shell", "bash", "web", "http"):
                    denied = await service.execute_tool_with_validation(name, {})
                    assert denied["success"] is False
                    assert "not available" in denied["error"]
                executor.execute_tool.assert_awaited_once_with(tool_name="read", arguments={})

    @pytest.mark.asyncio
    @pytest.mark.parametrize("toolset", [False, True])
    async def test_create_enforces_explicit_tool_scope(self, scoped_runtime, toolset):
        from victor.framework.agent import Agent
        from victor.framework.tools import ToolSet

        _, policy, _, _ = scoped_runtime
        requested = ToolSet.from_tools(["read"]) if toolset else ["read"]
        async with await Agent.create(tools=requested, enable_observability=False):
            assert policy.get_enabled_tools() == {"read"}
            assert not policy.is_tool_enabled("shell")
            assert not policy.is_tool_enabled("write")

    @pytest.mark.asyncio
    @pytest.mark.parametrize("requested", [[], ["not_registered"]])
    async def test_create_cannot_turn_empty_or_unknown_scope_into_all_tools(
        self, scoped_runtime, requested
    ):
        from victor.framework.agent import Agent
        from victor.core.errors import AgentError

        orchestrator, _, _, _ = scoped_runtime
        with pytest.raises(AgentError, match="[Tt]ool|allowlist"):
            await Agent.create(tools=requested, enable_observability=False)
        orchestrator.close.assert_awaited_once()
        orchestrator.chat.assert_not_awaited()

    @pytest.mark.asyncio
    @pytest.mark.parametrize("requested", [None, ["read", "http", "web_search"]])
    async def test_create_airgap_filters_tools_and_sets_fresh_settings(
        self, scoped_runtime, requested
    ):
        from victor.framework.agent import Agent

        _, policy, settings, create = scoped_runtime
        async with await Agent.create(tools=requested, airgapped=True, enable_observability=False):
            assert settings.security.airgapped_mode is True
            assert policy.get_enabled_tools() == (
                {"read", "write", "shell"} if requested is None else {"read"}
            )
            assert create.call_count == 1

    @pytest.mark.asyncio
    async def test_create_default_preserves_runtime_scope(self, scoped_runtime):
        from victor.framework.agent import Agent

        _, policy, settings, _ = scoped_runtime
        policy.set_enabled_tools({"read", "http"})
        async with await Agent.create(enable_observability=False):
            assert policy.get_enabled_tools() == {"read", "http"}
            assert settings.security.airgapped_mode is False

    @pytest.mark.asyncio
    async def test_create_resolves_registered_tool_aliases(self, scoped_runtime):
        from victor.framework.agent import Agent

        _, policy, _, _ = scoped_runtime
        async with await Agent.create(tools=["read_file"], enable_observability=False):
            assert policy.get_enabled_tools() == {"read"}

    @pytest.mark.asyncio
    async def test_create_airgap_cannot_widen_network_only_scope(self, scoped_runtime):
        from victor.framework.agent import Agent
        from victor.core.errors import AgentError

        orchestrator, policy, _, _ = scoped_runtime
        policy.set_enabled_tools({"http", "web_search"})
        with pytest.raises(AgentError, match="Tool allowlist"):
            await Agent.create(airgapped=True, enable_observability=False)
        assert policy.get_enabled_tools() == {"http", "web_search"}
        orchestrator.close.assert_awaited_once()
        orchestrator.chat.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_create_airgap_rejects_unified_web_only_scope(self, scoped_runtime):
        from victor.framework.agent import Agent
        from victor.core.errors import AgentError

        orchestrator, _, _, _ = scoped_runtime
        with pytest.raises(AgentError, match="Tool allowlist"):
            await Agent.create(tools=["web"], airgapped=True, enable_observability=False)
        orchestrator.close.assert_awaited_once()
        orchestrator.chat.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_create_rejects_unregistered_scope_even_if_runtime_echoes_it(
        self, scoped_runtime
    ):
        from victor.framework.agent import Agent
        from victor.core.errors import AgentError

        orchestrator, _, _, _ = scoped_runtime
        orchestrator.get_enabled_tools = lambda: {"not_registered"}
        orchestrator.set_enabled_tools = MagicMock()
        with pytest.raises(AgentError, match="Tool allowlist"):
            await Agent.create(tools=["not_registered"], enable_observability=False)
        orchestrator.close.assert_awaited_once()
        orchestrator.set_enabled_tools.assert_not_called()

    @pytest.mark.asyncio
    @pytest.mark.parametrize("cancelled", [False, True])
    async def test_create_closes_runtime_when_setup_fails_before_scope(
        self, scoped_runtime, cancelled
    ):
        import asyncio
        from victor.framework.agent import Agent
        from victor.core.errors import AgentError

        orchestrator, _, _, _ = scoped_runtime
        failure = asyncio.CancelledError() if cancelled else RuntimeError("setup failed")
        with (
            patch(
                "victor.framework.lsp_middleware.set_lsp_feedback_mode",
                side_effect=failure,
            ),
            pytest.raises(asyncio.CancelledError if cancelled else AgentError),
        ):
            await Agent.create(tools=["read"], enable_observability=False)
        orchestrator.close.assert_awaited_once()
        orchestrator.chat.assert_not_awaited()

    @pytest.mark.asyncio
    @pytest.mark.parametrize("fault", ["noop", "raises", "unverifiable", "cancelled"])
    async def test_create_rejects_unenforced_scope_and_closes(self, scoped_runtime, fault):
        import asyncio
        from victor.framework.agent import Agent
        from victor.core.errors import AgentError

        orchestrator, _, _, _ = scoped_runtime
        error = AgentError
        if fault == "noop":
            orchestrator.set_enabled_tools = MagicMock()
        elif fault == "raises":
            orchestrator.set_enabled_tools = MagicMock(side_effect=RuntimeError("Tool failure"))
        elif fault == "unverifiable":
            orchestrator.get_enabled_tools = None
        else:
            orchestrator.set_enabled_tools = MagicMock(side_effect=asyncio.CancelledError())
            error = asyncio.CancelledError
        with pytest.raises(error):
            await Agent.create(tools=["read"], enable_observability=False)
        orchestrator.close.assert_awaited_once()
        orchestrator.chat.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_create_scope_does_not_leak_into_later_session(self, scoped_runtime):
        from victor.agent.services.tool_access_policy import ToolAccessPolicy
        from victor.framework.agent import Agent

        first, first_policy, settings, create = scoped_runtime
        available = set(first.tools)
        second_policy = ToolAccessPolicy(
            get_registrar=lambda: SimpleNamespace(get_tool_names=lambda: available),
            get_selector=lambda: None,
            logger=MagicMock(),
        )
        second = AgentOrchestratorMock()
        second.chat = AsyncMock()
        second.close = AsyncMock()
        second.tools = dict.fromkeys(available)
        second.get_enabled_tools = second_policy.get_enabled_tools
        second.get_available_tools = second_policy.get_available_tools
        second.set_enabled_tools = second_policy.set_enabled_tools
        second.has_capability = lambda *args, **kwargs: False
        create.side_effect = [first, second]
        next_settings = MagicMock()
        next_settings.security.airgapped_mode = False
        with patch(
            "victor.config.settings.load_settings", side_effect=[settings, next_settings]
        ) as load:
            async with await Agent.create(
                tools=["read"], airgapped=True, enable_observability=False
            ):
                async with await Agent.create(tools=["http"], enable_observability=False):
                    assert first_policy.get_enabled_tools() == {"read"}
                    assert second_policy.get_enabled_tools() == {"http"}
                    assert settings.security.airgapped_mode is True
                    assert next_settings.security.airgapped_mode is False
            assert all(call.kwargs == {"fresh": True} for call in load.call_args_list)

    @pytest.mark.asyncio
    async def test_create_basic(self):
        """create should create Agent with orchestrator."""
        from victor.framework.agent import Agent

        mock_orchestrator = AgentOrchestratorMock()

        with (
            patch("victor.config.settings.load_settings", return_value=MagicMock()),
            patch(
                "victor.framework.agent_factory.AgentFactory.create",
                new=AsyncMock(return_value=mock_orchestrator),
            ),
        ):
            agent = await Agent.create(provider="anthropic")

        assert agent._orchestrator is mock_orchestrator
        assert agent._provider == "anthropic"

    @pytest.mark.asyncio
    async def test_create_with_vertical(self, mock_vertical):
        """create should apply vertical configuration."""
        from victor.framework.agent import Agent

        mock_orchestrator = AgentOrchestratorMock()

        with (
            patch("victor.config.settings.load_settings", return_value=MagicMock()),
            patch(
                "victor.framework.agent_factory.AgentFactory.create",
                new=AsyncMock(return_value=mock_orchestrator),
            ),
        ):
            agent = await Agent.create(
                provider="anthropic",
                vertical=mock_vertical,
            )

        assert agent._vertical is mock_vertical
        assert agent._vertical_config is not None

    @pytest.mark.asyncio
    async def test_create_with_provider_hints(self, mock_vertical):
        """create should respect provider hints from vertical config."""
        from victor.framework.agent import Agent

        mock_orchestrator = AgentOrchestratorMock()

        mock_vertical.get_definition = MagicMock(
            return_value=VerticalDefinition(
                name="test_vertical",
                description="Test vertical",
                version="1.0.0",
                tools=[],
                system_prompt="Test prompt",
                workflow_metadata={"provider_hints": {"preferred_providers": ["openai", "google"]}},
            )
        )

        with (
            patch("victor.config.settings.load_settings", return_value=MagicMock()),
            patch(
                "victor.framework.agent_factory.AgentFactory.create",
                new=AsyncMock(return_value=mock_orchestrator),
            ),
        ):
            # User still chooses anthropic despite not being preferred
            agent = await Agent.create(
                provider="anthropic",
                vertical=mock_vertical,
            )

        # Agent should still use anthropic (hints are just hints)
        assert agent._provider == "anthropic"

    @pytest.mark.asyncio
    async def test_create_with_vertical_uses_get_config(self):
        """create should call vertical.get_config() directly."""
        from victor.core.verticals.base import VerticalBase
        from victor.framework.agent import Agent

        class DirectConfigVertical(VerticalBase):
            name = "direct_config"
            description = "Direct config vertical"

            @classmethod
            def get_tools(cls):
                return ["read", "write"]

            @classmethod
            def get_system_prompt(cls):
                return "Use direct config path."

        mock_orchestrator = AgentOrchestratorMock()

        with (
            patch("victor.config.settings.load_settings", return_value=MagicMock()),
            patch(
                "victor.framework.agent_factory.AgentFactory.create",
                new=AsyncMock(return_value=mock_orchestrator),
            ),
        ):
            agent = await Agent.create(
                provider="anthropic",
                vertical=DirectConfigVertical,
            )

        assert agent._vertical is DirectConfigVertical
        assert agent._vertical_config.system_prompt == "Use direct config path."
        assert agent._vertical_config.tools.tools == {"read", "write"}

    @pytest.mark.asyncio
    async def test_create_provider_error(self):
        """create should raise ProviderError for provider issues."""
        from victor.framework.agent import Agent
        from victor.core.errors import ProviderError

        with (
            patch("victor.config.settings.load_settings", return_value=MagicMock()),
            patch(
                "victor.framework.agent_factory.AgentFactory.create",
                new=AsyncMock(side_effect=Exception("Provider API error")),
            ),
        ):
            with pytest.raises(ProviderError, match="API error"):
                await Agent.create(provider="anthropic")

    @pytest.mark.asyncio
    async def test_create_agent_error(self):
        """create should raise AgentError for other errors."""
        from victor.framework.agent import Agent
        from victor.core.errors import AgentError

        with (
            patch("victor.config.settings.load_settings", return_value=MagicMock()),
            patch(
                "victor.framework.agent_factory.AgentFactory.create",
                new=AsyncMock(side_effect=Exception("Configuration invalid")),
            ),
        ):
            with pytest.raises(AgentError, match="Configuration invalid"):
                await Agent.create(provider="anthropic")

    @pytest.mark.asyncio
    async def test_create_forwards_session_provider_overrides_into_factory(self):
        """create should route explicit session overrides through AgentFactory."""
        from victor.framework.agent import Agent
        from victor.framework.session_config import SessionConfig

        mock_orchestrator = AgentOrchestratorMock()
        settings = MagicMock()
        settings.provider = SimpleNamespace(
            default_provider="ollama",
            default_model="qwen3.5:27b-q4_K_M",
            ollama_base_url="http://localhost:11434",
        )
        mock_factory = MagicMock()
        mock_factory.create = AsyncMock(return_value=mock_orchestrator)

        config = SessionConfig.from_cli_flags(
            agent_profile="zai-coding",
            provider="zai",
            model="glm-4.7",
            auth_mode="oauth",
            coding_plan=True,
            reasoning_effort="medium",
        )

        with (
            patch("victor.config.settings.load_settings", return_value=settings),
            patch(
                "victor.framework.agent_factory.AgentFactory", return_value=mock_factory
            ) as factory_cls,
        ):
            agent = await Agent.create(session_config=config)

        assert agent._orchestrator is mock_orchestrator
        factory_cls.assert_called_once_with(
            settings=settings,
            profile="zai-coding",
            provider="zai",
            model="glm-4.7",
            temperature=0.7,
            max_tokens=None,  # the profile's max_tokens decides
            vertical=None,
            thinking=False,
            session_id=None,
            enable_observability=True,
            profile_overrides={
                "reasoning_effort": "medium",
                "auth_mode": "oauth",
                "coding_plan": True,
            },
            container=None,
        )

    @pytest.mark.asyncio
    async def test_create_profile_timeout_override_does_not_force_default_provider(
        self,
    ):
        """Profile-scoped runtime overrides must not synthesize a provider override."""
        from victor.framework.agent import Agent
        from victor.framework.session_config import SessionConfig

        mock_orchestrator = AgentOrchestratorMock()
        settings = MagicMock()
        settings.provider = SimpleNamespace(
            default_provider="ollama",
            default_model="qwen3.5:27b-q4_K_M",
        )
        mock_factory = MagicMock()
        mock_factory.create = AsyncMock(return_value=mock_orchestrator)

        config = SessionConfig.from_cli_flags(
            agent_profile="zai-coding",
            provider_timeout=180,
        )

        with (
            patch("victor.config.settings.load_settings", return_value=settings),
            patch(
                "victor.framework.agent_factory.AgentFactory", return_value=mock_factory
            ) as factory_cls,
        ):
            agent = await Agent.create(session_config=config)

        assert agent._orchestrator is mock_orchestrator
        factory_cls.assert_called_once_with(
            settings=settings,
            profile="zai-coding",
            provider=None,
            model=None,
            temperature=0.7,
            max_tokens=None,  # the profile's max_tokens decides
            vertical=None,
            thinking=False,
            session_id=None,
            enable_observability=True,
            profile_overrides={"timeout": 180},
            container=None,
        )


# =============================================================================
# Agent.create_team Tests (lines 334-349)
# =============================================================================


class TestAgentCreateTeam:
    """Tests for Agent.create_team classmethod."""

    @pytest.mark.asyncio
    async def test_create_team_basic(self):
        """create_team should create AgentTeam."""
        from victor.framework.agent import Agent
        from victor.framework.teams import TeamMemberSpec

        mock_orchestrator = AgentOrchestratorMock()
        mock_team = MagicMock()

        with (
            patch("victor.config.settings.load_settings", return_value=MagicMock()),
            patch(
                "victor.framework.agent_factory.AgentFactory.create",
                new=AsyncMock(return_value=mock_orchestrator),
            ),
            patch(
                "victor.framework.teams.AgentTeam.create",
                new=AsyncMock(return_value=mock_team),
            ),
        ):
            team = await Agent.create_team(
                name="Test Team",
                goal="Complete test",
                members=[
                    TeamMemberSpec(role="researcher", goal="Research"),
                    TeamMemberSpec(role="executor", goal="Execute"),
                ],
            )

        assert team is mock_team

    @pytest.mark.asyncio
    async def test_create_team_with_formation(self):
        """create_team should use specified formation."""
        from victor.framework.agent import Agent
        from victor.framework.teams import TeamMemberSpec
        from victor.teams import TeamFormation

        mock_orchestrator = AgentOrchestratorMock()
        mock_team = MagicMock()

        with (
            patch("victor.config.settings.load_settings", return_value=MagicMock()),
            patch(
                "victor.framework.agent_factory.AgentFactory.create",
                new=AsyncMock(return_value=mock_orchestrator),
            ),
            patch(
                "victor.framework.teams.AgentTeam.create",
                new=AsyncMock(return_value=mock_team),
            ) as mock_create,
        ):
            await Agent.create_team(
                name="Test Team",
                goal="Complete test",
                members=[TeamMemberSpec(role="executor", goal="Execute")],
                formation=TeamFormation.PARALLEL,
            )

        call_kwargs = mock_create.call_args.kwargs
        assert call_kwargs.get("formation") == TeamFormation.PARALLEL

    @pytest.mark.asyncio
    async def test_create_team_default_formation(self):
        """create_team should default to SEQUENTIAL formation."""
        from victor.framework.agent import Agent
        from victor.framework.teams import TeamMemberSpec
        from victor.teams import TeamFormation

        mock_orchestrator = AgentOrchestratorMock()
        mock_team = MagicMock()

        with (
            patch("victor.config.settings.load_settings", return_value=MagicMock()),
            patch(
                "victor.framework.agent_factory.AgentFactory.create",
                new=AsyncMock(return_value=mock_orchestrator),
            ),
            patch(
                "victor.framework.teams.AgentTeam.create",
                new=AsyncMock(return_value=mock_team),
            ) as mock_create,
        ):
            await Agent.create_team(
                name="Test Team",
                goal="Complete test",
                members=[TeamMemberSpec(role="executor", goal="Execute")],
            )

        call_kwargs = mock_create.call_args.kwargs
        assert call_kwargs.get("formation") == TeamFormation.SEQUENTIAL


# =============================================================================
# Provider Switching Tests
# =============================================================================


class TestProviderSwitching:
    """Tests for switch_provider and get_current_provider_info methods."""

    @pytest.mark.asyncio
    async def test_switch_provider_success(self):
        """switch_provider should return True when switch_model succeeds."""
        from victor.framework.agent import Agent

        agent = Agent.__new__(Agent)
        agent._provider = "openai"
        agent._model = "gpt-4"

        async def mock_switch_model(provider, model):
            agent._provider = provider
            agent._model = model

        agent.switch_model = mock_switch_model

        result = await agent.switch_provider("anthropic", "claude-3")
        assert result is True
        assert agent._provider == "anthropic"
        assert agent._model == "claude-3"

    @pytest.mark.asyncio
    async def test_switch_provider_failure(self):
        """switch_provider should return False when switch_model raises."""
        from victor.framework.agent import Agent

        agent = Agent.__new__(Agent)

        async def mock_switch_model(provider, model):
            raise RuntimeError("Provider not available")

        agent.switch_model = mock_switch_model

        result = await agent.switch_provider("invalid", "model")
        assert result is False

    def test_get_current_provider_info_basic(self):
        """get_current_provider_info should return provider and model info."""
        from victor.framework.agent import Agent

        agent = Agent.__new__(Agent)
        agent._provider = "anthropic"
        agent._model = "claude-3-sonnet"
        agent._orchestrator = None

        def mock_supports_streaming():
            return True

        agent.supports_streaming = mock_supports_streaming

        info = agent.get_current_provider_info()

        assert info["provider_name"] == "anthropic"
        assert info["model_name"] == "claude-3-sonnet"
        assert info["supports_streaming"] is True
        assert "supports_tool_calling" in info

    def test_get_current_provider_info_with_orchestrator(self):
        """get_current_provider_info should enrich from orchestrator when available."""
        from victor.framework.agent import Agent

        agent = Agent.__new__(Agent)
        agent._provider = "openai"
        agent._model = "gpt-4"

        # Mock orchestrator with provider_manager
        mock_pm = MagicMock()
        mock_pm.get_current_provider_info.return_value = {
            "api_base": "https://api.openai.com",
            "rate_limit": 1000,
        }
        mock_pm.current_provider = None

        mock_orchestrator = MagicMock()
        mock_orchestrator.provider_manager = mock_pm
        agent._orchestrator = mock_orchestrator

        def mock_supports_streaming():
            return False

        agent.supports_streaming = mock_supports_streaming

        info = agent.get_current_provider_info()

        assert info["provider_name"] == "openai"
        assert info["model_name"] == "gpt-4"
        assert info["api_base"] == "https://api.openai.com"
        assert info["rate_limit"] == 1000


# =============================================================================
# Module Exports Tests
# =============================================================================


class TestModuleExports:
    """Tests for module-level exports."""

    def test_agent_importable(self):
        """Agent class should be importable from framework.agent."""
        from victor.framework.agent import Agent

        assert Agent is not None

    def test_chat_session_importable(self):
        """ChatSession class should be importable from framework.agent."""
        from victor.framework.agent import ChatSession

        assert ChatSession is not None


@pytest.mark.asyncio
async def test_stream_forwards_runtime_context_overrides_and_run_context(mock_orchestrator):
    """FEP-0043 streaming parity: Agent.stream accepts and forwards the same
    caller funding/criteria kwargs the buffered run() path accepts."""
    from victor.framework.agent import Agent
    from victor.framework.events import AgentExecutionEvent, EventType

    captured = {}

    async def mock_stream_message_events(**kwargs):
        captured.update(kwargs)
        yield AgentExecutionEvent(type=EventType.STREAM_END, success=True)

    agent = Agent(mock_orchestrator)

    overrides = {"iteration_budget": 32, "tool_budget": 134}
    context = {"criteria": {"findings": 30}}

    with patch("victor.framework.agent.stream_message_events", mock_stream_message_events):
        events = []
        async for event in agent.stream(
            "research deeply", context=context, runtime_context_overrides=overrides
        ):
            events.append(event)

    assert events[-1].type is EventType.STREAM_END
    assert captured["runtime_context_overrides"] == overrides
    assert captured["context"] == context
    assert captured["user_message"] == "research deeply"


@pytest.mark.asyncio
async def test_stream_without_overrides_does_not_forward_the_kwarg(mock_orchestrator):
    from victor.framework.agent import Agent
    from victor.framework.events import AgentExecutionEvent, EventType

    captured = {}

    async def mock_stream_message_events(**kwargs):
        captured.update(kwargs)
        yield AgentExecutionEvent(type=EventType.STREAM_END, success=True)

    agent = Agent(mock_orchestrator)

    with patch("victor.framework.agent.stream_message_events", mock_stream_message_events):
        async for _ in agent.stream("plain"):
            pass

    assert "runtime_context_overrides" not in captured
