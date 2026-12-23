"""VictorClient — unified facade making CLI/Web first-class framework clients.

This is the SINGLE entry point that the UI layer (CLI, Web server) uses
to interact with the framework. It properly delegates to SERVICES layer
instead of bypassing to orchestrator.

Architectural Alignment:
    - Uses ServiceAccessor to access ChatService, ToolService, etc.
    - Does NOT bypass to orchestrator directly
    - Enforces proper service boundaries
    - SessionConfig for CLI/runtime overrides (not settings mutation)

Usage in CLI (victor/ui/commands/chat.py):
    from victor.framework.client import VictorClient
    from victor.framework.session_config import SessionConfig

    config = SessionConfig.from_cli_flags(tool_budget=250, enable_smart_routing=True)
    client = VictorClient(config)
    result = await client.chat("Hello")
    # OR streaming:
    async for event in client.stream("Hello"):
        print(event)

Architecture:
    CLI/Web  →  VictorClient  →  Services (Chat, Tool, Session, etc.)  →  Providers
                         ↓
               ExecutionContext (with ServiceAccessor)
"""

from __future__ import annotations

import asyncio
import logging
import time
from contextlib import AbstractContextManager, aclosing
from dataclasses import dataclass, field, replace
from typing import Any, AsyncIterator, Dict, List, Optional, TYPE_CHECKING

from victor.core.async_utils import aclosing_if_supported
from victor.framework.message_execution import (
    execute_message,
    iter_runtime_stream_events,
    stream_message_events,
)
from victor.framework.task import TaskResult

if TYPE_CHECKING:
    from victor.agent.conversation.store import ConversationStore
    from victor.framework.approval_pause import ApprovalDecision
    from victor.framework.session_config import SessionConfig
    from victor.framework.agent import Agent
    from victor.framework.agent_components import AgentSession
    from victor.runtime.context import RuntimeExecutionContext
    from victor.runtime.context import ResolvedRuntimeServices
    from victor.core.container import ServiceContainer

logger = logging.getLogger(__name__)

# Max seconds close() waits for in-flight chat and stream calls to drain before forcing
# shutdown. Module-level so tests can shorten it.
_CLOSE_DRAIN_TIMEOUT_SECONDS = 10.0


class _ClientContainerClaim:
    """Marker for the single client that owns this mutable runtime container."""


@dataclass
class _Initialization:
    task: asyncio.Task[Agent] = field(init=False)
    waiters: int = 0
    stopping: bool = False
    cleaning_up: bool = False

    async def cancel_and_drain(self) -> None:
        if not self.task.done():
            if not self.stopping:
                self.stopping = True
                if not self.cleaning_up:
                    self.task.cancel()
            # Unlike awaiting the task itself, a cancelled waiter cannot interrupt its cleanup.
            await asyncio.wait((self.task,))


def _claim_container(container: Optional["ServiceContainer"]) -> None:
    from victor.core.container import ServiceAlreadyRegisteredError, ServiceContainer

    if isinstance(container, ServiceContainer):
        try:
            container.register_instance(_ClientContainerClaim, _ClientContainerClaim())
        except ServiceAlreadyRegisteredError:
            raise ValueError("Service container is already owned by another VictorClient") from None


class _StreamEvent:
    """Concrete StreamEventProtocol implementation."""

    def __init__(
        self,
        event_type: Any,
        *,
        content: Optional[str] = None,
        tool_name: Optional[str] = None,
        arguments: Optional[Dict[str, Any]] = None,
        result: Optional[Any] = None,
        success: bool = True,
        metadata: Optional[Dict[str, Any]] = None,
        member_id: Optional[str] = None,
    ) -> None:
        self._type = event_type
        self._content = content
        self._tool_name = tool_name
        self._arguments = arguments or {}
        self._result = result
        self._success = success
        self._metadata = metadata or {}
        self._member_id = member_id

    @property
    def event_type(self) -> str:
        return getattr(self._type, "value", str(self._type))

    @property
    def type(self) -> Any:
        return self._type

    @property
    def content(self) -> Optional[str]:
        return self._content

    @property
    def tool_name(self) -> Optional[str]:
        return self._tool_name

    @property
    def arguments(self) -> Dict[str, Any]:
        return self._arguments

    @property
    def result(self) -> Any:
        return self._result

    @property
    def success(self) -> bool:
        return self._success

    @property
    def metadata(self) -> Dict[str, Any]:
        return self._metadata

    @property
    def member_id(self) -> Optional[str]:
        """Team member id for member lifecycle events (ADR-023); None otherwise."""
        return self._member_id


@dataclass
class _RenderChunk:
    """Chunk adapter consumed by existing CLI renderer helpers."""

    content: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)


def _session_metadata(config: "SessionConfig") -> Dict[str, Any]:
    """Build stable metadata for a client-managed chat session."""
    return {
        "tool_budget": config.tool_budget,
        "smart_routing": config.smart_routing.enabled,
    }


def _enrich_task_result(result: TaskResult, config: "SessionConfig") -> TaskResult:
    """Attach client session metadata without changing the canonical result type."""
    return replace(
        result,
        metadata={
            **(result.metadata or {}),
            "tool_budget": config.tool_budget,
            "smart_routing": config.smart_routing.enabled,
        },
    )


def _to_stream_event(event: Any) -> _StreamEvent:
    """Convert a framework event into the client stream-event surface."""
    from victor.framework.events import EventType

    if event.type == EventType.CONTENT:
        return _StreamEvent(
            EventType.CONTENT,
            content=event.content,
            metadata=getattr(event, "metadata", {}),
        )
    if event.type in (EventType.REPLY_START, EventType.REPLY_END):
        return _StreamEvent(event.type, content=event.content, metadata=event.metadata)
    if event.type == EventType.THINKING:
        return _StreamEvent(
            EventType.THINKING,
            content=event.content,
            metadata=getattr(event, "metadata", {}),
        )
    if event.type == EventType.TOOL_CALL:
        return _StreamEvent(
            EventType.TOOL_CALL,
            tool_name=getattr(event, "tool_name", None),
            content=str(getattr(event, "arguments", "")),
            arguments=getattr(event, "arguments", {}),
            metadata={
                **getattr(event, "metadata", {}),
                "arguments": getattr(event, "arguments", {}),
            },
        )
    if event.type == EventType.TOOL_RESULT:
        event_metadata = getattr(event, "metadata", {}) or {}
        # The producer nests the rich payload under ``metadata["tool_result"]``
        # (name, success, elapsed, arguments, error, follow_up_suggestions,
        # was_pruned, result, original_result). Flatten it to the top level so every
        # consumer — the Rich renderer and the Chainlit event mapping — reads one
        # predictable, flat shape instead of digging through nested dicts.
        nested = event_metadata.get("tool_result")
        result_payload: Dict[str, Any] = {**event_metadata}
        if isinstance(nested, dict):
            result_payload.update(nested)
        result_payload.setdefault("result", getattr(event, "result", None))
        result_payload["success"] = result_payload.get("success", getattr(event, "success", True))
        result_payload.setdefault("arguments", getattr(event, "arguments", {}) or {})
        return _StreamEvent(
            EventType.TOOL_RESULT,
            tool_name=getattr(event, "tool_name", None),
            content=getattr(event, "result", None) or getattr(event, "content", None),
            arguments=result_payload.get("arguments", {}),
            result=result_payload,
            success=bool(result_payload.get("success", True)),
            metadata=result_payload,
        )
    if event.type == EventType.ERROR:
        error_text = getattr(event, "content", None) or getattr(event, "error", None) or str(event)
        return _StreamEvent(
            EventType.ERROR,
            content=str(error_text),
            success=False,
            metadata={
                **getattr(event, "metadata", {}),
                "error": str(error_text),
                "recoverable": getattr(event, "recoverable", None),
            },
        )
    if event.type == EventType.STREAM_END:
        metadata = dict(event.metadata)
        if event.error:
            metadata["error"] = event.error
        return _StreamEvent(
            EventType.STREAM_END,
            success=event.success,
            metadata=metadata,
        )
    if event.type == EventType.AWAITING_APPROVAL:
        # FEP-0029: the streamed turn durably paused on a policy ASK — surface the resume token +
        # pending approval so a streaming caller (TUI/SSE) can render a paused lane and resume.
        event_metadata = getattr(event, "metadata", {}) or {}
        return _StreamEvent(
            EventType.AWAITING_APPROVAL,
            success=False,
            metadata=dict(event_metadata),
        )
    if event.type == EventType.CUSTOM:
        event_metadata = getattr(event, "metadata", {}) or {}
        custom_type = str(event_metadata.get("custom_type", ""))
        if custom_type.startswith("member_"):
            # Team member lifecycle event (ADR-023): carry the member id + custom_type
            # so the mapping/wire layers can render per-member lanes.
            return _StreamEvent(
                EventType.CUSTOM,
                content=getattr(event, "content", None),
                success=getattr(event, "success", True),
                metadata=dict(event_metadata),
                member_id=getattr(event, "member_id", None),
            )
    if event.type in (EventType.PROGRESS, EventType.MILESTONE):
        # Progress surfaces (UX-02): the milestone factory puts its text on
        # ``event.milestone`` (content stays empty) and progress carries a
        # 0..1 float — without this branch both fell to the raw_event fallback
        # and every UI saw an empty status line.
        event_metadata = dict(getattr(event, "metadata", {}) or {})
        text = str(getattr(event, "milestone", "") or "")
        if not text and event.type == EventType.PROGRESS:
            fraction = getattr(event, "progress", None)
            text = f"{int(fraction * 100)}% complete" if isinstance(fraction, (int, float)) else ""
        status = event_metadata.get("status") or event_metadata.get("message")
        # The thinking producer puts the SAME string on both the milestone text
        # and metadata["status"]; compose only when they differ (no "x · x").
        if status and str(status) != text:
            text = f"{text} · {status}" if text else str(status)
        return _StreamEvent(
            event.type,
            content=text,
            metadata=event_metadata,
        )
    return _StreamEvent(
        event.type,
        content=getattr(event, "content", None),
        metadata={"raw_event": event},
    )


class VictorClient:
    """Unified client facade — the ONLY interface the UI layer uses.

    This class makes the CLI a first-class client of the framework by:
    1. Accepting SessionConfig for CLI/runtime overrides (not settings mutation)
    2. Creating Agent via Agent.create() with session_config
    3. Accessing services through ServiceAccessor (not orchestrator bypass)
    4. Providing chat(), stream(), create_session(), run_workflow()

    Architectural Guarantees:
        - NEVER accesses orchestrator directly
        - ALWAYS uses services (ChatService, ToolService, etc.)
        - ENFORCES proper service boundaries

    Example:
        from victor.framework.client import VictorClient
        from victor.framework.session_config import SessionConfig

        config = SessionConfig.from_cli_flags(tool_budget=250)
        async with VictorClient(config) as client:
            result = await client.chat("Write a hello world")
            print(result.content)
    """

    def __init__(
        self,
        config: "SessionConfig",
        *,
        container: Optional["ServiceContainer"] = None,
    ) -> None:
        """Initialize client with session config and optional DI container.

        Args:
            config: SessionConfig with CLI/runtime overrides (immutable)
            container: Optional pre-built DI container transferred to this client. It must
                       not be shared, since the client binds services to its agent and
                       disposes the container on close. Otherwise one is created lazily.
        """
        from victor.core.mode_controller import AgentMode, AgentModeController

        self._config = config
        mode = getattr(config, "mode", None)
        self._session_mode = AgentModeController(AgentMode(mode)) if isinstance(mode, str) else None
        _claim_container(container)
        self._container = container
        self._agent: Optional["Agent"] = None
        self._context: Optional["RuntimeExecutionContext"] = None
        self._initialized = False
        self._initialization: _Initialization | None = None
        self._close_lock = asyncio.Lock()
        # Close-guard: keep close() from tearing down the agent/provider while a
        # stream() is still iterating. Without this, a UI on_chat_end firing on a
        # WebSocket disconnect mid-run closes the provider's httpx client and the
        # in-flight stream fails with "Cannot send a request, as the client has been
        # closed." close() drains active streams (bounded) before shutting down.
        self._active_streams = 0
        self._active_chats = 0
        self._closing = False
        # Install this approval handler into the owned container before Agent.create()
        # builds the policy middleware; never register approvals into a global container.
        self._approval_handler: Optional[Any] = None

    # ─────────────────────────────────────────────────────────────────────────
    # Lifecycle
    # ─────────────────────────────────────────────────────────────────────────

    def _mode_scope(self) -> AbstractContextManager[None]:
        from victor.core.mode_controller import execution_mode_scope

        return execution_mode_scope(self._session_mode)

    def switch_mode(self, mode: str) -> None:
        """Update only this client's controller, including existing agent sessions."""
        from victor.core.mode_controller import AgentMode, AgentModeController

        selected = AgentMode(mode)
        if self._session_mode is None:
            self._session_mode = AgentModeController(selected)
            if self._agent is not None:
                self._agent.mode_controller = self._session_mode
        else:
            self._session_mode.switch_mode(selected)

    async def _ensure_initialized(self) -> "Agent":
        """Share the cold attempt without making any one waiter own its cancellation."""
        while True:
            if self._closing:
                raise RuntimeError("VictorClient is closing; cannot initialize")
            if self._agent is not None:
                return self._agent
            flight = self._initialization
            if flight is None:
                flight = _Initialization()
                flight.task = asyncio.create_task(self._build_agent(flight))
                self._initialization = flight
                flight.task.add_done_callback(self._initialization_finished)
            if not flight.stopping:
                break
            # A previous cohort abandoned startup. Drain before admitting a new attempt.
            await asyncio.wait((flight.task,))
            self._initialization_finished(flight.task)

        flight.waiters += 1
        try:
            agent = await asyncio.shield(flight.task)
            if self._closing:
                raise RuntimeError("VictorClient is closing; cannot initialize")
            return agent
        finally:
            flight.waiters -= 1
            if not flight.waiters:
                await flight.cancel_and_drain()

    def _initialization_finished(self, task: asyncio.Task[Agent]) -> None:
        if self._initialization is not None and self._initialization.task is task:
            self._initialization = None
        if not task.cancelled():
            task.exception()  # Retrieve failures even if all waiters have left.

    async def _build_agent(self, flight: _Initialization) -> "Agent":
        from victor.framework.agent import Agent
        from victor.config.settings import load_settings

        settings = load_settings(fresh=True)
        self._config.apply_to_settings(settings)
        if self._container is None:
            self._container = self._bootstrap_container(settings)
            _claim_container(self._container)

        # Register approval in the same owned container used to build agent middleware.
        if self._approval_handler is not None:
            try:
                from victor.framework.policies import register_policy_approval_handler

                register_policy_approval_handler(self._approval_handler, container=self._container)
            except Exception:  # approval is best-effort; chat still works without it
                logger.debug("approval handler registration skipped", exc_info=True)

        provider_override = getattr(self._config, "provider_override", None)
        provider_name = None
        model_name = None

        if provider_override is not None:
            provider_name = provider_override.provider
            model_name = provider_override.model

        if self._config.agent_profile is None:
            provider_settings = getattr(settings, "provider", None)
            if provider_name is None:
                provider_name = getattr(provider_settings, "default_provider", None)
            if model_name is None:
                model_name = getattr(provider_settings, "default_model", None)

        agent = await Agent.create(
            profile=self._config.agent_profile,
            provider=provider_name,
            model=model_name,
            session_config=self._config,
            _container=self._container,
        )
        try:
            if self._session_mode is not None:
                agent.mode_controller = self._session_mode
            context = getattr(agent, "execution_context", None)
            if context is None and hasattr(agent, "get_orchestrator"):
                from victor.runtime.context import resolve_execution_context

                context = resolve_execution_context(agent.get_orchestrator())
            if self._closing:
                raise RuntimeError("VictorClient is closing; cannot initialize")
            if flight.stopping:
                raise asyncio.CancelledError
        except (Exception, asyncio.CancelledError):
            flight.cleaning_up = True
            try:
                await agent.close()
            except Exception:
                logger.debug("Could not close unready agent", exc_info=True)
            raise
        self._context = context
        self._agent = agent
        self._initialized = True

        logger.info(
            "VictorClient initialized (SessionConfig applied: agent_profile=%s, tool_budget=%s, smart_routing=%s)",
            self._config.agent_profile,
            self._config.tool_budget,
            self._config.smart_routing.enabled,
        )
        return agent

    async def initialize(self) -> "Agent":
        """Public initialization hook for UI surfaces."""
        with self._mode_scope():
            return await self._ensure_initialized()

    def set_approval_handler(self, handler: Any) -> None:
        """Register a policy ASK approval handler for this session.

        The handler (an async elicitation callable, e.g. a Chainlit Approve/Reject prompt)
        is stored on the client and registered into the session's DI container during
        initialization — after the container is bootstrapped and before the agent builds
        its policy middleware — so ASK-gated tools resolve interactively instead of falling
        back to ``ask_fallback``. Must be called before the first ``chat()``/``stream()``.

        Idempotent: the latest handler set before initialization wins. Safe to call on
        every UI ``on_chat_start`` (including reconnects), since registration is deferred
        to ``_ensure_initialized``.
        """
        self._approval_handler = handler
        # If the agent is already initialized (handler set late), register immediately into
        # the live container so it still takes effect for subsequent turns.
        if self._initialized and self._container is not None and handler is not None:
            try:
                from victor.framework.policies import register_policy_approval_handler

                register_policy_approval_handler(handler, container=self._container)
            except Exception:
                logger.debug("late approval handler registration skipped", exc_info=True)

    @property
    def provider_name(self) -> Optional[str]:
        """Active provider name for the current session (e.g. 'zai', 'ollama')."""
        agent = self._agent
        if agent is None:
            return None
        orchestrator = getattr(agent, "_orchestrator", None)
        return getattr(orchestrator, "provider_name", None) or getattr(
            getattr(orchestrator, "provider", None), "name", None
        )

    @property
    def model(self) -> Optional[str]:
        """Active model name for the current session (e.g. 'glm-5.1')."""
        agent = self._agent
        if agent is None:
            return None
        orchestrator = getattr(agent, "_orchestrator", None)
        return getattr(orchestrator, "model", None)

    @property
    def provider_base_url(self) -> Optional[str]:
        """Active provider base_url (non-empty when a non-default endpoint is used)."""
        agent = self._agent
        if agent is None:
            return None
        orchestrator = getattr(agent, "_orchestrator", None)
        provider = getattr(orchestrator, "provider", None)
        return getattr(provider, "base_url", None)

    def context_window(self) -> Optional[int]:
        """Context window size (in tokens) for the active model, when available.

        Returns ``None`` when no agent is initialized, the provider does not expose
        ``context_window()``, or the active model is unknown.
        """
        agent = self._agent
        if agent is None:
            return None
        orchestrator = getattr(agent, "_orchestrator", None)
        provider = getattr(orchestrator, "provider", None)
        model = self.model
        if provider is None or not model:
            return None
        context_window_fn = getattr(provider, "context_window", None)
        if not callable(context_window_fn):
            return None
        try:
            window = int(context_window_fn(model))
            return window if window > 0 else None
        except Exception:
            logger.debug("context_window() lookup failed", exc_info=True)
            return None

    async def start_embedding_preload(self) -> None:
        """Warm embedding-dependent runtime state when supported."""
        agent = await self._ensure_initialized()
        if hasattr(agent, "start_embedding_preload"):
            agent.start_embedding_preload()

    async def get_session_metrics(self) -> Dict[str, Any]:
        """Return session-level runtime metrics when available."""
        agent = await self._ensure_initialized()
        metrics: Dict[str, Any] = {}
        if hasattr(agent, "get_session_metrics"):
            runtime_metrics = agent.get_session_metrics()
            if isinstance(runtime_metrics, dict):
                metrics = dict(runtime_metrics)
        # Current context is distinct from cumulative billing/turn usage. Keep
        # runtime access here so UI clients consume the framework telemetry port.
        orchestrator = getattr(agent, "_orchestrator", None)
        context_getter = getattr(orchestrator, "get_context_metrics", None)
        if callable(context_getter):
            try:
                tokens = context_getter().estimated_tokens
                if isinstance(tokens, int) and tokens >= 0:
                    metrics["context_tokens"] = tokens
            except Exception:
                logger.debug("context metrics lookup failed", exc_info=True)
        return metrics

    def get_last_turn_cost(self) -> Dict[str, Any]:
        """Return the most recent per-turn cost/latency record (the C0 TaskExecutionReport).

        Surfaces the canonical per-turn record — tokens, cost, duration, request count, cache
        hit rate — so UI surfaces can render a cost/latency footer without reaching into the
        orchestrator directly (UI-layer mandate). Returns ``{}`` when no turn has completed or
        the record is unavailable.
        """
        agent = self._agent
        if agent is None:
            return {}
        orchestrator = getattr(agent, "_orchestrator", None)
        getter = getattr(orchestrator, "get_last_task_report", None)
        if callable(getter):
            try:
                report = getter()
                if isinstance(report, dict):
                    return report
            except Exception:
                logger.debug("get_last_turn_cost failed", exc_info=True)
        return {}

    def _bootstrap_container(self, settings: Any) -> "ServiceContainer":
        """Compose this client's services without replacing another runtime's container."""
        from victor.core.bootstrap import bootstrap_container

        return bootstrap_container(settings=settings, publish_global=False)

    # ─────────────────────────────────────────────────────────────────────────
    # Public API — the UI layer uses ONLY these methods
    # ─────────────────────────────────────────────────────────────────────────

    async def chat(
        self,
        message: str,
        *,
        stream: bool = False,
    ) -> TaskResult:
        """Send a single message and get a response.

        Uses the shared framework message-execution surface so UI callers get
        the same service-first runtime resolution and output normalization as Agent.

        Args:
            message: User's message
            stream: If True, use streaming internally but return final result

        Returns:
            TaskResult with response content, tool calls, and metadata
        """
        self._active_chats += 1
        try:
            with self._mode_scope():
                return await self._chat_in_mode(message, stream)
        finally:
            self._active_chats -= 1

    async def _chat_in_mode(self, message: str, stream: bool) -> TaskResult:
        agent = await self._ensure_initialized()

        if hasattr(agent, "get_orchestrator"):
            result = await execute_message(
                orchestrator=agent.get_orchestrator(),
                execution_context=self._context,
                user_message=message,
                stream=stream,
                forward_stream_option=True,
                use_planning=self._config.planning_enabled,
            )
        else:
            if self._config.planning_enabled is not None:
                raise RuntimeError("Legacy agent does not support explicit planning controls")
            result = await agent.run(message)

        return _enrich_task_result(result, self._config)

    async def stream(
        self,
        message: str,
        *,
        live_replies: bool = False,
    ) -> AsyncIterator[_StreamEvent]:
        """Send a message and yield streaming events.

        Uses the shared framework runtime-event iterator so chat services and
        Agent wrappers present the same event contract to UI callers. If exiting
        early, close the iterator (for example with ``contextlib.aclosing``) to
        await local cleanup. Closing does not undo writes already committed.

        Args:
            message: User's message
            live_replies: Show each reply while it is written (FEP-0053). Its text
                then arrives between ``reply_start`` and ``reply_end`` events, and the
                content of ``reply_end`` replaces what was shown. By default each
                reply arrives whole, so joining ``content`` events gives the answer

        Yields:
            StreamEvent instances (content, thinking, tool_call, etc.)
        """
        from victor.core.mode_controller import mode_scoped_events

        async with aclosing(
            mode_scoped_events(self._stream_in_mode(message, live_replies), self._session_mode)
        ) as events:
            async for event in events:
                yield event

    async def _stream_in_mode(
        self, message: str, live_replies: bool = False
    ) -> AsyncIterator[_StreamEvent]:
        if self._closing:
            raise RuntimeError("VictorClient is closing; cannot start a new stream")

        agent = await self._ensure_initialized()
        self._active_streams += 1
        try:
            if hasattr(agent, "get_orchestrator"):
                source = stream_message_events(
                    orchestrator=agent.get_orchestrator(),
                    execution_context=self._context,
                    user_message=message,
                    use_planning=self._config.planning_enabled,
                    live_replies=live_replies,
                )
            else:
                if self._config.planning_enabled is not None:
                    raise RuntimeError("Legacy agent does not support explicit planning controls")
                source = iter_runtime_stream_events(agent, message)
            async with aclosing_if_supported(source) as events:
                async for event in events:
                    yield _to_stream_event(event)
        finally:
            self._active_streams = max(0, self._active_streams - 1)

    async def stream_chat(
        self, message: str, *, live_replies: bool = False
    ) -> AsyncIterator[_RenderChunk]:
        """Yield renderer-compatible chunks for legacy UI streaming helpers."""
        from victor.framework.events import EventType

        async with aclosing(self.stream(message, live_replies=live_replies)) as events:
            async for event in events:
                metadata = dict(event.metadata or {})

                if event.event_type in ("reply_start", "reply_end"):
                    yield _RenderChunk(metadata=metadata)
                    continue

                if event.event_type == "thinking":
                    if event.content:
                        metadata["reasoning_content"] = event.content
                    yield _RenderChunk(metadata=metadata)
                    continue

                if event.event_type == "tool_call":
                    metadata["tool_start"] = {
                        "name": event.tool_name or "unknown",
                        "arguments": metadata.get("arguments", {}),
                    }
                    yield _RenderChunk(metadata=metadata)
                    continue

                if event.event_type == "tool_result":
                    result_payload = event.result if isinstance(event.result, dict) else metadata
                    tool_result: Dict[str, Any] = {
                        "name": event.tool_name or "unknown",
                        "result": event.content or result_payload.get("result", ""),
                        "success": result_payload.get("success", True),
                        "arguments": result_payload.get("arguments", {}),
                    }
                    # Preserve the telemetry the Rich renderer expects rather than
                    # cherry-picking 4 keys — see StreamRenderer.on_tool_result.
                    for key in (
                        "elapsed",
                        "error",
                        "follow_up_suggestions",
                        "was_pruned",
                        "original_result",
                    ):
                        if key in result_payload:
                            tool_result[key] = result_payload[key]
                    metadata["tool_result"] = tool_result
                    yield _RenderChunk(metadata=metadata)
                    continue

                if event.event_type == EventType.ERROR:
                    error_message = event.content or metadata.get(
                        "error", "Unknown streaming error"
                    )
                    metadata["error"] = error_message
                    yield _RenderChunk(content=f"Error: {error_message}\n", metadata=metadata)
                    continue

                yield _RenderChunk(content=event.content or "", metadata=metadata)

    async def create_session(
        self,
        initial_prompt: Optional[str] = None,
    ) -> "AgentSession":
        """Create an interactive multi-turn chat session.

        Delegates to the canonical framework ``AgentSession`` so chat/session
        behavior stays on one framework-owned path.

        Returns:
            AgentSession for multi-turn conversation
        """
        agent = await self._ensure_initialized()
        metadata = _session_metadata(self._config)

        create_session = getattr(agent, "create_session", None)
        if callable(create_session):
            session = create_session(
                initial_prompt,
                metadata=metadata,
                container=self._container,
            )
        else:
            from victor.framework.agent_components import AgentSession

            session = AgentSession(
                agent,
                initial_prompt,
                metadata=metadata,
                container=self._container,
            )

        await session.initialize()
        return session

    async def run_workflow(
        self,
        workflow_name: str,
        inputs: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Run a named workflow via the Agent's workflow API.

        Args:
            workflow_name: Registered workflow name
            inputs: Workflow input parameters

        Returns:
            Workflow execution result
        """
        with self._mode_scope():
            agent = await self._ensure_initialized()
            return await agent.run_workflow(workflow_name, inputs=inputs or {})

    def get_available_workflows(self) -> List[str]:
        """List available workflow names."""
        if self._agent:
            return self._agent.get_available_workflows()
        return []

    def get_available_verticals(self) -> List[str]:
        """List available vertical names."""
        try:
            from victor.core.verticals import list_verticals

            return list_verticals()
        except Exception:
            return []

    def get_available_providers(self) -> List[str]:
        """List available provider names (static surface of bundled adapters)."""
        # The historical dynamic lookup imported `list_available_providers`
        # from victor.providers — a symbol defined nowhere in the codebase,
        # so this path ALWAYS fell to the static list. Dead import removed
        # (self-analysis round 1); the fallback is the real behavior.
        return ["anthropic", "openai", "ollama", "google"]

    # ─────────────────────────────────────────────────────────────────────────
    # Conversation Management
    # ─────────────────────────────────────────────────────────────────────────

    def _resolve_runtime_services(self) -> "ResolvedRuntimeServices":
        """Resolve the canonical runtime service bundle for client helpers."""
        from victor.runtime.context import (
            ResolvedRuntimeServices,
            resolve_runtime_services,
        )

        if self._context is None:
            return ResolvedRuntimeServices()

        runtime_owner = None
        if self._agent is not None and hasattr(self._agent, "get_orchestrator"):
            runtime_owner = self._agent.get_orchestrator()

        return resolve_runtime_services(runtime_owner, self._context)

    async def reset_conversation(self) -> None:
        """Reset conversation history and state.

        Uses ChatService to clear conversation context while preserving
        system prompts and session configuration.

        Raises:
            RuntimeError: If the client is not initialized or a turn is active.
                Finish or close that turn before resetting. Rejection preserves
                live messages and task-report state.
        """
        if not self._initialized or not self._context:
            raise RuntimeError("VictorClient not initialized. Call initialize() first.")

        services = self._resolve_runtime_services()
        if services.chat is not None:
            services.chat.reset_conversation()
        else:
            logger.warning("ChatService not available for conversation reset")

    async def get_messages(
        self,
        limit: Optional[int] = None,
        role: Optional[str] = None,
    ) -> List[Any]:
        """Get conversation messages.

        Args:
            limit: Maximum number of recent messages, in conversation order
            role: Optional filter by message role (e.g., "user", "assistant")

        Returns:
            List of message objects (type depends on Message implementation)

        Raises:
            RuntimeError: If client is not initialized
        """
        if not self._initialized or not self._context:
            raise RuntimeError("VictorClient not initialized. Call initialize() first.")

        services = self._resolve_runtime_services()
        if services.context is not None:
            return services.context.get_messages(limit=limit, role=role)
        else:
            logger.warning("ContextService not available for get_messages")
            return []

    def _stored_conversations(self) -> "ConversationStore":
        """Use the same authoritative store for picker and resume."""
        from victor.agent.conversation.store import ConversationStore

        orchestrator = getattr(self._agent, "_orchestrator", None)
        store = getattr(orchestrator, "memory_manager", None)
        return store if store is not None else ConversationStore()

    def list_recent_sessions(self, limit: int = 10) -> List[Dict[str, Any]]:
        """List recent stored sessions for a resume picker (cross-visit).

        Reads the canonical ConversationStore directly — a read-only lookup
        that does not require an initialized agent, so a surface can render
        the picker before a client is bound to a session.

        Args:
            limit: Maximum number of sessions to return (most recent first).

        Returns:
            Session summary dicts (session_id, title, message_count,
            last_activity, …); empty on any lookup failure.
        """
        try:
            return [
                {
                    "session_id": session.session_id,
                    "title": session.title or "Untitled Session",
                    "provider": session.provider or "unknown",
                    "model": session.model or "unknown",
                    "profile": session.profile or "default",
                    "created_at": session.created_at,
                    "updated_at": session.last_activity,
                    "last_activity": session.last_activity,
                    "message_count": session.message_count,
                    "preview_count": session.preview_count,
                    "tags": list(session.tags),
                }
                for session in self._stored_conversations().list_session_summaries(limit=limit)
            ]
        except Exception as exc:  # a picker must never take the surface down
            logger.warning("list_recent_sessions failed: %s", exc)
            return []

    async def resume_session(self, session_id: str) -> Optional[Dict[str, Any]]:
        """Resume a stored session so the agent recalls its prior turns.

        Hydrates the live conversation from the ConversationStore via
        the shared hydration helper (which repopulates both message stores),
        then stamps the resumed ``session_id`` (and conversation state, when
        present) onto the orchestrator so continuation writes append to the
        same session.

        Args:
            session_id: The stored session to resume.

        Returns:
            The session metadata (title, message_count, …) on success, or
            ``None`` when the session is not found.

        Raises:
            RuntimeError: If the client is not initialized or a turn is active.
                Finish or close the active turn before resuming, including when
                reloading the same session. No live messages are changed on rejection.
        """
        if not self._initialized or not self._context:
            raise RuntimeError("VictorClient not initialized. Call initialize() first.")

        from victor.agent.conversation.session_resume import hydrate_session

        agent = self._agent
        orchestrator = getattr(agent, "_orchestrator", None) if agent is not None else None
        store = self._stored_conversations()
        session_data = store.load_session(session_id)
        if not session_data:
            return None

        # Hydrate both live message stores: the ContextService buffer (via the
        # resolved service) and the ConversationController the streaming turn
        # loop reads (reached through the orchestrator, as active_session_id is
        # below). Both are the live DI-container instances the turn path uses.
        if orchestrator is not None:
            orchestrator._runtime_identity.validate_session_transition(session_id)
        context_service = self._resolve_runtime_services().context
        controller = getattr(orchestrator, "_conversation_controller", None)
        metadata = hydrate_session(
            context_service, controller, session_data, orchestrator=orchestrator
        )

        # Stamp the resumed id/state on the orchestrator so continuation turns
        # append to the same session rather than minting a fresh one.
        if orchestrator is not None:
            orchestrator._get_session_runtime().bind_restored_session(store, session_id)
            state_dict = session_data.get("conversation_state")
            if state_dict:
                try:
                    from victor.agent.conversation.state_machine import ConversationStateMachine

                    orchestrator.conversation_state = ConversationStateMachine.from_dict(state_dict)
                except Exception as exc:
                    logger.debug("Could not restore conversation state: %s", exc)
        return metadata

    async def resume(
        self, run_id: str, decision: "ApprovalDecision", *, durable_actions: bool = False
    ) -> "TaskResult":
        """Resume a durably-paused turn with a human approval decision (FEP-0029).

        When a turn paused on a policy ASK (``chat``/``stream`` returned a ``TaskResult`` with
        ``status="awaiting_approval"`` + a ``run_id``), this replays the **exact** persisted gated
        tool call — it does not re-sample the model — and continues the turn:

        - ``decision.approved`` → executes the exact bound call through current policy and
          final dispatch checks, records its result, and continues the model turn.
        - not approved → skips the call with a tool-error result and continues.

        Single-use: a second ``resume`` on the same ``run_id`` raises. Returns the continued turn's
        :class:`TaskResult`.

        Args:
            run_id: The resume token from the paused ``TaskResult``.
            decision: The human's :class:`ApprovalDecision`.
            durable_actions: Opt in to persistent final-dispatch intent and invocation
                observations. Does not enable replay or verify backend business outcomes.

        Raises:
            RuntimeError: If the client is not initialized.
            ValueError: If ``run_id`` is unknown or already resumed.
        """
        if not self._initialized or not self._context:
            raise RuntimeError("VictorClient not initialized. Call initialize() first.")

        from victor.agent.durable_resume import resume_paused_run
        from victor.agent.paused_run_store import (
            claim_for_resume,
            get_paused_run_store,
        )

        if type(getattr(decision, "approved", None)) is not bool:
            raise ValueError("Approval decision must be a boolean")
        if type(durable_actions) is not bool:
            raise ValueError("durable_actions must be a boolean")
        store = get_paused_run_store()
        if durable_actions and getattr(store, "durable_actions", False) is not True:
            raise ValueError("Durable actions require persistent storage")
        # Capture one store and await its existing single-use admission. Persistent
        # SQLite lock waits must not freeze other sessions on this event loop.
        paused = await claim_for_resume(store, run_id)

        if paused.session_id:
            if await self.resume_session(paused.session_id) is None:
                raise ValueError("Paused session could not be restored; no action dispatched")

        agent = self._agent
        orchestrator = getattr(agent, "_orchestrator", None) if agent is not None else None
        if orchestrator is None:
            raise RuntimeError("No orchestrator available to resume the paused run")

        with self._mode_scope():
            outcome = await resume_paused_run(
                orchestrator,
                paused,
                decision,
                **({"action_store": store} if durable_actions else {}),
            )
        metadata = {
            "resumed_run_id": run_id,
            "approved": outcome.approved,
            "gated_tool": outcome.gated_tool,
            "continuation_turns": outcome.continuation_turns,
        }
        # FEP-0029 chained pause: a new ASK fired during the continuation → the run parked again.
        # Surface it exactly like a first pause (status + fresh run_id) so callers resume once more.
        if outcome.awaiting_run_id:
            return TaskResult(
                content=outcome.final_content,
                tool_calls=outcome.tool_calls,
                success=False,
                status="awaiting_approval",
                run_id=outcome.awaiting_run_id,
                approval_request=outcome.awaiting_approval_request,
                metadata=metadata,
            )
        return TaskResult(
            content=outcome.final_content,
            tool_calls=outcome.tool_calls,
            success=True,
            status="ok",
            metadata=metadata,
        )

    async def reconcile_action(self, run_id: str, *, timeout_seconds: float = 10) -> Dict[str, Any]:
        """Verify backend receipt evidence without replaying or continuing a tool.

        Requires an opted-in action and its original trusted tool capability.
        Unsupported or unknown outcomes never authorize execution. This embedded
        API uses configured runtime authority; it is not a hosted auth boundary.
        """
        if not self._initialized or not self._context:
            raise RuntimeError("VictorClient not initialized. Call initialize() first.")
        from victor.agent.action_observation import reconcile_action_receipt
        from victor.agent.paused_run_store import get_paused_run_store

        with self._mode_scope():
            return await reconcile_action_receipt(
                get_paused_run_store(),
                run_id,
                getattr(self._agent, "_orchestrator", None),
                timeout_seconds=timeout_seconds,
            )

    def get_action_status(self, run_id: str) -> Dict[str, Any]:
        """Read action observations for a paused run in the restored original session.

        Absence is not proof of nonexecution. Returned observations are not backend
        receipts, and this read never reopens an approval or dispatches a tool.
        """
        if not self._initialized or not self._context:
            raise RuntimeError("VictorClient not initialized. Call initialize() first.")
        from victor.agent.paused_run_store import get_paused_run_store

        run = get_paused_run_store().get(run_id)
        if run is None:
            raise ValueError("Unknown paused run")
        orchestrator = getattr(self._agent, "_orchestrator", None)
        if run.action is not None and (
            type(run.action.get("version")) is not int
            or run.action.get("version") != 1
            or "recovery" in run.action
            or run.action.get("backend_receipt") is not None
        ):
            from victor.agent.action_observation import require_receipt_access

            require_receipt_access(run, orchestrator)
        if not run.session_id or getattr(orchestrator, "active_session_id", None) != run.session_id:
            raise ValueError("Action status requires the restored original session")
        return {
            "version": 1,
            "run_id": run_id,
            "approval_status": run.status,
            "action": run.action,
        }

    # ─────────────────────────────────────────────────────────────────────────
    # Lifecycle Management
    # ─────────────────────────────────────────────────────────────────────────

    async def close(self) -> None:
        """Clean up agent and container resources.

        Waits (bounded) for in-flight ``chat()`` and ``stream()`` to finish before
        tearing down the agent/provider, then forces teardown if the deadline expires.
        """
        self._closing = True
        async with self._close_lock:
            await self._close_owned_runtime()

    async def _close_owned_runtime(self) -> None:
        initializing = self._initialization
        if initializing is not None:
            await initializing.cancel_and_drain()

        if self._active_chats or self._active_streams:
            deadline = time.monotonic() + _CLOSE_DRAIN_TIMEOUT_SECONDS
            while (self._active_chats or self._active_streams) and time.monotonic() < deadline:
                await asyncio.sleep(0.1)
            if self._active_chats or self._active_streams:
                logger.warning(
                    "VictorClient.close(): %d chat/stream call(s) still active after drain timeout; "
                    "proceeding with shutdown",
                    self._active_chats + self._active_streams,
                )

        if self._agent is not None:
            await self._agent.close()
            self._agent = None

        if self._container is not None:
            try:
                await self._container.adispose()
            except Exception as e:
                logger.debug(f"Container dispose error: {e}")
            self._container = None

        self._context = None
        self._initialized = False

    async def __aenter__(self) -> "VictorClient":
        return self

    async def __aexit__(self, *args: Any) -> None:
        await self.close()

    def __repr__(self) -> str:
        status = "initialized" if self._initialized else "pending"
        return (
            f"VictorClient(tool_budget={self._config.tool_budget}, "
            f"smart_routing={self._config.smart_routing.enabled}, status={status})"
        )


__all__ = [
    "VictorClient",
    "_StreamEvent",
]
