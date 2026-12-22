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

"""Canonical service-owned turn execution runtime implementation.

This module provides `TurnExecutor` as the active implementation for the
agentic loop runtime. The historical
`victor.agent.coordinators.turn_executor` module is now only a
compatibility import path that re-exports these definitions.

The TurnExecutor handles:
- Multi-turn agentic loop (model → tools → model → tools → ...)
- Iteration limit enforcement
- Tool call execution coordination
- Response completion handling
- Error recovery and retry logic

Architecture:
------------
The TurnExecutor depends on protocol-based abstractions rather than
concrete classes, enabling the Dependency Inversion Principle (DIP):

- ChatContextProtocol: For message/conversation access
- ToolContextProtocol: For tool execution
- ProviderContextProtocol: For LLM calls
- ExecutionProvider: For executing model turns

Phase 1: Extract TurnExecutor
"""

from __future__ import annotations

import asyncio
import hashlib
import inspect
import logging
from enum import Enum

import re
from typing import Any, Dict, List, Optional, Set, TYPE_CHECKING

from dataclasses import dataclass, field, replace

from victor.agent.conversation.types import MESSAGE_SOURCE_METADATA_KEY, MessageSource
from victor.agent.memory_injection import memory_delivered_messages
from victor.agent.provider_capabilities import provider_supports_reasoning_effort
from victor.agent.runtime.context import RuntimeContextResolver, require_runtime_context
from victor.agent.services import post_loop_recovery
from victor.agent.services.tool_progress import batch_all_rejected
from victor.agent.services.post_loop_recovery import RECOVERY_USAGE_KEY
from victor.providers.usage_accounting import accumulate_usage
from victor.agent.response_completer import ToolFailureContext
from victor.agent.services.context_service import compact_context_if_recommended
from victor.agent.services.chat_runtime_services import ChatGovernance, MessagePolicyGate
from victor.core.provider_messages import CompletionResponse
from victor.framework.agentic_loop_executor import AgenticLoopExecutor
from victor.runtime.context import resolve_execution_context

if TYPE_CHECKING:
    from victor.framework.agentic_loop import LoopResult

    from victor.agent.services.protocols.chat_runtime import (
        ChatContextProtocol,
        OrchestratorRuntimeProtocol,
        ParallelExplorationProtocol,
        ProviderContextProtocol,
        StatePassedExplorationProtocol,
        ToolContextProtocol,
    )


class TurnDisposition(str, Enum):
    """ACT control outcome; a completion candidate is never proof of success."""

    CONTINUE = "continue"
    RECOVERY_RETRY = "recovery_retry"
    COMPLETION_CANDIDATE = "completion_candidate"
    RECOVERY_EXHAUSTED = "recovery_exhausted"
    BUDGET_EXHAUSTED = "budget_exhausted"
    FORCED_STOP = "forced_stop"

    @property
    def stops_run(self) -> bool:
        return self not in (self.CONTINUE, self.RECOVERY_RETRY)

    @property
    def is_failure(self) -> bool:
        return self.stops_run and self is not self.COMPLETION_CANDIDATE


@dataclass
class TurnResult:
    """Result of a single execution turn (one LLM call + tool execution).

    This is the primitive unit returned by execute_turn().
    AgenticLoop uses this to make per-turn evaluation decisions.

    Attributes:
        response: Raw model response
        tool_results: Results from tool execution (empty if no tools called)
        follow_up_suggestions: Aggregated recovery suggestions from blocked/failed tools
        has_tool_calls: Whether the model requested tools
        tool_calls_count: Number of tool calls in this turn
        all_tools_blocked: Whether all tool calls were blocked by dedup
        is_qa_response: Whether this was a Q&A shortcut
        content: Response text content (convenience)
    """

    response: CompletionResponse
    tool_results: List[Dict[str, Any]] = field(default_factory=list)
    follow_up_suggestions: List[Dict[str, Any]] = field(default_factory=list)
    has_tool_calls: bool = False
    tool_calls_count: int = 0
    all_tools_blocked: bool = False
    is_qa_response: bool = False
    disposition: TurnDisposition = TurnDisposition.CONTINUE

    def __post_init__(self) -> None:
        if not isinstance(self.disposition, TurnDisposition):
            raise TypeError("TurnResult.disposition must be a TurnDisposition")

    @property
    def content(self) -> str:
        """Response text content."""
        return self.response.content or ""

    @property
    def has_content(self) -> bool:
        """Whether the response has text content."""
        return bool(self.response.content)

    @property
    def successful_tool_count(self) -> int:
        """Number of tools that succeeded."""
        return sum(1 for r in self.tool_results if r.get("success"))

    @property
    def failed_tool_count(self) -> int:
        """Number of tools that failed."""
        return sum(1 for r in self.tool_results if not r.get("success"))

    @property
    def tool_signatures(self) -> Set[str]:
        """Compute stable signatures for all tool calls in this turn."""
        signatures = set()
        if not self.response.tool_calls:
            return signatures

        for tc in self.response.tool_calls:
            name = tc.get("name", "unknown")
            args = tc.get("arguments", {})
            # Normalize args for stable hashing
            if isinstance(args, dict):
                # Sort keys and convert values to string
                sorted_args = sorted(args.items())
                args_str = str([(k, str(v)) for k, v in sorted_args])
            else:
                args_str = str(args)
            signatures.add(f"{name}:{args_str}")
        return signatures


from victor.agent.services.runtime_overrides import (
    OverrideRestorationError,
    apply_overrides,
    attribute_change,
    extend_budget_funding,
    restore_overrides,
)
from victor.core.tool_budget_ledger import resolved_budget_view

logger = logging.getLogger(__name__)

__all__ = ["TurnExecutor", "TurnResult", "TurnDisposition"]

# Module-level guard to prevent recursive subagent exploration
_EXPLORATION_IN_PROGRESS = False


class TurnExecutor:
    """Service-owned runtime helper for the agentic execution loop.

    This helper contains the core agentic loop logic used by the canonical
    service-first runtime path while remaining reusable from legacy shims.

    The agentic loop implements the following flow:
    1. Initialize tracking (tool budget, iteration budget)
    2. Get model response
    3. Execute any tool calls
    4. Continue until model provides final response (no tool calls)
    5. Ensure non-empty response on tool failures

    Args:
        chat_context: Protocol providing conversation/message access
        tool_context: Protocol providing tool selection/execution
        provider_context: Protocol providing LLM provider access
        execution_provider: Protocol for executing model turns
    """

    def __init__(
        self,
        chat_context: "ChatContextProtocol",
        tool_context: "ToolContextProtocol",
        provider_context: "ProviderContextProtocol",
        execution_provider: Any,  # ExecutionProvider protocol
        exploration_coordinator: Optional[Any] = None,
        message_policy_gate: Optional[MessagePolicyGate] = None,
        runtime_context: Optional[RuntimeContextResolver] = None,
    ) -> None:
        """Initialize the TurnExecutor.

        Args:
            chat_context: Chat context protocol implementation
            tool_context: Tool context protocol implementation
            provider_context: Provider context protocol implementation
            execution_provider: Execution provider protocol implementation
            exploration_coordinator: Optional shared exploration runtime or
                state-passed coordinator. When omitted, TurnExecutor prefers
                the shared exploration_state_passed surface from the
                orchestrator facade and falls back to the direct
                ExplorationCoordinator helper only when no orchestrator-backed
                state-passed surface is available.
            message_policy_gate: Optional governance
                :class:`~victor.agent.policies.gate.MessagePolicyGate` that
                gates the REQUEST (user message pre-LLM) and RESPONSE (assistant
                output) phases. None disables message-phase governance (default).
            runtime_context: Shared identity resolver, required when lifecycle
                compaction is enabled. Resolved at the operation boundary.
        """
        self._chat_context = chat_context
        self._tool_context = tool_context
        self._provider_context = provider_context
        self._execution_provider = execution_provider
        self._exploration_coordinator = exploration_coordinator
        self._runtime_context = runtime_context
        self._governance = ChatGovernance(gate=message_policy_gate)
        self._exploration_done = False  # Instance-level: fires once per conversation
        self._last_tool_follow_up_guidance_signature: Optional[tuple[str, ...]] = None

    def _resolve_orchestrator(self) -> "Optional[OrchestratorRuntimeProtocol]":
        """Return the explicit orchestrator owner for this runtime, if any."""
        orchestrator = getattr(self, "_orchestrator", None)
        if orchestrator is not None:
            return orchestrator
        return getattr(self._chat_context, "_orchestrator", None)

    @staticmethod
    def _is_state_passed_explorer(explorer: Any) -> bool:
        """Return whether an exploration dependency exposes the state-passed surface."""
        return callable(getattr(explorer, "explore", None)) and not callable(
            getattr(explorer, "explore_parallel", None)
        )

    def _resolve_parallel_explorer(
        self,
    ) -> "tuple[ParallelExplorationProtocol | StatePassedExplorationProtocol, bool]":
        """Resolve the exploration implementation for the current runtime."""
        explorer = self._exploration_coordinator
        if explorer is not None:
            return explorer, self._is_state_passed_explorer(explorer)

        orchestrator = self._resolve_orchestrator()
        if orchestrator is not None:
            facade = getattr(orchestrator, "_orchestration_facade", None)
            if facade is None:
                try:
                    facade = getattr(orchestrator, "orchestration_facade", None)
                except Exception:
                    facade = None

            state_passed = getattr(facade, "exploration_state_passed", None) if facade else None
            if state_passed is not None:
                self._exploration_coordinator = state_passed
                return state_passed, True

        from victor.agent.services.exploration_runtime import ExplorationCoordinator

        explorer = ExplorationCoordinator()
        self._exploration_coordinator = explorer
        return explorer, False

    @staticmethod
    def _normalize_exploration_payload(findings: Any) -> Dict[str, Any]:
        """Normalize exploration findings to a shared payload shape."""
        return {
            "summary": getattr(findings, "summary", "") or "",
            "file_paths": list(getattr(findings, "file_paths", []) or []),
            "duration_seconds": float(getattr(findings, "duration_seconds", 0.0) or 0.0),
            "tool_calls": int(getattr(findings, "tool_calls", 0) or 0),
        }

    async def _run_state_passed_parallel_exploration(
        self,
        explorer: Any,
        *,
        orchestrator: Any,
        user_message: str,
        project_root: Any,
        complexity: str,
        max_results: int,
    ) -> Dict[str, Any]:
        """Run exploration through the shared state-passed coordinator."""
        from victor.agent.coordinators.state_context import (
            TransitionApplier,
            create_snapshot,
        )

        snapshot = create_snapshot(orchestrator)
        snapshot = replace(
            snapshot,
            capabilities={**snapshot.capabilities, "task_complexity": complexity},
        )

        result = await explorer.explore(
            snapshot,
            user_message,
            project_root=project_root,
            max_results=max_results,
        )

        if not result.transitions.is_empty():
            await TransitionApplier(orchestrator).apply_batch(result.transitions)

        metrics = getattr(orchestrator, "conversation_state", {}).get("exploration_metrics", {})
        file_paths = result.metadata.get("file_paths") or getattr(
            orchestrator, "conversation_state", {}
        ).get("explored_files", [])
        summary = result.metadata.get("summary") or getattr(
            orchestrator, "conversation_state", {}
        ).get("exploration_summary", "")
        tool_calls = result.metadata.get("tool_calls")
        duration_seconds = result.metadata.get("duration_seconds")

        if tool_calls is None and isinstance(metrics, dict):
            tool_calls = metrics.get("tool_calls", 0)
        if duration_seconds is None and isinstance(metrics, dict):
            duration_seconds = metrics.get("duration_seconds", 0.0)

        return {
            "summary": summary or "",
            "file_paths": list(file_paths or []),
            "tool_calls": int(tool_calls or 0),
            "duration_seconds": float(duration_seconds or 0.0),
        }

    @staticmethod
    def _serialize_conversation_message(message: Any) -> Optional[Dict[str, Any]]:
        """Normalize a conversation message into a serializable mapping."""
        if isinstance(message, dict):
            role = message.get("role")
            content = message.get("content")
        elif hasattr(message, "model_dump"):
            payload = message.model_dump()
            if not isinstance(payload, dict):
                return None
            role = payload.get("role")
            content = payload.get("content")
        else:
            role = getattr(message, "role", None)
            content = getattr(message, "content", None)

        if role is None and content is None:
            return None
        return {"role": role, "content": content}

    def _get_agentic_loop_conversation_history(
        self,
        user_message: str,
    ) -> Optional[List[Dict[str, Any]]]:
        """Return serialized conversation history excluding the current user turn."""
        messages = getattr(self._chat_context, "messages", None)
        if messages is None:
            conversation = getattr(self._chat_context, "conversation", None)
            messages = getattr(conversation, "messages", None)
        if not messages:
            return None

        history = [
            payload
            for message in messages
            if (payload := self._serialize_conversation_message(message)) is not None
        ]
        if (
            history
            and history[-1].get("role") == "user"
            and history[-1].get("content") == user_message
        ):
            history = history[:-1]
        return history or None

    @staticmethod
    def _agentic_loop_accepts_conversation_history(loop: Any) -> bool:
        """Return whether the loop run method supports conversation history."""
        run = getattr(loop, "run", None)
        if run is None:
            return False

        candidate = getattr(run, "side_effect", None)
        if not callable(candidate):
            candidate = run

        try:
            parameters = inspect.signature(candidate).parameters.values()
        except (TypeError, ValueError):
            return True

        return any(
            parameter.kind == inspect.Parameter.VAR_KEYWORD
            or parameter.name == "conversation_history"
            for parameter in parameters
        )

    async def _execute_tool_calls(self, tool_calls: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Execute tool calls through the canonical tool-context surface."""
        from victor.agent.background_tasks import BackgroundTaskDef
        import asyncio

        tool_results = await self._tool_context.execute_tool_calls(tool_calls)

        for i, res in enumerate(tool_results):
            raw_result = res.get("result")
            if isinstance(raw_result, BackgroundTaskDef):
                task_id = raw_result.task_id

                # Callback to inject a message when the background task completes
                def on_background_task_done(fut: asyncio.Task):
                    try:
                        task_res = fut.result()
                        # Format the result if needed
                        if isinstance(task_res, dict):
                            stdout = task_res.get("stdout", "").strip()
                            stderr = task_res.get("stderr", "").strip()
                            out = []
                            if stdout:
                                out.append(f"### STDOUT\n```text\n{stdout}\n```")
                            if stderr:
                                out.append(f"### STDERR\n```text\n{stderr}\n```")
                            msg = (
                                "\n\n".join(out)
                                if out
                                else "Command executed successfully with no output."
                            )
                        else:
                            msg = str(task_res)
                    except asyncio.CancelledError:
                        msg = "### ❌ ERROR\nBackground task was cancelled."
                    except Exception as e:
                        msg = f"### ❌ ERROR\nBackground task failed: {e}"

                    content = f"Background task {task_id} ({raw_result.context}) finished with result:\n\n{msg}"
                    self._chat_context.add_message(role="system", content=content)

                # The task is already executing in the background, just attach the callback
                if isinstance(raw_result.task, asyncio.Task):
                    raw_result.task.add_done_callback(on_background_task_done)

                tool_results[i][
                    "result"
                ] = f"### 💡 SYSTEM HINT\nTask is running in the background.\nTask ID: {task_id}\n\nThe watcher will notify you when it completes."

        return tool_results

    # =====================================================================
    # Public API
    # =====================================================================

    async def execute_agentic_loop(
        self,
        user_message: str,
        max_iterations: Optional[int] = None,
        runtime_context_overrides: Optional[Dict[str, Any]] = None,
        run_context: Optional[Dict[str, Any]] = None,
        caller_run_context: Optional[Any] = None,
    ) -> CompletionResponse:
        """Execute the full agentic loop via the canonical AgenticLoop runtime.

        Args:
            user_message: Initial user message
            max_iterations: Maximum model turns; None (default) means the
                caller set no explicit loop ceiling, so an explicit
                runtime_context_overrides iteration_budget binds absolutely
                (a legacy positional default here must not clamp a funded
                caller budget). An explicit value still bounds the override.
            runtime_context_overrides: Scoped runtime hints to apply to turns in this loop
            run_context: Structured caller context seeded into the loop's state
                (FEP-0043 criteria gating). Internal loop seeds win for reserved keys.
            caller_run_context: Structured CallerRunContext (consolidation PR 4);
                when present it drives the loop config and budget overrides.

        Returns:
            CompletionResponse with complete response
        """
        executor = self.require_supported_loop_executor()

        # Governance REQUEST phase: gate/redact the user message before it
        # enters history or reaches the LLM. A block short-circuits the turn
        # (no LLM call, nothing stored); a redaction substitutes the text.
        gate_result = await self._governance.check_request(user_message)
        if gate_result is not None:
            if not gate_result.allowed:
                return CompletionResponse(
                    content=gate_result.reason or "Your message was blocked by policy.",
                    role="assistant",
                    tool_calls=None,
                )
            user_message = gate_result.content

        self._chat_context.conversation.ensure_system_prompt()
        self._chat_context._system_added = True

        # Add user message to history
        self._chat_context.add_message(
            "user",
            user_message,
            metadata={MESSAGE_SOURCE_METADATA_KEY: MessageSource.USER_TYPED.value},
        )
        # Accepted history and consumed budget are evidence, not speculative
        # state: restoring them cannot undo an external tool effect.
        response = await self._execute_via_agentic_loop(
            user_message,
            max_iterations,
            runtime_context_overrides=runtime_context_overrides,
            run_context=run_context,
            caller_run_context=caller_run_context,
            executor=executor,
        )

        return response

    def require_supported_loop_executor(
        self, *, stategraph: bool | None = None
    ) -> AgenticLoopExecutor:
        """Resolve the concrete executor once before admission.

        Direct graph callers pass their already selected mode explicitly. Ordinary
        service callers use the resolved session settings and pass the returned
        concrete selection through to the loop, never re-reading a global flag.
        Governance is enforced at the surface (REQUEST gate at entry,
        govern_response in the shared metered model turn) and verification runs
        on the graph path (FOU-D5b) — neither gates admission here any more
        (FOU-D5f soak finding: both refusals were stale).
        """
        from victor.framework.agentic_loop_executor import resolve_agentic_loop_executor

        if stategraph is None:
            config = getattr(self._chat_context.settings, "agentic_loop", None)
            configured = config.executor if config is not None else AgenticLoopExecutor.AUTO
            selected = resolve_agentic_loop_executor(configured)
        else:
            selected = (
                AgenticLoopExecutor.STATEGRAPH if stategraph else AgenticLoopExecutor.STANDARD
            )
        # FOU-D5f soak finding: the governance and verifier refusals here were
        # stale. Message governance is applied at the surface (REQUEST gate at
        # entry, govern_response in the shared metered model turn) —
        # executor-agnostic by construction; verification parity landed with
        # FOU-D5b. The parity suite pins stategraph+gate and stategraph+stream.
        return selected

    async def govern_response(self, response: CompletionResponse) -> CompletionResponse:
        """Govern one raw candidate before history, evaluation or publication.

        Producers call once; callers receive publication-ready content. Usage and
        tool envelopes are preserved. Tool authorization remains a separate boundary.
        """
        content = await self._governance.govern_response(response.content or "")
        if content != (response.content or ""):
            return response.model_copy(update={"content": content})
        return response

    async def _metered_model_turn(
        self,
        *,
        tools: Optional[List[Any]] = None,
        provider_kwargs: Optional[Dict[str, Any]] = None,
    ) -> CompletionResponse:
        """One metered model turn: execute, record usage, govern.

        Shared by every model call of a turn so all of them
        meter and govern identically.
        """
        response = await self._execute_model_turn(
            tools=tools,
            **dict(provider_kwargs or {}),
        )
        self._record_conversation_usage(response)
        return await self.govern_response(response)

    async def prepare_runtime_topology(
        self,
        topology_plan: Any,
        *,
        user_message: str,
        task_classification: Optional[Any] = None,
    ) -> Dict[str, Any]:
        """Apply topology-selected runtime preparation steps.

        AgenticLoop owns topology selection. TurnExecutor owns the concrete
        runtime machinery needed to realize those choices.
        """
        from victor.framework.topology_runtime import (
            derive_topology_task_context,
            prepare_topology_runtime_contract,
        )

        orchestrator = self._resolve_orchestrator()
        task_type, complexity = derive_topology_task_context(task_classification)
        prepared_runtime = prepare_topology_runtime_contract(
            topology_plan,
            orchestrator=orchestrator,
            task_type=task_type,
            complexity=complexity,
        )

        if prepared_runtime.parallel_exploration is not None:
            applied = await self._run_parallel_exploration(
                user_message,
                task_classification,
                force=bool(prepared_runtime.parallel_exploration.get("force", True)),
                max_results_override=prepared_runtime.parallel_exploration.get(
                    "max_results_override"
                ),
            )
            return prepared_runtime.to_result(prepared=bool(applied))

        return prepared_runtime.to_result(prepared=prepared_runtime.team_plan is not None)

    async def execute_single_turn(
        self,
        messages: List[Any],
        tools: Optional[List[Any]] = None,
    ) -> CompletionResponse:
        """Execute a single model turn (raw LLM call, no tool execution).

        This is the lowest-level execution path — a single LLM API call.
        No message governance or publication is performed here. For a governed
        turn with tool execution, use execute_turn().

        Args:
            messages: Conversation history
            tools: Optional tool definitions

        Returns:
            CompletionResponse from model
        """
        return await self._execution_provider.execute_turn(
            messages=messages,
            model=self._provider_context.model,
            temperature=self._provider_context.temperature,
            max_tokens=self._provider_context.max_tokens,
            tools=tools,
        )

    async def execute_turn(
        self,
        user_message: str,
        task_classification: Optional[Any] = None,
        is_qa_task: bool = False,
        enable_thinking: bool = False,
        intent: Optional[str] = None,
        temperature_override: Optional[float] = None,
        task_type: Optional[str] = None,
        runtime_context_overrides: Optional[Dict[str, Any]] = None,
    ) -> TurnResult:
        """Execute a single complete turn: LLM call + tool execution.

        This is the primitive unit for AgenticLoop. It performs exactly
        one model call, executes any requested tools, and returns
        structured results without looping.

        The caller (AgenticLoop) owns the iteration loop and decides
        whether to continue, retry, or complete based on TurnResult.

        Args:
            user_message: User message (for tool selection context)
            task_classification: Task classification for tool selection
            is_qa_task: Whether to skip tool selection for Q&A
            enable_thinking: Whether to enable model thinking

        Returns:
            TurnResult with response, tool results, and metadata
        """
        overrides = dict(runtime_context_overrides or {})
        runtime_snapshot = self._apply_runtime_context_overrides(overrides)
        try:
            # PHASE 16: begin turn (batches tool executions, applies optimizations)
            _orch = self._resolve_orchestrator()
            if _orch and hasattr(_orch, "transition_coordinator") and _orch.transition_coordinator:
                _orch.transition_coordinator.begin_turn()

            # Correlation spine: stamp a fresh turn_id so capture records emitted during
            # this turn (tool.supply, tool.intent, rl_outcome) share one id. Best-effort.
            try:
                from victor.core.context import begin_turn as _begin_turn

                _begin_turn()
            except Exception:  # correlation is non-critical
                pass

            effective_tool_budget, ledger_used = resolved_budget_view(
                _orch, self._tool_context, overrides.get("tool_budget")
            )

            # Deterministic read-only plan steps skip the model turn. The result lists
            # the files read, which answers a plan step but not a person who asked
            # about them, so only delegated steps opt in. Callers that want the model
            # to drive the loop can still set "disable_deterministic_fast_path".
            fast_path = bool(overrides.get("deterministic_fast_path")) and not bool(
                overrides.get("disable_deterministic_fast_path")
            )
            if fast_path and not is_qa_task and ledger_used < effective_tool_budget:
                deterministic_turn = await self._maybe_execute_deterministic_tool_turn(
                    user_message,
                    task_classification=task_classification,
                )
                if deterministic_turn is not None:
                    return deterministic_turn

            # Select tools (unless Q&A task). The offer stays stable even when
            # the budget is exhausted: an abruptly empty offer is a protocol
            # violation for validating provider wrappers and flushes the
            # KV-cached tool prefix. Enforcement stays at execution, where
            # exhausted calls are skipped with a recorded, visible reason.
            # Sticky offer: a Q&A turn whose history already carries tool calls
            # still goes through selection (same rule as the streaming ACT).
            from victor.agent.services.tool_selection_runtime import history_has_tool_calls

            needs_offer = not is_qa_task or history_has_tool_calls(
                getattr(self._chat_context, "messages", None)
            )
            tools = None
            if needs_offer and self._provider_context.provider.supports_tools():
                tools = await self._select_tools_for_turn(user_message, intent=intent)

            # Prepare thinking parameter
            provider_kwargs: Dict[str, Any] = {}
            if enable_thinking or self._provider_context.thinking:
                # Resolve thinking budget: prefer profile-supplied value, then
                # model-capability default, then the conservative baseline.
                # This avoids hard-coding a single budget across all models
                # (claude-sonnet-4-5 default=10k, opus-4-8/sonnet-5 default=16k).
                _thinking_budget: int = (
                    getattr(self._provider_context, "thinking_budget_tokens", None) or 10000
                )
                provider_kwargs["thinking"] = {
                    "type": "enabled",
                    "budget_tokens": _thinking_budget,
                }

            # Check context compaction before API call
            if task_classification:
                await self._check_context_compaction(user_message, task_classification)

            # Per-turn temperature via the unified resolver (ADR-013): task type
            # drives profile/settings/task-hint precedence; explicit overrides win downstream.
            provider_kwargs["task_type"] = task_type or self._derive_task_type(task_classification)
            if temperature_override is not None:
                provider_kwargs["temperature_override"] = temperature_override
            provider_kwargs.update(self._provider_call_overrides(overrides))

            # Execute model turn (metered: execute, record usage, govern)
            response = await self._metered_model_turn(tools=tools, provider_kwargs=provider_kwargs)

            # A tool call made against an empty offer (supply heuristic said
            # "skip", or the model is not tool-capable) flows to the normal
            # execution path, exactly as on the streaming ACT. A buffered-only
            # text-only re-dispatch (#1703) broke chat()/stream() parity
            # (FEP-0007); any such guard must live on both paths.

            # Assistant envelope in history: OpenAI-compatible providers require
            # every tool message paired with the assistant message declaring its
            # tool_calls; tool-only turns often have empty content.
            if response.content or response.tool_calls:
                self._chat_context.add_message(
                    "assistant",
                    response.content or "",
                    tool_calls=response.tool_calls,
                    metadata={MESSAGE_SOURCE_METADATA_KEY: MessageSource.AGENT_RESPONSE.value},
                )
                if task_classification:
                    await self._check_context_compaction(user_message, task_classification)

            # Execute tool calls if present
            tool_results: List[Dict[str, Any]] = []
            follow_up_suggestions: List[Dict[str, Any]] = []
            all_blocked = False
            if response.tool_calls:
                # Resolve orchestrator/container once for all per-turn services
                _orch = self._resolve_orchestrator()

                # Sort tool calls by dependency order when multiple tools are requested
                if len(response.tool_calls) > 1:
                    try:
                        from victor.agent.protocols.tool_protocols import (
                            ToolDependencyGraphProtocol,
                        )

                        _container = getattr(_orch, "_container", None)
                        _dep_graph = (
                            _container.get_optional(ToolDependencyGraphProtocol)
                            if _container
                            else None
                        )
                        if _dep_graph:
                            _names = [tc.get("name", "") for tc in response.tool_calls]
                            _ordered = _dep_graph.get_execution_order(_names)
                            _name_rank = {n: i for i, n in enumerate(_ordered)}
                            response.tool_calls.sort(
                                key=lambda tc: _name_rank.get(tc.get("name", ""), 999)
                            )
                    except Exception:
                        pass  # Never block execution on ordering failure

                tool_results = await self._execute_tool_calls(response.tool_calls)

                # Record tool→tool transitions for trajectory learning
                try:
                    from victor.agent.protocols.tool_protocols import (
                        ToolDependencyGraphProtocol,
                    )

                    _container = getattr(_orch, "_container", None)
                    _dep_graph = (
                        _container.get_optional(ToolDependencyGraphProtocol) if _container else None
                    )
                    if _dep_graph and len(tool_results) > 1:
                        _task_type = (
                            getattr(task_classification, "task_type", "general")
                            if task_classification
                            else "general"
                        )
                        _tool_names = [
                            r.get("tool_name", "") for r in tool_results if r.get("tool_name")
                        ]
                        for i in range(len(_tool_names) - 1):
                            _dep_graph.record_transition(
                                _tool_names[i],
                                _tool_names[i + 1],
                                _task_type,
                            )
                except Exception:
                    pass  # Trajectory learning is best-effort

                # Check for dedup-blocked spin
                _pipeline = getattr(self._tool_context, "_tool_pipeline", None)
                if _pipeline is None:
                    if _orch:
                        _pipeline = getattr(_orch, "_tool_pipeline", None)
                # Shared LOOP-04 rule (same as streaming), plus the pipeline's own
                # signal for skips that never reach the processed results.
                all_blocked = batch_all_rejected(tool_results) or bool(
                    _pipeline
                    and getattr(
                        _pipeline,
                        "last_batch_effectively_blocked",
                        getattr(_pipeline, "last_batch_all_skipped", False),
                    )
                )

                follow_up_suggestions = self._collect_follow_up_suggestions(tool_results)
                self._inject_tool_follow_up_guidance(
                    follow_up_suggestions,
                    tool_results,
                    all_tools_blocked=all_blocked,
                )

                # Record failures for optimization hints
                for result in tool_results:
                    if not result.get("success"):
                        _injector = (
                            getattr(_orch, "_optimization_injector", None) if _orch else None
                        )
                        if _injector and result.get("error"):
                            _injector.record_failure(
                                result.get("tool_name", "unknown"),
                                result["error"],
                            )

            # PHASE 16: end turn (processes batched tools, applies optimizations)
            new_stage = None
            if _orch and hasattr(_orch, "transition_coordinator") and _orch.transition_coordinator:
                new_stage = _orch.transition_coordinator.end_turn()
                if new_stage:
                    logger.debug(f"[TurnExecutor] Stage transitioned to {new_stage.name}")

            return TurnResult(
                response=response,
                tool_results=tool_results,
                follow_up_suggestions=follow_up_suggestions,
                has_tool_calls=bool(response.tool_calls),
                tool_calls_count=len(response.tool_calls) if response.tool_calls else 0,
                all_tools_blocked=all_blocked,
                # A Q&A turn that also calls tools is not a final answer: its
                # narration ("Let me check.") must not complete the loop before
                # the tool result is answered. Same rule as the streaming ACT.
                is_qa_response=is_qa_task and bool(response.content) and not response.tool_calls,
            )
        finally:
            self._restore_runtime_context_overrides(runtime_snapshot)

    async def _maybe_execute_deterministic_tool_turn(
        self,
        user_message: str,
        task_classification: Optional[Any] = None,
    ) -> Optional[TurnResult]:
        """Execute obvious read-only plan steps without a model tool-selection turn."""
        tool_calls = self._deterministic_tool_calls(user_message)
        if not tool_calls:
            return None

        self._chat_context.add_message(
            "assistant",
            "",
            tool_calls=tool_calls,
            metadata={MESSAGE_SOURCE_METADATA_KEY: MessageSource.AGENT_RESPONSE.value},
        )
        if task_classification:
            await self._check_context_compaction(user_message, task_classification)

        tool_results = await self._execute_tool_calls(tool_calls)
        response_content = self._summarize_deterministic_tool_results(tool_calls, tool_results)
        return TurnResult(
            response=await self.govern_response(
                CompletionResponse(
                    content=response_content,
                    role="assistant",
                    tool_calls=tool_calls,
                    metadata={"deterministic_tool_execution": True},
                )
            ),
            tool_results=tool_results,
            has_tool_calls=True,
            tool_calls_count=len(tool_calls),
        )

    @staticmethod
    def _deterministic_tool_calls(user_message: str) -> List[Dict[str, Any]]:
        """Return tool calls for explicit read-only plan-step phrasing.

        Generic across ecosystems — the framework no longer hardcodes Rust/Cargo
        dispatch.  Manifest discovery delegates to
        ``language_manifests.LanguageManifestHandler`` instances, which already
        cover Rust, Python, JavaScript, TypeScript, Go, Java, Kotlin, Ruby, and
        PHP.  Verticals add new ecosystems via ``register_manifest_handler()``.
        """
        from pathlib import Path

        normalized = " ".join(user_message.strip().split())
        if not normalized:
            return []

        tool_calls: List[Dict[str, Any]] = []
        lowered = normalized.lower()

        # Long instruction sets (synthesis prompts, init.md generation, etc.)
        # frequently mention "manifest" or "package layout" in passing while
        # actually asking for a written deliverable. The fast-path is only
        # appropriate for short, focused plan steps like "review the build
        # manifest", not multi-paragraph instructions. If the prompt asks to
        # *produce* content (write/generate/synthesize/return markdown) or is
        # simply too long to be a single read step, fall through to the real
        # agent loop so the model gets to actually compose the output.
        _OUTPUT_PRODUCTION_TOKENS = (
            "generate ",
            " write ",
            "write a ",
            "write the ",
            "synthesize",
            "compose ",
            "produce ",
            "return only",
            "return the markdown",
            "init.md",
            "begin with `#",
            "begin with #",
        )
        if len(normalized) > 400 or any(tok in lowered for tok in _OUTPUT_PRODUCTION_TOKENS):
            return []

        paths: List[str] = []

        # Generic manifest-aware discovery: pick a language hint from the message
        # only if it's unambiguous (the language name is present AND the step
        # mentions a workspace/manifest/component review intent), then delegate
        # to the language's manifest handler.  Without a clear language hint we
        # skip — the step falls through to the regular agent path.
        _has_manifest_review_intent = (
            "manifest" in lowered
            or "workspace" in lowered
            or "package layout" in lowered
            or "module layout" in lowered
            or "project layout" in lowered
            or "review targets" in lowered
        )
        if _has_manifest_review_intent:
            try:
                from victor.agent.planning.language_manifests import (
                    _HANDLERS as _LANG_HANDLERS,
                )
                from victor.agent.planning.language_manifests import (
                    select_language_manifests,
                )

                # Match on whole-word language names so "java" doesn't pick up
                # "javascript" tokens — the registry already separates them.
                detected_languages = [
                    lang
                    for lang in _LANG_HANDLERS.keys()
                    if re.search(rf"\b{re.escape(lang)}\b", lowered)
                ]
                for lang in detected_languages:
                    selection = select_language_manifests(lang, normalized, root=Path.cwd())
                    paths.extend(selection.paths)
            except Exception:
                logger.debug("Language manifest selection failed; no paths added")

        # Generic ``read <path/to/manifest-or-source-file>`` extractor.  The
        # extension allowlist mirrors the multi-ecosystem set used by
        # ``_is_directory_listing_only`` in planning_runtime.
        _READ_PATH_RE = re.compile(
            r"^read\s+(?:the\s+)?(?:root\s+)?(?P<path>"
            r"[\w./-]*\.(?:toml|json|ya?ml|lock|mod|gradle|gradle\.kts|"
            r"xml|gemspec|rs|py|js|jsx|ts|tsx|go|java|kt|rb|php|swift|cs|cpp|c|h|hpp))"
            r"\b",
            re.IGNORECASE,
        )
        match = _READ_PATH_RE.search(normalized)
        if match:
            extracted = match.group("path")
            if extracted and Path(extracted).is_file():
                paths.append(extracted)

        deduped_paths = list(dict.fromkeys(paths))
        for path in deduped_paths:
            clean_path = path[2:] if path.startswith("./") else path
            if ".." in clean_path.split("/"):
                continue
            tool_calls.append(
                TurnExecutor._deterministic_tool_call(
                    "read",
                    {"path": clean_path, "offset": 0, "limit": 2000},
                )
            )
        return tool_calls

    @staticmethod
    def _deterministic_tool_call(name: str, arguments: Dict[str, Any]) -> Dict[str, Any]:
        """Build a stable OpenAI-compatible tool call envelope."""
        digest = hashlib.sha1(
            f"{name}:{arguments!r}".encode("utf-8"), usedforsecurity=False
        ).hexdigest()[:12]
        return {
            "id": f"call_deterministic_{digest}",
            "name": name,
            "arguments": arguments,
        }

    @staticmethod
    def _summarize_deterministic_tool_results(
        tool_calls: List[Dict[str, Any]],
        tool_results: List[Dict[str, Any]],
    ) -> str:
        """Create a small deterministic completion message for read-only tool batches.

        For single shell calls the actual stdout is appended.
        For multi-read batches the successfully-read file paths are appended as a
        plain list so that downstream ``produces``-key extraction via
        ``_extract_list_from_output`` gets a structured list rather than prose.
        """
        if not tool_results:
            return ""

        ok = sum(1 for result in tool_results if result.get("success"))
        failed = len(tool_results) - ok
        tool_names = ", ".join(
            dict.fromkeys(str(call.get("name", "tool")) for call in tool_calls).keys()
        )
        header = (
            f"Deterministic read-only execution completed for {tool_names}: "
            f"{ok} succeeded, {failed} failed."
        )

        if len(tool_calls) == 1 and tool_calls[0].get("name") == "shell":
            for result in tool_results:
                content = (
                    result.get("stdout")
                    or result.get("content")
                    or result.get("full_result")
                    or result.get("result")
                )
                if content:
                    text = str(content).strip()
                    if text:
                        return f"{header}\n\n{text[:8000]}"
            return header

        # For multi-call read/ls batches: emit the file paths as a plain list so
        # _extract_list_from_output can populate plan_state[produces_key] correctly.
        paths = [
            str((call.get("arguments") or {}).get("path", ""))
            for call, res in zip(tool_calls, tool_results)
            if res.get("success") and (call.get("arguments") or {}).get("path")
        ]
        if paths:
            return "\n".join(paths)

        return header

    # =====================================================================
    # AgenticLoop Integration (Phase 10)
    # =====================================================================

    async def _execute_via_agentic_loop(
        self,
        user_message: str,
        max_iterations: Optional[int],
        runtime_context_overrides: Optional[Dict[str, Any]] = None,
        run_context: Optional[Dict[str, Any]] = None,
        caller_run_context: Optional[Any] = None,
        executor: AgenticLoopExecutor = AgenticLoopExecutor.AUTO,
    ) -> CompletionResponse:
        """Delegate execution to AgenticLoop for enhanced evaluation.

        AgenticLoop runs the PERCEIVE -> PLAN -> ACT -> EVALUATE -> DECIDE
        cycle, calling self.execute_turn() for each turn.

        Args:
            user_message: User message (already added to conversation)
            max_iterations: Maximum iterations

        Returns:
            CompletionResponse from the final turn
        """
        from victor.framework.agentic_loop import AgenticLoop

        # Classify task for tool selection
        task_classification = self._provider_context.task_classifier.classify(user_message)
        is_qa = self._is_question_only(user_message)

        # Consolidation PR 4: the structured CallerRunContext (built once at
        # Agent.run) carries the budget keys; funding merges with raw overrides
        # through the shared PR-3 helper (caller-bound keys win). Without the
        # object the raw dict path is byte-identical to before.
        if caller_run_context is not None:
            from victor.core.runtime_context import merge_runtime_context_overrides

            _overrides_map = merge_runtime_context_overrides(
                caller_run_context.to_runtime_overrides(), runtime_context_overrides or {}
            )
        else:
            _overrides_map = runtime_context_overrides
        # A per-call ``iteration_budget`` override is read directly rather than
        # via a mutate-then-restore of the shared settings.chat_max_iterations.
        iter_override = self._coerce_int_override((_overrides_map or {}).get("iteration_budget"))
        max_iterations_setting = (
            iter_override
            if iter_override is not None
            else getattr(self._chat_context.settings, "chat_max_iterations", 50)
        )
        task_budget = max(task_classification.tool_budget * 2, 1)
        # Explicit caller budget binds; an EXPLICIT loop ceiling still bounds
        # it (min), the legacy positional default does not (FEP-0043).
        loop_ceiling = 25 if max_iterations is None else max_iterations
        if iter_override is not None:
            iteration_budget = (
                iter_override if max_iterations is None else min(iter_override, loop_ceiling)
            )
        else:
            iteration_budget = min(task_budget, max_iterations_setting, loop_ceiling)

        # Create AgenticLoop with self as turn_executor (lightweight mock
        # orchestrator: AgenticLoop only needs turn_executor here).
        # ADR-009 strategy + ADR-011 judge pinning: env override, settings default, then
        # downgrade rubric/hybrid unless the session (judge) model passed calibration.
        from victor.agent.services.judge_calibration_gate import resolve_completion_strategy

        _settings = getattr(self._chat_context, "settings", None)
        _strategy = resolve_completion_strategy(
            _settings, getattr(self._provider_context, "model", None)
        )
        _rubric_fn = self._build_rubric_complete_fn() if _strategy in ("rubric", "hybrid") else None
        from victor.framework.effect_gate import resolve_effect_gate_enabled
        from victor.framework.per_turn_auditor import resolve_per_turn_auditor_enabled

        _effect_gate = resolve_effect_gate_enabled(_settings)
        _auditor = resolve_per_turn_auditor_enabled(_settings)
        # EVR-6: when the auditor is on, back it with the edge-model prefix judge (Ollama,
        # token-free) — build_edge_turn_judge() returns None when the edge model is
        # unavailable, so the auditor degrades to its deterministic heuristic. Mirrors the
        # streaming path (chat_stream_executor.py) so the flag means the same thing in both
        # execution modes.
        _turn_judge = None
        if _auditor:
            from victor.agent.edge_turn_judge import build_edge_turn_judge

            _turn_judge = build_edge_turn_judge()
        if caller_run_context is not None:
            # Structured path: loop config from the object; the criteria gate
            # resolution (FEP-0043) and completion-tool names travel inside it.
            _loop_config = caller_run_context.to_loop_config(
                executor=executor,
                completion_strategy=_strategy,
                enable_effect_gate=_effect_gate,
                enable_per_turn_auditor=_auditor,
            )
        else:
            _loop_config = {
                "executor": executor,
                "completion_strategy": _strategy,
                "enable_effect_gate": _effect_gate,
                "enable_per_turn_auditor": _auditor,
                "enable_criteria_gate": bool((run_context or {}).get("criteria")),
            }
        orchestrator = self._resolve_orchestrator()
        runtime_intelligence = getattr(orchestrator, "_runtime_intelligence", None)
        loop = AgenticLoop(
            orchestrator=None,
            execution_context=resolve_execution_context(orchestrator),
            turn_executor=self,
            runtime_intelligence=runtime_intelligence,
            max_iterations=iteration_budget,
            enable_fulfillment_check=True,
            enable_adaptive_iterations=True,
            exploration_settings=getattr(self._chat_context.settings, "exploration", None),
            config=_loop_config,
            rubric_complete_fn=_rubric_fn,
            verifier=getattr(self, "_verifier", None),
            max_verify_retries=getattr(self, "_max_verify_retries", 0),
            per_turn_judge=_turn_judge,
        )

        # Inject task classification into state for execute_turn()
        context = {
            "_task_classification": task_classification,
            "_is_qa_task": is_qa,
        }
        # Seed the service tool_budget so _select_topology doesn't fall back to
        # the hardcoded 10 default (which collapses sub-agents to 10 calls).
        _service_budget = getattr(self._tool_context, "tool_budget", None)
        if isinstance(_service_budget, int) and _service_budget > 10:
            context["tool_budget"] = _service_budget
        if _overrides_map:
            context["runtime_context_overrides"] = (
                _overrides_map if caller_run_context is not None else dict(_overrides_map)
            )
        conversation_history = self._get_agentic_loop_conversation_history(user_message)

        # FEP-0043: seed the caller's structured run context into loop state;
        # internal seeds merge last so reserved keys can never be clobbered.
        _seed_context = run_context or (
            caller_run_context.to_run_context() if caller_run_context is not None else None
        )
        if _seed_context:
            context = {**_seed_context, **context}
        loop_run_kwargs = {"context": context}
        if conversation_history is not None and self._agentic_loop_accepts_conversation_history(
            loop
        ):
            loop_run_kwargs["conversation_history"] = conversation_history

        loop_result = await loop.run(user_message, **loop_run_kwargs)
        loop_success = loop_result.success
        # Iterations exclude unfinished evaluation and recovery sub-calls.
        loop_iterations = len(loop_result.iterations)
        last = loop_result.iterations[-1] if loop_result.iterations else None
        loop_error = None
        if not loop_success:
            loop_error = (
                (
                    loop_result.metadata.get("error")
                    if loop_result.metadata.get("terminated_by") == "loop_spin_guard"
                    else None
                )
                or (last.evaluation.reason if last and last.evaluation else None)
                or "Agentic loop ended before satisfying the task"
            )

        # ACT commits to state before EVALUATE finishes; preserve it if a guard
        # interrupts evaluation.
        action_result = loop_result.final_state.get("action_result")
        if action_result is None and last is not None:
            action_result = last.action_result
        recovery_allowed = self._allows_post_loop_recovery(loop_result, action_result)
        # Ordinary presentation recovery retains its recorded-iteration/fallback
        # contract. Only a terminal stop publishes an unfinished iteration's ACT.
        response_source = (
            action_result if not recovery_allowed else (last.action_result if last else None)
        )
        response = getattr(response_source, "response", None)
        recovery = self.post_loop_recovery_kind(
            recovery_allowed=recovery_allowed,
            success=loop_success,
            response=response,
            has_tool_evidence=self._loop_has_successful_tool_evidence(loop_result),
            tools_refused=bool(getattr(response_source, "all_tools_blocked", False)),
        )
        if recovery == "synthesize":
            # Recover presentation without changing the verifier's verdict.
            synthesized = await self.synthesize_from_tool_evidence(recovery_reason=loop_error)
            response = synthesized.response
        elif recovery == "report":
            report = post_loop_recovery.refusal_report(response_source)
            response = await self.publish_report(report)
        elif recovery == "complete":
            response = await self._ensure_complete_response(None, ToolFailureContext())
        elif response is None:
            # No generated fallback after terminal admission denial. The failed
            # metadata explains the stop without inventing ungoverned assistant text.
            response = CompletionResponse(content="", role="assistant")

        response.metadata = post_loop_recovery.response_metadata(
            response.metadata, loop_result, iterations=loop_iterations, error=loop_error
        )
        if loop_result.paused:
            # FEP-0032/FOU-D4: the run stopped at a graph boundary — carry the
            # resume position so the TaskResult layer can promote it to a
            # paused outcome instead of an ordinary (failed) verdict.
            response.metadata["paused"] = loop_result.metadata["paused"]
        return response

    @classmethod
    def _allows_post_loop_recovery(cls, loop_result: LoopResult, action_result: object) -> bool:
        """Honor structured terminal stops without reclassifying ordinary failed verification."""
        last_evaluation = loop_result.iterations[-1].evaluation if loop_result.iterations else None
        return cls.post_loop_recovery_allowed(
            spin_guard_stopped=loop_result.metadata.get("terminated_by") == "loop_spin_guard",
            action_result=action_result,
            last_decision=getattr(last_evaluation, "decision", None),
        )

    # The shared post-loop recovery rule (buffered epilogue + run_streaming).
    post_loop_recovery_allowed = staticmethod(post_loop_recovery.recovery_allowed)
    post_loop_recovery_kind = staticmethod(post_loop_recovery.recovery_kind)

    async def publish_report(self, text: str) -> CompletionResponse:
        """Record a fixed final message like any other answer."""
        response = await self.govern_response(CompletionResponse(content=text, role="assistant"))
        self._chat_context.add_message(
            "assistant",
            response.content,
            metadata={MESSAGE_SOURCE_METADATA_KEY: MessageSource.AGENT_RESPONSE.value},
        )
        return response

    async def synthesize_from_tool_evidence(
        self,
        *,
        recovery_reason: Optional[str] = None,
    ) -> TurnResult:
        """Produce a final response from existing tool evidence without another tool turn."""
        response = await self._ensure_complete_response(None, ToolFailureContext())
        metadata = dict(getattr(response, "metadata", None) or {})
        metadata["agentic_loop_synthesis"] = True
        if recovery_reason:
            metadata["agentic_loop_synthesis_reason"] = recovery_reason
        response.metadata = metadata
        return TurnResult(
            response=response,
            tool_results=[],
            has_tool_calls=False,
            tool_calls_count=0,
        )

    @staticmethod
    def _loop_has_successful_tool_evidence(loop_result: Any) -> bool:
        """Return True when a loop gathered successful tool output before stopping."""
        return post_loop_recovery.loop_has_tool_evidence(loop_result)

    turn_has_successful_tool_evidence = staticmethod(post_loop_recovery.turn_has_tool_evidence)

    # =====================================================================
    # Parallel Exploration
    # =====================================================================

    async def _run_parallel_exploration(
        self,
        user_message: str,
        task_classification: Any,
        *,
        force: bool = False,
        max_results_override: Optional[int] = None,
    ) -> bool:
        """Run parallel exploration subagents for complex tasks.

        Spawns concurrent RESEARCHER subagents to explore the codebase
        before the main agentic loop starts. Findings are injected into
        the conversation context as a user message.

        Only fires for COMPLEX/ACTION tasks when parallel_exploration is enabled,
        unless a topology-selected runtime explicitly forces it.
        """
        # Only explore once per conversation, not on continuations
        if self._exploration_done:
            return False
        if user_message.startswith("You have not edited") or user_message == "Continue.":
            return False

        global _EXPLORATION_IN_PROGRESS
        if _EXPLORATION_IN_PROGRESS:
            return False  # Prevent recursive subagent exploration

        # Check if exploration is enabled and task warrants it
        try:
            from victor.config.settings import load_settings

            settings = load_settings()
            pipeline = getattr(settings, "pipeline", None)
            if pipeline and not getattr(pipeline, "parallel_exploration", True):
                return False

            from victor.core.task.protocols import TaskComplexity

            complexity = getattr(task_classification, "complexity", None)
            if not force and complexity not in {
                TaskComplexity.COMPLEX,
                TaskComplexity.ACTION,
                TaskComplexity.ANALYSIS,
            }:
                return False
        except Exception:
            return False

        try:
            from pathlib import Path

            from victor.config.settings import get_project_paths

            project_root = Path(get_project_paths().project_root)
            explorer, uses_state_passed = self._resolve_parallel_explorer()

            # Calculate resource-aware exploration budget
            from victor.agent.budget.resource_calculator import (
                calculate_exploration_budget,
            )

            provider_name = getattr(self._provider_context, "provider_name", "ollama")
            if callable(provider_name):
                provider_name = "ollama"  # Mock fallback
            model_name = getattr(self._provider_context, "model", None)
            complexity_str = getattr(task_classification, "complexity", "action")
            if hasattr(complexity_str, "value"):
                complexity_str = complexity_str.value

            budget = calculate_exploration_budget(
                complexity=complexity_str,
                provider=provider_name,
                model=model_name,
            )

            if budget.max_parallel_agents == 0:
                self._exploration_done = True
                return False

            max_results = max_results_override or budget.tool_budget_per_agent
            if isinstance(max_results, int):
                max_results = max(1, max_results)
            else:
                max_results = budget.tool_budget_per_agent

            _EXPLORATION_IN_PROGRESS = True
            try:
                if uses_state_passed:
                    orchestrator = self._resolve_orchestrator()
                    if orchestrator is None:
                        raise RuntimeError("state-passed exploration requires orchestrator context")
                    findings = await asyncio.wait_for(
                        self._run_state_passed_parallel_exploration(
                            explorer,
                            orchestrator=orchestrator,
                            user_message=user_message,
                            project_root=project_root,
                            complexity=complexity_str,
                            max_results=max_results,
                        ),
                        timeout=budget.exploration_timeout,
                    )
                else:
                    findings = self._normalize_exploration_payload(
                        await asyncio.wait_for(
                            explorer.explore_parallel(
                                task_description=user_message,
                                project_root=project_root,
                                max_results=max_results,
                            ),
                            timeout=budget.exploration_timeout,
                        )
                    )
            finally:
                _EXPLORATION_IN_PROGRESS = False
                self._exploration_done = True  # Never explore again this conversation

            if findings["summary"]:
                from victor.agent.conversation.types import (
                    MESSAGE_SOURCE_METADATA_KEY,
                    MessageSource,
                )

                self._chat_context.add_message(
                    "user",
                    f"[Parallel exploration results]\n{findings['summary']}",
                    metadata={MESSAGE_SOURCE_METADATA_KEY: MessageSource.AGENT_GUIDANCE.value},
                )
                logger.info(
                    "Parallel exploration: %d files, %d tool calls, %.1fs",
                    len(findings["file_paths"]),
                    findings["tool_calls"],
                    findings["duration_seconds"],
                )

            return True

        except asyncio.TimeoutError:
            logger.debug("Parallel exploration timed out (90s), skipping")
            return False
        except Exception as e:
            logger.debug("Parallel exploration skipped: %s", e)
            return False

    # =====================================================================
    # Private Methods
    # =====================================================================

    @staticmethod
    def _collect_follow_up_suggestions(
        tool_results: List[Dict[str, Any]],
    ) -> List[Dict[str, Any]]:
        """Collect unique follow-up suggestions from blocked or failed tool results."""
        suggestions: List[Dict[str, Any]] = []
        seen: set[tuple[str, str, str]] = set()

        for result in tool_results:
            if result.get("success"):
                continue
            raw_suggestions = result.get("follow_up_suggestions")
            if not isinstance(raw_suggestions, list):
                continue

            for suggestion in raw_suggestions:
                if not isinstance(suggestion, dict):
                    continue
                command = suggestion.get("command")
                if not isinstance(command, str) or not command.strip():
                    continue
                tool_name = str(suggestion.get("tool") or "")
                description = str(
                    suggestion.get("description")
                    or suggestion.get("reason")
                    or "Use this alternative tool path."
                ).strip()
                signature = (tool_name, command.strip(), description)
                if signature in seen:
                    continue
                seen.add(signature)

                normalized = dict(suggestion)
                normalized["tool"] = tool_name
                normalized["command"] = command.strip()
                normalized["description"] = description
                normalized["reason"] = (
                    str(suggestion.get("reason") or description).strip() or description
                )
                suggestions.append(normalized)
                if len(suggestions) >= 4:
                    return suggestions

        return suggestions

    @staticmethod
    def _format_tool_follow_up_guidance(suggestions: List[Dict[str, Any]]) -> str:
        """Format a compact recovery nudge for the next model turn."""
        lines = [
            "[Tool recovery guidance]",
            "The previous tool batch was blocked or unproductive. Do not repeat the same tool call.",
            "Choose one of these next actions instead:",
        ]
        for suggestion in suggestions[:2]:
            command = suggestion.get("command", "").strip()
            description = str(
                suggestion.get("description")
                or suggestion.get("reason")
                or "Try this alternative next."
            ).strip()
            if command:
                lines.append(f"- {command}: {description}")
        return "\n".join(lines)

    def _inject_tool_follow_up_guidance(
        self,
        follow_up_suggestions: List[Dict[str, Any]],
        tool_results: List[Dict[str, Any]],
        *,
        all_tools_blocked: bool,
    ) -> None:
        """Inject actionable recovery guidance into conversation state for the next turn."""
        has_success = any(result.get("success") for result in tool_results)
        requires_recovery_nudge = all_tools_blocked or (tool_results and not has_success)
        if not requires_recovery_nudge:
            self._last_tool_follow_up_guidance_signature = None
            return

        if not follow_up_suggestions or not hasattr(self._chat_context, "add_message"):
            return

        signature = tuple(
            suggestion.get("command", "").strip() for suggestion in follow_up_suggestions[:2]
        )
        if not any(signature) or signature == self._last_tool_follow_up_guidance_signature:
            return

        from victor.agent.conversation.types import (
            MESSAGE_SOURCE_METADATA_KEY,
            MessageSource,
        )

        self._chat_context.add_message(
            "user",
            self._format_tool_follow_up_guidance(follow_up_suggestions),
            metadata={MESSAGE_SOURCE_METADATA_KEY: MessageSource.AGENT_GUIDANCE.value},
        )
        self._last_tool_follow_up_guidance_signature = signature

    async def _select_tools_for_turn(
        self,
        user_message: str,
        intent: Optional[str] = None,
    ) -> Optional[List[Any]]:
        """Select tools for the current iteration.

        Args:
            user_message: Original user message
            intent: Serialized ActionIntent value from perception (e.g. "read_only").
                    When provided, tools blocked for that intent are removed.

        Returns:
            List of tool definitions or None
        """
        from victor.agent.services.tool_selection_runtime import ToolSelectionRuntime
        from victor.agent.services.turn_tool_selection_adapter import TurnToolSelectionAdapter

        if not hasattr(self, "_turn_tool_selection_adapter"):
            self._turn_tool_selection_lock = asyncio.Lock()
            self._turn_tool_selection_adapter = TurnToolSelectionAdapter(self)
            self._turn_tool_selection_runtime = ToolSelectionRuntime(
                self._turn_tool_selection_adapter
            )
        # Keep turn inputs stable across selection awaits on the shared adapter.
        async with self._turn_tool_selection_lock:
            self._turn_tool_selection_adapter.bind_turn(user_message, intent)
            return await self._turn_tool_selection_runtime.select_tools_for_turn(
                user_message, goals=None
            )

    def _build_rubric_complete_fn(self) -> Optional[Any]:
        """The LLM rubric judge's ``complete_fn(prompt)->text`` (ADR-009, FEP-0030).

        Delegates to the ``agent.completion_judge`` backend resolver: the judge is
        the session model by default, or a decoupled side-LLM (``llm:<model>@<url>``).
        Returns None when no LLM judge applies (the loop then uses the heuristic judge).
        Used only when completion_strategy is rubric/hybrid.
        """
        from victor.agent.services.judge_calibration_gate import build_judge_complete_fn

        settings = getattr(self._chat_context, "settings", None)
        return build_judge_complete_fn(settings, self._provider_context)

    @staticmethod
    def _derive_task_type(task_classification: Any) -> Optional[str]:
        """Best-effort task_type string from a classification (str / object / dict)."""
        if task_classification is None:
            return None
        if isinstance(task_classification, str):
            return task_classification
        if isinstance(task_classification, dict):
            return task_classification.get("task_type")
        for attr in ("task_type", "unified_task_type", "category"):
            val = getattr(task_classification, attr, None)
            if val is not None:
                return val if isinstance(val, str) else getattr(val, "value", None)
        return None

    def _resolve_turn_temperature(
        self, task_type: Optional[str], model: str, explicit_override: Optional[float]
    ) -> Optional[float]:
        """Resolve this turn's temperature via the unified resolver (ADR-013).

        An explicit caller override (heterogeneous teams / recovery) wins. Otherwise delegate to the
        orchestrator-owned :class:`TemperatureResolver`; if unavailable (state-passed contexts), fall
        back to the provider-context temperature so behaviour is never worse than before.
        """
        from victor.agent.services.temperature_resolution import resolve_effective_temperature

        return resolve_effective_temperature(
            self._resolve_orchestrator(),
            task_type=task_type,
            model=model,
            base_temperature=self._provider_context.temperature,
            explicit_override=explicit_override,
        )

    async def _execute_model_turn(
        self,
        tools: Optional[List[Any]] = None,
        **kwargs: Any,
    ) -> CompletionResponse:
        """Execute a single model turn.

        Args:
            tools: Optional tool definitions
            **kwargs: Additional provider parameters; temperature_override overrides
                the provider-default temperature for this task type.

        Returns:
            CompletionResponse from model
        """
        model = self._provider_context.model
        # Per-turn temperature via the unified resolver (ADR-013): task_type drives
        # profile/settings/task-hint precedence + model-bounds. An explicit override
        # (heterogeneous teams / recovery) still wins.
        task_type = kwargs.pop("task_type", None)
        explicit_override = kwargs.pop("temperature_override", None)
        temperature = self._resolve_turn_temperature(task_type, model, explicit_override)

        # Forward a configured per-member reasoning_effort only when the
        # provider+model report support, so it is never sent to a model that
        # would reject it (the provider also strips it defensively).
        reasoning_effort = getattr(self._provider_context, "reasoning_effort", None)
        if reasoning_effort and "reasoning_effort" not in kwargs:
            supports_reasoning_effort = await provider_supports_reasoning_effort(
                self._provider_context, model
            )
            if supports_reasoning_effort:
                kwargs["reasoning_effort"] = reasoning_effort

        return await self._execution_provider.execute_turn(
            messages=memory_delivered_messages(
                self._resolve_orchestrator(),
                self._chat_context.messages,
            ),
            model=model,
            temperature=temperature,
            max_tokens=self._provider_context.max_tokens,
            tools=tools,
            **kwargs,
        )

    def _provider_call_overrides(self, overrides: Dict[str, Any]) -> Dict[str, Any]:
        """Extract provider-facing runtime override hints."""
        provider_keys = (
            "provider_hint",
            "execution_mode",
            "escalation_target",
            "topology_action",
            "topology_kind",
            "topology_metadata",
        )
        return {
            key: value
            for key, value in overrides.items()
            if key in provider_keys and value is not None
        }

    def _apply_runtime_context_overrides(
        self,
        overrides: Dict[str, Any],
    ) -> Optional[Dict[str, Any]]:
        """Apply context and budget changes together, rolling back on failure."""
        orchestrator = self._resolve_orchestrator()
        if (
            getattr(self, "_runtime_override_error", False) is True
            or getattr(orchestrator, "_runtime_override_error", False) is True
        ):
            raise OverrideRestorationError("Recreate the session after failed override restoration")
        if not overrides:
            return None
        changes = [
            attribute_change(
                "chat_runtime_context",
                self._chat_context,
                "_runtime_context_overrides",
                dict(overrides),
            )
        ]
        if orchestrator is not None:
            previous = getattr(orchestrator, "_runtime_tool_context_overrides", None)
            merged = dict(previous) if isinstance(previous, dict) else {}
            merged.update(overrides)
            changes.append(
                attribute_change(
                    "orchestrator_runtime_context",
                    orchestrator,
                    "_runtime_tool_context_overrides",
                    merged,
                )
            )
        tool_budget = self._coerce_int_override(overrides.get("tool_budget"))
        undo_funding = None
        if tool_budget is not None:
            undo_funding = extend_budget_funding(
                changes, orchestrator, self._tool_context, tool_budget
            )
        try:
            return apply_overrides(changes, extra_undo=undo_funding)
        except OverrideRestorationError:
            self._runtime_override_error = True
            if orchestrator is not None:
                orchestrator._runtime_override_error = True
            raise

    def _restore_runtime_context_overrides(self, snapshot: Optional[Dict[str, Any]]) -> None:
        if snapshot:
            try:
                restore_overrides(snapshot)
            except OverrideRestorationError:
                self._runtime_override_error = True
                orchestrator = self._resolve_orchestrator()
                if orchestrator is not None:
                    orchestrator._runtime_override_error = True
                raise

    @staticmethod
    def _coerce_int_override(value: Any) -> Optional[int]:
        """Best-effort coercion for integer runtime overrides."""
        if value is None:
            return None
        try:
            return int(value)
        except (TypeError, ValueError):
            return None

    def _record_conversation_usage(self, response: CompletionResponse) -> None:
        """Calibrate and persist conversation usage after a metered model call.

        Invocation dispatch owns session accounting; do not fold it again here.

        Args:
            response: Response from model
        """
        if response.usage:
            # Feed prompt_tokens back to ConversationController (real counts, not
            # char estimation) and persist cumulative usage to the store.
            prompt_tokens = response.usage.get("prompt_tokens", 0)
            if prompt_tokens > 0:
                try:
                    ctrl = self._chat_context.conversation
                    total_chars = sum(len(m.content) for m in ctrl.messages)
                    ctrl.record_actual_usage(prompt_tokens, total_chars)
                    # Persist to DB if a conversation store is wired
                    store = getattr(ctrl, "_conversation_store", None)
                    session_id = getattr(ctrl, "_session_id", None)
                    if store is not None and session_id:
                        store.update_session_token_usage(
                            session_id=session_id,
                            prompt_tokens=prompt_tokens,
                            completion_tokens=response.usage.get("completion_tokens", 0),
                        )
                except Exception:
                    pass  # Never break the hot path over metrics

    async def check_turn_boundary_compaction(
        self,
        user_message: str,
        task_classification: Any,
    ) -> None:
        """Public turn-boundary compaction capability for the streaming path.

        Streaming ACT reuses the buffered path's boundary check (KV-prefix
        gating and lifecycle precedence included) through this explicit
        capability instead of probing the private method.
        """
        await self._check_context_compaction(user_message, task_classification)

    async def _check_context_compaction(
        self,
        user_message: str,
        task_classification: Any,
    ) -> None:
        """Check and perform context compaction if needed.

        Args:
            user_message: Current query
            task_classification: Task complexity classification
        """
        # KV prefix stability: compaction rewrites already-sent provider
        # bytes; intra-user-turn calls defer to the turn boundary unless the
        # context is at overflow risk (overflow beats cache stability).
        from victor.agent.conversation.history_metadata import mid_user_turn

        if mid_user_turn(self._chat_context.messages):
            from victor.agent.context_compactor import CompactionTrigger

            compactor = getattr(self._chat_context, "_context_compactor", None)
            overflow = False
            if compactor is not None:
                try:
                    complexity_value = getattr(
                        getattr(task_classification, "complexity", None), "value", None
                    )
                    should, trigger = compactor.should_compact(task_complexity=complexity_value)
                    overflow = should and trigger == CompactionTrigger.OVERFLOW
                except Exception:  # noqa: BLE001 - probe is best-effort
                    overflow = False
            if not overflow:
                return
            logger.info("[kv-cache] mid-turn compaction override: context overflow risk")

        if await self._check_lifecycle_context_compaction(user_message):
            return

        complexity_value = getattr(getattr(task_classification, "complexity", None), "value", None)
        if await self._check_context_service_compaction(task_complexity=complexity_value):
            return

        if self._chat_context._context_compactor:
            compaction_action = self._chat_context._context_compactor.check_and_compact(
                current_query=user_message,
                force=False,
                tool_call_count=self._tool_context.tool_calls_used,
                task_complexity=task_classification.complexity.value,
            )
            if compaction_action.action_taken:
                logger.info(
                    f"Compacted context: {compaction_action.messages_removed} messages removed, "
                    f"{compaction_action.tokens_freed} tokens freed"
                )

    async def _check_context_service_compaction(
        self, task_complexity: Optional[str] = None
    ) -> bool:
        """Use the canonical context service before legacy compactor fallback."""
        context_service = self._resolve_context_service()
        if context_service is None:
            return False

        result = await compact_context_if_recommended(
            context_service,
            strategy=self._resolve_context_compaction_strategy(),
            min_messages=6,
            task_complexity=task_complexity,
        )
        if not result.handled:
            return False

        if result.messages_removed > 0:
            logger.info(
                "ContextService compacted context before non-streaming turn: "
                "%s messages removed",
                result.messages_removed,
            )
        return True

    def _resolve_context_service(self) -> Any:
        """Return the context service wired to the runtime owner, if available."""
        orchestrator = self._resolve_orchestrator()
        if orchestrator is not None:
            context_service = getattr(orchestrator, "_context_service", None)
            if context_service is not None:
                return context_service
        return getattr(self._chat_context, "_context_service", None)

    def _resolve_context_compaction_strategy(self) -> str:
        """Return the configured context compaction strategy."""
        orchestrator = self._resolve_orchestrator()
        settings = (
            getattr(orchestrator, "settings", None)
            if orchestrator is not None
            else getattr(self._chat_context, "settings", None)
        )
        return str(getattr(settings, "context_compaction_strategy", "tiered") or "tiered")

    async def _check_lifecycle_context_compaction(self, user_message: str) -> bool:
        """Prefer service-owned context lifecycle compaction when available."""
        orchestrator = self._resolve_orchestrator()
        lifecycle = (
            getattr(orchestrator, "_context_lifecycle_service", None) if orchestrator else None
        )
        if lifecycle is None:
            return False
        after_agent_turn = getattr(lifecycle, "after_agent_turn", None)
        if not callable(after_agent_turn):
            return False

        runtime_context = require_runtime_context(self._runtime_context)
        result = after_agent_turn(
            runtime_context,
            messages=self._root_runtime_messages(orchestrator),
            history=getattr(orchestrator, "_conversation_controller", None),
            min_messages=6,
        )
        if inspect.isawaitable(result):
            result = await result
        if isinstance(result, dict) and result.get("compacted"):
            logger.info(
                "Lifecycle compacted context before non-streaming turn: %s messages removed",
                result.get("messages_removed", 0),
            )
            return True
        # Lifecycle ran but did not compact: fall through to the
        # context-service and legacy-compactor fallbacks instead of
        # shadowing them. Duplicate compaction is prevented downstream by the
        # min-interval gate and the compactor's stampede suppression (#1683);
        # every evaluation leaves a [compaction-check] trace.
        return False

    def _root_runtime_messages(self, orchestrator: Any) -> List[Any]:
        get_messages = getattr(orchestrator, "get_messages", None)
        if callable(get_messages):
            try:
                return list(get_messages() or [])
            except Exception as exc:
                logger.debug("Failed to collect non-streaming root messages: %s", exc)
        messages = getattr(self._chat_context, "messages", None)
        if messages is not None:
            return list(messages or [])
        controller = getattr(orchestrator, "conversation_controller", None) or getattr(
            orchestrator,
            "_conversation_controller",
            None,
        )
        return list(getattr(controller, "messages", None) or [])

    async def _ensure_complete_response(
        self,
        final_response: Optional[CompletionResponse],
        failure_context: ToolFailureContext,
    ) -> CompletionResponse:
        """Ensure we have a complete response.

        If the response is empty or None, use the response completer
        to generate a response or use a fallback.

        Args:
            final_response: Raw candidate, not yet governed (may be None)
            failure_context: Tool failure context for fallback messages

        Returns:
            CompletionResponse with content
        """
        if final_response is not None and final_response.content:
            return await self.govern_response(final_response)

        # Use response completer to generate a response. On tool history the
        # text-forcing calls keep the stable offer (the sticky-offer rule of
        # tool selection, applied to calls that bypass selection).
        from victor.agent.services.tool_selection_runtime import text_call_tools

        messages = self._chat_context.messages
        completion_result = await self._provider_context.response_completer.ensure_response(
            messages=messages,
            model=self._provider_context.model,
            temperature=self._provider_context.temperature,
            max_tokens=self._provider_context.max_tokens,
            failure_context=(failure_context if failure_context.failed_tools else None),
            tools=text_call_tools(self._resolve_orchestrator(), messages),
        )

        recovery_usage: Dict[str, int] = {}
        for provider_response in completion_result.provider_responses:
            self._record_conversation_usage(provider_response)
            if provider_response.usage:
                accumulate_usage(recovery_usage, provider_response.usage)

        content = completion_result.content
        if not content:
            # Last resort fallback; normal and fallback content share one recording path.
            content = (
                "I was unable to generate a complete response. "
                "Please try rephrasing your request."
            )
            if failure_context.failed_tools:
                content = self._provider_context.response_completer.format_tool_failure_message(
                    failure_context
                )

        response = await self.govern_response(
            CompletionResponse(
                content=content,
                role="assistant",
                tool_calls=None,
            )
        )
        if recovery_usage:
            # Metadata, not ``usage``: the calls are already accounted at the
            # invocation boundary; streaming folds this into its per-stream totals.
            response.metadata = {**(response.metadata or {}), RECOVERY_USAGE_KEY: recovery_usage}
        self._chat_context.add_message(
            "assistant",
            response.content,
            metadata={MESSAGE_SOURCE_METADATA_KEY: MessageSource.AGENT_RESPONSE.value},
        )
        return response

    # =====================================================================
    # Static Heuristics
    # =====================================================================

    @staticmethod
    def _is_question_only_scored(message: str) -> tuple:
        """Detect Q&A messages with confidence score (HDPO-inspired).

        Returns (is_qa: bool, confidence: float) where confidence indicates
        how certain the heuristic is. Low confidence (<0.7) suggests the
        edge LLM should be consulted for refinement.
        """
        from victor.core.task.direct_response import (
            classify_direct_response_prompt,
            has_codebase_context,
        )

        direct_response = classify_direct_response_prompt(message)
        if direct_response.is_direct_response:
            return (True, direct_response.confidence)

        msg = message.strip().lower()
        codebase_context = has_codebase_context(message)

        # Short messages ending with ? — high confidence Q&A
        if len(msg) < 120 and msg.endswith("?"):
            action_words = (
                "fix",
                "create",
                "write",
                "edit",
                "refactor",
                "add",
                "implement",
                "update",
                "delete",
                "remove",
                "change",
                "modify",
                "build",
                "deploy",
                "run",
                "test",
                "debug",
                "install",
                "configure",
                "setup",
                "migrate",
            )
            words = set(msg.split())
            action_matches = words.intersection(action_words)
            if not action_matches:
                if codebase_context:
                    return (False, 0.5)
                return (True, 0.95)  # Strong Q&A signal
            else:
                # Question with action words — ambiguous
                return (False, 0.5)  # Low confidence

        # Explicit QA prefixes — high confidence
        qa_prefixes = (
            "what is",
            "what are",
            "what's",
            "who is",
            "who are",
            "how does",
            "how do",
            "how is",
            "how can",
            "why does",
            "why do",
            "why is",
            "when does",
            "when is",
            "explain",
            "describe",
            "define",
            "tell me about",
            "can you explain",
            "what does",
            "show me",
            "reply with",
            "answer",
            "say ",
        )
        for prefix in qa_prefixes:
            if msg.startswith(prefix):
                # Check if action words follow the QA prefix
                rest = msg[len(prefix) :].strip()
                action_words = (
                    "fix",
                    "create",
                    "write",
                    "edit",
                    "refactor",
                    "implement",
                    "update",
                    "delete",
                    "build",
                    "deploy",
                    "run",
                    "test",
                    "debug",
                )
                rest_words = set(rest.split())
                if rest_words.intersection(action_words):
                    return (True, 0.5)  # QA prefix but action words — ambiguous
                if codebase_context:
                    return (False, 0.5)
                return (True, 0.9)

        # Action-heavy messages — high confidence NOT Q&A
        action_indicators = (
            "fix",
            "create",
            "write",
            "edit",
            "refactor",
            "implement",
            "update",
            "delete",
            "build",
            "deploy",
            "run",
            "test",
            "debug",
            "install",
            "configure",
            "setup",
            "migrate",
        )
        words = set(msg.split())
        action_count = len(words.intersection(action_indicators))
        if action_count >= 2:
            return (False, 0.95)
        if action_count == 1:
            return (False, 0.8)

        # No strong signals — default to needs-tools with low confidence
        return (False, 0.6)

    @staticmethod
    def _is_question_only(message: str) -> bool:
        """Detect messages that are pure Q&A and unlikely to need tools.

        Backward-compatible wrapper around _is_question_only_scored().
        """
        is_qa, _ = TurnExecutor._is_question_only_scored(message)
        return is_qa


__all__ = [
    "TurnExecutor",
]
