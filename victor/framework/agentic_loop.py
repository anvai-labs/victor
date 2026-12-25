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

"""Agentic Loop - High-level task lifecycle orchestration.

This module provides a PERCEIVE -> PLAN -> ACT -> EVALUATE -> DECIDE loop
that sits ABOVE the AgentOrchestrator/TurnExecutor layer:

    AgenticLoop (this module)     -- task lifecycle: what to do, is it done?
        └── AgentOrchestrator     -- single-turn execution: LLM call + tools

AgenticLoop owns:
  - Intent perception (ActionIntent + TaskAnalyzer)
  - Execution planning (PlanningCoordinator)
  - Quality evaluation (EvaluationNode, FulfillmentDetector)
  - Adaptive iteration (plateau detection, convergence, extension)
  - Progress tracking (SubSearch intermediate rewards)

AgentOrchestrator owns:
  - LLM provider calls and tool execution
  - Token/context management
  - Provider failover and retry

Design Principle: INTEGRATE existing components, don't build new ones.

Based on research from:
- arXiv:2604.07415 - SubSearch (intermediate rewards / progress tracking)
- arXiv:2604.01681 - Fast-Slow Architecture (adaptive iterations)
- arXiv:2604.00445 - Truth-Aligned Uncertainty (calibrated confidence)

Example:
    from victor.framework.agentic_loop import AgenticLoop

    loop = AgenticLoop(
        orchestrator=orchestrator,
        memory_coordinator=memory,
        max_iterations=5,
    )

    result = await loop.run(
        query="Fix the authentication bug",
        context={"project": "myapp"}
    )
"""

from __future__ import annotations

from victor.core.errors import ProviderPolicyError, is_terminal_agent_error
from victor.framework.agentic_loop_executor import AgenticLoopExecutor

import inspect
import logging
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import (
    Any,
    AsyncIterator,
    Awaitable,
    Callable,
    Dict,
    List,
    Literal,
    Optional,
    Protocol,
    Set,
    Tuple,
    Union,
    TYPE_CHECKING,
)

from victor.core.async_utils import aclosing_if_supported
from victor.agent.action_authorizer import ActionIntent
from victor.framework.agentic_graph.streaming_act import StreamingActBridge
from victor.framework.agentic_graph.turn_record import (
    TURN_RECORD_SCHEMA_VERSION,
    TurnRecord,
    TurnRecordChannel,
)
from victor.agent.turn_policy import (
    FulfillmentCriteriaBuilder,
    NudgePolicy,
    SpinDetector,
    SpinState,
    TurnDecision,
    TurnEvaluationController,
    TurnObservation,
)
from victor.agent.topology_grounder import TopologyGrounder
from victor.agent.topology_planning import TopologyPlanningMixin
from victor.agent.topology_selector import TopologySelector
from victor.agent.topology_telemetry import (
    build_topology_telemetry_event,
    emit_topology_telemetry_event,
)
from victor.core.shared_types import TaskPhase
from victor.framework.evaluation_nodes import (
    EvaluationDecision,
    EvaluationResult,
)
from victor.framework import response_classification
from victor.framework.fulfillment import FulfillmentDetector, TaskType
from victor.framework.perception_integration import Perception, PerceptionIntegration
from victor.framework.runtime_evaluation_policy import RuntimeEvaluationPolicy
from victor.framework.capabilities.task_hints import TaskTypeHintCapabilityProvider
from victor.agent.paradigm_router import get_paradigm_router
from victor.framework.enhanced_completion_evaluation import EnhancedCompletionEvaluator
from victor.providers.base import StreamChunk

# StateGraph-backed agentic-loop executor.
# Imported lazily to avoid circular dependencies at module import time.
_AgenticLoopGraphExecutor = None

logger = logging.getLogger(__name__)

# Terminal-outcome metadata key carrying a post-loop recovery request from
# run_streaming() to its consumer (StreamingChatExecutor.run_unified).
POST_LOOP_RECOVERY_KEY = "agentic_loop_recovery"

from victor.core.runtime_context import (
    LEGACY_TOPOLOGY_OVERRIDES_STATE_KEY,
    RUNTIME_CONTEXT_OVERRIDES_STATE_KEY,
    collect_runtime_context_overrides,
    merge_runtime_context_overrides,
)

# =============================================================================
# Enums for Agentic Loop Decisions
# =============================================================================


class AdaptiveTerminationDecision(str, Enum):
    """Decision for adaptive termination in agentic loop.

    Inspired by Fast-Slow Architecture (arXiv:2604.01681):
    - "Fast" exit on detected plateau (no progress)
    - "Slow" extension when near completion
    """

    PLATEAU = "plateau"  # Exit early, no progress detected
    EXTEND = "extend"  # Grant more iterations, near completion


# Type alias for backward compatibility
_AdaptiveTerminationDecisionLiteral = Literal["plateau", "extend"]


@dataclass
class StreamingTurnOutcome:
    """Carries the ``TurnResult`` produced by one streaming ACT turn (FEP-0007 Addendum A).

    ``run_streaming``'s ACT is an async generator (it yields ``StreamChunk``s), so it can't
    return a value: the streaming ACT port writes the turn's ``TurnResult`` here for the shared
    EVALUATE phase to consume — the same primitive the buffered ACT (``_act``) produces.
    """

    turn_result: Any = None


class StreamingActProvider(Protocol):
    """Framework-side streaming ACT seam driven by ``AgenticLoop.run_streaming`` (FEP-0007
    Addendum A).

    The streaming counterpart of the buffered ACT (``turn_executor.execute_turn``): given this
    turn's perception/plan/state, run the provider + emit + tool sub-steps, yield ``StreamChunk``s
    for live delivery, and write the produced ``TurnResult`` to ``outcome``. Letting the loop
    depend on this narrow seam keeps PERCEIVE/PLAN/EVALUATE/DECIDE shared while the I/O shape
    differs only in ACT. The concrete implementation — an adapter over the service-layer
    ``StreamingChatExecutor.execute_turn_streaming`` (``StreamingActAdapter``) — is wired at the
    FEP-0007 step-3 cutover: ``StreamingChatExecutor.run_unified`` builds the loop with this
    adapter, making ``run_streaming`` the live streaming loop body.
    """

    def stream_turn_act(
        self,
        *,
        query: str,
        state: Dict[str, Any],
        perception: Any,
        plan: Any,
        turn_index: int,
        outcome: StreamingTurnOutcome,
    ) -> AsyncIterator[StreamChunk]:
        """Run one streaming turn's ACT, yielding chunks and writing the ``TurnResult``."""
        ...


if TYPE_CHECKING:
    from victor.agent.services.turn_execution_runtime import (
        TurnExecutor,
        TurnResult,
    )
    from victor.framework.loop_state import LoopState
    from victor.framework.run_config import RunConfig
    from victor.storage.memory.unified import UnifiedMemoryCoordinator
    from victor.framework.verification import VerificationResult


@dataclass
class PlanningGateConfig:
    """Configuration for PlanningGate thresholds.

    Consolidates the two formerly-inconsistent query-length thresholds:
    - ``short_query_threshold`` (was hardcoded ``50`` at line 291)
    - ``learned_threshold_default`` (was hardcoded ``60`` as the ``or 60`` fallback)

    Both had the same semantic (short query → skip LLM planning) but different
    values, meaning the routing-hint override only applied to the 50-60 band.
    Now both read from this config, making the behavior explicit and testable.
    """

    enabled: bool = True
    short_query_threshold: int = 50
    learned_threshold_default: int = 60


class PlanningGate:
    """Fast-Slow Planning Gate for skipping LLM planning on simple tasks.

    Based on arXiv:2604.01681 - Fast-Slow Architecture for Agentic Systems.
    Uses rule-based heuristics to determine if LLM planning is necessary or if
    direct execution fast-path would suffice.

    This reduces LLM calls by 30%+ for simple, straightforward tasks.
    """

    # Patterns that can be handled without LLM planning (fast-path)
    FAST_PATTERNS = {
        "create_simple": True,  # Just write the file
        "action": True,  # Just execute the command
        "search": True,  # Just run the search
        "quick_question": True,  # Direct answer needed
    }

    def __init__(
        self,
        enabled: bool = True,
        config: "Optional[PlanningGateConfig]" = None,
    ):
        """Initialize the planning gate.

        Args:
            enabled: Whether the gate is enabled (for feature flagging)
            config: Optional PlanningGateConfig; defaults to PlanningGateConfig().
        """
        self._config = config if config is not None else PlanningGateConfig(enabled=enabled)
        self.enabled = self._config.enabled
        # Thread safety: protect counters from concurrent corruption
        import threading

        self._counter_lock = threading.Lock()
        self._fast_path_count = 0
        self._total_decisions = 0
        self._forced_slow_path_count = 0
        self._learned_fast_path_count = 0

    def should_use_llm_planning(
        self,
        task_type: str,
        tool_budget: int,
        query_complexity: Optional[float] = None,
        query_length: int = 0,
        context: Optional[Dict[str, Any]] = None,
        skip_planning: bool = False,
        routing_hints: Optional[Dict[str, Any]] = None,
    ) -> bool:
        """Determine if LLM planning is needed or if rule-based fast-path suffices.

        Args:
            task_type: Detected task type (e.g., "create_simple", "edit")
            tool_budget: Number of tools allowed for this task
            query_complexity: Optional complexity score (0-1, lower is simpler)
            query_length: Length of query in characters
            context: Optional execution context
            skip_planning: Task type hint flag to skip planning
            routing_hints: Optional learned runtime hints that may override heuristics

        Returns:
            False if task can proceed without LLM planning (fast-path)
            True if LLM planning is recommended (slow-path)
        """
        self._total_decisions += 1

        if not self.enabled:
            return True  # Gate disabled, always use LLM planning

        query_lower = context.get("query", "").lower() if context else ""
        # PERF-1: Pre-compiled regex for O(1) keyword matching instead of O(n*m) substring scans
        if not hasattr(self, "_ACTION_RE"):
            import re

            self._ACTION_RE = re.compile(
                r"\b(?:run|execute|create|write|delete|list|show|get|find|search)\b"
            )
        has_action_keyword = bool(self._ACTION_RE.search(query_lower))

        # EDGE-3: Force slow path for empty queries to prevent incorrect fast-pathing
        if not query_lower:
            has_action_keyword = False

        if isinstance(routing_hints, dict) and routing_hints.get("planning_force_llm"):
            reason = str(routing_hints.get("planning_force_reason") or "runtime_feedback")
            logger.info(
                f"[PlanningGate] Slow-path override: task_type={task_type} "
                f"reason={reason} (forces LLM planning)"
            )
            self._forced_slow_path_count += 1
            return True

        # Fast Pattern 0: Task type hint explicitly requests skip planning
        if skip_planning:
            logger.info(
                f"[PlanningGate] Fast-path: task_type={task_type} "
                f"skip_planning=True (from TaskTypeHint, skips LLM planning)"
            )
            self._fast_path_count += 1
            return False  # Skip LLM planning

        if isinstance(routing_hints, dict) and routing_hints.get("planning_prefer_fast_path"):
            tuned_tool_budget = max(
                1,
                int(routing_hints.get("planning_fast_path_tool_budget_limit") or 4),
            )
            tuned_query_length = max(
                1,
                int(
                    routing_hints.get("planning_fast_path_query_length_limit")
                    or self._config.learned_threshold_default
                ),
            )
            tuned_complexity = float(
                routing_hints.get("planning_fast_path_complexity_threshold") or 0.3
            )
            reason = str(routing_hints.get("planning_prefer_reason") or "runtime_feedback")
            if task_type in self.FAST_PATTERNS and tool_budget <= tuned_tool_budget:
                logger.info(
                    f"[PlanningGate] Learned fast-path override: task_type={task_type} "
                    f"reason={reason}"
                )
                self._fast_path_count += 1
                self._learned_fast_path_count += 1
                return False
            if (
                query_complexity is not None
                and query_complexity <= tuned_complexity
                and tool_budget <= tuned_tool_budget
            ):
                logger.info(
                    f"[PlanningGate] Learned fast-path override: "
                    f"query_complexity={query_complexity:.2f} reason={reason}"
                )
                self._fast_path_count += 1
                self._learned_fast_path_count += 1
                return False
            if (
                query_length > 0
                and query_length <= tuned_query_length
                and has_action_keyword
                and tool_budget <= tuned_tool_budget
            ):
                logger.info(
                    f"[PlanningGate] Learned fast-path override: short action query "
                    f"(length={query_length}) reason={reason}"
                )
                self._fast_path_count += 1
                self._learned_fast_path_count += 1
                return False

        # Fast Pattern 1: Simple task types with low tool budget
        if task_type in self.FAST_PATTERNS and tool_budget <= 3:
            logger.info(
                f"[PlanningGate] Fast-path: task_type={task_type}, "
                f"tool_budget={tool_budget} (skips LLM planning)"
            )
            self._fast_path_count += 1
            return False  # Skip LLM planning

        # Fast Pattern 2: Low query complexity (if provided)
        if query_complexity is not None and query_complexity < 0.3:
            logger.info(
                f"[PlanningGate] Fast-path: query_complexity={query_complexity:.2f} "
                f"(skips LLM planning)"
            )
            self._fast_path_count += 1
            return False  # Skip LLM planning

        # Fast Pattern 3: Short, direct queries
        if query_length > 0 and query_length < self._config.short_query_threshold:
            if has_action_keyword:
                logger.info(
                    f"[PlanningGate] Fast-path: short action query "
                    f"(length={query_length}, skips LLM planning)"
                )
                self._fast_path_count += 1
                return False  # Skip LLM planning

        # Default: Use LLM planning (slow-path)
        logger.debug(
            f"[PlanningGate] Slow-path: task_type={task_type}, "
            f"tool_budget={tool_budget} (uses LLM planning)"
        )
        return True

    def get_statistics(self) -> Dict[str, Any]:
        """Get statistics about gate decisions.

        Returns:
            Dict with fast_path_count, total_decisions, fast_path_percentage
        """
        fast_path_pct = (
            (self._fast_path_count / self._total_decisions * 100)
            if self._total_decisions > 0
            else 0.0
        )
        return {
            "fast_path_count": self._fast_path_count,
            "forced_slow_path_count": self._forced_slow_path_count,
            "learned_fast_path_count": self._learned_fast_path_count,
            "total_decisions": self._total_decisions,
            "fast_path_percentage": fast_path_pct,
        }


class LoopStage(Enum):
    """Stages in the agentic loop."""

    PERCEIVE = "perceive"
    PLAN = "plan"
    ACT = "act"
    EVALUATE = "evaluate"
    DECIDE = "decide"
    COMPLETE = "complete"


@dataclass
class LoopIteration:
    """Single iteration in the agentic loop.

    Attributes:
        iteration: Iteration number
        stage: Current stage
        perception: Perception result
        plan: Generated plan
        action_result: Result from action execution
        evaluation: Evaluation result
        fulfillment: Fulfillment check result
        timestamp: When iteration occurred
    """

    iteration: int
    stage: LoopStage
    perception: Optional[Perception] = None
    plan: Optional[Any] = None
    action_result: Optional[Any] = None
    evaluation: Optional[EvaluationResult] = None
    fulfillment: Optional[Any] = None
    timestamp: datetime = field(default_factory=lambda: datetime.now(tz=timezone.utc))

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "iteration": self.iteration,
            "stage": self.stage.value,
            "perception": self.perception.to_dict() if self.perception else None,
            "evaluation": (
                {
                    "decision": str(self.evaluation.decision),
                    "score": self.evaluation.score,
                    "reason": self.evaluation.reason,
                }
                if self.evaluation
                else None
            ),
            "timestamp": self.timestamp.isoformat(),
        }


@dataclass
class LoopResult:
    """Final result from agentic loop execution.

    Attributes:
        success: Whether loop completed successfully
        iterations: All iterations
        final_state: Final state
        total_duration: Total execution time
        metadata: Additional metadata
    """

    success: bool
    iterations: List[LoopIteration]
    final_state: Dict[str, Any]
    total_duration: float
    metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def paused(self) -> bool:
        """The run stopped at a graph boundary and can resume (FEP-0032/FOU-D4).

        Backed by ``metadata["paused"]`` ({thread_id, next_node}); a pause
        without a thread id is not surfaced (unresumable claims are noise).
        """
        info = self.metadata.get("paused")
        return isinstance(info, dict) and bool(info.get("thread_id"))

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "success": self.success,
            "iterations_count": len(self.iterations),
            "total_duration": self.total_duration,
            "final_state": self.final_state,
            "metadata": self.metadata,
        }


@dataclass
class AgenticLoopConfig:
    """Typed configuration for AgenticLoop, replacing Dict[str, Any] magic-key access.

    Defaults reproduce the original .get(key, default) behavior exactly so that
    existing callers passing dicts or None continue to work via from_dict().
    """

    disable_enhanced_completion: bool = False
    enable_requirement_validation: bool = True
    enable_completion_scoring: bool = True
    enable_context_keywords: bool = True
    enable_calibrated_completion: Optional[bool] = None
    # Completion strategy (ADR-009): "enhanced" (default) | "rubric" | "hybrid" | "legacy".
    # A strategy setting, not a feature flag. Default "enhanced" → zero behavior change until the
    # rubric path is proven to match-or-beat on the A/B + judge-α gate.
    completion_strategy: str = "enhanced"
    # Effect-grounded completion gate (ADR-010 / EVR-4): COMPLETE requires a verifiable effect
    # (workspace delta, verified check, or grounded claim) or is downgraded to RETRY. Opt-in,
    # default off per the flag-graduation policy; a strict no-op when disabled.
    enable_effect_gate: bool = False
    effect_gate_max_downgrades: int = 2
    enable_criteria_gate: bool = False
    criteria_gate_max_downgrades: int = 2
    # Online per-turn auditor (EVR-6 / FEP-0008 Phase C): a continue/alarm check that downgrades a
    # degenerate COMPLETE to RETRY. Opt-in, default off; a strict no-op when disabled.
    enable_per_turn_auditor: bool = False
    per_turn_auditor_max_alarms: int = 2
    enable_planning_gate: bool = True
    enable_paradigm_router: bool = True
    enable_topology_routing: bool = True
    planning_gate: "PlanningGateConfig" = field(default_factory=lambda: PlanningGateConfig())
    # Loop spin guards (per-run). total_timeout: cooperative elapsed deadline for
    # buffered/token-streamed runs; None (default) = off/unchanged. On breach the
    # run terminates with a FAIL result instead of spinning. perception_backstop_factor:
    # checked between iterations for runaway perception counts. Awaited cleanup can
    # exceed the deadline; cancellation does not prove remote effects stopped.
    total_timeout: Optional[float] = None
    perception_backstop_factor: int = 8
    extra_config: Dict[str, Any] = field(default_factory=dict)
    executor: AgenticLoopExecutor = AgenticLoopExecutor.AUTO

    def __post_init__(self) -> None:
        self.executor = AgenticLoopExecutor.parse(self.executor)

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "AgenticLoopConfig":
        """Backward-compatible factory from a legacy Dict[str, Any] config.

        Known keys populate typed fields; unknown keys are preserved in
        extra_config so downstream consumers (e.g. RuntimeEvaluationPolicy)
        still receive them.
        """
        import dataclasses

        known = {f.name for f in dataclasses.fields(cls)}
        known_vals = {k: v for k, v in d.items() if k in known}
        extra = {k: v for k, v in d.items() if k not in known}
        return cls(**known_vals, extra_config=extra)


@dataclass(frozen=True)
class TurnEvaluationOutcome:
    """One completed turn's evaluation and controller decision."""

    evaluation: EvaluationResult
    turn_decision: TurnDecision


_UNSET_INTENT: Any = object()


def _add_event(state: Dict[str, Any], key: str, event: Dict[str, Any]) -> None:
    """Record ``event`` in a new list under ``key``. The list ``state`` holds may belong
    to the caller's run context, or to a graph state, which is a value object."""
    state[key] = [*(state.get(key) or []), event]


@dataclass
class _GraphEvaluatorAdapter:
    """Adapt the loop's shared evaluation seam to the graph dependency contract."""

    _evaluate: Any
    _live_action_result: Any = None

    async def evaluate(
        self,
        perception: Any,
        action_result: Any,
        state: Dict[str, Any],
    ) -> Any:
        live_resolver = self._live_action_result
        if callable(live_resolver):
            live_action_result = live_resolver()
            if live_action_result is not None:
                action_result = live_action_result
        return await self._evaluate(perception, action_result, state)


class AgenticLoop(TopologyPlanningMixin):
    """Complete agentic loop integrating existing Victor components.

    Components:
    - PerceptionIntegration: Uses ActionIntent + TaskAnalyzer
    - PlanningCoordinator: Uses existing SkillPlanner + ToolPlanner
    - StateGraph: Extended with EvaluationNode
    - FulfillmentDetector: Task completion detection

    Loop Flow:
    1. PERCEIVE: Understand user intent
    2. PLAN: Generate execution plan
    3. ACT: Execute plan with tools/agents
    4. EVALUATE: Check progress and quality
    5. DECIDE: Continue, retry, or complete
    6. Repeat until complete or max iterations

    Example:
        loop = AgenticLoop(
            orchestrator=orchestrator,
            memory_coordinator=memory,
        )

        result = await loop.run(
            query="Add user authentication",
            context={"project": "myapp"}
        )

        print(f"Success: {result.success}")
        print(f"Iterations: {len(result.iterations)}")
    """

    def __init__(
        self,
        orchestrator: Optional[Any] = None,  # PlanningContextProtocol
        turn_executor: Optional["TurnExecutor"] = None,
        memory_coordinator: Optional["UnifiedMemoryCoordinator"] = None,
        runtime_intelligence: Optional[Any] = None,
        max_iterations: int = 50,  # 5x'd 2026-10-31: agents run longer autonomous sessions
        enable_fulfillment_check: bool = True,
        enable_adaptive_iterations: bool = True,
        plateau_window: int = 3,
        plateau_tolerance: float = 0.02,
        exploration_settings: Optional[Any] = None,
        config: "Union[AgenticLoopConfig, Dict[str, Any], None]" = None,
        streaming_act_port: Optional["StreamingActProvider"] = None,
        execution_context: Optional[Any] = None,
        rubric_complete_fn: Optional[Callable[[str], Awaitable[str]]] = None,
        verifier: Optional[Any] = None,
        max_verify_retries: int = 0,
        per_turn_judge: Optional[Any] = None,
    ):
        """Initialize agentic loop.

        Args:
            orchestrator: Victor orchestrator (used for planning + fallback)
            turn_executor: TurnExecutor for single-turn execution.
                If provided, AgenticLoop calls execute_turn() directly
                (one LLM call per iteration). If None, falls back to
                orchestrator.chat() (which runs its own multi-turn loop).
            memory_coordinator: Optional unified memory for context retrieval
            runtime_intelligence: Optional canonical runtime-intelligence service
            max_iterations: Maximum loop iterations (can be adapted at runtime)
            enable_fulfillment_check: Whether to check task fulfillment
            enable_adaptive_iterations: Allow early exit on plateau / extension
                on near-completion (Fast-Slow Architecture, arXiv:2604.01681)
            plateau_window: Iterations to check for progress plateau
            plateau_tolerance: Min score delta to not be a plateau
            config: Additional configuration
        """
        self.orchestrator = orchestrator
        self.turn_executor = turn_executor
        # FOU-D5f: the chat streaming surface constructs the loop with
        # orchestrator=None; the StateGraph executor still needs the runtime
        # execution context (services/session), which the surface passes here.
        self.execution_context_override = execution_context
        self.memory_coordinator = memory_coordinator
        # FEP-0007 Addendum A: the streaming ACT seam run_streaming() drives. None until
        # wired at cutover, at which point run_streaming becomes the live UI loop body.
        self.streaming_act_port = streaming_act_port
        # FEP-0018: framework verification hook. When set, the loop verifies the
        # agent's work after COMPLETE and re-enters on failure (bounded retries).
        self._verifier = verifier
        self._max_verify_retries = max_verify_retries
        self._verify_retries = 0
        # The settings of the current or latest run; None before the first.
        self.run_config: Optional[RunConfig] = None
        self._graph_evaluation_state: Dict[str, Any] = {}
        # The caller's keys in it, and which of them still lack what its context gives.
        self._graph_criteria: Set[str] = set()
        self._graph_marker: Optional[str] = None
        self._graph_continued: Set[str] = set()
        # FEP-0019 Phase 3: proactive LSP context injection. The flag is read off
        # the turn_executor (set by Agent.create from SessionConfig.lsp_perception)
        # so neither AgenticLoop construction site needs a new param.
        self._lsp_context_enabled = bool(getattr(turn_executor, "_lsp_context_enabled", False))
        self._last_lsp_signature: Optional[str] = None
        self.max_iterations = max_iterations
        self.enable_fulfillment_check = enable_fulfillment_check
        self.enable_adaptive_iterations = enable_adaptive_iterations
        self.plateau_window = plateau_window
        self.plateau_tolerance = plateau_tolerance
        # Normalize config to typed AgenticLoopConfig; accept dict or None for backward compat.
        if isinstance(config, AgenticLoopConfig):
            self.config: AgenticLoopConfig = config
        elif isinstance(config, dict):
            self.config = AgenticLoopConfig.from_dict(config)
        else:
            self.config = AgenticLoopConfig()
        _policy_config: Dict[str, Any] = {
            "disable_enhanced_completion": self.config.disable_enhanced_completion,
            "enable_requirement_validation": self.config.enable_requirement_validation,
            "enable_completion_scoring": self.config.enable_completion_scoring,
            "enable_context_keywords": self.config.enable_context_keywords,
            "enable_calibrated_completion": self.config.enable_calibrated_completion,
            "enable_planning_gate": self.config.enable_planning_gate,
            "enable_paradigm_router": self.config.enable_paradigm_router,
            "enable_topology_routing": self.config.enable_topology_routing,
            **self.config.extra_config,
        }
        default_evaluation_policy = RuntimeEvaluationPolicy.from_config(_policy_config)

        # Progress tracking (SubSearch arXiv:2604.07415 intermediate rewards)
        self._progress_scores: List[float] = []

        # Velocity-aware completion tracking (Wave 3 — backslide prevention)
        self._score_history: List[float] = []

        # Shared turn policy (consistent between batch and streaming paths)
        self.spin_detector = SpinDetector()
        self.nudge_policy = NudgePolicy()
        self.criteria_builder = FulfillmentCriteriaBuilder()
        # Shared per-turn content-repetition + nudge decision (also used by the streaming loop).
        # Plateau stays owned by this loop's _check_adaptive_termination (FAIL/extend), so the
        # controller's plateau-nudge is disabled here to preserve current behavior.
        self.turn_evaluation_controller = TurnEvaluationController.from_exploration_settings(
            exploration_settings,
            spin_detector=self.spin_detector,
            nudge_policy=self.nudge_policy,
            enable_plateau_nudge=False,
        )

        # Initialize canonical runtime intelligence boundary
        if runtime_intelligence is None:
            from victor.agent.services.runtime_intelligence import (
                RuntimeIntelligenceService,
            )

            import dataclasses

            _perception_config = {
                **dataclasses.asdict(self.config),
                **self.config.extra_config,
            }
            runtime_intelligence = RuntimeIntelligenceService(
                perception_integration=PerceptionIntegration(
                    memory_coordinator=memory_coordinator,
                    config=_perception_config,
                ),
                evaluation_policy=default_evaluation_policy,
            )
        self.runtime_intelligence = runtime_intelligence
        resolved_policy = getattr(self.runtime_intelligence, "evaluation_policy", None)
        if not isinstance(resolved_policy, RuntimeEvaluationPolicy):
            resolved_policy = default_evaluation_policy
        self._evaluation_policy = resolved_policy
        self.perception = self.runtime_intelligence.perception_integration

        self.fulfillment = FulfillmentDetector() if enable_fulfillment_check else None

        # Initialize enhanced completion evaluator
        # ENABLED BY DEFAULT - use disable_enhanced_completion setting to opt-out if needed
        self.enhanced_completion_evaluator = None
        if not self.config.disable_enhanced_completion:
            self.enhanced_completion_evaluator = EnhancedCompletionEvaluator(
                enable_requirement_validation=self.config.enable_requirement_validation,
                enable_completion_scoring=self.config.enable_completion_scoring,
                enable_context_keywords=self.config.enable_context_keywords,
                enable_calibrated_completion=self.config.enable_calibrated_completion,
                evaluation_policy=self._evaluation_policy,
            )
            logger.info(
                "[EnhancedCompletion] ENABLED by default - requirement-driven completion detection active (use disable_enhanced_completion=True to opt-out)"
            )
        else:
            logger.warning(
                "[EnhancedCompletion] DISABLED via config - using legacy completion detection"
            )

        # Rubric-based completion (ADR-009 / EVR-3) — opt-in via completion_strategy in
        # {"rubric","hybrid"}. Default "enhanced" leaves this None (zero behavior change).
        #
        # ADR-011 fallback contract (flag-graduation policy): rubric completion is trusted
        # ONLY with a calibrated LLM judge. The no-LLM HeuristicRubricJudge scored
        # Krippendorff α=−0.092 in calibration (benchmarks/judge_calibration/FINDINGS.md) —
        # worse than the enhanced baseline — so when no rubric_complete_fn is injected we do
        # NOT silently fall back to it; we leave the evaluator None, which the completion
        # cascade treats as "defer to enhanced". The caller must inject a judge backed by a
        # calibrated model (gemma4:31b α=0.865 on real trajectories, or llama3.3:70b α=1.000
        # — the run-11 / run-10 gate-passers).
        self.rubric_completion_evaluator = self._build_rubric_evaluator(
            self.config.completion_strategy, rubric_complete_fn
        )

        # Effect-grounded completion gate (ADR-010 / EVR-4) — opt-in via enable_effect_gate,
        # default off. Wraps the EVALUATE seam (record → _evaluate_core → apply) so every
        # completion strategy shares the same effect precondition; strict no-op when disabled.
        from victor.framework.effect_gate import EffectGate, EffectGateConfig
        from victor.framework.criteria_gate import CriteriaGate, CriteriaGateConfig

        self.effect_gate = EffectGate(
            EffectGateConfig(
                enabled=self.config.enable_effect_gate,
                max_downgrades=self.config.effect_gate_max_downgrades,
            ),
            workspace_resolver=self._resolve_workspace,
        )
        # Caller-declared completion criteria gate (FEP-0043) — opt-in via
        # enable_criteria_gate, default off. Third post-filter on the same
        # EVALUATE seam: downgrades an ungrounded COMPLETE to RETRY while
        # caller-declared minimums (run-context criteria) are unmet.
        self.criteria_gate = CriteriaGate(
            CriteriaGateConfig(
                enabled=self.config.enable_criteria_gate,
                max_downgrades=max(0, int(self.config.criteria_gate_max_downgrades)),
            )
        )

        # Online per-turn auditor (EVR-6 / FEP-0008 Phase C) — opt-in via enable_per_turn_auditor,
        # default off. A second post-filter on the same EVALUATE seam that downgrades a degenerate
        # COMPLETE to RETRY; strict no-op when disabled.
        from victor.framework.per_turn_auditor import PerTurnAuditor, PerTurnAuditorConfig

        self.per_turn_auditor = PerTurnAuditor(
            PerTurnAuditorConfig(
                enabled=self.config.enable_per_turn_auditor,
                max_alarms=self.config.per_turn_auditor_max_alarms,
            ),
            judge=per_turn_judge,
        )

        # Initialize planning gate for fast-slow architecture
        self.planning_gate = PlanningGate(enabled=self.config.enable_planning_gate)

        # Initialize task hint provider for enhanced task type hints
        self._task_hint_provider = TaskTypeHintCapabilityProvider()

        # Initialize paradigm router for model selection (arXiv:2604.06753)
        self.paradigm_router = get_paradigm_router()
        self.paradigm_router.enabled = self.config.enable_paradigm_router
        self._topology_enabled = self.config.enable_topology_routing
        self._topology_selector = TopologySelector()
        self._topology_grounder = TopologyGrounder()

        # Try to extract turn_executor from orchestrator if not provided
        if self.turn_executor is None and hasattr(orchestrator, "turn_executor"):
            self.turn_executor = orchestrator.turn_executor

        mode = "single-turn" if self.turn_executor else "orchestrator-fallback"
        logger.info(
            f"AgenticLoop initialized "
            f"(mode={mode}, max_iterations={max_iterations}, "
            f"adaptive={enable_adaptive_iterations}, "
            f"fulfillment={enable_fulfillment_check})"
        )

    async def _analyze_turn(
        self,
        query: str,
        context: Optional[Dict[str, Any]] = None,
        conversation_history: Optional[List[Dict[str, Any]]] = None,
    ) -> Perception:
        """Analyze a turn through the canonical runtime-intelligence service."""
        snapshot = await self.runtime_intelligence.analyze_turn(
            query,
            context=context,
            conversation_history=conversation_history,
        )
        if snapshot.perception is not None:
            return snapshot.perception
        raise RuntimeError("Runtime intelligence did not produce a perception snapshot")

    def _start_run(self) -> None:
        """Fix the settings this run decides with (FEP-0052).

        Called once at the start of a run. A verification retry belongs to the same run.
        """
        from victor.framework.run_config import RunConfig

        self.run_config = RunConfig.of(self)

    def _reset_run_state(self) -> None:
        """Reset run-owned evaluation state for buffered and token-streamed execution.

        A new run and a run continued from an empty saved state start the same way, so the
        reset restores ``LoopState.empty()``.
        """
        from victor.framework.loop_state import LoopState

        self.restore_loop_state(LoopState.empty())

    def snapshot_loop_state(self) -> LoopState:
        """Copy what the loop itself remembers about the current run, as plain data.

        That is the turn decision's memory, the three gates, the collected criteria, the
        loop's own counters and what evaluation added to the graph's state; not the rest of
        the run's state (see :mod:`victor.framework.loop_state`). The copy does not change
        when the run goes on.
        """
        from victor.framework.loop_state import (
            LOOP_STATE_SCHEMA_VERSION,
            CriteriaGateHistory,
            LoopCounters,
            LoopState,
            RunEvidence,
        )

        # Like _evaluate, which works without the criteria gate on a loop built without one.
        criteria_gate = getattr(self, "criteria_gate", None)
        return LoopState(
            schema_version=LOOP_STATE_SCHEMA_VERSION,
            turn=self.turn_evaluation_controller.snapshot(),
            effect_gate=self.effect_gate.snapshot(),
            criteria_gate=(
                criteria_gate.snapshot() if criteria_gate is not None else CriteriaGateHistory()
            ),
            per_turn_auditor=self.per_turn_auditor.snapshot(),
            criteria_builder=self.criteria_builder.snapshot(),
            counters=LoopCounters(
                progress_scores=list(self._progress_scores),
                score_history=list(self._score_history),
                verify_retries=self._verify_retries,
                last_lsp_signature=self._last_lsp_signature,
            ),
            run_evidence=RunEvidence.of(
                self._graph_evaluation_state,
                criteria=self._graph_criteria,
                marker=self._graph_marker,
            ),
        )

    def restore_loop_state(self, state: LoopState) -> None:
        """Forget the current run and remember ``state`` instead.

        Thresholds and other configuration do not change. A disabled effect gate keeps
        nothing, as after its reset, so its saved section is dropped while the gate is off.
        Restoring does not touch the state a caller holds.
        """
        from victor.framework.loop_state import LoopState

        remembered = LoopState.model_validate(state)
        self.turn_evaluation_controller.restore(remembered.turn)
        self.criteria_builder.restore(remembered.criteria_builder)
        self.effect_gate.restore(remembered.effect_gate)
        criteria_gate = getattr(self, "criteria_gate", None)
        if criteria_gate is not None:
            criteria_gate.restore(remembered.criteria_gate)
        self.per_turn_auditor.restore(remembered.per_turn_auditor)
        self._progress_scores = list(remembered.counters.progress_scores)
        self._score_history = list(remembered.counters.score_history)
        self._verify_retries = remembered.counters.verify_retries  # FEP-0018: one count per run
        self._last_lsp_signature = remembered.counters.last_lsp_signature  # FEP-0019 Phase 3
        self._graph_evaluation_state = remembered.run_evidence.to_state()
        self._graph_criteria = {part.name for part in remembered.run_evidence.collected}
        self._graph_marker = remembered.run_evidence.completion_marker
        self._graph_continued = set(self._graph_criteria)

    async def evaluate_completed_turn(
        self,
        perception: Perception,
        action_result: Any,
        state: Dict[str, Any],
        *,
        iteration: int,
        max_iterations: Optional[int] = None,
        original_intent: Any = _UNSET_INTENT,
    ) -> TurnEvaluationOutcome:
        """Own every observation made after one completed ACT boundary.

        Buffered, token-streamed, and StateGraph execution all call this method. It alone
        records spin/ratchet and criteria evidence, applies evaluator and controller filters,
        guards COMPLETE with disposition/backslide, and enforces the run-owned deadline.
        Callers keep their genuinely different ACT I/O and publication behavior.
        """
        effective_max = self.max_iterations if max_iterations is None else max_iterations
        self._record_spin_and_ratchet(action_result)

        tool_results = getattr(action_result, "tool_results", None) or []
        if tool_results:
            for result in tool_results:
                if isinstance(result, dict):
                    self.criteria_builder.record_tool_result(result)
            from victor.framework.criteria_gate import mirror_criteria_state

            mirror_criteria_state(state, tool_results)
            if any(isinstance(result, dict) and result.get("success") for result in tool_results):
                state["_successful_tool_evidence"] = True

        evaluation = await self._evaluate(perception, action_result, state)
        self._progress_scores.append(evaluation.score)
        evaluation, turn_decision = self._apply_turn_controller(
            action_result,
            evaluation,
            state,
            iteration=iteration,
            max_iterations=effective_max,
            intent=(
                original_intent
                if original_intent is not _UNSET_INTENT
                else getattr(perception, "intent", None)
            ),
        )
        if evaluation.decision == EvaluationDecision.COMPLETE:
            evaluation = self._apply_turn_disposition(
                action_result,
                self._apply_backslide_guard(evaluation),
            )

        from victor.framework.loop.guards import current_guards

        guards = current_guards()
        if guards is not None:
            guards.enforce()
        return TurnEvaluationOutcome(evaluation=evaluation, turn_decision=turn_decision)

    async def run(
        self,
        query: str,
        context: Optional[Dict[str, Any]] = None,
        conversation_history: Optional[List[Dict[str, Any]]] = None,
    ) -> LoopResult:
        """Run the complete agentic loop.

        Args:
            query: User's natural language query
            context: Additional execution context
            conversation_history: Prior turns for multi-turn context

        Returns:
            LoopResult with all iterations and final state
        """
        import time

        self._start_run()
        # Phase 1 Consolidation: Use StateGraph-based executor when enabled
        from victor.framework.agentic_loop_executor import use_stategraph_executor

        if use_stategraph_executor(self.config.executor):
            if self.turn_executor is not None:
                self.turn_executor.require_supported_loop_executor(stategraph=True)
            # FOU-D5a: run-deadline parity with the legacy loop — the same
            # cooperative LoopGuards wrap the graph path from outside.
            from victor.framework.loop.guards import LoopGuards, LoopSpinError

            _sg_guards = LoopGuards(total_timeout=self.config.total_timeout)
            _turn_records = TurnRecordChannel()
            try:
                return await _sg_guards.run(
                    lambda: self._run_with_stategraph(
                        query=query,
                        context=context,
                        conversation_history=conversation_history,
                        turn_record_channel=_turn_records,
                    )
                )
            except LoopSpinError as spin:
                logger.warning("[AgenticLoop] stategraph run terminated by spin guard: %s", spin)
                action_result = _turn_records.latest_live
                if action_result is None:
                    record = _turn_records.latest
                    action_result = record.to_turn_result() if record is not None else None
                final_state: Dict[str, Any] = {"query": query}
                if action_result is not None:
                    final_state["action_result"] = action_result
                return LoopResult(
                    success=False,
                    iterations=[],
                    final_state=final_state,
                    total_duration=_sg_guards.total_elapsed(),
                    metadata={
                        "error": str(spin),
                        "terminated_by": "loop_spin_guard",
                        "iterations_completed": 0,
                    },
                )

        # Buffered and token-streamed drivers share the same cooperative guard.
        from victor.framework.loop.guards import LoopGuards, LoopSpinError

        _loop_guards = LoopGuards(total_timeout=self.config.total_timeout)
        # Legacy path: original while loop implementation
        start_time = time.time()
        iterations: List[LoopIteration] = []
        state: Dict[str, Any] = {"query": query, **(context or {})}
        self._reset_run_state()
        effective_max = self.max_iterations
        original_intent: Any = _UNSET_INTENT
        # FEP-0043: the criteria gate yields (COMPLETE stands) on the final
        # funded iteration, so a best-effort run always terminates with an
        # honest terminal report rather than a forced RETRY. Consolidation
        # PR 5: the marker write is folded into TerminationAuthority
        # (reset + one observe_iteration hook per loop iteration).
        from victor.framework.termination_authority import TerminationAuthority

        _termination_authority = TerminationAuthority.for_state(state)
        _termination_authority.reset_budget_marker(state)

        try:
            _loop_guards.enforce()
            # Semantic response cache check (arXiv:2508.07675)
            # Only on first query of a loop — multi-turn queries are session-specific
            _sem_cache = None
            from victor.core.feature_flags import FeatureFlag, is_feature_enabled

            # Cached prose does not establish that this workspace's artifacts verify.
            if getattr(self, "_verifier", None) is None and is_feature_enabled(
                FeatureFlag.USE_SEMANTIC_RESPONSE_CACHE
            ):
                try:
                    from victor.agent.semantic_response_cache import get_semantic_cache

                    _sem_cache = get_semantic_cache()
                    _cached = _sem_cache.get(query)
                    if _cached:
                        logger.info("[SemanticResponseCache] HIT — skipping LLM call")
                        _loop_guards.enforce()
                        return LoopResult(
                            success=True,
                            iterations=[],
                            final_state={"query": query, "response": _cached["response"]},
                            total_duration=time.time() - start_time,
                            metadata={
                                "source": "semantic_cache",
                                "similarity": _cached.get("similarity", 1.0),
                            },
                        )
                except LoopSpinError:
                    raise
                except Exception as _ce:
                    logger.debug(f"Semantic cache check skipped: {_ce}")
                    _sem_cache = None

            for i in range(1, effective_max + 1):
                _loop_guards.note_iteration()
                # FEP-0043: the criteria gate yields on the final funded
                # iteration (best-effort retention over forced RETRY) —
                # one TerminationAuthority hook per iteration (PR 5).
                _termination_authority.observe_iteration(state, i, effective_max)
                # Spin guards: cooperative deadline + between-iteration
                # perception backstop. Raises LoopSpinError → caught below → FAIL.
                # Default total_timeout=None = off (no behavior change).
                _loop_guards.enforce(
                    total_timeout=self.config.total_timeout,
                    effective_max=effective_max,
                    backstop_factor=self.config.perception_backstop_factor,
                )
                # FAST-SLOW PLANNING GATE (arXiv:2604.01681)
                # Check if LLM planning is needed or if rule-based fast-path suffices
                # This gate runs BEFORE PERCEIVE to potentially skip the planning stage
                use_llm_planning = True
                skip_reason = None

                if i == 1:  # Only check on first iteration
                    # Extract task information from perception or context
                    # We need to perceive first to get task_type, but we can shortcut
                    # For now, use heuristics from query and context
                    task_type = context.get("task_type", "unknown") if context else "unknown"
                    tool_budget = context.get("tool_budget", 10) if context else 10
                    planning_routing_hints: Dict[str, Any] = {}
                    structured_routing_policy = None

                    # Try to get query complexity from perception if available
                    # Otherwise use simple heuristics
                    query_complexity = None
                    if hasattr(self, "_last_perception"):
                        last_perc = self._last_perception
                        query_complexity = getattr(last_perc, "query_complexity", None)

                    # Extract execution parameters from TaskTypeHint if available
                    skip_planning = False
                    task_hint = None
                    if hasattr(self, "_task_hint_provider"):
                        task_hint = self._task_hint_provider.get_hint(task_type)
                        if task_hint:
                            skip_planning = getattr(task_hint, "skip_planning", False)
                            # Temperature is now resolved at the provider seam from state["task_type"]
                            # via the unified TemperatureResolver (ADR-013), which reads the same
                            # TaskTypeHint.temperature_override constant — no per-turn override here.

                    if hasattr(self.runtime_intelligence, "get_structured_routing_policy"):
                        structured_routing_policy = (
                            self.runtime_intelligence.get_structured_routing_policy(
                                query=query,
                                scope_context={
                                    **(context or {}),
                                    "task_type": task_type,
                                    "tool_budget": tool_budget,
                                },
                            )
                        )
                        if structured_routing_policy is not None and hasattr(
                            structured_routing_policy, "planning_context"
                        ):
                            resolved_planning_hints = structured_routing_policy.planning_context()
                            if isinstance(resolved_planning_hints, dict):
                                planning_routing_hints = resolved_planning_hints
                                state["_structured_routing_policy_obj"] = structured_routing_policy
                                if hasattr(structured_routing_policy, "to_dict"):
                                    serialized_policy = structured_routing_policy.to_dict()
                                    if isinstance(serialized_policy, dict):
                                        state["structured_routing_policy"] = serialized_policy
                    elif hasattr(self.runtime_intelligence, "get_planning_routing_context"):
                        planning_routing_hints = (
                            self.runtime_intelligence.get_planning_routing_context(
                                query=query,
                                scope_context={
                                    **(context or {}),
                                    "task_type": task_type,
                                    "tool_budget": tool_budget,
                                },
                            )
                        )
                    if planning_routing_hints:
                        state["planning_routing_hints"] = dict(planning_routing_hints)

                    # Check with planning gate
                    use_llm_planning = self.planning_gate.should_use_llm_planning(
                        task_type=task_type,
                        tool_budget=tool_budget,
                        query_complexity=query_complexity,
                        query_length=len(query),
                        context=({**context, "query": query} if context else {"query": query}),
                        skip_planning=skip_planning,  # Pass TaskTypeHint skip flag
                        routing_hints=planning_routing_hints,
                    )

                    # Get routing decision from paradigm router (arXiv:2604.06753)
                    routing_decision = self.paradigm_router.route(
                        task_type=task_type,
                        query=query,
                        history_length=(len(conversation_history) if conversation_history else 0),
                        query_complexity=query_complexity,
                        tool_budget=tool_budget,
                        context=context,
                    )

                    # Store routing decision in state for execution
                    state["routing_decision"] = routing_decision.to_dict()

                    # Update execution parameters based on routing decision
                    if routing_decision.skip_planning:
                        use_llm_planning = False  # Override planning gate
                        skip_reason = "paradigm_router"

                    planning_selection_policy = "default_llm_planning"
                    if planning_routing_hints.get("planning_force_llm"):
                        planning_selection_policy = "experiment_forced_slow_path"
                    elif not use_llm_planning and planning_routing_hints.get(
                        "planning_prefer_fast_path"
                    ):
                        planning_selection_policy = "heuristic_fast_path"
                    elif not use_llm_planning and skip_reason == "paradigm_router":
                        planning_selection_policy = "paradigm_router_fast_path"
                    elif not use_llm_planning and skip_planning:
                        planning_selection_policy = "task_hint_fast_path"
                    elif not use_llm_planning:
                        planning_selection_policy = "heuristic_fast_path"

                    _add_event(
                        state,
                        "planning_events",
                        {
                            "selection_policy": planning_selection_policy,
                            "used_llm_planning": bool(use_llm_planning),
                            "task_type": task_type,
                            "skip_reason": skip_reason,
                            "forced_by_runtime_feedback": bool(
                                planning_routing_hints.get("planning_force_llm")
                            ),
                            "force_reason": planning_routing_hints.get("planning_force_reason"),
                            "preference_reason": planning_routing_hints.get(
                                "planning_prefer_reason"
                            ),
                            "preferred_by_runtime_feedback": bool(
                                planning_routing_hints.get("planning_prefer_fast_path")
                            ),
                            "constraint_tags": list(
                                planning_routing_hints.get("planning_constraint_tags") or []
                            ),
                            "experiment_support": planning_routing_hints.get(
                                "planning_experiment_support"
                            ),
                        },
                    )

                    logger.info(
                        f"[Iteration {i}/{effective_max}] ROUTING: "
                        f"paradigm={routing_decision.paradigm.value}, "
                        f"model_tier={routing_decision.model_tier.value}, "
                        f"max_tokens={routing_decision.max_tokens}, "
                        f"confidence={routing_decision.confidence:.2f}"
                    )

                    if not use_llm_planning:
                        skip_reason = skip_reason or "fast_path"
                        logger.info(
                            f"[Iteration {i}/{effective_max}] FAST-PATH DETECTED: "
                            f"Skipping LLM planning, proceeding directly to execution"
                        )

                iteration = LoopIteration(iteration=i, stage=LoopStage.PERCEIVE)

                # PERCEIVE
                logger.info(f"[Iteration {i}/{effective_max}] PERCEIVE")
                perception = await _loop_guards.run(
                    lambda: self._analyze_turn(query, context, conversation_history)
                )
                iteration.perception = perception
                if i == 1:
                    original_intent = perception.intent
                self._last_perception = perception  # Cache for next iteration check

                # Update task_type from perception for more accurate gating
                state["perception"] = perception.to_dict()
                state["iteration"] = i
                if hasattr(perception, "task_analysis") and perception.task_analysis:
                    state["task_type"] = getattr(perception.task_analysis, "task_type", "unknown")

                # FEP-0019 Phase 3: proactively inject live LSP symbols + errors for
                # the files being edited, so generation matches the codebase first try.
                await _loop_guards.run(lambda: self._maybe_inject_lsp_context(state))

                # RESEARCH TASK PROGRESS REPORTING
                # Report progress every 10 iterations for research tasks
                if state.get("task_type") == "research" and i % 10 == 0:
                    progress = self._calculate_research_progress(i, effective_max)
                    phase = self._get_current_research_phase(state)
                    papers_found = self._count_papers_found(conversation_history)

                    logger.info(
                        f"📊 RESEARCH PROGRESS: {progress}% | "
                        f"Phase: {phase} | "
                        f"Papers found: {papers_found} | "
                        f"Iteration: {i}/{effective_max}"
                    )

                if i == 1:
                    topology_plan = await _loop_guards.run(
                        lambda: self._initialize_topology_plan(
                            query=query,
                            perception=perception,
                            state=state,
                            context=context,
                            conversation_history=conversation_history,
                        )
                    )
                    if topology_plan and topology_plan.iteration_budget is not None:
                        effective_max = min(
                            effective_max,
                            max(1, int(topology_plan.iteration_budget)),
                        )
                    if topology_plan is not None:
                        topology_preparation = await _loop_guards.run(
                            lambda: self._prepare_topology_runtime(
                                topology_plan=topology_plan,
                                query=query,
                                state=state,
                            )
                        )
                        if topology_preparation:
                            state["topology_preparation"] = topology_preparation
                    self._capture_provider_degradation_baseline(state)

                # Skip planning stage when fast-path routing chooses direct execution
                if not use_llm_planning:
                    logger.info(
                        f"[Iteration {i}/{effective_max}] SKIP PLAN "
                        f"(reason={skip_reason or 'fast_path'})"
                    )
                    plan = self._build_fast_path_plan(perception, state)
                    iteration.plan = plan
                    state["plan"] = plan
                else:
                    # PLAN (use existing PlanningCoordinator if available)
                    logger.info(f"[Iteration {i}/{effective_max}] PLAN")
                    plan = await _loop_guards.run(lambda: self._plan(perception, state))
                    iteration.plan = plan
                    state["plan"] = plan
                    # FEP-0041: detect a batch plan (sequential tool-call
                    # chain) and store the parsed form for the ACT step.
                    self._maybe_parse_batch_plan(state, plan)
                state["perception"] = perception.to_dict()

                # DETECT PHASE (for phase-aware context management)
                current_phase = self._detect_phase(i, state, perception)
                state["task_phase"] = current_phase
                logger.debug(f"[Iteration {i}/{effective_max}] Phase: {current_phase.value}")

                # RESEARCH TASK STAGE ENFORCEMENT
                # For research tasks, enforce stage transitions based on research phase
                if state.get("task_type") == "research":
                    from victor.core.shared_types import ConversationStage

                    research_phase = self._get_current_research_phase(state)
                    research_stages = {
                        "discover": (
                            ConversationStage.INITIAL,
                            ConversationStage.PLANNING,
                        ),
                        "search": (ConversationStage.READING,),
                        "analyze": (ConversationStage.ANALYSIS,),
                        "synthesize": (
                            ConversationStage.EXECUTION,
                            ConversationStage.VERIFICATION,
                        ),
                    }

                    target_stages = research_stages.get(research_phase, ())

                    # Get current stage from perception
                    current_stage = None
                    if hasattr(perception, "action_intent") and hasattr(
                        perception.action_intent, "stage"
                    ):
                        current_stage = perception.action_intent.stage

                    # Enforce stage transition if needed
                    if target_stages and current_stage not in target_stages:
                        target_stage = target_stages[0]
                        logger.info(
                            f"[Iteration {i}/{effective_max}] RESEARCH PHASE TRANSITION: "
                            f"{research_phase} → {target_stage.value}"
                        )
                        # Update stage in state (will be picked up by next iteration's perception)
                        state["target_stage"] = target_stage
                        # Update perception's action intent stage for this iteration
                        if hasattr(perception, "action_intent"):
                            perception.action_intent.stage = target_stage

                plan = state.get("plan")
                if plan is None:
                    # PLAN (use existing PlanningCoordinator if available)
                    logger.info(f"[Iteration {i}/{effective_max}] PLAN")
                    plan = await _loop_guards.run(lambda: self._plan(perception, state))
                    iteration.plan = plan
                    state["plan"] = plan

                # ACT
                logger.info(f"[Iteration {i}/{effective_max}] ACT")
                action_result = await _loop_guards.run(lambda: self._act(plan, state))
                iteration.action_result = action_result
                state["action_result"] = action_result

                # FEP-0023 Phase 1: record the turn onto the live SessionLedger
                # (populates the assembler's <SESSION_STATE>). No-op unless
                # USE_SESSION_LEDGER is enabled.
                self._populate_session_ledger(action_result, i)

                # EVALUATE
                logger.info(f"[Iteration {i}/{effective_max}] EVALUATE")
                turn_outcome = await _loop_guards.run(
                    lambda: self.evaluate_completed_turn(
                        perception,
                        action_result,
                        state,
                        iteration=i,
                        max_iterations=effective_max,
                        original_intent=original_intent,
                    )
                )
                evaluation = turn_outcome.evaluation
                iteration.evaluation = evaluation
                iteration.stage = LoopStage.EVALUATE
                turn_decision = turn_outcome.turn_decision

                # FULFILLMENT CHECK (optional)
                if self.enable_fulfillment_check:
                    logger.info(f"[Iteration {i}/{effective_max}] FULFILLMENT")
                    fulfillment = await _loop_guards.run(
                        lambda: self._check_fulfillment(perception, state)
                    )
                    iteration.fulfillment = fulfillment
                    state["fulfillment"] = fulfillment

                # ADAPTIVE ITERATION CHECK (Fast-Slow Architecture)
                if self.enable_adaptive_iterations:
                    adaptive_decision = self._check_adaptive_termination(
                        i,
                        evaluation,
                        state=state,
                        action_result=action_result,
                    )
                    if adaptive_decision == "plateau":
                        logger.info("Progress plateaued - exiting loop early")
                        evaluation = EvaluationResult(
                            decision=EvaluationDecision.FAIL,
                            score=evaluation.score,
                            reason=f"Progress plateaued after {i} iterations",
                        )
                        iteration.evaluation = evaluation
                    elif adaptive_decision == "extend" and i >= effective_max:
                        # Near completion — grant extra iterations (up to 50% more)
                        extension = min(3, self.max_iterations // 2)
                        effective_max = min(
                            self.max_iterations + extension, effective_max + extension
                        )
                        logger.info(f"Near completion - extending to {effective_max} iterations")

                if (
                    state.get("_topology_input_obj") is not None
                    and state.get("_topology_decision_obj") is not None
                    and state.get("_topology_plan_obj") is not None
                    and i == state.get("topology_iteration", 1)
                    and not state.get("_topology_telemetry_emitted", False)
                ):
                    outcome = {
                        "iteration": i,
                        "evaluation_decision": evaluation.decision.value,
                        "evaluation_score": evaluation.score,
                        "successful_tool_count": getattr(action_result, "successful_tool_count", 0),
                        "failed_tool_count": getattr(action_result, "failed_tool_count", 0),
                        "has_tool_calls": bool(getattr(action_result, "has_tool_calls", False)),
                    }
                    topology_event = build_topology_telemetry_event(
                        state["_topology_input_obj"],
                        state["_topology_decision_obj"],
                        state["_topology_plan_obj"],
                        outcome=outcome,
                    )
                    _add_event(state, "topology_events", topology_event.to_dict())
                    await _loop_guards.run(lambda: emit_topology_telemetry_event(topology_event))
                    if hasattr(self.runtime_intelligence, "record_topology_outcome"):
                        try:
                            tool_call_count = getattr(action_result, "tool_calls_count", None)
                            if tool_call_count is None:
                                tool_call_count = getattr(
                                    action_result, "successful_tool_count", 0
                                ) + getattr(action_result, "failed_tool_count", 0)
                            self.runtime_intelligence.record_topology_outcome(
                                {
                                    "status": self._topology_feedback_status(evaluation.decision),
                                    "completion_score": evaluation.score,
                                    "tool_calls": tool_call_count,
                                    "turns": i,
                                    "topology_events": list(state.get("topology_events", [])),
                                }
                            )
                        except Exception as exc:
                            logger.debug("Failed to record topology runtime outcome: %s", exc)
                    state["_topology_telemetry_emitted"] = True

                # DECIDE
                logger.info(f"[Iteration {i}/{effective_max}] DECIDE: {evaluation.decision}")
                iteration.stage = LoopStage.DECIDE
                iteration.evaluation = evaluation
                iterations.append(iteration)

                # Check termination conditions
                # Apply backslide guard before acting on COMPLETE: a significant score
                # drop from the previous turn means the model regressed and should not
                # be considered done yet.
                if evaluation.decision == EvaluationDecision.COMPLETE:
                    # FEP-0018: framework verification hook — verify before accepting.
                    if await _loop_guards.run(
                        lambda: self._maybe_verify_and_retry(i, evaluation, state, streaming=False)
                    ):
                        continue  # re-enter the loop (skip break)
                if evaluation.decision == EvaluationDecision.COMPLETE:
                    logger.info("Task complete - exiting loop")
                    break

                if evaluation.decision in (EvaluationDecision.FAIL, EvaluationDecision.ESCALATE):
                    logger.warning("Task failed or needs escalation - exiting loop")
                    break

                # NUDGE INJECTION via shared NudgePolicy (consistent with streaming).
                # Inject on any non-terminal decision (RETRY or CONTINUE). Shared with
                # run_streaming() so buffered and streaming nudge behavior can't drift.
                self._inject_decide_nudges(evaluation, turn_decision)

            _loop_guards.enforce()
            # Determine success
            success = self._determine_success(iterations)

            self._record_provider_degradation_event(
                state,
                total_iterations=len(iterations),
            )

            # Store cacheable responses in semantic cache for future queries
            if success and _sem_cache is not None:
                try:
                    from victor.agent.semantic_response_cache import (
                        SemanticResponseCache,
                    )

                    _final_action = state.get("action_result")
                    _final_response: Optional[str] = None
                    if isinstance(_final_action, str):
                        _final_response = _final_action
                    elif _final_action is not None and hasattr(_final_action, "response"):
                        if not getattr(_final_action, "has_tool_calls", False):
                            _final_response = _final_action.response
                    if _final_response and SemanticResponseCache.is_cacheable(_final_response):
                        _sem_cache.set(query, _final_response)
                        logger.debug("[SemanticResponseCache] Stored new response")
                except Exception as _se:
                    logger.debug(f"Semantic cache store skipped: {_se}")

            duration = time.time() - start_time

            _loop_guards.enforce()
            # Attribute this turn's outcome to the served prompt candidates so
            # their Thompson posteriors update (closes the prompt-optimization
            # reward loop — FEP-0017). Shared with run_streaming() so buffered
            # and streaming chat train the learner identically; success is
            # derived from the completion SCORE, not the COMPLETE flag.
            self._emit_prompt_reward_outcome(
                iterations[-1].evaluation if iterations else None, state
            )

            _loop_guards.enforce()
            return LoopResult(
                success=success,
                iterations=iterations,
                final_state=state,
                total_duration=duration,
                metadata={
                    "iterations_completed": len(iterations),
                    "max_iterations_reached": len(iterations) >= self.max_iterations,
                    "effective_max_iterations": effective_max,
                    "progress_scores": list(self._progress_scores),
                    "planning_events": list(state.get("planning_events", [])),
                    "planning_routing_hints": dict(state.get("planning_routing_hints", {})),
                    "structured_routing_policy": dict(state.get("structured_routing_policy", {})),
                    "topology_events": list(state.get("topology_events", [])),
                    "degradation_events": list(state.get("degradation_events", [])),
                },
            )

        except LoopSpinError as spin:
            # A guard terminated the run (wall-clock deadline / perception backstop).
            # Return a FAIL result with the diagnostic reason instead of spinning.
            logger.warning("[AgenticLoop] terminated by spin guard: %s", spin)
            if iterations and iterations[-1].evaluation is not None:
                # Verification can time out after DECIDE recorded COMPLETE.
                # Preserve evidence, but never leave the terminal iteration successful.
                if iterations[-1].evaluation.should_complete:
                    iterations[-1].evaluation = replace(
                        iterations[-1].evaluation,
                        decision=EvaluationDecision.FAIL,
                        reason=str(spin),
                    )
            return LoopResult(
                success=False,
                iterations=iterations,
                final_state=state,
                total_duration=time.time() - start_time,
                metadata={
                    "error": str(spin),
                    "terminated_by": "loop_spin_guard",
                    "iterations_completed": len(iterations),
                    "perception_calls": _loop_guards.perception_calls,
                    "progress_scores": list(self._progress_scores),
                },
            )
        except ProviderPolicyError:
            # A denial must not become an empty result that triggers LLM recovery.
            raise
        except Exception as e:
            if is_terminal_agent_error(e):
                # A terminal failure is not an empty result eligible for synthesis.
                raise
            logger.error(f"Agentic loop error: {e}", exc_info=True)
            duration = time.time() - start_time
            self._record_provider_degradation_event(
                state,
                total_iterations=len(iterations),
            )

            return LoopResult(
                success=False,
                iterations=iterations,
                final_state=state,
                total_duration=duration,
                metadata={
                    "error": str(e),
                    "progress_scores": list(self._progress_scores),
                    "planning_events": list(state.get("planning_events", [])),
                    "planning_routing_hints": dict(state.get("planning_routing_hints", {})),
                    "structured_routing_policy": dict(state.get("structured_routing_policy", {})),
                    "topology_events": list(state.get("topology_events", [])),
                    "degradation_events": list(state.get("degradation_events", [])),
                },
            )

    @staticmethod
    def _extract_turn_content(action_result: Any) -> str:
        """Return a turn's assistant text as a string for content-repetition evaluation.

        A tool-only turn legitimately has empty content (``""``). The previous
        ``getattr(action_result, "content", None) or getattr(action_result, "response", "")``
        idiom fell through to the ``CompletionResponse`` *object* on such turns, which then
        crashed the content-repetition detector on ``.strip()``. This coerces to ``str``,
        drilling into ``response.content`` only when ``action_result`` is neither a ``TurnResult``
        (string ``.content``) nor a raw string response.
        """
        raw = getattr(action_result, "content", None)
        if isinstance(raw, str):
            return raw
        if isinstance(action_result, str):
            return action_result
        resp = getattr(action_result, "response", "")
        content = resp if isinstance(resp, str) else getattr(resp, "content", "")
        return content if isinstance(content, str) else ""

    @staticmethod
    def _apply_turn_disposition(
        action_result: Any, evaluation: EvaluationResult
    ) -> EvaluationResult:
        """Honor ACT control without treating a stop or recovery prompt as success."""
        from victor.agent.services.turn_execution_runtime import TurnDisposition, TurnResult

        if not isinstance(action_result, TurnResult):
            return evaluation  # Legacy buffered adapters retain their existing behavior.
        disposition = action_result.disposition
        if disposition is TurnDisposition.CONTINUE or evaluation.decision in (
            EvaluationDecision.FAIL,
            EvaluationDecision.ESCALATE,
        ):
            return evaluation
        if disposition is TurnDisposition.RECOVERY_RETRY:
            return replace(
                evaluation,
                decision=EvaluationDecision.RETRY,
                reason="ACT requested recovery_retry; completion has not been established",
            )
        if disposition is TurnDisposition.COMPLETION_CANDIDATE and evaluation.should_complete:
            return evaluation
        return replace(
            evaluation,
            decision=EvaluationDecision.FAIL,
            reason=f"ACT stopped ({disposition.value}); evaluator: {evaluation.reason}",
        )

    def _apply_turn_controller(
        self,
        action_result: Any,
        evaluation: EvaluationResult,
        state: Dict[str, Any],
        *,
        iteration: int,
        max_iterations: int,
        intent: Optional[ActionIntent],
    ) -> tuple[EvaluationResult, TurnDecision]:
        """Apply one shared stop decision without manufacturing task success.

        Adapt the existing ACT/legacy result boundary to the controller's typed
        observation. ACT already recorded spin. A clean controller stop is not
        proof of completion: only the evaluator (including effect/audit gates)
        can establish that, and backslide/verification still run afterward.
        """
        evaluation = self._apply_turn_disposition(action_result, evaluation)
        tool_results = getattr(action_result, "tool_results", None) or []
        observation = TurnObservation(
            content=self._extract_turn_content(action_result),
            productive_count=int(getattr(action_result, "successful_tool_count", 0) or 0),
            has_tool_calls=bool(getattr(action_result, "has_tool_calls", False)),
            all_blocked=bool(getattr(action_result, "all_tools_blocked", False)),
            tool_names={
                (result.get("tool_name") or result.get("name") or "")
                for result in tool_results
                if isinstance(result, dict)
            },
            # EDGE-8: Count non-dict results toward tool_count to prevent spin detector undercount
            tool_count=int(getattr(action_result, "tool_calls_count", 0) or 0)
            + sum(1 for r in tool_results if not isinstance(r, dict)),
            tool_signatures=getattr(action_result, "tool_signatures", None),
            tool_results=tool_results,
            iteration=iteration,
            max_iterations=max_iterations,
            intent=intent,
        )
        decision = self.turn_evaluation_controller.evaluate(observation, record_spin=False)
        if not decision.stop or evaluation.should_fail:
            return evaluation, decision
        if decision.terminal_success and evaluation.should_complete:
            return evaluation, decision

        reason = decision.stop_reason or "turn_controller_stop"
        _add_event(
            state,
            "degradation_events",
            {
                "source": "agentic_loop",
                "kind": reason,
                "failure_type": "STUCK_LOOP",
                "iteration": iteration,
                "task_type": state.get("task_type"),
                "post_degraded": True,
                "recovered": False,
                "adaptation_cost": float(iteration),
                "degradation_reasons": [reason],
            },
        )
        logger.warning("Turn controller stopped run (%s) at iteration %d", reason, iteration)
        return (
            replace(
                evaluation,
                decision=EvaluationDecision.FAIL,
                reason=(
                    f"Turn controller stopped before verified completion: {reason} "
                    f"(iteration {iteration}); evaluator: {evaluation.reason}"
                ),
            ),
            decision,
        )

    def _populate_session_ledger(self, action_result: Any, turn_index: int) -> None:
        """Record a completed turn onto the live SessionLedger (FEP-0023 Phase 1).

        Feeds ``orchestrator._session_ledger`` from the turn's tool results (files
        read/modified) and assistant text (decisions/recommendations), which is what
        the assembler's already-wired ``<SESSION_STATE>`` block renders. Called from
        both the buffered (:meth:`run`) and streaming (:meth:`run_streaming`) loops at
        the same post-ACT point so the two paths cannot drift.

        A no-op when the ``USE_SESSION_LEDGER`` gate is off, when the loop has no
        orchestrator/ledger (e.g. a bare ``__new__``-constructed loop in tests), or
        when extraction raises (population must never break the loop). Tool-result
        keys mirror the ``TurnResult.tool_results`` element shape produced by
        ``tool_execution_runtime`` (``name``/``args``/``result``/``full_result``).
        """
        from victor.core.feature_flags import FeatureFlag, is_feature_enabled

        if not is_feature_enabled(FeatureFlag.USE_SESSION_LEDGER):
            return
        # Double getattr: ``self.orchestrator`` may not even be set on a loop built
        # via ``AgenticLoop.__new__`` (streaming unit tests), so guard the attribute
        # access itself, not just its value.
        ledger = getattr(getattr(self, "orchestrator", None), "_session_ledger", None)
        if ledger is None:
            return
        try:
            for result_entry in getattr(action_result, "tool_results", None) or []:
                if not isinstance(result_entry, dict):
                    continue
                tool_name = str(result_entry.get("tool_name") or result_entry.get("name") or "")
                if not tool_name:
                    continue
                args = result_entry.get("args")
                if not isinstance(args, dict):
                    args = {}
                result_text = str(
                    result_entry.get("full_result")
                    or result_entry.get("result")
                    or result_entry.get("content")
                    or ""
                )
                ledger.update_from_tool_result(tool_name, args, result_text, turn_index)

            content = self._extract_turn_content(action_result)
            if content:
                ledger.update_from_assistant_response(content, turn_index)
        except Exception:  # pragma: no cover - defensive; population must not break the loop
            logger.debug("SessionLedger population failed", exc_info=True)

    def _inject_decide_nudges(
        self,
        evaluation: EvaluationResult,
        decision: TurnDecision,
    ) -> None:
        """Deliver the controller's selected nudge only when DECIDE allows continuation.

        The turn-local decision is consumed once by either loop. Never re-run policy
        here: precedence and original task intent belong to the controller observation.
        Internal history metadata keeps these messages distinct from user permission.
        """
        if decision.stop or evaluation.decision not in (
            EvaluationDecision.RETRY,
            EvaluationDecision.CONTINUE,
        ):
            return
        if self.turn_executor is None:
            return
        chat_ctx = getattr(self.turn_executor, "_chat_context", None)
        if not (chat_ctx and hasattr(chat_ctx, "add_message")):
            return

        from victor.agent.conversation.history_metadata import build_internal_history_metadata
        from victor.agent.conversation.types import MessageSource

        # An effect-gate retry explains missing evidence; it grants no new authority.
        if evaluation.metadata.get("completion_without_effect"):
            expected = evaluation.metadata.get("expected_effect_class", "effect")
            chat_ctx.add_message(
                "user",
                (
                    "Your completion claim has no verifiable effect on record "
                    f"(expected: {expected}). Use permitted tools within the original request "
                    "to obtain verifiable evidence, or report what remains unverified. "
                    "If more permission is needed, ask the user before acting."
                ),
                metadata=build_internal_history_metadata(
                    "effect_gate_nudge", source=MessageSource.AGENT_NUDGE
                ),
            )
        elif isinstance(evaluation.metadata.get("criteria_gate"), dict) and evaluation.metadata[
            "criteria_gate"
        ].get("downgrade"):
            # A criteria-gate retry must tell the model its completion claim was
            # refused and why: a silent COMPLETE->RETRY rewrite reads to the
            # model as a bare continuation, so it repeats the same final answer
            # instead of working toward the caller's declared objectives.
            gate_meta = evaluation.metadata["criteria_gate"]
            unmet = ", ".join(str(name) for name in gate_meta.get("unmet") or [])
            unmet_clause = f" ({unmet})" if unmet else ""
            chat_ctx.add_message(
                "user",
                (
                    "Your completion claim was not accepted: the caller-declared "
                    f"completion criteria are still unmet{unmet_clause}. Continue using "
                    "permitted tools within the original request toward those declared "
                    "objectives, or state plainly what remains unmet."
                ),
                metadata=build_internal_history_metadata(
                    "criteria_gate_nudge", source=MessageSource.AGENT_NUDGE
                ),
            )
        elif decision.nudge_message:
            kind = "budget_nudge" if decision.nudge_kind == "budget_warning" else "nudge"
            chat_ctx.add_message(
                decision.nudge_role,
                decision.nudge_message,
                metadata=build_internal_history_metadata(kind, source=MessageSource.AGENT_NUDGE),
            )
            logger.info("Nudge injected: %s", decision.nudge_kind)

    async def _run_verification(self, state: Dict[str, Any]) -> "VerificationResult":
        """Run the framework verification hook (FEP-0018).

        Called after the agent claims COMPLETE. If the verifier is set, it
        checks the agent's work (tests, lint, etc.) and returns a result. The
        caller (the DECIDE gate) injects the feedback and re-enters on failure.
        """
        from victor.framework.verification import VerificationResult

        try:
            workspace = state.get("workspace") or state.get("working_dir")
            return await self._verifier.verify(workspace=workspace, state=state)
        except Exception as exc:
            logger.warning("Verification raised: %s", exc)
            return VerificationResult(
                passed=-1,
                total=-1,
                raw_output=str(exc),
                feedback=f"Verification error: {exc}",
            )

    def _inject_verify_feedback(self, result: "VerificationResult") -> None:
        """Inject the verifier's feedback as a user message for the retry turn."""
        from victor.agent.conversation.history_metadata import build_internal_history_metadata
        from victor.agent.conversation.types import MessageSource

        feedback = result.feedback or (
            f"Verification: {result.passed}/{result.total} checks passed.\n"
            f"{result.raw_output[:2000]}"
        )
        try:
            chat_ctx = getattr(self.turn_executor, "_chat_context", None)
            if chat_ctx and hasattr(chat_ctx, "add_message"):
                chat_ctx.add_message(
                    role="user",
                    content=feedback,
                    metadata=build_internal_history_metadata(
                        "verification", source=MessageSource.AGENT_GUIDANCE
                    ),
                )
        except Exception:
            logger.debug("Failed to inject verify feedback", exc_info=True)

    async def _maybe_verify_and_retry(
        self, turn: int, evaluation: Any, state: Dict[str, Any], *, streaming: bool
    ) -> bool:
        """FEP-0018 verify gate, shared by ``run()`` and ``run_streaming()``.

        Verify every COMPLETE claim when a verifier is configured, including the
        final allowed retry. Failed checks downgrade the shared evaluation to RETRY
        or FAIL so iteration exhaustion and reward emission cannot retain COMPLETE.
        Return True only when another verification retry is granted. The same gate
        serves buffered and streaming execution (FEP-0021 / FP-3 residue).
        """
        if not (
            evaluation.decision == EvaluationDecision.COMPLETE
            and getattr(self, "_verifier", None) is not None
        ):
            return False
        vr = await self._run_verification(state)
        state["verification"] = {
            "passed": vr.passed,
            "total": vr.total,
            "verified": vr.is_verified,
            "retries_used": self._verify_retries,
            "max_retries": self._max_verify_retries,
        }
        evaluation.metadata["verification"] = dict(state["verification"])
        logger.info(
            "Turn %d verify%s: %d/%d (%s) retries=%d/%d",
            turn,
            " (streaming)" if streaming else "",
            vr.passed,
            vr.total,
            "VERIFIED" if vr.is_verified else "failed",
            self._verify_retries + 1,
            self._max_verify_retries,
        )
        if vr.is_verified:
            return False
        evaluation.score = 0.0
        evaluation.reason = vr.feedback or "Verification did not pass all checks"
        from victor.agent.services.turn_execution_runtime import TurnResult

        action_result = state.get("action_result")
        if isinstance(action_result, TurnResult) and action_result.disposition.stops_run:
            evaluation.decision = EvaluationDecision.FAIL
            evaluation.reason += f"; ACT stopped ({action_result.disposition.value})"
            return False
        if self._verify_retries < self._max_verify_retries:
            evaluation.decision = EvaluationDecision.RETRY
            self._inject_verify_feedback(vr)
            self._verify_retries += 1
            return True
        evaluation.decision = EvaluationDecision.FAIL
        evaluation.reason += "; verification retry budget exhausted"
        return False

    def _resolve_workspace(self, state: Dict[str, Any]) -> Optional[Path]:
        """Resolve the workspace root via a 3-level fallback (FEP-0019 Phase 3).

        The loop itself has no reliable workspace; check the state, then the
        orchestrator's project context, then the configured project paths.
        """
        ws = state.get("workspace") or state.get("working_dir")
        if ws:
            return Path(ws)
        pc = getattr(self.orchestrator, "project_context", None)
        root = getattr(pc, "root_path", None) if pc is not None else None
        if root:
            return root if isinstance(root, Path) else Path(root)
        try:
            from victor.config.settings import get_project_paths

            return get_project_paths().project_root
        except Exception:
            return None

    async def _maybe_inject_lsp_context(self, state: Dict[str, Any]) -> None:
        """Inject live LSP symbols + errors for the files being edited (FEP-0019 Phase 3).

        Position-free: pulls document symbols + diagnostics for the most-recently
        modified source files and adds them as a per-turn user message, so the
        agent's next generation matches the codebase. Throttled by a content
        signature so identical context is not re-injected. No-op unless
        ``SessionConfig.lsp_perception`` opted in and an LSP capability is set.
        """
        if not getattr(self, "_lsp_context_enabled", False):
            return
        lsp = getattr(self.orchestrator, "lsp", None) if self.orchestrator else None
        workspace = self._resolve_workspace(state)
        if lsp is None or workspace is None:
            return
        try:
            from victor.agent.conversation.history_metadata import build_internal_history_metadata
            from victor.agent.conversation.types import MessageSource
            from victor.framework.lsp_context import build_context

            block, signature = await build_context(
                lsp, workspace, last_signature=self._last_lsp_signature
            )
            if block is None:
                # Nothing new to inject; still remember the signature so a later
                # change re-triggers injection.
                if signature is not None:
                    self._last_lsp_signature = signature
                return
            chat_ctx = getattr(self.turn_executor, "_chat_context", None)
            if chat_ctx and hasattr(chat_ctx, "add_message"):
                chat_ctx.add_message(
                    role="user",
                    content=block,
                    metadata=build_internal_history_metadata(
                        "lsp_context", source=MessageSource.AGENT_GROUNDING
                    ),
                )
                self._last_lsp_signature = signature
        except Exception:
            logger.debug("LSP context injection skipped", exc_info=True)

    def _emit_prompt_reward_outcome(
        self,
        evaluation: Optional[EvaluationResult],
        state: Dict[str, Any],
    ) -> None:
        """Attribute a turn's outcome to the prompt candidates served this turn.

        Shared by ``run()`` and ``run_streaming()`` so buffered and streaming
        chat update the ``prompt_optimizer`` learner identically (FEP-0017
        streaming parity). Non-blocking; no-op when no candidate was served or
        no evaluation exists. Success is derived from the completion score
        inside the emitter, not the COMPLETE flag — a mid-task CONTINUE turn with
        good progress should reward (not penalize) the served candidate.
        """
        if evaluation is None:
            return
        try:
            from victor.agent.services.prompt_optimization_reward import (
                emit_prompt_candidate_outcome,
            )

            emit_prompt_candidate_outcome(
                getattr(self.runtime_intelligence, "_last_served_prompt_identities", []) or [],
                completion_score=float(getattr(evaluation, "score", 0.0) or 0.0),
                task_type=str(state.get("task_type") or "default"),
                session_id=state.get("session_id"),
            )
        except Exception as exc:
            logger.debug("Prompt candidate outcome attribution skipped: %s", exc)

    @staticmethod
    def _terminal_stream_outcome(
        *,
        success: bool,
        iterations: int,
        error: str | None = None,
        recovery: Optional[Dict[str, Any]] = None,
    ) -> StreamChunk:
        """Publish the buffered response's run verdict contract without repeating content.

        ``recovery`` (see ``_post_loop_recovery_request``) asks the streaming consumer
        to synthesize the answer before it forwards this chunk.
        """
        metadata: Dict[str, Any] = {
            "agentic_loop_success": success,
            "agentic_loop_iterations": iterations,
        }
        if error:
            metadata["agentic_loop_error"] = error
        if recovery:
            metadata[POST_LOOP_RECOVERY_KEY] = recovery
        return StreamChunk(is_final=True, metadata=metadata)

    def _turn_has_tool_evidence(self, action_result: Any) -> bool:
        """Whether a streamed turn produced successful tool output (turn-executor rule)."""
        check = getattr(self.turn_executor, "turn_has_successful_tool_evidence", None)
        return bool(check(action_result)) if callable(check) else False

    def _post_loop_recovery_request(
        self,
        *,
        success: bool,
        action_result: Any,
        evaluation: Optional[EvaluationResult],
        has_tool_evidence: bool,
        content_streamed: bool,
        reason: Optional[str],
    ) -> Optional[Dict[str, Any]]:
        """Streaming half of the post-loop presentation recovery (FEP-0007 parity).

        The buffered ``run()`` caller recovers a failed run's empty answer from tool
        evidence (``TurnExecutor.post_loop_recovery_kind``); streaming used to end such
        runs with no text at all. The loop applies the same rule and records the
        request on the terminal outcome; the streaming consumer runs the synthesis,
        where cancellation and the display pipeline live. The verdict is unchanged.

        Streaming-only condition: a run that already streamed visible text is not
        recovered (the user saw an answer; buffered shows only the last response).
        Spin-guard stops never reach here (the LoopSpinError exit), the same as the
        buffered ``terminated_by == "loop_spin_guard"`` exemption.
        """
        if content_streamed:
            return None
        executor = self.turn_executor
        allowed_fn = getattr(executor, "post_loop_recovery_allowed", None)
        kind_fn = getattr(executor, "post_loop_recovery_kind", None)
        if not (callable(allowed_fn) and callable(kind_fn)):
            return None
        allowed = allowed_fn(
            spin_guard_stopped=False,
            action_result=action_result,
            last_decision=getattr(evaluation, "decision", None),
        )
        kind = kind_fn(
            recovery_allowed=allowed,
            success=success,
            response=getattr(action_result, "response", None),
            has_tool_evidence=has_tool_evidence,
            tools_refused=bool(getattr(action_result, "all_tools_blocked", False)),
        )
        if kind == "report":
            return {"kind": kind, "reason": reason, "refused": action_result}
        if kind not in ("synthesize", "complete"):
            return None
        return {"kind": kind, "reason": reason}

    async def run_streaming(
        self,
        query: str,
        context: Optional[Dict[str, Any]] = None,
        conversation_history: Optional[List[Dict[str, Any]]] = None,
    ) -> AsyncIterator[StreamChunk]:
        """Stream ACT output through the shared agentic-loop phases and stop policy.

        FEP-0007 Addendum A (framing B): ``run_streaming`` drives the identical
        PERCEIVE -> PLAN -> ACT -> EVALUATE -> DECIDE sequence as the buffered ``run()``. It
        reuses the same non-yielding ``_analyze_turn`` / ``_plan`` / ``_evaluate`` phase methods
        and the shared ``turn_evaluation_controller`` / ``nudge_policy``. In ACT,
        instead of a buffered ``_act`` returning a ``TurnResult``, it drives the injected
        streaming ACT port, which yields ``StreamChunk``s for live delivery and produces the same
        ``TurnResult`` the shared EVALUATE phase consumes. Both modes apply one controller
        observation per completed turn; controller convergence cannot bypass evaluation,
        effect/audit gates or the subsequent verifier. Remaining differences are listed below.

        This is the LIVE streaming path as of the FEP-0007 step-3 cutover: ``run_streaming`` is
        driven via ``StreamingChatExecutor.run_unified`` (``ChatStreamRuntime``'s stream entry
        point), with the service-layer ``StreamingActAdapter`` wired as the ``streaming_act_port``.
        Still owned by the buffered ``run()``'s preamble only (reconciling them here is the
        remaining FEP-0007 follow-up): the fast-slow planning gate, the semantic response cache,
        paradigm/topology routing and adaptive termination. Run deadlines and
        perception counters use the same guard owner in both modes; each owned await
        is bounded, with no timeout or guard context spanning a yielded chunk. Controller nudge
        output and intent-aware nudge dispatch are not consolidated by the shared stop helper.
        Intentional difference: an unexpected (recoverable) exception propagates from
        ``run_streaming`` instead of becoming a failed ``LoopResult`` as in ``run()``. The
        stream's owners depend on it: ``stream_with_events`` renders the sanitized cause and
        recovery hint, ``BackgroundAgent`` marks the run ERROR, and no post-loop recovery
        re-calls a provider that just failed. Pinned by
        ``test_unexpected_error_propagates_from_the_stream``.
        Covered run/stream behavioral parity is pinned by
        ``tests/integration/streaming/test_run_stream_parity.py``.

        Args:
            query: User's natural language query.
            context: Additional execution context.
            conversation_history: Prior turns for multi-turn context.

        Yields:
            StreamChunk: live chunks for each turn's streaming ACT.

        Raises:
            RuntimeError: if no streaming ACT port has been wired.
        """
        self._start_run()
        from victor.framework.agentic_loop_executor import use_stategraph_executor

        if use_stategraph_executor(self.config.executor):
            # FOU-D5c: streaming parity for the StateGraph executor. The graph ACT
            # node drives the same streaming ACT port as the loop below, so chunks,
            # tool events, provider retry and errors match. Without a port the node
            # runs buffered turns and each completed turn arrives as one chunk.
            from victor.agent.services.post_loop_recovery import stop_reason
            from victor.framework.loop.guards import LoopGuards, LoopSpinError

            _sg_guards = LoopGuards(total_timeout=self.config.total_timeout)

            # FOU-D5b parity on the streaming path: a configured verifier gates
            # the streamed run too. The graph stream carries no final state, so
            # verification runs against the streamed workspace context (the
            # same 3-level workspace fallback resolves the rest).
            verify_stream = getattr(self, "_verifier", None) is not None
            if verify_stream:
                self._verify_retries = 0  # FEP-0018: reset per run

            self._reset_run_state()
            verify_context = dict(context or {})
            _turn_records = TurnRecordChannel()
            iterations_seen = 0
            run_success = True
            run_error: Optional[str] = None
            last_iteration: Optional[LoopIteration] = None
            last_action_result: Any = None
            has_tool_evidence = False
            content_streamed = False
            # One bridge per run: turn numbers keep counting across verification retries.
            bridge = (
                None
                if self.streaming_act_port is None
                else StreamingActBridge(self.streaming_act_port)
            )
            try:
                while True:
                    iterations_seen = 0
                    last_iteration = None
                    last_action_result = None
                    items = self._stategraph_stream_items(
                        bridge,
                        _sg_guards,
                        query=query,
                        context=verify_context,
                        conversation_history=conversation_history,
                        turn_record_channel=_turn_records,
                    )
                    # Closing this stream must also stop the turn behind it before returning.
                    async with aclosing_if_supported(items) as stream:
                        async for kind, item in stream:
                            if kind == "chunk":
                                yield item
                                continue
                            iteration = item
                            _sg_guards.enforce()
                            if iteration.stage == LoopStage.EVALUATE:
                                iterations_seen += 1
                                last_iteration = iteration

                            graph_action_result = getattr(iteration, "action_result", None)
                            if isinstance(graph_action_result, TurnRecord):
                                action_result = graph_action_result.to_turn_result()
                            elif (
                                isinstance(graph_action_result, dict)
                                and graph_action_result.get("schema_version")
                                == TURN_RECORD_SCHEMA_VERSION
                            ):
                                action_result = TurnRecord.model_validate(
                                    graph_action_result
                                ).to_turn_result()
                            else:
                                action_result = graph_action_result
                            if iteration.stage == LoopStage.ACT:
                                last_action_result = action_result
                                has_tool_evidence |= self._turn_has_tool_evidence(action_result)

                            # FOU-D5f final seam: the graph ACT stores response
                            # TEXT in the action_result dict; accept both shapes
                            # (the legacy TurnResult-object shape stays supported).
                            # Later node snapshots retain prior action state, so only the ACT
                            # event owns a new user-facing emit.
                            if iteration.stage != LoopStage.ACT:
                                content = None
                            elif isinstance(action_result, dict):
                                content = action_result.get("response") or None
                            else:
                                content = getattr(
                                    getattr(action_result, "response", None), "content", None
                                )
                            if content:
                                content_streamed = True
                                if bridge is None:  # otherwise ACT already streamed it
                                    yield StreamChunk(content=content)

                    # The graph stream emits node snapshots, not a final result.  The final
                    # EVALUATE snapshot is therefore the terminal verdict; node events must
                    # not be counted as agentic-loop iterations.
                    last_evaluation = getattr(last_iteration, "evaluation", None)
                    if last_evaluation is None:
                        run_success = False
                        run_error = "StateGraph stream ended without an evaluation"
                    else:
                        run_success = last_evaluation.decision == EvaluationDecision.COMPLETE
                        run_error = (
                            None
                            if run_success
                            else stop_reason(last_evaluation, iterations_seen)
                            or "Maximum iterations reached without completion"
                        )

                    latest_record = _turn_records.latest
                    if latest_record is not None:
                        last_action_result = latest_record.to_turn_result()
                        has_tool_evidence |= self._turn_has_tool_evidence(last_action_result)

                    if not verify_stream:
                        break
                    vr = await self._run_verification(dict(verify_context))
                    if vr.is_verified:
                        break
                    if self._verify_retries >= self._max_verify_retries:
                        run_success = False
                        run_error = (
                            vr.feedback or "Verification did not pass all checks"
                        ) + "; verification retry budget exhausted"
                        break
                    self._verify_retries += 1
                    self._inject_verify_feedback(vr)
                    verify_context = {
                        **verify_context,
                        "verification_feedback": vr.feedback,
                    }
                yield self._terminal_stream_outcome(
                    success=run_success,
                    iterations=iterations_seen,
                    error=run_error,
                    recovery=self._post_loop_recovery_request(
                        success=run_success,
                        action_result=last_action_result,
                        evaluation=getattr(last_iteration, "evaluation", None),
                        has_tool_evidence=has_tool_evidence,
                        content_streamed=content_streamed,
                        reason=run_error,
                    ),
                )
            except LoopSpinError as spin:
                logger.warning("[AgenticLoop] stategraph stream terminated by spin guard: %s", spin)
                yield self._terminal_stream_outcome(
                    success=False,
                    iterations=iterations_seen,
                    error=str(spin),
                )
            return

        if self.streaming_act_port is None:
            raise RuntimeError(
                "AgenticLoop.run_streaming requires a streaming ACT port; it is wired at the "
                "FEP-0007 cutover. Construct AgenticLoop(streaming_act_port=...) to drive it."
            )

        from victor.framework.loop.guards import LoopGuards, LoopSpinError

        _loop_guards = LoopGuards(total_timeout=self.config.total_timeout)
        state: Dict[str, Any] = {"query": query, **(context or {})}
        self._reset_run_state()
        effective_max = self.max_iterations
        original_intent: Any = _UNSET_INTENT
        # FEP-0043: the criteria gate yields (COMPLETE stands) on the final
        # funded iteration, so a best-effort run always terminates with an
        # honest terminal report rather than a forced RETRY. Consolidation
        # PR 5: the marker write is folded into TerminationAuthority
        # (reset + one observe_iteration hook per loop iteration).
        from victor.framework.termination_authority import TerminationAuthority

        _termination_authority = TerminationAuthority.for_state(state)
        _termination_authority.reset_budget_marker(state)
        evaluation: Optional[EvaluationResult] = None  # bound per turn; None if loop never runs
        action_result: Any = None
        has_tool_evidence = False  # any turn produced successful tool output (recovery input)
        content_streamed = False  # any turn's model text was streamed (recovery input)

        try:
            for i in range(1, effective_max + 1):
                _loop_guards.note_iteration()
                # FEP-0043: the criteria gate yields on the final funded
                # iteration (best-effort retention over forced RETRY) —
                # one TerminationAuthority hook per iteration (PR 5).
                _termination_authority.observe_iteration(state, i, effective_max)
                _loop_guards.enforce(
                    effective_max=effective_max,
                    backstop_factor=self.config.perception_backstop_factor,
                )
                # PERCEIVE (shared, non-yielding)
                perception = await _loop_guards.run(
                    lambda: self._analyze_turn(query, context, conversation_history)
                )
                if i == 1:
                    original_intent = perception.intent
                self._last_perception = perception
                state["iteration"] = i
                if getattr(perception, "task_analysis", None):
                    state["task_type"] = getattr(perception.task_analysis, "task_type", "unknown")
                state["perception"] = (
                    perception.to_dict() if hasattr(perception, "to_dict") else perception
                )

                # FEP-0019 Phase 3: proactively inject live LSP symbols + errors for the
                # files being edited (mirrors run()'s perceive→plan injection point).
                await _loop_guards.run(lambda: self._maybe_inject_lsp_context(state))

                # PLAN (shared, non-yielding) — planned once, reused across turns like run().
                plan = state.get("plan")
                if plan is None:
                    plan = await _loop_guards.run(lambda: self._plan(perception, state))
                    state["plan"] = plan

                # ACT (streaming) — yields chunks; produces a TurnResult via the outcome holder.
                act_outcome = StreamingTurnOutcome()
                async with aclosing_if_supported(
                    self.streaming_act_port.stream_turn_act(
                        query=query,
                        state=state,
                        perception=perception,
                        plan=plan,
                        turn_index=i,
                        outcome=act_outcome,
                    )
                ) as stream:
                    iterator = aiter(stream)
                    while True:
                        try:
                            chunk = await _loop_guards.run(lambda: anext(iterator))
                        except StopAsyncIteration:
                            break
                        yield chunk
                action_result = act_outcome.turn_result
                # Model text only: ACT also streams status lines ("[tool] ...") as content,
                # which must not count as an answer the user already saw.
                content_streamed = content_streamed or bool(
                    getattr(getattr(action_result, "response", None), "content", None)
                )
                state["action_result"] = action_result
                has_tool_evidence = has_tool_evidence or self._turn_has_tool_evidence(action_result)

                # FEP-0023 Phase 1: record the turn onto the live SessionLedger
                # (streaming parity with run(); populates <SESSION_STATE>). No-op
                # unless USE_SESSION_LEDGER is enabled.
                self._populate_session_ledger(action_result, i)

                # EVALUATE (shared, non-yielding)
                turn_outcome = await _loop_guards.run(
                    lambda: self.evaluate_completed_turn(
                        perception,
                        action_result,
                        state,
                        iteration=i,
                        max_iterations=effective_max,
                        original_intent=original_intent,
                    )
                )
                evaluation = turn_outcome.evaluation
                turn_decision = turn_outcome.turn_decision

                # DECIDE — terminal decisions end the stream; non-terminal nudge + continue.
                if evaluation.decision == EvaluationDecision.COMPLETE:
                    # FEP-0018: framework verification hook — verify before accepting.
                    if await _loop_guards.run(
                        lambda: self._maybe_verify_and_retry(i, evaluation, state, streaming=True)
                    ):
                        continue  # re-enter (skip return)
                if evaluation.decision in (
                    EvaluationDecision.COMPLETE,
                    EvaluationDecision.FAIL,
                    EvaluationDecision.ESCALATE,
                ):
                    # Streaming parity: attribute the turn outcome to served prompt
                    # candidates before ending the stream (FEP-0017; mirrors run()).
                    _loop_guards.enforce()
                    self._emit_prompt_reward_outcome(evaluation, state)
                    success = evaluation.decision == EvaluationDecision.COMPLETE
                    _loop_guards.enforce()
                    error = None if success else evaluation.reason or "Agentic loop failed"
                    yield self._terminal_stream_outcome(
                        success=success,
                        iterations=i,
                        error=error,
                        recovery=self._post_loop_recovery_request(
                            success=success,
                            action_result=action_result,
                            evaluation=evaluation,
                            has_tool_evidence=has_tool_evidence,
                            content_streamed=content_streamed,
                            reason=error,
                        ),
                    )
                    return
                self._inject_decide_nudges(evaluation, turn_decision)

            # Loop exhausted without a terminal decision — attribute the final turn's
            # evaluation too (FEP-0017 streaming parity; mirrors run()'s epilogue).
            self._emit_prompt_reward_outcome(evaluation, state)
            exhausted = f"Maximum iterations ({effective_max}) reached without completion"
            yield self._terminal_stream_outcome(
                success=False,
                iterations=max(0, effective_max),
                error=exhausted,
                recovery=self._post_loop_recovery_request(
                    success=False,
                    action_result=action_result,
                    evaluation=evaluation,
                    has_tool_evidence=has_tool_evidence,
                    content_streamed=content_streamed,
                    # Buffered recovers with the last evaluation's reason.
                    reason=(evaluation.reason if evaluation else None) or exhausted,
                ),
            )

        except LoopSpinError as exc:
            yield self._terminal_stream_outcome(
                success=False,
                iterations=_loop_guards.iteration_count,
                error=str(exc),
            )

    async def stream(
        self,
        query: str,
        context: Optional[Dict[str, Any]] = None,
        conversation_history: Optional[List[Dict[str, Any]]] = None,
    ) -> AsyncIterator[LoopIteration]:
        """Stream agentic loop iterations.

        Args:
            query: User's natural language query
            context: Additional execution context
            conversation_history: Prior turns for multi-turn context

        Yields:
            LoopIteration for each iteration
        """
        if self.config.total_timeout is not None:
            raise NotImplementedError("Iteration streaming does not support run deadlines")
        if getattr(self, "_verifier", None) is not None:
            raise NotImplementedError(
                "Iteration streaming does not support verification; use run or run_streaming"
            )
        self._start_run()
        from victor.framework.agentic_loop_executor import use_stategraph_executor

        if use_stategraph_executor(self.config.executor):
            if self.turn_executor is not None:
                self.turn_executor.require_supported_loop_executor(stategraph=True)
            self._reset_run_state()
            async for iteration in self._stream_with_stategraph(
                query=query,
                context=context,
                conversation_history=conversation_history,
            ):
                yield iteration
            return

        state: Dict[str, Any] = {
            "query": query,
            "conversation_history": conversation_history,
            **(context or {}),
        }
        # FEP-0043: the criteria gate yields on the final funded iteration
        # (best-effort retention over forced RETRY). Consolidation PR 5: the
        # marker write is folded into TerminationAuthority (reset + one
        # observe_iteration hook per loop iteration).
        from victor.framework.termination_authority import TerminationAuthority

        _termination_authority = TerminationAuthority.for_state(state)
        _termination_authority.reset_budget_marker(state)

        for i in range(1, self.max_iterations + 1):
            iteration = LoopIteration(iteration=i, stage=LoopStage.PERCEIVE)
            # FEP-0043: refresh the criteria budget marker per iteration —
            # one TerminationAuthority hook per iteration (PR 5).
            _termination_authority.observe_iteration(state, i, self.max_iterations)

            # PERCEIVE
            perception = await self._analyze_turn(query, context, conversation_history)
            iteration.perception = perception
            state["perception"] = perception.to_dict()
            yield iteration

            # PLAN
            plan = await self._plan(perception, state)
            iteration.plan = plan
            state["plan"] = plan
            yield iteration

            # ACT
            action_result = await self._act(plan, state)
            iteration.action_result = action_result
            state["action_result"] = action_result
            yield iteration

            # EVALUATE
            evaluation = await self._evaluate(perception, action_result, state)
            iteration.evaluation = evaluation
            iteration.stage = LoopStage.EVALUATE
            yield iteration

            # Check termination
            if evaluation.decision in (
                EvaluationDecision.COMPLETE,
                EvaluationDecision.FAIL,
            ):
                break

    @staticmethod
    def _get_runtime_context_overrides(
        state: Dict[str, Any],
    ) -> Optional[Dict[str, Any]]:
        """Return merged generic runtime overrides with legacy topology fallback."""
        return collect_runtime_context_overrides(state)

    @classmethod
    def _merge_runtime_context_overrides(
        cls,
        state: Dict[str, Any],
        overrides: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Merge new overrides into existing generic runtime override state.

        Delegates to the shared merge helper so the streaming topology merge
        and this buffered state merge follow one precedence rule: caller-bound
        budget keys (tool_budget, iteration_budget) bind for the whole run,
        derived keys merge normally (FEP-0043 streaming parity).
        """
        return merge_runtime_context_overrides(
            cls._get_runtime_context_overrides(state) or {}, overrides
        )

    @staticmethod
    def _set_runtime_context_overrides(
        state: Dict[str, Any],
        overrides: Dict[str, Any],
    ) -> None:
        """Store runtime overrides on the generic key and mirror legacy topology key."""
        state[RUNTIME_CONTEXT_OVERRIDES_STATE_KEY] = dict(overrides)
        state[LEGACY_TOPOLOGY_OVERRIDES_STATE_KEY] = dict(overrides)

    @staticmethod
    def _perception_complexity_score(perception: Perception) -> Optional[float]:
        """Convert Perception complexity into a stable numeric score."""
        complexity = getattr(perception, "complexity", None)
        if complexity is None:
            return None
        complexity_value = getattr(complexity, "value", str(complexity)).lower()
        if (
            "action" in complexity_value
            or "complex" in complexity_value
            or "high" in complexity_value
        ):
            return 0.8
        if "medium" in complexity_value or "moderate" in complexity_value:
            return 0.5
        return 0.2

    @staticmethod
    def _default_team_formations() -> List[str]:
        """Return canonical team formation hints for topology grounding."""
        from victor.teams.types import TeamFormation

        return [formation.value for formation in TeamFormation]

    def _capture_provider_degradation_baseline(self, state: Dict[str, Any]) -> None:
        """Capture the pre-execution provider degradation snapshot once per task."""
        if state.get("_provider_degradation_before") is not None:
            return
        tracker, provider_name, model_name = self._resolve_provider_degradation_runtime(state)
        if tracker is None or not provider_name or not hasattr(tracker, "get_degradation_snapshot"):
            return
        try:
            snapshot = tracker.get_degradation_snapshot(provider_name)
        except Exception as exc:
            logger.debug("Failed to capture provider degradation baseline: %s", exc)
            return
        snapshot_payload = snapshot.to_dict() if hasattr(snapshot, "to_dict") else dict(snapshot)
        if model_name and snapshot_payload.get("model") is None:
            snapshot_payload["model"] = model_name
        state["_provider_degradation_before"] = snapshot_payload

    def _record_provider_degradation_event(
        self,
        state: Dict[str, Any],
        *,
        total_iterations: int,
    ) -> None:
        """Emit a stable provider degradation event when runtime evidence exists."""
        if state.get("_provider_degradation_recorded"):
            return
        tracker, provider_name, model_name = self._resolve_provider_degradation_runtime(state)
        if tracker is None or not provider_name or not hasattr(tracker, "get_degradation_snapshot"):
            return
        try:
            snapshot = tracker.get_degradation_snapshot(provider_name)
        except Exception as exc:
            logger.debug("Failed to capture provider degradation summary: %s", exc)
            return
        before = dict(state.get("_provider_degradation_before") or {})
        after = snapshot.to_dict() if hasattr(snapshot, "to_dict") else dict(snapshot)
        if model_name and after.get("model") is None:
            after["model"] = model_name

        pre_degraded = bool(before.get("degraded", False))
        post_degraded = bool(after.get("degraded", False))
        recovered = bool(after.get("recovered_from_recent_incident", False)) or (
            pre_degraded and not post_degraded
        )
        if not (pre_degraded or post_degraded or recovered):
            return

        error_types = dict(after.get("recent_error_types") or {})
        failure_type = "PROVIDER_ERROR"
        if any(
            "rate" in str(name).lower() and "limit" in str(name).lower() for name in error_types
        ):
            failure_type = "RATE_LIMITED"

        event = {
            "source": "provider_performance",
            "kind": (
                "provider_recovered"
                if recovered and not post_degraded
                else "persistent_provider_degradation"
            ),
            "failure_type": failure_type,
            "provider": provider_name,
            "model": after.get("latest_model") or model_name,
            "task_type": state.get("task_type"),
            "pre_degraded": pre_degraded,
            "post_degraded": post_degraded,
            "recovered": recovered,
            "iteration": total_iterations,
            "adaptation_cost": float(
                after.get("recent_incident_failure_count")
                or after.get("failure_streak")
                or before.get("failure_streak")
                or 0.0
            ),
            "time_to_recover_seconds": after.get("time_to_recover_seconds"),
            "degradation_reasons": list(
                after.get("degradation_reasons") or before.get("degradation_reasons") or []
            ),
            "recent_error_types": error_types,
            "score_before": before.get("score"),
            "score_after": after.get("score"),
            "latency_trend_before": before.get("latency_trend"),
            "latency_trend_after": after.get("latency_trend"),
            "failure_streak_before": before.get("failure_streak"),
            "failure_streak_after": after.get("failure_streak"),
            "success_streak_after": after.get("success_streak"),
        }
        _add_event(state, "degradation_events", event)
        state["_provider_degradation_after"] = after
        state["_provider_degradation_recorded"] = True

    def _resolve_provider_degradation_runtime(
        self,
        state: Dict[str, Any],
    ) -> tuple[Optional[Any], Optional[str], Optional[str]]:
        """Resolve the active provider-performance tracker and target provider name."""
        if self.turn_executor is None:
            return None, None, None

        provider_context = getattr(self.turn_executor, "_provider_context", None)
        if provider_context is None:
            return None, None, None

        provider = getattr(provider_context, "provider", None)
        model_name = getattr(provider_context, "model", None)
        tracker = None
        if provider is not None:
            tracker = getattr(provider, "tracker", None)
            if tracker is None:
                tracker = getattr(getattr(provider, "engine", None), "tracker", None)

        provider_name = None
        provider_hints = dict(state.get("_topology_provider_hints") or {})
        hinted_provider = provider_hints.get("provider_hint")
        if isinstance(hinted_provider, str) and hinted_provider:
            provider_name = hinted_provider
        elif provider is not None:
            candidate_name = getattr(provider, "name", None)
            if (
                isinstance(candidate_name, str)
                and candidate_name
                and candidate_name != "smart-router"
            ):
                provider_name = candidate_name

        return tracker, provider_name, model_name

    @staticmethod
    def _topology_feedback_status(decision: EvaluationDecision) -> str:
        """Map loop evaluation decisions into topology feedback statuses."""
        if decision == EvaluationDecision.COMPLETE:
            return "completed"
        if decision == EvaluationDecision.FAIL:
            return "failed"
        return "resolved"

    def _apply_backslide_guard(
        self,
        evaluation: EvaluationResult,
        backslide_threshold: float = -0.10,
    ) -> EvaluationResult:
        """Downgrade COMPLETE to CONTINUE if score velocity indicates backslide.

        A significant drop in score from the previous turn (velocity below
        ``backslide_threshold``) means the model regressed and should not be
        considered complete yet.  Uses ``self._score_history`` to compute velocity.

        Args:
            evaluation:          EvaluationResult from the current turn.
            backslide_threshold: Velocity below this value triggers downgrade.

        Returns:
            Possibly-modified EvaluationResult (new object if downgraded).
        """
        from victor.framework.evaluation_nodes import (
            EvaluationDecision,
            EvaluationResult,
        )

        score = evaluation.score
        self._score_history.append(score)
        if len(self._score_history) < 2:
            return evaluation

        velocity = self._score_history[-1] - self._score_history[-2]
        if evaluation.decision == EvaluationDecision.COMPLETE and velocity < backslide_threshold:
            logger.debug(
                "Backslide guard: score %.2f → %.2f (velocity %.2f < %.2f); "
                "downgrading COMPLETE to CONTINUE",
                self._score_history[-2],
                self._score_history[-1],
                velocity,
                backslide_threshold,
            )
            return EvaluationResult(
                decision=EvaluationDecision.CONTINUE,
                score=score,
                reason=(
                    f"Backslide guard: velocity {velocity:.2f} below threshold "
                    f"{backslide_threshold:.2f} — deferring completion"
                ),
                metrics=evaluation.metrics,
                metadata=evaluation.metadata,
            )
        return evaluation

    def _detect_phase(
        self,
        iteration: int,
        state: Dict[str, Any],
        perception: Perception,
    ) -> TaskPhase:
        """Detect the current task phase based on iteration and state.

        Args:
            iteration: Current iteration number
            state: Current loop state
            perception: Current perception result

        Returns:
            Detected task phase
        """
        from victor.core.shared_types import ConversationStage

        # Map conversation stage to task phase
        stage = perception.action_intent.stage if hasattr(perception, "action_intent") else None

        # Simple phase detection based on iteration and stage
        if iteration == 1:
            # First iteration is always exploration
            return TaskPhase.EXPLORATION
        elif stage in (ConversationStage.PLANNING,):
            return TaskPhase.PLANNING
        elif stage in (ConversationStage.EXECUTION,):
            return TaskPhase.EXECUTION
        elif stage in (ConversationStage.VERIFICATION, ConversationStage.COMPLETION):
            return TaskPhase.REVIEW
        else:
            # Default to EXECUTION for middle iterations
            return TaskPhase.EXECUTION if iteration > 1 else TaskPhase.EXPLORATION

    def _calculate_research_progress(self, iteration: int, max_iterations: int) -> int:
        """Calculate research progress percentage.

        Research has 4 phases: discover(25%), search(25%), analyze(25%), synthesize(25%)
        Each phase gets roughly equal iterations.

        Args:
            iteration: Current iteration number
            max_iterations: Maximum iterations for this task

        Returns:
            Progress percentage (0-100)
        """
        # Calculate which phase we're in (4 phases)
        phase_size = max_iterations // 4
        phase_num = min(3, (iteration - 1) // phase_size)  # 0-3
        base_progress = phase_num * 25  # 0, 25, 50, 75

        # Calculate progress within current phase
        iteration_in_phase = (iteration - 1) % phase_size
        phase_progress = int((iteration_in_phase / phase_size) * 25) if phase_size > 0 else 0

        return base_progress + phase_progress

    def _get_current_research_phase(self, state: Dict[str, Any]) -> str:
        """Get current research phase based on task phase.

        Args:
            state: Current loop state

        Returns:
            Research phase name (discover, search, analyze, synthesize)
        """
        from victor.core.shared_types import TaskPhase

        task_phase = state.get("task_phase", TaskPhase.EXPLORATION)

        # Map task phases to research phases
        phase_map = {
            TaskPhase.EXPLORATION: "discover",
            TaskPhase.PLANNING: "discover",
            TaskPhase.EXECUTION: "search",  # or "analyze" depending on iteration
            TaskPhase.REVIEW: "synthesize",
        }

        # Refine EXECUTION phase detection
        if task_phase == TaskPhase.EXECUTION:
            iteration = state.get("iteration", 1)
            if iteration > (self.max_iterations // 2):
                return "analyze"  # Second half of execution is analysis

        return phase_map.get(task_phase, "discover")

    def _count_papers_found(
        self, conversation_history: Optional[List[Dict[str, Any]]] = None
    ) -> int:
        """Count unique arXiv papers mentioned in conversation.

        Args:
            conversation_history: Conversation history to search

        Returns:
            Number of unique papers found
        """
        import re

        papers = set()

        # Search in conversation history
        if conversation_history:
            for msg in conversation_history:
                content = msg.get("content", "") if isinstance(msg, dict) else str(msg)
                # Match arXiv IDs like 1234.56789 or arXiv:1234.56789
                arxiv_pattern = r"\b(\d{4}\.\d{5,})\b"
                for match in re.findall(arxiv_pattern, content):
                    papers.add(match)

        # Also search in tool results if available
        # (This would require accessing the tool results from state)

        return len(papers)

    @staticmethod
    def _build_fast_path_plan(
        perception: Perception,
        state: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Build a minimal execution plan when planning is intentionally skipped."""
        return {
            "planning_skipped": True,
            "query": state.get("query", ""),
            "task_type": state.get("task_type", "unknown"),
            "perception": perception.to_dict(),
        }

    def _maybe_parse_batch_plan(self, state: Dict[str, Any], plan: Any) -> None:
        """Detect and parse a batch plan from the PLAN step output.

        FEP-0041: when the plan is a dict with a 'steps' key, parse it
        into a BatchPlan and store it as state["_batch_plan"]. The ACT
        step checks for this and dispatches to BatchExecutionRuntime
        instead of the single-call executor.

        The PLAN step normally returns a CompletionResponse (or a plain
        string): a batch plan arrives as JSON in the content — bare or in
        a ```json fence. Structured extraction runs before the dict check;
        anything that doesn't yield a steps-bearing dict falls through to
        the normal plan path.
        """
        if not isinstance(plan, dict):
            candidate = self._extract_batch_plan_candidate(plan)
            if candidate is None:
                # A subsequent non-batch plan clears any stale detection.
                state.pop("_batch_plan", None)
                return
            plan = candidate
        from victor.core.batch_plan import parse_batch_plan

        batch = parse_batch_plan(plan)
        if batch is not None:
            state["_batch_plan"] = batch
            logger.info(
                "FEP-0041: batch plan detected (%d steps, rationale=%r)",
                len(batch.steps),
                batch.rationale[:60] if batch.rationale else "",
            )
        else:
            state.pop("_batch_plan", None)

    @staticmethod
    def _extract_batch_plan_candidate(plan: Any) -> Optional[Dict[str, Any]]:
        """Extract a dict-shaped plan candidate from a non-dict PLAN output.

        Handles the production shapes: ``CompletionResponse``-like objects
        (``.content`` text) and plain strings. Strips a leading ```json
        fence, parses JSON, and returns the dict only when it looks like a
        plan — anything else returns ``None`` so callers fall through.
        """
        import json

        if isinstance(plan, str):
            text = plan
        else:
            text = getattr(plan, "content", None)
            if not isinstance(text, str):
                return None
        text = text.strip()
        if text.startswith("```"):
            # Drop the opening fence line and a trailing fence.
            lines = text.splitlines()
            if len(lines) >= 2:
                text = "\n".join(lines[1:-1] if lines[-1].strip() == "```" else lines[1:])
        try:
            data = json.loads(text)
        except (json.JSONDecodeError, ValueError):
            return None
        if isinstance(data, dict) and "steps" in data:
            return data
        return None

    async def _plan(
        self,
        perception: Perception,
        state: Dict[str, Any],
    ) -> Any:
        """Generate execution plan.

        Uses existing PlanningCoordinator if available.
        """
        # Check if orchestrator has planning capabilities
        if hasattr(self.orchestrator, "planning_coordinator"):
            # Use existing PlanningCoordinator.chat_with_planning()
            planning_coordinator = self.orchestrator.planning_coordinator
            result = await planning_coordinator.chat_with_planning(
                state.get("query", ""),
            )
            return result

        # Fallback: Use orchestrator directly
        if hasattr(self.orchestrator, "plan"):
            return await self.orchestrator.plan(
                state.get("query", ""),
                context=state,
            )

        # Minimal fallback: return perception as plan
        return {"perception": perception.to_dict()}

    def _record_spin_and_ratchet(self, turn_result: Any) -> None:
        """Update the shared SpinDetector + advance the temperature ratchet from one turn's result.

        Shared by the buffered (``_act``) and streaming (``run_streaming``) paths so both detect spin
        and escalate temperature identically (ADR-013): a tool-using turn is progress (reset); a
        stalled/spinning turn escalates temperature for the next turn's resolution. The ratchet lives
        on the orchestrator so the resolver reads the same instance.
        """
        if turn_result is None:
            return
        # Defensive reads: in production turn_result is a full TurnResult, but the loop must not crash
        # the turn if a partial result reaches here (a missing field just means "no tool activity").
        has_tool_calls = bool(getattr(turn_result, "has_tool_calls", False))
        tool_results = getattr(turn_result, "tool_results", None)
        tool_names = set()
        if has_tool_calls and tool_results:
            tool_names = {r.get("tool_name", "") for r in tool_results}
        self.spin_detector.record_turn(
            has_tool_calls=has_tool_calls,
            all_blocked=bool(getattr(turn_result, "all_tools_blocked", False)),
            tool_names=tool_names,
            tool_count=getattr(turn_result, "tool_calls_count", 0),
            tool_signatures=getattr(turn_result, "tool_signatures", ()),
        )
        ratchet = getattr(getattr(self, "orchestrator", None), "temperature_ratchet_state", None)
        if ratchet is not None:
            from victor.framework.temperature import SpinSignal

            ratchet.record_turn(
                SpinSignal(
                    spin_state=getattr(self.spin_detector.state, "value", "normal"),
                    consecutive_no_tool_turns=getattr(
                        self.spin_detector, "consecutive_no_tool_turns", 0
                    ),
                    made_progress=has_tool_calls,
                )
            )

    async def _execute_batch_plan(self, batch_plan: Any, state: Dict[str, Any]) -> Any:
        """Execute a FEP-0041 batch plan: sequential tool calls, one turn.

        Delegates to BatchExecutionRuntime (agent services layer) which
        calls the ToolPipeline for each step. Returns a BatchResult
        that EVALUATE can inspect: step_results, all_succeeded, error.
        """
        from victor.agent.services.batch_execution_runtime import BatchExecutionRuntime

        tool_pipeline = self._resolve_tool_pipeline()
        if tool_pipeline is None:
            logger.warning("FEP-0041: no tool pipeline available; batch plan skipped")
            state.pop("_batch_plan", None)
            return None

        runtime = BatchExecutionRuntime(tool_pipeline)
        context = {"query": state.get("query", ""), "session_id": state.get("session_id")}
        result = await runtime.execute(batch_plan, context)
        state.pop("_batch_plan", None)  # one-shot: don't re-execute
        logger.info(
            "FEP-0041: batch executed — %d/%d steps succeeded",
            sum(1 for r in result.step_results if r.success),
            len(batch_plan.steps),
        )
        return result

    def _resolve_tool_pipeline(self) -> Any:
        """Find the ToolPipeline from the orchestrator (or None)."""
        orchestrator = getattr(self, "orchestrator", None)
        if orchestrator is None:
            return None
        for attr in ("tool_pipeline", "_tool_pipeline", "pipeline"):
            pipeline = getattr(orchestrator, attr, None)
            if pipeline is not None and hasattr(pipeline, "_execute_single_call"):
                return pipeline
        return None

    async def _act(
        self,
        plan: Any,
        state: Dict[str, Any],
    ) -> Any:
        """Execute a single turn: one LLM call + tool execution.

        When turn_executor is available, calls execute_turn()
        for true single-turn execution (no nested loops). Falls back to
        orchestrator methods when coordinator is not available.

        Returns:
            TurnResult when using turn_executor, or Any from fallbacks.
        """
        query = state.get("query", "")

        # FEP-0041: batch plan dispatch — if the PLAN step emitted a
        # batch plan, execute all steps directly (no LLM round-trips
        # between calls). EVALUATE sees the BatchResult after.
        batch_plan = state.get("_batch_plan")
        if batch_plan is not None:
            return await self._execute_batch_plan(batch_plan, state)

        # PRIMARY: Use turn_executor for single-turn (no nested loop)
        if self.turn_executor is not None:

            task_classification = state.get("_task_classification")
            is_qa = state.get("_is_qa_task", False)
            runtime_context_overrides = self._get_runtime_context_overrides(state)
            if self._should_execute_team_plan(runtime_context_overrides):
                team_turn = await self._execute_team_plan(
                    plan,
                    state,
                    runtime_context_overrides,
                )
                if team_turn is not None:
                    return team_turn
            enable_thinking = bool(
                state.get("enable_thinking")
                or (
                    isinstance(runtime_context_overrides, dict)
                    and runtime_context_overrides.get("execution_mode") == "escalated_single_agent"
                )
            )

            synthesize_from_tool_evidence = getattr(
                self.turn_executor,
                "synthesize_from_tool_evidence",
                None,
            )
            if (
                state.pop("_force_synthesis_next", False)
                and state.get("_successful_tool_evidence")
                and callable(synthesize_from_tool_evidence)
            ):
                turn_result = await synthesize_from_tool_evidence(
                    recovery_reason="successful tool evidence is ready for synthesis"
                )
            else:
                turn_result = await self.turn_executor.execute_turn(
                    user_message=query,
                    task_classification=task_classification,
                    is_qa_task=is_qa,
                    enable_thinking=enable_thinking,
                    intent=state.get("perception", {}).get("intent"),
                    task_type=state.get("task_type"),
                    runtime_context_overrides=runtime_context_overrides,
                )

            return turn_result

        # FALLBACK: Use orchestrator methods (legacy path, nested loops)
        if hasattr(self.orchestrator, "chat"):
            return await self.orchestrator.chat(query)

        if hasattr(self.orchestrator, "execute"):
            return await self.orchestrator.execute(plan, state)

        if hasattr(self.orchestrator, "run"):
            return await self.orchestrator.run(query)

        return {"plan_executed": True, "plan": plan}

    @staticmethod
    def _should_execute_team_plan(
        runtime_context_overrides: Optional[Dict[str, Any]],
    ) -> bool:
        """Check whether topology preparation resolved a concrete team execution."""
        return bool(
            isinstance(runtime_context_overrides, dict)
            and runtime_context_overrides.get("execution_mode") == "team_execution"
            and runtime_context_overrides.get("team_name")
        )

    async def _execute_team_plan(
        self,
        plan: Any,
        state: Dict[str, Any],
        runtime_context_overrides: Optional[Dict[str, Any]],
    ) -> Optional["TurnResult"]:
        """Execute a topology-selected team plan through framework team runtime."""
        from victor.agent.services.turn_execution_runtime import TurnResult
        from victor.framework.team_runtime import run_configured_team
        from victor.providers.base import CompletionResponse

        if not isinstance(runtime_context_overrides, dict):
            return None

        task_classification = state.get("_task_classification")
        complexity_value = getattr(task_classification, "complexity", None)
        if hasattr(complexity_value, "value"):
            complexity_value = complexity_value.value
        if complexity_value is None:
            complexity_value = state.get("task_complexity") or state.get("perception", {}).get(
                "complexity",
                "medium",
            )

        team_execution = await run_configured_team(
            self.orchestrator,
            goal=state.get("query", ""),
            task_type=str(state.get("task_type") or "unknown"),
            complexity=str(complexity_value or "medium"),
            preferred_team=runtime_context_overrides.get("team_name"),
            preferred_formation=runtime_context_overrides.get("formation_hint"),
            max_workers=runtime_context_overrides.get("max_workers"),
            tool_budget=runtime_context_overrides.get("tool_budget"),
            context=self._build_team_execution_context(plan, state, runtime_context_overrides),
        )
        if team_execution is None:
            return None

        resolved_team, team_result = team_execution
        final_output = (
            team_result.final_output.strip() or team_result.error or "Team execution completed."
        )
        response = CompletionResponse(
            content=final_output,
            role="assistant",
            stop_reason="team_execution_completed",
            metadata={
                "execution_mode": "team_execution",
                "team_name": resolved_team.team_name,
                "team_display_name": resolved_team.display_name,
                "formation": resolved_team.formation.value,
                "team_success": bool(team_result.success),
                "member_count": resolved_team.member_count,
                "total_tool_calls": team_result.total_tool_calls,
            },
        )
        if self.turn_executor is not None:
            response = await self.turn_executor.govern_response(response)
        return TurnResult(
            response=response,
            tool_results=[],
            has_tool_calls=False,
            tool_calls_count=0,
            all_tools_blocked=not team_result.success,
            is_qa_response=False,
        )

    @staticmethod
    def _build_team_execution_context(
        plan: Any,
        state: Dict[str, Any],
        runtime_context_overrides: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Build shared context for framework team execution."""
        context: Dict[str, Any] = {
            "query": state.get("query", ""),
            "plan": plan,
            "task_type": state.get("task_type"),
            "task_complexity": state.get("task_complexity"),
            "perception": state.get("perception"),
            "topology_plan": state.get("topology_plan"),
        }
        for key in (
            "team_name",
            "team_display_name",
            "formation_hint",
            "topology_action",
            "topology_kind",
            "topology_metadata",
            "provider_hint",
            "max_workers",
            "worktree_isolation",
            "materialize_worktrees",
            "dry_run_worktrees",
            "cleanup_worktrees",
        ):
            value = runtime_context_overrides.get(key)
            if value is not None:
                context[key] = value
        return context

    def _is_complete_response(self, response: str) -> bool:
        """Check if response appears to be a complete answer.

        Heuristics for completion:
        - Contains complete code blocks
        - Contains summary/conclusion phrases
        - Direct answer format ("Here is...", "The answer is...")
        - Sufficient length (>150 chars)
        - NOT a continuation request ("Would you like...", "Should I...")

        Args:
            response: The model's response text

        Returns:
            True if response appears complete, False otherwise
        """
        if not response or len(response.strip()) < 150:
            return False

        response_lower = response.lower()

        # Continuation indicators (NOT complete)
        continuation_patterns = [
            "would you like",
            "should i",
            "do you want",
            "shall i",
            "would you prefer",
            "let me know if",
            "would you like me to continue",
        ]

        for pattern in continuation_patterns:
            if pattern in response_lower:
                return False

        # Completion indicators
        completion_patterns = [
            "here is",
            "here's",
            "the answer is",
            "the solution is",
            "in conclusion",
            "to summarize",
            "in summary",
            "the code above",
            "the following code",
            "as shown",
        ]

        has_completion_indicator = any(pattern in response_lower for pattern in completion_patterns)

        # Check for complete code blocks
        has_complete_code = "```" in response and response.count("```") >= 2

        # Check for structured response (headings, lists)
        has_structure = any(marker in response for marker in ["## ", "1.", "-", "*"])

        # Complete if: has indicators OR (has code/structure + sufficient length)
        return (
            has_completion_indicator
            or (has_complete_code and len(response) > 300)
            or (has_structure and len(response) > 400)
        )

    def _is_continuation_request(self, response: str) -> bool:
        """Check if response is asking for continuation direction."""
        return response_classification.is_continuation_request(response)

    def _is_intent_only_response(self, response: str) -> bool:
        """True when the response is pure future-intent narration.

        Shared implementation: victor.framework.response_classification
        (EnhancedCompletionEvaluator used to carry a hand-synced copy).
        """
        return response_classification.is_intent_only_response(response)

    @staticmethod
    def _build_rubric_evaluator(strategy: str, rubric_complete_fn: Any):
        """Select the rubric completion evaluator, enforcing the ADR-011 fallback contract.

        Rubric completion (ADR-009 / EVR-3) is trusted ONLY with a calibrated LLM judge.
        Returns:
          - the LLM-judge evaluator when ``strategy`` is rubric/hybrid AND a
            ``rubric_complete_fn`` is injected (the caller must back it with a calibrated
            model — gemma4:31b α=0.865 real-trajectory, or llama3.3:70b α=1.000; see
            benchmarks/judge_calibration/FINDINGS.md);
          - ``None`` otherwise — which the completion cascade treats as "defer to enhanced".

        Crucially, a rubric/hybrid strategy WITHOUT an LLM judge returns None rather than the
        no-LLM HeuristicRubricJudge: that heuristic scored α=−0.092 in calibration (worse than
        the enhanced baseline), so silently using it would degrade completion decisions.
        """
        if strategy not in ("rubric", "hybrid"):
            return None
        if rubric_complete_fn is None:
            logger.warning(
                "[RubricCompletion] completion_strategy=%s requested but no LLM judge "
                "(rubric_complete_fn) was injected. The heuristic judge is uncalibrated "
                "(a=-0.092); reverting to enhanced completion per the ADR-011 fallback "
                "contract. Inject a calibrated judge to enable rubric completion.",
                strategy,
            )
            return None
        from victor.framework.rubric_completion import (
            AsyncRubricCompletionEvaluator,
            LLMRubricJudge,
        )

        logger.info("[RubricCompletion] ENABLED (LLM judge) — strategy=%s", strategy)
        return AsyncRubricCompletionEvaluator(LLMRubricJudge(rubric_complete_fn))

    async def _rubric_completion_result(
        self, perception: Any, action_result: Any, state: Dict[str, Any]
    ) -> Optional[EvaluationResult]:
        """Rubric-based completion verdict (ADR-009), for completion_strategy in {"rubric","hybrid"}.

        Returns ``None`` to defer to the enhanced/legacy cascade when not applicable: no rubric
        evaluator (other strategy), not a ``TurnResult``, tools still pending, or empty content.
        Duck-types the sync heuristic evaluator (``.evaluate``) vs the async LLM-judge evaluator
        (``.aevaluate``). For ``"hybrid"``, a rubric COMPLETE is confirmed only if the enhanced
        evaluator also says COMPLETE — this cancels the rubric judge's observed over-completion on
        intent statements (calibration κ≈0.5) while keeping its anti-under-scoring on real answers.
        """
        evaluator = self.rubric_completion_evaluator
        if evaluator is None:
            return None
        from victor.agent.services.turn_execution_runtime import TurnResult

        if not isinstance(action_result, TurnResult) or action_result.has_tool_calls:
            return None
        content = (getattr(action_result, "content", "") or "").strip()
        if not content:
            return None
        task_family = str(state.get("task_type") or "general")
        if hasattr(evaluator, "aevaluate"):
            result = await evaluator.aevaluate(
                task_family=task_family, content=content, context=state
            )
        else:
            result = evaluator.evaluate(task_family=task_family, content=content, context=state)

        if (
            self.config.completion_strategy == "hybrid"
            and result.complete
            and self.enhanced_completion_evaluator is not None
        ):
            enhanced = await self.enhanced_completion_evaluator.evaluate(
                perception=perception,
                action_result=action_result,
                state=state,
                fulfillment_detector=self.fulfillment,
                spin_detector=self.spin_detector,
            )
            if enhanced.decision != EvaluationDecision.COMPLETE:
                return EvaluationResult(
                    decision=EvaluationDecision.CONTINUE,
                    score=result.aggregate,
                    reason=f"[hybrid] rubric COMPLETE but enhanced disagreed: {enhanced.reason[:80]}",
                    metadata={"rubric_completion": result.to_dict()},
                )

        decision = EvaluationDecision.COMPLETE if result.complete else EvaluationDecision.CONTINUE
        return EvaluationResult(
            decision=decision,
            score=result.aggregate,
            reason=f"[rubric] {result.reason}",
            metadata={"rubric_completion": result.to_dict()},
        )

    def _is_terminal_answer(self, action_result: Any) -> bool:
        """True when a no-tool turn delivered a genuine final answer (not narration / a question).

        Mirrors the legacy terminal-answer rule: a substantial response (or any response after
        prior tool usage) with no pending tool calls that is neither intent-only narration
        ("I'll now read…") nor a continuation request ("Would you like me to…"). Used to complete
        promptly even when EnhancedCompletionEvaluator under-scores a finished answer — without it
        the loop burns low-confidence retries restating the answer (FEP-0007 cutover verbosity fix).
        """
        from victor.agent.services.turn_execution_runtime import TurnResult

        if not isinstance(action_result, TurnResult):
            return False
        if action_result.has_tool_calls or not action_result.has_content:
            return False
        content = action_result.content.strip()
        had_prior_tool_usage = getattr(self.spin_detector, "total_tool_calls", 0) > 0
        is_substantial = len(content) > 100
        if not (had_prior_tool_usage or is_substantial):
            return False
        # Before ANY tool usage, a future-tense plan is narration, not a
        # delivered answer ("Let me create the file...") — accepting it as
        # terminal let zero-work turns complete (observed in multi-agent runs:
        # write-capable members finished without calling a single tool).
        if not had_prior_tool_usage and self._is_future_intent_narration(content):
            return False
        # A refusal / "I can't do this" is not a delivered answer. Treating it as
        # terminal would force a high-confidence COMPLETE (success=True) for a turn
        # that declined the task — so exclude it like narration and questions.
        return (
            not self._is_continuation_request(content)
            and not self._is_intent_only_response(content)
            and not self._is_refusal_response(content)
        )

    def _is_future_intent_narration(self, content: str) -> bool:
        """True when the response OPENS as a plan for future work.

        First-line startswith only: a substantive answer that contains
        "Let me show an example" mid-text is a real answer, not narration.
        """
        return response_classification.is_future_intent_narration(content)

    def _is_refusal_response(self, content: str) -> bool:
        """True when the final answer declines/aborts the task (a non-answer)."""
        return response_classification.is_refusal_response(content)

    async def _evaluate(
        self,
        perception: Perception,
        action_result: Any,
        state: Dict[str, Any],
    ) -> EvaluationResult:
        """EVALUATE seam wrapper: record effects, run the core cascade, gate COMPLETE.

        The effect gate (ADR-010 / EVR-4) wraps the whole completion cascade as a post-filter —
        the core has ~10 COMPLETE return points across strategies, and the gate must apply to
        all of them as a precondition. With the gate disabled (the default) both calls are
        strict no-ops and the core's result is returned unchanged (ADR-012 parity guarantee).
        """
        gate = getattr(self, "effect_gate", None)
        if gate is not None:
            gate.record(action_result, state)
        from victor.agent.services.turn_execution_runtime import TurnResult

        if isinstance(action_result, TurnResult) and action_result.disposition.is_failure:
            # Retain effect receipts, but do not spend another model call judging
            # a source-classified failure or let fallback prose establish success.
            evaluation = EvaluationResult(
                decision=EvaluationDecision.FAIL,
                score=0.0,
                reason=f"ACT stopped ({action_result.disposition.value})",
            )
        else:
            evaluation = await self._evaluate_core(perception, action_result, state)
        if gate is not None:
            evaluation = await gate.apply(evaluation, action_result, state)
        # EVR-6: online per-turn auditor — a second post-filter on the same seam (no-op when off).
        auditor = getattr(self, "per_turn_auditor", None)
        if auditor is not None:
            evaluation = auditor.apply(evaluation, action_result, state)
        criteria_gate = getattr(self, "criteria_gate", None)
        if criteria_gate is not None:
            evaluation = await criteria_gate.apply(evaluation, action_result, state)
        return evaluation

    async def _evaluate_core(
        self,
        perception: Perception,
        action_result: Any,
        state: Dict[str, Any],
    ) -> EvaluationResult:
        """Evaluate progress and decide next action.

        When action_result is a TurnResult (single-turn mode), uses
        turn-level signals (tool calls, spin detection, Q&A shortcut)
        in addition to fulfillment checks. This replaces the nudge/spin
        logic that was previously inside TurnExecutor's while-loop.

        Enhanced Completion Detection:
        If enable_enhanced_completion is True, uses requirement-driven
        completion detection with multi-signal fusion for more accurate
        and earlier stopping when task requirements are satisfied.
        """
        clarification = self._evaluation_policy.get_clarification_decision(perception)
        if clarification.requires_clarification:
            return EvaluationResult(
                decision=EvaluationDecision.FAIL,
                score=clarification.confidence,
                reason=f"Clarification required: {clarification.reason}",
                metadata={
                    "requires_clarification": True,
                    "clarification_prompt": clarification.prompt,
                },
            )

        try:
            from victor.agent.services.turn_execution_runtime import TurnResult

            if isinstance(action_result, TurnResult):
                raw_response_metadata = getattr(action_result.response, "metadata", None)
                response_metadata = (
                    raw_response_metadata if isinstance(raw_response_metadata, dict) else {}
                )
                # The ACT primitive may signal a HIGH-confidence task completion (no pending
                # tools) — e.g. the streaming executor's task-completion detector. Honor it as an
                # immediate COMPLETE so the loop stops promptly instead of leaning on the
                # under-scoring completion evaluator (FEP-0007 cutover tune-up).
                if response_metadata.get("forced_task_completion") and not getattr(
                    action_result, "has_tool_calls", False
                ):
                    return EvaluationResult(
                        decision=EvaluationDecision.COMPLETE,
                        score=0.95,
                        reason="Task-completion active signal (HIGH confidence, no pending tools)",
                        metadata={"forced_task_completion": True},
                    )
                if (
                    response_metadata.get("deterministic_tool_execution")
                    and action_result.successful_tool_count > 0
                    and action_result.failed_tool_count == 0
                ):
                    return EvaluationResult(
                        decision=EvaluationDecision.COMPLETE,
                        score=0.9,
                        reason=("Deterministic read-only tool execution completed successfully"),
                        metadata={"successful_tool_progress": True},
                    )
                if response_metadata.get("agentic_loop_synthesis") and action_result.has_content:
                    # The forced-synthesis path can fire after just a couple
                    # of tool calls (via `_force_synthesis_next` in evaluate)
                    # before the model has actually written a deliverable.
                    # Failure modes we've seen on this path:
                    #   - short narrative ("Now let me read X")
                    #   - markdown code-block tool-call attempts
                    #     (```` ```graph fan_in``` ````)
                    #   - tool-call pseudocode as inline text
                    #     ("read(path='Cargo.toml', offset=0, limit=80)\n..."),
                    #     which can run 200+ chars without containing any
                    #     real document structure.
                    # A real synthesis (e.g. an init.md) BOTH has markdown
                    # structure (headers) AND substantial length. Require
                    # both — otherwise the loop continues and the model
                    # gets another turn to issue real function calls or
                    # write the deliverable.
                    _synth_content = getattr(action_result.response, "content", "") or ""
                    _stripped = _synth_content.strip()
                    _has_markdown_header = _stripped.startswith("#") or "\n#" in _synth_content
                    _looks_substantive = _has_markdown_header and len(_stripped) >= 200
                    if _looks_substantive:
                        return EvaluationResult(
                            decision=EvaluationDecision.COMPLETE,
                            score=0.9,
                            reason="Synthesized final response from successful tool evidence",
                        )
                    return EvaluationResult(
                        decision=EvaluationDecision.RETRY,
                        score=0.4,
                        reason=(
                            "Forced synthesis did not produce a final document "
                            f"({len(_stripped)} chars, markdown header="
                            f"{_has_markdown_header}); retrying so the model "
                            "can either make real function-call tool calls or "
                            "write the deliverable"
                        ),
                    )
                if response_metadata.get("execution_mode") == "team_execution":
                    if response_metadata.get("team_success", True) and action_result.has_content:
                        return EvaluationResult(
                            decision=EvaluationDecision.COMPLETE,
                            score=0.92,
                            reason="Framework team execution completed with synthesized output",
                        )
                    return EvaluationResult(
                        decision=EvaluationDecision.FAIL,
                        score=0.2,
                        reason="Framework team execution did not produce a usable final output",
                    )
        except Exception:
            pass

        # RUBRIC: task-adaptive rubric completion (ADR-009), opt-in via completion_strategy in
        # {"rubric","hybrid"}. Returns None to defer to the enhanced/legacy cascade when not applicable.
        rubric_result = await self._rubric_completion_result(perception, action_result, state)
        if rubric_result is not None:
            return rubric_result

        # ENHANCED: Use EnhancedCompletionEvaluator if enabled
        if self.enhanced_completion_evaluator is not None and self._should_use_enhanced_evaluation(
            action_result
        ):
            try:
                enhanced_result = await self.enhanced_completion_evaluator.evaluate(
                    perception=perception,
                    action_result=action_result,
                    state=state,
                    fulfillment_detector=self.fulfillment,
                    spin_detector=self.spin_detector,
                )
                # Log enhanced evaluation decision for observability
                logger.info(
                    f"[EnhancedCompletion] Decision: {enhanced_result.decision.value}, "
                    f"Score: {enhanced_result.score:.2f}, "
                    f"Reason: {enhanced_result.reason[:100]}"
                )
                tool_progress_result = self._normalize_successful_tool_progress(
                    enhanced_result,
                    action_result,
                )
                if tool_progress_result is not enhanced_result:
                    logger.info(
                        "[EnhancedCompletion] Converted low-confidence retry to progress "
                        "because successful tools produced execution evidence"
                    )
                    state["_successful_tool_evidence"] = True
                    # NOTE: we intentionally do NOT set `_force_synthesis_next`
                    # here. Setting it after every successful tool batch made
                    # the next iteration call `synthesize_from_tool_evidence`
                    # instead of running a normal model turn — at which point
                    # the recovery prompt ("Please provide your response now
                    # based on the information gathered") was answered by the
                    # model with tool-call pseudocode or narration like
                    # "Let me read more files", because the model had not
                    # actually finished gathering data after a single batch.
                    # The signal `_successful_tool_evidence` already lets the
                    # loop trigger a final synthesis if it terminates without
                    # a written answer; forcing it on every successful turn
                    # is the bug.
                    return tool_progress_result
                # A clear final answer (no pending tools, substantial, not narration/question) is
                # COMPLETE even when the evaluator under-scored it — otherwise the loop retries a
                # finished answer, restating it. Mirrors the legacy terminal-answer rule below
                # (FEP-0007 cutover verbosity fix).
                if enhanced_result.decision in (
                    EvaluationDecision.RETRY,
                    EvaluationDecision.CONTINUE,
                ) and self._is_terminal_answer(action_result):
                    logger.info(
                        "[EnhancedCompletion] Overriding low-confidence %s -> COMPLETE: final "
                        "answer delivered with no pending tools",
                        enhanced_result.decision.value,
                    )
                    return EvaluationResult(
                        decision=EvaluationDecision.COMPLETE,
                        score=max(enhanced_result.score, 0.8),
                        reason=(
                            "Final answer delivered with no pending tools — completing despite "
                            "low completion score"
                        ),
                        metadata={"terminal_answer_override": True},
                    )
                return self._apply_low_confidence_retry_budget(enhanced_result, state)
            except Exception as e:
                # Graceful degradation: fall back to legacy evaluation on error
                logger.warning(
                    f"[EnhancedCompletion] Evaluation failed: {e}, falling back to legacy"
                )

        # LEGACY: Original evaluation logic (preserved for backward compatibility)
        # Check for TurnResult-specific signals (single-turn mode)
        from victor.agent.services.turn_execution_runtime import TurnResult

        if isinstance(action_result, TurnResult):
            turn: TurnResult = action_result

            # Q&A shortcut: model answered without tools on a question task
            # BUT only if no tools were used earlier in the conversation
            if turn.is_qa_response and turn.has_content:
                had_prior_tools = getattr(self.spin_detector, "total_tool_calls", 0) > 0
                if not had_prior_tools:
                    return EvaluationResult(
                        decision=EvaluationDecision.COMPLETE,
                        score=0.9,
                        reason="Q&A shortcut: accepted direct answer",
                    )

            # Use shared SpinDetector for consistent detection
            spin_state = self.spin_detector.state
            if spin_state == SpinState.TERMINATED:
                # Consolidation PR 5 (seam-duplication audit Cluster 3): the
                # guided→CONTINUE / else→FAIL composition lives in
                # TerminationAuthority.spin_decision — while the caller
                # declared completion objectives that remain unmet and
                # iteration budget remains, spin results degrade to CONTINUE
                # guidance instead of terminating the run (the iteration cap
                # still bounds it). No declaration — byte-identical decisions.
                from victor.framework.termination_authority import TerminationAuthority

                authority = TerminationAuthority.for_state(state)
                spin_decision = authority.spin_decision(
                    consecutive_all_blocked=self.spin_detector.consecutive_all_blocked,
                    repetition_count=getattr(self.spin_detector, "repetition_count", 0),
                    consecutive_no_tool_turns=self.spin_detector.consecutive_no_tool_turns,
                    repetition_threshold=getattr(self.spin_detector, "REPETITION_THRESHOLD", 3),
                )
                return EvaluationResult(
                    decision=(
                        EvaluationDecision.CONTINUE
                        if spin_decision.action == "guide"
                        else EvaluationDecision.FAIL
                    ),
                    score=spin_decision.score,
                    reason=spin_decision.reason,
                )

            # Model used tools = normal progress
            if turn.has_tool_calls and spin_state == SpinState.NORMAL:
                # Check fulfillment if enabled
                if self.fulfillment:
                    try:
                        task_type = self._map_to_task_type(perception)
                        # Use auto-derived criteria from tool results
                        criteria = state.get("criteria", {})
                        auto_criteria = self.criteria_builder.build().to_dict()
                        merged_criteria = {**auto_criteria, **criteria}
                        fulfillment = await self.fulfillment.check_fulfillment(
                            task_type=task_type,
                            criteria=merged_criteria,
                            context=state,
                        )
                        if fulfillment.is_fulfilled:
                            return EvaluationResult(
                                decision=EvaluationDecision.COMPLETE,
                                score=fulfillment.score,
                                reason=f"Fulfilled: {fulfillment.reason}",
                            )
                        # Partial fulfillment — refine with edge model
                        partial_result = EvaluationResult(
                            decision=EvaluationDecision.CONTINUE,
                            score=fulfillment.score,
                            reason=f"Progress: {fulfillment.reason}",
                        )
                        return await self._refine_with_llm(partial_result, action_result, state)
                    except Exception as e:
                        logger.warning(f"Fulfillment check failed: {e}")

                # No fulfillment check — tools ran, so continue
                return EvaluationResult(
                    decision=EvaluationDecision.CONTINUE,
                    score=0.5 + min(turn.successful_tool_count * 0.1, 0.3),
                    reason=f"Tools executed: {turn.successful_tool_count} ok, "
                    f"{turn.failed_tool_count} failed",
                )

            # Detect final answers - both after tools AND direct answers
            response_text = turn.content.strip()
            had_prior_tool_usage = getattr(self.spin_detector, "total_tool_calls", 0) > 0
            is_substantial_answer = len(response_text) > 100
            if (
                not turn.has_tool_calls
                and turn.has_content
                and (had_prior_tool_usage or is_substantial_answer)
            ):
                # Model provided a substantial response without requesting tools
                # This is likely a complete answer

                # Additional check: is this a continuation request?
                is_continuation = self._is_continuation_request(turn.content)
                # Guard: intent-only narration ("I'll now read…") is NOT a final answer
                is_intent_only = self._is_intent_only_response(turn.content)

                if not is_continuation and not is_intent_only:
                    if had_prior_tool_usage and not is_substantial_answer:
                        reason = (
                            "Model provided final answer after prior tool usage "
                            f"({len(turn.content)} chars) without requesting tools"
                        )
                    else:
                        reason = (
                            "Model provided substantial response "
                            f"({len(turn.content)} chars) without requesting tools"
                        )
                    heuristic = EvaluationResult(
                        decision=EvaluationDecision.COMPLETE,
                        score=0.8,
                        reason=reason,
                    )
                    return await self._refine_with_llm(heuristic, action_result, state)
                else:
                    # Model wants to continue (e.g., "Would you like me to...")
                    return EvaluationResult(
                        decision=EvaluationDecision.CONTINUE,
                        score=0.6,
                        reason="Model offered continuation - awaiting user direction",
                    )

            # No tools, no previous tools = needs nudge (continue to retry)
            if not turn.has_tool_calls and spin_state == SpinState.NORMAL:
                return EvaluationResult(
                    decision=EvaluationDecision.CONTINUE,
                    score=0.3,
                    reason="No tools used yet — giving another chance",
                )

            # Nudge territory: inject tool-use prompt
            if spin_state == SpinState.WARNING:
                return EvaluationResult(
                    decision=EvaluationDecision.RETRY,
                    score=0.2,
                    reason="Nudge: model not using tools, retrying with prompt",
                )

        # FALLBACK: Legacy path (orchestrator.chat() returned non-TurnResult)
        if self.fulfillment and hasattr(perception, "task_type"):
            try:
                task_type = self._map_to_task_type(perception)
                fulfillment = await self.fulfillment.check_fulfillment(
                    task_type=task_type,
                    criteria=state.get("criteria", {}),
                    context=state,
                )
                if fulfillment.is_fulfilled:
                    return EvaluationResult(
                        decision=EvaluationDecision.COMPLETE,
                        score=fulfillment.score,
                        reason=f"Fulfilled: {fulfillment.reason}",
                    )
                elif fulfillment.is_partial:
                    return EvaluationResult(
                        decision=EvaluationDecision.CONTINUE,
                        score=fulfillment.score,
                        reason=f"Partial: {fulfillment.reason}",
                    )
                else:
                    return EvaluationResult(
                        decision=EvaluationDecision.RETRY,
                        score=fulfillment.score,
                        reason=f"Not fulfilled: {fulfillment.reason}",
                    )
            except Exception as e:
                logger.warning(f"Fulfillment check failed: {e}")

        # Confidence-based fallback
        return self._evaluation_policy.evaluate_confidence_progress(
            perception.confidence,
            state,
        )

    def _apply_low_confidence_retry_budget(
        self,
        evaluation: EvaluationResult,
        state: Dict[str, Any],
    ) -> EvaluationResult:
        """Bound repeated low-confidence retries in the live loop."""
        return self._evaluation_policy.apply_retry_budget(
            evaluation,
            state,
        )

    def _normalize_successful_tool_progress(
        self,
        evaluation: EvaluationResult,
        action_result: Any,
    ) -> EvaluationResult:
        """Treat successful tool batches as progress, not low-confidence retry debt."""
        if evaluation.decision != EvaluationDecision.RETRY:
            return evaluation

        try:
            from victor.agent.services.turn_execution_runtime import TurnResult

            if not isinstance(action_result, TurnResult):
                return evaluation
            if not action_result.has_tool_calls or action_result.successful_tool_count <= 0:
                return evaluation
            if not self._has_substantive_tool_evidence(action_result):
                return evaluation
        except Exception:
            return evaluation

        metadata = dict(evaluation.metadata)
        metadata["successful_tool_progress"] = True
        metadata["successful_tool_count"] = action_result.successful_tool_count
        return EvaluationResult(
            decision=EvaluationDecision.CONTINUE,
            score=max(evaluation.score, self._evaluation_policy.enhanced_progress_threshold),
            reason=(
                "Successful tools produced execution evidence: "
                f"{action_result.successful_tool_count} ok, "
                f"{action_result.failed_tool_count} failed"
            ),
            metrics=dict(evaluation.metrics),
            metadata=metadata,
        )

    @staticmethod
    def _has_substantive_tool_evidence(action_result: Any) -> bool:
        """Return True when successful tools produced more than navigation context."""
        low_information_tools = {"ls", "pwd", "tree"}
        tool_results = getattr(action_result, "tool_results", []) or []
        successful_names = {
            str(result.get("tool_name") or result.get("name") or "").strip().lower()
            for result in tool_results
            if isinstance(result, dict) and result.get("success")
        }
        successful_names.discard("")
        if not successful_names:
            return False
        return any(tool_name not in low_information_tools for tool_name in successful_names)

    def _should_use_enhanced_evaluation(self, action_result: Any) -> bool:
        """Only run enhanced evaluation when there is a real execution payload."""
        try:
            from victor.agent.services.turn_execution_runtime import TurnResult

            if isinstance(action_result, TurnResult):
                return True
        except Exception:
            pass

        if action_result is None:
            return False
        if isinstance(action_result, str):
            return bool(action_result.strip())
        return hasattr(action_result, "response") or hasattr(action_result, "content")

    async def _check_fulfillment(
        self,
        perception: Perception,
        state: Dict[str, Any],
    ) -> Any:
        """Check task fulfillment.

        Uses FulfillmentDetector.
        """
        if not self.fulfillment:
            return None

        task_type = self._map_to_task_type(perception)
        return await self.fulfillment.check_fulfillment(
            task_type=task_type,
            criteria=state.get("criteria", {}),
            context=state,
        )

    async def _refine_with_llm(
        self,
        heuristic_result: EvaluationResult,
        action_result: Any,
        state: Dict[str, Any],
    ) -> EvaluationResult:
        """Refine evaluation via TieredDecisionService (canonical decision path).

        Uses the same decision service and tier routing as all other LLM
        decisions in Victor. The tier (edge/balanced/performance) is
        determined by TieredDecisionService's per-DecisionType routing,
        which can be escalated/de-escalated based on confidence feedback.

        Falls back to heuristic_result if decision service is unavailable,
        disabled, or errors out. This is a refinement, not a replacement.

        Args:
            heuristic_result: Result from heuristic evaluation
            action_result: TurnResult from execution
            state: Current execution state

        Returns:
            Refined EvaluationResult (may be unchanged)
        """
        # Only refine ambiguous decisions (score 0.4-0.8)
        if heuristic_result.score < 0.4 or heuristic_result.score > 0.8:
            return heuristic_result

        try:
            from victor.framework.run_config import edge_refinement_enabled

            # A loop that never ran has no fixed settings; after a run, the latest ones apply.
            fixed = getattr(self, "run_config", None)
            if not (fixed.completion.edge_refinement if fixed else edge_refinement_enabled()):
                return heuristic_result

            from victor.agent.decisions.schemas import DecisionType
            from victor.agent.services.protocols.decision_service import (
                get_decision_service,
            )
            from victor.core import get_container

            decision_svc = get_decision_service(get_container())
            if decision_svc is None:
                return heuristic_result

            # Build context for TaskCompletionDecision
            response_content = ""
            if hasattr(action_result, "content"):
                response_content = action_result.content or ""

            deliverable_count = 0
            if hasattr(action_result, "successful_tool_count"):
                deliverable_count = action_result.successful_tool_count

            context = {
                "response_tail": response_content[-500:] if response_content else "",
                "deliverable_count": deliverable_count,
                "signal_count": self.spin_detector.total_tool_calls,
            }

            # Call via canonical decision service (tier-aware)
            result = await decision_svc.decide_async(
                decision_type=DecisionType.TASK_COMPLETION,
                context=context,
                heuristic_result=heuristic_result,
                heuristic_confidence=heuristic_result.score,
            )

            # Interpret TaskCompletionDecision
            decision_obj = result.result
            if decision_obj and hasattr(decision_obj, "is_complete"):
                tier = result.source  # "edge", "balanced", "performance", etc.

                if decision_obj.is_complete and decision_obj.confidence >= 0.7:
                    # High confidence from LLM — de-escalate for next call
                    if hasattr(decision_svc, "deescalate_tier"):
                        tier_adjustment = decision_svc.deescalate_tier(
                            DecisionType.TASK_COMPLETION, "high_confidence"
                        )
                        if inspect.isawaitable(tier_adjustment):
                            await tier_adjustment
                    return EvaluationResult(
                        decision=EvaluationDecision.COMPLETE,
                        score=decision_obj.confidence,
                        reason=f"LLM ({tier}): complete (phase={decision_obj.phase})",
                        metadata={"source": tier},
                    )

                elif decision_obj.phase == "stuck":
                    # Stuck — escalate for next call
                    if hasattr(decision_svc, "escalate_tier"):
                        tier_adjustment = decision_svc.escalate_tier(
                            DecisionType.TASK_COMPLETION, "stuck_phase"
                        )
                        if inspect.isawaitable(tier_adjustment):
                            await tier_adjustment
                    return EvaluationResult(
                        decision=EvaluationDecision.RETRY,
                        score=decision_obj.confidence,
                        reason=f"LLM ({tier}): agent appears stuck",
                        metadata={"source": tier},
                    )

                elif decision_obj.confidence < 0.5:
                    # Low confidence from LLM — escalate tier
                    if hasattr(decision_svc, "escalate_tier"):
                        tier_adjustment = decision_svc.escalate_tier(
                            DecisionType.TASK_COMPLETION, "low_confidence"
                        )
                        if inspect.isawaitable(tier_adjustment):
                            await tier_adjustment

            logger.debug(
                "LLM refinement: source=%s, confidence=%.2f",
                result.source,
                result.confidence,
            )

        except Exception as e:
            logger.debug("LLM refinement skipped: %s", e)

        return heuristic_result

    def _check_adaptive_termination(
        self,
        iteration: int,
        evaluation: EvaluationResult,
        state: Optional[Dict[str, Any]] = None,
        action_result: Any = None,
    ) -> Optional[AdaptiveTerminationDecision]:
        """Check if loop should adaptively terminate or extend.

        Inspired by Fast-Slow Architecture (arXiv:2604.01681):
        - "Fast" exit on detected plateau (no progress)
        - "Slow" extension when near completion

        Returns:
            AdaptiveTerminationDecision.PLATEAU if should exit early,
            AdaptiveTerminationDecision.EXTEND if should grant more iterations,
            None otherwise
        """
        scores = self._progress_scores

        task_type = str((state or {}).get("task_type") or "").lower()
        read_heavy_task = task_type in {
            "search",
            "analysis",
            "documentation",
            "research",
        }
        has_successful_tool_activity = False

        try:
            from victor.agent.services.turn_execution_runtime import TurnResult

            if isinstance(action_result, TurnResult):
                has_successful_tool_activity = bool(
                    action_result.has_tool_calls and action_result.successful_tool_count > 0
                )
        except Exception:
            has_successful_tool_activity = False

        min_plateau_iteration = self.plateau_window
        if has_successful_tool_activity:
            if evaluation.metadata.get("successful_tool_progress"):
                logger.debug(
                    "Deferring adaptive plateau because this iteration produced "
                    "successful tool progress"
                )
                return None
            min_plateau_iteration = max(self.plateau_window * 2, 6)
            if not read_heavy_task:
                logger.debug(
                    "Deferring adaptive plateau because successful tools are still producing "
                    "new context for task_type=%s",
                    task_type or "unknown",
                )

        # Need enough history for plateau detection. Consolidation PR 5
        # (seam-duplication audit Cluster 3): the plateau detection +
        # criteria-guided suppression composition lives in
        # TerminationAuthority.plateau_decision — while the caller declared
        # completion objectives that remain unmet and iteration budget
        # remains, a plateau degrades to guidance-by-continuation and never
        # terminates the run early (the iteration cap still bounds the
        # loop). No declaration — byte-identical behavior.
        from victor.framework.termination_authority import TerminationAuthority

        plateau_decision = TerminationAuthority.for_state(state or {}).plateau_decision(
            progress_scores=scores,
            iteration=iteration,
            plateau_window=self.plateau_window,
            plateau_tolerance=self.plateau_tolerance,
            min_plateau_iteration=min_plateau_iteration,
        )
        if plateau_decision.action == "terminate":
            return AdaptiveTerminationDecision.PLATEAU
        if plateau_decision.action == "guide":
            logger.info(plateau_decision.reason)

        # Check near-completion: score > 0.7 and still improving
        if len(scores) >= 2 and scores[-1] >= 0.7:
            delta = scores[-1] - scores[-2]
            if delta > 0:
                return AdaptiveTerminationDecision.EXTEND

        return None

    def _map_to_task_type(self, perception: Perception) -> TaskType:
        """Map perception to TaskType for fulfillment detection.

        Uses both intent and TaskAnalysis task_type for richer mapping.
        """
        from victor.agent.action_authorizer import ActionIntent

        def _normalize(value: Any) -> str:
            raw = getattr(value, "value", None)
            if raw is None:
                raw = value
            if not isinstance(raw, str):
                name = getattr(raw, "name", None)
                raw = name if isinstance(name, str) else ""
            text = str(raw or "").strip().lower()
            if text.startswith("tasktype."):
                text = text.split(".", 1)[1]
            return text.replace("-", "_")

        def _map_label(label: str) -> Optional[TaskType]:
            if not label:
                return None
            analysis_labels = {
                "analyze",
                "analysis",
                "analysis_deep",
                "architecture",
                "competitive_analysis",
                "correlation_analysis",
                "data_analysis",
                "data_profiling",
                "design",
                "explain",
                "fact_check",
                "general",
                "general_query",
                "literature_review",
                "plan",
                "research",
                "statistical_analysis",
                "technical_research",
                "trend_research",
                "visualization",
            }
            if label in analysis_labels:
                return TaskType.ANALYSIS
            if label in {"doc", "docs", "document", "documentation"}:
                return TaskType.DOCUMENTATION
            if label in {"search", "find", "lookup"}:
                return TaskType.SEARCH
            if label in {"test", "testing"}:
                return TaskType.TESTING
            if label in {"debug", "debugging"}:
                return TaskType.DEBUGGING
            if label in {
                "create",
                "create_simple",
                "code_generation",
                "generation",
            }:
                return TaskType.CODE_GENERATION
            if label in {
                "action",
                "bug",
                "bug_fix",
                "ci_cd",
                "code_modification",
                "docker_compose",
                "dockerfile",
                "edit",
                "implement",
                "infrastructure",
                "issue_resolution",
                "kubernetes",
                "refactor",
                "security",
                "terraform",
            }:
                return TaskType.CODE_MODIFICATION
            if label in {"setup"}:
                return TaskType.SETUP
            if label in {"deploy", "deployment"}:
                return TaskType.DEPLOYMENT
            return None

        # First try TaskAnalysis task_type (more specific)
        if perception.task_analysis:
            for attr in ("task_type", "unified_task_type", "intent_type"):
                mapped = _map_label(_normalize(getattr(perception.task_analysis, attr, None)))
                if mapped:
                    return mapped
            if getattr(perception.task_analysis, "is_analysis_task", False) is True:
                return TaskType.ANALYSIS
            if getattr(perception.task_analysis, "is_generation_task", False) is True:
                return TaskType.CODE_GENERATION
            if (
                getattr(perception.task_analysis, "is_action_task", False) is True
                or getattr(perception.task_analysis, "can_write_files", False) is True
            ):
                return TaskType.CODE_MODIFICATION

        mapped = _map_label(_normalize(getattr(perception, "task_type", "")))
        if mapped:
            return mapped

        # Fallback: map from intent
        intent_to_type = {
            ActionIntent.WRITE_ALLOWED: TaskType.CODE_GENERATION,
            ActionIntent.DISPLAY_ONLY: TaskType.SEARCH,
            ActionIntent.READ_ONLY: TaskType.ANALYSIS,
            ActionIntent.AMBIGUOUS: TaskType.UNKNOWN,
        }
        return intent_to_type.get(perception.intent, TaskType.UNKNOWN)

    def _determine_success(self, iterations: List[LoopIteration]) -> bool:
        """Determine if loop completed successfully."""
        if not iterations:
            return False

        last_iteration = iterations[-1]

        # Check last evaluation
        if last_iteration.evaluation:
            return last_iteration.evaluation.decision == EvaluationDecision.COMPLETE

        # Check fulfillment
        if last_iteration.fulfillment:
            return (
                hasattr(last_iteration.fulfillment, "is_fulfilled")
                and last_iteration.fulfillment.is_fulfilled
            )

        return False

    def _create_stategraph_executor(
        self,
        turn_record_channel: Optional[TurnRecordChannel] = None,
    ) -> Any:
        """Create a configured StateGraph executor with shared service wiring."""
        global _AgenticLoopGraphExecutor

        # Lazy import to avoid circular dependencies
        if _AgenticLoopGraphExecutor is None:
            from victor.framework.agentic_graph.executor import (
                AgenticLoopGraphExecutor as _Executor,
            )

            _AgenticLoopGraphExecutor = _Executor

        # The resolver includes the streaming surface's explicit context override;
        # either composition-root source must receive the same required collaborators.
        execution_context = self._resolve_stategraph_execution_context()
        graph_executor = _AgenticLoopGraphExecutor(
            execution_context=execution_context,
            max_iterations=self.max_iterations,
            enable_fulfillment=self.enable_fulfillment_check,
            enable_adaptive_iterations=self.enable_adaptive_iterations,
        )
        graph_executor.turn_record_channel = turn_record_channel

        if self.turn_executor is not None:
            graph_executor.turn_executor = self.turn_executor
        if self.runtime_intelligence is not None:
            graph_executor.runtime_intelligence = self.runtime_intelligence
        if hasattr(self.orchestrator, "planning_coordinator"):
            graph_executor.planning_coordinator = self.orchestrator.planning_coordinator
        # The graph must share the loop EVALUATE seam (including effect, criteria,
        # disposition and controller post-filters), not call its internal evaluator directly.
        graph_executor.evaluator = _GraphEvaluatorAdapter(
            self.evaluate_graph_turn,
            _live_action_result=(
                lambda: turn_record_channel.latest_live if turn_record_channel is not None else None
            ),
        )
        if self.fulfillment is not None:
            graph_executor.fulfillment_detector = self.fulfillment

        return graph_executor

    async def evaluate_graph_turn(
        self,
        perception: Any,
        action_result: Any,
        state: Dict[str, Any],
    ) -> EvaluationResult:
        """Adapt durable graph state to the shared completed-turn pipeline."""
        graph_state = dict(state)
        context = graph_state.get("context")
        if isinstance(context, dict):
            graph_state.update(context)
            # The run's own events: a caller's context may use the same name.
            if "degradation_events" in state:
                graph_state["degradation_events"] = state["degradation_events"]
        # Evaluation keeps counters and evidence in the state it is given. The graph's
        # state is a value object, so carry them here or every turn starts from zero.
        while self._graph_continued:
            from victor.framework.run_evidence import add_context

            key = self._graph_continued.pop()
            if isinstance(context, dict) and key in self._graph_evaluation_state:
                self._graph_evaluation_state[key] = add_context(
                    self._graph_evaluation_state[key], context.get(key)
                )
        graph_state.update(self._graph_evaluation_state)
        before = dict(graph_state)

        if isinstance(action_result, TurnRecord):
            live_action_result = action_result.to_turn_result()
        elif (
            isinstance(action_result, dict)
            and action_result.get("schema_version") == "victor.turn.record.v1"
        ):
            live_action_result = TurnRecord.model_validate(action_result).to_turn_result()
        else:
            live_action_result = action_result

        perception_payload = perception.to_dict() if hasattr(perception, "to_dict") else perception
        if isinstance(perception_payload, dict):
            perception_payload = {
                **perception_payload,
                "task_type": perception_payload.get("task_type") or graph_state.get("task_type"),
            }
        typed_perception = self._reconstruct_perception_from_state(perception_payload)
        if typed_perception is None:
            raise RuntimeError("StateGraph execution produced no usable perception")

        original_intent: Any = _UNSET_INTENT
        original_intent_raw = graph_state.get("original_intent")
        if original_intent_raw is not None:
            try:
                original_intent = (
                    original_intent_raw
                    if isinstance(original_intent_raw, ActionIntent)
                    else ActionIntent(original_intent_raw)
                )
            except ValueError as exc:
                raise ValueError(
                    f"StateGraph state has invalid original intent: {original_intent_raw!r}"
                ) from exc
        # Read the graph's own counters: a caller's context may use the same names.
        iteration = int(state.get("iteration", 0) or 0)
        max_iterations = int(state.get("max_iterations") or self.max_iterations)
        try:
            outcome = await self.evaluate_completed_turn(
                typed_perception,
                live_action_result,
                graph_state,
                original_intent=original_intent,
                iteration=iteration,
                max_iterations=max_iterations,
            )
        finally:
            # Also when evaluation fails: the graph goes on, and what the turn's tools
            # found before that still counts.
            self._carry_evaluation_state(before, graph_state, state)
        # After the last iteration no model turn follows that could read the message.
        if iteration < max_iterations:
            self._inject_decide_nudges(outcome.evaluation, outcome.turn_decision)
        return outcome.evaluation

    def _carry_evaluation_state(
        self,
        before: Dict[str, Any],
        after: Dict[str, Any],
        state: Dict[str, Any],
    ) -> None:
        """Keep what evaluating a turn added to its state for the next turn.

        The graph owns the fields of its own state, so those are not carried, unless the
        caller declared a criterion of that name: its entries add up over the run. The
        events go back in ``state``, from where the graph node puts them in the next one.
        """
        from victor.framework.criteria_gate import _completion_marker, _declared_minimums

        declared = _declared_minimums(after.get("criteria"))
        self._graph_criteria.update(declared)
        self._graph_marker = _completion_marker(after)
        changed = {
            key: value
            for key, value in after.items()
            if key not in before or before[key] is not value
        }
        events = changed.pop("degradation_events", None)
        if events is not None:
            state["degradation_events"] = events
        self._graph_evaluation_state.update(
            {key: value for key, value in changed.items() if key not in state or key in declared}
        )

    @staticmethod
    def _reconstruct_perception_from_state(payload: Any) -> Optional[Perception]:
        """Rebuild a serializable Perception object from graph-state payload."""
        if not isinstance(payload, dict):
            return None

        from victor.agent.action_authorizer import ActionIntent
        from victor.agent.task_analyzer import TaskAnalysis
        from victor.framework.task import TaskComplexity

        intent_raw = payload.get("intent") or ActionIntent.AMBIGUOUS.value
        complexity_raw = payload.get("complexity") or TaskComplexity.MEDIUM.value
        confidence = float(payload.get("confidence") or 0.5)

        try:
            intent = (
                intent_raw if isinstance(intent_raw, ActionIntent) else ActionIntent(intent_raw)
            )
        except Exception as e:
            # EDGE-2: Log fallback for debugging checkpoint corruption
            logger.warning(
                "Corrupted perception state: intent_raw=%r failed to parse, falling back to AMBIGUOUS. Error: %s",
                intent_raw,
                e,
            )
            intent = ActionIntent.AMBIGUOUS

        try:
            complexity = (
                complexity_raw
                if isinstance(complexity_raw, TaskComplexity)
                else TaskComplexity(complexity_raw)
            )
        except Exception as e:
            # EDGE-2: Log fallback for debugging checkpoint corruption
            logger.warning(
                "Corrupted perception state: complexity_raw=%r failed to parse, falling back to MEDIUM. Error: %s",
                complexity_raw,
                e,
            )
            complexity = TaskComplexity.MEDIUM

        task_analysis = TaskAnalysis(
            complexity=complexity,
            tool_budget=int(payload.get("tool_budget") or 10),
            complexity_confidence=confidence,
            task_type=payload.get("task_type"),
        )

        return Perception(
            intent=intent,
            complexity=complexity,
            task_analysis=task_analysis,
            confidence=confidence,
            metadata=dict(payload.get("metadata") or {}),
            needs_clarification=bool(payload.get("needs_clarification", False)),
            clarification_reason=payload.get("clarification_reason"),
            clarification_prompt=payload.get("clarification_prompt"),
        )

    @staticmethod
    def _reconstruct_evaluation_from_state(payload: Any) -> Optional[EvaluationResult]:
        """Rebuild EvaluationResult from serialized graph-state payload."""
        if not isinstance(payload, dict):
            return None

        decision = payload.get("decision", EvaluationDecision.CONTINUE.value)
        try:
            decision = (
                decision
                if isinstance(decision, EvaluationDecision)
                else EvaluationDecision(decision)
            )
        except Exception:
            decision = str(decision)

        return EvaluationResult(
            decision=decision,
            score=float(payload.get("score") or 0.5),
            reason=str(payload.get("reason") or ""),
            metrics=dict(payload.get("metrics") or {}),
            metadata=dict(payload.get("metadata") or {}),
        )

    def _loop_iteration_from_graph_event(
        self,
        node_name: str,
        state: Any,
    ) -> Optional[LoopIteration]:
        """Adapt a StateGraph node-complete event into legacy LoopIteration shape."""
        if node_name == "prompt":
            return None

        if hasattr(state, "to_dict"):
            state_payload = state.to_dict()
        elif isinstance(state, dict):
            state_payload = state
        else:
            return None

        stage_map = {
            "perceive": LoopStage.PERCEIVE,
            "plan": LoopStage.PLAN,
            "act": LoopStage.ACT,
            "evaluate": LoopStage.EVALUATE,
        }
        stage = stage_map.get(node_name)
        if stage is None:
            return None

        return LoopIteration(
            iteration=int(state_payload.get("iteration", 0) or 0),
            stage=stage,
            perception=self._reconstruct_perception_from_state(state_payload.get("perception")),
            plan=state_payload.get("plan"),
            action_result=state_payload.get("action_result"),
            evaluation=self._reconstruct_evaluation_from_state(state_payload.get("evaluation")),
            fulfillment=state_payload.get("fulfillment"),
        )

    def _loop_iterations_from_state_history(self, state_history: Any) -> List[LoopIteration]:
        """Consolidate graph node snapshots into legacy per-iteration results.

        Completed iterations are emitted when an ``evaluate`` snapshot arrives.
        If execution terminates mid-iteration (failure/interruption), the last
        partial iteration is preserved instead of being dropped.
        """
        if not isinstance(state_history, list):
            return []

        partial_iterations: Dict[int, LoopIteration] = {}
        completed_iterations: List[LoopIteration] = []

        for entry in state_history:
            if not isinstance(entry, dict):
                continue

            iteration_update = self._loop_iteration_from_graph_event(
                str(entry.get("node_name") or ""),
                entry.get("state"),
            )
            if iteration_update is None:
                continue

            iteration_id = iteration_update.iteration
            if iteration_id <= 0:
                continue

            iteration = partial_iterations.get(iteration_id)
            if iteration is None:
                iteration = LoopIteration(iteration=iteration_id, stage=iteration_update.stage)
                partial_iterations[iteration_id] = iteration

            iteration.stage = iteration_update.stage
            if iteration_update.perception is not None:
                iteration.perception = iteration_update.perception
            if iteration_update.plan is not None:
                iteration.plan = iteration_update.plan
            if iteration_update.action_result is not None:
                iteration.action_result = iteration_update.action_result
            if iteration_update.evaluation is not None:
                iteration.evaluation = iteration_update.evaluation
            if iteration_update.fulfillment is not None:
                iteration.fulfillment = iteration_update.fulfillment

            if iteration_update.stage == LoopStage.EVALUATE:
                iteration.stage = LoopStage.DECIDE
                completed_iterations.append(iteration)
                partial_iterations.pop(iteration_id, None)

        if partial_iterations:
            completed_iterations.extend(
                iteration for _, iteration in sorted(partial_iterations.items())
            )

        return completed_iterations

    def _stategraph_metadata(
        self,
        graph_result: Any,
        final_state: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Build legacy-compatible metadata for the StateGraph execution path."""
        metadata = {
            "iterations_completed": graph_result.iterations,
            "max_iterations_reached": (graph_result.termination_reason == "max_iterations"),
            "effective_max_iterations": int(
                final_state.get("max_iterations", self.max_iterations) or self.max_iterations
            ),
            "termination_reason": graph_result.termination_reason,
            "progress_scores": list(final_state.get("progress_scores", [])),
            "planning_events": list(final_state.get("planning_events", [])),
            "planning_routing_hints": dict(final_state.get("planning_routing_hints", {})),
            "structured_routing_policy": dict(final_state.get("structured_routing_policy", {})),
            "topology_events": list(final_state.get("topology_events", [])),
            "degradation_events": list(final_state.get("degradation_events", [])),
            "executor_type": "stategraph",
        }

        error = getattr(graph_result, "error", None)
        if error:
            metadata["error"] = error

        return metadata

    async def _run_with_stategraph(
        self,
        query: str,
        context: Optional[Dict[str, Any]] = None,
        conversation_history: Optional[List[Dict[str, Any]]] = None,
        *,
        turn_record_channel: Optional[TurnRecordChannel] = None,
    ) -> LoopResult:
        """Run the agentic loop through the StateGraph-backed executor.

        This path is selected only when the framework-side StateGraph execution
        mode is explicitly enabled. The legacy ``AgenticLoop`` API remains the
        compatibility surface; this helper adapts ``AgenticLoopGraphExecutor``
        output into the historical ``LoopResult`` shape.

        Args:
            query: User's natural language query
            context: Additional execution context
            conversation_history: Prior turns for multi-turn context

        Returns:
            Compatibility ``LoopResult`` derived from the graph executor result.
        """
        import time

        from victor.framework.loop.guards import LoopSpinError

        start_time = time.time()

        try:
            self._reset_run_state()
            graph_executor = self._create_stategraph_executor(
                turn_record_channel=turn_record_channel
            )

            # Run the graph
            graph_result = await graph_executor.run(
                query=query,
                context=context or {},
                conversation_history=conversation_history,
                turn_record_channel=turn_record_channel,
            )

            # FOU-D5b: verification parity (FEP-0018). The graph path evaluates
            # inside graph nodes, so the COMPLETE claim is verified post-run:
            # same _run_verification/_inject_verify_feedback machinery, the
            # same verification dict shape as the legacy path, and the same
            # bounded retry budget — a failed check re-enters the graph once
            # per remaining retry with the verifier's feedback in context.
            verification: Optional[Dict[str, Any]] = None
            if (
                getattr(self, "_verifier", None) is not None
                and graph_result.success
                and not graph_result.metadata.get("paused")
            ):
                self._verify_retries = 0  # FEP-0018: reset per run
                while True:
                    graph_state = graph_result.metadata.get("final_state", {})
                    verify_state = (
                        graph_state.to_dict()
                        if hasattr(graph_state, "to_dict")
                        else (graph_state if isinstance(graph_state, dict) else {})
                    )
                    vr = await self._run_verification(verify_state)
                    verification = {
                        "passed": vr.passed,
                        "total": vr.total,
                        "verified": vr.is_verified,
                        "retries_used": self._verify_retries,
                        "max_retries": self._max_verify_retries,
                    }
                    if vr.is_verified or self._verify_retries >= self._max_verify_retries:
                        if not vr.is_verified:
                            reason = vr.feedback or "Verification did not pass all checks"
                            if self._verify_retries >= self._max_verify_retries:
                                reason += "; verification retry budget exhausted"
                            verification["reason"] = reason
                        break
                    self._verify_retries += 1
                    self._inject_verify_feedback(vr)
                    graph_result = await graph_executor.run(
                        query=query,
                        context={**(context or {}), "verification_feedback": vr.feedback},
                        conversation_history=conversation_history,
                        turn_record_channel=turn_record_channel,
                    )

            final_state = graph_result.metadata.get("final_state", {})

            legacy_turn_result = (
                turn_record_channel.latest_live if turn_record_channel is not None else None
            )
            if legacy_turn_result is None:
                latest_record = (
                    turn_record_channel.latest if turn_record_channel is not None else None
                )
                legacy_turn_result = latest_record.to_turn_result() if latest_record else None
            if legacy_turn_result is not None:
                final_state = {**final_state, "action_result": legacy_turn_result}

            iterations = self._loop_iterations_from_state_history(
                graph_result.metadata.get("state_history")
            )
            iterations = [
                (
                    replace(
                        iteration,
                        action_result=TurnRecord.model_validate(
                            iteration.action_result
                        ).to_turn_result(),
                    )
                    if isinstance(iteration.action_result, dict)
                    and iteration.action_result.get("schema_version") == TURN_RECORD_SCHEMA_VERSION
                    else iteration
                )
                for iteration in iterations
            ]

            # Adapt the graph result into the historical LoopResult shape.
            # The graph executor exposes aggregate iteration counts rather than
            # the older per-iteration object list used by AgenticLoop, so we
            # reconstruct that list from the graph state's node snapshots.
            duration = time.time() - start_time
            metadata = self._stategraph_metadata(graph_result, final_state)
            if verification is not None:
                metadata["verification"] = verification
            return LoopResult(
                success=graph_result.success and (verification is None or verification["verified"]),
                iterations=iterations,
                final_state=final_state,
                total_duration=duration,
                metadata=metadata,
            )

        except ProviderPolicyError:
            raise
        except LoopSpinError:
            # FOU-D5a: a guard deadline is not a generic graph error —
            # re-raise for run()'s spin handler (FAIL + loop_spin_guard).
            raise
        except Exception as e:
            if is_terminal_agent_error(e):
                raise
            logger.error(f"StateGraph executor error: {e}", exc_info=True)
            duration = time.time() - start_time
            return LoopResult(
                success=False,
                iterations=[],
                final_state={"query": query, "error": str(e)},
                total_duration=duration,
                metadata={
                    "error": str(e),
                    "executor_type": "stategraph",
                },
            )

    async def _stategraph_stream_items(
        self, bridge: Optional[StreamingActBridge], guards: Any, **run: Any
    ) -> AsyncIterator[Tuple[str, Any]]:
        """Yield graph iterations, merged with ACT chunks when a streaming port is wired."""
        if bridge is None:
            async with aclosing_if_supported(self._stream_with_stategraph(**run)) as iterations:
                async for iteration in iterations:
                    yield "event", iteration
            return

        events = self._stream_with_stategraph(**run, streaming_act=bridge)
        async with aclosing_if_supported(bridge.merge(events, guards)) as items:
            async for item in items:
                yield item

    async def _stream_with_stategraph(
        self,
        query: str,
        context: Optional[Dict[str, Any]] = None,
        conversation_history: Optional[List[Dict[str, Any]]] = None,
        *,
        turn_record_channel: Optional[TurnRecordChannel] = None,
        streaming_act: Optional[StreamingActBridge] = None,
    ) -> AsyncIterator[LoopIteration]:
        """Stream agentic-loop iterations through the StateGraph executor."""
        graph_executor = self._create_stategraph_executor(turn_record_channel=turn_record_channel)
        graph_executor.streaming_act = streaming_act

        events = graph_executor.stream(
            query=query,
            context=context or {},
            conversation_history=conversation_history,
            turn_record_channel=turn_record_channel,
        )
        async with aclosing_if_supported(events) as stream:
            async for event in stream:
                if event.get("event_type") == "error":
                    raise RuntimeError(str(event.get("error") or "StateGraph stream failed"))

                iteration = self._loop_iteration_from_graph_event(
                    str(event.get("node_name") or ""),
                    event.get("state"),
                )
                if iteration is not None:
                    yield iteration

    def _resolve_stategraph_execution_context(self) -> Any:
        """Resolve and prepare the single StateGraph context composition boundary.

        Explicit per-loop context wins over orchestrator-owned context.  Every accepted
        ``RuntimeExecutionContext`` then receives the graph-required prompt collaborator
        before graph construction, regardless of whether the buffered or streaming surface
        created the loop.  The prompt node itself remains free of module-global fallback.
        """
        from victor.runtime.context import RuntimeExecutionContext, resolve_execution_context

        # This is deliberately the only context-source decision for StateGraph.  Keeping
        # it here prevents each caller from having to know which graph nodes are enabled.
        execution_context = self.execution_context_override
        if execution_context is None:
            execution_context = resolve_execution_context(self.orchestrator)
        if execution_context is None:
            return self.orchestrator
        if not isinstance(execution_context, RuntimeExecutionContext):
            return execution_context

        prompt_orchestrator = execution_context.prompt_orchestrator
        if prompt_orchestrator is None:
            prompt_orchestrator = getattr(self.orchestrator, "_prompt_orchestrator", None)
        if prompt_orchestrator is None:
            # Transitional shared-service discovery belongs at this composition boundary,
            # not in the prompt node.  Once PromptOrchestrator is container-owned this
            # fallback can be removed without changing node contracts.
            from victor.agent.prompt_orchestrator import get_prompt_orchestrator

            prompt_orchestrator = get_prompt_orchestrator()
        return execution_context.with_prompt_orchestrator(prompt_orchestrator)
