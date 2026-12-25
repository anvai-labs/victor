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

"""Shared turn policy for batch and streaming execution paths.

This module provides unified decision logic for both
TurnExecutor (batch) and StreamingChatExecutor (streaming):

- SpinDetector: detects blocked/stuck agent loops
- NudgePolicy: determines when/what nudge messages to inject
- FulfillmentCriteriaBuilder: auto-derives file-level criteria from tool results

Both execution paths import from this module to ensure consistent
behavior. No path-specific logic belongs here — only shared decisions.
"""

from __future__ import annotations

import math
import hashlib
import logging
import re
import sys
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import (
    TYPE_CHECKING,
    Annotated,
    Any,
    Callable,
    Dict,
    List,
    Literal,
    Optional,
    Set,
    Tuple,
    TypeVar,
)

from pydantic import BaseModel, ConfigDict, Field, FiniteFloat, StrictBool, field_serializer

from victor.agent.search_novelty import (
    Count,
    NoveltyConfig,
    NoveltyHistory,
    SearchNoveltyTracker,
    synthesize_nudge_message,
)
from victor.core.loop_thresholds import DEFAULT_BLOCKED_CONSECUTIVE_THRESHOLD
from victor.tools.tool_names import get_canonical_name

if TYPE_CHECKING:
    from victor.agent.action_authorizer import ActionIntent

logger = logging.getLogger(__name__)


# ============================================================================
# Shared Constants
# ============================================================================

MAX_NO_TOOL_TURNS = 3
"""Maximum consecutive turns without tool calls before termination."""

MAX_ALL_BLOCKED = DEFAULT_BLOCKED_CONSECUTIVE_THRESHOLD
"""Maximum consecutive turns where all tool calls are dedup-blocked."""

NUDGE_THRESHOLD = 2
"""Inject nudge message after this many no-tool turns."""

READ_ONLY_TOOLS = frozenset({"read", "ls", "grep"})
"""Tools considered read-only for code_search escalation nudge."""

READ_ONLY_ESCALATION_THRESHOLD = 5
"""Consecutive read-only turns before suggesting code_search."""


# ============================================================================
# SpinDetectorConfig
# ============================================================================


@dataclass
class SpinDetectorConfig:
    """Configurable thresholds for SpinDetector and NudgePolicy.

    Default values reproduce the legacy module-level constant behavior.
    Verticals or sessions can override by passing a custom config instance.
    """

    max_no_tool_turns: int = MAX_NO_TOOL_TURNS
    repetition_threshold: int = 3
    read_only_escalation_threshold: int = READ_ONLY_ESCALATION_THRESHOLD
    read_only_tools: frozenset = field(default_factory=lambda: frozenset({"read", "ls", "grep"}))
    # Consecutive fully-blocked batches before the detector reports TERMINATED.
    # Default reproduces the legacy MAX_ALL_BLOCKED constant behavior; a session
    # or vertical may raise it so heuristic refusals (consumer-side guards
    # returning failed results) do not terminate a run that still holds a
    # viable completion path.
    max_consecutive_all_blocked: int = MAX_ALL_BLOCKED


# ============================================================================
# SpinDetector
# ============================================================================


class SpinState(Enum):
    """Current spin detection state."""

    NORMAL = "normal"
    WARNING = "warning"  # Approaching limit
    BLOCKED = "blocked"  # All tools blocked by dedup
    STUCK = "stuck"  # No tools used for too long
    TERMINATED = "terminated"  # Limit exceeded


class _History(BaseModel):
    """Base of the plain data a detector remembers between turns."""

    model_config = ConfigDict(extra="forbid")


_H = TypeVar("_H", bound=_History)


def _remembered(detector: BaseModel, history: type[_H]) -> _H:
    """Copy what ``detector`` remembers into plain data."""
    return history(**{name: getattr(detector, name) for name in history.model_fields})


def _is_write(intent: Any) -> bool:
    """Whether ``intent`` allows edits.

    ``intent`` is the runtime's ``ActionIntent``, compared by its value so that this module
    does not import the runtime: a saved observation carries the value alone.
    """
    return getattr(intent, "value", intent) == "write_allowed"


def _remind(detector: BaseModel, history: type[BaseModel], remembered: BaseModel) -> None:
    """Make ``detector`` remember exactly ``remembered``. Its thresholds are left alone.

    ``history`` names the fields to copy. ``remembered`` may itself be a detector, whose
    thresholds must not come along.
    """
    copy = remembered.model_copy(deep=True)
    for name in history.model_fields:
        setattr(detector, name, getattr(copy, name))


class SpinHistory(_History):
    """What :class:`SpinDetector` remembers between turns."""

    consecutive_no_tool_turns: Count = 0
    consecutive_all_blocked: Count = 0
    consecutive_read_only_turns: Count = 0
    total_tool_calls: Count = 0
    has_used_code_search: StrictBool = False
    turn_signatures: List[Set[str]] = Field(default_factory=list)
    repetition_count: Count = 0

    @field_serializer("turn_signatures", when_used="json")
    def _in_a_fixed_order(self, turns: List[Set[str]]) -> List[List[str]]:
        return [sorted(signatures) for signatures in turns]


class SpinDetector(SpinHistory):
    """Detects stuck/blocked agent loops.

    Tracks consecutive turns without tool calls and consecutive turns
    where all tool calls are blocked by dedup. Also tracks repetitive
    tool calls across turns to break loops. What it remembers is the
    :class:`SpinHistory` it is built on; the other two fields are thresholds.

    Example:
        detector = SpinDetector()

        for each turn:
            detector.record_turn(has_tools=True, all_blocked=False)
            state = detector.state
            if state == SpinState.TERMINATED:
                break
    """

    REPETITION_THRESHOLD: int = 3  # kept for backward compat; config takes precedence

    # Configurable thresholds (defaults reproduce legacy behavior)
    config: SpinDetectorConfig = Field(default_factory=SpinDetectorConfig)

    @property
    def state(self) -> SpinState:
        """Current spin state based on tracking counters."""
        if self.consecutive_all_blocked >= self.config.max_consecutive_all_blocked:
            return SpinState.TERMINATED
        if self.consecutive_no_tool_turns >= self.config.max_no_tool_turns:
            return SpinState.TERMINATED
        if self.repetition_count >= self.config.repetition_threshold - 1:
            return SpinState.TERMINATED
        if self.consecutive_all_blocked >= 2:
            return SpinState.BLOCKED
        if self.consecutive_no_tool_turns >= NUDGE_THRESHOLD:
            return SpinState.WARNING
        return SpinState.NORMAL

    def record_turn(
        self,
        has_tool_calls: bool,
        all_blocked: bool = False,
        tool_names: Optional[Set[str]] = None,
        tool_count: int = 0,
        tool_signatures: Optional[Set[str]] = None,
    ) -> SpinState:
        """Record a turn and return updated state.

        Args:
            has_tool_calls: Whether model requested tool calls
            all_blocked: Whether all tool calls were blocked by dedup
            tool_names: Set of tool names used (for read-only tracking)
            tool_count: Number of tool calls in this turn
            tool_signatures: Set of call signatures (tool:args) for this turn

        Returns:
            Updated SpinState
        """
        if has_tool_calls:
            self.consecutive_no_tool_turns = 0
            self.total_tool_calls += tool_count

            if all_blocked:
                self.consecutive_all_blocked += 1
            else:
                self.consecutive_all_blocked = 0

            # Track read-only turns for code_search escalation
            if tool_names:
                canonical_tool_names = {get_canonical_name(tool) for tool in tool_names}
                if "code_search" in canonical_tool_names:
                    self.has_used_code_search = True
                if canonical_tool_names.issubset(READ_ONLY_TOOLS):
                    self.consecutive_read_only_turns += 1
                else:
                    self.consecutive_read_only_turns = 0

            # Check for repetition across turns
            if tool_signatures:
                # A set of our own: callers may pass any container and keep using it.
                signatures = set(tool_signatures)
                # Compare with previous turns
                is_repetitive = False
                for prev_signatures in self.turn_signatures[-2:]:  # Check last 2 turns
                    if signatures == prev_signatures:
                        is_repetitive = True
                        break

                if is_repetitive:
                    self.repetition_count += 1
                else:
                    self.repetition_count = 0

                self.turn_signatures.append(signatures)
                if len(self.turn_signatures) > 10:
                    self.turn_signatures.pop(0)
        else:
            self.consecutive_no_tool_turns += 1

        return self.state

    def reset(self) -> None:
        """Reset all counters for a new conversation."""
        self.consecutive_no_tool_turns = 0
        self.consecutive_all_blocked = 0
        self.consecutive_read_only_turns = 0
        self.total_tool_calls = 0
        self.has_used_code_search = False
        self.turn_signatures.clear()
        self.repetition_count = 0


# ============================================================================
# NudgePolicy
# ============================================================================


class NudgeType(Enum):
    """Types of nudge messages."""

    NONE = "none"
    USE_TOOLS = "use_tools"  # Agent not using tools
    DIFFERENT_TOOLS = "different_tools"  # All tools blocked by dedup
    CODE_SEARCH = "code_search"  # Too many read-only turns
    BUDGET_WARNING = "budget_warning"  # Past halfway on iteration budget
    REPETITION_BREAK = "repetition_break"  # Break repetition loop immediately


@dataclass
class NudgeDecision:
    """Decision about whether and what to nudge.

    Attributes:
        nudge_type: Type of nudge needed
        message: Nudge message text (user or system role)
        role: Message role ("user" or "system")
        should_inject: Whether to inject the nudge
    """

    nudge_type: NudgeType = NudgeType.NONE
    message: str = ""
    role: str = "user"

    @property
    def should_inject(self) -> bool:
        return self.nudge_type != NudgeType.NONE


class NudgePolicy:
    """Determines when and what nudge messages to inject.

    Uses SpinDetector state to decide. Both batch and streaming paths
    call this to get consistent nudge behavior.

    Example:
        policy = NudgePolicy()
        decision = policy.evaluate(detector, iteration=5, max_iterations=10)
        if decision.should_inject:
            chat_context.add_message(decision.role, decision.message)
    """

    def __init__(self, config: Optional[SpinDetectorConfig] = None) -> None:
        self._config = config or SpinDetectorConfig()

    @property
    def config(self) -> SpinDetectorConfig:
        """The thresholds this policy reads."""
        return self._config

    def evaluate(
        self,
        detector: SpinDetector,
        iteration: int = 0,
        max_iterations: int = 10,
        intent: Optional[ActionIntent] = None,
    ) -> NudgeDecision:
        """Evaluate whether a nudge is needed.

        Args:
            detector: Current spin detector state
            iteration: Current iteration number
            max_iterations: Maximum iterations
            intent: Current ActionIntent (used to tailor nudge for write tasks)

        Returns:
            NudgeDecision with nudge type and message
        """
        state = detector.state
        write_task = _is_write(intent)
        tool_examples = (
            "read, edit, write, shell, code_search" if write_task else "read, code_search"
        )

        # All tools blocked by dedup
        if state == SpinState.BLOCKED:
            return NudgeDecision(
                nudge_type=NudgeType.DIFFERENT_TOOLS,
                message=(
                    "Your last tool calls were all rejected (repeated, already failed, "
                    "unavailable, or not permitted). Do not retry them, and do not work "
                    "around a denial or a declined approval. Continue only with a "
                    "permitted step inside the original request, or give your final "
                    "answer and explain what blocked you."
                ),
                role="user",
            )

        # Agent not using tools
        if state == SpinState.WARNING:
            # After 2+ turns without tools, use stronger language
            if detector.consecutive_no_tool_turns >= 2:
                nudge = NudgeDecision(
                    nudge_type=NudgeType.REPETITION_BREAK,
                    message=(
                        f"STOP. You have not called any tools in {detector.consecutive_no_tool_turns} turns. "
                        f"This is a repetition loop. You MUST:\n"
                        f"1. Use a permitted tool within the original request ({tool_examples})\n"
                        f"2. OR provide your final answer if the task is complete\n"
                        f"Do NOT respond with more text analysis. Take action or conclude."
                    ),
                    role="user",
                )
                return nudge
            else:
                nudge = NudgeDecision(
                    nudge_type=NudgeType.USE_TOOLS,
                    message=(
                        f"You have not called any tools in the last "
                        f"{detector.consecutive_no_tool_turns} turns. You MUST "
                        f"use a permitted tool within the original request ({tool_examples}) to make "
                        f"progress on the task. Do not respond with text only."
                    ),
                    role="user",
                )
                return nudge

        # Too many read-only turns: tailor based on intent
        if detector.consecutive_read_only_turns >= self._config.read_only_escalation_threshold:
            if write_task:
                # Model has gathered enough context — push it to edit, not search
                return NudgeDecision(
                    nudge_type=NudgeType.CODE_SEARCH,
                    message=(
                        "You've been reading files for several turns without making changes. "
                        "You have enough context. Stop reading and apply the fix now using:\n"
                        'edit(ops=[{"type": "replace", "path": "file.py", '
                        '"old_str": "exact text from file", "new_str": "replacement"}])\n'
                        "Use the exact text you already read as old_str."
                    ),
                    role="user",
                )
            if not detector.has_used_code_search:
                return NudgeDecision(
                    nudge_type=NudgeType.CODE_SEARCH,
                    message=(
                        "You have been browsing files for several turns. "
                        "Consider using code_search(query='...') to find "
                        "relevant code more efficiently."
                    ),
                    role="user",
                )

        return NudgeDecision()

    def budget_warning(
        self,
        iteration: int,
        max_iterations: int,
        *,
        intent: Optional[ActionIntent] = None,
    ) -> NudgeDecision:
        """Check if a budget warning should be issued.

        Args:
            iteration: Current iteration
            max_iterations: Maximum iterations
            intent: Original task intent; absence never implies permission to edit.

        Returns:
            NudgeDecision with budget warning if past halfway
        """
        if iteration > max_iterations // 2:
            remaining = max_iterations - iteration
            guidance = (
                "Make your edits NOW."
                if _is_write(intent)
                else "Conclude from available evidence within the original request."
            )
            return NudgeDecision(
                nudge_type=NudgeType.BUDGET_WARNING,
                message=(
                    f"WARNING: {remaining} turns remaining out of " f"{max_iterations}. {guidance}"
                ),
                role="user",
            )
        return NudgeDecision()


# ============================================================================
# FulfillmentCriteriaBuilder
# ============================================================================


@dataclass
class FulfillmentCriteria:
    """Auto-derived fulfillment criteria from tool execution results.

    Built by analyzing tool calls to determine what files were created/modified,
    what tests were run, etc. Used by FulfillmentDetector for completion checking.
    """

    file_paths: List[str] = field(default_factory=list)
    test_files: List[str] = field(default_factory=list)
    original_error: Optional[str] = None
    required_patterns: List[str] = field(default_factory=list)
    doc_files: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        """Convert to criteria dict for FulfillmentDetector."""
        criteria: Dict[str, Any] = {}
        if self.file_paths:
            criteria["file_path"] = self.file_paths[0]  # Primary file
        if self.test_files:
            criteria["test_files"] = self.test_files
        if self.original_error:
            criteria["original_error"] = self.original_error
        if self.required_patterns:
            criteria["required_patterns"] = self.required_patterns
        if self.doc_files:
            criteria["doc_files"] = self.doc_files
        return criteria


class FulfillmentCriteriaBuilder:
    """Builds fulfillment criteria from tool execution results.

    Analyzes tool calls to determine what files were created, modified,
    or tested. This enables auto-derived fulfillment checking without
    requiring explicit criteria from the user.

    Example:
        builder = FulfillmentCriteriaBuilder()
        for tool_result in turn.tool_results:
            builder.record_tool_result(tool_result)
        criteria = builder.build()
    """

    def __init__(self) -> None:
        self._written_files: List[str] = []
        self._edited_files: List[str] = []
        self._test_files: List[str] = []
        self._doc_files: List[str] = []
        self._errors: List[str] = []

    def record_tool_result(self, result: Dict[str, Any]) -> None:
        """Record a tool execution result.

        Args:
            result: Tool result dict with tool_name, args, success, etc.
        """
        tool_name = result.get("tool_name", "")
        args = result.get("args", {})
        success = result.get("success", False)
        canonical_tool_name = get_canonical_name(tool_name)

        if not success:
            error = result.get("error", "")
            if error:
                self._errors.append(error)
            return

        # Track file operations
        file_path = args.get("file_path", "") or args.get("path", "")

        if canonical_tool_name in ("write", "create_file"):
            if file_path:
                self._written_files.append(file_path)
                if file_path.endswith(".md") or file_path.endswith(".rst"):
                    self._doc_files.append(file_path)

        elif canonical_tool_name in ("edit", "replace_in_file"):
            if file_path:
                self._edited_files.append(file_path)

        elif canonical_tool_name in ("shell", "run_command"):
            command = args.get("cmd") or args.get("command", "")
            if "pytest" in command or "test" in command:
                # Extract test file if present
                parts = command.split()
                for part in parts:
                    if part.endswith(".py") and "test" in part:
                        self._test_files.append(part)

    def build(self) -> FulfillmentCriteria:
        """Build fulfillment criteria from recorded tool results.

        Returns:
            FulfillmentCriteria with auto-derived fields
        """
        all_files = self._written_files + self._edited_files
        return FulfillmentCriteria(
            file_paths=all_files,
            test_files=self._test_files,
            original_error=self._errors[0] if self._errors else None,
            doc_files=self._doc_files,
        )

    def reset(self) -> None:
        """Reset builder for next conversation."""
        self._written_files.clear()
        self._edited_files.clear()
        self._test_files.clear()
        self._doc_files.clear()
        self._errors.clear()

    def snapshot(self) -> CriteriaBuilderHistory:
        """Copy what the builder has collected, as plain data."""
        return CriteriaBuilderHistory(
            written_files=list(self._written_files),
            edited_files=list(self._edited_files),
            test_files=list(self._test_files),
            doc_files=list(self._doc_files),
            errors=list(self._errors),
        )

    def restore(self, history: CriteriaBuilderHistory) -> None:
        """Forget what was collected and hold ``history`` instead."""
        remembered = CriteriaBuilderHistory.model_validate(history)
        self._written_files[:] = remembered.written_files
        self._edited_files[:] = remembered.edited_files
        self._test_files[:] = remembered.test_files
        self._doc_files[:] = remembered.doc_files
        self._errors[:] = remembered.errors


class CriteriaBuilderHistory(_History):
    """What :class:`FulfillmentCriteriaBuilder` remembers between turns.

    File names and tool errors are kept word for word, so they may include secrets.
    """

    written_files: List[str] = Field(default_factory=list)
    edited_files: List[str] = Field(default_factory=list)
    test_files: List[str] = Field(default_factory=list)
    doc_files: List[str] = Field(default_factory=list)
    errors: List[str] = Field(default_factory=list)


# =============================================================================
# Shared per-turn evaluation: content-repetition, plateau, and the controller
# that both the headless (AgenticLoop) and streaming (StreamingChatExecutor)
# loops call so the "continue / nudge / stop" decision lives in ONE place.
# =============================================================================


def evaluate_overlap_repetition(overlap: float, repetition_count: int) -> Tuple[int, str]:
    """Decide repetition handling from word-overlap between consecutive turns.

    Returns ``(updated_repetition_count, action)`` where ``action`` is one of:
      - ``"near_duplicate"`` — ``overlap >= 0.8``: a single strong repeat is enough to
        force completion (breaks a narration spin immediately).
      - ``"high_overlap"``  — ``overlap > 0.5`` and the running count has reached 2.
      - ``"accumulating"``  — ``overlap > 0.5`` but only the first such turn so far.
      - ``"reset"``         — ``overlap <= 0.3``: genuinely distinct, clear the count.
      - ``"hold"``          — ``0.3 < overlap <= 0.5``: ambiguous; keep the count without
        decaying it, so an oscillating loop still converges to the threshold.
    """
    if overlap >= 0.8:
        return repetition_count + 1, "near_duplicate"
    if overlap > 0.5:
        new_count = repetition_count + 1
        return new_count, ("high_overlap" if new_count >= 2 else "accumulating")
    if overlap <= 0.3:
        return 0, "reset"
    return repetition_count, "hold"


# Actions that mean "stop now — the agent is repeating itself."
_TERMINAL_REPETITION_ACTIONS = frozenset({"exact_repeat", "near_duplicate", "high_overlap"})


class RepetitionHistory(_History):
    """What :class:`ContentRepetitionDetector` remembers between turns."""

    content_hashes: List[str] = Field(default_factory=list)
    repetition_count: Count = 0
    previous_content: str = ""


class ContentRepetitionDetector(RepetitionHistory):
    """Detect a narration/output spin from consecutive assistant content.

    Canonical implementation (previously copy-pasted into both loops, with the headless
    loop using a cruder content-length heuristic). Uses an exact MD5-hash match over the
    last 3 turns plus a Jaccard word-overlap check via :func:`evaluate_overlap_repetition`.
    Stateful per conversation; call :meth:`record` once per turn with the turn's full
    assistant content and read ``action``. Both AgenticLoop execution modes map a
    repetition stop to failure; a repeated answer is not proof of completion.
    """

    min_content_len: int = 20
    history: int = 5

    def record(self, content: Optional[str]) -> str:
        """Record one turn's content; return a repetition action.

        Actions: ``"exact_repeat"`` / ``"near_duplicate"`` / ``"high_overlap"`` are terminal
        (see :data:`_TERMINAL_REPETITION_ACTIONS`); ``"accumulating"`` / ``"hold"`` /
        ``"reset"`` / ``"none"`` are non-terminal.
        """
        if not content or len(content.strip()) <= self.min_content_len:
            return "none"

        normalized = re.sub(r"\s+", " ", content.strip().lower())
        content_hash = hashlib.md5(normalized.encode(), usedforsecurity=False).hexdigest()
        self.content_hashes.append(content_hash)
        if len(self.content_hashes) > self.history:
            self.content_hashes.pop(0)

        # Exact repeat: the same content three turns running.
        if len(self.content_hashes) >= 3 and len(set(self.content_hashes[-3:])) == 1:
            self.repetition_count += 1
            return "exact_repeat"

        action = "none"
        if self.previous_content and len(self.previous_content) > 50:
            prev_words = set(re.sub(r"\s+", " ", self.previous_content.strip().lower()).split())
            curr_words = set(normalized.split())
            if prev_words and curr_words:
                overlap = len(prev_words & curr_words) / len(prev_words | curr_words)
                self.repetition_count, action = evaluate_overlap_repetition(
                    overlap, self.repetition_count
                )
        else:
            self.repetition_count = 0

        self.previous_content = content
        return action

    def reset(self) -> None:
        self.content_hashes = []
        self.repetition_count = 0
        self.previous_content = ""


@dataclass
class PlateauResult:
    """Outcome of a plateau check for one turn."""

    is_plateau: bool = False
    should_nudge: bool = False
    score: float = 0.0
    recent_scores: List[float] = field(default_factory=list)


class PlateauHistory(_History):
    """What :class:`PlateauDetector` remembers between turns: one score per turn."""

    # A score JSON cannot carry (NaN or infinity) is refused when the state is saved.
    scores: List[Annotated[float, Field(strict=True, allow_inf_nan=False)]] = Field(
        default_factory=list
    )


class PlateauDetector(PlateauHistory):
    """Detect a progress plateau from a productivity-weighted score history.

    Canonical implementation using the streaming loop's formula (more informative than the
    headless loop's bare evaluation score): ``productive_count * 0.3 + min(content_len/2000,
    0.7)``. A plateau is the last ``window`` scores spanning < ``tolerance`` while still
    below ``ceiling``. A plateau only warrants a nudge when the turn was *unproductive*
    (productive_count == 0) — real work (read → search → edit) flattens the score legitimately.
    """

    window: int = 3
    tolerance: float = 0.05
    ceiling: float = 0.8

    def record(self, productive_count: int, content_len: int) -> PlateauResult:
        score = min(1.0, (productive_count * 0.3 + min(content_len / 2000, 0.7)))
        self.scores.append(score)
        if len(self.scores) < self.window:
            return PlateauResult(score=score, recent_scores=list(self.scores))
        recent = self.scores[-self.window :]
        is_plateau = (max(recent) - min(recent) < self.tolerance) and recent[-1] < self.ceiling
        # Productive turns flatten the score legitimately — don't nudge those.
        should_nudge = is_plateau and productive_count == 0
        return PlateauResult(
            is_plateau=is_plateau,
            should_nudge=should_nudge,
            score=score,
            recent_scores=recent,
        )

    def reset(self) -> None:
        self.scores = []


TURN_STATE_SCHEMA_VERSION: Literal["victor.turn.state.v1"] = "victor.turn.state.v1"


class TurnState(_History):
    """Everything the per-turn decision remembers about a run, as plain versioned data.

    A decision depends only on this, the turn's observation and the thresholds.
    :meth:`TurnEvaluationController.snapshot` and :meth:`TurnEvaluationController.restore`
    move it in and out of a controller, so a run continued later, or in another process,
    decides the same way. Every part is required: a missing version or section is refused
    rather than read as an empty memory.

    It holds the previous answer and recent tool arguments word for word, which may include
    secrets. Filter it before writing it anywhere a turn record would be filtered.
    """

    schema_version: Literal["victor.turn.state.v1"]
    spin: SpinHistory
    content_repetition: RepetitionHistory
    plateau: PlateauHistory
    search_novelty: NoveltyHistory
    best_content_len: Count

    @classmethod
    def empty(cls) -> TurnState:
        """The memory of a run that has not started."""
        return cls(
            schema_version=TURN_STATE_SCHEMA_VERSION,
            spin=SpinHistory(),
            content_repetition=RepetitionHistory(),
            plateau=PlateauHistory(),
            search_novelty=NoveltyHistory(),
            best_content_len=0,
        )


@dataclass(frozen=True)
class TurnObservation:
    """Normalized per-turn input both loops adapt to from their native turn output.

    Lets one :class:`TurnEvaluationController` serve a buffered ``TurnResult`` (headless) and
    the streaming ``ToolExecutionResult`` (streaming) without either loop's execution code
    leaking into the shared decision logic.
    """

    content: str = ""
    productive_count: int = 0
    has_tool_calls: bool = False
    all_blocked: bool = False
    tool_names: Set[str] = field(default_factory=set)
    tool_count: int = 0
    tool_signatures: Optional[Set[str]] = None
    iteration: int = 1
    max_iterations: int = 1
    intent: Optional[ActionIntent] = None
    tool_results: Optional[List[Dict[str, Any]]] = None


@dataclass(frozen=True)
class TurnDecision:
    """The shared continue/nudge/stop verdict for one turn; the loop applies it.

    ``stop`` requests termination. ``terminal_success`` denotes convergence rather
    than degradation, but cannot establish task success: AgenticLoop retains COMPLETE
    only when evaluation already permits it, then applies verification. The controller
    neither synthesizes an answer nor executes another model turn. ``stop_message``
    and ``nudge_message`` are policy suggestions; delivery belongs to the caller.
    """

    stop: bool = False
    terminal_success: bool = False
    stop_reason: Optional[str] = None
    stop_message: Optional[str] = None
    nudge_message: Optional[str] = None
    # Never "system": some providers let a later system message replace the root prompt.
    nudge_role: str = "user"
    nudge_kind: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


_REPETITION_STOP_MESSAGE = (
    "\n\n[Content repetition detected — stopping to prevent infinite output loop.]"
)


@dataclass(frozen=True)
class TurnNote:
    """Something a decision noticed that is worth a log line.

    The decision only reports it; the caller decides whether and where to log it, so a
    decision made by the shared core needs no logger. ``values`` are the numbers and names
    the message is about.
    """

    kind: str
    values: Tuple[Any, ...] = ()


# How each kind of note is logged: its level and its message, for the values in order.
_NOTE_LOGS: Dict[str, Tuple[int, str]] = {
    "content_repetition_stop": (
        logging.WARNING,
        "[content-repetition] action=%s (consecutive=%s, content_len=%s) — stopping.",
    ),
    "search_saturated": (
        logging.INFO,
        "[search-novelty] %d consecutive low-novelty searches (ratio=%.2f) — "
        "requesting convergence stop.",
    ),
    "fulfilled": (
        logging.INFO,
        "[fulfillment] answer produced (%d chars) + %d findings + low-novelty search "
        "— finalizing.",
    ),
}


def note_log_line(note: TurnNote) -> Tuple[int, str]:
    """The level and the message a note is logged with."""
    level, template = _NOTE_LOGS[note.kind]
    return level, template % note.values


class TurnEvaluationController:
    """One per-turn decision point shared by the headless and streaming loops.

    Composes the already-shared guards (:class:`SpinDetector`, :class:`NudgePolicy`) with the
    :class:`ContentRepetitionDetector`, :class:`PlateauDetector` and search novelty. What it
    remembers is plain data (:class:`TurnState`); see ``snapshot`` and ``restore``.
    Both AgenticLoop modes feed one :class:`TurnObservation` and apply the stop verdict.
    Turn execution stays loop-local; the loop dispatches the selected nudge after its
    terminal gates without re-evaluating this policy.
    """

    def __init__(
        self,
        spin_detector: Optional[SpinDetector] = None,
        nudge_policy: Optional[NudgePolicy] = None,
        content_repetition: Optional[ContentRepetitionDetector] = None,
        plateau: Optional[PlateauDetector] = None,
        search_novelty: Optional[SearchNoveltyTracker] = None,
        *,
        enable_budget_warning: bool = True,
        enable_plateau_nudge: bool = True,
        enable_search_novelty: bool = True,
        min_iterations_before_force_complete: int = 2,
        enable_fulfillment_complete: bool = True,
        fulfillment_summary_min_chars: int = 800,
        fulfillment_min_findings: int = 3,
        min_iterations_before_fulfillment: int = 4,
    ) -> None:
        self.spin_detector = spin_detector or SpinDetector()
        self.nudge_policy = nudge_policy or NudgePolicy()
        self.content_repetition = content_repetition or ContentRepetitionDetector()
        self.plateau = plateau or PlateauDetector()
        self.search_novelty = search_novelty or SearchNoveltyTracker()
        # Per-loop preservation of genuine current differences: the headless loop owns plateau
        # via its own adaptive-termination (FAIL/extend) and emits budget warnings; the streaming
        # loop nudges on plateau and never warned on budget. Flags keep each exact until a
        # deliberate convergence pass.
        self._enable_budget_warning = enable_budget_warning
        self._enable_plateau_nudge = enable_plateau_nudge
        self._enable_search_novelty = enable_search_novelty
        self._min_iterations_before_force_complete = min_iterations_before_force_complete
        # Fulfillment-complete: stop the redundant turns once a substantial answer exists AND
        # enough findings were gathered AND the latest search is no longer adding much. The
        # large summary threshold + findings floor + low-novelty gate keep it conservative.
        self._enable_fulfillment_complete = enable_fulfillment_complete
        self._fulfillment_summary_min_chars = fulfillment_summary_min_chars
        self._fulfillment_min_findings = fulfillment_min_findings
        self._min_iterations_before_fulfillment = min_iterations_before_fulfillment
        self._best_content_len = 0

    def reset(self) -> None:
        self.spin_detector.reset()
        self.content_repetition.reset()
        self.plateau.reset()
        self.search_novelty.reset()
        self._best_content_len = 0

    def snapshot(self) -> TurnState:
        """Copy everything this controller remembers, as plain data."""
        return TurnState(
            schema_version=TURN_STATE_SCHEMA_VERSION,
            spin=_remembered(self.spin_detector, SpinHistory),
            content_repetition=_remembered(self.content_repetition, RepetitionHistory),
            plateau=_remembered(self.plateau, PlateauHistory),
            search_novelty=_remembered(self.search_novelty, NoveltyHistory),
            best_content_len=self._best_content_len,
        )

    def restore(self, state: TurnState) -> None:
        """Forget the current run and remember ``state`` instead. Thresholds do not change."""
        _remind(self.spin_detector, SpinHistory, state.spin)
        _remind(self.content_repetition, RepetitionHistory, state.content_repetition)
        _remind(self.plateau, PlateauHistory, state.plateau)
        _remind(self.search_novelty, NoveltyHistory, state.search_novelty)
        self._best_content_len = state.best_content_len

    @classmethod
    def from_exploration_settings(
        cls,
        exploration: Any = None,
        *,
        spin_detector: Optional[SpinDetector] = None,
        nudge_policy: Optional[NudgePolicy] = None,
        enable_plateau_nudge: bool = True,
        enable_budget_warning: bool = True,
        enable_search_novelty: bool = True,
    ) -> "TurnEvaluationController":
        """Build a controller with convergence thresholds from ``ExplorationSettings``.

        ``exploration`` is an ``ExplorationSettings`` (or ``None`` for defaults). Read
        defensively via getattr so a partial/old settings object still works. Per-loop flags
        (plateau/budget/novelty) stay caller-controlled; the numeric thresholds and the
        guard on/off switches come from settings.
        """

        def _g(name: str, default: Any) -> Any:
            return getattr(exploration, name, default) if exploration is not None else default

        novelty_cfg = NoveltyConfig.from_exploration(exploration)
        return cls(
            spin_detector=spin_detector,
            nudge_policy=nudge_policy,
            search_novelty=SearchNoveltyTracker(config=novelty_cfg),
            enable_plateau_nudge=enable_plateau_nudge,
            enable_budget_warning=enable_budget_warning,
            enable_search_novelty=enable_search_novelty
            and bool(_g("search_novelty_guard_enabled", True)),
            min_iterations_before_force_complete=_g("min_iterations_before_force_complete", 2),
            enable_fulfillment_complete=bool(_g("fulfillment_completion_enabled", True)),
            fulfillment_summary_min_chars=_g("fulfillment_summary_min_chars", 800),
            fulfillment_min_findings=_g("fulfillment_min_findings", 3),
            min_iterations_before_fulfillment=_g("min_iterations_before_fulfillment", 4),
        )

    @classmethod
    def from_config(cls, config: "TurnConfig") -> "TurnEvaluationController":
        """A controller that decides with ``config`` and remembers nothing yet."""
        return cls(
            spin_detector=SpinDetector(config=SpinDetectorConfig(**config.spin.model_dump())),
            nudge_policy=NudgePolicy(SpinDetectorConfig(**config.nudge.model_dump())),
            content_repetition=ContentRepetitionDetector(
                min_content_len=config.repetition.min_content_len,
                history=config.repetition.history,
            ),
            plateau=PlateauDetector(
                window=config.plateau.window,
                tolerance=config.plateau.tolerance,
                ceiling=config.plateau.ceiling,
            ),
            search_novelty=SearchNoveltyTracker(
                config=NoveltyConfig(**config.novelty.model_dump())
            ),
            enable_budget_warning=config.enable_budget_warning,
            enable_plateau_nudge=config.enable_plateau_nudge,
            enable_search_novelty=config.enable_search_novelty,
            min_iterations_before_force_complete=config.min_iterations_before_force_complete,
            enable_fulfillment_complete=config.enable_fulfillment_complete,
            fulfillment_summary_min_chars=config.fulfillment_summary_min_chars,
            fulfillment_min_findings=config.fulfillment_min_findings,
            min_iterations_before_fulfillment=config.min_iterations_before_fulfillment,
        )

    def _decide(
        self, observation: TurnObservation, *, record_spin: bool
    ) -> Tuple[TurnDecision, Tuple[TurnNote, ...]]:
        """Run the shared per-turn guards on what this controller remembers.

        This one method decides both ways: :meth:`evaluate`, on the detectors a run keeps,
        and :func:`decide`, on a copy of a saved state. It changes nothing but this
        controller and logs nothing: what it noticed comes back as notes.
        """
        notes: List[TurnNote] = []

        # 1. Spin detection (shared component; the loop feeds its own unless record_spin).
        if record_spin:
            self.spin_detector.record_turn(
                has_tool_calls=observation.has_tool_calls,
                all_blocked=observation.all_blocked,
                tool_names=observation.tool_names,
                tool_count=observation.tool_count,
                tool_signatures=observation.tool_signatures,
            )

        # 2. Content repetition — a hard stop (degraded) when the agent repeats itself.
        action = self.content_repetition.record(observation.content)
        if action in _TERMINAL_REPETITION_ACTIONS:
            notes.append(
                TurnNote(
                    "content_repetition_stop",
                    (
                        action,
                        self.content_repetition.repetition_count,
                        len(observation.content or ""),
                    ),
                )
            )
            return (
                TurnDecision(
                    stop=True,
                    terminal_success=False,
                    stop_reason="content_repetition",
                    stop_message=_REPETITION_STOP_MESSAGE,
                    metadata={"repetition_action": action},
                ),
                tuple(notes),
            )

        # 2.5 Search novelty — stop redundant exploration after persistent saturation.
        # This signal does not synthesize an answer or override completion checks.
        novelty = self.search_novelty.record_turn(observation.tool_results)
        _editing = bool(
            {get_canonical_name(t) for t in (observation.tool_names or set())}
            & {"edit", "write", "create_file", "replace_in_file"}
        )
        if (
            self._enable_search_novelty
            and novelty.should_force_complete
            and not _editing  # never cut short a turn that is actively making edits
            and observation.iteration >= self._min_iterations_before_force_complete
        ):
            notes.append(
                TurnNote(
                    "search_saturated", (novelty.consecutive_low_novelty, novelty.novelty_ratio)
                )
            )
            return (
                TurnDecision(
                    stop=True,
                    terminal_success=True,
                    stop_reason="search_saturated",
                    stop_message="\n\n[Search saturated — stopping further exploration.]",
                    metadata={"novelty_ratio": novelty.novelty_ratio},
                ),
                tuple(notes),
            )

        # 2.6 Fulfillment-complete — stop redundant turns once a SUBSTANTIAL answer has been
        # produced AND enough findings gathered AND the latest search is no longer adding much.
        # Fires earlier than pure saturation (1 low-novelty turn vs N) but only when a real
        # answer already exists, so it trims over-verification without cutting analysis short.
        self._best_content_len = max(self._best_content_len, len(observation.content or ""))
        if (
            self._enable_fulfillment_complete
            and not _editing
            and self._best_content_len >= self._fulfillment_summary_min_chars
            and novelty.total_distinct_hits >= self._fulfillment_min_findings
            and novelty.had_search
            and novelty.consecutive_low_novelty >= 1
            and observation.iteration >= self._min_iterations_before_fulfillment
        ):
            notes.append(
                TurnNote("fulfilled", (self._best_content_len, novelty.total_distinct_hits))
            )
            return (
                TurnDecision(
                    stop=True,
                    terminal_success=True,
                    stop_reason="fulfilled",
                    stop_message="\n\n[Sufficient findings and an answer produced — finalizing.]",
                    metadata={"findings": novelty.total_distinct_hits},
                ),
                tuple(notes),
            )

        # 3. Plateau (productivity-weighted) — may warrant a nudge (when enabled for this loop).
        plateau = self.plateau.record(observation.productive_count, len(observation.content or ""))
        plateau_should_nudge = plateau.should_nudge and self._enable_plateau_nudge

        # 4. Nudge selection: spin > synthesize (search saturation) > plateau > budget warning.
        nudge_message: Optional[str] = None
        nudge_role = "user"
        nudge_kind: Optional[str] = None

        spin_nudge = self.nudge_policy.evaluate(
            self.spin_detector,
            iteration=observation.iteration,
            max_iterations=observation.max_iterations,
            intent=observation.intent,
        )
        if spin_nudge.should_inject:
            nudge_message, nudge_role = spin_nudge.message, spin_nudge.role
            nudge_kind = spin_nudge.nudge_type.value
        elif self._enable_search_novelty and novelty.should_nudge:
            nudge_message = synthesize_nudge_message()
            nudge_kind = "synthesize"
        elif plateau_should_nudge:
            nudge_message = self._plateau_message(_is_write(observation.intent))
            nudge_kind = "plateau"
        elif self._enable_budget_warning:
            budget_nudge = self.nudge_policy.budget_warning(
                observation.iteration, observation.max_iterations, intent=observation.intent
            )
            if budget_nudge.should_inject:
                nudge_message, nudge_role = budget_nudge.message, budget_nudge.role
                nudge_kind = budget_nudge.nudge_type.value

        return (
            TurnDecision(
                nudge_message=nudge_message,
                nudge_role=nudge_role,
                nudge_kind=nudge_kind,
                metadata={"plateau": plateau.is_plateau, "score": plateau.score},
            ),
            tuple(notes),
        )

    def evaluate(self, observation: TurnObservation, *, record_spin: bool = True) -> TurnDecision:
        """Run the shared per-turn guards and return a single decision.

        ``record_spin`` lets a caller that already feeds its own ``SpinDetector`` (the loop
        does) skip the re-recording and have the controller read the current spin state, so
        wiring the controller in doesn't double-count turns.
        """
        decision, notes = self._decide(observation, record_spin=record_spin)
        for note in notes:
            level, message = note_log_line(note)
            logger.log(level, message)
        return decision

    @staticmethod
    def _plateau_message(intent_is_write: bool) -> str:
        return plateau_nudge_message(intent_is_write)


def plateau_nudge_message(intent_is_write: bool) -> str:
    """The shared plateau nudge text (write-intent aware) used by both loops."""
    if intent_is_write:
        return (
            "Progress stalled. You have enough context — stop reading and apply the change "
            'now with edit(ops=[{"type": "replace", "path": "file", "old_str": "exact text", '
            '"new_str": "replacement"}]).'
        )
    return (
        "Progress seems stalled. Try a different approach or summarize what you've found " "so far."
    )


# =============================================================================
# The decision as data: what it is given, and how that is written down
# =============================================================================


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class SpinThresholds(_Frozen):
    """Thresholds of the spin history, and of the nudge policy that reads it."""

    max_no_tool_turns: int
    repetition_threshold: int
    read_only_escalation_threshold: int
    max_consecutive_all_blocked: int


class RepetitionThresholds(_Frozen):
    min_content_len: int
    history: int


class PlateauThresholds(_Frozen):
    window: int
    tolerance: FiniteFloat
    ceiling: FiniteFloat


class NoveltyThresholds(_Frozen):
    novelty_ratio_threshold: FiniteFloat
    consecutive_low_novelty_limit: int
    nudge_after_low_novelty: int
    min_search_turns: int


def _spin_thresholds(config: Any) -> SpinThresholds:
    return SpinThresholds(**{name: getattr(config, name) for name in SpinThresholds.model_fields})


def _default_spin() -> SpinThresholds:
    return _spin_thresholds(SpinDetectorConfig())


def _default_repetition() -> RepetitionThresholds:
    detector = ContentRepetitionDetector()
    return RepetitionThresholds(min_content_len=detector.min_content_len, history=detector.history)


def _default_plateau() -> PlateauThresholds:
    detector = PlateauDetector()
    return PlateauThresholds(
        window=detector.window, tolerance=detector.tolerance, ceiling=detector.ceiling
    )


def _default_novelty() -> NoveltyThresholds:
    config = NoveltyConfig()
    return NoveltyThresholds(
        **{name: getattr(config, name) for name in NoveltyThresholds.model_fields}
    )


def _whole(limit: Any, rounded: Callable[[float], int] = math.ceil) -> Any:
    """``limit`` as the whole number that a counter meets at the same point.

    ``rounded`` is ``math.floor`` where the counter has to go beyond the limit.
    """
    if not isinstance(limit, float) or math.isnan(limit):
        return limit
    if math.isinf(limit):
        return sys.maxsize if limit > 0 else -sys.maxsize
    return rounded(limit)


def as_finite(value: Any) -> float:
    """``value`` as a float that JSON can carry; no ratio or score reaches the largest one.

    Raises:
        ValueError: For NaN. Nothing compares with it, so no number decides the same.
    """
    number = float(value)
    if math.isnan(number):
        raise ValueError("a threshold must be a number, not NaN")
    return max(-sys.float_info.max, min(sys.float_info.max, number))


class TurnConfig(_Frozen):
    """Every threshold and switch the turn decision reads, as plain data.

    The defaults are the defaults of the detectors, so ``TurnConfig()`` decides exactly as a
    controller built without arguments. Nothing in it is read from settings, the environment
    or a live object while a decision runs.
    """

    spin: SpinThresholds = Field(default_factory=_default_spin)
    nudge: SpinThresholds = Field(default_factory=_default_spin)
    repetition: RepetitionThresholds = Field(default_factory=_default_repetition)
    plateau: PlateauThresholds = Field(default_factory=_default_plateau)
    novelty: NoveltyThresholds = Field(default_factory=_default_novelty)
    enable_budget_warning: StrictBool = True
    enable_plateau_nudge: StrictBool = True
    enable_search_novelty: StrictBool = True
    min_iterations_before_force_complete: int = 2
    enable_fulfillment_complete: StrictBool = True
    fulfillment_summary_min_chars: int = 800
    fulfillment_min_findings: int = 3
    min_iterations_before_fulfillment: int = 4

    @classmethod
    def of(cls, controller: "TurnEvaluationController") -> "TurnConfig":
        """The thresholds and switches ``controller`` decides with, as it is now."""
        repetition = controller.content_repetition
        plateau = controller.plateau
        novelty = controller.search_novelty.config
        return cls(
            spin=_spin_thresholds(controller.spin_detector.config),
            nudge=_spin_thresholds(controller.nudge_policy.config),
            repetition=RepetitionThresholds(
                min_content_len=repetition.min_content_len, history=repetition.history
            ),
            plateau=PlateauThresholds(
                window=plateau.window,
                tolerance=as_finite(plateau.tolerance),
                ceiling=as_finite(plateau.ceiling),
            ),
            novelty=NoveltyThresholds(
                novelty_ratio_threshold=as_finite(novelty.novelty_ratio_threshold),
                consecutive_low_novelty_limit=_whole(novelty.consecutive_low_novelty_limit),
                nudge_after_low_novelty=_whole(novelty.nudge_after_low_novelty),
                min_search_turns=_whole(novelty.min_search_turns, math.floor),
            ),
            enable_budget_warning=controller._enable_budget_warning,
            enable_plateau_nudge=controller._enable_plateau_nudge,
            enable_search_novelty=controller._enable_search_novelty,
            min_iterations_before_force_complete=_whole(
                controller._min_iterations_before_force_complete
            ),
            enable_fulfillment_complete=controller._enable_fulfillment_complete,
            fulfillment_summary_min_chars=_whole(controller._fulfillment_summary_min_chars),
            fulfillment_min_findings=_whole(controller._fulfillment_min_findings),
            min_iterations_before_fulfillment=_whole(controller._min_iterations_before_fulfillment),
        )


def _results_to_json(
    tool_results: Optional[List[Dict[str, Any]]],
) -> Optional[List[Dict[str, Any]]]:
    """Only what the decision reads from ``tool_results``.

    For each call that is a dict: whether it succeeded, its tool name, and the files it
    returned. A result holds far more (its arguments, output, timing), none of which can
    change a decision, and some of which differs from one run to the next.
    """
    if tool_results is None:
        return None
    projected: List[Dict[str, Any]] = []
    for result in tool_results:
        if not isinstance(result, dict):
            continue
        items = result.get("result_items")
        paths = [
            str(item.get("path") or item.get("file_path"))
            for item in (items if isinstance(items, list) else [])
            if isinstance(item, dict) and (item.get("path") or item.get("file_path"))
        ]
        projected.append(
            {
                "tool_name": result.get("tool_name") or result.get("name") or "",
                "success": result.get("success", True),
                "result_items": [{"path": path} for path in paths],
            }
        )
    return projected


@dataclass(frozen=True)
class TurnResult:
    """What one decision answers: the state to remember, the decision and what it noticed."""

    state: TurnState
    decision: TurnDecision
    notes: Tuple[TurnNote, ...]


def decide(
    state: TurnState,
    observation: TurnObservation,
    config: Optional[TurnConfig] = None,
    *,
    spin_recorded: bool = False,
) -> TurnResult:
    """Decide one turn from a copy of ``state``.

    Nothing the decision is given changes, and nothing is read or written anywhere else, so
    the same state, observation and config always give the same answer. A saved state can
    therefore be replayed, and the decision can be made elsewhere (the shared core,
    FEP-0052) and checked against this one.

    ``spin_recorded`` says ``state.spin`` already includes this turn, because the caller
    feeds the spin history itself, as the loop does.
    """
    controller = TurnEvaluationController.from_config(config or TurnConfig())
    controller.restore(state)
    decision, notes = controller._decide(observation, record_spin=not spin_recorded)
    return TurnResult(state=controller.snapshot(), decision=decision, notes=notes)


def observation_to_json(observation: TurnObservation) -> Dict[str, Any]:
    """``observation`` as JSON data.

    The intent is written as its value (``"write_allowed"`` or ``null``), so the data needs no
    runtime type to be read back: :func:`observation_from_json` leaves it a string, and the
    decision compares intents by value. Tool results are reduced to what the decision
    reads (:func:`_results_to_json`), which decides the same as the full results.
    """
    signatures = observation.tool_signatures
    intent = observation.intent
    return {
        "content": observation.content,
        "productive_count": observation.productive_count,
        "has_tool_calls": observation.has_tool_calls,
        "all_blocked": observation.all_blocked,
        "tool_names": sorted(observation.tool_names or ()),
        "tool_count": observation.tool_count,
        "tool_signatures": sorted(signatures) if signatures is not None else None,
        "iteration": observation.iteration,
        "max_iterations": observation.max_iterations,
        "intent": getattr(intent, "value", intent),
        "tool_results": _results_to_json(observation.tool_results),
    }


def observation_from_json(data: Mapping[str, Any]) -> TurnObservation:
    """The observation :func:`observation_to_json` wrote. ``data`` must be complete."""
    signatures = data["tool_signatures"]
    return TurnObservation(
        content=data["content"],
        productive_count=data["productive_count"],
        has_tool_calls=data["has_tool_calls"],
        all_blocked=data["all_blocked"],
        tool_names=set(data["tool_names"]),
        tool_count=data["tool_count"],
        tool_signatures=set(signatures) if signatures is not None else None,
        iteration=data["iteration"],
        max_iterations=data["max_iterations"],
        intent=data["intent"],
        tool_results=data["tool_results"],
    )


def decision_to_json(decision: TurnDecision) -> Dict[str, Any]:
    """``decision`` as JSON data."""
    return asdict(decision)


def decision_from_json(data: Mapping[str, Any]) -> TurnDecision:
    """The decision :func:`decision_to_json` wrote. ``data`` must be complete."""
    return TurnDecision(**dict(data))


def config_to_json(config: TurnConfig) -> Dict[str, Any]:
    return config.model_dump(mode="json")


def config_from_json(data: Mapping[str, Any]) -> TurnConfig:
    return TurnConfig.model_validate(data)
