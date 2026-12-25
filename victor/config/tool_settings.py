"""Tool execution, selection, and retry configuration."""

from __future__ import annotations

import os
from typing import Dict, List, Literal, Optional, Set

from pydantic import BaseModel, Field, field_validator

from victor.config.model_capabilities import _load_tool_capable_patterns_from_yaml
from victor.config.orchestrator_constants import BUDGET_LIMITS


class ToolSettings(BaseModel):
    """Tool execution, selection, and retry configuration."""

    completion_tools: List[str] = Field(
        default_factory=list,
        description=(
            "Caller-declared completion-critical tool names. A declared tool "
            "is never suppressed by loop safeguards (budget-exhaustion skips, "
            "repeated-failing-call and semantic-dedup skips, post-warning "
            "signature blocks): its call always executes so the caller's run "
            "can finish. Generic — the framework never interprets what a "
            "declared tool does. Default empty = unchanged behavior."
        ),
    )
    tool_call_budget: int = Field(default_factory=lambda: BUDGET_LIMITS.max_session_budget)
    tool_call_budget_warning_threshold: int = Field(
        default_factory=lambda: int(
            BUDGET_LIMITS.max_session_budget * BUDGET_LIMITS.warning_threshold_pct
        )
    )
    tool_call_budget_warning_pct: float = Field(
        default=0.8,
        ge=0.5,
        le=0.99,
        description="Warn when tool usage reaches this fraction of the turn budget",
    )
    tool_call_budget_warning_remaining: int = Field(
        default=5,
        ge=1,
        le=100,
        description="Warn when this many or fewer tool calls remain in the current turn",
    )
    tool_budget_progress_relief_enabled: bool = Field(
        default=True,
        description="Allow a bounded one-time budget extension when action tasks show progress",
    )
    tool_budget_progress_relief_amount: int = Field(
        default=10,
        ge=1,
        le=100,
        description="Maximum number of extra tool calls to grant for progress-based relief",
    )
    tool_budget_progress_relief_max_uses: int = Field(
        default=1,
        ge=0,
        le=5,
        description="Maximum number of progress-based budget relief grants per turn",
    )
    tool_budget_calibration_enabled: bool = Field(
        default=False,
        description=(
            "Opt-in RL-driven tool-budget calibration. When True, the session "
            "overlay is derived from aggregated rl_tool_q + decision_outcome "
            "signals via BudgetCalibrator. Default False = unchanged behavior; "
            "low-confidence recommendations always retain the baseline."
        ),
    )
    # Subagent spawn (FOU-A1): per-spawn tool budget for child agents.
    # None = the member-execution substrate's per-role default budget.
    spawn_subagent_tool_budget: Optional[int] = Field(
        default=None,
        ge=1,
        description=(
            "Tool-call budget for agents created by the spawn_subagent tool "
            "(FOU-A1). None uses the subagent substrate's per-role default. "
            "The spawn call itself always counts against the parent's live "
            "tool-call budget."
        ),
    )
    tool_selection_enabled: bool = Field(
        default=False,
        description=(
            "Semantic per-turn tool pruning (top-K narrowing of the toolset "
            "offered to the LLM). Default False: every enabled registered tool "
            "reaches the LLM call as-is, byte-stable across turns - a narrow "
            "per-turn supply starves agentic loops that need tools the ranker "
            "did not surface. Opt in here or via the legacy flat env "
            "VICTOR_TOOL_SELECTION (honored by "
            "victor.config.tool_selection_access.is_tool_selection_enabled)."
        ),
    )
    tool_budget_calibration_min_confidence: float = Field(
        default=0.7,
        ge=0.0,
        le=1.0,
        description=(
            "Minimum calibrator confidence required to apply a calibrated "
            "overlay; below this the baseline settings are returned unchanged. "
            "Default 0.7 per FEP-0002 review (see Open Questions #1)."
        ),
    )
    tool_calling_models: Dict[str, list[str]] = Field(
        default_factory=_load_tool_capable_patterns_from_yaml
    )
    tool_retry_enabled: bool = True
    tool_retry_max_attempts: int = 3
    tool_retry_base_delay: float = 1.0
    tool_retry_max_delay: float = 10.0
    fallback_max_tools: int = 8
    enable_tool_deduplication: bool = True
    tool_deduplication_window_size: int = 20
    use_semantic_tool_selection: bool = True
    embedding_provider: str = "sentence-transformers"
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    tool_cache_enabled: bool = True
    tool_cache_ttl: int = 600
    tool_cache_allowlist: List[str] = Field(
        default_factory=lambda: [
            "read",
            "ls",
            "grep",
            "overview",
            "diff",
            "code_search",
            "semantic_code_search",
            "list_directory",
            "plan_files",
        ]
    )
    generic_result_cache_enabled: bool = False
    generic_result_cache_ttl: int = 300
    # Destination policy for research page fetches (web_fetch, Codex finding
    # 12). Empty list = every destination admitted (local single-operator
    # default; behavior unchanged). Non-empty = only the listed hosts (exact
    # match or subdomain, case-insensitive) may be fetched — enforced at the
    # web_fetch entry point, re-checked at EVERY redirect hop and on the
    # browser render path's final URL; violations return a structured error
    # naming the denied destination.
    web_fetch_allowed_hosts: List[str] = Field(default_factory=list)
    tool_selection_cache_enabled: bool = True
    tool_selection_cache_ttl: int = 300
    tool_validation_mode: str = "lenient"
    # Token budget for tool schemas broadcast to LLM.
    # When total estimated tokens exceed this budget, lowest-ranked tools
    # are demoted (COMPACT→STUB) or dropped (tail STUBs removed).
    # Default 4000 is a safe ceiling: with fallback_max_tools=8, the tiered
    # selection typically uses ~650 tokens, so this only triggers if someone
    # raises fallback_max_tools significantly. Set 0 to disable enforcement.
    max_tool_schema_tokens: int = 4000
    # Promote high-confidence semantic matches from STUB→COMPACT.
    # Tools with semantic similarity >= this threshold get richer schemas.
    schema_promotion_threshold: float = 0.8
    # Maximum MCP tools to broadcast per turn (when relevance filtering is active)
    max_mcp_tools_per_turn: int = 12
    # Enable cross-turn tool result deduplication (session-scoped cache)
    cross_turn_dedup_enabled: bool = True
    cross_turn_dedup_ttl: int = 300  # seconds

    # Untrusted-content containment (ADR-037): envelope model-bound tool
    # output in a provenance-tagged envelope with a session canary. Default
    # on per the ADR graduation decision; explicit escape hatch only.
    untrusted_content_envelopes: bool = Field(
        default=True,
        description=(
            "Wrap model-bound tool output in the ADR-037 provenance envelope "
            "(source class, origin, session canary). User previews are not "
            "enveloped."
        ),
    )
    # Canary blocking floor (ADR-037 decision 3, non-negotiable tier):
    # a session canary token appearing in any outbound tool argument
    # hard-fails the action (deterministic exfiltration block).
    canary_blocking_enabled: bool = Field(
        default=True,
        description=(
            "Block any tool call whose arguments contain the session canary "
            "token from a provenance envelope (ADR-037 exfiltration floor)."
        ),
    )
    # Injection screen (ADR-037 decision 2, FOU-S3c): pattern classifiers
    # over model-bound tool output; flagged spans are highlighted INSIDE
    # the envelope. Annotation-only delivery by the ADR graduation decision
    # — this screen itself never blocks; the hard-fail escalation lives in
    # untrusted_content_hard_fail below.
    untrusted_content_screen: bool = Field(
        default=True,
        description=(
            "Run the ADR-037 injection-family screen over model-bound tool "
            "output and highlight flagged spans inside the envelope "
            "(advisory only — never blocks delivery)."
        ),
    )
    # FOU-S3d hard-fail wiring (ADR-037 decision 2 + ADR-036 graduation):
    # when ON, a tool call whose arguments echo content matching an
    # injection family the screen flagged earlier in this session hard-fails
    # through the same containment gate as canary blocking. Default OFF —
    # the battery verdict (GRADUATE_HARD_FAIL_CANDIDATE) ships the MECHANISM
    # dormant; the flip is a field-data decision per ADR-036.
    untrusted_content_hard_fail: bool = Field(
        default=False,
        description=(
            "Block tool calls whose arguments echo injection-family content "
            "flagged earlier in the session by the ADR-037 screen. Default "
            "off: mechanism ships dormant; flipping is gated on field data "
            "per the ADR-036 graduation policy."
        ),
    )

    # Tool output preview configuration (user display only, does NOT affect LLM)
    tool_output_preview_enabled: bool = Field(
        default=True,
        description="Show tool output preview to user (default: yes for transparency)",
    )
    tool_output_preview_lines: int = Field(
        default=3,
        ge=1,
        le=10,
        description="Number of lines to show in tool output preview (default: 3)",
    )
    tool_output_pruning_enabled: bool = Field(
        default=True,
        description="[DEPRECATED - Now only affects user preview, NOT LLM input] Enable tool output pruning for user display",
    )
    tool_output_pruning_safe_only: bool = Field(
        default=True,
        description="Prune only safe verbose read-heavy tool outputs by default; set false for broader opt-in pruning",
    )
    tool_output_show_transparency: bool = Field(
        default=True,
        description="Show preview status to user when output was truncated for display (default: yes)",
    )
    tool_output_expand_hotkey: str = Field(
        default="^O",
        description="Hotkey to expand tool output preview (default: Ctrl+O, format: ^X for Ctrl+X)",
    )

    # Tool output byte limit for display
    # This is separate from pruning and affects what users see in terminal/UI
    # When pruning is disabled (accuracy-first), byte limit should be higher
    tool_output_byte_limit_mb: float = Field(
        default=10.0,  # 10MB default (much higher when accuracy matters)
        ge=1.0,  # Minimum 1MB
        le=100.0,  # Maximum 100MB
        description="Maximum tool output size in MB for display (default: 10MB, higher when pruning disabled)",
    )

    # Shell output condensation (rtk-style, applies to the LLM path)
    # Command-aware structural compression of shell output: pytest failures+summary,
    # git status grouping, install/build noise stripping. Diagnostic content is
    # preserved verbatim; raw output is teed to .victor/tool_output/ for recovery.
    shell_output_condensation_enabled: bool = Field(
        default=True,
        description="Condense recognized shell command output (pytest, git, pip/npm/cargo) before LLM injection; fail-open passthrough on parse anomalies",
    )
    shell_output_raw_tee_enabled: bool = Field(
        default=True,
        description="Tee raw shell output to .victor/tool_output/ when condensed, so the full log stays retrievable",
    )
    shell_frugal_flags_enabled: bool = Field(
        default=True,
        description="Rewrite recognized commands to quieter forms before execution (e.g. pytest -q --tb=short -rxX); explicit user flags are never overridden",
    )

    # Adaptive preview sizing (context-aware)
    tool_output_preview_adaptive: bool = Field(
        default=True,
        description="Adjust preview size based on content type and size (default: enabled)",
    )
    tool_output_preview_lines_min: int = Field(
        default=1,
        ge=1,
        le=10,
        description="Minimum preview lines for adaptive mode (default: 1)",
    )
    tool_output_preview_lines_max: int = Field(
        default=10,
        ge=1,
        le=20,
        description="Maximum preview lines for adaptive mode (default: 10)",
    )

    # Tool grouping for content organization
    enable_tool_grouping: bool = Field(
        default=True,
        description=(
            "DEPRECATED (no-op): per-result category group headers were removed "
            "from the live renderer — results arrive in execution order, so "
            "arrival-order grouping grouped nothing. Field kept for config "
            "compatibility."
        ),
    )

    typed_replies: Literal["auto", "off"] = Field(
        default="auto",
        description=(
            "Deliver replies exactly as the model wrote them when the provider labels "
            "tool calls and reasoning itself (FEP-0053). 'off' restores the old text "
            "clean-up for one minor release."
        ),
    )

    @field_validator("typed_replies", mode="before")
    @classmethod
    def _accept_yaml_switch(cls, value: object) -> object:
        """YAML reads a plain ``off`` as False."""
        return {False: "off", True: "auto"}[value] if isinstance(value, bool) else value

    tool_progress_streaming_enabled: bool = Field(
        default=True,
        description=(
            "Stream partial stdout/stderr from long-running tools (shell, "
            "code_search) into a live terminal block while they run (default: "
            "enabled). UI-only; never affects what the model sees."
        ),
    )

    # Rich formatting configuration
    rich_formatting_enabled: bool = Field(
        default=True,
        description="Enable Rich markup formatting for tool outputs (default: True)",
    )
    rich_formatting_tools: List[str] = Field(
        default_factory=lambda: [
            "test",
            "pytest",
            "run_tests",
            "code_search",
            "semantic_code_search",
            "git",
            "http",
            "https",
            "database",
            "db",
            "sql",
            "refactor",
            "refactoring",
            "docker",
            "security",
            "security_scan",
            # Phase 7: Additional formatters
            "shell",
            "bash",
            "exec",
            "filesystem",
            "ls",
            "find",
            "cat",
            "read",
            "overview",
            "network",
            "ping",
            "traceroute",
            "dns",
            "build",
            "make",
            "cmake",
            "cargo",
            "npm",
            "pip",
        ],
        description="Tools that use Rich formatting (default: major tools with formatters)",
    )
    rich_formatting_max_output_size: int = Field(
        default=1_000_000,
        ge=100_000,
        le=10_000_000,
        description="Maximum formatted output size in bytes (default: 1MB)",
    )
    rich_formatting_max_time_ms: int = Field(
        default=200,
        ge=50,
        le=5000,
        description="Maximum formatting time in milliseconds (default: 200ms)",
    )
    rich_formatting_cache_enabled: bool = Field(
        default=True,
        description="Enable caching of formatted outputs (default: True)",
    )
    rich_formatting_cache_ttl: int = Field(
        default=300,
        ge=60,
        le=3600,
        description="Formatted output cache TTL in seconds (default: 300s = 5 minutes)",
    )
    rich_formatting_cache_size: int = Field(
        default=100,
        ge=10,
        le=1000,
        description="Maximum number of formatted outputs to cache (default: 100)",
    )
    rich_formatting_fallback_enabled: bool = Field(
        default=True,
        description="Enable fallback to plain text on formatting errors (default: True)",
    )
    rich_formatting_validation_enabled: bool = Field(
        default=True,
        description="Enable input validation before formatting (default: True)",
    )

    # Embedding-intensive tool concurrency configuration
    # These tools use embedding models and need lower concurrency limits
    # to prevent resource exhaustion (memory, CPU, embedding model contention)
    max_embedding_concurrent: int = Field(
        default_factory=lambda: int(os.getenv("VICTOR_MAX_EMBEDDING_CONCURRENT", "2")),
        ge=1,
        le=10,
        description="Maximum concurrent embedding-intensive tool executions (default: 2, env: VICTOR_MAX_EMBEDDING_CONCURRENT)",
    )
    embedding_intensive_tools: Set[str] = Field(
        default_factory=lambda: set(
            os.getenv(
                "VICTOR_EMBEDDING_INTENSIVE_TOOLS",
                "code_search,semantic_code_search",
            ).split(",")
        ),
        description="Tool names that require embedding concurrency limits (default: code_search,semantic_code_search, env: VICTOR_EMBEDDING_INTENSIVE_TOOLS)",
    )

    # Tool deduplication configuration
    # Unified deduplication across native, LangChain, and MCP tools
    enable_tool_deduplication: bool = Field(
        default=True,
        description="Enable cross-source tool deduplication (default: True)",
    )
    deduplication_priority_order: List[str] = Field(
        default_factory=lambda: ["native", "langchain", "mcp", "plugin"],
        description="Priority order for tool sources (highest to lowest) (default: native,langchain,mcp,plugin)",
    )
    deduplication_whitelist: List[str] = Field(
        default_factory=list,
        description="Tools to always allow (bypass deduplication) (default: [])",
    )
    deduplication_blacklist: List[str] = Field(
        default_factory=list,
        description="Tools to always skip (force deduplication) (default: [])",
    )
    deduplication_naming_enforcement: bool = Field(
        default=True,
        description="Enforce naming conventions (lgc_*, mcp_*, plg_*) (default: True)",
    )
    deduplication_semantic_threshold: float = Field(
        default=0.85,
        ge=0.0,
        le=1.0,
        description="Threshold for semantic similarity detection (0.0-1.0) (default: 0.85)",
    )

    # Provider-specific tool broadcasting optimization
    cloud_core_tool_set: str = Field(
        default="default",
        description="Cloud provider core tool set: default, expanded, or minimal (default: default)",
    )
    local_core_tool_set: str = Field(
        default="minimal",
        description="Local provider core tool set: minimal or expanded (default: minimal)",
    )
    schema_optimization_level: str = Field(
        default="aggressive",
        description="Schema optimization level: aggressive, moderate, or conservative (default: aggressive)",
    )
    max_dynamic_tools_local: int = Field(
        default=12,
        ge=0,
        le=20,
        description="Maximum dynamic tools per turn for local providers (default: 12)",
    )
    min_dynamic_tools_local: int = Field(
        default=8,
        ge=0,
        le=15,
        description="Minimum dynamic tools per turn for local providers (default: 8)",
    )


def get_tool_settings() -> ToolSettings:
    """Get the current tool settings from the global settings singleton.

    Returns:
        ToolSettings instance with current configuration

    Example:
        >>> from victor.config.tool_settings import get_tool_settings
        >>> settings = get_tool_settings()
        >>> if settings.tool_output_preview_enabled:
        ...     show_preview()
    """
    from victor.config.settings import get_settings

    global_settings = get_settings()
    if global_settings.tool_settings is None:
        # Return default ToolSettings if not configured
        return ToolSettings()
    return global_settings.tool_settings
