"""Single-agent runs on the real framework runtime.

``FrameworkAgent`` is a ``VictorClient`` bound to one operational mode and tool
list inside a sandbox directory. ``ReferenceAgent`` replaces the model offline
with a deterministic solver, so oracles can be tested without a key.

The model never gets a shell. When a demo needs code executed, the agent writes a
file and ``execution.py`` runs it guarded, then the harness hands the output back.
"""

from __future__ import annotations

import os
import time
import uuid
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from victor.observability.run_source import RunSource, tagged_source

from .model import Call, InfrastructureError, Trace, infrastructure_error, redact

Outcome = str  # "succeeded" | "failed" | "cancelled" | "unknown"
# A saved profile that already says "connect directly" with the right context window and
# budget. When it exists the runtime uses it as the base profile instead of cloning the
# InferFlux `default`; otherwise the session override below is self-contained.
FLASH_PROFILE = "zai-glm53-flash-direct"


@dataclass(frozen=True)
class ToolCall:
    name: str
    arguments: dict[str, Any]
    ok: bool = True


@dataclass
class Turn:
    text: str
    tool_calls: list[ToolCall] = field(default_factory=list)
    outcome: Outcome = "unknown"
    events: int = 0
    seconds: float = 0.0


Solver = Callable[[str, Path], tuple[str, list[ToolCall]]]


class Agent:
    label: str
    mode: str
    enabled_tools: list[str]
    trace: Trace
    record: bool = False  # turns are retained only when a run record is requested

    async def turn(self, message: str) -> Turn:
        raise NotImplementedError

    async def close(self) -> None:
        return None


class FrameworkAgent(Agent):
    """The production ``FrameworkSessionRunner`` → ``VictorClient`` path."""

    def __init__(
        self,
        sandbox: Path,
        *,
        mode: str,
        tools: Iterable[str],
        model: str,
        endpoint: str,
        max_iterations: int = 8,
    ) -> None:
        from victor.config.agentic_loop_settings import AgenticLoopSettings
        from victor.config.settings import Settings
        from victor.framework.session_config import ProviderOverrideConfig, SessionConfig
        from victor.framework.session_runner import FrameworkSessionRunner

        self.mode = mode
        self.trace = Trace(f"framework mode={mode}", "framework", model, endpoint)
        self._last_report: str | None = None
        self.trace.thinking = "reasoning_effort=low"
        self._tools = list(tools)
        self._sandbox = sandbox
        self.turns: list[dict[str, Any]] = []
        self._previous_cwd: str | None = None
        self._previous_paths: Any = None
        # The runtime shares one response cache across sessions. A per-agent reference in
        # every turn makes a replayed answer from an earlier run impossible; without it a
        # run whose files changed slightly can be served an earlier run's response.
        self._reference = f"run-{uuid.uuid4().hex[:8]}"
        settings = Settings(
            working_directory=str(sandbox),
            analytics_enabled=False,
            use_semantic_tool_selection=False,
            preload_embeddings=False,
            conversation_memory_enabled=False,
            conversation_embeddings_enabled=False,
            tool_cache_enabled=False,
            chat_max_iterations=max_iterations,
        )
        settings.mcp.mcp_enabled = False
        # Read-only tool results are cached on disk keyed by the file they name; a
        # sandbox must never be served another run's file. The builder reads the
        # nested tool setting first, so the flat alias alone is not enough.
        settings.tools.tool_cache_enabled = False
        profile_name: str | None = None
        try:
            saved = settings.load_profiles()
            if isinstance(saved, dict) and FLASH_PROFILE in saved:
                profile_name = FLASH_PROFILE
        except Exception:  # noqa: BLE001 - a missing or unreadable profile file is not fatal
            profile_name = None
        self.profile = profile_name or "override"
        self._runner = FrameworkSessionRunner(
            settings,
            SessionConfig(
                planning_enabled=False,
                mode=mode,
                agent_profile=profile_name,
                # The loop takes its bounds from here, not from Settings.chat_max_iterations.
                max_iterations=max_iterations,
                tool_budget=max_iterations + 4,
                agentic_loop=AgenticLoopSettings(executor="standard"),
                # ``lib_mode`` is the session's explicit "connect directly": it overrides
                # any gateway block that ``victor profiles pull`` wrote to profiles.d.
                provider_override=ProviderOverrideConfig(
                    provider="zai",
                    model=model,
                    coding_plan=endpoint == "coding",
                    lib_mode=True,
                    # GLM-5.3 reasons by default and reasoning counts against max_tokens;
                    # "low" keeps the runtime's 4096 budget for visible work.
                    reasoning_effort="low",
                ),
            ),
        )
        self._client: Any = None
        self.enabled_tools: list[str] = []
        self.label = f"framework mode={mode}"

    async def _ensure_ready(self) -> None:
        if self._client is not None:
            return
        prepared = self._runner.prepare_state(
            one_shot_mode=False, stream=True, show_reasoning=False
        )
        # The runtime resolves relative paths and writes its project database from the
        # process directory, not from Settings.working_directory. Enter the sandbox for
        # the agent's lifetime so neither leaks into the checkout.
        self._previous_cwd = os.getcwd()
        os.chdir(self._sandbox)
        # The project database location is cached per process, not derived from cwd.
        import victor.config.settings as settings_module

        self._previous_paths = settings_module._current_project_paths
        settings_module._current_project_paths = settings_module.ProjectPaths(self._sandbox)
        try:
            self._client = self._runner.create_client(prepared.config)
            agent = await self._client.initialize()
        except BaseException:
            self._restore_process_state()
            raise
        agent.set_tools(self._tools)
        orchestrator = agent.get_orchestrator()
        self.enabled_tools = sorted(orchestrator.get_enabled_tools())
        self.label = f"framework mode={self.mode} profile={self.profile} tools={self.enabled_tools}"
        self.trace.label = self.label
        temperature = getattr(orchestrator, "temperature", None)
        if isinstance(temperature, (int, float)):
            self.trace.temperature = float(temperature)
        usage_log = getattr(orchestrator, "usage_logger", None)
        for session in (
            getattr(orchestrator, "active_session_id", None),
            getattr(usage_log, "session_id", None),
        ):
            if isinstance(session, str) and session not in self.trace.session_ids:
                self.trace.session_ids.append(session)

    def _account(self, seconds: float, *, answered: bool) -> None:
        """Add the turn's real usage, from the runtime's own report of the turn."""
        report = self._client.get_last_turn_cost()
        if not report or report.get("task_id") == self._last_report:
            report = {}  # no report for this turn; an older one must not be counted twice
        self._last_report = report.get("task_id") or self._last_report
        details = report.get("metadata") or {}
        requests = int(report.get("request_count") or 0)
        failed = int((details.get("invocation_outcomes") or {}).get("error") or 0)
        completed = max(requests - failed, int(answered))
        if not completed:
            return
        coverage = details.get("usage_coverage")
        unreported = completed
        if isinstance(coverage, dict):
            unreported = max(completed - int(coverage.get("reported") or 0), 0)
        self.trace.calls.append(
            Call(
                "turn",
                seconds,
                int(report.get("api_prompt_tokens") or 0),
                int(report.get("api_completion_tokens") or 0),
                requests=completed,
                unreported=unreported,
                served_model=details.get("model"),
                temperature=self.trace.temperature,
                thinking=self.trace.thinking,
            )
        )

    @tagged_source(RunSource.DEMO)
    async def turn(self, message: str) -> Turn:
        """Run one turn.

        Raises:
            InfrastructureError: The provider or the runtime failed, so there is no answer.
        """
        from victor.core.async_utils import aclosing_if_supported

        try:
            await self._ensure_ready()
        except Exception as exc:
            error = InfrastructureError("harness", redact(f"{type(exc).__name__}: {exc}")[:400])
            self.trace.fail("start", error)
            raise error from exc
        message = (
            f"{message}\n\n(Reference {self._reference}: answer from the files of this run only.)"
        )
        started = time.perf_counter()
        parts: list[str] = []
        calls: list[ToolCall] = []
        outcome: Outcome = "unknown"
        events = 0
        failure: InfrastructureError | None = None
        try:
            async with aclosing_if_supported(self._client.stream(message)) as stream:
                async for event in stream:
                    events += 1
                    metadata = event.metadata or {}
                    if event.event_type == "content":
                        visible = (
                            "agentic_loop_success" not in metadata
                            and metadata.get("source") != "completion_summary_fallback"
                        )
                        if event.content and visible:
                            parts.append(event.content)
                    elif event.event_type in {"tool_call", "tool_error"}:
                        arguments = event.arguments if isinstance(event.arguments, dict) else {}
                        calls.append(
                            ToolCall(
                                event.tool_name or "tool",
                                arguments,
                                event.event_type == "tool_call",
                            )
                        )
                    elif event.event_type == "error":
                        problem = str(event.content or metadata.get("error") or "unknown error")
                        kind = (
                            "timeout"
                            if "timed out" in problem or "timeout" in problem
                            else "provider"
                        )
                        failure = InfrastructureError(kind, redact(problem)[:400])
                    elif event.event_type == "stream_end":
                        explicit = metadata.get("agentic_loop_success")
                        if type(explicit) is bool and event.success is explicit:
                            outcome = (
                                "cancelled"
                                if metadata.get("cancelled") is True
                                else ("succeeded" if explicit else "failed")
                            )
        except Exception as exc:
            failure = infrastructure_error(exc)
        if outcome == "succeeded":
            failure = None  # the runtime recovered from what it reported
        seconds = time.perf_counter() - started
        self._account(seconds, answered=failure is None)
        turn = Turn("".join(parts), calls, outcome, events, seconds)
        if self.record:
            self.turns.append(
                {
                    "message": message,
                    "text": turn.text,
                    "tool_calls": [[call.name, call.arguments] for call in calls],
                    "outcome": outcome,
                    "events": events,
                    "seconds": round(turn.seconds, 3),
                    "error": str(failure) if failure else None,
                }
            )
        if failure is not None:
            self.trace.fail("turn", failure)
            raise failure
        return turn

    async def close(self) -> None:
        try:
            if self._client is not None:
                await self._client.close()
                self._client = None
        finally:
            self._restore_process_state()

    def _restore_process_state(self) -> None:
        import victor.config.settings as settings_module

        if self._previous_cwd is not None:
            os.chdir(self._previous_cwd)
            self._previous_cwd = None
        if self._previous_paths is not None:
            settings_module._current_project_paths = self._previous_paths
            self._previous_paths = None


class ReferenceAgent(Agent):
    """Offline stand-in: a deterministic ``solver`` replaces the model."""

    def __init__(self, sandbox: Path, *, mode: str, tools: Iterable[str], solver: Solver) -> None:
        self.mode = mode
        self.enabled_tools = sorted(tools)
        self.label = f"reference mode={mode}"
        self.trace = Trace(self.label)
        self._sandbox = sandbox
        self._solver = solver
        self.turns: list[dict[str, Any]] = []

    async def turn(self, message: str) -> Turn:
        text, calls = self._solver(message, self._sandbox)
        self.trace.calls.append(Call("turn", 0.0))
        if self.record:
            self.turns.append(
                {
                    "message": message,
                    "text": text,
                    "tool_calls": [[call.name, call.arguments] for call in calls],
                    "outcome": "succeeded",
                    "events": 1 + len(calls),
                    "seconds": 0.0,
                }
            )
        return Turn(text, calls, "succeeded", 1 + len(calls), 0.0)


def workspace_hashes(
    root: Path, *, ignore: Iterable[str] = (".victor", "__pycache__")
) -> dict[str, str]:
    """Relative path -> content hash for every file under ``root``."""
    import hashlib

    skipped = set(ignore)
    hashes: dict[str, str] = {}
    for path in sorted(root.rglob("*")):
        relative = path.relative_to(root)
        if any(part in skipped for part in relative.parts) or not path.is_file():
            continue
        hashes[relative.as_posix()] = hashlib.sha256(path.read_bytes()).hexdigest()
    return hashes
