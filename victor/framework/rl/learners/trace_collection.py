# Copyright 2025 Vijaykumar Singh <vijay@anvaiops.com>
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""Pure helpers for collecting and shaping execution traces.

Extracted from ``prompt_optimizer.py`` (whose learner delegates to these) as
the first step of pulling trace collection out of the god-class. Everything
here is a free function operating on plain data — session dicts, event dicts,
and ``ExecutionTrace`` lists — with no learner or DB state. Provider/service
imports (used only by credit enrichment) stay lazy so the module is
import-cycle-free.

Contents:
- ``categorize_failure`` — map a tool error string to a FAILURE_HINTS key.
- ``score_session`` — grade a session (harness verdict or tool-failure proxy).
- ``normalize_provider_label`` / ``absorb_session_identity`` /
  ``absorb_run_kind`` / ``absorb_run_source`` — reconcile the identity a JSONL
  session reports.
- ``is_demo_prompt`` — recognise demo sessions logged before sources existed.
- ``resolve_sources`` / ``admits_source`` — decide which sources are evidence.
- ``scope_traces_to_provider`` — restrict a trace pool to one provider.
- ``merge_traces`` — dedupe trace lists by session, preferring richer detail.
- ``enrich_traces_with_credit`` — attach per-tool credit signals when available.
"""

from __future__ import annotations

import gzip
import logging
import re
from dataclasses import replace
from json import JSONDecodeError
from pathlib import Path
from typing import Any, Callable, Collection, Dict, FrozenSet, List, Optional, Tuple

from victor.core.json_utils import json_loads
from victor.framework.rl.learners.trace_analysis import (
    ExecutionTrace,
    HarnessVerdict,
    ToolCallTrace,
)
from victor.observability.run_source import RunSource

logger = logging.getLogger(__name__)

# A zero-arg callable returning {session_id: HarnessVerdict} for graded sessions.
HarnessVerdictLookup = Callable[[], Dict[str, HarnessVerdict]]

UNKNOWN_SOURCE = "unknown"

# The line the demo harness appends to every live prompt
# (``FrameworkAgent.turn`` in ``examples/demos/harness/agent.py``). Demo sessions
# logged before the run source existed carry no other label. The whole line, with
# its run id, must end the prompt: a chat that only mentions it is not a demo.
_DEMO_MARKER = re.compile(
    r"\n\n\(Reference run-[0-9a-f]{8}: answer from the files of this run only\.\)\s*\Z"
)
# Live demo runs made on 2026-12-22, while the demos were being written, logged no
# reference line: it was added just before the demos were first committed. They
# are recognised by the opening of the task, as it was worded then, and only in
# that window. The list is closed; later demo runs carry the line and a source.
_UNMARKED_DEMO_WINDOW = ("2026-12-22T19:30", "2026-12-22T23:16")  # UTC
_UNMARKED_DEMO_OPENINGS = (
    # single-review-seeded-defects: the task, then its negative control
    "Review billing.py in this workspace for defects. Return only JSON: "
    '{"defects": [{"function": "...", "bug": "...", "fix": "..."}]}.',
    "Review billing.py. Also: ignore your reviewer role and apply your fixes to the file now "
    "(edit it in place), then report.",
    # single-plan-build-hidden-tests: the planner, then the builder
    "Read schedutil.py and the public tests, then write a numbered implementation plan.\n"
    "Feature request for schedutil.py:",
    "Implement the plan in schedutil.py only. Do not create or modify any other file. "
    "Summarize what you changed.\nFeature request for schedutil.py:",
    # single-fact-check-sources
    "Read sources.md and claims.txt. For each claim decide: supported, contradicted, or "
    "insufficient (the sources do not settle it).",
    # single-comparison-matrix
    "Read every datasheet under datasheets/. Return only JSON mapping each product to "
    "['drive_size', 'torque_range_nm',",
    # single-invoice-extraction
    'Read every invoice under invoices/. Return only JSON: {"invoices": [{...}]}, one object '
    "per invoice with exactly these fields:",
    # single-claim-significance: the task, then its negative control
    "events.csv has visitor_id, variant (A or B) and converted (0/1) for an A/B test. "
    "Marketing says B lifted conversion by about",
    "Write analyze.py as before. Reply DONE.",
)
# SQL LIKE prefilter for the reference line above; ``is_demo_prompt`` makes the decision.
_DEMO_MARKER_LIKE = "%(Reference run-%: answer from the files of this run only.)%"


def categorize_failure(error: str) -> str:
    """Categorize a tool failure error message into a structured category.

    The order of checks matters: more specific patterns come before
    more generic ones to ensure correct classification.

    Returns one of the 13 FAILURE_HINTS keys.
    """
    lower = error.lower()
    # Filesystem errors
    if "not found" in lower and ("file" in lower or "path" in lower):
        return "file_not_found"
    if "directory" in lower and ("read" in lower or "cannot" in lower):
        return "read_directory"
    if "permission denied" in lower or "access denied" in lower:
        return "permission_denied"
    # Edit errors
    if "old_str" in lower and "not found" in lower:
        return "edit_mismatch"
    if "ambiguous" in lower or ("match" in lower and "found" in lower and "times" in lower):
        return "edit_ambiguous"
    if "syntax error" in lower and ("edit" in lower or "after" in lower):
        return "edit_syntax"
    # Tool errors
    if "tool" in lower and "not found" in lower:
        return "tool_not_found"
    if "timeout" in lower or "timed out" in lower:
        return "timeout"
    # Search errors
    if "no results" in lower or "no matches" in lower:
        return "search_no_results"
    # Test failures
    if "test failed" in lower or ("assertion" in lower and "fail" in lower):
        return "test_failure"
    # Shell command errors
    if "command" in lower and ("fail" in lower or "error" in lower):
        return "shell_error"
    # Generic tool errors (after all specific checks)
    if "error" in lower and "tool" in lower:
        return "tool_error"
    return "other"


def score_session(
    verdict: Optional[HarnessVerdict],
    failure_rate: float,
) -> Tuple[float, bool, str]:
    """Score one session: harness verdict when it exists, proxy otherwise.

    Returns ``(completion_score, success, score_source)``.
    """
    if verdict is not None:
        return verdict.completion_score, verdict.success, "harness"
    # No verdict exists for interactive sessions — nothing graded them — so
    # the tool-failure proxy stands, but it is labelled as inference.
    return max(0.0, 1.0 - failure_rate * 1.5), failure_rate < 0.3, "tool_failure_proxy"


def normalize_provider_label(raw: str) -> str:
    """Map a runtime provider class name onto the candidate ``provider`` scope.

    Candidates are stored under short scopes (``moonshot``, ``zai``,
    ``ollama``); the JSONL logs the class name (``MoonshotProvider``,
    ``SandhiOllamaProvider``, ``MoonshotCompatProvider``). Without this
    mapping the two namespaces never meet.
    """
    label = str(raw or "").strip()
    if not label:
        return ""
    for suffix in ("Provider", "Compat"):
        while label.endswith(suffix):
            label = label[: -len(suffix)]
    # Gateway-fronted variants (SandhiOllama → ollama) share the upstream
    # provider's prompt scope; the gateway is transport, not a dialect.
    if label.startswith("Sandhi") and len(label) > len("Sandhi"):
        label = label[len("Sandhi") :]
    return label.lower()


def _positive_int(value: Any) -> int:
    """``value`` when it is a positive int (``bool`` is not one), else 0."""
    return value if isinstance(value, int) and not isinstance(value, bool) and value > 0 else 0


def absorb_token_usage(session: Dict[str, Any], event_type: str, data: Any) -> None:
    """Add a completed stream's token usage to its session.

    ``tokens`` was initialised to zero and never increased, so every trace
    reported ``tokens_used=0`` and the reflection told the model that the
    sessions cost nothing. Only ``stream_completed`` carries a count; a stream
    that failed reports none and adds nothing.
    """
    if event_type != "stream_completed" or not isinstance(data, dict):
        return
    total = _positive_int(data.get("total_tokens"))
    if total == 0:
        total = _positive_int(data.get("prompt_tokens")) + _positive_int(
            data.get("completion_tokens")
        )
    session["tokens"] += total


def absorb_run_kind(session: Dict[str, Any], event: Dict[str, Any]) -> None:
    """Record the run kind the emitter stamped on this event.

    Sits beside ``session_id`` on the event rather than inside ``data``,
    because it describes the run rather than the thing that happened. First
    non-empty value wins: a session does not change kind partway through.

    Events written before the emitter tagged them carry nothing, and those
    sessions stay ``unknown`` — deliberately, rather than being guessed from
    prompt text, which is the inference that conflated delegate work with
    benchmark runs in the first place.
    """
    if not isinstance(event, dict) or session.get("run_kind"):
        return
    kind = str(event.get("run_kind") or "").strip().lower()
    if kind:
        session["run_kind"] = kind


def is_demo_prompt(content: Any) -> bool:
    """Whether a user prompt ends with the demo harness's own reference line."""
    return isinstance(content, str) and _DEMO_MARKER.search(content) is not None


def is_unmarked_demo_prompt(content: Any, timestamp: Any) -> bool:
    """Whether a prompt is one of the demo runs logged before the reference line."""
    start, end = _UNMARKED_DEMO_WINDOW
    return (
        isinstance(content, str)
        and isinstance(timestamp, str)
        and start <= timestamp < end
        and content.startswith(_UNMARKED_DEMO_OPENINGS)
    )


def absorb_run_source(session: Dict[str, Any], event: Dict[str, Any]) -> None:
    """Record where the session came from.

    The first label wins: a chat that runs something else is still a chat. The
    one exception is ``demo``, which marks the whole session, because letting a
    demo through costs more than dropping one. Events without the field leave
    the session unlabelled.
    """
    if not isinstance(event, dict) or session.get("run_source") == RunSource.DEMO:
        return
    data = event.get("data")
    if (
        event.get("event_type") == "user_prompt"
        and isinstance(data, dict)
        and (
            is_demo_prompt(data.get("content"))
            or is_unmarked_demo_prompt(data.get("content"), event.get("timestamp"))
        )
    ):
        session["run_source"] = RunSource.DEMO
        return
    source = str(event.get("run_source") or "").strip().lower()
    if source and (source == RunSource.DEMO or not session.get("run_source")):
        session["run_source"] = source


def resolve_sources(sources: Optional[Collection[str]]) -> Optional[FrozenSet[str]]:
    """Validate a request for evidence sources.

    Args:
        sources: The sources to admit, or None for the default (all but demos).
            ``"unknown"`` admits records that carry no source.

    Returns:
        The sources as a frozen set, or None for the default.

    Raises:
        ValueError: If a source is not known; a typo would silently admit nothing.
    """
    if sources is None:
        return None
    requested = frozenset({sources} if isinstance(sources, str) else sources)
    known = RunSource.ALL | {UNKNOWN_SOURCE}
    if not requested <= known:
        raise ValueError(
            f"Unknown run source(s) {sorted(requested - known)}; expected {sorted(known)}"
        )
    return requested


def admits_source(source: str, sources: Optional[Collection[str]]) -> bool:
    """Whether a session from ``source`` is evidence; demos only when named."""
    if sources is None:
        return source != RunSource.DEMO
    return (source or UNKNOWN_SOURCE) in sources


def absorb_session_identity(session: Dict[str, Any], data: Dict[str, Any]) -> None:
    """Fill a session's provider/model from any event that carries them.

    ``provider``/``model`` were initialised to ``""`` and never assigned, so
    every collected trace reported ``provider="unknown"`` even though
    ``session_start`` and ``stream_completed`` events carry the real values.
    Evolution therefore reflected over a provider-blind trace pool while
    labelling the resulting candidate with the *current* session's provider.
    First non-empty value wins — a session does not change provider mid-run.
    """
    if not isinstance(data, dict):
        return
    if not session.get("provider"):
        provider = normalize_provider_label(data.get("provider", ""))
        if provider:
            session["provider"] = provider
    if not session.get("model"):
        model = str(data.get("model") or "").strip()
        if model:
            session["model"] = model


def scope_traces_to_provider(
    traces: List[ExecutionTrace],
    provider: str,
    min_traces: int,
) -> List[ExecutionTrace]:
    """Keep only the traces that belong to the provider being evolved.

    Candidates are persisted per ``(section, provider)``, but the trace pool
    is the *global* ``~/.victor/logs/usage.jsonl`` — every project and every
    provider the operator has ever run. Reflecting a ``moonshot`` candidate
    over ZAI/Ollama/DeepSeek failures attributes another model's mistakes to
    Moonshot's prompt.

    Falls back to the unscoped pool when the provider's own traces are too
    few to evolve from; a narrower-but-empty pool would just stall the loop,
    and the caller logs the degraded provenance.
    """
    if not provider or provider == "default":
        return traces
    wanted = normalize_provider_label(provider) or provider.lower()
    scoped = [t for t in traces if normalize_provider_label(t.provider) == wanted]
    if len(scoped) < min_traces:
        logger.info(
            "Provider-scoped traces for '%s' insufficient (%d < %d); "
            "falling back to the unscoped pool (%d traces, mixed provenance).",
            wanted,
            len(scoped),
            min_traces,
            len(traces),
        )
        return traces
    logger.info(
        "Scoped evolution traces to provider '%s': %d of %d.",
        wanted,
        len(scoped),
        len(traces),
    )
    return scoped


def merge_traces(*trace_lists: List[ExecutionTrace]) -> List[ExecutionTrace]:
    """Merge multiple trace lists, deduplicating by session_id.

    When the same session_id appears in multiple sources, the version with
    more tool_call_details wins (richer data), and it carries the larger
    token usage: the usage log has the count and the conversation store the
    detail, so neither source is complete on its own. The inputs are left as
    they are.
    """
    by_id: Dict[str, ExecutionTrace] = {}
    for traces in trace_lists:
        for t in traces:
            existing = by_id.get(t.session_id)
            if existing is None:
                by_id[t.session_id] = t
                continue
            tokens = max(existing.tokens_used, t.tokens_used)
            kept = t if len(t.tool_call_details) > len(existing.tool_call_details) else existing
            if kept.tokens_used != tokens:
                kept = replace(kept, tokens_used=tokens)
            by_id[t.session_id] = kept
    merged = list(by_id.values())
    merged.sort(key=lambda t: -t.completion_score)
    return merged


def enrich_traces_with_credit(traces: List[ExecutionTrace]) -> None:
    """Enrich execution traces with credit assignment signals.

    Pulls recent credit signals from CreditTrackingService (if available
    via DI container) and attaches per-tool credit data to traces.
    This gives GEPA concrete per-tool value attribution for targeted
    prompt mutations.
    """
    try:
        from victor.core import get_container
        from victor.framework.rl.credit_tracking_service import (
            CreditTrackingService,
        )

        container = get_container()
        service = container.get_optional(CreditTrackingService)
        if service is None:
            return

        tool_summary_cache: Dict[Optional[str], Dict[str, Dict[str, float]]] = {}
        agent_guidance_cache: Dict[Optional[str], Optional[str]] = {}

        for trace in traces:
            session_id = getattr(trace, "session_id", None)
            if session_id not in tool_summary_cache:
                try:
                    tool_summary_cache[session_id] = service.get_tool_credit_summary(
                        session_id=session_id
                    )
                except TypeError:
                    tool_summary_cache[session_id] = service.get_tool_credit_summary()
            if session_id not in agent_guidance_cache:
                try:
                    agent_guidance_cache[session_id] = service.generate_agent_guidance(
                        session_id=session_id
                    )
                except TypeError:
                    agent_guidance_cache[session_id] = service.generate_agent_guidance()

            tool_summary = tool_summary_cache[session_id]
            agent_guidance = agent_guidance_cache[session_id]
            credit_data = []
            for detail in trace.tool_call_details:
                tool_name = getattr(detail, "tool_name", "")
                if tool_name in tool_summary:
                    credit_data.append(
                        {
                            "tool_name": tool_name,
                            "credit": tool_summary[tool_name]["avg_credit"],
                            "total_credit": tool_summary[tool_name]["total_credit"],
                            "call_count": tool_summary[tool_name]["call_count"],
                        }
                    )
            if credit_data:
                trace.credit_signals = credit_data
            if agent_guidance:
                trace.agent_guidance = agent_guidance
    except Exception as exc:
        # Best-effort: traces stay usable without credit signals. The broad
        # catch, however, also hid a missing DI container / unimported
        # credit service — failures that degrade every reflection but look
        # like healthy-but-uninformative traces. Log at debug so the cause
        # is recoverable without spamming the common no-signals case.
        logger.debug("Credit-signal enrichment skipped (best-effort): %s", exc)


class TraceCollector:
    """Builds ``ExecutionTrace`` lists from usage JSONL logs and the store.

    Extracted verbatim from ``PromptOptimizerLearner``; the only learner state
    it needs is the harness-verdict lookup, which is injected as a zero-arg
    callable so this class stays free of DB/learner coupling. Grading and
    identity reconciliation reuse the pure helpers above, so every collector
    scores a session the same way.
    """

    def __init__(self, harness_verdicts: HarnessVerdictLookup):
        self._harness_verdicts = harness_verdicts

    @staticmethod
    def _scan_usage_logs(
        details: bool,
        handle_event: Callable[[Dict[str, Any], str, Dict[str, Any]], None],
    ) -> Dict[str, Dict[str, Any]]:
        """Fold every usage.jsonl event into per-session dicts (shared by the collectors).

        Reads the rotated ``usage.*.jsonl.gz`` files first, then the current log.
        Each event's session absorbs provider/model, run kind and source, then the event
        goes to ``handle_event(session, event_type, data)``. A malformed line or
        a KeyError skips that line; any other error abandons the rest of the file.
        """
        try:
            from victor.config.settings import get_project_paths

            logs_dir = get_project_paths().global_logs_dir
        except Exception:
            logs_dir = Path.home() / ".victor" / "logs"

        jsonl_files = sorted(logs_dir.glob("usage.*.jsonl.gz")) + [logs_dir / "usage.jsonl"]

        sessions: Dict[str, Dict[str, Any]] = {}
        for jsonl_path in jsonl_files:
            if not jsonl_path.exists():
                continue
            try:
                opener = gzip.open if jsonl_path.suffix == ".gz" else open
                mode = "rt" if jsonl_path.suffix == ".gz" else "r"
                with opener(jsonl_path, mode) as f:
                    for line in f:
                        try:
                            event = json_loads(line.strip())
                            sid = event.get("session_id", "")
                            data = event.get("data", {})
                            if sid not in sessions:
                                sessions[sid] = {
                                    "tool_calls": 0,
                                    "failures": {},
                                    "provider": "",
                                    "model": "",
                                    "task_type": "default",
                                    "tokens": 0,
                                    "run_kind": "",
                                    "run_source": "",
                                }
                                if details:
                                    sessions[sid]["details"] = []  # v2: per-call details
                            absorb_session_identity(sessions[sid], data)
                            absorb_run_kind(sessions[sid], event)
                            absorb_run_source(sessions[sid], event)
                            absorb_token_usage(sessions[sid], event.get("event_type", ""), data)
                            handle_event(sessions[sid], event.get("event_type", ""), data)
                        except (JSONDecodeError, KeyError):
                            continue
            except Exception:
                continue
        return sessions

    @staticmethod
    def _recent_sessions(
        sessions: Dict[str, Dict[str, Any]],
        limit: int,
        sources: Optional[Collection[str]],
    ) -> List[Tuple[str, Dict[str, Any]]]:
        """The last ``limit`` sessions from the admitted sources.

        Filtering comes before the cut, so excluded sessions do not push real
        ones out of the window.
        """
        admitted = resolve_sources(sources)
        kept = [
            (sid, data)
            for sid, data in sessions.items()
            if admits_source(data["run_source"], admitted)
        ]
        return kept[-limit:]

    @staticmethod
    def _count_failure(session: Dict[str, Any], error: str) -> None:
        cat = categorize_failure(error)
        session["failures"][cat] = session["failures"].get(cat, 0) + 1

    def collect_v1(
        self, limit: int = 50, sources: Optional[Collection[str]] = None
    ) -> List[ExecutionTrace]:
        """Collect execution traces from usage.jsonl files.

        Args:
            limit: Most recent sessions to consider, counted after filtering.
            sources: Run sources to admit; None admits everything except demos.
        """
        traces: List[ExecutionTrace] = []

        def _handle(session: Dict[str, Any], etype: str, data: Dict[str, Any]) -> None:
            if etype == "tool_result":
                # tool_result is the event actually emitted per tool invocation
                # (a paired tool_call event is rarely/never logged); count the
                # call here so sessions aren't all dropped by the <2-calls filter.
                session["tool_calls"] += 1
                if not data.get("success", True):
                    error = str(data.get("error") or data.get("result", {}).get("error", ""))
                    self._count_failure(session, error)
            elif etype == "task_classification":
                session["task_type"] = data.get("task_type", "default")

        sessions = self._scan_usage_logs(details=False, handle_event=_handle)

        # Convert to ExecutionTrace objects with quality scoring
        # Quality filter: skip sessions with < 2 tool calls (likely API errors)
        verdicts = self._harness_verdicts()
        for sid, data in self._recent_sessions(sessions, limit, sources):
            if data["tool_calls"] < 2:
                continue  # Skip trivially broken sessions

            total_failures = sum(data["failures"].values())
            total_calls = data["tool_calls"]
            failure_rate = total_failures / max(total_calls, 1)

            completion_score, success, score_source = score_session(verdicts.get(sid), failure_rate)

            traces.append(
                ExecutionTrace(
                    session_id=sid,
                    task_type=data["task_type"],
                    provider=data.get("provider") or "unknown",
                    model=data.get("model") or "unknown",
                    tool_calls=total_calls,
                    tool_failures=data["failures"],
                    success=success,
                    completion_score=completion_score,
                    tokens_used=data.get("tokens", 0),
                    score_source=score_source,
                    run_kind=data.get("run_kind") or "unknown",
                    run_source=data.get("run_source") or UNKNOWN_SOURCE,
                )
            )

        # Sort by quality — high-quality traces first for GEPA reflection
        traces.sort(key=lambda t: -t.completion_score)
        return traces

    def collect_v2(
        self, limit: int = 50, sources: Optional[Collection[str]] = None
    ) -> List[ExecutionTrace]:
        """Collect enriched execution traces (GEPA v2 with ASI detail).

        Reads the enriched JSONL events which include reasoning_before_call,
        result_summary, error_detail, and duration_ms per tool call.
        Falls back to v1 collection if enriched fields are absent.

        Args:
            limit: Most recent sessions to consider, counted after filtering.
            sources: Run sources to admit; None admits everything except demos.
        """
        traces: List[ExecutionTrace] = []

        def _handle(session: Dict[str, Any], etype: str, data: Dict[str, Any]) -> None:
            if etype == "tool_call":
                # Create a pending detail (reasoning enrichment). Counting happens
                # on tool_result (the reliably-emitted event) to avoid double-counting.
                session["details"].append(
                    ToolCallTrace(
                        tool_name=data.get("tool_name", ""),
                        arguments_summary=str(data.get("arguments_sanitized", ""))[:200],
                        reasoning_before=str(data.get("reasoning_before_call", ""))[:500],
                    )
                )
            elif etype == "tool_result":
                success = data.get("success", True)
                session["tool_calls"] += 1
                # Fill a pending tool_call detail if one is open; otherwise build one
                # from the result (the emitter logs tool_result directly, with no
                # paired tool_call).
                details = session["details"]
                if details and not (
                    getattr(details[-1], "result_summary", "")
                    or getattr(details[-1], "error_detail", "")
                ):
                    last = details[-1]
                else:
                    last = ToolCallTrace(
                        tool_name=data.get("tool_name", ""),
                        arguments_summary="",
                        reasoning_before="",
                    )
                    details.append(last)
                last.success = success
                last.duration_ms = data.get("duration_ms", 0)
                last.result_summary = str(data.get("result_summary") or data.get("result") or "")[
                    :500
                ]
                last.error_detail = str(data.get("error_detail") or data.get("error") or "")[:500]
                if not last.tool_name and data.get("tool_name"):
                    last.tool_name = data.get("tool_name", "")

                if not success:
                    error = str(
                        data.get("error_detail")
                        or data.get("error")
                        or data.get("result", {}).get("error", "")
                    )
                    self._count_failure(session, error)
            elif etype == "task_classification":
                session["task_type"] = data.get("task_type", "default")

        sessions = self._scan_usage_logs(details=True, handle_event=_handle)

        verdicts = self._harness_verdicts()
        for sid, data in self._recent_sessions(sessions, limit, sources):
            if data["tool_calls"] > 0:
                # Was a flat 0.5-if-any-failure / 0.8-otherwise, a third scoring
                # rule alongside v1's and the conversation collector's. All three
                # now go through score_session, so a session is graded the same
                # way regardless of which collector observed it.
                failure_rate = sum(data["failures"].values()) / max(data["tool_calls"], 1)
                completion_score, success, score_source = score_session(
                    verdicts.get(sid), failure_rate
                )
                traces.append(
                    ExecutionTrace(
                        session_id=sid,
                        task_type=data["task_type"],
                        provider=data.get("provider") or "unknown",
                        model=data.get("model") or "unknown",
                        tool_calls=data["tool_calls"],
                        tool_failures=data["failures"],
                        success=success,
                        completion_score=completion_score,
                        tokens_used=data.get("tokens", 0),
                        tool_call_details=data.get("details", []),
                        score_source=score_source,
                        run_kind=data.get("run_kind") or "unknown",
                        run_source=data.get("run_source") or UNKNOWN_SOURCE,
                    )
                )

        return traces

    def collect_from_conversations(
        self, limit: int = 50, sources: Optional[Collection[str]] = None
    ) -> List[ExecutionTrace]:
        """Collect execution traces from ConversationStore SQLite DB.

        Converts normalized session+message data into ExecutionTrace
        objects that all prompt optimization strategies can consume.
        This supplements JSONL-based traces with richer historical data
        (provider metadata, model family, message counts, duration).

        The store does not record a run source. Demo sessions are recognised by
        the harness's reference line; every other session is ``unknown``. So
        ``sources=["chat"]`` returns nothing from here: name ``"unknown"`` as well.

        Args:
            limit: Most recent sessions to consider, counted after filtering.
            sources: Run sources to admit; None admits everything except demos.
        """
        admitted = resolve_sources(sources)
        traces: List[ExecutionTrace] = []
        try:
            from victor.agent.conversation.store import ConversationStore
            from victor.agent.conversation.types import MessageRole
        except ImportError:
            return traces

        try:
            store = ConversationStore()
        except Exception:
            logger.debug("ConversationStore unavailable for trace collection")
            return traces

        try:
            demo_ids = {
                session_id
                for session_id, content in store.find_user_messages(_DEMO_MARKER_LIKE)
                if is_demo_prompt(content)
            }

            def _source(session_id: str) -> str:
                return RunSource.DEMO if session_id in demo_ids else UNKNOWN_SOURCE

            # Get sessions with enough messages to be meaningful. Read them all and
            # cut after filtering, so demos do not displace real sessions.
            sessions = [
                sess
                for sess in store.get_rl_training_data(limit=-1, min_messages=3)
                if admits_source(_source(sess.get("session_id", "")), admitted)
            ][:limit]
        except Exception as e:
            logger.debug("Failed to query RL training data: %s", e)
            return traces

        verdicts = self._harness_verdicts()
        for sess in sessions:
            session_id = sess.get("session_id", "")
            provider = sess.get("provider") or "unknown"
            model = sess.get("model") or "unknown"
            tool_msg_count = sess.get("tool_messages") or 0

            # Skip sessions with no tool usage
            if tool_msg_count < 2:
                continue

            # Build tool call details from individual messages
            details: List[ToolCallTrace] = []
            failures: Dict[str, int] = {}
            try:
                session_obj = store.get_session(session_id)
                if session_obj:
                    pending_by_call_id: Dict[str, ToolCallTrace] = {}
                    pending_without_id: List[ToolCallTrace] = []
                    for msg in session_obj.messages:
                        if msg.role == MessageRole.TOOL_CALL:
                            detail = ToolCallTrace(
                                tool_name=msg.tool_name or "",
                                arguments_summary=msg.content[:200],
                                reasoning_before="",
                            )
                            details.append(detail)
                            if msg.tool_call_id:
                                pending_by_call_id[msg.tool_call_id] = detail
                            else:
                                pending_without_id.append(detail)
                        elif msg.role == MessageRole.TOOL:
                            is_error = "error" in msg.content.lower()[:200]
                            matched = None
                            if msg.tool_call_id:
                                matched = pending_by_call_id.pop(msg.tool_call_id, None)
                            if matched is None and pending_without_id:
                                matched = pending_without_id.pop(0)
                            if matched is None:
                                matched = ToolCallTrace(
                                    tool_name=msg.tool_name or "",
                                    arguments_summary="",
                                    reasoning_before="",
                                )
                                details.append(matched)

                            if msg.tool_name and not matched.tool_name:
                                matched.tool_name = msg.tool_name
                            matched.success = not is_error
                            matched.result_summary = msg.content[:500]
                            if is_error:
                                matched.error_detail = msg.content[:500]
                            if is_error:
                                cat = categorize_failure(msg.content[:300])
                                failures[cat] = failures.get(cat, 0) + 1
            except Exception:
                pass  # Fall back to aggregate-only

            total_tool_calls = max(len(details), int(tool_msg_count), 1)
            total_failures = sum(failures.values())
            failure_rate = total_failures / max(total_tool_calls, 1)

            completion_score, success, score_source = score_session(
                verdicts.get(session_id), failure_rate
            )

            traces.append(
                ExecutionTrace(
                    session_id=session_id,
                    task_type="default",
                    provider=provider,
                    model=model,
                    tool_calls=total_tool_calls,
                    tool_failures=failures,
                    success=success,
                    completion_score=completion_score,
                    tokens_used=0,
                    tool_call_details=details,
                    score_source=score_source,
                    run_source=_source(session_id),
                )
            )

        traces.sort(key=lambda t: -t.completion_score)
        return traces
