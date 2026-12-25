# Copyright 2026 Vijaykumar Singh <vijay@anvaiops.com>
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""Characterization tests for the extracted trace_collection helpers.

These pin the exact behaviour that moved out of PromptOptimizerLearner, and
assert the learner's delegating methods still produce identical results.
"""

import pytest

from victor.framework.rl.learners.prompt_optimizer import PromptOptimizerLearner
from victor.framework.rl.learners.trace_analysis import (
    ExecutionTrace,
    HarnessVerdict,
    ToolCallTrace,
)
from victor.framework.rl.learners.trace_collection import (
    absorb_run_kind,
    absorb_session_identity,
    absorb_token_usage,
    categorize_failure,
    merge_traces,
    normalize_provider_label,
    score_session,
    scope_traces_to_provider,
)


def _trace(session_id="s", provider="ollama", details=None, completion_score=0.5, tokens_used=0):
    return ExecutionTrace(
        session_id=session_id,
        task_type="action",
        provider=provider,
        model="m",
        tool_calls=len(details or []),
        tool_failures={},
        success=True,
        completion_score=completion_score,
        tokens_used=tokens_used,
        tool_call_details=details or [],
    )


class TestCategorizeFailure:
    @pytest.mark.parametrize(
        "error,expected",
        [
            ("File not found: /x", "file_not_found"),
            ("cannot read directory", "read_directory"),
            ("Permission denied", "permission_denied"),
            # No "file"/"path" here, so the earlier file_not_found check is
            # skipped and this correctly falls through to edit_mismatch.
            ("old_str not found", "edit_mismatch"),
            ("match found 3 times", "edit_ambiguous"),
            ("syntax error after edit", "edit_syntax"),
            ("tool not found", "tool_not_found"),
            ("request timed out", "timeout"),
            ("no matches for query", "search_no_results"),
            ("test failed: assertion", "test_failure"),
            ("command failed", "shell_error"),
            ("tool raised an error", "tool_error"),
            ("something weird", "other"),
        ],
    )
    def test_mapping(self, error, expected):
        assert categorize_failure(error) == expected
        # Delegation matches the free function.
        assert PromptOptimizerLearner._categorize_failure(error) == expected


class TestScoreSession:
    def test_harness_verdict_wins(self):
        v = HarnessVerdict(completion_score=0.42, success=True, task_id="t", benchmark="mbpp")
        assert score_session(v, failure_rate=0.9) == (0.42, True, "harness")

    def test_proxy_when_no_verdict(self):
        assert score_session(None, 0.0) == (1.0, True, "tool_failure_proxy")
        score, success, src = score_session(None, 0.5)
        assert src == "tool_failure_proxy" and success is False
        assert score == pytest.approx(0.25)


class TestProviderIdentity:
    @pytest.mark.parametrize(
        "raw,expected",
        [
            ("MoonshotProvider", "moonshot"),
            ("SandhiOllamaProvider", "ollama"),
            ("MoonshotCompatProvider", "moonshot"),
            ("", ""),
        ],
    )
    def test_normalize(self, raw, expected):
        assert normalize_provider_label(raw) == expected

    def test_absorb_identity_first_wins(self):
        session = {"provider": "", "model": ""}
        absorb_session_identity(session, {"provider": "MoonshotProvider", "model": "k2"})
        assert session == {"provider": "moonshot", "model": "k2"}
        # Second event does not override.
        absorb_session_identity(session, {"provider": "OllamaProvider", "model": "q"})
        assert session == {"provider": "moonshot", "model": "k2"}

    def test_absorb_run_kind_first_wins(self):
        session = {"run_kind": ""}
        absorb_run_kind(session, {"run_kind": "benchmark"})
        assert session["run_kind"] == "benchmark"
        absorb_run_kind(session, {"run_kind": "interactive"})
        assert session["run_kind"] == "benchmark"


class TestScopeAndMerge:
    def test_scope_falls_back_when_too_few(self):
        traces = [_trace(provider="ollama"), _trace(provider="moonshot")]
        # Only one moonshot trace, min 5 -> falls back to full pool.
        out = scope_traces_to_provider(traces, "moonshot", min_traces=5)
        assert out == traces

    def test_scope_restricts_when_enough(self):
        traces = [_trace(session_id=f"m{i}", provider="moonshot") for i in range(5)]
        traces += [_trace(session_id="o", provider="ollama")]
        out = scope_traces_to_provider(traces, "moonshot", min_traces=5)
        assert len(out) == 5
        assert all(t.provider == "moonshot" for t in out)

    def test_merge_prefers_richer_and_dedupes(self):
        thin = _trace(session_id="dup", details=[], completion_score=0.3)
        rich = _trace(
            session_id="dup",
            details=[ToolCallTrace(tool_name="read")],
            completion_score=0.9,
        )
        merged = merge_traces([thin], [rich])
        assert len(merged) == 1
        assert merged[0].tool_call_details  # the richer one won

    def test_merge_keeps_the_richer_trace_and_the_larger_token_usage(self):
        """The usage log has the count, the conversation store the detail: keep both."""
        counted = _trace(session_id="dup", tokens_used=41269)  # from the log: no details
        detailed = _trace(
            session_id="dup",
            tokens_used=0,  # from the conversation store: no count
            details=[ToolCallTrace(tool_name="read"), ToolCallTrace(tool_name="edit")],
        )

        merged = merge_traces([counted], [detailed])

        assert len(merged[0].tool_call_details) == 2
        assert merged[0].tokens_used == 41269

    def test_merge_takes_the_count_from_a_later_list_when_the_first_is_kept(self):
        detailed = _trace(
            session_id="dup", tokens_used=0, details=[ToolCallTrace(tool_name="read")]
        )
        counted = _trace(session_id="dup", tokens_used=900)

        merged = merge_traces([detailed], [counted])

        assert len(merged[0].tool_call_details) == 1
        assert merged[0].tokens_used == 900

    def test_merge_leaves_the_inputs_untouched(self):
        counted = _trace(session_id="dup", tokens_used=41269)
        detailed = _trace(
            session_id="dup", tokens_used=0, details=[ToolCallTrace(tool_name="read")]
        )

        merge_traces([counted], [detailed])

        assert counted.tokens_used == 41269 and not counted.tool_call_details
        assert detailed.tokens_used == 0 and len(detailed.tool_call_details) == 1

    def test_merge_takes_the_larger_count_not_the_sum_when_both_carry_one(self):
        detailed = _trace(
            session_id="dup",
            tokens_used=900,
            details=[ToolCallTrace(tool_name="read"), ToolCallTrace(tool_name="edit")],
        )
        counted = _trace(session_id="dup", tokens_used=41269)

        merged = merge_traces([counted], [detailed])

        assert merged[0].tokens_used == 41269  # the session's usage, not both sources added

    def test_merge_on_an_equal_detail_count_keeps_the_first_and_the_larger_count(self):
        first = _trace(session_id="dup", tokens_used=900, details=[ToolCallTrace(tool_name="read")])
        second = _trace(
            session_id="dup", tokens_used=41269, details=[ToolCallTrace(tool_name="edit")]
        )

        merged = merge_traces([first], [second])

        assert merged[0].tool_call_details == first.tool_call_details  # a tie keeps the first
        assert merged[0].tokens_used == 41269


class TestTokenUsage:
    """A session's token usage is the sum over its completed streams.

    ``tokens`` was initialised to zero and never increased, so every trace
    reported ``tokens_used=0`` and the reflection told the model that the
    sessions cost nothing.
    """

    @staticmethod
    def _session():
        return {"tokens": 0}

    def test_a_completed_stream_adds_its_tokens(self):
        session = self._session()

        absorb_token_usage(session, "stream_completed", {"total_tokens": 41269})

        assert session["tokens"] == 41269

    def test_streams_accumulate_across_turns(self):
        session = self._session()

        absorb_token_usage(session, "stream_completed", {"total_tokens": 1000})
        absorb_token_usage(session, "stream_completed", {"total_tokens": 250})

        assert session["tokens"] == 1250

    def test_falls_back_to_prompt_plus_completion(self):
        session = self._session()

        absorb_token_usage(
            session, "stream_completed", {"prompt_tokens": 17920, "completion_tokens": 23349}
        )

        assert session["tokens"] == 41269

    def test_other_events_and_tokenless_streams_add_nothing(self):
        session = self._session()

        absorb_token_usage(session, "tool_result", {"tokens": 50, "total_tokens": 50})
        absorb_token_usage(session, "stream_completed", {"total_tokens": 0, "total_chunks": 0})
        absorb_token_usage(session, "stream_completed", {})
        absorb_token_usage(session, "stream_completed", "not a dict")

        assert session["tokens"] == 0

    def test_a_negative_text_or_boolean_count_is_ignored(self):
        session = self._session()

        absorb_token_usage(session, "stream_completed", {"total_tokens": -5})
        absorb_token_usage(session, "stream_completed", {"total_tokens": "41269"})
        absorb_token_usage(session, "stream_completed", {"total_tokens": True})

        assert session["tokens"] == 0

    def test_an_invalid_total_falls_back_to_its_parts(self):
        session = self._session()

        absorb_token_usage(
            session,
            "stream_completed",
            {"total_tokens": -1, "prompt_tokens": 10, "completion_tokens": 5},
        )

        assert session["tokens"] == 15

    def test_the_heuristic_summary_averages_the_traces_tokens(self):
        """A characterization of the consumer, not evidence of the fix."""
        from victor.framework.rl.gepa_strategy_adapter import GEPAServiceStrategy

        profile = GEPAServiceStrategy._build_heuristic_summary(
            [_trace(tokens_used=41269), _trace(session_id="s2", tokens_used=8731)]
        )

        assert "Avg tokens: 25000" in profile


class TestTraceCollector:
    """Characterize the collectors end-to-end against a temp usage.jsonl."""

    def _write_log(self, tmp_path, monkeypatch, events):
        import json as _json
        import types

        logs_dir = tmp_path / "logs"
        logs_dir.mkdir()
        with open(logs_dir / "usage.jsonl", "w") as f:
            for ev in events:
                f.write(_json.dumps(ev) + "\n")

        # get_project_paths() is imported lazily inside the collectors, so patch
        # it at the source module.
        import victor.config.settings as settings

        monkeypatch.setattr(
            settings,
            "get_project_paths",
            lambda: types.SimpleNamespace(global_logs_dir=logs_dir),
        )

    def test_collect_v1_parses_identity_calls_and_failures(self, tmp_path, monkeypatch):
        from victor.framework.rl.learners.trace_collection import TraceCollector

        events = [
            {
                "session_id": "s1",
                "event_type": "session_start",
                "data": {"provider": "MoonshotProvider", "model": "k2"},
            },
            {"session_id": "s1", "event_type": "tool_result", "data": {"success": True}},
            {
                "session_id": "s1",
                "event_type": "tool_result",
                "data": {"success": False, "error": "old_str not found"},
            },
        ]
        self._write_log(tmp_path, monkeypatch, events)

        collector = TraceCollector(harness_verdicts=lambda: {})
        traces = collector.collect_v1(limit=50)

        assert len(traces) == 1
        t = traces[0]
        assert t.session_id == "s1"
        assert t.provider == "moonshot"  # normalized from MoonshotProvider
        assert t.model == "k2"
        assert t.tool_calls == 2
        assert t.tool_failures == {"edit_mismatch": 1}
        assert t.score_source == "tool_failure_proxy"

    def test_collect_v1_skips_sessions_with_under_two_calls(self, tmp_path, monkeypatch):
        from victor.framework.rl.learners.trace_collection import TraceCollector

        events = [
            {"session_id": "s1", "event_type": "tool_result", "data": {"success": True}},
        ]
        self._write_log(tmp_path, monkeypatch, events)
        collector = TraceCollector(harness_verdicts=lambda: {})
        assert collector.collect_v1(limit=50) == []

    def test_collect_reports_the_sessions_token_usage(self, tmp_path, monkeypatch):
        """Two turns, one of which failed and used nothing: only the real turn counts."""
        from victor.framework.rl.learners.trace_collection import TraceCollector

        events = [
            {
                "session_id": "s1",
                "event_type": "session_start",
                "data": {"provider": "zai", "model": "glm-5.3"},
            },
            {"session_id": "s1", "event_type": "tool_result", "data": {"success": True}},
            {
                "session_id": "s1",
                "event_type": "stream_completed",
                "data": {"total_tokens": 41269, "prompt_tokens": 17920, "completion_tokens": 23349},
            },
            {"session_id": "s1", "event_type": "tool_result", "data": {"success": True}},
            {
                "session_id": "s1",
                "event_type": "stream_completed",
                "data": {"total_tokens": 0, "total_chunks": 0},
            },
        ]
        self._write_log(tmp_path, monkeypatch, events)
        collector = TraceCollector(harness_verdicts=lambda: {})

        assert [t.tokens_used for t in collector.collect_v1(limit=50)] == [41269]
        assert [t.tokens_used for t in collector.collect_v2(limit=50)] == [41269]

    def test_the_merged_pool_keeps_a_sessions_token_usage(self):
        """``evolve()`` reflects on the merged pool, where the same session has two traces."""
        import sqlite3
        from unittest.mock import patch

        from victor.framework.rl.learners.prompt_optimizer import PromptOptimizerLearner

        learner = PromptOptimizerLearner(name="t", db_connection=sqlite3.connect(":memory:"))
        counted = _trace(session_id="dup", provider="zai", tokens_used=41269)
        detailed = _trace(
            session_id="dup",
            provider="zai",
            tokens_used=0,
            details=[ToolCallTrace(tool_name="read"), ToolCallTrace(tool_name="edit")],
        )

        with (
            patch.object(learner, "_collect_traces", return_value=[counted]),
            patch.object(learner, "_collect_traces_from_conversations", return_value=[detailed]),
        ):
            traces = learner._collect_learning_traces(limit=50)

        assert [(t.tokens_used, len(t.tool_call_details)) for t in traces] == [(41269, 2)]

    def test_collect_v2_captures_asi_detail(self, tmp_path, monkeypatch):
        from victor.framework.rl.learners.trace_collection import TraceCollector

        events = [
            {
                "session_id": "s2",
                "event_type": "session_start",
                "data": {"provider": "OllamaProvider", "model": "q"},
            },
            {
                "session_id": "s2",
                "event_type": "tool_call",
                "data": {"tool_name": "edit", "reasoning_before_call": "fix the bug"},
            },
            {
                "session_id": "s2",
                "event_type": "tool_result",
                "data": {
                    "tool_name": "edit",
                    "success": False,
                    "error_detail": "old_str not found",
                },
            },
        ]
        self._write_log(tmp_path, monkeypatch, events)

        collector = TraceCollector(harness_verdicts=lambda: {})
        traces = collector.collect_v2(limit=50)

        assert len(traces) == 1
        t = traces[0]
        assert t.provider == "ollama"
        assert t.tool_call_details and t.tool_call_details[0].tool_name == "edit"
        assert t.tool_call_details[0].reasoning_before == "fix the bug"
        assert t.tool_failures == {"edit_mismatch": 1}

    def test_harness_verdict_lookup_is_used(self, tmp_path, monkeypatch):
        from victor.framework.rl.learners.trace_analysis import HarnessVerdict
        from victor.framework.rl.learners.trace_collection import TraceCollector

        events = [
            {"session_id": "graded", "event_type": "tool_result", "data": {"success": True}},
            {"session_id": "graded", "event_type": "tool_result", "data": {"success": True}},
        ]
        self._write_log(tmp_path, monkeypatch, events)

        verdict = HarnessVerdict(completion_score=0.33, success=False, task_id="x", benchmark="b")
        collector = TraceCollector(harness_verdicts=lambda: {"graded": verdict})
        traces = collector.collect_v1(limit=50)

        assert len(traces) == 1
        assert traces[0].completion_score == 0.33
        assert traces[0].success is False
        assert traces[0].score_source == "harness"


class TestUsageLogScanning:
    """Pins how both collectors read the logs (shared scanner)."""

    @staticmethod
    def _logs(tmp_path, monkeypatch, rotated=(), current=(), raw_current=None):
        import gzip
        import json as _json
        import types

        import victor.config.settings as settings

        logs_dir = tmp_path / "logs"
        logs_dir.mkdir()
        for i, events in enumerate(rotated):
            with gzip.open(logs_dir / f"usage.{i}.jsonl.gz", "wt") as f:
                f.writelines(_json.dumps(ev) + "\n" for ev in events)
        with open(logs_dir / "usage.jsonl", "w") as f:
            f.writelines(_json.dumps(ev) + "\n" for ev in current)
            if raw_current:
                f.write(raw_current)
        monkeypatch.setattr(
            settings, "get_project_paths", lambda: types.SimpleNamespace(global_logs_dir=logs_dir)
        )

    @staticmethod
    def _calls(sid, n, provider=None):
        events = []
        if provider:
            events.append(
                {"session_id": sid, "event_type": "session_start", "data": {"provider": provider}}
            )
        events += [{"session_id": sid, "event_type": "tool_result", "data": {"success": True}}] * n
        return events

    @pytest.mark.parametrize("collect", ["collect_v1", "collect_v2"])
    def test_rotated_gz_logs_are_read_before_the_current_log(self, tmp_path, monkeypatch, collect):
        from victor.framework.rl.learners.trace_collection import TraceCollector

        # identity is first-wins: the rotated (older) log must be read first
        self._logs(
            tmp_path,
            monkeypatch,
            rotated=[self._calls("s1", 2, provider="MoonshotProvider")],
            current=self._calls("s1", 1, provider="ZAIProvider"),
        )
        (trace,) = getattr(TraceCollector(harness_verdicts=lambda: {}), collect)(limit=50)
        assert trace.provider == "moonshot"
        assert trace.tool_calls == 3  # counted across both files

    @pytest.mark.parametrize("collect", ["collect_v1", "collect_v2"])
    def test_malformed_lines_are_skipped(self, tmp_path, monkeypatch, collect):
        from victor.framework.rl.learners.trace_collection import TraceCollector

        self._logs(
            tmp_path,
            monkeypatch,
            current=self._calls("s1", 2),
            raw_current="{not json\n" + __import__("json").dumps(self._calls("s1", 1)[0]) + "\n",
        )
        (trace,) = getattr(TraceCollector(harness_verdicts=lambda: {}), collect)(limit=50)
        assert trace.tool_calls == 3  # the line after the malformed one still counts

    @pytest.mark.parametrize("collect", ["collect_v1", "collect_v2"])
    def test_limit_keeps_the_most_recent_sessions(self, tmp_path, monkeypatch, collect):
        from victor.framework.rl.learners.trace_collection import TraceCollector

        self._logs(
            tmp_path,
            monkeypatch,
            current=self._calls("old", 2) + self._calls("mid", 2) + self._calls("new", 2),
        )
        traces = getattr(TraceCollector(harness_verdicts=lambda: {}), collect)(limit=2)
        assert [t.session_id for t in traces] == ["mid", "new"]

    @pytest.mark.parametrize("collect", ["collect_v1", "collect_v2"])
    def test_missing_logs_dir_yields_nothing(self, tmp_path, monkeypatch, collect):
        import types

        import victor.config.settings as settings
        from victor.framework.rl.learners.trace_collection import TraceCollector

        monkeypatch.setattr(
            settings,
            "get_project_paths",
            lambda: types.SimpleNamespace(global_logs_dir=tmp_path / "absent"),
        )
        assert getattr(TraceCollector(harness_verdicts=lambda: {}), collect)(limit=50) == []
