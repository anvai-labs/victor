# Copyright 2026 Vijaykumar Singh <vijay@anvaiops.com>
# SPDX-License-Identifier: Apache-2.0
"""Run source: where a session came from, kept apart from how it ran."""

import asyncio
import json
from types import SimpleNamespace

import pytest

from victor.observability.analytics.enhanced_logger import EnhancedUsageLogger
from victor.observability.run_kind import RunKind, run_kind_scope
from victor.observability.run_source import (
    RUN_SOURCE_ENV,
    RunSource,
    current_run_source,
    run_source_scope,
    tagged_source,
)


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    monkeypatch.delenv(RUN_SOURCE_ENV, raising=False)


class TestScope:
    def test_defaults_to_chat(self):
        assert current_run_source() == RunSource.CHAT

    def test_env_seeds_a_subprocess(self, monkeypatch):
        monkeypatch.setenv(RUN_SOURCE_ENV, "  DEMO ")
        assert current_run_source() == RunSource.DEMO

    def test_unknown_env_value_is_ignored(self, monkeypatch):
        monkeypatch.setenv(RUN_SOURCE_ENV, "nonsense")
        assert current_run_source() == RunSource.CHAT

    def test_unknown_source_is_rejected(self):
        with pytest.raises(ValueError, match="Unknown run source"):
            with run_source_scope("interactive"):
                pass

    def test_the_outer_source_survives_nested_work(self):
        with run_source_scope(RunSource.DEMO):
            with run_source_scope(RunSource.WORKFLOW) as effective:
                assert effective == current_run_source() == RunSource.DEMO
            with run_source_scope(RunSource.CHAT):
                assert current_run_source() == RunSource.DEMO
        assert current_run_source() == RunSource.CHAT

    def test_the_environment_counts_as_an_outer_source(self, monkeypatch):
        monkeypatch.setenv(RUN_SOURCE_ENV, "demo")
        with run_source_scope(RunSource.WORKFLOW):
            assert current_run_source() == RunSource.DEMO

    def test_chat_does_not_hide_a_specific_source(self):
        with run_source_scope(RunSource.CHAT), run_source_scope(RunSource.DEMO):
            assert current_run_source() == RunSource.DEMO

    def test_scope_ends_when_the_body_raises(self):
        with pytest.raises(RuntimeError), run_source_scope(RunSource.DEMO):
            raise RuntimeError
        assert current_run_source() == RunSource.CHAT

    async def test_concurrent_tasks_keep_their_own_source(self):
        @tagged_source(RunSource.DEMO)
        async def demo():
            await asyncio.sleep(0)
            return current_run_source()

        async def chat():
            await asyncio.sleep(0)
            return current_run_source()

        assert await asyncio.gather(demo(), chat()) == [RunSource.DEMO, RunSource.CHAT]


class TestEmission:
    @pytest.mark.parametrize("buffered", [False, True])
    def test_a_delegate_inside_a_demo_records_both_facts(self, tmp_path, buffered):
        log = tmp_path / "usage.jsonl"
        logger = EnhancedUsageLogger(log_file=log, enabled=True, buffered=buffered)
        logger.log_event("user_prompt", {"content": "before"})
        with run_source_scope(RunSource.DEMO), run_kind_scope(RunKind.DELEGATE):
            logger.log_event("tool_result", {"success": True})
        logger.close()  # a buffered event keeps the source it was logged under

        events = [json.loads(line) for line in log.read_text().splitlines()]
        assert [(e["run_kind"], e["run_source"]) for e in events] == [
            (RunKind.INTERACTIVE, RunSource.CHAT),
            (RunKind.DELEGATE, RunSource.DEMO),
        ]
        assert "run_source" not in events[0]["data"]


class TestEntryPoints:
    async def test_a_benchmark_run_sets_its_source(self, monkeypatch):
        from victor.evaluation.harness import EvaluationHarness

        harness = EvaluationHarness.__new__(EvaluationHarness)
        monkeypatch.setattr(harness, "get_runner", lambda benchmark: object(), raising=False)

        async def _run(*args):
            return current_run_source()

        monkeypatch.setattr(harness, "_run_evaluation", _run)
        assert (
            await harness.run_evaluation(SimpleNamespace(benchmark="x"), None)
            == RunSource.BENCHMARK
        )

    @pytest.mark.parametrize("command", ["_run_benchmark_async", "_run_real_benchmark_async"])
    async def test_the_benchmark_command_sets_it_before_building_an_agent(
        self, monkeypatch, command
    ):
        """``session_start`` is logged while the agent is built, and the first label wins."""
        from victor.ui.commands import benchmark

        class _Stop(Exception):
            pass

        async def _build(*args, **kwargs):
            assert current_run_source() == RunSource.BENCHMARK
            raise _Stop

        monkeypatch.setattr(benchmark, "_ensure_canonical_services", _build)
        options = {
            "runner": SimpleNamespace(load_tasks=_build, benchmark_type="x"),
            "config": None,
            "resume": False,
        }
        if command == "_run_benchmark_async":
            options |= {"profile": "p", "model": None, "timeout": 1}
        else:
            options |= {"profile": "p", "output_dir": None}
        with pytest.raises(_Stop):
            await getattr(benchmark, command)(**options)
        assert current_run_source() == RunSource.CHAT

    async def test_a_workflow_run_does_not_relabel_its_session(self, monkeypatch):
        from victor.workflows.unified_executor import StateGraphExecutor

        seen = []

        def _compile(*args, **kwargs):
            seen.append(current_run_source())
            raise RuntimeError("stop here")

        executor = StateGraphExecutor()
        monkeypatch.setattr(executor, "_compile_workflow", _compile)
        await executor.execute(SimpleNamespace(name="w"))
        with run_source_scope(RunSource.DEMO):
            await executor.execute(SimpleNamespace(name="w"))
        assert seen == [RunSource.CHAT, RunSource.DEMO]
