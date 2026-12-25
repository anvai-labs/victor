# Copyright 2026 Vijaykumar Singh <vijay@anvaiops.com>
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""A bound prompt candidate is what the model is sent, and all that differs.

These tests build real agents on a provider that records its requests, so they
check the bytes a model would get and not what some component meant to send.
"""

import asyncio
import json
import re
from hashlib import md5
from importlib.util import find_spec
from types import SimpleNamespace

import pytest

from victor.agent.optimization_injector import BASELINE_CANDIDATE_HASH
from victor.agent.prompt_candidate_binding import shipped_section_text
from victor.core.errors import ProviderError
from victor.core.provider_messages import CompletionResponse, StreamChunk
from victor.evaluation.agent_adapter import (
    AdapterConfig,
    PromptOptimizationBinding,
    VictorAgentAdapter,
)
from victor.evaluation.harness import (
    PairedContrast,
    PromptCandidateEvaluationSpec,
    gave_verdict,
    task_result_from_artifact,
)
from victor.evaluation.protocol import (
    BenchmarkTask,
    BenchmarkType,
    EvaluationConfig,
    TaskResult,
    TaskStatus,
)
from victor.evaluation.suite_verdict import SuiteVerdict, verdict_from_sync
from victor.framework.session_config import SessionConfig
from victor.providers.registry import ProviderRegistry
from victor.providers.zai_provider import ZAIProvider
from victor.ui.commands import benchmark

SECTIONS = ("ASI_TOOL_EFFECTIVENESS_GUIDANCE", "GROUNDING_RULES", "COMPLETION_GUIDANCE")
USAGE = {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}


@pytest.fixture
def requests(monkeypatch):
    """Every request made through the provider, as lists of (role, text)."""
    seen = []

    class RecordingProvider(ZAIProvider):
        async def chat(self, messages, **kwargs):
            seen.append([(m.role, m.content or "") for m in messages])
            return CompletionResponse(
                content="Done.", stop_reason="stop", usage=USAGE, model=kwargs.get("model")
            )

        async def stream(self, messages, **kwargs):
            seen.append([(m.role, m.content or "") for m in messages])
            yield StreamChunk(content="Done.")
            yield StreamChunk(content="", stop_reason="stop", is_final=True, usage=USAGE)

    monkeypatch.setenv("ZAI_API_KEY", "test-key")
    original = ProviderRegistry.get("zai")
    ProviderRegistry.register("zai", RecordingProvider)
    yield seen
    ProviderRegistry.register("zai", original)


@pytest.fixture(params=[False, True], ids=["optimization-off", "optimization-on"])
def optimization(request, monkeypatch):
    """Run with prompt optimization off and on."""
    set_optimization(monkeypatch, request.param)
    return request.param


def set_optimization(monkeypatch, enabled: bool) -> None:
    from victor.config.settings import get_settings

    monkeypatch.setattr(get_settings().prompt_optimization, "enabled", enabled)


def store(section: str, *, benchmark_passed: bool = False, **fields) -> str:
    """Store an invented candidate for a section and return its hash."""
    from victor.framework.rl.coordinator import get_rl_coordinator
    from victor.framework.rl.learners.candidate import PromptCandidate
    from victor.framework.rl.learners.candidate_repository import CandidateRepository

    coordinator = get_rl_coordinator()
    coordinator.get_learner("prompt_optimizer", on_demand=True)
    text = candidate_text(section)
    candidate = PromptCandidate(
        section_name=section,
        provider="zai",
        text=text,
        text_hash=md5(text.encode(), usedforsecurity=False).hexdigest()[:12],
        generation=1,
        parent_hash="",
        benchmark_passed=benchmark_passed,
        **fields,
    )
    CandidateRepository(coordinator.db).save(candidate)
    return candidate.text_hash


def edit_stored_text(candidate_hash: str) -> None:
    from victor.core.schema import Tables
    from victor.framework.rl.coordinator import get_rl_coordinator

    db = get_rl_coordinator().db
    db.execute(
        f"UPDATE {Tables.AGENT_PROMPT_CANDIDATE} SET text = 'edited' WHERE text_hash = ?",
        (candidate_hash,),
    )
    db.commit()


def candidate_text(section: str) -> str:
    """A candidate that extends the shipped text, as evolved ones usually do."""
    return f"INVENTED MARKER for {section}.\n{shipped_section_text(section)}"


def binding(section: str, candidate_hash: str) -> PromptOptimizationBinding:
    return PromptOptimizationBinding(section_name=section, prompt_candidate_hash=candidate_hash)


async def make_adapter(bound=None) -> VictorAgentAdapter:
    return await VictorAgentAdapter.create_from_session_config(
        SessionConfig.from_cli_flags(provider="zai", model="glm-5.3-flash", provider_timeout=60),
        vertical="coding",
        config=AdapterConfig(prompt_binding=bound),
        enable_observability=False,
    )


async def converse(adapter, requests) -> list:
    """One buffered and one streamed turn; returns the requests they made."""
    requests.clear()
    await adapter.orchestrator.chat("Say hi.")
    buffered = len(requests)
    async for _ in adapter.orchestrator.stream_chat("Say hi again."):
        pass
    assert buffered and len(requests) > buffered, "both paths must send a request"
    return list(requests)


def prompts(captured) -> list[str]:
    return ["\n".join(text for role, text in r if role in ("system", "user")) for r in captured]


def normalised(captured) -> str:
    """The requests without the random key each session declares."""
    return re.sub(r"[0-9a-f]{16}", "KEY", json.dumps(captured))


@pytest.mark.parametrize("section", SECTIONS)
async def test_the_candidate_is_sent_once_and_the_shipped_text_not_at_all(
    requests, optimization, section
):
    candidate_hash = store(section)
    adapter = await make_adapter(binding(section, candidate_hash))

    for prompt in prompts(await converse(adapter, requests)):
        assert prompt.count(candidate_text(section)) == 1
        assert shipped_section_text(section) not in prompt.replace(candidate_text(section), "")

    assert adapter.get_prompt_binding_report()["status"] == "served"
    assert [i["prompt_candidate_hash"] for i in adapter.get_served_prompt_identities()] == [
        candidate_hash
    ]


@pytest.mark.parametrize(
    "section, enabled, candidate_first",
    [
        ("ASI_TOOL_EFFECTIVENESS_GUIDANCE", False, True),
        ("ASI_TOOL_EFFECTIVENESS_GUIDANCE", True, False),
        ("GROUNDING_RULES", False, False),
        ("COMPLETION_GUIDANCE", True, True),
    ],
)
async def test_the_arms_differ_only_in_the_section(
    requests, monkeypatch, section, enabled, candidate_first
):
    set_optimization(monkeypatch, enabled)
    arms = [store(section), BASELINE_CANDIDATE_HASH]
    captured = {}
    for candidate_hash in arms if candidate_first else reversed(arms):
        adapter = await make_adapter(binding(section, candidate_hash))
        requests.clear()
        await adapter.orchestrator.chat("Say hi.")
        captured[candidate_hash] = normalised(list(requests))

    candidate, baseline = (captured[arm] for arm in arms)
    assert candidate != baseline
    marker = json.dumps(f"INVENTED MARKER for {section}.\n")[1:-1]
    assert candidate.replace(marker, "") == baseline
    if find_spec("victor_coding"):  # the core is also tested without the domain packages
        assert "expert software development assistant" in baseline, "the vertical's prompt is gone"


async def test_a_frozen_run_serves_no_candidate_and_refuses_a_binding(requests, monkeypatch):
    """``VICTOR_FROZEN_PROMPTS`` is the switch for shipped prompts only, bound or not."""
    monkeypatch.setenv("VICTOR_FROZEN_PROMPTS", "true")
    set_optimization(monkeypatch, True)
    hashes = {section: store(section, benchmark_passed=True) for section in SECTIONS}

    captured = await converse(await make_adapter(), requests)
    assert "INVENTED MARKER" not in json.dumps(captured)

    requests.clear()
    with pytest.raises(ValueError, match="frozen"):
        await make_adapter(binding("GROUNDING_RULES", hashes["GROUNDING_RULES"]))
    assert requests == []


async def test_with_optimization_off_nothing_is_learned_or_served_unasked(requests, monkeypatch):
    from victor.framework.rl.coordinator import get_rl_coordinator

    set_optimization(monkeypatch, False)
    for section in SECTIONS:
        store(section, benchmark_passed=True)
    adapter = await make_adapter()

    captured = await converse(adapter, requests)

    assert "INVENTED MARKER" not in json.dumps(captured)
    assert adapter.get_served_prompt_identities() == []
    assert adapter.get_prompt_binding_report() is None
    guidance = shipped_section_text(SECTIONS[0])
    streamed = captured[-1]
    assert sum(text.count(guidance) for _, text in streamed) == 2, "the shipped prompt changed"

    await make_adapter(binding(SECTIONS[1], store(SECTIONS[1])))
    assert get_rl_coordinator().get_learner("prompt_optimizer") is None


@pytest.mark.parametrize("approved", [False, True])
async def test_a_chat_is_sent_a_candidate_only_after_approval(requests, monkeypatch, approved):
    """Optimization on, and everything else in the candidate's favour."""
    from victor.config.settings import get_settings

    set_optimization(monkeypatch, True)
    monkeypatch.setattr(get_settings().prompt_optimization, "exploration_epsilon", 1.0)
    for number, section in enumerate(SECTIONS):
        store(
            section,
            benchmark_passed=approved,
            requires_benchmark=bool(number % 2),
            alpha=50.0,
            sample_count=40,
            is_active=True,
        )
    adapter = await make_adapter()

    captured = json.dumps(await converse(adapter, requests))

    named = {i["section_name"] for i in adapter.get_served_prompt_identities()}
    assert named == (set(SECTIONS) if approved else set())
    assert ("INVENTED MARKER" in captured) is approved


@pytest.mark.parametrize(
    "section, candidate_hash, message",
    [
        ("GROUNDING_RULES_EXTENDED", None, "not in the system prompt sent to zai"),
        ("GROUNDING_RULES", "0123456789ab", "0123456789ab"),
        ("NO_SUCH_SECTION", "0123456789ab", "Unknown prompt section"),
        ("GROUNDING_RULES", "edited", "was edited after it was stored"),
    ],
)
async def test_a_binding_that_cannot_be_served_fails_before_a_request(
    requests, optimization, section, candidate_hash, message
):
    if candidate_hash == "edited":
        candidate_hash = store(section)
        edit_stored_text(candidate_hash)
    bound = binding(section, candidate_hash or store(section))
    with pytest.raises(ValueError, match=message):
        await make_adapter(bound)
    assert requests == []


async def test_every_arm_is_checked_and_every_problem_named(requests, monkeypatch):
    set_optimization(monkeypatch, False)
    section = "GROUNDING_RULES"
    good = store(section)
    config = SessionConfig.from_cli_flags(provider="zai", model="glm-5.3-flash")
    arms = [binding(section, h) for h in (BASELINE_CANDIDATE_HASH, good, "bad000000001")]

    with pytest.raises(ValueError) as caught:
        await VictorAgentAdapter.verify_prompt_bindings(
            config, [*arms, binding(section, "bad000000002")], vertical="coding"
        )
    assert "bad000000001" in str(caught.value) and "bad000000002" in str(caught.value)
    assert good not in str(caught.value)

    await VictorAgentAdapter.verify_prompt_bindings(config, arms[:2], vertical="coding")
    assert requests == []


async def test_a_suite_with_a_bad_arm_stops_before_the_baseline(requests, monkeypatch):
    """The command checks all arms first, so a typo does not cost a baseline run."""

    async def run_arm(**kwargs):
        raise AssertionError("an arm was run")

    set_optimization(monkeypatch, False)
    monkeypatch.setattr(benchmark, "_run_benchmark_async", run_arm)

    with pytest.raises(ValueError, match="bad000000001"):
        await run_suite(0, [BASELINE_CANDIDATE_HASH, "bad000000001"])
    assert requests == []


@pytest.mark.parametrize(
    "down, error",
    [
        ("baseline", ProviderError("HTTP 503")),
        ("candidate", ConnectionError("refused")),
        (None, None),
    ],
    ids=["baseline", "candidate", "nothing down"],
)
async def test_an_outage_neither_approves_nor_withdraws(requests, monkeypatch, down, error):
    """The agent ends its turn normally after a provider error, so its tests just fail."""
    set_optimization(monkeypatch, False)
    candidate = store("GROUNDING_RULES")
    provider = ProviderRegistry.get("zai")
    answer = provider.chat

    async def chat(self, messages, **kwargs):
        bound = "INVENTED MARKER" in "".join(m.content or "" for m in messages)
        if down == ("candidate" if bound else "baseline"):
            raise error
        return await answer(self, messages, **kwargs)

    monkeypatch.setattr(provider, "chat", chat)
    failing = BASELINE_CANDIDATE_HASH if down == "baseline" else candidate
    suite = await run_suite(
        2 if down else 5,
        [BASELINE_CANDIDATE_HASH, candidate],
        task_timeout=600,  # a slow machine must not turn the outage into a timeout
        fails=failing,
    )
    baseline, variant = (run.result for run in suite.runs)

    if down is None:
        contrast = PairedContrast.from_results(baseline, variant)
        assert contrast.loses_to_baseline(), "the same failures count when the provider answers"
        return
    with pytest.raises(ValueError, match="ran 0 "):
        PairedContrast.from_results(baseline, variant)
    tasks = (baseline if down == "baseline" else variant).task_results
    assert all(task.metadata["failed_requests"] for task in tasks)
    saved = benchmark._serialize_prompt_candidate_suite("b", "s", suite)["runs"][
        down == "candidate"
    ]
    assert not any(gave_verdict(task_result_from_artifact(t)) for t in saved["task_results"])
    assert verdict_from_sync(suite, None, min_tasks=1)[0] is SuiteVerdict.RED_THROTTLED


@pytest.mark.parametrize("down", ["baseline", "candidate"])
def test_an_outage_part_of_the_way_decides_nothing(down):
    def arm(failed_from: int) -> SimpleNamespace:
        return SimpleNamespace(
            config=None,
            task_results=[
                TaskResult(
                    task_id=f"t{i}",
                    status=TaskStatus.PASSED if i < failed_from else TaskStatus.FAILED,
                    metadata={} if i < failed_from else {"failed_requests": 1},
                )
                for i in range(20)
            ],
        )

    arms = {"baseline": arm(20), "candidate": arm(20)} | {down: arm(12)}
    contrast = PairedContrast.from_results(arms["baseline"], arms["candidate"])
    assert (contrast.n_paired, contrast.omitted) == (12, 8)
    assert not contrast.beats_baseline() and not contrast.loses_to_baseline()


async def run_suite(
    n_tasks: int,
    hashes: list,
    *,
    task_timeout: int = 60,
    start_task: int = 0,
    fails: str = "",
):
    """Run ``benchmark run-prompt-suite``'s own code on tasks that pass, except in one arm."""

    class Runner:
        benchmark_type = BenchmarkType.HUMAN_EVAL

        async def load_tasks(self, _config):
            return [
                BenchmarkTask(
                    task_id=f"t{i}",
                    benchmark=self.benchmark_type,
                    description="d",
                    prompt="Say hi.",
                )
                for i in range(n_tasks)
            ]

        async def run_task(self, task, _output, config):
            failed = bool(fails) and config.prompt_candidate_hash == fails
            return TaskResult(
                task_id=task.task_id,
                status=TaskStatus.FAILED if failed else TaskStatus.PASSED,
                error_message="tests failed" if failed else None,
            )

    return await benchmark._run_prompt_candidate_suite_async(
        runner=Runner(),
        base_config=EvaluationConfig(
            benchmark=BenchmarkType.HUMAN_EVAL,
            model="glm-5.3-flash",
            provider="zai",
            timeout_per_task=task_timeout,
        ),
        candidate_specs=[PromptCandidateEvaluationSpec("GROUNDING_RULES", h) for h in hashes],
        profile="default",
        model="glm-5.3-flash",
        timeout=60,
        max_turns=1,
        resume=False,
        provider_override="zai",
        start_task=start_task,
    )


async def test_every_arm_runs_the_same_tasks_and_records_what_it_sent(requests, monkeypatch):
    """``--start-task`` used to be applied again for each arm."""
    set_optimization(monkeypatch, False)
    arms = [BASELINE_CANDIDATE_HASH, store("GROUNDING_RULES")]

    suite = await run_suite(5, arms, start_task=2)

    for run, candidate_hash in zip(suite.runs, arms):
        assert [t.task_id for t in run.result.task_results] == ["t2", "t3", "t4"]
        for task in run.result.task_results:
            report = task.metadata["prompt_binding"]
            assert (report["status"], report["prompt_candidate_hash"]) == ("served", candidate_hash)


@pytest.mark.parametrize("stuck_in", ["index", "agent start"])
async def test_a_task_that_timed_out_in_setup_does_not_inherit_a_record(
    requests, monkeypatch, stuck_in
):
    """One model timeout, then tasks that never get to send a request."""
    set_optimization(monkeypatch, False)
    candidate_hash = store("GROUNDING_RULES")
    warmed = []

    async def hang(*_args, **_kwargs):
        await asyncio.sleep(999)

    async def prewarm(_dir, _seen, timeout=0):
        warmed.append(1)
        if len(warmed) > 1 and stuck_in == "index":
            await hang()
        return SimpleNamespace(message="")

    async def chat(self, messages, **kwargs):
        requests.append(1)
        await hang()

    monkeypatch.setattr(benchmark, "_prewarm_code_intelligence_index", prewarm)
    monkeypatch.setattr(ProviderRegistry.get("zai"), "chat", chat)
    if stuck_in == "agent start":
        original = VictorAgentAdapter.execute_task

        async def execute(self, *args):
            if len(warmed) > 1:
                self.reset()
                await hang()
            return await original(self, *args)

        monkeypatch.setattr(VictorAgentAdapter, "execute_task", execute)

    suite = await run_suite(3, [candidate_hash], task_timeout=8)

    first, *others = suite.runs[0].result.task_results
    assert len(requests) == 1
    assert first.status is TaskStatus.TIMEOUT
    assert first.metadata["prompt_binding"]["status"] == "served"
    assert len(others) == 2
    for task in others:
        assert task.metadata.get("prompt_binding", {}).get("status") != "served"
