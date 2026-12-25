"""Coding-plan dispatch through the real formation registry, with only child I/O local."""

import asyncio
from types import SimpleNamespace

import pytest

from victor.agent.planning.readable_schema import ReadableTaskPlan, TaskComplexity
from victor.agent.planning.team_execution import PlanningTeamExecutionAdapter
from victor.agent.services.planning_runtime import PlanningRuntimeService
from victor.teams import UnifiedTeamCoordinator


def plan_for(formation="parallel", **overrides):
    pipeline = formation == "pipeline"
    step = {
        "id": "work",
        "type": "feature" if pipeline else "research",
        "exec": "team",
        "formation": formation,
        "desc": "Investigate src/parser.py",
        "tool_calls": 9,
        "tools": ["read", "edit"] if pipeline else ["read", "grep"],
        **overrides,
    }
    return ReadableTaskPlan(
        name="fixture", complexity=TaskComplexity.SIMPLE, desc="Local", steps=[step]
    )


class Workers:
    def __init__(self, *, fail=None, reviewer="PASS\nsrc/parser.py:20 handles EOF"):
        self.calls = []
        self.fail = fail
        self.reviewer = reviewer
        self.both = asyncio.Event()

    async def spawn(self, **request):
        self.calls.append(request)
        role = request["role"].value
        if len(self.calls) == 2:
            self.both.set()
        if role == "researcher":
            await asyncio.wait_for(self.both.wait(), 2)
        output = self.reviewer if role == "reviewer" else "src/parser.py:20 implementation evidence"
        return SimpleNamespace(
            success=self.fail != role,
            summary=output,
            details={},
            error="failed" if self.fail == role else None,
            tool_calls_used=1,
            duration_seconds=0.01,
        )


def adapter_for(workers, tools=("read", "edit", "write", "shell")):
    return PlanningTeamExecutionAdapter(
        SimpleNamespace(active_session_id="parent", get_enabled_tools=lambda: tools),
        sub_agent_orchestrator=workers,
        coordinator_factory=lambda _: UnifiedTeamCoordinator(lightweight_mode=True),
    )


async def dispatch(adapter, plan):
    execution = plan.to_execution_plan()
    assert adapter.should_use_team(plan, execution_plan=execution)
    return await adapter.execute_step(plan=plan, execution_plan=execution, step=execution.steps[0])


async def test_parallel_exploration_uses_two_isolated_readers_and_one_budget():
    workers = Workers()
    result = await dispatch(adapter_for(workers), plan_for())
    assert result.success, result.error
    assert result.metadata["formation"] == "parallel"
    assert {c["role"].value for c in workers.calls} == {"researcher", "reviewer"}
    assert len(workers.calls) == len({c["child_session_id"] for c in workers.calls}) == 2
    assert {c["parent_session_id"] for c in workers.calls} == {"parent"}
    assert {c["plan_step_id"] for c in workers.calls} == {"work"}
    assert all(c["allowed_tools"] == ["read"] for c in workers.calls)
    assert sorted(c["tool_budget"] for c in workers.calls) == [4, 5]
    assert len({c["task"] for c in workers.calls}) == 2
    assert all("implementation evidence" not in c["task"] for c in workers.calls)
    assert result.tool_calls_used == 2


async def test_partial_parallel_output_is_not_a_completed_plan_step():
    result = await dispatch(adapter_for(Workers(fail="reviewer")), plan_for())
    assert not result.success and not result.output
    assert len(result.metadata["member_results"]) == 2


@pytest.mark.parametrize("formation", ["parallel", "pipeline"])
async def test_tool_digest_cannot_replace_a_member_report(formation):
    workers = Workers()
    spawn = workers.spawn

    async def without_report(**request):
        result = await spawn(**request)
        if request["role"].value != "reviewer":
            result.summary = ""
            result.tool_calls_used = 3
            result.details = {"tool_evidence": {"summary": "read: example"}}
        return result

    workers.spawn = without_report
    result = await dispatch(adapter_for(workers), plan_for(formation))
    assert not result.success and not result.output
    if formation == "pipeline":
        assert len(workers.calls) == 1


async def test_pipeline_passes_work_to_a_read_only_reviewer():
    workers = Workers()
    result = await dispatch(adapter_for(workers), plan_for("pipeline"))
    assert result.success, result.error
    assert result.metadata["formation"] == "pipeline"
    first, last = workers.calls
    assert [first["role"].value, last["role"].value] == ["executor", "reviewer"]
    assert first["allowed_tools"] == ["read", "edit"] and last["allowed_tools"] == ["read"]
    assert "implementation evidence" in last["task"]
    assert first["retry_chat"] is False
    assert result.output == workers.reviewer
    assert first["tool_budget"] + last["tool_budget"] == 9


@pytest.mark.parametrize(
    "fail,reviewer,count",
    [
        ("executor", "PASS\nevidence", 1),
        ("reviewer", "PASS\nevidence", 2),
        (None, "FAIL\nbroken", 2),
        (None, "", 2),
    ],
)
async def test_pipeline_stops_without_replaying_implementation(fail, reviewer, count):
    workers = Workers(fail=fail, reviewer=reviewer)
    result = await dispatch(adapter_for(workers), plan_for("pipeline"))
    assert not result.success and not result.output
    assert len(workers.calls) == count


@pytest.mark.parametrize(
    "formation,overrides",
    [
        ("typo", {}),
        ("debate", {}),
        ("parallel", {"tools": ["write"]}),
        ("parallel", {"tool_calls": 1}),
        ("parallel", {"members": [{"provider": "untrusted"}]}),
        ("parallel", {"exec": "tool"}),
        ("pipeline", {"type": "research"}),
        ("pipeline", {"type": "typo"}),
        ("pipeline", {"tool_calls": True}),
        ("pipeline", {"team_formation": "parallel"}),
        ("pipeline", {"tools": ["shell"]}),
    ],
)
async def test_invalid_team_declarations_fail_before_dispatch(formation, overrides):
    workers = Workers()
    with pytest.raises(ValueError):
        await dispatch(adapter_for(workers), plan_for(formation, **overrides))
    assert not workers.calls


@pytest.mark.parametrize(
    "calls,report", [(0, "PASS\nclaimed"), (3, "PASS"), (1, "PASS\nFAIL\nbroken")]
)
async def test_pipeline_requires_reviewer_work_and_unambiguous_delivery(calls, report):
    workers = Workers(reviewer=report)
    spawn = workers.spawn

    async def review(**request):
        result = await spawn(**request)
        if request["role"].value == "reviewer":
            result.tool_calls_used = calls
            result.details = {"tool_evidence": {"summary": "read: example"}}
        return result

    workers.spawn = review
    result = await dispatch(adapter_for(workers), plan_for("pipeline"))
    assert not result.success and not result.output


def test_team_step_without_formation_keeps_hierarchy_for_simple_plan():
    plan = plan_for()
    del plan.steps[0]["formation"]
    adapter = adapter_for(Workers())
    execution = plan.to_execution_plan()
    assert adapter.should_use_team(plan, execution_plan=execution)
    assert execution.steps[0].execution == "team"
    assert "formation" not in execution.steps[0].context


async def test_invalid_generated_formation_returns_failed_plan_without_dispatch():
    result = await PlanningRuntimeService(SimpleNamespace())._execute_plan(
        plan_for("private-invalid-value"), user_approved=True
    )
    assert result.success is False and result.steps_completed == 0
    assert result.total_tool_calls == 0 and not result.step_results
    assert result.error_message == "Invalid structured plan; no steps executed."


async def test_missing_write_access_does_not_start_pipeline():
    workers = Workers()
    result = await dispatch(adapter_for(workers, ["read"]), plan_for("pipeline"))
    assert not result.success and not workers.calls


async def test_runtime_honors_one_agent_limit_without_losing_readers(monkeypatch):
    active = peak = 0
    roles = []

    async def spawn(**request):
        nonlocal active, peak
        roles.append(request["role"].value)
        active += 1
        peak = max(active, peak)
        await asyncio.sleep(0)
        active -= 1
        return SimpleNamespace(
            success=True,
            summary="Verified src/parser.py:20 and src/main.py:15 for EOF.",
            details={},
            error=None,
            tool_calls_used=1,
            duration_seconds=0.01,
        )

    monkeypatch.setenv("VICTOR_PLAN_MAX_CONCURRENT_AGENTS", "1")
    monkeypatch.setattr(
        "victor.agent.planning.team_execution.SubAgentOrchestrator",
        lambda parent: SimpleNamespace(spawn=spawn),
    )
    parent = SimpleNamespace(active_session_id="root", get_enabled_tools=lambda: {"read"})
    result = await PlanningRuntimeService(parent)._execute_plan(plan_for(), user_approved=True)
    assert result.success, result.error_message
    assert sorted(roles) == ["researcher", "reviewer"]
    assert peak == 1


async def test_pipeline_refusal_blocks_dependents_and_never_retries(monkeypatch):
    workers = Workers(reviewer="FAIL\nmissing test")
    monkeypatch.setattr(
        "victor.agent.planning.team_execution.SubAgentOrchestrator", lambda parent: workers
    )
    parent = SimpleNamespace(active_session_id="root", get_enabled_tools=lambda: {"read", "edit"})
    plan = plan_for("pipeline", produces="review_targets")
    plan.steps.append({"id": "next", "type": "review", "desc": "review targets", "deps": ["work"]})
    outcome = await PlanningRuntimeService(parent)._execute_plan(plan, user_approved=True)
    assert not outcome.success
    assert [c["role"].value for c in workers.calls] == ["executor", "reviewer"]
    assert outcome.metadata["plan_execution_state"]["blocked_step_ids"] == ["next"]


async def test_mutated_plan_cannot_create_a_zero_budget_team():
    workers = Workers()
    adapter = adapter_for(workers)
    plan = plan_for("pipeline")
    execution = plan.to_execution_plan()
    execution.steps[0].estimated_tool_calls = 0
    result = await adapter.execute_step(
        plan=plan, execution_plan=execution, step=execution.steps[0]
    )
    assert not result.success and not workers.calls


async def test_pipeline_waits_for_real_local_change_and_does_not_overlap_siblings(
    monkeypatch, tmp_path
):
    target = tmp_path / "report.txt"
    events = []

    async def spawn(**request):
        role = request["role"].value
        events.append(role)
        if role == "executor":
            assert "edit" in request["allowed_tools"]
            await asyncio.sleep(0)
            target.write_text("verified")
        elif role == "reviewer":
            assert request["allowed_tools"] == ["read"]
            assert target.read_text() == "verified"
        return SimpleNamespace(
            success=True,
            summary="PASS\nVerified report.txt:1 and src/parser.py:10 for EOF.",
            details={},
            error=None,
            tool_calls_used=1,
            duration_seconds=0.01,
        )

    monkeypatch.setattr(
        "victor.agent.planning.team_execution.SubAgentOrchestrator",
        lambda parent: SimpleNamespace(spawn=spawn),
    )
    parent = SimpleNamespace(active_session_id="root", get_enabled_tools=lambda: {"read", "edit"})
    plan = plan_for("pipeline")
    plan.steps.append(
        {"id": "other", "type": "research", "desc": "Check sources", "tools": ["read"]}
    )
    result = await PlanningRuntimeService(parent)._execute_plan(plan, user_approved=True)
    assert result.success, result.error_message
    assert events == ["executor", "reviewer", "researcher"]


async def test_cancelling_parallel_plan_drains_both_members(monkeypatch):
    started, cleaned = set(), set()
    both = asyncio.Event()

    async def spawn(**request):
        member_id = request["member_id"]
        started.add(member_id)
        if len(started) == 2:
            both.set()
        try:
            await asyncio.Event().wait()
        finally:
            await asyncio.sleep(0)
            cleaned.add(member_id)

    monkeypatch.setenv("VICTOR_PLAN_MAX_CONCURRENT_AGENTS", "2")
    monkeypatch.setattr(
        "victor.agent.planning.team_execution.SubAgentOrchestrator",
        lambda parent: SimpleNamespace(spawn=spawn),
    )
    parent = SimpleNamespace(active_session_id="root", get_enabled_tools=lambda: {"read"})
    task = asyncio.create_task(PlanningRuntimeService(parent)._execute_plan(plan_for()))
    await asyncio.wait_for(both.wait(), 5)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert cleaned == started


def test_data_flow_optimization_preserves_declared_team_prerequisites():
    plan = plan_for("pipeline", deps=["checks"], inputs=["sources"], produces="changes")
    plan.steps[:0] = [
        {"id": "files", "type": "research", "desc": "Find files", "produces": "sources"},
        {
            "id": "checks",
            "type": "research",
            "desc": "Check scope",
            "produces": "scope",
            "deps": ["files"],
        },
    ]
    plan.steps.append(
        {
            "id": "publish",
            "type": "feature",
            "desc": "Publish",
            "deps": ["work"],
            "inputs": ["sources"],
        }
    )
    steps = {s.id: s for s in plan.to_execution_plan().steps}
    assert "checks" in steps["work"].depends_on
    assert "work" in steps["publish"].depends_on


def test_evidence_repair_must_not_replay_pipeline():
    step = plan_for("pipeline", produces="review_targets").to_execution_plan().steps[0]
    failure = SimpleNamespace(success=False, metadata={"empty_required_produces": True})
    assert not PlanningRuntimeService._should_retry_after_evidence_failure(step, failure)


async def test_default_team_step_runs_declared_manager_then_worker_on_real_coordinator():
    """Characterizes the hierarchical default; must hold across coordinator entry points."""
    workers = Workers()
    plan = plan_for()
    del plan.steps[0]["formation"]

    result = await dispatch(adapter_for(workers), plan)

    assert result.success, result.error
    assert [call["member_id"] for call in workers.calls][:2] == [
        "plan_manager",
        "step_work_researcher",
    ]
    assert {call["role"].value for call in workers.calls} == {"planner", "researcher"}
    assert set(result.metadata["member_results"]) == {"plan_manager", "step_work_researcher"}
    assert result.metadata["execution_mode"] == "team_node"
    assert result.metadata["formation"] == "hierarchical"


async def test_whole_plan_hierarchical_team_keeps_every_step_worker():
    """TeamConfig validation must accept the planner's multi-worker roster unchanged."""
    from victor.teams.types import TeamConfig, TeamFormation

    plan = ReadableTaskPlan(
        name="fixture",
        complexity=TaskComplexity.COMPLEX,
        desc="Local",
        steps=[
            {"id": str(i), "type": kind, "desc": f"Work {i}", "tools": ["read"]}
            for i, kind in enumerate(["research", "feature", "test", "review"], 1)
        ],
    )
    adapter = adapter_for(Workers())
    members = adapter._build_members(plan.to_execution_plan(), "team")
    config = TeamConfig(
        name="team",
        goal="goal",
        formation=TeamFormation.HIERARCHICAL,
        members=[participant.member for participant in members.values()],
    )
    assert config.get_supervisor().id == "plan_manager"
    assert len(config.get_specialists()) == 4


@pytest.mark.parametrize("formation", [None, "parallel", "pipeline"])
async def test_plan_team_limits_admit_every_run_and_cap_each_member(formation):
    """Explicit planner limits are enforced now; they must not refuse planned work."""
    workers = Workers()
    plan = plan_for(formation or "parallel")
    if formation is None:
        del plan.steps[0]["formation"]

    result = await dispatch(adapter_for(workers), plan)

    assert result.success, result.error
    assert all(call["tool_budget"] >= 1 for call in workers.calls)
    assert sum(call["tool_budget"] for call in workers.calls) <= (
        9 + 10 if formation is None else 9
    )


NEEDS_WORK = '{"verdict":"needs_work","feedback":"No test covers EOF."}'
ACCEPTED = '{"verdict":"satisfied","feedback":"EOF handled; test added."}'


def reflection_plan(**overrides):
    step = {
        "exec": "team",
        "type": "feature",
        "tools": ["read", "edit"],
        "tool_calls": 12,
        "exit": ["Parser accepts EOF", "A regression test covers EOF"],
        **overrides,
    }
    return plan_for("reflection", **step)


class Reflectors:
    """Executor changes code; reviewer returns queued JSON verdicts."""

    def __init__(self, verdicts):
        self.calls, self.verdicts = [], list(verdicts)

    async def spawn(self, **request):
        self.calls.append(request)
        role = request["role"].value
        if role == "reviewer":
            # An exhausted queue keeps asking for work rather than crashing the member.
            output = self.verdicts.pop(0) if self.verdicts else NEEDS_WORK
        else:
            output = f"Changed src/parser.py (attempt {len(self.calls) // 2 + 1})"
        return SimpleNamespace(
            success=True,
            summary=output,
            details={},
            error=None,
            tool_calls_used=1,
            duration_seconds=0.01,
        )


async def test_reflection_refines_until_criteria_are_accepted():
    workers = Reflectors([NEEDS_WORK, ACCEPTED])
    result = await dispatch(adapter_for(workers), reflection_plan(rounds=2))

    assert result.success, result.error
    roles = [call["role"].value for call in workers.calls]
    assert roles == ["executor", "reviewer", "executor", "reviewer"]
    executor, reviewer = workers.calls[0], workers.calls[1]
    assert executor["retry_chat"] is False
    assert set(reviewer["allowed_tools"]) == {"read"}
    assert "edit" in executor["allowed_tools"]
    assert "A regression test covers EOF" in executor["task"]
    assert "A regression test covers EOF" in reviewer["task"]
    assert "No test covers EOF" in workers.calls[2]["task"]
    assert sum(call["tool_budget"] for call in workers.calls) <= 12
    assert result.output.startswith("Changed src/parser.py")


@pytest.mark.parametrize(
    "verdicts,calls,reason",
    [
        ([NEEDS_WORK, NEEDS_WORK], 4, "rounds exhausted without acceptance"),
        (["Looks good to me. VERDICT: SATISFIED"], 2, "prose instead of the JSON verdict"),
    ],
)
async def test_reflection_without_accepted_criteria_fails_closed(verdicts, calls, reason):
    workers = Reflectors(verdicts)
    result = await dispatch(adapter_for(workers), reflection_plan(rounds=2))
    assert not result.success and not result.output, reason
    assert len(workers.calls) == calls, reason


@pytest.mark.parametrize(
    "overrides",
    [
        {"exit": []},
        {"rounds": 0},
        {"rounds": 4},
        {"rounds": True},
        {"type": "research"},
        {"tools": ["read"]},
        {"tool_calls": 5, "rounds": 3},
        {"exit": [{"criterion": "EOF"}]},
        {"exit": "Parser accepts EOF"},
    ],
)
async def test_invalid_reflection_declarations_fail_before_dispatch(overrides):
    workers = Reflectors([ACCEPTED])
    with pytest.raises(ValueError):
        await dispatch(adapter_for(workers), reflection_plan(**overrides))
    assert not workers.calls


async def test_unaccepted_reflection_blocks_dependents_and_is_not_replayed(monkeypatch):
    workers = Reflectors([NEEDS_WORK, NEEDS_WORK])
    monkeypatch.setattr(
        "victor.agent.planning.team_execution.SubAgentOrchestrator", lambda parent: workers
    )
    parent = SimpleNamespace(active_session_id="root", get_enabled_tools=lambda: {"read", "edit"})
    plan = reflection_plan(rounds=2, produces="patch")
    plan.steps.append({"id": "next", "type": "review", "desc": "review patch", "deps": ["work"]})

    outcome = await PlanningRuntimeService(parent)._execute_plan(plan, user_approved=True)

    assert not outcome.success
    roles = [call["role"].value for call in workers.calls]
    assert roles == ["executor", "reviewer", "executor", "reviewer"]
    assert outcome.metadata["plan_execution_state"]["blocked_step_ids"] == ["next"]
    assert outcome.step_results["work"].metadata["reflection_rounds_used"] == 2


async def test_round_count_is_ignored_outside_reflection_steps():
    """A tampered context cannot divide a pipeline budget into rounds."""
    workers = Workers()
    plan = plan_for("pipeline")
    execution = plan.to_execution_plan()
    execution.steps[0].context["reflection_rounds"] = 3
    adapter = adapter_for(workers)
    result = await adapter.execute_step(
        plan=plan, execution_plan=execution, step=execution.steps[0]
    )
    assert result.success, result.error
    assert sum(call["tool_budget"] for call in workers.calls) == 9


@pytest.mark.parametrize("role,calls", [("reviewer", 0), ("executor", 0), ("reviewer", 99)])
async def test_reflection_requires_each_run_to_use_tools_within_its_budget(role, calls):
    """An uninspected verdict or unworked candidate cannot complete the step."""
    workers = Reflectors([ACCEPTED])
    spawn = workers.spawn

    async def reported(**request):
        result = await spawn(**request)
        if request["role"].value == role:
            result.tool_calls_used = calls
        return result

    workers.spawn = reported
    result = await dispatch(adapter_for(workers), reflection_plan(rounds=2))
    assert not result.success and not result.output
    expected = ["executor"] if role == "executor" else ["executor", "reviewer"]
    assert [call["role"].value for call in workers.calls] == expected
