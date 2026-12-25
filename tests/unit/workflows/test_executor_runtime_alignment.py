from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest

# Import subagents module to ensure it's loaded before monkeypatching
from victor.agent.subagents import orchestrator as subagents_orchestrator_module  # noqa: F401

from victor.core.container import ServiceContainer
from victor.workflows.definition import (
    AgentNode,
    ComputeNode,
    ConditionNode,
    ParallelNode,
    TeamStepWorkflow,
    TransformNode,
)
from victor.workflows.executors.agent import AgentNodeExecutor
from victor.workflows.executors.compute import ComputeNodeExecutor
from victor.workflows.executors.condition import ConditionNodeExecutor
from victor.workflows.executors.factory import NodeExecutorFactory
from victor.workflows.executors.parallel import ParallelNodeExecutor
from victor.workflows.executors.transform import TransformNodeExecutor
from victor.workflows.executors.registry import (
    clear_registered_workflow_node_executors,
    register_workflow_node_executor,
)
from victor.workflows.runtime_types import GraphNodeResult


@pytest.mark.asyncio
async def test_transform_executor_records_runtime_graph_node_result() -> None:
    executor = TransformNodeExecutor(context=None)
    node = TransformNode(
        id="double",
        name="Double",
        transform=lambda state: {"value": state["value"] * 2},
    )

    result = await executor.execute(node, {"value": 4})

    assert result["value"] == 8
    node_result = result["_node_results"]["double"]
    assert isinstance(node_result, GraphNodeResult)
    assert node_result.success is True
    assert node_result.output == {"value": 8}


@pytest.mark.asyncio
async def test_compute_executor_uses_input_mapping_and_output_key() -> None:
    executor = ComputeNodeExecutor(context=None)
    node = ComputeNode(
        id="compute",
        name="Compute",
        input_mapping={"symbol": "$ctx.value"},
        output_key="computed",
    )

    result = await executor.execute(node, {"value": "AAPL"})

    assert result["computed"] == {
        "status": "no_tools_executed",
        "params": {"symbol": "AAPL"},
    }
    node_result = result["_node_results"]["compute"]
    assert isinstance(node_result, GraphNodeResult)
    assert node_result.success is True
    assert node_result.output == result["computed"]


@pytest.mark.asyncio
async def test_condition_executor_records_evaluated_branch() -> None:
    executor = ConditionNodeExecutor(context=None)
    node = ConditionNode(
        id="decide",
        name="Decide",
        condition=lambda state: "yes",
        branches={"yes": "done"},
    )

    result = await executor.execute(node, {})

    node_result = result["_node_results"]["decide"]
    assert isinstance(node_result, GraphNodeResult)
    assert node_result.success is True
    assert node_result.output == {"branch": "yes", "next_node": "done"}


@pytest.mark.asyncio
async def test_parallel_executor_records_failure_with_runtime_graph_node_result() -> None:
    executor = ParallelNodeExecutor(context=None)
    node = ParallelNode(
        id="parallel",
        name="Parallel",
        parallel_nodes=["a", "b"],
        join_strategy="all",
    )

    result = await executor.execute(
        node,
        {
            "_parallel_results": {
                "a": {"success": True},
                "b": {"success": False},
            }
        },
    )

    assert result["_error"] == "Not all parallel nodes succeeded"
    node_result = result["_node_results"]["parallel"]
    assert isinstance(node_result, GraphNodeResult)
    assert node_result.success is False
    assert node_result.output == {
        "parallel_nodes": ["a", "b"],
        "join_strategy": "all",
        "results_count": 2,
    }


@pytest.mark.asyncio
async def test_agent_executor_uses_output_key_and_runtime_graph_node_result() -> None:
    from unittest.mock import patch

    executor = AgentNodeExecutor(context=None)
    fake_result = SimpleNamespace(summary="done", success=True, tool_calls_used=2, error=None)

    # Create a mock orchestrator to be returned by _get_orchestrator
    mock_orchestrator = SimpleNamespace()

    # Patch SubAgentOrchestrator at the source module
    # The execute() method imports it from victor.agent.subagents.orchestrator
    class MockSubAgentOrchestrator:
        def __init__(self, orchestrator):
            self.orchestrator = orchestrator
            # Add _context attribute needed for provider-aware context sizing (added April 2026)
            self._context = None

        async def spawn(self, **kwargs):
            return fake_result

    # Use patch context manager for cleaner setup/teardown
    with patch(
        "victor.agent.subagents.orchestrator.SubAgentOrchestrator",
        MockSubAgentOrchestrator,
    ):
        # Also patch _get_orchestrator to return the mock orchestrator
        with patch.object(executor, "_get_orchestrator", return_value=mock_orchestrator):
            node = AgentNode(
                id="analyze",
                name="Analyze",
                role="researcher",
                goal="Review {{task}}",
                input_mapping={"task": "task"},
                output_key="agent_output",
            )

            result = await executor.execute(node, {"task": "repo"})

            assert result["agent_output"] == fake_result.summary
            node_result = result["_node_results"]["analyze"]
            assert isinstance(node_result, GraphNodeResult)
            assert node_result.success is True
            assert node_result.output == fake_result.summary
            assert node_result.tool_calls_used == 2


async def test_agent_constructor_failure_restores_parent_write_policy():
    from unittest.mock import patch
    from victor.tools.write_path_policy import get_active_write_policy
    from victor.workflows.definition import ComputeOnlyConstraints

    executor = AgentNodeExecutor(context=None)
    node = AgentNode(
        id="review",
        name="Review",
        role="researcher",
        goal="Inspect",
    )
    node.constraints = ComputeOnlyConstraints()
    before = get_active_write_policy()
    with (
        patch.object(executor, "_get_orchestrator", return_value=SimpleNamespace()),
        patch(
            "victor.agent.subagents.orchestrator.SubAgentOrchestrator",
            side_effect=RuntimeError("setup"),
        ),
    ):
        result = await executor.execute(node, {})
    assert result["_error"] == "setup"
    assert get_active_write_policy() is before


@pytest.mark.asyncio
async def test_agent_executor_fails_without_orchestrator() -> None:
    executor = AgentNodeExecutor(context=None)
    node = AgentNode(
        id="analyze",
        name="Analyze",
        role="researcher",
        goal="Review {{task}}",
        input_mapping={"task": "task"},
    )

    result = await executor.execute(node, {"task": "repo"})

    assert "No orchestrator available" in result["_error"]
    node_result = result["_node_results"]["analyze"]
    assert isinstance(node_result, GraphNodeResult)
    assert node_result.success is False
    assert node_result.error == result["_error"]


async def test_failed_team_cannot_reuse_stale_success(monkeypatch) -> None:
    from types import SimpleNamespace
    from victor.workflows.executors.team import TeamStepExecutor

    monkeypatch.setattr("victor.teams.create_coordinator", lambda **_: SimpleNamespace())
    node = TeamStepWorkflow(id="t", name="T", goal="test", members=[{"role": "tester"}])
    result = await TeamStepExecutor().execute(node, {"team_result": {"success": True}})
    assert not result["_node_results"]["t"].success
    assert not result["team_result"]["success"]


async def test_router_dispatches_only_selected_workflow_member(monkeypatch) -> None:
    from types import SimpleNamespace

    from victor.core.shared_types import SubAgentRole
    from victor.workflows.executors.team import TeamStepExecutor

    calls = []

    class LocalWorkers:
        def __init__(self, parent):
            pass

        async def spawn(self, **kwargs):
            calls.append((kwargs["member_id"], kwargs["role"], kwargs["allowed_tools"]))
            return SimpleNamespace(success=True, summary="done")

    monkeypatch.setattr("victor.agent.subagents.orchestrator.SubAgentOrchestrator", LocalWorkers)
    node = TeamStepWorkflow(
        id="route",
        name="Route",
        goal="verify behavior",
        team_formation="dynamic_router",
        shared_context={"router_routes": {"verify": "check"}},
        members=[
            {"id": "change", "role": "executor"},
            {"id": "check", "role": "tester", "allowed_tools": []},
        ],
    )
    executor = TeamStepExecutor(SimpleNamespace(orchestrator=object()))
    result = await executor.execute(node, {})
    assert calls == [("check", SubAgentRole.TESTER, [])]
    assert result["team_result"]["success"]
    assert result["team_result"]["formation"] == "dynamic_router"


async def test_team_executor_preserves_runtime_semantics(monkeypatch) -> None:
    from victor.core.shared_types import SubAgentRole
    from victor.framework.workflows.nodes import TeamStep
    from victor.teams.types import TeamFormation
    from victor.workflows.executors.team import TeamStepExecutor

    dispatched = []

    async def capture(step, orchestrator, state):
        dispatched.append(step)
        return {"team_result": {"success": True}}

    monkeypatch.setattr(TeamStep, "execute_async", capture)
    node = TeamStepWorkflow(
        id="t",
        name="T",
        goal="test",
        members=[
            {
                "role": "TESTER",
                "allowed_tools": [],
                "formation_role": "critic",
                "reports_to": "lead",
            }
        ],
    )
    executor = TeamStepExecutor()
    for formation in TeamFormation:
        node.team_formation = formation.value.upper()
        await executor.execute(node, {})
        step = dispatched.pop()
        assert step.team_formation is formation
        (member,) = step.members
        assert member.role is SubAgentRole.TESTER
        assert member.allowed_tools == []
        assert member.formation_role == "critic"
        assert member.reports_to == "lead"

    for formation_name, fields in [
        ("typo", {}),
        ("parallel", {"role": "typo"}),
        ("parallel", {"provider": "fixture"}),
        ("parallel", {"model": "fixture"}),
        ("parallel", {"alowed_tools": []}),
        ("parallel", {"allowed_tools": "read"}),
        ("parallel", {"allowed_tools": [None]}),
        ("parallel", {"is_manager": "false"}),
        ("parallel", {"can_delegate": "false"}),
    ]:
        node.team_formation = formation_name
        node.members = [fields]
        result = await executor.execute(node, {})
        assert not result["_node_results"]["t"].success
        assert not dispatched


@pytest.mark.asyncio
async def test_team_executor_records_runtime_graph_node_result(monkeypatch) -> None:
    from victor.workflows.executors.team import TeamStepExecutor

    class FakeTeamNode:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

        async def execute_async(self, orchestrator, state):
            assert orchestrator is None
            return {
                **state,
                "team_result": {
                    "success": True,
                    "final_output": "ship-it",
                    "member_count": 1,
                },
            }

    monkeypatch.setattr("victor.framework.workflows.nodes.TeamStep", FakeTeamNode)

    executor = TeamStepExecutor(context=None)
    node = TeamStepWorkflow(
        id="team",
        name="Team",
        goal="Review $ctx.subject",
        members=[{"id": "lead", "role": "researcher", "goal": "Inspect"}],
        output_key="team_result",
    )

    result = await executor.execute(node, {"subject": "repo"})

    assert result["team_result"]["final_output"] == "ship-it"
    node_result = result["_node_results"]["team"]
    assert isinstance(node_result, GraphNodeResult)
    assert node_result.success is True
    assert node_result.output == result["team_result"]


@pytest.mark.asyncio
async def test_hitl_executor_records_response_and_rejection() -> None:
    from victor.workflows.executors.hitl import HITLNodeExecutor
    from victor.workflows.hitl import HITLFallback, HITLNode, HITLNodeType

    executor = HITLNodeExecutor(context=None)
    node = HITLNode(
        id="approve",
        name="Approve",
        hitl_type=HITLNodeType.APPROVAL,
        prompt="Approve deploy?",
        context_keys=["proposal"],
        fallback=HITLFallback.ABORT,
    )

    result = await executor.execute(
        node,
        {
            "proposal": "release",
            "_hitl_pending": True,
            "_hitl_response": {
                "approved": False,
                "reason": "needs changes",
                "status": "rejected",
            },
        },
    )

    assert result["_hitl_pending"] is False
    assert result["_error"] == "HITL node 'approve' rejected: needs changes"
    node_result = result["_node_results"]["approve"]
    assert isinstance(node_result, GraphNodeResult)
    assert node_result.success is False
    assert node_result.output["response"]["status"] == "rejected"


def test_executor_package_exports_team_step_aliases() -> None:
    with pytest.warns(DeprecationWarning, match="TeamNodeExecutor"):
        from victor.workflows.executors import TeamNodeExecutor

    from victor.workflows.executors import TeamStepExecutor

    assert TeamStepExecutor is TeamNodeExecutor


def test_workflows_package_exports_team_step_workflow_aliases() -> None:
    with pytest.warns(DeprecationWarning, match="TeamNodeWorkflow"):
        from victor.workflows import TeamNodeWorkflow

    from victor.workflows import TeamStepWorkflow

    assert TeamStepWorkflow is TeamNodeWorkflow


def test_team_executor_module_alias_warns() -> None:
    import victor.workflows.executors.team as team_module
    from victor.workflows.executors.team import TeamStepExecutor

    with pytest.warns(DeprecationWarning, match="TeamNodeExecutor"):
        alias = team_module.TeamNodeExecutor

    assert alias is TeamStepExecutor


def test_workflow_definition_module_alias_warns() -> None:
    import victor.workflows.definition as definition_module
    from victor.workflows.definition import TeamStepWorkflow

    with pytest.warns(DeprecationWarning, match="TeamNodeWorkflow"):
        alias = definition_module.TeamNodeWorkflow

    assert alias is TeamStepWorkflow


def test_package_alias_warnings_publish_removal_milestone() -> None:
    with pytest.warns(DeprecationWarning) as workflow_warning:
        from victor.workflows import TeamNodeWorkflow  # noqa: F401

    with pytest.warns(DeprecationWarning) as executor_warning:
        from victor.workflows.executors import TeamNodeExecutor  # noqa: F401

    workflow_message = str(workflow_warning[0].message)
    executor_message = str(executor_warning[0].message)

    assert "v0.9.0" in workflow_message
    assert "2027-03-31" in workflow_message
    assert "TeamStepWorkflow" in workflow_message
    assert "v0.9.0" in executor_message
    assert "2027-03-31" in executor_message
    assert "TeamStepExecutor" in executor_message


def test_node_executor_factory_prefers_registered_executor_classes() -> None:
    class StubTransformExecutor:
        def __init__(self, context=None):
            self.context = context

        async def execute(self, node, state):
            assert self.context is not None
            assert self.context.services is not None
            return {**state, "executed_by_stub": node.id}

    factory = NodeExecutorFactory(container=ServiceContainer())
    factory.register_executor_type("transform", StubTransformExecutor, replace=True)
    node = TransformNode(id="transform", name="Transform", transform=lambda state: {})

    result = asyncio.run(factory.create_executor(node)({}))

    assert result == {"executed_by_stub": "transform"}


def test_node_executor_factory_bootstraps_builtin_executor_types() -> None:
    factory = NodeExecutorFactory()
    node = TransformNode(
        id="double",
        name="Double",
        transform=lambda state: {"value": state["value"] * 2},
    )

    result = asyncio.run(factory.create_executor(node)({"value": 4}))

    assert result["value"] == 8


def test_node_executor_factory_raises_for_unregistered_node_types() -> None:
    factory = NodeExecutorFactory()
    unknown_node = SimpleNamespace(node_type=SimpleNamespace(value="custom_unknown"))

    with pytest.raises(ValueError, match="Unsupported workflow node type 'custom_unknown'"):
        factory.create_executor(unknown_node)


def test_node_executor_factory_loads_custom_registry_registrations() -> None:
    clear_registered_workflow_node_executors()

    try:

        class CustomExecutor:
            def __init__(self, context=None):
                self.context = context

            async def execute(self, node, state):
                return {**state, "custom_registered": node.id}

        register_workflow_node_executor("custom_plugin", CustomExecutor)

        factory = NodeExecutorFactory()
        node = SimpleNamespace(
            id="custom",
            name="Custom",
            node_type=SimpleNamespace(value="custom_plugin"),
        )

        result = asyncio.run(factory.create_executor(node)({"value": 1}))

        assert factory.supports_node_type("custom_plugin")
        assert result["custom_registered"] == "custom"
    finally:
        clear_registered_workflow_node_executors()
