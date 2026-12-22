"""A static compiler must honor the current node's result, including dictionary results."""

import pytest

from victor.workflows.compiler.boundary import (
    NativeWorkflowGraphCompiler,
    ParsedWorkflowDefinition,
    WorkflowCompilationRequest,
)
from victor.workflows.definition import TransformNode, WorkflowDefinition


@pytest.mark.parametrize("success", [False, True])
async def test_only_current_predecessor_gates_dispatch(success):
    calls = []

    class Factory:
        def create_executor(self, node):
            async def execute(state):
                calls.append(node.id)
                result = {"success": success, "error": None if success else "blocked"}
                return {**state, "_node_results": {"earlier": {"success": False}, node.id: result}}

            return execute

    definition = WorkflowDefinition(
        "review",
        nodes={"a": TransformNode("a", "review", ["b"]), "b": TransformNode("b", "publish")},
        all_predecessors=True,
    )
    parsed = ParsedWorkflowDefinition(WorkflowCompilationRequest("review"), definition)
    result = await NativeWorkflowGraphCompiler(Factory()).compile(parsed).invoke({})
    assert result.success is success
    assert calls == (["a", "b"] if success else ["a"])
    if not success:
        assert "blocked" in result.error
