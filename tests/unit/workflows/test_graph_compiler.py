"""The legacy compiler must never silently downgrade a static definition."""

import pytest

from victor.workflows.definition import TransformNode, WorkflowDefinition
from victor.workflows.graph_compiler import WorkflowDefinitionCompiler


def test_legacy_compiler_preserves_routing_and_declines_static_workflows():
    compiler = WorkflowDefinitionCompiler()
    definition = WorkflowDefinition("demo", nodes={"a": TransformNode("a", "review")})
    assert compiler.compile(definition)
    definition.all_predecessors = True
    with pytest.raises(ValueError, match="UnifiedWorkflowCompiler.compile_definition"):
        compiler.compile(definition)
