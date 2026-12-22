"""Opt-in static prerequisite order and shared runtime checkpoint contracts."""

import asyncio

import pytest

from victor.framework.graph import END, MemoryCheckpointer, StateGraph
from victor.workflows.unified_compiler import UnifiedWorkflowCompiler
from victor.workflows.yaml_loader import YAMLWorkflowError, load_workflow_from_yaml

YAML = """workflows:
  report:
    execution: {all_predecessors: true}
    nodes:
      - {id: a, type: transform, transform: "step = 'a'", next: [c, b]}
      - {id: b, type: transform, transform: "step = 'b'", next: [d]}
      - {id: c, type: transform, transform: "step = 'c'", next: [e]}
      - {id: d, type: transform, transform: "step = 'd'", next: []}
      - {id: e, type: transform, transform: "step = 'e'", next: [d]}
"""


def make_graph(calls, fail_at=None):
    graph = StateGraph(dict)
    for node in "abcde":

        async def run(state, node=node):
            calls.append(node)
            if node == fail_at:
                raise RuntimeError("stop here")
            return state

        graph.add_node(node, run)
    for source, target in ("ac", "ab", "bd", "ce", "ed"):
        graph.add_edge(source, target)
    graph.add_edge("d", END)
    graph.set_entry_point("a")
    return graph


@pytest.mark.parametrize("stream", [True, False])
async def test_unequal_join_waits_for_all_parents_and_preserves_schema(stream):
    calls = []
    graph = make_graph(calls)
    compiled = graph.compile(all_predecessors=True)
    assert compiled.get_graph_schema()["edges"] == graph.compile().get_graph_schema()["edges"]
    if stream:
        assert [name async for name, _ in compiled.stream({})] == list("abced")
    else:
        assert (await compiled.invoke({})).node_history == list("abced")
    assert calls == list("abced")


async def test_failed_node_runs_once_and_blocks_join():
    calls = []
    result = await make_graph(calls, "e").compile(all_predecessors=True).invoke({})
    assert not result.success and "stop here" in result.error
    assert calls == list("abce")


async def test_cancellation_does_not_dispatch_dependent():
    calls = []
    graph = make_graph(calls)
    entered = asyncio.Event()

    async def block(state):
        entered.set()
        await asyncio.Event().wait()

    graph.add_node("block", block)
    graph.add_edge("e", "block")
    graph.add_edge("block", "d")
    task = asyncio.create_task(graph.compile(all_predecessors=True).invoke({}))
    await asyncio.wait_for(entered.wait(), 2)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert calls == list("abce")


@pytest.mark.parametrize("phase", ["before", "after"])
async def test_resume_rejects_order_mismatch_and_start_override(phase):
    calls = []
    graph = make_graph(calls)
    cp = MemoryCheckpointer()
    first = graph.compile(all_predecessors=True, checkpointer=cp, **{f"interrupt_{phase}": ["e"]})
    assert (await first.invoke({}, thread_id="run")).interrupted
    with pytest.raises(ValueError, match="order"):
        await graph.compile(checkpointer=cp).invoke(None, thread_id="run")
    resumed = graph.compile(checkpointer=cp, all_predecessors=True)
    with pytest.raises(ValueError, match="start_node"):
        await resumed.invoke({}, start_node="d")
    assert (await resumed.invoke(None, thread_id="run")).success
    assert (await resumed.invoke(None, thread_id="run")).node_history == []
    assert calls == list("abced")


def test_refuse_dynamic_route_cycles_duplicates_and_non_boolean():
    graph = make_graph([])
    graph.add_conditional_edge("d", lambda state: "done", {"done": END})
    with pytest.raises(ValueError, match="ordinary"):
        graph.compile(all_predecessors=True)
    with pytest.raises(ValueError, match="cycle"):
        make_graph([]).add_edge("e", "a").compile(all_predecessors=True)
    with pytest.raises(ValueError, match="duplicate"):
        make_graph([]).add_edge("a", "b").compile(all_predecessors=True)
    with pytest.raises(ValueError, match="boolean"):
        make_graph([]).compile(all_predecessors="false")


async def test_yaml_and_definition_use_explicit_dependencies():
    compiler = UnifiedWorkflowCompiler(tool_registry=object())
    definition = load_workflow_from_yaml(YAML, "report")
    for compiled in (
        compiler.compile_yaml_content(YAML, "report"),
        compiler.compile_definition(definition),
    ):
        result = await compiled.invoke({})
        assert result.success, result.error
        assert result.node_history == list("abced")


@pytest.mark.parametrize(
    "bad",
    [YAML.replace("id: e", "id: d"), YAML.replace("true", "'false'"), YAML.replace("[d]", "d")],
)
def test_reject_ambiguous_static_yaml(bad):
    with pytest.raises(YAMLWorkflowError):
        load_workflow_from_yaml(bad, "report")


@pytest.mark.parametrize("checkpoint", [False, True])
async def test_bfs_only_materializes_saved_snapshots(monkeypatch, checkpoint):
    from victor.framework import graph_runtime

    count = []
    monkeypatch.setattr(
        graph_runtime, "sorted", lambda items: count.append(1) or sorted(items), raising=False
    )
    cp = MemoryCheckpointer() if checkpoint else None
    compiled = make_graph([]).compile(checkpointer=cp, checkpoint_after_nodes={"c"})
    assert (await compiled.invoke({}, thread_id="bfs")).success
    assert len(count) == (2 if cp else 0)
    if cp:
        assert (await compiled.invoke(None, thread_id="bfs")).node_history == []


@pytest.mark.parametrize("marker", ["needs", "depends_on"])
@pytest.mark.parametrize("enabled", ["true", "false"])
def test_node_dependencies_are_never_silently_ignored(marker, enabled):
    raw = YAML.replace("true", enabled).replace("id: d", f"id: d, {marker}: [b, e]")
    with pytest.raises(YAMLWorkflowError, match="all_predecessors"):
        load_workflow_from_yaml(raw, "report")


@pytest.mark.parametrize("compatibility", [False, True])
async def test_failed_definition_predecessor_blocks_join(compatibility):
    from victor.workflows.yaml_to_graph_compiler import YAMLToStateGraphCompiler

    definition = load_workflow_from_yaml(YAML, "report")
    calls = []

    def fail(state):
        calls.append("e")
        raise RuntimeError("transform failed")

    definition.nodes["e"].transform = fail
    definition.nodes["d"].transform = lambda state: calls.append("d") or {}
    if compatibility:
        compiled = YAMLToStateGraphCompiler(tool_registry=object()).compile(definition)
    else:
        compiled = UnifiedWorkflowCompiler(tool_registry=object()).compile_definition(definition)
    result = await compiled.invoke({})
    assert not result.success and "transform failed" in result.error
    assert calls == ["e"]


def test_static_yaml_declines_parallel_groups():
    raw = YAML.replace("id: a, type: transform", "id: a, type: parallel, parallel_nodes: [b, c]")
    with pytest.raises((YAMLWorkflowError, ValueError), match="parallel"):
        UnifiedWorkflowCompiler(tool_registry=object()).compile_yaml_content(raw, "report")


async def test_graph_cache_does_not_mix_ordering_contracts():
    from victor.framework.graph_cache import CompiledGraphCache

    graph = make_graph([])
    cache = CompiledGraphCache()
    ordinary = cache.get_or_compile(graph)
    static = cache.get_or_compile(graph, all_predecessors=True)
    assert (await static.invoke({})).node_history == list("abced")
    assert not cache.put(graph, static)
    assert cache.get(graph) is ordinary


async def test_static_sparse_durable_resume_does_not_repeat_callbacks(tmp_path):
    from victor.storage.checkpoints.graph_adapter import ProjectDatabaseGraphCheckpointer

    cp = ProjectDatabaseGraphCheckpointer(tmp_path / "project.db")
    calls = []
    graph = make_graph(calls)
    first = graph.compile(
        all_predecessors=True, checkpointer=cp, checkpoint_after_nodes={"a"}, interrupt_after=["c"]
    )
    assert (await first.invoke({}, thread_id="static")).next_node == "e"
    resumed = graph.compile(all_predecessors=True, checkpointer=cp, checkpoint_after_nodes={"a"})
    assert (await resumed.invoke(None, thread_id="static")).node_history == ["e", "d"]
    assert (await resumed.invoke(None, thread_id="static")).node_history == []
    assert calls == list("abced")


def test_dependency_marker_validation_is_scoped_to_nodes():
    raw = YAML.replace("    nodes:", "    services:\n      cache: {depends_on: [db]}\n    nodes:")
    assert load_workflow_from_yaml(raw, "report").metadata["services"][0]["depends_on"] == ["db"]


@pytest.mark.parametrize(
    "plan",
    [
        None,
        [0],
        [0, 1, 2, 4, 4],
        [0, True, 2, 4, 3],
        [0, 1, 2, -1, 3],
        [0, 1, 2, 3, 4],
        [0, 2, 1, 4, 3],
    ],
)
def test_native_planning_failure_precedes_all_callbacks(monkeypatch, plan):
    from victor.processing.native import workflow

    calls = []
    monkeypatch.setattr(workflow, "workflow_order", lambda _: plan)
    with pytest.raises(ValueError, match="invalid.*order"):
        make_graph(calls).compile(all_predecessors=True)
    assert not calls


async def test_definition_cache_respects_ties_and_validates_before_lookup():
    definition = load_workflow_from_yaml(YAML, "report")
    compiler = UnifiedWorkflowCompiler(enable_caching=True, tool_registry=object())
    first = compiler.compile_definition(definition)
    assert compiler.compile_definition(definition).compiled_graph is first.compiled_graph
    definition.nodes = {key: definition.nodes[key] for key in "acbde"}
    second = compiler.compile_definition(definition)
    assert (await first.invoke({})).node_history == list("abced")
    assert (await second.invoke({})).node_history == list("acbed")
    definition.all_predecessors = "false"
    with pytest.raises(ValueError, match="boolean"):
        compiler.compile_definition(definition)


@pytest.mark.parametrize(
    "metadata",
    [
        {"next_node": "d"},
        {"sequential_frontier": {"pending_nodes": ["d"], "visited_nodes": []}},
        {"checkpoint_boundary": "unknown"},
    ],
)
async def test_static_resume_rejects_inconsistent_position(metadata):
    calls = []
    cp = MemoryCheckpointer()
    graph = make_graph(calls).compile(all_predecessors=True, checkpointer=cp, interrupt_after=["a"])
    assert (await graph.invoke({}, thread_id="run")).interrupted
    checkpoint = await cp.load("run")
    checkpoint.metadata.update(metadata)
    await cp.save(checkpoint)
    with pytest.raises(ValueError, match="checkpoint"):
        await graph.invoke(None, thread_id="run")
    assert calls == ["a"]


@pytest.mark.parametrize("marker", ["needs", "depends_on"])
def test_dependency_markers_rejected_across_loaders(tmp_path, marker, caplog):
    from victor.processing.native.accelerator import parse_yaml, parse_yaml_with_env
    from victor.workflows import yaml_loader as loader

    raw = YAML.replace("id: d", f"id: d, {marker}: [b, e]")
    path = tmp_path / "workflow.yaml"
    path.write_text(raw)
    for parse in (parse_yaml, parse_yaml_with_env):
        assert loader.load_workflow_from_dict(
            parse(YAML)["workflows"]["report"], "report"
        ).all_predecessors
        with pytest.raises(YAMLWorkflowError, match=marker):
            loader.load_workflow_from_dict(parse(raw)["workflows"]["report"], "report")
    for load in (
        loader.load_workflow_from_file,
        loader.load_and_validate,
        loader.YAMLWorkflowProvider.from_file,
        loader.YAMLWorkflowLoader().load,
    ):
        with pytest.raises(YAMLWorkflowError, match=marker):
            load(str(path))
    assert not loader.load_workflows_from_directory(tmp_path)
    assert marker in caplog.text


def test_static_definition_rejects_mismatched_node_ids():
    definition = load_workflow_from_yaml(YAML, "report")
    definition.nodes["d"].id = "e"
    with pytest.raises(ValueError, match="node ID"):
        UnifiedWorkflowCompiler(tool_registry=object()).compile_definition(definition)


@pytest.mark.parametrize("success,error", [(False, "failed"), (False, None), (True, None)])
async def test_team_requires_terminal_success(monkeypatch, success, error):
    from victor.framework.workflows.nodes import TeamStep
    from victor.workflows.definition import TeamStepWorkflow

    calls = []

    async def execute(self, orchestrator, state):
        calls.append("team")
        return {**state, "team_result": {"success": success, "error": error}}

    monkeypatch.setattr(TeamStep, "execute_async", execute)
    definition = load_workflow_from_yaml(YAML, "report")
    definition.nodes["e"] = TeamStepWorkflow("e", "team", ["d"], goal="review")
    definition.nodes["d"].transform = lambda state: calls.append("publish") or {}
    compiled = UnifiedWorkflowCompiler(tool_registry=object()).compile_definition(definition)
    result = await compiled.invoke({})
    assert result.success is success
    assert calls == (["team", "publish"] if success else ["team"])
    if not success:
        assert result.error and (error or "e") in result.error


def test_static_graph_declines_nested_interrupts_before_dispatch():
    inner = make_graph([]).compile(interrupt_before=["a"])
    graph = StateGraph(dict)
    graph.add_subgraph("review", inner)
    graph.set_entry_point("review")
    graph.add_edge("review", END)
    assert graph.compile()
    with pytest.raises(ValueError, match="subgraph"):
        graph.compile(all_predecessors=True)


async def test_yaml_cache_checks_root_content_even_if_mtime_is_unchanged(tmp_path):
    import os

    path = tmp_path / "report.yaml"
    # A routing leaf must come last to avoid implicit chaining back to e.
    lines = YAML.splitlines()
    lines[-2:] = reversed(lines[-2:])
    path.write_text("\n".join(lines).replace("true", "false"))
    stamp = path.stat().st_mtime_ns
    compiler = UnifiedWorkflowCompiler(enable_caching=True, tool_registry=object())
    routing = compiler.compile_yaml(path, "report")
    path.write_text(YAML)
    os.utime(path, ns=(stamp, stamp))
    static = compiler.compile_yaml(path, "report")
    assert (await routing.invoke({})).node_history == list("acbed")
    assert (await static.invoke({})).node_history == list("abced")
    path.write_text(YAML.replace("id: d", "id: d, needs: [e]"))
    os.utime(path, ns=(stamp, stamp))
    other = UnifiedWorkflowCompiler(enable_caching=True, tool_registry=object())
    with pytest.raises(YAMLWorkflowError, match="needs"):
        other.compile_yaml(path, "report")


async def test_yaml_cache_does_not_reuse_replaced_callback(tmp_path):
    calls = []

    def fail(state):
        calls.append("fail")
        raise RuntimeError("replaced")

    path = tmp_path / "report.yaml"
    path.write_text(YAML.replace("step = 'e'", "cb"))
    compiler = UnifiedWorkflowCompiler(enable_caching=True, tool_registry=object())
    registry = {"cb": lambda state: calls.append("ok") or {}}
    first = compiler.compile_yaml(path, "report", transform_registry=registry)
    assert (await first.invoke({})).success
    registry["cb"] = fail
    second = compiler.compile_yaml(path, "report", transform_registry=registry)
    assert not (await second.invoke({})).success
    assert calls == ["ok", "fail"]


def test_quoted_ref_cannot_hide_new_dependencies_from_cache(tmp_path):
    source = tmp_path / "shared step.yaml"
    source.write_text("nodes: [{id: a, type: transform, next: []}]")
    path = tmp_path / "workflow.yaml"
    path.write_text(
        "workflows:\n  report:\n    execution: {all_predecessors: true}\n"
        '    nodes: [{"$ref": "shared step.yaml"}]\n'
    )
    compiler = UnifiedWorkflowCompiler(enable_caching=True, tool_registry=object())
    assert compiler.compile_yaml(path, "report")
    source.write_text("nodes: [{id: a, type: transform, needs: [missing]}]")
    with pytest.raises(YAMLWorkflowError, match="needs"):
        compiler.compile_yaml(path, "report")
