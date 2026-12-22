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
    with pytest.raises(ValueError, match="static workflow"):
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
def test_node_dependencies_warn_in_routing_mode_and_fail_in_static_mode(marker, caplog):
    raw = YAML.replace("id: d", f"id: d, {marker}: [b, e]")
    with pytest.raises(YAMLWorkflowError, match="all_predecessors"):
        load_workflow_from_yaml(raw, "report")
    lines = raw.replace("true", "false").splitlines()
    lines[-2:] = reversed(lines[-2:])
    assert load_workflow_from_yaml("\n".join(lines), "report").nodes["d"]
    assert marker in caplog.text and "will become an error" in caplog.text


@pytest.mark.parametrize(
    "raw",
    [
        YAML.replace("    execution:", "    all_predecessors: true\n    execution:"),
        YAML.replace("    execution: {all", "    metadata: {all"),
        YAML.replace("id: d,", "id: d, all_predecessors: true,"),
        "all_predecessors: true\n" + YAML,
        "execution: {all_predecessors: true}\n" + YAML,
        "metadata: {all_predecessors: true}\n" + YAML,
        "config: {execution: {all_predecessors: true}}\n" + YAML,
        YAML.replace("workflows:\n", "workflows:\n  all_predecessors: true\n"),
        YAML.replace("workflows:\n", "workflows:\n  execution: {all_predecessors: true}\n"),
        YAML.replace("    execution: {", "    metadata: {execution: {").replace("true}", "true}}"),
        YAML.replace("id: d,", "id: d, execution: {all_predecessors: true},"),
        YAML.replace("    nodes:", "    batch_config: {all_predecessors: true}\n    nodes:"),
        YAML.replace("{all_predecessors: true}", "{other: {all_predecessors: true}}"),
    ],
)
def test_misplaced_switch_is_an_error(raw):
    with pytest.raises(YAMLWorkflowError, match="no effect"):
        load_workflow_from_yaml(raw, "report")


@pytest.mark.parametrize("key", ["all_predecesors", "all-predecessors"])
def test_misspelled_switch_warns(key, caplog):
    lines = YAML.replace("all_predecessors", key).splitlines()
    lines[-2:] = reversed(lines[-2:])
    assert not load_workflow_from_yaml("\n".join(lines), "report").all_predecessors
    assert key in caplog.text


TEAM = "goal: review, members: [{id: m, role: reviewer, goal: check}]"


@pytest.mark.parametrize(
    "setting,ok",
    [("", True), (", continue_on_error: false", True), (", continue_on_error: true", False)],
)
def test_explicit_continue_on_error_is_rejected(setting, ok):
    raw = YAML.replace("type: transform, transform: \"step = 'e'\"", f"type: team, {TEAM}{setting}")
    if ok:
        assert load_workflow_from_yaml(raw, "report").all_predecessors
        return
    with pytest.raises(YAMLWorkflowError, match="continue_on_error"):
        load_workflow_from_yaml(raw, "report")
    lines = raw.replace("{all_predecessors: true}", "{}").splitlines()
    lines[-2:] = reversed(lines[-2:])
    assert load_workflow_from_yaml("\n".join(lines), "report")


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
    "change",
    [
        {"position": 2},
        {"position": 99},
        {"position": -1},
        {"position": True},
        {"position": None},
        {"version": 2},
        {"completed_digest": "0" * 64},
        None,
    ],
)
async def test_static_resume_rejects_inconsistent_position(change):
    calls = []
    cp = MemoryCheckpointer()
    graph = make_graph(calls).compile(all_predecessors=True, checkpointer=cp, interrupt_after=["a"])
    assert (await graph.invoke({}, thread_id="run")).interrupted
    checkpoint = await cp.load("run")
    if change is None:
        checkpoint.metadata["checkpoint_boundary"] = "unknown"
    else:
        checkpoint.metadata["sequential_frontier"]["static_plan"].update(change)
    await cp.save(checkpoint)
    with pytest.raises(ValueError, match="[Cc]heckpoint"):
        await graph.invoke(None, thread_id="run")
    assert calls == ["a"]


def test_checkpoint_position_format_is_stable():
    """Another implementation must be able to reproduce these bytes."""
    import hashlib

    from victor.framework.graph_static import StaticPlan

    plan = StaticPlan(["a", "é"], END)
    body = b"victor-static-plan-v1" + b"\0" * 7 + b"\x01a" + b"\0" * 7 + b"\x02\xc3\xa9"
    assert plan.checkpoint("é", before=False) == {
        "version": 1,
        "position": 2,
        "completed_digest": hashlib.sha256(body).hexdigest(),
    }
    # Length prefixes keep different names from sharing a digest.
    assert StaticPlan(["ab", "c"], END).checkpoint("c", before=False) != StaticPlan(
        ["a", "bc"], END
    ).checkpoint("bc", before=False)


async def test_resume_continues_when_only_later_steps_changed():
    calls = []
    cp = MemoryCheckpointer()
    options = {"all_predecessors": True, "checkpointer": cp}
    first = make_graph(calls).compile(interrupt_before=["e"], **options)
    assert (await first.invoke({}, thread_id="run")).interrupted
    edited = make_graph(calls)
    edited.add_node("f", lambda state: calls.append("f") or state)
    edited.add_edge("d", "f")
    result = await edited.compile(**options).invoke(None, thread_id="run")
    assert result.success and calls == list("abcedf")


async def test_resume_rejects_a_change_to_completed_steps():
    calls = []
    cp = MemoryCheckpointer()
    options = {"all_predecessors": True, "checkpointer": cp}
    first = make_graph(calls).compile(interrupt_before=["e"], **options)
    assert (await first.invoke({}, thread_id="run")).interrupted
    edited = make_graph(calls)
    edited.add_node("new", lambda state: calls.append("new") or state)
    edited.add_edge("a", "new")
    edited.add_edge("new", "b")
    with pytest.raises(ValueError, match="already completed"):
        await edited.compile(**options).invoke(None, thread_id="run")
    assert calls == list("abc")


async def test_step_inserted_before_a_paused_node_does_not_consume_its_approval():
    calls = []
    cp = MemoryCheckpointer()
    options = {"all_predecessors": True, "checkpointer": cp, "interrupt_before": ["e"]}
    assert (await make_graph(calls).compile(**options).invoke({}, thread_id="run")).interrupted
    edited = StateGraph(dict)
    for node in ("a", "b", "c", "check", "e", "d"):
        edited.add_node(node, lambda state, node=node: calls.append(node) or state)
    for source, target in (("a", "b"), ("a", "c"), ("c", "check"), ("check", "e"), ("e", "d")):
        edited.add_edge(source, target)
    edited.add_edge("b", "d")
    edited.set_entry_point("a")
    compiled = edited.compile(**options)
    paused = await compiled.invoke(None, thread_id="run")
    assert paused.interrupted and paused.next_node == "e"
    assert calls == ["a", "b", "c", "check"]
    assert (await compiled.invoke(None, thread_id="run")).success
    assert calls == ["a", "b", "c", "check", "e", "d"]


async def test_ordinary_checkpoint_cannot_resume_as_static():
    calls = []
    cp = MemoryCheckpointer()
    graph = make_graph(calls)
    ordinary = graph.compile(checkpointer=cp, interrupt_after=["a"])
    assert (await ordinary.invoke({}, thread_id="run")).interrupted
    with pytest.raises(ValueError, match="not saved by a static"):
        await graph.compile(checkpointer=cp, all_predecessors=True).invoke(None, thread_id="run")
    assert calls == ["a"]


async def test_releases_without_static_plans_refuse_the_checkpoint():
    """They index ``pending_nodes`` in this field before dispatching anything."""
    cp = MemoryCheckpointer()
    graph = make_graph([]).compile(all_predecessors=True, checkpointer=cp, interrupt_after=["a"])
    await graph.invoke({}, thread_id="run")
    frontier = (await cp.load("run")).metadata["sequential_frontier"]
    assert frontier and "pending_nodes" not in frontier


@pytest.mark.parametrize("stream", [True, False])
async def test_plan_longer_than_limit_fails_before_any_callback(stream):
    from victor.framework.config import GraphConfig

    calls = []
    compiled = make_graph(calls).compile(all_predecessors=True, max_iterations=4)
    with pytest.raises(ValueError, match="at least 5"):
        if stream:
            async for _ in compiled.stream({}):
                pass
        else:
            await compiled.invoke({})
    assert calls == []
    override = GraphConfig.from_legacy(max_iterations=5)
    assert (await compiled.invoke({}, config=override)).success
    with pytest.raises(ValueError, match="at least 5"):
        await compiled.invoke({}, config=GraphConfig.from_legacy(max_iterations=1))


async def test_limit_counts_only_the_steps_left_after_resume():
    calls = []
    cp = MemoryCheckpointer()
    graph = make_graph(calls)
    first = graph.compile(all_predecessors=True, checkpointer=cp, interrupt_after=["c"])
    assert (await first.invoke({}, thread_id="run")).interrupted
    second = graph.compile(all_predecessors=True, checkpointer=cp, max_iterations=2)
    assert (await second.invoke(None, thread_id="run")).success


async def test_unknown_interrupt_node_is_rejected():
    from victor.framework.config import GraphConfig

    with pytest.raises(ValueError, match="nope"):
        make_graph([]).compile(all_predecessors=True, interrupt_before=["nope"])
    calls = []
    compiled = make_graph(calls).compile(all_predecessors=True)
    with pytest.raises(ValueError, match="nope"):
        await compiled.invoke({}, config=GraphConfig.from_legacy(interrupt_after=["nope"]))
    assert calls == []


@pytest.mark.parametrize("sparse", [False, True])
async def test_resume_after_failure_repeats_only_uncheckpointed_steps(sparse):
    calls = []
    cp = MemoryCheckpointer()
    failing = {"on": True}
    graph = make_graph(calls)

    async def flaky(state):
        calls.append("e")
        if failing["on"]:
            raise RuntimeError("stop here")
        return state

    graph._nodes["e"].func = flaky
    options = {"checkpoint_after_nodes": {"a"}} if sparse else {}
    compiled = graph.compile(all_predecessors=True, checkpointer=cp, **options)
    assert not (await compiled.invoke({}, thread_id="run")).success
    failing["on"] = False
    assert (await compiled.invoke(None, thread_id="run")).success
    assert "".join(calls) == ("abce" + "bced" if sparse else "abce" + "ed")


async def test_compiled_wrapper_resumes_with_none():
    raw = """workflows:
  report:
    execution: {all_predecessors: true}
    nodes:
      - {id: a, type: transform, transform: "step = 'a'", next: [h]}
      - {id: h, type: hitl, hitl_type: approval, prompt: ok, next: [z]}
      - {id: z, type: transform, transform: "step = 'z'", next: []}
"""
    compiled = UnifiedWorkflowCompiler(tool_registry=object()).compile_yaml_content(raw, "report")
    assert (await compiled.invoke({}, thread_id="one")).interrupted
    assert (await compiled.invoke(None, thread_id="one")).state["step"] == "z"
    assert (await compiled.invoke({}, thread_id="two")).interrupted
    assert [node async for node, _ in compiled.stream(None, thread_id="two")] == ["h", "z"]


async def test_inserted_approval_is_not_bypassed_by_an_earlier_pause():
    calls = []
    cp = MemoryCheckpointer()
    options = {"all_predecessors": True, "checkpointer": cp}
    paused = make_graph(calls).compile(interrupt_before=["e"], **options)
    assert (await paused.invoke({}, thread_id="run")).interrupted
    edited = StateGraph(dict)
    for node in ("a", "b", "c", "gate", "e", "d"):
        edited.add_node(node, lambda state, node=node: calls.append(node) or state)
    for source, target in (("a", "b"), ("a", "c"), ("c", "gate"), ("gate", "e"), ("e", "d")):
        edited.add_edge(source, target)
    edited.add_edge("b", "d")
    edited.set_entry_point("a")
    result = await edited.compile(interrupt_before=["gate", "e"], **options).invoke(
        None, thread_id="run"
    )
    assert result.interrupted and result.next_node == "gate"
    assert calls == ["a", "b", "c"]


async def test_stream_rejects_unknown_interrupt_before_any_callback():
    from victor.framework.config import GraphConfig

    calls = []
    compiled = make_graph(calls).compile(all_predecessors=True)
    with pytest.raises(ValueError, match="nope"):
        async for _ in compiled.stream(
            {}, config=GraphConfig.from_legacy(interrupt_before=["nope"])
        ):
            pass
    assert calls == []


@pytest.mark.parametrize("limit,value", [("MAX_STATIC_NODES", 4), ("MAX_STATIC_EDGES", 5)])
def test_plan_size_is_bounded(monkeypatch, limit, value):
    from victor.framework import graph as graph_module

    monkeypatch.setattr(graph_module, limit, value)
    with pytest.raises(ValueError, match="exceeds"):
        make_graph([]).compile(all_predecessors=True)


def test_node_name_that_cannot_be_saved_is_rejected_before_any_callback():
    graph = StateGraph(dict)
    graph.add_node("a\ud800", lambda state: state)
    graph.set_entry_point("a\ud800")
    with pytest.raises(ValueError, match="Unicode"):
        graph.compile(all_predecessors=True)


def test_unknown_target_in_a_definition_is_not_dropped():
    from victor.workflows.unified_compiler import UnifiedCompilerConfig

    definition = load_workflow_from_yaml(YAML, "report")
    definition.nodes["d"].next_nodes = ["missing"]
    compiler = UnifiedWorkflowCompiler(
        tool_registry=object(), config=UnifiedCompilerConfig(validate_before_compile=False)
    )
    with pytest.raises(ValueError, match="missing"):
        compiler.compile_definition(definition)


async def test_definition_cache_separates_static_and_ordinary_mode():
    definition = load_workflow_from_yaml(YAML, "report")
    compiler = UnifiedWorkflowCompiler(enable_caching=True, tool_registry=object())
    static = compiler.compile_definition(definition)
    definition.all_predecessors = False
    ordinary = compiler.compile_definition(definition)
    assert definition.to_dict().get("all_predecessors") is None
    assert static.compiled_graph is not ordinary.compiled_graph
    definition.all_predecessors = True
    assert definition.to_dict()["all_predecessors"] is True
    assert (await static.invoke({})).node_history == list("abced")


@pytest.mark.parametrize("static_reader", [True, False])
async def test_static_checkpoint_cannot_be_replayed_by_node(static_reader):
    cp = MemoryCheckpointer()
    graph = make_graph([])
    static = graph.compile(all_predecessors=True, checkpointer=cp, interrupt_after=["a"])
    await static.invoke({}, thread_id="run")
    checkpoint = await cp.load("run")
    reader = static if static_reader else graph.compile(checkpointer=cp)
    with pytest.raises(ValueError, match="static workflow"):
        await reader.replay_from("run", checkpoint.checkpoint_id)


async def test_checkpoint_for_another_node_is_rejected():
    calls = []
    cp = MemoryCheckpointer()
    graph = make_graph(calls).compile(all_predecessors=True, checkpointer=cp, interrupt_after=["a"])
    await graph.invoke({}, thread_id="run")
    checkpoint = await cp.load("run")
    checkpoint.node_id = "b"
    await cp.save(checkpoint)
    with pytest.raises(ValueError, match="position"):
        await graph.invoke(None, thread_id="run")
    assert calls == ["a"]


async def test_random_plans_run_every_parent_first():
    import random

    from victor.framework.graph_static import static_order

    for seed in range(300):
        rng = random.Random(seed)
        size = rng.randint(1, 40)
        parents = [[]] + [
            sorted(rng.sample(range(i), rng.randint(1, min(i, 4)))) for i in range(1, size)
        ]
        shuffled = list(range(size))
        rng.shuffle(shuffled)
        names = [f"n{i}" for i in shuffled]
        position = {node: i for i, node in enumerate(shuffled)}
        rows = [[position[parent] for parent in parents[node]] for node in shuffled]
        order = static_order(names, rows)
        assert sorted(order) == sorted(names)
        for name, row in zip(names, rows):
            assert all(order.index(names[parent]) < order.index(name) for parent in row)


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
