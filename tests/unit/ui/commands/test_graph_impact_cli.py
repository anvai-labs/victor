"""`victor graph impact` must not call an unsafe change safe."""

from __future__ import annotations

import pytest
from typer.testing import CliRunner

from victor.storage.graph import create_graph_store
from victor.storage.graph.protocol import GraphEdge, GraphNode
from victor.ui.commands import graph as graph_command

runner = CliRunner()


async def _store(root, callers: int = 1):
    """``caller_N`` -> ``round_money`` -> ``to_cents``."""
    store = create_graph_store("sqlite", root)
    await store.initialize()
    names = ["round_money", "to_cents", *(f"caller_{i}" for i in range(callers))]
    await store.upsert_nodes(
        [GraphNode(node_id=n, type="function", name=n, file="shop.py", line=1) for n in names]
    )
    await store.upsert_edges(
        [GraphEdge(src="round_money", dst="to_cents", type="CALLS")]
        + [GraphEdge(src=f"caller_{i}", dst="round_money", type="CALLS") for i in range(callers)]
    )
    return store


@pytest.fixture
def printed(monkeypatch):
    from rich.console import Console

    console = Console(record=True, width=200)
    monkeypatch.setattr(graph_command, "console", console)
    return console


async def _impact(monkeypatch, store, analysis_type):
    monkeypatch.setattr(graph_command, "create_graph_store", lambda *a, **k: store)
    assert await graph_command._impact_async("round_money", analysis_type, 3, ".")


async def test_forward_lists_what_depends_on_the_target(tmp_path, monkeypatch, printed):
    await _impact(monkeypatch, await _store(tmp_path), "forward")
    text = printed.export_text()
    assert "caller_0" in text and "to_cents" not in text


async def test_backward_lists_what_the_target_depends_on(tmp_path, monkeypatch, printed):
    await _impact(monkeypatch, await _store(tmp_path), "backward")
    text = printed.export_text()
    assert "to_cents" in text and "caller_0" not in text


async def test_every_dependent_is_counted(tmp_path, monkeypatch, printed):
    await _impact(monkeypatch, await _store(tmp_path, callers=75), "forward")
    text = printed.export_text()
    assert "Found 75 " in text and "and 55 more" in text


async def test_a_container_is_not_a_dependent(tmp_path, monkeypatch, printed):
    """Otherwise every importer of a module depends on each function in it."""
    store = await _store(tmp_path)
    await store.upsert_nodes(
        [
            GraphNode(node_id=n, type="module", name=n, file=f"{n}.py", line=1)
            for n in ("shop_module", "web_module")
        ]
    )
    await store.upsert_edges(
        [
            GraphEdge(src="shop_module", dst="round_money", type="CONTAINS"),
            GraphEdge(src="web_module", dst="shop_module", type="IMPORTS"),
        ]
    )
    await _impact(monkeypatch, store, "forward")
    text = printed.export_text()
    assert "Found 1 " in text and "_module" not in text


async def test_a_link_type_nobody_listed_still_counts(tmp_path, monkeypatch, printed):
    """Indexers write types such as COMPOSED_OF that ``EdgeType`` does not have."""
    store = await _store(tmp_path)
    await store.upsert_edges([GraphEdge(src="to_cents", dst="round_money", type="COMPOSED_OF")])
    await _impact(monkeypatch, store, "forward")
    assert "Found 2 " in printed.export_text()


async def test_only_dependents_within_the_depth_are_listed(tmp_path, monkeypatch, printed):
    """A container must not shorten the way to a symbol that is really further away."""
    store = await _store(tmp_path)
    names = ["second", "third", "fourth", "box"]
    await store.upsert_nodes(
        [GraphNode(node_id=n, type="function", name=n, file="shop.py", line=1) for n in names]
    )
    await store.upsert_edges(
        [
            GraphEdge(src="second", dst="caller_0", type="CALLS"),
            GraphEdge(src="third", dst="second", type="CALLS"),
            GraphEdge(src="fourth", dst="third", type="CALLS"),
            GraphEdge(src="box", dst="round_money", type="CONTAINS"),
            GraphEdge(src="fourth", dst="box", type="IMPORTS"),
        ]
    )
    await _impact(monkeypatch, store, "forward")
    text = printed.export_text()
    assert "Found 3 " in text and "third" in text and "fourth" not in text


async def test_a_recursive_target_does_not_list_itself(tmp_path, monkeypatch, printed):
    store = await _store(tmp_path)
    await store.upsert_edges([GraphEdge(src="to_cents", dst="round_money", type="CALLS")])
    await _impact(monkeypatch, store, "forward")
    assert "Found 2 " in printed.export_text()  # caller_0 and to_cents


def test_a_misspelled_type_is_refused(monkeypatch):
    def never(*args, **kwargs):
        raise AssertionError("analysis ran")

    monkeypatch.setattr(graph_command, "_impact_async", never)
    result = runner.invoke(graph_command.graph_app, ["impact", "round_money", "--type", "foward"])
    assert result.exit_code == 2
