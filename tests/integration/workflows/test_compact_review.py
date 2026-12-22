"""The compact review payload is an opt-in example, never a general state codec."""

import pytest

from examples.workflows.compact_review import decode_changes, encode_changes, review_graph
from victor.framework.graph import MemoryCheckpointer
from victor.storage.checkpoints.graph_adapter import ProjectDatabaseGraphCheckpointer


def test_preserves_order_duplicates_unicode_and_isolation():
    change = {"path": "café/☕.py", "count": 2, "flags": ["é", "e\u0301"]}
    encoded = encode_changes([change, change])
    assert isinstance(encoded, str) and "☕" in encoded
    change["flags"].clear()
    first, second = decode_changes(encoded)
    assert first == second and first["flags"] == ["é", "e\u0301"]
    first["flags"].clear()
    assert decode_changes(encoded) == [second, second]
    assert decode_changes(encode_changes([])) == []


@pytest.mark.parametrize(
    "bad",
    [
        {"count": True},
        {"count": -1},
        {"count": 2**63},
        {"count": 1.5},
        {"path": ""},
        {"path": "x" * 1025},
        {"flags": ["a"] * 9},
        {"flags": [b"abc"]},
        {"unexpected": 1},
    ],
)
def test_bad_rows_are_not_coerced_or_truncated(bad):
    with pytest.raises(ValueError):
        encode_changes([{"path": "a", "count": 0, "flags": []} | bad])


def test_row_and_utf8_limits():
    row = {"path": "x", "count": 1, "flags": []}
    assert decode_changes(encode_changes([row] * 512)) == [row] * 512
    with pytest.raises(ValueError):
        encode_changes([row] * 513)
    with pytest.raises(ValueError):
        encode_changes([dict(row, path="☕" * 100)] * 256)


@pytest.mark.parametrize(
    "bad",
    [
        "",
        "null",
        "[{}]",
        '[{"path":"a","count":true,"flags":[]}]',
        '[{"path":"a","count":1,"count":2,"flags":[]}]',
        '[{"path":"a","count":1,"flags":[],"extra":1}]',
        " " * 65537,
        "[]" + "trailing",
        "[NaN]",
    ],
)
def test_reject_malformed_or_noncanonical_checkpoint(bad):
    with pytest.raises(ValueError):
        decode_changes(bad)


@pytest.mark.parametrize("sqlite", [False, True])
async def test_resume_after_pause_keeps_input_and_runs_report_once(tmp_path, sqlite):
    path = tmp_path / "project.db"
    store = ProjectDatabaseGraphCheckpointer(path) if sqlite else MemoryCheckpointer()
    rows = [{"path": "東京.py", "count": 7, "flags": ["added"]}]
    payload = encode_changes(rows)
    paused = review_graph().compile(checkpointer=store, interrupt_after=["prepare"])
    result = await paused.invoke({"changes_v1_json": payload}, thread_id="review")
    assert result.interrupted and "lines" not in result.state
    rows[0]["count"] = 0
    result.state["changes_v1_json"] = "[]"
    if sqlite:
        store = ProjectDatabaseGraphCheckpointer(path)
    resumed = review_graph().compile(checkpointer=store)
    done = await resumed.invoke(None, thread_id="review")
    assert done.success and not done.interrupted
    assert done.node_history == ["report"] and done.state["lines"] == 7
    assert done.state["changes_v1_json"] == payload
    again = await resumed.invoke(None, thread_id="review")
    assert again.node_history == []
    assert await store.load("other") is None


async def test_corrupt_input_cannot_produce_a_report():
    result = await review_graph().compile().invoke({"changes_v1_json": "malformed"})
    assert not result.success and "lines" not in result.state
