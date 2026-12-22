"""Victor activity boundary with the optional, installed CtrlStep SDK."""

import asyncio

import pytest

from victor.framework.graph import END, StateGraph

ctrlstep = pytest.importorskip("ctrlstep")


async def test_receipt_sees_only_the_accepted_projection():
    from examples.workflows.ctrlstep_review import run_review

    receipt = await run_review([10, 20, 20, 30])
    assert receipt == {"framework": "victor", "rows": 4, "total": 80, "decision": "accept"}
    assert (await run_review([-1]))["decision"] == "review"


@pytest.mark.parametrize("outcome", ["failed", "paused", "cancelled"])
async def test_unfinished_review_never_releases_receipt(outcome):
    from examples.workflows.ctrlstep_review import review_activity, shipment

    calls = []

    async def review(state):
        calls.append("review")
        if outcome == "cancelled":
            raise asyncio.CancelledError
        raise RuntimeError("private state")

    async def receipt(ctx):
        calls.append("receipt")

    graph = StateGraph(dict)
    graph.add_node("review", review).set_entry_point("review").add_edge("review", END)
    program = graph.compile(interrupt_before=["review"] if outcome == "paused" else [])
    activities = {"review-victor": review_activity(program), "receipt": receipt}
    if outcome == "cancelled":
        with pytest.raises(asyncio.CancelledError):
            await ctrlstep.run_local(shipment([1], key="test-review"), activities)
    else:
        with pytest.raises(RuntimeError, match="review incomplete") as error:
            await ctrlstep.run_local(shipment([1], key="test-review"), activities)
        assert "private state" not in str(error.value)
    assert calls == ([] if outcome == "paused" else ["review"])
