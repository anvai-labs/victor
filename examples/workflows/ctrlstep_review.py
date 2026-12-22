"""Run a provider-free Victor review as one named CtrlStep activity.

Install ctrlstep==0.0.3 alongside Victor. Run with
python -m examples.workflows.ctrlstep_review from the checkout.
"""

import asyncio
from collections.abc import Awaitable, Callable
from typing import Any

from ctrlstep import ActivityContext, Workflow, run_local

from victor.framework.graph import END, CompiledGraph, StateGraph


def shipment(quantities: list[int], *, key: str) -> Workflow:
    """Use the same key only when resubmitting the same durable request."""
    return {
        "key": key,
        "name": "shipment-review",
        "version": "v1",
        "input": {"quantities": quantities},
        "tasks": [
            {"id": "victor", "activity": "review-victor", "max_attempts": 1},
            {"id": "report", "activity": "receipt", "needs": ["victor"], "max_attempts": 1},
        ],
    }


def build_review() -> CompiledGraph[dict[str, Any]]:
    """Keep Victor state and callbacks inside the worker."""
    graph = StateGraph(dict)

    def measure(state: dict[str, Any]) -> dict[str, Any]:
        values = state["quantities"]
        if not isinstance(values, list) or any(type(value) is not int for value in values):
            raise ValueError("Expected integer quantities")
        return {**state, "rows": len(values), "total": sum(values)}

    def decide(state: dict[str, Any]) -> dict[str, Any]:
        valid = state["rows"] and all(value >= 0 for value in state["quantities"])
        return {**state, "decision": "accept" if valid else "review"}

    graph.add_node("measure", measure).add_node("decide", decide)
    graph.set_entry_point("measure").add_edge("measure", "decide").add_edge("decide", END)
    return graph.compile()


def review_activity(
    program: CompiledGraph[dict[str, Any]],
) -> Callable[[ActivityContext], Awaitable[dict[str, Any]]]:
    """Bind a side-effect-free graph for run_local or a worker Client.run_one."""

    async def review(ctx: ActivityContext) -> dict[str, Any]:
        result = await program.invoke(
            {"quantities": ctx.input["quantities"]}, thread_id=f"{ctx.run_id}:{ctx.task}"
        )
        if not result.success or result.interrupted:
            raise RuntimeError("Victor review incomplete")
        return {
            "framework": "victor",
            "rows": result.state["rows"],
            "total": result.state["total"],
            "decision": result.state["decision"],
        }

    return review


async def run_review(quantities: list[int]) -> dict[str, Any]:
    """Use a single local slot and pass only the direct parent's receipt."""

    async def receipt(ctx: ActivityContext) -> dict[str, Any]:
        return dict(ctx.parents["victor"])

    outputs = await run_local(
        shipment(quantities, key="local-review"),
        {"review-victor": review_activity(build_review()), "receipt": receipt},
        max_parallel=1,
    )
    return dict(outputs["report"])


if __name__ == "__main__":
    print(asyncio.run(run_review([10, 20, 20, 30])))
