"""Batch workflow prerequisite planning. No user callbacks cross the FFI."""

from victor.native.observability import instrumented_call
from victor.processing.native._base import _NATIVE_AVAILABLE, _native
from victor.processing.native.accelerator import get_preferred_backend


def python_workflow_order(parents: list[list[int]]) -> list[int]:
    """Derive the FIFO order from zero-based prerequisite indices."""
    children: list[list[int]] = [[] for _ in parents]
    remaining = [len(row) for row in parents]
    for node, row in enumerate(parents):
        for index, parent in enumerate(row):
            if not 0 <= parent < len(parents):
                raise ValueError(f"unknown dependency at position {index} of node {node}")
            targets = children[parent]
            if targets and targets[-1] == node:
                raise ValueError(f"duplicate dependency at position {index} of node {node}")
            targets.append(node)

    order = [node for node, degree in enumerate(remaining) if not degree]
    # Appending newly released nodes to this same list implements a FIFO.
    for node in order:
        for child in children[node]:
            remaining[child] -= 1
            if not remaining[child]:
                order.append(child)
    if len(order) != len(parents):
        raise ValueError("dependency cycle")
    return order


def workflow_order(parents: list[list[int]]) -> list[int]:
    """Choose one planner before dispatch. Older wheels lack this symbol."""
    native = getattr(_native, "workflow_order", None)
    return instrumented_call(
        "workflow_order",
        native,
        python_workflow_order,
        parents,
        native_available=_NATIVE_AVAILABLE and get_preferred_backend("workflow_order") == "rust",
    )
