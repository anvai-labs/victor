"""Carry a bounded, read-only file manifest through a Victor workflow.

Run with `python -m examples.workflows.compact_review`. Only the producer and
the report understand changes_v1_json. Keep ordinary state for mutable rows
and workflows that need to read the records at every node.
"""

import asyncio
from typing import Annotated, Any

from pydantic import Field, TypeAdapter
from typing_extensions import TypedDict

from victor.framework.graph import END, MemoryCheckpointer, StateGraph

MAX_ROWS = 512
MAX_BYTES = 64 * 1024


class Change(TypedDict):
    path: Annotated[str, Field(min_length=1, max_length=1024)]
    count: Annotated[int, Field(ge=0, le=2**31 - 1)]
    flags: Annotated[list[Annotated[str, Field(max_length=64)]], Field(max_length=8)]


# Construct the schema once. Pydantic's Rust core processes a whole batch.
_CODEC = TypeAdapter(list[Change])


def encode_changes(rows: list[Change]) -> str:
    """Freeze a validated v1 manifest before dispatch."""
    if type(rows) is not list or len(rows) > MAX_ROWS:
        raise ValueError("Invalid change batch or too many rows")
    if any(type(row) is not dict or len(row) != 3 for row in rows):
        raise ValueError("Expected exactly path, count and flags")
    try:
        validated = _CODEC.validate_python(rows, strict=True)
    except ValueError:
        raise ValueError("Invalid v1 change row") from None
    raw = _CODEC.dump_json(validated)
    if len(raw) > MAX_BYTES:
        raise ValueError("Manifest exceeds 64 KiB")
    return raw.decode("utf-8")


def decode_changes(payload: str) -> list[Change]:
    """Read only the canonical form produced by encode_changes."""
    if type(payload) is not str or len(payload) > MAX_BYTES:
        raise ValueError("Expected a bounded manifest string")
    raw = payload.encode("utf-8")
    if len(raw) > MAX_BYTES:
        raise ValueError("Manifest exceeds 64 KiB")
    try:
        rows = _CODEC.validate_json(raw, strict=True)
    except ValueError:
        raise ValueError("Invalid v1 change manifest") from None
    # Re-encoding detects duplicate keys, dropped fields and alternate spellings.
    if len(rows) > MAX_ROWS or _CODEC.dump_json(rows) != raw:
        raise ValueError("Invalid v1 change manifest")
    return rows


def review_graph() -> StateGraph[dict[str, Any]]:
    """An intervening preparation step can checkpoint without unpacking rows."""
    graph = StateGraph(dict)

    def report(state: dict[str, Any]) -> dict[str, Any]:
        changes = decode_changes(state["changes_v1_json"])
        return {**state, "lines": sum(row["count"] for row in changes)}

    graph.add_node("prepare", lambda state: {**state, "phase": "review"})
    graph.add_node("report", report)
    graph.set_entry_point("prepare").add_edge("prepare", "report").add_edge("report", END)
    return graph


async def main() -> None:
    payload = encode_changes([{"path": "src/main.py", "count": 7, "flags": ["added"]}])
    program = review_graph().compile(checkpointer=MemoryCheckpointer())
    result = await program.invoke({"changes_v1_json": payload})
    if not result.success or result.interrupted:
        raise RuntimeError("Review incomplete")
    print(f"Changed lines: {result.state['lines']}")


if __name__ == "__main__":
    asyncio.run(main())
