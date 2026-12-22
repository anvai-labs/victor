"""Measure a read-only review manifest through eight real Victor checkpoints.

Run with python -m scripts.benchmark_workflow_manifest. The raw list is the
existing behavior. Compact text includes strict boundary validation. Each
sample includes encoding, invoke, decoding and a final sum. Compilation and
checking the stored snapshots are outside the timer.
"""

import asyncio
import math
import sqlite3
import statistics
import tempfile
import time
from contextlib import closing
from pathlib import Path
from typing import Any

from examples.workflows.compact_review import Change, decode_changes, encode_changes
from victor.framework.graph import END, MemoryCheckpointer, StateGraph
from victor.framework.graph_checkpoint import CheckpointerProtocol
from victor.storage.checkpoints.graph_adapter import ProjectDatabaseGraphCheckpointer


def pipeline() -> StateGraph[dict[str, Any]]:
    graph = StateGraph(dict)

    def advance(state: dict[str, Any]) -> dict[str, Any]:
        return {**state, "step": state["step"] + 1}

    for index in range(8):
        graph.add_node(str(index), advance)
        if index:
            graph.add_edge(str(index - 1), str(index))
    graph.set_entry_point("0").add_edge("7", END)
    return graph


def stored_bytes(db: Path) -> int:
    # Count UTF-8 state bytes, including JSON escaping in the durable envelope.
    with closing(sqlite3.connect(db)) as connection:
        (average,) = connection.execute(
            "SELECT avg(length(CAST(durable_state AS BLOB))) FROM workflow_checkpoint"
        ).fetchone()
    return round(float(average))


async def measure(size: int, folder: Path | None, samples: int = 100) -> None:
    rows: list[Change] = [
        {"path": f"src/packages/module_{i}/handler.py", "count": i, "flags": ["changed", "python"]}
        for i in range(size)
    ]
    expected = sum(row["count"] for row in rows)
    graph = pipeline()
    timings: dict[str, list[tuple[float, float]]] = {"list": [], "compact": []}
    # Separate WALs keep one representation from paying for the other's writes.
    durable = {
        mode: ProjectDatabaseGraphCheckpointer(folder / f"{size}-{mode}.db")
        for mode in timings
        if folder is not None
    }
    for i in range(samples + 5):
        for mode in (reversed(timings) if i % 2 else timings):
            store: CheckpointerProtocol = durable[mode] if durable else MemoryCheckpointer()
            program = graph.compile(checkpointer=store, emit_events=False)
            thread = f"{size}-{mode}-{i}"
            compact = mode == "compact"
            cpu = time.process_time_ns()
            start = time.perf_counter_ns()
            payload = encode_changes(rows) if compact else rows
            result = await program.invoke({"files": payload, "step": 0}, thread_id=thread)
            if not result.success or result.interrupted or result.state["step"] != 8:
                raise RuntimeError("Workflow did not complete")
            files = result.state["files"]
            output = decode_changes(files) if compact else files
            total = sum(row["count"] for row in output)
            wall_ms = (time.perf_counter_ns() - start) / 1e6
            cpu_ms = (time.process_time_ns() - cpu) / 1e6
            if output != rows or total != expected:
                raise RuntimeError("Review results differ")
            if i == 0:
                snapshots = await store.list(thread)
                if len(snapshots) != 8 or any(s.state["files"] != payload for s in snapshots):
                    raise RuntimeError("Expected eight complete snapshots")
            if i >= 5:
                timings[mode].append((wall_ms, cpu_ms))
    for mode, pairs in timings.items():
        wall, cpu_times = zip(*pairs)
        p95 = sorted(wall)[math.ceil(0.95 * len(wall)) - 1]
        print(
            "sqlite" if durable else "memory",
            size,
            mode,
            f"{statistics.median(wall):.3f}",
            f"{p95:.3f}",
            f"{statistics.median(cpu_times):.3f}",
            f"{1000 / statistics.mean(wall):.1f}",
            stored_bytes(durable[mode].db_path) if durable else "-",
        )


async def main() -> None:
    print("store rows payload p50_ms p95_ms cpu_p50_ms runs_per_second state_bytes")
    with tempfile.TemporaryDirectory() as folder:
        for target in (None, Path(folder)):
            for size in (8, 128, 512):
                await measure(size, target)


if __name__ == "__main__":
    asyncio.run(main())
