#!/usr/bin/env python3
"""Compare warm static planning and serial invocation on wide fan-in graphs.

Run from the checkout using python -m scripts.benchmark_workflow_order.
Timings include the Python binding. Traced peaks measure Python allocations.
"""

import asyncio
import statistics
import time
import tracemalloc

from victor.framework.graph import END, StateGraph
from victor.processing.native._base import _native
from victor.processing.native.accelerator import set_accelerator_preference


async def benchmark(size: int, repeats: int = 11) -> None:
    """Check exact visit order and time each phase independently."""
    graph = StateGraph(dict)
    names = [str(i) for i in range(size)]
    for name in names:
        graph.add_node(name, lambda state: state)
    for name in names[1:-1]:
        graph.add_edge(names[0], name)
        graph.add_edge(name, names[-1])
    graph.add_edge(names[-1], END)
    graph.set_entry_point(names[0])

    for backend in ("bfs", "python", "rust"):
        if backend == "rust" and not hasattr(_native, "workflow_order"):
            continue
        set_accelerator_preference("workflow_order", "auto" if backend == "bfs" else backend)
        try:
            samples = []
            for i in range(repeats + 2):
                if i == repeats + 1:
                    tracemalloc.start()
                cpu = time.process_time_ns()
                start = time.perf_counter_ns()
                compiled = graph.compile(
                    max_iterations=size, emit_events=False, all_predecessors=backend != "bfs"
                )
                ready = time.perf_counter_ns()
                result = await compiled.invoke({})
                end = time.perf_counter_ns()
                cpu = time.process_time_ns() - cpu
                if i == repeats + 1:
                    peak = tracemalloc.get_traced_memory()[1]
                    tracemalloc.stop()
                elif i:
                    samples.append((ready - start, end - ready, end - start, cpu))
                assert result.success and result.node_history == names
            compile_ns, run_ns, total_ns, cpu_ns = map(statistics.median, zip(*samples))
            print(
                f"{size:5} {backend:6} {compile_ns/1e6:10.3f} {run_ns/1e6:10.3f} "
                f"{total_ns/1e6:10.3f} {cpu_ns/1e6:10.3f} {size*1e9/total_ns:12.0f} {peak/1024:10.1f}"
            )
        finally:
            set_accelerator_preference("workflow_order", "auto")


if __name__ == "__main__":
    print("nodes backend compile_ms  invoke_ms   total_ms     cpu_ms      nodes/s   peak_KiB")
    for count in (12, 128, 1024, 4096, 16384):
        asyncio.run(benchmark(count))
