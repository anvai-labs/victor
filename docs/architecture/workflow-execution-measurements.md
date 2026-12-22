# Workflow execution measurements

Local experiments for the [execution design](workflow-execution-design.md),
2026-12-22. Linux x86-64, Ryzen 9 7950X, CPython 3.12.2. These measurements
guide the next experiment. They exclude mobile UI, users, network and
production load. Small differences on this shared host may be noise.

## Does YAML have to be interpreted for every run?

On a clean Victor 0.35.1 wheel built from `c622e126a` code, execute eight
sequential YAML transforms with default memory checkpointing. Rotate three
paths with the same file, bindings and fresh input. Discard ten warmups,
then take 100 observations per path. Times in µs. The first column includes
lookup or compilation. Medians are independent.

| Path | Prepare p50 | Invoke p50 | Total p50 | Total p95 |
| --- | ---: | ---: | ---: | ---: |
| Compile file with caching disabled | 424.1 | 475.8 | 906.9 | 1127.0 |
| Resolve through file cache | 77.1 | 451.2 | 531.9 | 635.8 |
| Retain compiled handle | 0.8 | 433.6 | 434.4 | 592.7 |

A fixed caller can save about half the median repeated cost by keeping
the handle. A file watcher needs invalidation. Recompilation includes the
existing implicit-leaf validation warning, with stderr redirected to a file.
This test uses a warm process and filesystem, not cold CLI startup.

## Does native planning speed up simple callbacks?

On the FEP-0051 prototype (`dbe5ed10c`), use one entry, a wide middle layer
and a join. Each callback increments an integer. Disable events and
checkpoints. Alternate backend order, discard four pairs, take 61 pairs.
Assert exact history and count. Values are median µs, Python / Rust planner.
The isolated planner call is outside the compile and invoke timer.

| Nodes | Planner | Compile | Invoke | Compile + invoke |
| ---: | ---: | ---: | ---: | ---: |
| 8 | 3.30 / 1.71 | 34.67 / 33.55 | 46.78 / 47.14 | 81.42 / 80.91 |
| 128 | 39.27 / 25.34 | 267.00 / 254.34 | 510.72 / 505.82 | 786.48 / 774.58 |
| 1024 | 380.42 / 311.94 | 2048.42 / 1915.41 | 3857.14 / 3856.97 | 5917.40 / 5782.19 |
| 4096 | 1512.22 / 1261.46 | 8699.60 / 8356.55 | 15487.27 / 15449.34 | 24138.69 / 23944.27 |

At 1024 nodes the total fell about 2.3%. Invoking a compiled graph still
executes Python callbacks. No size here justifies changing the default.
The prototype's `python -m scripts.benchmark_workflow_order` also measures
no-op callbacks, CPU and allocations. Keep those results separate.

## Which boundary costs the most for a small task?

Measure normalization and exact counts on pre-split rows. Compare a direct
function, one compiled Victor invocation per row, one invocation per list
and one local CtrlStep 0.0.3 activity wrapping that list invocation.
The SDK path includes creation of the spec. No checkpoints, events, source
references, copy, clipboard or rendering. Use the same warmup, rotation and
sample counts as above. Peak is one extra run under tracemalloc, which
misses native allocations. Rate is the reciprocal of median wall time in
lists per second, an estimate for serial execution.

| Rows | Path | p50 µs | p95 µs | CPU p50 µs | Python peak KiB | Rate |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 8 | direct | 2.8 | 4.9 | 3.7 | 0.7 | 355745 |
| 8 | each | 133.9 | 253.2 | 134.8 | 11.7 | 7471 |
| 8 | batch | 21.1 | 43.1 | 22.1 | 6.6 | 47377 |
| 8 | sdk | 89.2 | 153.8 | 90.3 | 12.6 | 11207 |
| 128 | direct | 12.8 | 16.4 | 13.7 | 3.1 | 78342 |
| 128 | each | 2059.5 | 2299.2 | 2060.4 | 91.2 | 486 |
| 128 | batch | 46.2 | 69.3 | 47.3 | 9.8 | 21642 |
| 128 | sdk | 193.2 | 270.2 | 194.5 | 31.0 | 5176 |
| 512 | direct | 38.7 | 51.8 | 39.8 | 11.2 | 25829 |
| 512 | each | 7778.8 | 8685.8 | 7779.6 | 105.3 | 129 |
| 512 | batch | 111.2 | 151.5 | 112.3 | 20.9 | 8990 |
| 512 | sdk | 494.7 | 608.5 | 498.6 | 93.6 | 2021 |
| 512 unique | direct | 44.0 | 57.1 | 45.1 | 23.5 | 22705 |
| 512 unique | each | 7443.0 | 7853.0 | 7445.0 | 99.4 | 134 |
| 512 unique | batch | 116.4 | 149.8 | 117.6 | 28.3 | 8592 |
| 512 unique | sdk | 812.4 | 969.1 | 813.9 | 153.3 | 1231 |

At 128 rows one Victor batch cuts median dispatch plus work by a factor of
44.6 versus the per-row graph. A direct function still wins. The SDK adds
coordination for this workload. Choose it for explicit task semantics.

## Does a native wheel make the installation smaller?

Build the base and contracts wheels from the same checkout. Install both
in a new venv, run `pip check` and use the repository distribution probe
outside the checkout with `PYTHONPATH` unset. Unlocked transitive versions
can change. Record a freeze when comparing candidates.

```bash
repo=$PWD
out=$(mktemp -d)
python -m pip wheel --no-deps -w "$out" ./victor-contracts .
python -m venv "$out/env"
cd "$out"
unset PYTHONPATH
env/bin/python -m pip install ./*.whl
env/bin/python -m pip check
env/bin/python -m pip freeze > resolved.txt
python "$repo/scripts/ci/dist_metrics.py" --mode env --iterations 5 \
  --python "$out/env/bin/python" --expect-no-numpy --json baseline.json
```

- Victor wheel 9,995,666 bytes, contracts 186,511 bytes. 28 direct base
  requirements and 59 dependencies in the probe's closure. Installed
  footprint 201.4 MiB including Victor. NumPy absent. Five-run median
  import 39.2 ms, CLI help 1156.1 ms and version 1135.0 ms.
- Summing recorded sizes in `importlib.metadata.distribution(name).files`
  gives 35.6 MB for Victor, 13.4 MB for sandhi-gateway, 11.9 MB for lxml,
  10.6 MB for openai, 10.1 MB for anthropic and 3.8 MB for tiktoken.
  These decimal MB exclude files without recorded sizes. They are
  candidates for investigation, not guaranteed savings.
- In separate `env/bin/python -I` processes, `len(sys.modules)` was 151
  after importing `victor`, 1421 after `victor.framework.graph` or
  `victor.workflows.unified_compiler` and 1791 after `victor.ui.cli`.
  The latter three loaded lxml, tiktoken, httpx, pydantic and yaml.
  The provider SDKs were installed but absent from those module sets.
- The optional prototype Victor native Linux CPython 3.12 wheel adds
  2,316,345 compressed bytes for all bindings. It retires no base package.
  Separately, `cargo build --release --locked --offline -p victor-edge`
  under `rust/` produced a 5,058,840-byte binary (2,191,915 bytes with
  `gzip -cn`). The normal Cargo tree had 130 distinct name/version pairs
  including the root. This is a different feature set. Neither number
  predicts a signed mobile app's footprint.

## Reproduce the warm experiments

Run each block as a separate script with CPython 3.12. Use the clean
installation above for YAML. For the list test use the same Victor source
and install `ctrlstep==0.0.3`. The final block requires the prototype
checkout and its release-mode Victor native wheel.

### Repeated YAML

```python
import asyncio
import statistics
import tempfile
import time
from pathlib import Path

from victor.workflows.unified_compiler import UnifiedWorkflowCompiler


async def main(path):
    path.write_text(
        "workflows:\n  count:\n    nodes:\n"
        + "".join(
            f"      - {{id: n{i}, type: transform, transform: 'value = {i}', "
            f"next: {['n' + str(i + 1)] if i < 7 else []}}}\n"
            for i in range(8)
        )
    )
    fresh = UnifiedWorkflowCompiler(enable_caching=False)
    cached = UnifiedWorkflowCompiler()
    held = cached.compile_yaml(path, "count")
    variants = [
        lambda: fresh.compile_yaml(path, "count"),
        lambda: cached.compile_yaml(path, "count"),
        lambda: held,
    ]
    samples = [[] for _ in variants]
    for i in range(110):
        for j in [(i + k) % 3 for k in range(3)]:
            start = time.perf_counter_ns()
            graph = variants[j]()
            split = time.perf_counter_ns()
            result = await graph.invoke({})
            end = time.perf_counter_ns()
            assert result.success and not result.interrupted, result.error
            assert result.state["value"] == 7 and len(result.node_history) == 8
            if i >= 10:
                samples[j].append(
                    ((split - start) / 1000, (end - split) / 1000, (end - start) / 1000)
                )
    for sample in samples:
        print(
            [round(statistics.median(col), 1) for col in zip(*sample)],
            round(sorted(row[2] for row in sample)[94], 1),
        )


with tempfile.TemporaryDirectory() as folder:
    asyncio.run(main(Path(folder) / "count.yaml"))
```

### List normalization

```python
import asyncio
from collections import Counter
import statistics
import time
import tracemalloc
import unicodedata

from ctrlstep import run_local
from victor.framework.graph import END, StateGraph


def normalize(rows):
    return [unicodedata.normalize("NFC", row.strip()) for row in rows if row.strip()]


def group(lines):
    return list(Counter(lines).items())


async def study(n, unique=False):
    items = ["milk", "oats", "tea", "café", " milk ", "tea", "cafe\u0301", "milk 2L"]
    rows = items * (n // 8)
    expected = [
        (key, count * (n // 8))
        for key, count in [
            ("milk", 2),
            ("oats", 1),
            ("tea", 2),
            ("café", 2),
            ("milk 2L", 1),
        ]
    ]
    if unique:
        rows = [f"item {i}" for i in range(n)]
        expected = [(row, 1) for row in rows]
    graph = StateGraph(dict)
    graph.add_node("normalize", lambda state: {"out": normalize(state["rows"])})
    graph.set_entry_point("normalize").add_edge("normalize", END)
    program = graph.compile(emit_events=False)

    async def direct():
        return group(normalize(rows))

    async def invoke(batch):
        result = await program.invoke({"rows": batch})
        assert result.success and not result.interrupted
        return result.state["out"]

    async def each():
        lines = []
        for row in rows:
            lines.extend(await invoke([row]))
        return group(lines)

    async def batch():
        return group(await invoke(rows))

    async def activity(ctx):
        return group(await invoke(ctx.input))

    async def sdk():
        spec = {
            "name": "list",
            "key": "local",
            "version": "1",
            "input": rows,
            "tasks": [{"id": "a", "activity": "group", "max_attempts": 1}],
        }
        result = await run_local(spec, {"group": activity}, max_parallel=1)
        return list(map(tuple, result["a"]))

    paths = [direct, each, batch, sdk]
    times = {fn: [] for fn in paths}
    for i in range(110):
        for fn in paths[i % 4 :] + paths[: i % 4]:
            cpu = time.process_time_ns()
            start = time.perf_counter_ns()
            output = await fn()
            wall = time.perf_counter_ns() - start
            cpu = time.process_time_ns() - cpu
            assert output == expected
            if i >= 10:
                times[fn].append((wall / 1000, cpu / 1000))
    for fn in paths:
        wall, cpu = zip(*times[fn])
        tracemalloc.start()
        assert await fn() == expected
        peak = tracemalloc.get_traced_memory()[1]
        tracemalloc.stop()
        median = statistics.median(wall)
        print(
            n,
            "unique" if unique else "repeat",
            fn.__name__,
            round(median, 1),
            round(sorted(wall)[94], 1),
            round(statistics.median(cpu), 1),
            round(peak / 1024, 1),
            round(1e6 / median),
        )


for count in (8, 128, 512):
    asyncio.run(study(count))

asyncio.run(study(512, unique=True))
```

### Paired planning

```python
from time import perf_counter_ns as ns
from statistics import median
import asyncio
from victor.framework.graph import StateGraph, END
from victor.processing.native.accelerator import set_accelerator_preference
from victor.processing.native.workflow import python_workflow_order
from victor_native import workflow_order


async def paired(size):
    graph = StateGraph(dict)
    names = [str(i) for i in range(size)]

    def step(state):
        state["count"] = state.get("count", 0) + 1
        return state

    for name in names:
        graph.add_node(name, step)
    for name in names[1:-1]:
        graph.add_edge("0", name)
        graph.add_edge(name, names[-1])
    graph.add_edge(names[-1], END)
    graph.set_entry_point("0")
    parents = [[]] + [[0] for _ in names[1:-1]] + [list(range(1, size - 1))]
    samples = []
    for i in range(65):
        sample = {}
        for backend in (("python", "rust") if i % 2 else ("rust", "python")):
            set_accelerator_preference("workflow_order", backend)
            func = workflow_order if backend == "rust" else python_workflow_order
            t = ns()
            out = func(parents)
            plan = ns() - t
            t = ns()
            program = graph.compile(
                all_predecessors=True, max_iterations=size, emit_events=False
            )
            r = ns()
            result = await program.invoke({})
            end = ns()
            assert (
                result.success
                and result.state["count"] == size
                and result.node_history == names
                and len(out) == size
            )
            sample[backend] = (plan, r - t, end - r, end - t)
        if i >= 4:
            samples.append(sample)
    print(size, "nodes 61 interleaved pairs, us")
    for k, label in enumerate(["planner", "compile", "invoke", "total"]):

        def values(b):
            return [row[b][k] / 1000 for row in samples]

        py = values("python")
        rs = values("rust")
        print(
            label,
            "python",
            round(median(py), 2),
            "rust",
            round(median(rs), 2),
            "median pair ratio",
            round(median(p / r for p, r in zip(py, rs)), 3),
        )


for size in (8, 128, 1024, 4096):
    asyncio.run(paired(size))
```
