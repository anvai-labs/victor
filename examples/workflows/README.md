# Ready Workflows

These scripts run common tasks using `victor chat`. Each accepts a target file
path as the first argument.

## Usage

```bash
bash examples/workflows/refactor.sh src/app.py
bash examples/workflows/review.sh src/app.py
bash examples/workflows/tests.sh src/app.py
```

## Read-only file review manifest

Run the provider-free [compact review](compact_review.py) and its paired
[benchmark](../../scripts/benchmark_workflow_manifest.py) from the checkout.

```bash
python -m examples.workflows.compact_review
python -m scripts.benchmark_workflow_manifest
```

Use this pattern when several steps carry a bounded batch unchanged and
only the report needs its contents. Validate once at ingress, keep the
versioned `changes_v1_json` string in each returned state and decode at the
consumer. Pydantic's existing Rust core checks the schema. The example
accepts at most 512 records and 64 KiB of compact UTF-8. It preserves row
order and duplicates. The reader accepts only the writer's canonical format.
Keep sensitive content out of this manifest. It is plain text in checkpoints.

Retain ordinary structured state for mutable inputs, data used at each step,
object identity, custom objects or existing saved threads. The example
changes no checkpoint default. The benchmark alternates representations
across eight steps with the same output and checkpoint count. Compare
p50, p95, CPU and throughput by size. SQLite stores the text inside another
JSON document, so check stored bytes before choosing this representation.
Small jobs may gain little and durable writes can cost more.

## Offline formation smoke

```bash
python examples/teams/order_reconciliation.py
```

A `StateGraph` loads a synthetic order book and calls `UnifiedTeamCoordinator`
directly. In the `PIPELINE` formation, the analyst flags short shipments, the
reviewer receives that exact report and checks it against the source records,
and the graph requires approval before printing the result: two affected orders,
six unshipped units. No API key, model call, tool execution, or file write is
needed. This is a workflow/formation smoke, not model or provider qualification.

## Optional: choose a profile

```bash
VICTOR_PROFILE=local bash examples/workflows/refactor.sh src/app.py
```
