# Ready Workflows

These scripts run common tasks using `victor chat`. Each accepts a target file
path as the first argument.

## Usage

```bash
bash examples/workflows/refactor.sh src/app.py
bash examples/workflows/review.sh src/app.py
bash examples/workflows/tests.sh src/app.py
```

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

## Local and durable CtrlStep activities

With Victor installed, run the provider-free [shipment review](ctrlstep_review.py)
from the repository root on CPython 3.12+ with a supported wheel.

```bash
python -m pip install --only-binary=:all: ctrlstep==0.0.3
python -m examples.workflows.ctrlstep_review
```

The SDK runs a one-slot workflow in the current event loop. The Victor
activity computes a decision and returns only the framework, row count,
total and decision. The receipt receives this projection through its direct
parent. A failed, cancelled or paused review cannot release the receipt.

For a durable run use a CtrlStep 0.0.3 service. Submit
`shipment(quantities, key=operation_id)` with an operator client and keep
the key stable across resubmissions of the same request. In a separate
worker, use `await worker.run_one("review-victor", review_activity(build_review()), heartbeat_seconds=0.5)`
with a worker client and a lease longer than the heartbeat interval.
The native receipt worker handles the second task. CtrlStep owns leases
and retries. The example permits one attempt and has no external side
effects. A paused graph fails this activity. Use Victor's own checkpoint
and approval flow for workflows that must resume after a pause.
