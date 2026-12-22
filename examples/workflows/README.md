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
