# Efficient workflow execution and a small-device MVP

Design proposal for [ADR-038](adr/038-workflow-execution-boundaries.md).
[Measurements and reproductions](workflow-execution-measurements.md) distinguish
observations from the proposed gates below. [FEP-0051](https://github.com/anvai-labs/victor/blob/develop/feps/fep-0051-static-workflow-order.md)
covers only opt-in static order. The product experiment, package changes
and future execution profiles each require their own approval.

## What would a user actually save?

A shopper has two lists in messages. At the store they want one checklist
without losing a quantity or buying twice because the same item appeared in
both lists. They have intermittent reception. The alternative is to paste
both into Notes and remove repeats by hand. Time to a correct list matters
more than steps scheduled per second.

### Foreground MVP specification

1. Open **Combine lists**, paste into A and B and select **Preview**. Accept
   up to 64 KiB of UTF-8 and 512 lines combined, enough to test hundreds of
   items while bounding memory. Split on LF, treating CRLF as one separator.
   Ignore a final terminator. Reject overflow before processing, identify the
   exceeded limit and keep both inputs editable. Never truncate.
2. Trim surrounding whitespace using the Python reference `str.strip`, skip
   empty lines and normalize to Unicode NFC. Match exactly. Show the first
   occurrence in A then B order, with a count and expandable source and
   one-based line numbers. Counts are mentions. Preserve case, punctuation,
   units and quantities. Editing input invalidates the preview.
3. **Copy** writes one unchecked item per line (`- [ ] milk`), without counts
   or source metadata, once per explicit gesture. Disable it for empty,
   stale, pending or failed previews. Cancel discards the preview. A failed
   copy leaves the preview available and reports the outcome. Never read
   the clipboard automatically, upload, log content, purchase or schedule.
   Closing loses the session. Explain that a copy leaves the application.

For A containing ` milk `, `café` and a blank line and B containing `milk`,
`cafe\u0301` (decomposed accent), `Milk` and `milk 2L`, expect four items.
Milk in lower case has references A1 and B1. Café has A2 and B2.
A lone item is a counterexample to the product premise. Leave ordinary
copy and paste alone. No model, graph editor, account or server is needed.

Validate the rule as one typed local transform with a desktop test harness.
Share input, preview, errors and copy fixtures with a touch implementation.
Keep the transform independent of clipboard, renderer, agent and transport.
Use native platform text handling only after Unicode parity on the fixtures.
Do not bundle desktop Python or the agent service to perform this operation.

### Falsifiable product gates

These are trial budgets. No physical-device or usability result is claimed.

| Test | Proposed threshold and rationale |
| --- | --- |
| Does it save effort? | With 20 participants, counterbalance Notes and the proposed flow using equivalent 24-line pairs with duplicates and near matches. Time from both source messages available to correct clipboard contents, including edits and retries. Require at least 18 unaided completions within 60 s, median paired time saving ≥30% and no increase in wrong lists. A smaller gain may not repay switching apps. Count a timeout as 60 s and a failure. Report all failures. |
| Is it safe to trust? | Exact fixtures for 0, 1, 8, 128, 512 and 513 lines, byte limits ±1, accents, emoji, right-to-left text, empty lines, identical lists and conflicting units. Zero dropped distinct items, unintended writes or network requests. Test cancellation, stale completion, permission denial, screen reader and large type. |
| Can a small device run it? | On a physical low-memory Android phone, an iPhone and a small tablet, test the oldest supported OS and a current OS. Record model, RAM, OS, build and thermal state. In airplane mode measure 30 cold launches and 200 warm previews per size per device. Require cold p95 ≤1 s, tap to painted preview p95 ≤100 ms at 128 lines and ≤250 ms at 512, cancel feedback ≤100 ms. Reserve most of the budget for input and rendering. |
| Is it light enough to keep? | Target ≤5 MiB added compressed download, ≤15 MiB installed delta and ≤32 MiB additional peak process memory over the empty shell. Measure signed update bytes too. For 100 consecutive previews at fixed brightness record CPU time, energy per list and throttling against the same shell with a direct transform. Reject >10% energy or sustained latency regression. Repeat noisy trials. |

Stop if Notes wins or users cannot tell why lines merged. Fix the rule or
discard the feature before investing in orchestration. A daily reminder that
must fire after the phone shuts down is a different product.

## Technical design for Victor

### Keep authoring separate from execution

| Boundary | Responsibility | Exclude |
| --- | --- | --- |
| Code | Direct `StateGraph` callers retain Python closures, typed state and direct compilation. Ordinary coding sessions keep today's path. | YAML serialization, service discovery and SDK imports |
| YAML and Python definitions | The loader parses YAML into `WorkflowDefinition`. Validate and lower through `victor/workflows/compiler/boundary.py` to the same StateGraph. Python definitions skip parsing. `NativeWorkflowGraphCompiler` here is a Python adapter. | Parsing on every node, running input text as an agent activity |
| Planning | Preserve declared edges and the original schema. Compute a bounded serial order once only for an explicitly static graph. Validate before issuing work. | Callbacks, credentials, mutable run state and database handles in a portable plan |
| Execution | The shared `graph_runtime.py` loop owns dispatch, streaming, routing, interrupt boundaries and final state. Bind capabilities and checkpoint scope in Victor. | A second execution loop for YAML, CLI, TUI or HTTP |
| Delivery | A host chooses a local call or an authorized service invocation. Accept a named operation and versioned data at remote boundaries. | Sending executable Python, unrestricted YAML, a provider key or a whole session across the boundary |

A concrete coding example is a review that reads 128 changed paths, checks
metadata, asks an agent about exceptions and waits for approval to publish.
Batch the pure metadata operation inside its existing step. Preserve the
agent call, tool policy, approval, checkpoint and publication as separate
boundaries. Never fuse user-authored nodes automatically. Even two seemingly
pure steps may have separate timeouts, events or cancellation points.

### What can be reused?

For repeated runs in one trusted scope, retain a compiled handle while the
owner guarantees a fixed definition and bindings. Resolve a mutable file
through the compiler cache on each request instead. A held handle cannot
notice an edit. Retire it on reload and let in-flight runs finish against
their original version. Never share a bound handle between tenants.

Distinguish source and reference **contents**, workflow name, compiler options,
ordering policy, node order, edges and callback bindings. Bypass reuse if a
registry or reference cannot be fingerprinted. Keep caches bounded. A file
edited without changing its timestamp and a new closure with the same name
must both miss. Allocate fresh inputs, run identity, cancellation and
checkpoint namespace for each new run. A cache hit cannot stand in for a
successful activity. An incompatible checkpoint must fail before dispatch.

### When is delegation cheaper?

Let `n` be item count, `d` the cost per dispatch and `b` the batch size.
For independent items, compare `n × d` with
`ceil(n / b) × d + conversion + copying + queue wait + merge` plus any
change in compute time. Include serialization, network and storage for a
remote call. A 10 ms round trip would dominate the measured 13 µs local
128-line transform. This is an illustrative delay. Measure the actual link.
An interactive request never waits for unrelated users to fill a batch.

| Requirement | Smallest execution path | Rejection case |
| --- | --- | --- |
| One cheap rule | Direct function, or one existing Victor node for the whole input | One graph invocation per row adds dispatch without independence. |
| Expensive pure batch | Profile Python first. Test 1, 8, 32, 128 and 512 items per call against one whole batch. Only move a stable CPU bottleneck to Rust after the gates below. | A native call per item or a faster isolated planner with unchanged user time. |
| Existing dynamic graph | Run Victor routing locally. Keep conditional paths, loops, Send, parallel merge rules, approvals and checkpoints. | A conditional path can skip an entire parent. A static barrier would wait forever. |
| Fixed prerequisites with Victor state | Explicit FEP-0051 order, serial callbacks, one planner. Python reference or optional Victor binding to `ctrlstep-graph = "=0.0.3"`. | Reject invalid plans before callbacks. Never switch to ordinary routing on an error. |
| Independent static JSON activities | Explicit optional `ctrlstep==0.0.3` `run_local` for up to 64 tasks, `max_attempts=1` per task and a positive host-provided `max_parallel`. | A pause or a second retry policy needs a different contract. |
| Future larger independent ready sets | Consider SDK Frontier or Morsels only for suitable dependency work with measured demand. One readiness owner. | Never layer another frontier over the same graph or convert a dynamic route implicitly. |
| Must outlive the caller | Explicit CtrlStep Client submission to a compatible 0.0.3 service. Use named, independently recoverable activities. | Network loss after submit leaves an unknown outcome. Reconcile the same operation key before any further action. |

For a future batch adapter, reserve slots from the host budget before issuing
work. Limit queued batches to one per slot and bound bytes separately. A
saturated host stops reading input. Track ready, issued and completed tasks
separately. Busy waits for capacity or a completion. Cancelled is terminal.
Only `None` signals a drained SDK frontier. Merge pure results by source
ordinal. On failure stop issuing, cancel and drain outstanding work and
discard partial output. Check cancellation between chunks. Never release a
successor on a partial batch, timeout, stale result or pause.

### Future framework adapters and durable effects

Register an allowlisted activity name and schema version with a local handler.
Pass bounded JSON input, direct parent outputs, an operation ID, attempt
identity, deadline and cancellation signal through the host context.
Represent exact decimals and large identifiers as strings. Each framework
maps its private state to a validated result projection. Victor must check
`success and not interrupted`. A paused approval remains in Victor until a
resume protocol exists. Deny unknown activities and capabilities before
dispatch. Use separate worker and operator credentials.

The outer owner alone retries. A stale lease must be unable to publish.
An external write needs a stable idempotency key and a way to look up its
outcome. Otherwise stop for reconciliation after an ambiguous completion.
Never replay effects after a binding error or fail over a submitted job to
local execution. A phone can disconnect after submission and later query
the same job. It cannot infer cancellation from disconnection.

## Dependency and performance qualification

Keep the current developer installation intact. First trace imports, then
isolate features, then test whether a smaller distribution is worth owning.
A deferred import can save startup time while leaving every installed byte.

| Candidate | Experiment and reason to reject a premature port |
| --- | --- |
| Graph import | Trace `victor.observability.pipeline.analyzers` and `victor.processing.native.tokenizer`. Defer XML and token setup to first use in an isolated trial. Measure first real use too. Keep plugin registration and error behavior intact. |
| Provider and web tooling | Test a separate minimal workflow install excluding provider SDKs, HTML/XML tooling and coding parsers. Verify the resolved closure. Preserve the full developer install and test every excluded capability with and without its extra. Provider I/O stays in Python. |
| Token counting | The existing Rust BPE path loads tiktoken ranks and has known whitespace differences. Require an independent rank source with distribution rights, exact budget parity including tabs and a net size win before retiring tiktoken. |
| Batch CPU work | Profile a production-sized pure transform. Reuse an existing Rust crate, expose one bounded PyO3 call per batch and release the interpreter only for measured multi-millisecond Rust-only work. Keep a typed reference and test malformed, oversized, cancelled and missing-wheel cases. |
| Standalone edge | Test the existing `victor-edge` target against the same required fixtures before expanding it. Audit Cargo features and linked size. A small executable with fewer capabilities proves no equivalence to Victor. |

Require a per-dependency removal record with importer, replacement, package
and transitive bytes removed, bytes added including assets and wheel,
fallback, owner and rollback. Count cold build time, wheel count, install
time and update bytes on each release target. Reject a separate profile
unless installed size falls ≥30% and compressed payload ≥20% versus a
matched bare install, with no extra required native wheel for ordinary use.
These margins pay for a second installation and test matrix.

Compare clean baseline and candidate on the same hardware, interpreter,
locked dependencies and inputs. Alternate order across at least 30 fresh
process pairs and 200 warm pairs per case. Measure import, CLI help and
version, time to first coding response with a fixed provider stub, a real
coding review replay, eight-node YAML, a 128-file review and a wide graph.
Split parse, compile, invoke, storage and network. Report p50/p95, throughput,
CPU, peak RSS, errors, retries, cancellations and selected backend. Keep
cold and warm results separate. Repeat across three runs. Record uncertainty
with paired 95% bootstrap intervals. Inconclusive results block rollout.

- Require identical outputs, events, checkpoint positions, failure handling
  and effect counts. Include CLI import guards, old and absent wheels, static
  and routing parity, malformed graphs and concurrent tenant isolation.
- For normal coding and routing, allow at most 5% p95, CPU or RSS increase
  and 5% throughput loss, using the adverse confidence bound. Require no new
  mandatory dependencies or eager SDK/service imports. The margin allows
  ordinary measurement variation without trading away coding responsiveness.
- Require ≥20% end-to-end p95 improvement or ≥25% sustained throughput gain
  at fixed concurrency for a new accelerator, with unchanged resource gates.
  A smaller win does not justify another native release obligation. Test
  portable release builds on supported Python, OS, architecture and baseline
  CPU combinations. Keep unqualified experiments out of defaults and remove
  failed paths before release. Restore the reference on subsequent runs only.

## Expansion decisions

A second useful recipe and observed repeat use justify testing a shared TUI
and touch editor with preview, permissions and versioned data. Demonstrate
a second agent framework on the same cancellation and projection tests
before advertising portability. Any Victor API work follows the
[agent-service tracker](victor-agent-service-plan.md).

Evaluate an n8n-style editor on authoring time and error rate for two real
recipes. Evaluate a Temporal migration only after crash, fencing, replay,
upgrade and deduplication tests on a long-running job. Evaluate an Airflow
migration separately with schedules, missed intervals, bounded backfills,
lineage and reruns. Require an operational cost comparison and a reversible
shadow trial without duplicate writes before moving a workload. None of
these comparisons is an MVP dependency.
