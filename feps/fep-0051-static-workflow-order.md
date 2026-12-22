---
fep: "0051"
title: "Static workflow prerequisite order"
type: Standards Track
status: Draft
created: 2026-12-21
modified: 2026-12-22
authors:
  - name: Victor contributors
reviewers: []
---

# FEP-0051 Static workflow prerequisite order

## Summary

Victor workflows use edges to route execution. When two paths converge,
the first path to reach a node can enqueue it while another path is
still producing data. This proposal gives authors a way to require every
declared parent to finish successfully before a node can run. It applies
to a whole graph with a single entry point and a fixed set of dependencies.

An author opts in when compiling a StateGraph or defining a Python or
YAML workflow. Victor checks the graph once, computes a deterministic
serial order and uses its existing execution loop for callbacks, errors,
checkpoints and human approval. The same workflow can run on a Python
installation with or without the optional native extension. No service
or additional worker process is required.

Existing workflows keep their routing rules. One validation change affects
both modes. Authors who have used unsupported node-level dependency fields
will get actionable errors so that a misspelled or misplaced prerequisite
cannot silently allow work to proceed.

## Motivation

In [ADR-030](../docs/architecture/adr/030-single-graph-execution-engine.md),
ordinary outgoing edges enqueue successors in breadth-first order. With
`a → b,c`, `b → d`, `c → e`, `e → d`, this runs `a,b,c,d,e`. A report
at d may require the result from e. Let the author request `a,b,c,e,d`
explicitly while retaining existing behavior for all existing workflows.

A local survey of 42 first-party vertical YAML workflows found a median
of eight nodes and 20 explicit parallel groups. None had a multi-target
`next` list. A synthetic 1,024-node wide Python graph took 38.7 ms per
warm invocation on one development host with events and checkpoints off.
Sorting the visited set consumed 27 of 48 profiled milliseconds. Skipping
unused snapshots and indexing pending nodes brought the median to 3.5 ms.
The same approach on a 24-node YAML transform graph with memory checkpoints
measured 2.8 ms both ways. Optimize this Python path independently and
keep native planning optional. These synthetic results do not predict
service latency.

The [paired measurements](../docs/architecture/workflow-execution-measurements.md)
put the benefit in perspective. At 1,024 nodes the optional planner reduced
median compile plus invoke by about 2.3% on one host. Invocation alone was
essentially unchanged. Reusing a compiled graph avoids paying for the plan
on every call. The reason to adopt static order is correctness at a join.
The [execution design](../docs/architecture/workflow-execution-design.md)
evaluates batching, packaging and service boundaries separately. Accepting
this proposal does not authorize those changes.

## Proposed Change

Use `graph.compile(all_predecessors=True)` on Python StateGraph or set
`all_predecessors=True` on a Python WorkflowDefinition. A YAML example follows.

```yaml
workflows:
  report:
    execution: {all_predecessors: true}
    nodes:
      - {id: a, type: transform, transform: "step = 'a'", next: [b, c]}
      - {id: b, type: transform, transform: "step = 'b'", next: [d]}
      - {id: c, type: transform, transform: "step = 'c'", next: [e]}
      - {id: e, type: transform, transform: "step = 'e'", next: [d]}
      - {id: d, type: transform, transform: "step = 'd'", next: []}
```

In this mode YAML uses only declared edges, with no implicit chaining.
Declare a prerequisite by putting the dependent in its predecessor's
`next` list. Victor previously ignored node-level `needs` and `depends_on`.
Reject those unsupported fields in both modes to avoid silently ignoring
a dependency. Service-level `depends_on` remains valid.

Bound static planning to 65,536 nodes and 1,048,576 edges per graph. Require one reachable acyclic
graph with a single entry. Reject duplicate IDs, repeated dependencies,
unknown nodes, conditional edges, dynamic Send, nested subgraphs and explicit parallel
groups before invoking a callback. Nested approvals need a separate
resume contract. StateGraph END terminates its branch. Use an empty
list of successors for a leaf in YAML and WorkflowDefinition. Initialize
a FIFO with the entry and append newly released nodes in node declaration
order. Execute one node at a time through the existing shared invoke and
stream loop. Stop on failure or cancellation. Keep checkpoint boundaries,
interrupts, and iteration limits. Bind checkpoints to the compiled order
and reject incompatible resumes or any explicit start override. Resume a paused thread with
`compiled.invoke(None, thread_id=...)` on the compiled StateGraph.
An interrupted result can have `success=True`. Callers must also check
`interrupted` before treating that result as complete. An interrupt before
a node resumes at that node. An interrupt after a node resumes at the
next planned node. A terminal checkpoint resumes at END.

Cache entries for definitions must distinguish both the policy and node
declaration order. The structural StateGraph cache lacks those fields,
so a static compilation bypasses that cache. The public graph schema
continues to describe the author's edges.

For mutable YAML, check the file and referenced contents before reusing a
compiled graph. Bypass caching when a caller supplies custom registries or
a reliable fingerprint is unavailable. A retained compiled handle represents
one fixed revision. Recompile on reload. Never share a bound graph across
trust boundaries.

## Benefits

A report that consumes two validations can rely on both results being
available even if one validation grows an extra step. The author can
keep each validation path readable without manually maintaining a single
chain spanning unrelated steps. A failed transform prevents the report
from running. A paused approval gives the operator the same opportunity
to inspect and resume the workflow as in other StateGraph runs.

A deterministic order also gives a useful comparison point for tests,
traces and checkpoint compatibility across installations. Keeping the
plan in the compiled graph lets repeated invocations share the ordering
work while keeping each invocation's state and progress separate.

## Drawbacks and Alternatives

The serial plan may leave independent tasks waiting for one another.
For a known group of parallel actions, Victor already supports explicit
parallel nodes with their own join and merge policies. Replacing routing
globally with dependency counting would cause conditional workflows to
wait on branches that were never selected. Inferring dependencies from
state keys would also miss callbacks with implicit inputs.

A Python planner alone is sufficient for small graphs and avoids a new
crate dependency. An optional native adapter adds wheel qualification
cost and must demonstrate a measured benefit at the intended scale.
A separate scheduler would duplicate cancellation, interrupt and
checkpoint rules and require a contract for concurrent writes to state.

## Implementation Plan

After acceptance, first pin the routing regressions and the static order
contract in the framework and workflow test suites. Then add definition
and YAML translation and qualify both planner paths before enabling
native dispatch. Validate checkpoint recovery against memory and durable
stores. Keep the routing snapshot optimization independently measurable.

Compile bounded integer prerequisite lists once using the optional
`victor_native` PyO3 extension and `ctrlstep-graph = "=0.0.3"`. Simulate
successful completions in a temporary frontier to derive a serial plan.
Only Python dispatches user code, and only a successful node advances the
run. Keep the plan separate from the declared graph. A typed Python
implementation serves missing or outdated wheels and supports differential
testing. Start with Python for typical small workflows. To request native planning,
call `set_accelerator_preference("workflow_order", "rust")` from
`victor.processing.native.accelerator`. Record the selected backend.
Never retry execution on an FFI error.

Test malformed graphs, unequal joins, declaration order, failure, cancellation,
sparse and full checkpoint resume, legacy BFS, and optional wheel parity.
Run `python -m scripts.benchmark_workflow_order` to measure compilation separately from invocation, including CPU and memory
on small workflows and wide synthetic graphs. A future concurrent scheduler
would need separate capacity, state merging, attempt and cancellation
contracts. It is outside this proposal.

## Migration Path

Leave routing workflows unchanged unless they contain unsupported
node-level dependency fields. For a fixed dependency graph, remove
those fields, set the execution flag and spell out each parent's
outgoing edges. Use an empty list for a leaf. Start a new thread when
changing a saved workflow's execution policy or serial order.

## Compatibility

Conditional routing, loops, dynamic Send, approval handling and explicit
parallel join policies remain available in routing mode. The legacy
WorkflowDefinitionCompiler directs static callers to UnifiedWorkflowCompiler.
Existing native wheels without the planner symbol use the Python path.
CtrlStep owns its graph library, SDK and releases. Victor owns workflow
translation, callback dispatch and checkpoint policy.

## Unresolved Questions

Should a future YAML syntax allow incoming dependencies? That would
require rules for mixed declarations. How should a durable activity
resume a paused approval? The optional CtrlStep 0.0.3 activity example
allows one attempt and treats a pause as incomplete. The SDK owns
publication, and only the selected result fields leave the worker.

## Acceptance Criteria

- Both planners agree on valid orders and reject cycles and repeated dependencies.
- The asymmetric join runs once after both parents. Failure or cancellation
  blocks downstream callbacks.
- Ordinary routing regressions, including unselected branches, still pass.
- Interrupts resume at the correct boundary. Incompatible orders and
  inconsistent checkpoint positions fail before dispatch.
- Changing source bytes with unchanged timestamps, reordering declarations
  or replacing a same-named callback cannot reuse incompatible bindings.
- Verify that ordinary coding and routing need no CtrlStep SDK import,
  extra service, native wheel or new base dependency.
- Record complete execution and planning measurements and installed-wheel
  parity on supported targets before merging native changes.

## Review Process

Draft submitted for maintainer discussion under the
[FEP process](../docs/FEP_PROCESS.md). Acceptance requires the review
period and maintainer consensus.

## References

- [ADR-030 on the shared execution engine](../docs/architecture/adr/030-single-graph-execution-engine.md)
- [Native acceleration strategy](../docs/architecture/native-acceleration-strategy.md)
- [CtrlStep graph crate](https://crates.io/crates/ctrlstep-graph/0.0.3)
