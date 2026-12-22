---
fep: "0051"
title: "Static workflow prerequisite order"
type: Standards Track
status: Accepted
created: 2026-12-21
modified: 2026-12-22
authors:
  - name: Victor contributors
reviewers: []
---

# FEP-0051 Static workflow prerequisite order

## Decision

Accepted on 2026-12-22. The sole maintainer accepted this design with the changes
from an independent adversarial review, which are included in this revision. The
maintainer also explicitly waived the rest of the normal 14-day review period for
this proposal, so there was no full public comment window. The waiver does not
change the [FEP process](../docs/FEP_PROCESS.md). Acceptance authorizes
implementation. It does not claim a release.

## Summary

Victor workflows use edges to route execution. When two paths converge,
the first path to reach a node can enqueue it while another path is
still producing data. This proposal gives authors a way to require every
declared parent to finish successfully before a node can run. It applies
to a whole graph with a single entry point and a fixed set of dependencies.

An author opts in when compiling a StateGraph or defining a Python or
YAML workflow. Victor checks the graph once, computes a deterministic
serial order and uses its existing execution loop for callbacks, errors,
checkpoints and human approval. Planning is implemented in Python and needs
no native extension, service or additional worker process.

Existing workflows keep their routing rules. Node-level `needs` and `depends_on`,
which Victor has always ignored, produce a warning in ordinary mode for one
release and an error after that. They are an error immediately when
`all_predecessors` is true.

## Motivation

In [ADR-030](../docs/architecture/adr/030-single-graph-execution-engine.md),
ordinary outgoing edges enqueue successors in breadth-first order. With
`a → b,c`, `b → d`, `c → e`, `e → d`, this runs `a,b,c,d,e`. A report
at d may require the result from e. Let the author request `a,b,c,e,d`
explicitly while retaining existing behavior for all existing workflows.

A local survey of 42 first-party vertical YAML workflows found a median
of eight nodes and 20 explicit parallel groups. None had a multi-target
`next` list, so this is a correctness tool for future authors rather than a fix
for bundled workflows. The reason to adopt static order is correctness at a join.
The routing snapshot optimization shipped separately.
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
`next` list. Node-level `needs` and `depends_on` are rejected in this mode and
warn in ordinary mode for one release. Service-level `depends_on` remains valid.

`all_predecessors` is valid only under `execution`. Elsewhere it is an error,
because it would silently leave the old order in place. Unknown `execution`
keys warn.

Bound static planning to 65,536 nodes and 1,048,576 edges per graph. Require one reachable acyclic
graph with a single entry. Reject duplicate IDs, repeated dependencies,
unknown nodes, conditional edges, dynamic Send, nested subgraphs and explicit parallel
groups before invoking a callback. Nested approvals need a separate
resume contract. Node names must be valid Unicode. StateGraph END terminates its branch. Use an empty
list of successors for a leaf in YAML and WorkflowDefinition. Initialize
a FIFO with the entry and append newly released nodes in node declaration
order. Execute one node at a time through the existing shared invoke and
stream loop. Stop on failure or cancellation. Keep checkpoint boundaries,
interrupts, and iteration limits. A plan with more nodes left than the effective
iteration limit is rejected before the first callback. So is an interrupt that
names an unknown node, since a misspelled approval gate would never fire.

Static mode stops on any node failure. This includes transform and team failures
that ordinary mode may record and continue past. An explicit
`continue_on_error: true` on a YAML team step is an error in this mode. A Python
`TeamStepWorkflow` defaults to true and cannot show whether an author chose it,
so there the setting is ignored.

A checkpoint records a format version, the plan position and a digest of the
completed nodes. The digest is SHA-256 over the bytes `victor-static-plan-v1`
followed by each completed node name in order, as an 8-byte big-endian length and
its UTF-8 bytes. Resume is allowed only if the new plan begins with the same
completed nodes. Later nodes may differ. If an edit inserts a node ahead of a
paused one, the inserted node runs and the pause applies again. Adding a node to
a finished thread's workflow runs only that node on the next resume. Explicit
start overrides and replay by node are rejected.

Resume a paused thread with `compiled.invoke(None, thread_id=...)`. This works on
a compiled StateGraph and on the wrapper from `UnifiedWorkflowCompiler`.
Resuming after a failure or cancellation runs the interrupted node again. With
sparse checkpoints, completed nodes since the last checkpoint also run again.
Effects must be safe to repeat. An approval already given is not requested again.

This mode does not add approval pauses. `UnifiedWorkflowCompiler` pauses at human
approval nodes. `StateGraphExecutor` pauses only at the nodes listed in its
`interrupt_nodes` setting, in both modes.

An interrupted result can have `success=True`. Callers must also check
`interrupted` before treating that result as complete. An interrupt before
a node resumes at that node. An interrupt after a node resumes at the
next planned node. A terminal checkpoint resumes at END.

Cache entries for definitions must distinguish both the policy and node
declaration order. The structural StateGraph cache lacks those fields,
so a static compilation bypasses that cache. The public graph schema
continues to describe the author's edges.

Cache keys for YAML include file contents, referenced files, environment values
and callback identity. Recompiling an unchanged workflow with the same callbacks
returns the same graph while its cache entry lives, so threads paused in its
in-memory checkpointer are kept. Bypass caching when a reliable fingerprint is
unavailable. A retained compiled handle represents one fixed revision.
Recompile on reload. Never share a bound graph across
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

A per-node "wait for all" join would be a smaller change to write. But if a
conditional branch is not taken, the join never fires. Avoiding that needs skip,
deadlock and re-entry rules that would be hard to change later. A whole-graph
mode over fixed edges needs none of them.

A native planner was prototyped and removed. It saved about 2.3% at 1,024 nodes
on one host, below the project's threshold for native code.
A separate scheduler would duplicate cancellation, interrupt and
checkpoint rules and require a contract for concurrent writes to state.

## Implementation Plan

After acceptance, first pin the routing regressions and the static order
contract in the framework and workflow test suites. Then add definition
and YAML translation. Validate checkpoint recovery against memory and durable
stores.

Compile the prerequisite lists once by simulating successful completions in a
temporary frontier. Only a successful node advances the run. Keep the plan
separate from the declared graph. The planner does no I/O and calls no user code,
so it can move to a shared native core later without changing this contract.

Test malformed graphs, unequal joins, declaration order, failure, cancellation,
sparse and full checkpoint resume and ordinary routing.
A future concurrent scheduler
would need separate capacity, state merging, attempt and cancellation
contracts. It is outside this proposal.

## Migration Path

Ordinary workflows keep running. Remove node-level dependency fields before the
release that makes them errors. For a fixed dependency graph, remove
those fields, set the execution flag and spell out each parent's
outgoing edges. Use an empty list for a leaf. Start a new thread when
changing a saved workflow's execution policy or its completed steps.

## Compatibility

Conditional routing, loops, dynamic Send, approval handling and explicit
parallel join policies remain available in routing mode. The legacy
WorkflowDefinitionCompiler directs static callers to UnifiedWorkflowCompiler.

Finish or discard paused static threads before moving to a Victor version older
than this feature. Older versions do not understand the plan. Checkpoints use a
form that releases with sequential fan-out frontiers refuse before running a
node. This was confirmed with 0.35.1, which stops with `KeyError: 'pending_nodes'`.
Versions older than that frontier could ignore the plan and skip prerequisites
while reporting success.

Victor promises that every parent runs before its dependents. The order of nodes
that do not depend on each other may change between versions. If it does, a thread
whose completed nodes no longer match is refused rather than resumed.

## Unresolved Questions

Should a future YAML syntax allow incoming dependencies? That would
require rules for mixed declarations.

## Acceptance Criteria

- The planner produces valid orders and rejects cycles and repeated dependencies.
- The asymmetric join runs once after both parents. Failure or cancellation
  blocks downstream callbacks.
- Ordinary routing regressions, including unselected branches, still pass.
- Interrupts resume at the correct boundary. Incompatible orders and
  inconsistent checkpoint positions fail before dispatch.
- Changing source bytes with unchanged timestamps, reordering declarations
  or replacing a same-named callback cannot reuse incompatible bindings.
- Node-level dependency fields warn in ordinary mode and fail in static mode.
- A misplaced switch, an unknown interrupt node and a plan over the iteration
  limit all fail before any callback.
- Resume accepts edits to later steps and rejects edits to completed ones.
- Ordinary coding and routing need no extra service or new base dependency.

## Review Process

See the decision at the top of this document.

## References

- [ADR-030 on the shared execution engine](../docs/architecture/adr/030-single-graph-execution-engine.md)
- [Native acceleration strategy](../docs/architecture/native-acceleration-strategy.md)
