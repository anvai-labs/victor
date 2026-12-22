---
fep: "0052"
title: "Shared Rust core with thin hosts"
type: Standards Track
status: Accepted
created: 2026-12-22
modified: 2026-12-22
authors:
  - name: Victor contributors
reviewers: []
---

# FEP-0052 Shared Rust core with thin hosts

## Decision

Accepted on 2026-12-22. The sole maintainer reviewed the proposal point by point,
accepted it with the changes from an independent adversarial review, and
explicitly waived the rest of the normal 14-day review period for this proposal.
There was no full public comment window. The waiver does not change the
[FEP process](../docs/FEP_PROCESS.md). Acceptance authorizes implementation. It
does not claim a release, a measured result or a supported platform.

## Summary

Move the agent logic that every Victor host needs into one Rust crate,
`victor-core`. Each host stays thin and supplies its own I/O: Python for servers
and workstations, a native terminal app for laptops, and later mobile apps.
Victor then has one implementation of each decision rule rather than a Python
runtime and a separate edge runtime.

The core performs no I/O. It takes the current state and one input, and returns
the next state and the effects the host should perform. The Python layers are
separated first, before any code moves.

## Motivation

A base Python install measured 278 MiB, and `victor --help` took 1.8 s and
132 MiB of memory. The existing `victor-edge` binary measured about 4 MiB on
disk, started in under 10 ms and used about 4 MiB. Each figure comes from one
Linux x86-64 host. They compare a full framework with a minimal program, so they
show the room available rather than an expected result.

`victor-edge` is not a usable replacement today. It has its own loop and provider
client, and it logs tool calls without running them. Growing it separately would
create a second runtime. Budgets, stopping rules, retries and approvals would
then drift apart.

The Python loop cannot simply be translated either. Decisions, I/O, context
variables, global services and an untyped state dictionary are mixed together,
and the older loop bodies differ from the default StateGraph path.

## Proposed Change

### One core, several hosts

| Part | Owner |
| --- | --- |
| Loop state, turn decisions, budgets, stopping, retry and tool policy | `victor-core` |
| Wire events, approvals and effect types | `victor-protocol` |
| Chat message types and provider transport | Sandhi crates |
| Plugins, verticals, embeddings, code graph, teams, HTTP API, evaluation | Python host |
| Terminal UI, local tools, local sessions, keychain | Laptop host |
| Native screens, OS-permitted tools, remote sessions | Mobile host |

### The boundary

The core exposes a pure step function.

```text
step(LoopState, Input, RunConfig) -> (LoopState, [Effect])
```

Every effect has a stable ID, and every result names it. Several effects may be
outstanding, and results may arrive in any order.

| | Kinds |
| --- | --- |
| Effects | call model, run tool, request approval, evaluate (verifier, judge or classifier), compact, delegate, set timer, cancel effect, save checkpoint, emit event, finish |
| Inputs | user message, effect result, partial failure, stream progress, approval answer, timer expiry, cancellation, clock reading |

- **Streaming.** Hosts batch stream deltas. The core owns the cutoff rule, such as
  stopping repeated text, through a separate incremental stream state. The full
  `LoopState` does not cross the boundary for each token.
- **Tool hooks.** Python hooks run in the host before a tool effect executes.
  Changed arguments return to the core for policy and approval again.
- **Time.** Deadlines are stored as remaining active time, because a process clock
  means nothing after a resume elsewhere. Approval expiry uses wall-clock time.
- **Graphs.** StateGraph remains the only graph engine
  ([ADR-030](../docs/architecture/adr/030-single-graph-execution-engine.md)). In
  the Python host, graph nodes call `step`. The core does not traverse graphs.

Rules for the crate:

- It has no PyO3, async runtime, network, database or file dependency, and does
  not use clocks, threads or randomness.
- Of the Sandhi crates it may depend on `sandhi-core` only, never `sandhi-dialect`
  or `sandhi-providers`. CI checks the full transitive dependency tree.
- `RunConfig` is fixed when a run starts and is saved with the state, without
  secrets. No flag is read during a run.
- An approval is an explicit effect and input. It is never an exception.
- A host reports an uncertain effect as uncertain. The core never repeats an
  effect because of a boundary error.

### Saved state

- `LoopState` is versioned. Each release reads state written by at least the
  previous two minor releases and migrates it forward, so a run waiting for
  approval survives an upgrade.
- State from a newer version is refused and left unchanged.
- During rollout, Python and Rust read and write the same format.
- `LoopState` replaces `AgenticLoopStateModel` as the checkpoint payload. There is
  no second store.
- Sandhi types are wrapped in Victor's own version, because some reject unknown
  fields.

### One implementation of each rule

The current policy keeps a Python version of every native operation. For code in
`victor-core` that would preserve the duplication this proposal removes. Each unit
moves through these stages instead:

1. Python and Rust pass the same recorded fixtures.
2. Python decides while Rust runs beside it. Mismatches are counted without
   recording content. This is safe because these functions have no effects.
3. Rust becomes the default, with a setting to go back.
4. The Python version is deleted after both of these:
   - one full release with Rust as the default
   - no unexplained mismatch over at least 200 recorded real sessions that cover
     streaming, parallel tools, cancellation, approval resume and compaction

Recordings stay on the machine that made them. They are not committed or uploaded.

### Making the native package required

Wheels currently cover CPython 3.12 and 3.13 on Linux x64 and arm64 (glibc),
macOS arm64 and Windows x64. There is no source distribution. Requiring the
package today would break every other install, even with a Rust toolchain.

Before it becomes required, and before the first deletion, Victor must:

- publish wheels for every Python version it declares support for
- publish musl wheels for Linux x64 and arm64
- publish a source distribution
- pin a compatible core version range, and fail at startup if the pair does not match

Other native modules, such as code graph extraction, keep the existing policy.

## Decisions this replaces

Accepting this FEP makes these specific changes. The rest of each document stands.

| Document | Current position | Change |
| --- | --- | --- |
| [ADR-016](../docs/architecture/adr/016-distribution-packaging-strategy.md) (Proposed) | Docker is the primary packaged artifact, uv the recommended CLI install, and frozen Python binaries the fallback for hosts without Python. | All three stay for the full framework. A native binary becomes the primary artifact for laptops and handhelds. ADR-016 objected to freezing Python, plugins and ML packages into one file. This binary contains none of them. |
| [ADR-038](../docs/architecture/adr/038-workflow-execution-boundaries.md) (Proposed) | State and approvals stay in Python. Local tools stay usable without a native wheel. | Approval and state decisions move to the core. Callbacks, tools and I/O stay in the host. The Python host needs the native package once it is required. |
| [Native acceleration strategy](../docs/architecture/native-acceleration-strategy.md) and the matching rules in `CLAUDE.md` and `AGENTS.md` | Orchestration stays in Python. Native paths need a 2x gain and a Python reference. | `victor-core` is justified by having one implementation across hosts and by footprint, not by speed. It is exempt from the speed thresholds and the permanent Python reference. All other native code follows the current rules. |
| [Agent-service technology](../docs/architecture/victor-agent-service-technology.md) | Python owns the service and orchestration. No whole-stack rewrite. | The service, API and coordination stay in Python. The per-turn decisions they call move to the core. |
| [FEP-0010](fep-0010-shared-protocol-crate.md) (Draft) | `victor-protocol` owns message types. Two execution engines are acceptable. | Sandhi's chat types become canonical. `victor-protocol` keeps Victor's own types, which needs a breaking release of the published crate. One engine replaces two. |

## Benefits

- A rule is fixed once and behaves the same on every host.
- Recorded sessions replay against the core without a model or network.
- Laptops get a small binary that starts quickly and needs no Python.
- Separating the layers helps the Python host even if later phases stop.

## Drawbacks and Alternatives

- **Required native package.** It adds release work and wheel builds. Platforms
  without a wheel need a Rust toolchain to install Victor.
- **Contributors need Rust** to change a core rule.
- **Risk in the loop.** It is the most sensitive code in Victor. The staged
  rollout reduces that risk but does not remove it.
- **Plugins.** Python plugins do not run in the laptop app. MCP is the planned
  route for extending it, after the first release.
- **Coupling.** Victor's message format follows Sandhi's release schedule.

| Alternative | Why not |
| --- | --- |
| Keep Python and edge runtimes separate | Two implementations of every rule, and the edge one is already behind |
| Freeze Python into a binary | Still ships the interpreter and dependencies. The existing frozen builds serve hosts without Python |
| Rewrite everything in Rust | Discards the plugin ecosystem and working service code for little benefit |
| Embed Python in the native app | Brings back the size and startup cost |

## Implementation Plan

1. **Separate the layers in Python.** Settle the differences between the loop
   executors, add a typed `LoopState` and a fixed `RunConfig`, put decisions
   behind one pure function, and record fixtures.
2. **Build the core.** Create the crate, move shared native helpers out of the
   Python bindings, port the decisions, then the step function.
3. **Laptop app.** Rebuild `victor-edge` on the core with streaming, real tools,
   approvals on by default and its own session store.
4. **Mobile.** Start after the laptop app ships and the
   [FEP-0039](fep-0039-unified-agent-service-api.md) session API supports remote
   sessions, approval replies and event resume.

Phase 1 does not depend on accepting this FEP, except for changes to public
framework APIs. Phases 2 to 4 do.

## Migration Path

Python users keep the same API. The native package becomes a normal dependency
and installs with Victor on supported platforms. Each rule has a setting to
return to Python for one release.

The laptop app does not write to an existing `.victor/project.db`. It has its own
store and can import and export conversations.

## Compatibility

- Public framework APIs, YAML workflows, plugins and verticals do not change.
- Saved state follows the rules above. An unknown version is refused, not guessed.
- Wire events change only by addition.

## Acceptance Criteria

- The core builds without PyO3, async, network, database or file dependencies.
- Python and Rust produce the same decisions and effects for every recorded
  fixture and for randomized input, including malformed and non-ASCII text.
  Regular expressions and Unicode normalization have their own fixtures.
- No mismatch appears across the full test suite, and the 200-session gate above
  is met before each deletion.
- A clean install works on every supported platform and Python version before the
  package becomes required.
- State saved by each of the previous two minor releases resumes correctly.
- The laptop app passes the same fixtures and refuses unapproved writes, shell
  commands and paths outside the workspace.
- Proposed laptop limits, checked on release builds: 15 MiB stripped binary,
  100 ms to the first prompt and 40 MiB idle memory.

## Unresolved Questions

- Should the laptop app keep the `victor-edge` name? Decide before its first release.
- How are the laptop binary's signatures and updates handled? Decide before its
  first release.
- Can the TLS stack used by Sandhi be cross-compiled for iOS and Android without
  a separate transport?

## Review Process

See the decision at the top of this document.

## References

- [ADR-030 on the shared execution engine](../docs/architecture/adr/030-single-graph-execution-engine.md)
- [FEP-0044 immutable run policy snapshot](fep-0044-immutable-run-policy-snapshot.md)
- [FEP-0050 durable turn records](fep-0050-durable-turn-records-and-single-turn-evaluation.md)
