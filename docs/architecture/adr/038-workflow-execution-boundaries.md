# ADR-038 Workflow execution boundaries

> **Amended 2026-12-22 by [FEP-0052](https://github.com/anvai-labs/victor/blob/develop/feps/fep-0052-shared-rust-core.md).** State and approval decisions move to a shared
> Rust core. Callbacks, tools and I/O stay in the host.

Proposed on 2026-12-22. See [TD-30](../../roadmap.md#technical-debt-register),
the [specification and technical design](../workflow-execution-design.md)
and the [measurements](../workflow-execution-measurements.md).

## Context

An author chooses how to express work. A user chooses whether it must survive
a restart. Neither choice tells us how expensive the work is. A Python callback
can be a one-line calculation or a paid remote call. A YAML graph can route
conditionally or require all parents. A small device may have no connection.
Treating any of these choices as a request for a particular scheduler would
change behavior.

## Decision

Keep [one Victor graph executor](030-single-graph-execution-engine.md).
Separate authoring, planning, execution and durability at existing interfaces.
A service may invoke the same compiled workflow as the CLI. Keep the service
out of local imports and the service request out of a cached plan.

| Question | Decision and reason | Evidence that would change it |
| --- | --- | --- |
| Must every action be a graph? | Call a pure operation directly when there is no routing, approval or recovery to express. A graph can wrap the same operation once. | A second independent effect or a required approval introduces a meaningful boundary. |
| Should YAML be the common runtime format? | Parse YAML at ingress. Lower it and Python definitions into StateGraph. Preserve direct code graphs and closures. A YAML round trip loses callable identity. | A restricted data-only export may be useful for a second consumer with differential tests. |
| Can a prerequisite planner replace routing? | Keep FIFO routing by default. An unselected branch will never satisfy an all-parent join. Only explicitly static workflows can use a fixed order. | A separate proposal would have to specify dynamic skip, re-entry and merge semantics. |
| Should every step cross a native boundary? | Keep callbacks, tools, I/O, state and approvals in typed async Python. Cross once per measured batch of pure CPU work. Reuse the existing Rust workspace and PyO3. | Require an end-to-end win including conversion, install and release cost under the [native policy](../native-acceleration-strategy.md). |
| Should every workflow use a durable queue? | Foreground work can be discarded on exit. Existing checkpoints support local resume. A job that must finish after disconnection needs an explicit remote owner. | Require recovery tests and a user need for delayed or unattended work before offering remote submission. |

## Persistence and ownership

A bare StateGraph has no implicit durable store. The unified workflow compiler
normally uses memory checkpoints. The agentic graph can use
`ProjectDatabaseGraphCheckpointer` with workflow checkpoints enabled.
It writes to the project's SQLite database (`.victor/project.db`) in WAL mode.
A saved graph position does not confer a distributed task lease or undo an
external effect. Preserve those defaults and the current Python store.

For a durable outer job, use the published CtrlStep Client and a compatible
CtrlStep service with its own PostgreSQL database. Victor owns the activity
and its permitted result. CtrlStep owns admission, leases and outer retries.
No shared tables, dual writes or new Victor scheduler. A Victor checkpoint
identifier can be part of the activity's private recovery record.

Keep portable queries simple where semantics match. A queue claim using
PostgreSQL row locks and `SKIP LOCKED` cannot be reproduced by changing a
connection string in a single-writer SQLite store. SQLx driver selection and
Python SQLAlchemy dialects operate at different layers. Neither establishes
equivalent claim, fencing or recovery semantics. Add no SQLx or SQLAlchemy
dependency here. Require a second concrete store and the same crash and
concurrency tests before introducing another implementation of a store protocol.

## Consequences

Fast local tools remain usable without a service, CtrlStep Python installation
or native wheel. A service outage cannot silently move a submitted job to a
local worker. A held graph requires explicit lifetime and invalidation rules.
Multiple deployment profiles increase the compatibility matrix. Require a
measured reduction in installed bytes or runtime cost before supporting one.
Use [ADR-036](036-flag-graduation-defaults-policy.md) for default changes.
This proposal changes no defaults and grants no permission to migrate existing jobs.

## References

- [SQLite transaction semantics](https://www.sqlite.org/lang_transaction.html)
- [PostgreSQL locking clauses](https://www.postgresql.org/docs/current/sql-select.html)
- [SQLx Any](https://docs.rs/sqlx/latest/sqlx/any/) and [SQLAlchemy dialects](https://docs.sqlalchemy.org/en/20/dialects/)
