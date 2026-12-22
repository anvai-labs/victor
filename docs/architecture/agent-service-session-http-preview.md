# Ephemeral session HTTP contract preview

**Review-only, unmounted.** The [OpenAPI preview](contracts/session-http-preview.openapi.yaml)
is a candidate binding under [FEP-0039 S1–S4](https://github.com/anvai-labs/victor/blob/develop/feps/fep-0039-unified-agent-service-api.md#session-decision-record)
and [proposed ADR-034](adr/034-canonical-session-ownership-and-bounded-admission.md).
It is not the server's OpenAPI, a code-generation input, or approval to expose a
route. The FEP remains Review, its accepted directions are unchanged, and VAS
status and assignments stay in the [tracker](victor-agent-service-plan.md).

## Derive the smallest useful binding

A credential identifies a verified principal, not its workspace grant. A
session is a scoped runtime, not a connection, turn, or durable run. Turn and
reset contend for one mutation owner. A response can be lost after an effect;
neither a request ID, EOF, nor the ability to reconnect proves what happened.
Use server-resolved ownership, fail-closed admission and explicit unknowns
before adding transport conveniences.

Today core `/chat` and `/conversation/reset` address one sticky shared runtime;
web `/chat/stream` and `/ws` address an exact **legacy** namespace. Core chat
may return `202` for an existing pause. Neither surface defines versioned
session readiness, idempotency, or hosted scope. Keep both byte-compatible.
The new design should use the existing framework and store owners via canonical
`victor serve` composition, not a second coordinator or a web-to-core HTTP hop.
All adapters sharing a runtime must share its mutation owner. Do not bind a
legacy queued adapter to the same state if it can bypass versioned admission.

## Wire candidates

All candidates live under `/v1/workspaces/{workspace_id}/sessions`. Here
`workspace_id` is an unambiguous server-issued reference in the configured
service, not a filesystem path. Resolve its tenant server-side with the
verified principal and current complete grant; a session lookup is exact to that
scope. Re-authorize per operation and before protected delivery under the
existing freshness design. Never take identity, provider credentials, grants,
or arbitrary tool/model policy from request JSON. `definition_id` selects an
operator-approved definition; creation pins its resolved revision, and a pin
cannot preserve authority after revocation.

| Operation | Success | Necessary condition |
| --- | --- | --- |
| `POST` collection | `201` + `Location` + session metadata | A reserved slot became ready. No provisional client or `202`. |
| `GET /{session_id}` | `200` + session metadata | Read-only check of exact scope, no mutation claim, transcript or replay. |
| `POST /{session_id}/turns` | `200 text/event-stream` | Mutation claim acquired before headers, not a completed turn or durable acknowledgement. |
| `POST /{session_id}/reset` | `200` + updated session metadata | Same claim as turn admission, held through reset commit or abort. Reset preserves scope and pinned definition. |
| `DELETE /{session_id}` | `204` | Authorized close revoked new use and confirmed local cleanup. Not cancellation/rollback evidence for an external effect. |

Use a fixed RFC 9457-shaped JSON problem for pre-header failures, with a code
and status bound in the schema. Use generic titles with no internal detail or
resource hints. A missing or invalid credential returns `401`; a missing,
foreign, expired, draining, or unauthorized session returns the same `404`
`session_unavailable`. Create uses `target_unavailable` for a missing or denied
workspace/definition, without distinguishing them. Once authorized, a held
mutation claim returns `409 session_busy`; uncertain state requiring
reconciliation returns `409 session_reconciliation_required`. Capacity refusal
on create is `429 capacity_exhausted` and starts no client. Failed required
capabilities use `503 service_unavailable`, never downgrade to legacy or to a
weaker credential. Normalize input failures into the declared problem shape,
not the framework's legacy validation payload. Do not echo inputs or add problem
extensions without schema review. The approved auth binding must specify the
`401` challenge. Authenticate before application validation (a generic
infrastructure size rejection does not inspect scope); on create resolve and
authorize the target before consulting capacity. A service-wide outage may
fail independently of the supplied ID; object-specific errors, including a
runtime dependency failure, never precede the authorized scope lookup. Return `Cache-Control: no-store`
for protected responses.

### Atomic admission and stale intent

For a valid mutation, check authorization and visibility before exposing any
state-specific error. In one ownership transition: deny busy or unreconciled
state, compare `expected_revision` (mismatch: `409 session_changed`), then claim
and advance the revision. Re-evaluate current authorization at required effect
boundaries. A rejected request neither changes the revision nor starts work.
A revision is an opaque equality guard, not an HTTP representation ETag, not an
identity credential and not a record of who completed a mutation. Advance it
again before handing the session back as ready: a token read during a busy turn
cannot submit against a transcript that changed during the turn. Release the
claim only after owned execution or reset drains and the state permits a new
mutation. The admission task owns the claim until it transfers ownership to the
response sender; cancellation before transfer or failed first send must drain
or abandon the unstarted claim, exactly once. Socket closure or a cancellation
acknowledgement is not release.

No ephemeral idempotency is implied by a request/correlation ID. Reject
`Idempotency-Key` on these mutation routes rather than suggesting a durable
guarantee. After a lost response, show the caller uncertainty, fetch authorized
metadata when possible, and require explicit intent for a new mutation; never
automatically fetch a new revision and replay. A lost create response can leave
an unreachable idle session until bounded retirement; no proof of its creation
or a duplicate-safe retry is promised. Durable key binding and recovery remain
VAS-07, not a field or fallback on this path.

At the preview limit, bound raw JSON (candidate ceiling 256 KiB) before parsing
and decoded messages (32 KiB UTF-8, matching the existing web default) separately;
JSON Schema's `maxLength` counts characters, not bytes. Exact limits and their
configuration require a separate review. Only a plain user message is accepted;
no synthetic system/user/assistant transcript or arbitrary mode override.
Strict request fields are intentional; revising the schema must be reviewed for
consumer compatibility.

### Retirement, streaming and later bindings

Authorize close separately from turn/reset. The initiating `DELETE` takes
ownership of the drain while the session is visible, atomically revokes **new**
read/attach/admit, and requests cooperative stop of any active turn. The existing
turn sender still owns its iterator and must stop protected delivery; the exact
terminal behavior is a separate SSE review. A draining session is not a visible
`Session.state`: all subsequent accesses, including another `DELETE`, get the
same `404` as absence. Only the original accepted close request can return its
`204` or `503 close_unconfirmed`, subject to current authorization. A lost
`DELETE` reply cannot be reconstructed from a later `404`.

Require configured finite admission, turn and response-write/drain budgets
before exposure. Expiry stops accepting work and requests cancellation; it is
not proof of quiescence. Retain the slot if local cleanup remains unconfirmed,
report quarantine to operators and refuse additional admission when the bound
is exhausted. Qualify a reachable stop/reclamation path for the supported
profile (proven local termination, or separately qualified isolation); refuse to
advertise the capability if that bound cannot be met. Do not trade safety for
availability by recycling a timed-out slot. Work and close happen outside the
store lock. Restart invalidates process-local attachments, and does not prove
old execution stopped or settle uncertain external effects. A returned local
slot never clears a durable conversation's recorded claim.

This is a **pre-header HTTP** preview. The current typed event/terminal owner in
`victor/framework/wire_events.py` is the starting point, not proof that today's
stream semantics qualify this route. VAS-04/10 must specify the versioned
terminal and observation/replay grammar and prove that an error after headers,
disconnect, or malformed terminal cannot be converted into another HTTP status
or success. For an observed disconnect, drain owned ephemeral work cooperatively;
a provider that does not stop is not falsely settled. If an effect required for
safe mutation is uncertain, retain the appropriate refusal state until the
existing policy/effect owner reconciles it. This draft adds no reconciliation,
stream replay, or remote provider cancellation endpoint. Qualify read-only
or otherwise safely bounded definitions first; refuse a profile that requires
unqualified durability or effect recovery rather than promise it opportunistically.
A durable approval pause is not an ephemeral `202`; if an unsupported pause
arises, do not auto-approve or claim a successful turn.

The OpenAPI credential alternatives are detailed in the [native authentication
preview](agent-service-session-auth-preview.md). They require a verified,
explicit profile and exactly one credential, not bearer fallback, browser
credentials, or local guest mode. VAS-05 still gates approval and exposure. Use authenticated, exact
scope lookup first; introduce a non-authorizing reconnect handle only after a
client need is demonstrated. No legacy token exchange. Do not register canonical
WebSocket mutations before their correlation, authorization-before-delivery and
no-effect conflict mapping to this same owner are reviewed. Existing WS
compatibility routes remain unchanged. VAS-07 owns durable admission and status;
VAS-08/09/15 own consumer parity, SDK generation and migration separately.

## Experiments that changed the candidate

Run `python -m pytest tests/unit/scripts/test_session_http_preview.py -q`.
The experiments use stock FastAPI/ASGI, the existing response class or store, or a
minimal counterexample. The idle-store probe is legacy characterization, so a
future policy change must update that observation deliberately. They are not an implementation of the OpenAPI file.

| Question | Observation | Design consequence |
| --- | --- | --- |
| Can we arbitrate the turn in the SSE body? | With the real `ChatSSEResponse`, a late `409` retains on-wire `200`; the pre-header variant returns `409` with no dispatch. | Decide admission before committing headers. |
| Does serialization prevent a stale reset? | Reset commits, its response is lost, then a newer turn commits. Blind serialized retry clears the newer message; an equality guard refuses it. A token observed while busy can also be stale at hand-back. | Require an expected revision, advance it on hand-back, and disallow automatic replay. |
| Does a failed first send run the body or strand a transferred claim? | The existing SSE close hook runs once when the first send fails, without pulling the body. | Reuse the response owner after handoff; separately test failed transfer and the real claim at implementation. |
| Is removing a session proof of freed capacity? | The actual legacy store opens a slot when `pop_idle` removes the record, before its removed client closes. | Keep legacy behavior as evidence, but count retiring runtimes in the versioned design and test a blocked close. |
| Is JSON Schema's `maxLength` a byte limit? | Multibyte text can pass schema validation while exceeding the byte limit. | Validate decoded UTF-8 bytes at the boundary as well as the shape. |

Also validate positive/negative JSON Schema examples, the single HTTP credential
requirement, and the absence of `202` from this preview. These tests do not prove
hosted authorization, race-free store integration, failure recovery, or API
adoption. Before exposure, run two-principal and same-principal multi-client
fixtures through real constructors, spy on actual model/tool dispatch and
filesystem effects, and qualify reserve/close races, cancellation before transfer,
first-send failure, hidden 404 status/body parity across all concealed causes
(including a foreign target with an internal dependency failure), busy-versus-stale
ordering, reset-versus-turn in both orders, and restart with the same credentials. Existing legacy parity remains a separate gate.
