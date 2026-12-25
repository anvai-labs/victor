---
fep: "0039"
title: "Unified agent-service API for web, IDE and automation clients"
type: Standards Track
status: Review
created: 2026-10-07
modified: 2026-12-21
authors:
  - name: Vijaykumar Singh
    email: vijay@anvaiops.com
    github: vjsingh1984
reviewers: []
---

# FEP-0039: Unified agent-service API

## Summary

Use `victor serve` as the single HTTP composition root for browser, VS Code and
external agent-service consumers. Existing framework services own execution,
authorization, sessions, approvals and recovery. Generate TypeScript contracts
and a shared SDK from authoritative HTTP/event schemas; keep host-specific UI
and secret storage separate.

The umbrella FEP is **Review**, not Accepted or Implemented. The four session
design decisions (S1–S4) have scoped [maintainer acceptance](#session-decision-record);
other contract decisions and implementation qualification remain separate.
The [execution tracker](../docs/architecture/victor-agent-service-plan.md)
is the only task-status ledger. The [audit](../docs/development/victor-agent-service-audit.md)
contains the reproduced defects and source inventory. Approval of this design
must be recorded before new public contracts ship. The scoped S1–S4 decision
does not satisfy that gate or approve concrete public bindings. Ordinary defect repairs may
proceed independently through the normal reviewed PR gates.

The primary customer journey is a run that can begin in an editor, pause for an
exact approval, survive disconnection, and resume from the browser without losing
ownership or duplicating an external action. Both clients render recorded service
state. They do not infer business success from an HTTP connection closing, a
model assertion, or a cancellation message being sent.

The four accepted session design decisions are:
explicit hosted authority with separate local use and authenticated loopback service, one
mutating turn per versioned session without an implicit queue, opaque scoped
reconnect handles that grant no authority, and deliberate invalidation of
process-local sessions at restart. Durable run recovery is a different
capability, built on recorded ownership and effects. None of these proposals
redefines the existing embedded API or silently changes legacy web clients.

## Motivation

`victor serve` and `web/server/main.py` expose different chat requests, streams,
session/token behavior and supported operations. At the original audit baseline,
VS Code's streaming request matched the latter while its broad IDE API targeted
the former, reproducing HTTP 422 from the core router. Endpoint-presence tests
alone did not validate payload compatibility. The original client also lost paused-run fields, accepted
premature EOF as completion, and overstated cancellation acknowledgement.
Those bounded defects were repaired by #1252, #1262 and #1265; the
[reconciled consumer inventory](../docs/development/victor-agent-service-audit.md#consumer-reconciliation-october-8-2026)
records the current call paths and remaining gaps. They do not establish the
shared ownership and durable service contract proposed here.

The web backend already has useful typed bounded session storage and v1 event
serialization; core already has broad routers and repaired HTTP/WS auth gates.
Preserve those investments. Neither implementation alone establishes safe,
durable, multi-principal agent-as-a-service behavior under concurrent use.

## Boundaries and ownership

Victor supplies the reusable OSS runtime, agent-service contracts, generic
security/policy and UI/SDK building blocks. AnvaiOps supplies the commercial
product shell, managed operations, entitlements/billing and product integration
through those public APIs. OSS security and standalone usage remain available
without a private control-plane deployment; commercial integration acceptance
is not a prerequisite for an OSS release. Sandhi and InferFlux retain ownership
of their respective gateway and inference building blocks.

| Owner | Responsibility |
| --- | --- |
| Framework application services | Agent/session creation, run transitions, policy, approval and recovery; reuse existing owners |
| Canonical FastAPI application | Transport validation, authentication, owner checks, HTTP status/error mapping, route composition |
| Schema owner | Authoritative HTTP DTOs and event schemas; generated artifacts cannot become competing definitions |
| Shared TypeScript SDK | Validated transport, auth injection, errors, event decoding, cursor/reconnect and cancellation |
| Browser/VS Code adapters | Login/secret storage, workspace integration, rendering and local UI messages |
| Provider layer | Required Sandhi Python binding; optional standalone proxy; inference via InferFlux/ZAI/etc. |

`victor-contracts` remains the definition/plugin package, without HTTP runtime
state. Keep Python's embedded API; it calls the same application services without
an unnecessary network hop. MCP and any retained GraphQL resolve through those
services rather than introducing independent execution/policy owners. Completions
retain a bounded fast path instead of invoking a full agent loop.

Preserve the existing [FEP-0037 classification contract](0037-v1-classify-endpoint.md)
and [FEP-0038 model/reasoning-effort contract](0038-model-reasoning-effort.md).
Client migration must retain explicit model identity, supported reasoning controls
and structured classification semantics rather than creating competing definitions.

## Proposed Change

A reviewed `/v1` resource family exposes capabilities, approved agent definitions,
sessions, runs, run status/results, run events, approval decisions and cancellation.
An agent definition may refer to a single agent, team or workflow; typed variants
retain their semantics. Never accept arbitrary Python import paths from callers.
Peer formations do not require a supervisor. Existing identifiers have one
canonical derivation, and transport IDs remain distinct from logical action IDs.

- Create a durable run with a caller-scoped idempotency key and canonical request
  hash. Matching repeats return the same run; changed content conflicts. Return
  202 only after durable acceptance. Store-and-dispatch uses the existing engine's
  durable start or a transaction/outbox design, not a success response before commit.
- Bind sessions/runs to authenticated principal and workspace scope; constrain
  concurrent turns. Reserve capacity before initialization and count a retiring
  runtime until its local cleanup is complete. Revoke attachments at drain start,
  not when the process slot is returned. Neither a known ID nor a reconnect
  handle grants access outside the verified scope.
- Expose recorded run status, result, artifacts, evidence and errors. Preserve
  paused, partial, failed, unknown and cancellation-requested states. Success
  requires validated outcomes, not transport EOF or model confidence.
- Event contracts include version, sequence/event identity and applicable
  run/session/member/action correlation. Reuse existing v1 serialization via
  explicit adapters; version incompatible changes. Replay a retained cursor or
  report a retention gap and recover a snapshot. Telemetry may be lossy; terminal
  run state is durable. Token deltas need an explicit retention policy, not an
  accidental promise to persist every token forever.
- Approval binds the exact action, payload hash, versions and expiry; derive actor
  identity from verified authentication. Recheck permissions/preconditions at
  dispatch. Reconcile unknown effects before continuation. Preserve FEP-0029 and
  G61/G62/G70 ownership rather than building another approval store.
- Cancellation acknowledgement is distinct from completion and from undo.
  Propagate cancellation/deadlines to owned tasks and providers; record effects
  already committed. No blind replay of writes on timeout or process restart.

### Recommended session decisions

This section preserves the S1–S4 text accepted in the [session decision record](#session-decision-record).
It describes design direction for the versioned service, not current wire behavior. [ADR-034](../docs/architecture/adr/034-canonical-session-ownership-and-bounded-admission.md)
owns the store and lifecycle rationale; the [tracker](../docs/architecture/victor-agent-service-plan.md)
records implementation and evidence.

**S1 — Server-resolved hosted identity, with a separate local profile.** Hosted
human access uses Victor-specific Kanidm OAuth access-token validation; scoped
service API keys are a separately enabled credential path bound to a service
principal. A credential identifies a principal but neither login nor possession
of a key grants a workspace. Map verified `(issuer, subject)` identities from
independently registered browser and IDE clients to the same immutable Victor
principal only through an explicit, verified, revocable account link. Do not
infer links from email, username, Sandhi login, or forwarded identity headers.
Resolve tenant and workspace against operator-controlled records and current
complete grants. Bind the logical session key to `(tenant, principal, workspace,
session_id)` at creation; a workspace ID in a request is a selector, not a grant.
Provider credentials remain behind their own service boundary.

Keep keyless local use in the embedded API. The canonical local HTTP/SSE/WS
service, if enabled, binds to loopback, requires an explicitly configured
local credential, and resolves one `local:user` principal in an operator-selected
local workspace. Loopback is reachability, not browser authority: validate
trusted Host, require explicit browser authentication, validate Origin and apply
CSRF protection to browser mutations, and deny untrusted cross-origin reads and
attachments. Do not rely on browser headers as identity or expose the local
listener via public ingress. This needs no hosted IdP. The existing keyless/shared-key
adapter keeps its compatibility namespace, not certification for hosted use. Missing/invalid credentials are an authentication
failure; authenticated lookups outside the exact authorized scope must look like
missing resources, with no state or event exposure. Recheck current action grants
for attach, reset, cancel, approval and reconnect; an open socket is not authority
forever. This avoids both duplicate identity systems and silent trust widening.

**S2 — Reject conflicting mutations on versioned sessions; do not queue.** Acquire
one scoped turn claim atomically before acknowledging admission or dispatching
model/tool work. A reset acquires the same exclusion atomically through the
same owner and holds it through reset commit or abort; a read-only busy check is
not enough. The authorized second mutation (turn start or reset) receives
HTTP `409` / `session_busy`; an already-authenticated WebSocket uses the equivalent
request-correlated command error without dropping the socket. Never reveal busy
state to an unauthorized caller. The losing request is not queued and changes no
conversation, tool, approval or dispatch state. Read/status and authorized stream
attachment do not take the turn claim. An explicit authorized cancellation request
is not another turn and acknowledges a request, not completion or rollback.
An authorized explicit session close starts draining; it is not a reset or a
force-stop. Do not free ownership on a socket close or a cancellation ACK. Release it only
when the owned work has drained and the state permits another mutation.

For a qualified durable run, authenticate and authorize the requested operation
in the exact scope first. Check current permission to see the bound run before
returning it **or reporting a key conflict**. A revoked or foreign caller learns
nothing from the stored key. A matching authorized retry resolves the same run
while busy; a changed request with that same authorized key conflicts. Make the
claim, idempotency binding, recorded admission and reliable dispatch one
authoritative transition, not a process lock plus unrelated database writes.
An admitted durable turn owns a recorded mutation claim on the stable, server-owned
durable conversation identity (`tenant`, `principal`, `workspace`, recorded
conversation ID), not to an ephemeral attachment/session ID. There is one
exclusion slot per exact scoped conversation; its value identifies the owning
run. The exclusion persists while executing, paused or unreconciled after a
crash. Returning a local runtime slot does not clear that durable claim.
Reset and turn admission for that recorded conversation resolve the same claim.
A new session starts independent state; it does not silently attach to or unlock
a recorded conversation. An authorized continuation resumes that same run. An uncertain effect is not
permission to replay it. Show the conflict and reconcile
status if authorized; do not auto-retry a busy mutation or assume resume from
transport loss. Legacy routes keep serialization and busy
reset refusal; the new response is opt-in with the versioned surface. Rejecting
instead of silently queueing prevents a stale prompt or reset from running later
under misleading authority or context.

**S3 — Opaque, non-authorizing reconnect handles.** Server-issued IDs are
references, not credentials. Use normal verified credentials and exact scope
for ordinary resource operations. If a versioned attachment needs a reconnect
handle, use an opaque, short-lived reference to a bounded, revocable server-side
record. Bind that record to the exact session scope, attachment purpose, store
epoch, issuance and expiry. Authenticate separately and check current grants
and the live record before attach or reissue. A handle cannot create a session,
admit a turn, widen authority or authorize durable continuation. Do not put it
in URLs, logs, analytics, or browser persistent storage. Browser WebSocket attach
must preserve verified transport identity and Origin checks; clients unable to
set a header can use a bounded, Origin-checked attachment handshake after
transport authentication and before any protected delivery, not a query credential.
Legacy signed tokens remain valid only where already supported;
never upgrade them into canonical handles or fall back to legacy validation on a
canonical route. Prefer an opaque reference to a self-contained signed envelope:
the live store is already required for revocation and scope, so exposing claims
and adding another authorization-like artifact buys no statelessness here.

**S4 — Invalidate ephemeral state on restart; recover durable runs separately.**
The initial in-memory service uses one process as the authority for a given
session scope. Do not load-balance the same scope to independent stores or claim
multi-worker failover. A new store epoch invalidates old ephemeral sessions
and reconnect handles even with the same transport credentials or signing keys.
For an authenticated stale or unknown attachment return a concealed unavailable
outcome (HTTP `404` / `session_unavailable`, equivalent WS command error); do not
silently create a replacement session, claim success or resubmit work. The client
may offer explicit fresh creation or lookup of a distinct recorded durable run.
Qualify durable admission/recovery under VAS-07 using the existing
[FEP-0029](fep-0029-single-agent-durable-chat-continuation.md) approval/action owners,
recorded authority, and authoritative outcomes or explicit uncertainty. A browser
can reconnect to observe qualified recorded work without acquiring execution
ownership or reviving a dead client, iterator, ephemeral worker lease or old
attachment handle. Restart invalidates the ephemeral lease, not the durable run's recorded mutation
exclusion. A new epoch or expired lease proves neither that the old executor
stopped nor that an external effect settled. Permit takeover only after the old
executor is known stopped or a separately qualified fence prevents it from
continuing. Then reauthorize and atomically acquire execution for the same run
through its durable owner. If execution ownership or an effect required for safe
continuation is uncertain, allow authorized observation but deny continuation and
competing mutations of that recorded conversation. Process death alone is not
proof of an external outcome. An
unavailable durable profile rejects; it never degrades to an in-memory success
acknowledgment. Multi-worker ownership,
fencing, failover and power-loss claims require separate evidence.

### Why the existing fixes do not settle the public contract

- [#2107](https://github.com/anvai-labs/victor/pull/2107) bounds legacy cold starts
  before client construction. [#2108](https://github.com/anvai-labs/victor/pull/2108)
  checks the exact single compatibility namespace, not verified hosted users.
- [#2112](https://github.com/anvai-labs/victor/pull/2112) and
  [#2113](https://github.com/anvai-labs/victor/pull/2113) establish local cooperative
  drain and same-session reuse after observed disconnect. One queued WebSocket
  message can delay detection; neither change establishes remote cancellation,
  a hard shutdown bound or recovery after process loss.
- [#2114](https://github.com/anvai-labs/victor/pull/2114) pins existing SSE/WS
  serialization, busy reset without mutation and cooperative retirement. It
  justifies leaving that behavior in compatibility routes rather than silently
  exposing a new conflict contract there. These are reviewed source and fixture
  results, not hosted identity, deployment or release evidence.

## Authentication and deployment

Kanidm is the selected OIDC provider. The [authentication and authorization
policy design](../docs/architecture/victor-agent-service-auth-policy.md) specifies
OIDC plus explicit scoped API-key access, one verified-principal boundary,
deny-by-default resource/action grants and existing tool/approval enforcement.
It records Sandhi/InferFlux co-design evidence and remaining deployment gates;
it does not claim either service's existing login authorizes Victor resources.


Hosted users use configured OIDC with verified issuer, audience, signature and
expiry; principal/role checks apply to HTTP, events and adapters. Browser cookies
need CSRF controls; VS Code uses extension-host authentication and SecretStorage.
Support explicitly scoped machine credentials and a separate authenticated
loopback profile for the local service. Fail startup/readiness if required OIDC
validation cannot initialize; do not switch profiles. At runtime, when identity
or grant freshness cannot be established, refuse the request. This does not
require an IdP for an explicitly configured key-only profile or invalidate
independently verified keys and current standalone grants in an already-running
key-enabled service. Never retry an OIDC request as a key, local request, or
anonymous request. Never infer Victor authority from a Sandhi dashboard login
or trust caller-supplied identity headers from an untrusted proxy.

No reusable credentials in URL queries, webviews, logs or committed evidence.
Validate webview messages, URI/workspace targets and trusted Markdown commands.
Preserve remote-development behavior: the extension host's workspace may not be
on the browser/UI machine. Keep liveness, readiness and privileged administration
separate.

## Migration Path

Migrate the web session/wire implementations into existing canonical routers and
framework owners. Keep `web/server` as a temporary compatibility entry point using
the same implementation; preserve documented old payloads via explicit adapters.
Do not silently switch old callers to a different schema or authentication mode.
Publish capability/schema versions and a client/server compatibility matrix.
Advertise verified hosted scope, versioned session commands and qualified durable
recovery separately. Move consumers explicitly: qualify authenticated local versioned fixtures
first, then hosted authorization and browser/IDE parity, then opt in to the
versioned attachment flow. Leave legacy tokens and wire behavior at the legacy
boundary during the supported window. Never translate an old token into a new
handle or infer that the same session survives an adapter or process change.

Generate HTTP client types from OpenAPI and event types/validators from the same
event schemas. Validate untrusted boundaries; do not spread independent JSON
casts and per-view parsers. Additive events remain forward-compatible; unsupported
major versions fail clearly. Remove legacy protocol adapters, GraphQL surfaces
or dormant commands only after consumer inventory, parity and a deprecation plan.

## Validation and performance

The [technology decision](../docs/architecture/victor-agent-service-technology.md)
retains typed async Python orchestration, TypeScript UI/SDKs and measured Rust
compute. Shared semantic theme tokens align Victor, Sandhi, Sandesha and AnvaiOps
without requiring a common frontend framework or a new backend runtime.

TDD extends existing owners with consumer-provider fixtures and failures before
repairs. Required cases include the 422 mismatch, lost approval fields, false
cancellation success, UTF-8/SSE fragmentation, premature EOF, stale approvals,
cross-owner access, duplicate submissions and crash after committed effects.
Use a real ephemeral server plus deterministic provider for browser and packaged
VS Code smoke tests; fixtures alone cannot establish transport compatibility.
Live model/C5 evidence has separate gates and requires accepted released services.

Measure adapter overhead, first-token visibility, completion latency, memory,
queue wait and cancellation at matched concurrency/workloads before optimizing.
Preserve bounded queues/session caps and avoid locks across initialization or
shutdown. No required Redis/broker, new language, gRPC migration or new event
registry without a measured need. A one-process durable store does not establish
multiworker safety; distributed ownership/leases require their own acceptance.

## Drawbacks and Alternatives

| Alternative | Decision / risk |
| --- | --- |
| Redirect VS Code to the separate web server | Rejected as end state: it lacks the broader implemented IDE API and includes placeholders |
| Two servers kept in permanent lockstep | Rejected: duplicated auth, contracts and lifecycle owners caused the current drift |
| HTTP-to-HTTP bridge in one deployment | Avoid; share service code, keeping one client-to-service hop |
| Universal message object or giant client facade | Avoid; preserve cohesive typed capabilities behind common lifecycle and transport contracts |
| Rewrite everything as GraphQL, gRPC or MCP | Not justified by current measurements; raises migration cost without fixing ownership |
| Big-bang removal of old routes | Rejected; use explicit adapters and a supported-version window |
| One shared key or login for all hosted workspaces | Rejected; authenticate individually, authorize the immutable scope, and keep local compatibility separate |
| Serialize or auto-retry new public mutations | Rejected; versioned conflicts must have no effects; legacy serialization is preserved only on its existing surface |
| Stateless reconnect credentials or sticky routing as recovery | Rejected for the first version; require authenticated live ownership and qualify durable storage separately |

Risks are tenant/session leakage, duplicate external effects, false success,
compatibility breaks and unmanaged concurrency. Security and UX gates precede
performance tuning. Release, deployment and mixed-team acceptance remain separate
from a source merge. The tracker defines PR-sized milestones and durable evidence.

## Benefits

Users receive the same run identity, approval request and recorded outcome in the
browser, editor and automation client. Moving between those clients no longer
requires choosing between incompatible backend applications or losing session
continuity. A generated contract removes repeated manual synchronization of
payload fields, while real consumer-provider tests detect differences before a
release. Shared policy and lifecycle owners make alternative transports subject
to the same authorization and recovery rules. Bounded queues, admission and
explicit cancellation improve predictable resource use. Keeping embedded Python
access and a single network hop avoids introducing avoidable latency. Existing
session, event and recovery work remains useful rather than being replaced by a
new orchestration stack.

## Compatibility

The current Python framework and plugin-definition APIs remain supported. The
legacy HTTP and web entry points receive explicit compatibility adapters until
their documented deprecation window expires. Existing model identity, reasoning
effort and classification contracts retain their canonical definitions. Schema
versions and capability negotiation distinguish unsupported functionality from
network or authorization failure. Byte-compatible legacy defaults remain the
baseline unless a separately reviewed defect repair changes erroneous behavior.
New authorization modes and durable-run contracts are explicit configuration or
versioned surfaces. Session persistence format, deployment settings and generated
SDK package versions need migration tests, not only source-level type checks.

## Unresolved Questions

- Which existing durable store/transaction boundary will implement run admission
  and reliable dispatch? Resolve in VAS-07 with crash and duplicate-request tests.
- With S1–S4 direction accepted, confirm VAS-05a credential/link/grant and
  freshness policy; VAS-06 must settle bounded limits,
  handle expiry/revocation and exact schema/transport bindings before exposure.
  VAS-07 must pin the idempotency-key namespace and canonical request binding.
  Do not infer these from the compatibility adapter or approve hosted multi-worker
  operation through an in-memory fixture.
- Which event classes are retained, for how long, and how are expired cursors
  reported? Resolve in VAS-10 with bounded-memory and snapshot-recovery evidence.
- Which external clients depend on legacy HTTP, GraphQL or protocol adapters?
  Resolve via consumer inventory before removal; absence of internal imports is
  insufficient evidence to remove a public interface.
- What absolute latency and resource SLOs should each workload meet? Record a
  measured baseline before accepting performance targets or changing languages.

These questions constrain their dependent increments; they do not authorize
silent fallback or prevent isolated bug fixes and existing framework recovery work.

## Implementation Plan

Use the linked tracker as the single status ledger rather than maintaining a
second checklist here. First land the isolated dependency/activation milestone
and agree the public contract. Reproduce current failures in existing test owners
before changing request or result handling. Then establish authenticated resource
ownership and bounded sessions using the existing store and framework owners.
Apply the recorded S1–S4 decision in VAS-05/06/07. Obtain recorded approval
for concrete credential, session and recovery contracts before exposing public
bindings under the remaining FEP gates.
Qualify verified identity and exact scope before hosted exposure; local versioned
fixtures may exercise authenticated loopback after approval of the applicable
contract. Qualify turn
conflicts and ephemeral restart before VAS-07 can advertise durable admission.
Keep new attachments on the canonical service and migrate legacy clients only
with VAS-08/09/15 parity and a supported-version window.
Consolidate HTTP composition, generate the shared SDK, and implement event replay
and truthful terminal outcomes. Migrate editor and browser clients with real-server
and packaged-client smoke tests, followed by adapter deprecation and measured
performance acceptance. Each increment is independently reviewed and must pass
all applicable CI gates before squash merge into develop. Main promotion and
release are separate gates. The framework recovery/member-continuation path may
proceed independently toward released-foundation and C5 acceptance; it need not
wait for GraphQL cleanup or either UI migration. Record failed evidence and exact
commit/runtime identities at every material checkpoint.

## Review Process and acceptance gates

[PR #1266](https://github.com/anvai-labs/victor/pull/1266) moved the proposal
from Draft to Review at 2026-10-09 02:15:20 UTC, not at the original Draft
publication in #1251. This original review exceeded the [FEP process minimum](../docs/FEP_PROCESS.md#7-review-period).
[PR #2115](https://github.com/anvai-labs/victor/pull/2115) published the material
session revision at 2026-12-21 21:47:08 UTC and initially called for an additional
14 days of review. The following recorded decision supersedes that extra window
only for S1–S4. Green CI and tool-free adversarial review are not maintainer
approval. The umbrella FEP remains **Review**.

### Session decision record

- **Decision:** Accept S1–S4 as the session design direction, unchanged from
  [the published revision `4a4e60761`](https://github.com/anvai-labs/victor/blob/4a4e60761dca15e9d70eddcca189e8f9b4824393/feps/fep-0039-unified-agent-service-api.md#recommended-session-decisions).
- **Authority and date:** [Sole-maintainer decision, 2026-12-21 22:26:23 UTC](https://github.com/anvai-labs/victor/discussions/2116#discussioncomment-20607208).
  The sole maintainer explicitly waived only the additional December window;
  the October minimum had elapsed. No blocking objection was recorded in that
  discussion at decision time. The waiver is not a change to the FEP process.
- **Scope:** S1 hosted/local authority, S2 atomic turn/reset conflicts, S3 opaque
  non-authorizing reconnect handles, and S4 ephemeral restart versus separately
  qualified durable recovery. This does not adopt the complete FEP or ADR-034,
  approve detailed wire schemas, or change any API, deployment or release status.
- **Follow-up:** The maintainer remains accountable for assignment. VAS-05 owns
  identity and grant qualification, VAS-06 owns scoped runtime admission and
  attachment, and VAS-07 owns durable claims and recovery. VAS-08/09/15 still
  gate client compatibility and retirement. Evidence lives in the tracker.

| Decision | Design boundary | Follow-up owner and qualification before exposure |
| --- | --- | --- |
| One service, multiple client hosts | Core `victor serve` composition; embedded Python remains direct; Chainlit and VS Code retain host adapters | VAS-03b inventory distinguishes embedded Svelte, active EventBridge and public adapters; prove consumer parity before retirement |
| One principal/resource policy (S1) | Reuse [VAS-05 policy design](../docs/architecture/victor-agent-service-auth-policy.md); verified identity is separate from credential and exact session scope | VAS-05a must settle grants, credential namespaces, verified account linking and revocation bounds; test cross-owner denial before exposure |
| Versioned turn admission (S2) | A scoped mutation claim, typed conflict with no effects, legacy queue behavior unchanged | VAS-06 qualifies ephemeral overlap/reset conflicts and cooperative drain; VAS-07 owns durable idempotency, recorded claims and continuation |
| Reconnect and restart (S3–S4) | Optional opaque attachment handle; invalidate ephemeral sessions at restart; recover qualified recorded runs independently | VAS-06 tests stale/revoked/foreign handle and restart denial; VAS-07 proves durable admission/recovery separately |
| Durable admission is a qualified capability | 202 on new durable run admission follows recorded acceptance and reliable dispatch; legacy chat 202 still means paused, not completed | VAS-07 must choose the real transaction/outbox or engine owner and prove commit/crash/duplicate-key behavior. Reject unsupported durable profiles; no process-local fallback |
| Same-key recovery without blind replay | Existing action/pause/journal owners; action identity and receipt provenance survive retries | VAS-11c requires an actual qualified backend, not only a SQLite fixture. Unknown effects block replay and successful-result publication |
| Recorded outcome versus transport | Run status/results are authoritative; token streams and EventBridge telemetry are not receipt or cancellation evidence | VAS-04/09/10 require typed result validation, bounded cursor retention and explicit gaps; schema/sequence details must be reviewed before generation |
| Compatibility is explicit | Preserve existing supported payloads/entry points; generated HTTP/event contracts have one schema owner | VAS-08/09/15 require consumer fixtures, supported-version window, external-client inventory and reviewed deprecation before removing public imports/routes |
| Hosted identity reaches the right service | Victor validates its own resource audience; provider/gateway credentials stay behind the appropriate service boundary | VAS-05e/f must qualify delegation with Kanidm/Sandhi; login reuse is not token forwarding or a claim of token-exchange support |

HTTP 202 does not promise completed processing. The proposal adds a stronger,
application-level durable-admission requirement; that is a Victor design choice,
not a guarantee supplied by the HTTP status code. Automatic POST replay requires
proven safe semantics or proof that the original action was not applied.
[RFC 9110](https://www.rfc-editor.org/rfc/rfc9110.html#section-15.3.3),
[retry semantics](https://www.rfc-editor.org/rfc/rfc9110.html#section-9.2.2).

SSE IDs support reconnection, but retained history, authorization and snapshot
recovery remain server responsibilities; an SSE connection does not itself make
run state durable. [WHATWG SSE](https://html.spec.whatwg.org/multipage/server-sent-events.html#the-last-event-id-header).
Audience checking prevents a token intended for another resource being accepted
as Victor authority. [OAuth security BCP](https://www.rfc-editor.org/rfc/rfc9700.html#section-4.10.2).

Before accepting the remainder of the FEP, record agreement on outstanding
boundaries and accountable owners. Store/lease details,
exact credential schema, event retention and measured SLOs remain gated design
work in their respective tracker rows; this umbrella review does not approve an
unspecified implementation. Isolated existing-contract bug repairs may proceed
under the normal PR workflow while review is open; they are not permission to
add a new public auth, turn or result contract.

## Acceptance Criteria

The following gates qualify the implementation after design acceptance, not the
status of this revision. Use existing owners and deterministic boundary fixtures;
record source, staged artifact and live evidence separately in the tracker.

| Gate | Required observations |
| --- | --- |
| S1: ownership | Real hosted browser/IDE and scoped machine credentials map as configured. Wrong audience, unlinked clients, revoked grants and foreign tenant/workspace deny before scope exposure, including events, metrics and retained adapters. Required OIDC startup validation failure blocks readiness; runtime stale identity/authority denies without downgrade. Test independent key-only operation and current independently granted keys in an already-running key-enabled profile. Equivalent cross-owner and missing object results. Embedded keyless use and authenticated loopback work without an IdP. The local listener rejects untrusted Host/Origin and browser reads, mutations or attachments lacking applicable authority; the local profile is not accepted on hosted ingress. |
| S2: conflicts | A barrier holds one real turn while a second authorized attachment starts a turn with a different idempotency key or resets: typed conflict, no dispatch or effects, no lost history. Race reset admission against turn admission with either winner and hold the winning claim through its commit or abort; the loser makes no mutation. Reconnect/status still work; acknowledged cancellation does not release the claim until owned work drains. An authorized same-key retry returns the same run without execution; a changed payload for the same key conflicts only for an authorized caller. Denied or revoked callers cannot observe either outcome. Legacy overlap/reset parity remains pinned. |
| S3: attachment | Same-scope reconnect succeeds with transport auth and current grant. Close an active versioned session with cleanup blocked; new attachments are refused immediately, and a capacity contender cannot construct a replacement until closure is confirmed. Expired, revoked, wrong-purpose, cross-scope and legacy handles fail equally where applicable, with no implicit creation or disclosure. Test browser/IDE attachment and verify no reusable credential leaks through URLs, logs or telemetry. |
| S4: restart and recovery | Restart the actual ephemeral service/store with the same deployment credentials; old attachments fail without new sessions or replay. Separately crash a qualified durable service around committed admission and external effects; test that an observer does not claim execution, turn start and reset through another authorized attachment to the recorded conversation both refuse without effects while ownership or an effect remains unresolved, and only one authorized same-run continuation takes over after safe recovery is established. Explicit creation starts independent state, not an alias to recorded work. Return the recorded result, safe continuation, or explicit unknown, never inferred success. Unsupported durability/failover is reported honestly. |

## References

- [Canonical execution tracker](../docs/architecture/victor-agent-service-plan.md)
- [API audit and reproduced defects](../docs/development/victor-agent-service-audit.md)
- [ADR-034 session lifecycle and ownership](../docs/architecture/adr/034-canonical-session-ownership-and-bounded-admission.md)
- [Review-only ephemeral HTTP binding and experiments](../docs/architecture/agent-service-session-http-preview.md) (not an approval or new route)
- [Native authentication preview](../docs/architecture/agent-service-session-auth-preview.md) and [SSE outcome preview](../docs/architecture/agent-service-session-stream-preview.md) (candidate bindings, not approved)
- [FEP-0028 durable team-node contract](fep-0028-team-node-durability-contract.md)
- [FEP-0029 durable chat continuation](fep-0029-single-agent-durable-chat-continuation.md)
- [FEP-0037 classification](0037-v1-classify-endpoint.md)
- [FEP-0038 model identity and reasoning effort](0038-model-reasoning-effort.md)
- [Formation gap ledger](../docs/architecture/multiagent-formation-coverage-handoff.md)
- [OpenAPI](https://spec.openapis.org/oas/v3.1.2.html)
- [SSE framing and reconnect semantics](https://html.spec.whatwg.org/multipage/server-sent-events.html)
- [HTTP retry semantics](https://www.rfc-editor.org/rfc/rfc9110.html)
