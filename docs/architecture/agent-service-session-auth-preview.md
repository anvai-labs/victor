# Ephemeral session credential binding preview

**Review-only, unmounted.** Companion to the [HTTP preview](agent-service-session-http-preview.md)
and accepted [FEP-0039 S1–S4 direction](https://github.com/anvai-labs/victor/blob/develop/feps/fep-0039-unified-agent-service-api.md#session-decision-record).
This selects an initial native HTTP candidate, not a deployed authentication
mode, public approval or a claim about Kanidm registrations. The
[auth policy](victor-agent-service-auth-policy.md) and
[tracker](victor-agent-service-plan.md) retain their respective ownership.

## First principles

Credential selection, credential verification, resource authorization and
admission are separate decisions. A verified credential is not a workspace
grant. A second credential must not become a fallback because the first failed
or because a proxy exposed only its preferred header. Authenticated loopback
is not anonymous identity, and key rotation must not transfer ownership.

| Candidate profile | Explicit presentation | Conditions and scope |
| --- | --- | --- |
| Hosted OAuth | `Authorization: Bearer <access-token>` | Dedicated, verified Victor issuer/audience/registration; explicit account linking across clients; never an ID token. |
| Hosted machine key | `Authorization: VictorKey <opaque-key>` | Separately configured service-key verifier and grants. Verify current revocation/freshness. Do not treat the key ID as its principal. |
| Hosted mixed | Exactly one of the above | Both paths deliberately configured. No retry through another authenticator. |
| Native local service | `Authorization: VictorKey <opaque-key>` | Explicit authenticated loopback configuration, separate local credential namespace, trusted Host checks, one `local:user` in the configured workspace. No public ingress or browser credential shortcut. |

`VictorKey` is a candidate HTTP authentication scheme, not a deployment decision.
One field preserves HTTP challenge semantics, unlike an unspecified pair of
custom headers, and keeps keys out of OAuth bearer routing. Qualify supported
clients and ingress handling before approving it. Resolve allowed scheme and key
namespace from trusted configuration and assert the namespace in the verifier.
The local profile refuses `Bearer`; local keys do not verify in the hosted key
namespace. Embedded use stays keyless and has no HTTP listener. Keep legacy
shared-key/keyless routes isolated: legacy keys do not verify on canonical routes,
canonical credentials grant no authority on legacy routes, and clients do not
bridge or downgrade between them. This does not change an existing keyless
route into an authenticator.

This preview does not approve browser sessions, native WebSocket auth, or reuse
of one product's client registration. Browser HTTP/WS must separately qualify a
verified browser transport, exact trusted Origin/Host, CSRF for mutations,
protected reads, and no credential in URL, webview storage, logs or telemetry.
Until then the new native preview is not a browser endpoint or a CORS policy.

## Selection and refusal order

1. Check the configured profile and trusted ingress. Validate the finite header
   budget and exactly one raw `Authorization` field with one nonempty credential
   in a permitted scheme. HTTP scheme names are case-insensitive; credential
   values are opaque and not case-folded. Do not pick the first or last field,
   or accept a coalesced credential list. Reject ambiguous or alternate credential channels
   (including legacy query credentials); never log their contents. The OpenAPI
   alternatives describe eligible schemes, **not** combined credentials or
   authority. Header syntax and byte ceilings still need binding review.
2. Verify the selected credential at the configured verifier. Missing,
   malformed, disallowed or invalid credentials use `401 unauthenticated` with
   the configured applicable challenge(s). Candidate challenges are `Bearer
   realm="victor"` and `VictorKey realm="victor-service"` or `"victor-local"`.
   A mixed profile can emit both challenges on a missing credential, not accept
   both credentials on a request. A required verifier that cannot establish
   freshness due to service failure fails closed; `503 service_unavailable`
   at this stage is allowed only for a selected-verifier outage determined
   without reading any target/session state. It carries no alternative challenge
   or retry through another path. A key-only profile is not dependent on an IdP;
   in a running mixed profile, an independent, current service grant is not
   invalidated by an unrelated OAuth outage.
3. Map to immutable server identity and complete effective grants. Resolve the
   tenant/workspace selector from trusted records and current policy, not from
   authentication headers, body owner fields, source address or user claims
   alone. Reauthorize target action as well as object visibility before
   inspecting capacity, reporting busy or stale, replaying an idempotency result,
   or delivering protected data. For valid object selectors, authorize before
   returning semantic body-validation or object-state errors. Generic request
   size/syntax rejection must not consult a target. Return the same concealed
   `404` for unavailable and out-of-scope targets, including when the real target
   is busy or unhealthy.
4. Delegate work to the single scoped admission owner. Keep authentication and
   policy freshness separate from the mutation claim; losing a credential or
   attachment cannot make an owned turn stop by assertion. If freshness can no
   longer be established, stop protected delivery and request cooperative stop
   for the owned ephemeral turn. Do not release or fabricate an outcome until
   the lifecycle owner establishes it.

## Falsification and remaining gates

`python -m pytest tests/unit/scripts/test_session_auth_preview.py -q` uses real
FastAPI/ASGI header presentation with synthetic markers. A convenience lookup
returns just one of two raw `Authorization` fields, while the raw list preserves
ambiguity. Separate `WWW-Authenticate` lines can advertise two configured choices
without changing that rule for requests. The tests also check the OpenAPI has
no anonymous/auth-query alternative. They do not verify keys, claims, grants,
reverse proxies or Kanidm. Reported status precedence is a design requirement,
not tested hosted authorization.

The [isolated nginx trace](agent-service-session-conformance.md) shows why the
application must still inspect a single combined field: that image rejected
duplicate fields before ASGI, forwarded the comma-combined field, and preserved
two response challenges. Early ingress refusal is not an application-owned
Problem and must not trigger credential fallback. This evidence covers only
that pinned loopback HTTP hop, not a supported proxy or TLS topology.

Before exposure, qualify raw/combined headers through the supported proxy and
both credential paths; check the same absent/foreign result even if a real
foreign target is busy, and no constructor, model or tool dispatch on denial.
Exercise issuer/audience and account-link denial, scoped-key rotation/revocation,
profile readiness and runtime freshness separately, local Host and browser
boundaries, status/challenge conformance, and documented no-fallback behavior.
These gates need the VAS-05a/b/c design and runnable implementations; the OpenAPI
candidate is not an SDK generator input yet.
