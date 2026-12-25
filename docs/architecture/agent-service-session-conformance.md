# Ephemeral session boundary conformance evidence

**Review evidence only.** These probes refine the [credential](agent-service-session-auth-preview.md),
[HTTP](agent-service-session-http-preview.md), and [SSE](agent-service-session-stream-preview.md)
previews derived from FEP-0039 S1–S4. They do not approve a binding, mount a
public endpoint, change legacy behavior, or implement a verifier/SDK. Delivery
status and assigned work live in the [tracker](victor-agent-service-plan.md).

## Three decisive boundaries

| Question | Observed result | Design consequence |
| --- | --- | --- |
| Does ingress preserve the distinction between duplicate credentials and multiple challenges? | One pinned nginx HTTP hop rejected two `Authorization` fields with generic `400` before the ASGI fixture. A comma-combined credential reached the fixture as one ambiguous field and got `401`. Two `WWW-Authenticate` lines survived the hop. The lone synthetic credential was the only admitted fixture case. | The ingress may refuse a request before the application's Problem contract. Keep raw-field and combined-value checks at the application edge, support multiple response challenges, and never fall back on an ingress error. |
| Does an SSE close hook protect a claim before the response is adopted? | Cancellation after response construction but before ASGI invocation never ran the body or response hook. In the two-alternative fixture, only the request-owned fallback recorded a release. Once adopted, the real `ChatSSEResponse` hook released after a failed first send without dispatch, and after normal dispatch. | Keep the claim in request scope until the response actually adopts it. Review a single transition and test both sides of the gap; a response constructor cannot own work it never runs. |
| Is a plausible JSON terminal enough across HTTP clients? | Node `fetch` returned the exact fixture bytes over TCP. A lenient decoder accepted an unframed tail and let a later terminal replace an earlier failure. `JSON.parse` collapsed an escaped duplicate `outcome` into apparent success. Fatal UTF-8 decoding of the whole body discarded a valid first terminal when bad bytes followed it. | Recognize a complete record before interpretation, enforce unique decoded member names before schema validation, and latch the first valid terminal independently of later bytes. |

The claim probe uses an explicit test barrier around adoption and an event trace,
not a server-managed lease. It does not prove framework hand-off atomicity,
cancellation of a provider or recovery after process loss. The Node witness uses
real HTTP `fetch` and a deliberately lenient diagnostic. The strict comparator
is a bounded Python oracle over captured bytes, **not** a production streaming
parser. Knowns: exact wire bytes, boundaries of terminal evidence and where a
naive consumer misclassifies. Unknowns: compiled SDK/browsers, incremental memory
and latency, effect provenance and restart behavior. Socket coalescing is not
assumed to preserve the fixture's one-byte writes.

## Reproduce the probes

```bash
python -m pytest tests/unit/scripts/test_session_claim_handoff.py \
  tests/unit/scripts/test_session_node_framing.py -q
```

The Node test uses an installed Node with `fetch` (verified on Node 22 and 24);
it skips only if Node is not installed. The witness under `tests/fixtures/session_conformance/` rejects
non-loopback URLs and bounds captured bytes. No extension or browser artifacts
are launched.

For the opt-in proxy probe on Linux, select the immutable ID of an already-local
nginx image (no pulling occurs in the test):

```bash
VICTOR_PREVIEW_NGINX_IMAGE='sha256:<local-nginx-image-id>' python -m pytest \
  tests/unit/scripts/test_session_ingress_conformance.py -q -s
```

The recorded trial used `sha256:1ed1b0e1d7652937d6cbdaf4018c7b6fc009a7dd6c3047351e2eddda745de43f`
with one HTTP loopback hop and synthetic strings only. The probe pins the generic
`400` duplicate-field result for that image, and requires refusal without fixture
admission if another local image forwards both fields. The fixture starts a
named, read-only, capability-dropped sidecar with host networking, binds both
endpoints to loopback, and removes only its own container. This is not network
namespace isolation; a daemon cleanup failure fails the probe. This is not TLS termination, a production
proxy matrix, issuer/key validation or a recommendation to deploy that image.
Hosted CI does not infer the optional proxy probe passed from a skipped test.

## Before exposure

Use the [B1–B4 decision request](agent-service-session-native-binding-review.md)
for the native loopback slice. It records what the real FastAPI route and
incremental reference add. The separate exposure gates below still apply.

- Agree the proposed credential scheme/challenge and any supported proxy
  profiles. Require no credential ambiguity along any supported hop; verify
  selected verifier/grant freshness and concealed target decisions through real
  auth owners, not the probe's synthetic matcher.
- Keep one request/response ownership transition in the existing composer.
  Test cancellation before adoption and first send with the real scoped lease,
  blocked close/quarantine, and actual dispatch and effect observations.
- Review a bounded, duplicate-aware incremental decoder for each supported
  client. Run corpus cases under byte/record fragmentation, EOF, later transport
  errors and strict framing with recorded outcomes. JSON Schema validates parsed
  shape; it cannot recover duplicate names already collapsed by a parser.
- Preserve legacy clients and keep browser/WS, hosted identity/deployment,
  durable admission and recovery under their separate gates. This packet does
  not turn the HTTP/SSE previews into a public binding or promise of recovery.
