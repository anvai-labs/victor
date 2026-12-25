# Native loopback session binding: decision request

**Decision packet.** The [recorded decision](https://github.com/anvai-labs/victor/discussions/2116#discussioncomment-20612887)
permits qualification in an [unexposed fixture](agent-service-session-native-fixture.md)
only. This packet narrows the first concrete
binding under accepted [FEP-0039 S1–S4](https://github.com/anvai-labs/victor/blob/develop/feps/fep-0039-unified-agent-service-api.md#session-decision-record).
It is a proposed native, authenticated, loopback-only HTTP/SSE slice. It neither
mounts routes nor approves the umbrella FEP, ADR-034, or deployment. The
[tracker](victor-agent-service-plan.md) owns status and subsequent assignments.

## Decisions to record

| Item | Recommendation | Why |
| --- | --- | --- |
| B1 — First credential profile | In the native loopback profile, require exactly one `Authorization: VictorKey <opaque-key>` from a separately provisioned local namespace. Match the scheme case-insensitively and leave the key opaque and case-sensitive. `401` uses `VictorKey realm="victor-local"` at the application boundary. Validate the configured loopback authority and bind to loopback; do not derive it from forwarded headers. No cookies, public ingress, hosted credential reuse or fallback. | This isolates the first verifiable client path without conflating reachability with authority. The [native credential preview](agent-service-session-auth-preview.md) and [one nginx trial](agent-service-session-conformance.md) support explicit selection and refusal, not a production verifier. |
| B2 — Session HTTP | Review the five operations and typed pre-header errors in the [HTTP preview](agent-service-session-http-preview.md) and [OpenAPI artifact](contracts/session-http-preview.openapi.yaml). Bind server-resolved workspace and session scope, reject stale revisions, and count retiring runtimes. Limit the first turn definitions to operator-approved read-only execution and no `202`, token exchange, idempotency or replay. | A single scoped owner arbitrates turn/reset before headers; stale requests must not act on newer state. This profile does not need durable continuation to qualify. |
| B3 — SSE outcome | Use the [v2 stream preview](agent-service-session-stream-preview.md) and [frame schema](contracts/session-stream-preview.schema.json) on the new SSE route only. Require a complete record, strict UTF-8 and unique decoded JSON member names before interpreting a terminal. Compare the version value exactly, without rounding a nearby number to `2`. Latch the first valid terminal; ignore bounded future observations and do not infer success from EOF or late bytes. | Legacy end markers cannot establish outcome. The Node capture and incremental split probes rule out last-value-wins JSON, whole-body fatal decoding and unframed JSON completion. |
| B4 — Claim hand-off | An admitted claim stays request-owned until the ASGI response actually adopts it. The request releases an unadopted claim; after adoption the single sender/response owns drain and release. No release solely because of deadline, socket loss or a stop acknowledgement. | In actual FastAPI routing, a returned response can remain uninvoked. Its close hook cannot cover that cancellation gap. Preserve the existing store, runtime turn and response owners, not a second coordinator. |

The OpenAPI file also documents candidate hosted credential alternatives; B1
specifically **does not** approve hosted token/key profiles or browser sessions.
Browser/WS credentials, deployable reverse-proxy and TLS profiles, durable
runs/receipts, SDK generation and migration retain their existing review gates.
Legacy endpoints and their payloads, tokens and reset behavior stay unchanged.
Do not interpret this packet as an approval to add a default public endpoint.

## What changed with the experiments

- `test_session_fastapi_adoption.py`: a real FastAPI route wrapper injects
  cancellation after the handler returns and before the ASGI response runs.
  Response-only cleanup leaves the fixture claim without release. The request
  fallback releases it without dispatch. Once adopted, first-send failure
  releases through the existing response hook; normal completion dispatches and
  releases once. This proves the tested call boundary, not a real store lease,
  multi-cancel behavior or provider quiescence.
- `test_session_incremental_framing.py`: a test-only Python reference checked
  every two-fragment split across fifteen fixtures, plus one-byte feeds. It
  accepted a complete record at the exact normalized buffer limit, rejected
  ambiguous, truncated or oversized records, and kept the first valid outcome
  across late errors. Exact decimal parsing prevented a nearby numeric version
  from rounding to v2 in either a terminal or an additive observation. It
  was not a production parser or a byte/latency budget measurement. The separate
  Node witness captures real HTTP bytes; it is not a qualified JS/IDE decoder.
- The previously recorded ingress, lease and wire characterizations remain
  evidence, not approval. No actual credential verifier, owned session
  implementation or live side effect was exercised by the new probes.

```bash
python -m pytest tests/unit/scripts/test_session_fastapi_adoption.py \
  tests/unit/scripts/test_session_incremental_framing.py -q
```

## Gates after a recorded decision

A maintainer can approve these four items as a bounded binding direction, request
changes, or defer them. Record each disposition against the exact reviewed
revision. S1–S4 acceptance is not B1–B4 acceptance. Approval here permits
implementation and qualification in an unexposed fixture; it does not approve
mounting a production listener. The rest of FEP-0039 remains Review.

Before exposing any binding, qualify explicit local provisioning and profile
readiness, normalized ingress header/challenge behavior, authorization before
state-specific refusal, the real lifespan/store claim during cancellation and
retirement, and supported incremental client framing. Confirm bounded raw
request/response bytes and time/failure budgets in the actual profile; the
reference fixture limit is not a production limit. Assert filesystem effects and
actual dispatch as well as responses, and keep the local, hosted, deployed and
released evidence separate. If the narrow profile cannot demonstrate safe cleanup,
report it unavailable rather than activating it or downgrading authorization.
