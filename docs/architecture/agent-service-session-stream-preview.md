# Ephemeral session stream outcome preview

**Review-only, unmounted.** This fills the post-header part of the
[HTTP preview](agent-service-session-http-preview.md). The
[frame schema](contracts/session-stream-preview.schema.json) is not an SDK,
server schema, legacy wire change or binding approval. It follows accepted
[FEP-0039 S1–S4 direction](https://github.com/anvai-labs/victor/blob/develop/feps/fep-0039-unified-agent-service-api.md#session-decision-record).
The [authentication preview](agent-service-session-auth-preview.md) covers
native credential selection; neither preview approves a browser or WebSocket
attachment. State and evidence stay in the [tracker](victor-agent-service-plan.md).

## First principles

A connection carries bytes; it does not own the user's workspace, a durable
run, or the outcome. A response can fail before its first send, after the
first bytes, after an external effect or after recorded completion. Treat
those as different observations. SSE `200` is only pre-header admission; it
cannot be changed into a `409` or `503` by the iterator. Stop treating a bare
legacy `stream_end`, EOF or model text as proof of terminal success on a new
binding. Keep existing legacy parsers and endpoints unchanged.

## Ownership and release

| Phase | Sole owner and evidence |
| --- | --- |
| Before admission | Authorize the exact valid target before returning target-specific body/state errors. Validate the body and expected revision under that scope. Refusal is HTTP Problem and starts no work. |
| Claim acquired, response not adopted | The request scope owns the claim. Hand-off is a single ownership transition. If ASGI never invokes the response, a request-scope finalizer must release the unstarted claim; a body `finally` or response close hook is insufficient on its own. |
| Response adopted | The response owns the release hook even if its first send fails. A single sender owns iteration and explicit close. Observe ASGI disconnect while a model is silent; a failed write is another stop signal. Do not read again from an independent request owner. |
| Stop/close requested | Request cancellation once and drain cooperatively. Continue ownership until quiescence or explicit quarantine; deadline, socket closure, stop acknowledgement and auth expiry are not proof of termination. A non-cooperative profile is not safe for exposure. |
| Hand-back | The framework/store owner publishes the local outcome and what it knows about effects, advances the session revision when ready, and completes release once. Known completion is neither a durable receipt nor an undo. |

Recheck delivery authority as required by the agreed freshness policy. Loss of
current scope or credential freshness stops protected output and requests
cooperative stop; do not disclose a terminal after authority is gone. Turn
claims, connection accounting and cleanup are separate from the delivery check.
Require bounded write, buffering and ownership budgets before exposure. A
timeout can return unknown to the consumer; it cannot return a slot while
cleanup remains unconfirmed. Use the existing turn/store owner and
`ChatSSEResponse` sender/receiver/close seam. The preview adds no second scheduler,
replay store or provider cancellation contract.

## Candidate frames and client outcomes

Use `text/event-stream` on the admitted `/turns` response. Each valid dispatch
has one JSON object after standard SSE data-line assembly and a **complete
blank-line-delimited record**. Decode UTF-8 strictly across chunks and bound
raw input, frame size and cumulative buffering before JSON decode. Check that
decoded JSON member names are unique before validating the parsed shape, not
after a last-value-wins parse. Validate record boundaries independently of TCP
chunk boundaries: a malformed later record cannot erase an earlier valid
terminal delivered in the same chunk. Comments
may keep an idle link alive but are not observations or terminals. There is no
SSE `id`, `retry`, event cursor, automatic reconnect/POST replay, or legacy
`Last-Event-ID` resume. An unsupported replay request is a pre-header error.
This draft does not set final byte/deadline values or a retention policy.

The initial projection is deliberately narrow: normalize public assistant
`content` through the existing wire serialization owner; omit empty deltas.
Project to the preview frame without exposing private reasoning, tool inputs/results, secrets,
internal exception text or raw runtime state. Other observations need their
own schema and redaction review. `v: 2` distinguishes the proposed grammar
from legacy wire v1, not a new HTTP namespace or a claim of released compatibility.
The old `stream_end` is not a valid terminal on this binding.

```text
data: {"v":2,"event":"content","content":"visible text"}

data: {"v":2,"event":"turn_end","outcome":"succeeded"}

```

Only the execution owner can authorize a terminal after it has recorded the
local outcome and returned or safely retained ownership. Emit at most one
terminal, after observations and only while delivery is authorized. Do not
manufacture one to make the transport look successful.

| Outcome in a valid terminal | What the client can claim |
| --- | --- |
| `succeeded` | The owner established completion and applicable effect status for this ephemeral turn. No durable receipt. |
| `failed` | The owner established failure and known effect status. Not proof that there were no committed effects. |
| `cancelled` | Owned work stopped and the owner established cancellation and applicable effect status. Not rollback. A stop request alone does not qualify. |
| `unknown` | The owner could not establish the outcome. If an effect matters, retain reconciliation refusal and do not replay it. |

Before a valid terminal, EOF without one, expiry of the client's configured
read bound, truncated framing, malformed JSON, an unsupported version or a
malformed known frame means unknown, not failed or succeeded by inference.
Latch protocol faults before the terminal; a later apparent success does not
repair them. For additive compatibility, a complete bounded JSON object with
`v: 2` and an unknown `event` token (`[a-z][a-z0-9_]{0,63}`) is ignored, never
rendered or treated as an outcome. The schema constrains what this preview
emits; it does not reserve every future observation. Only a complete,
schema-valid first terminal sets the outcome.
After that, suppress further application frames and log the protocol violation
without payload; drain a healthy body within its bound. Later transport failure
or duplicate frames do not replace the recorded outcome. Never auto-submit the
prompt. Before another mutation, fetch authorized session metadata and obtain
explicit intent; a terminal does not supply the next revision. An unexpected
approval pause is not an ephemeral success or `202`; the durable path stays gated.

No canonical WS command route is proposed here. If needed later, require
verified credentials and scope before protected delivery; a correlated command
must use the same admission, conflict and terminal semantics. Bound its
read-ahead/write queues and prove detach/drain, not shared runtime ownership by
socket ID. Do not move legacy `/ws` or expose handles to make this preview work.
VAS-04/06/10 own terminal, hand-off and transport qualification; VAS-07 owns
durable outcomes, replay and approval continuation.

## Experiments and limits

Run `python -m pytest tests/unit/scripts/test_session_stream_preview.py -q`.

| Hypothesis | Observation | Design consequence |
| --- | --- | --- |
| A v1 terminator implies success | The existing mapper emits `stream_end` even when the source simply exhausts without outcome evidence. | A distinct, explicit terminal is required. |
| Valid JSON at EOF is enough | The existing remote parser accepts a JSON tail without the SSE blank-line delimiter. It handles split UTF-8/CRLF, but replaces invalid UTF-8. | Require complete framing and strict decode before accepting a terminal; test valid fragmentation separately. Preserve legacy behavior. |
| A quiet pull will notice the peer | At ASGI 2.3 and 2.4 the existing response's receive owner detects disconnect, drains the quiet body, then releases. No synthetic terminal. | Reuse the owner, not another receiver loop. This does not prove pre-adoption cleanup or provider cancellation. |
| Any later record can repair or reverse the outcome | Schema examples and a small decision oracle distinguish a complete first terminal, an unframed or unsupported record, and a later contradictory terminal. | Latch the first valid terminal, not EOF or the latest message. |

Characterization uses local, synthetic ASGI boundaries; the oracle is not a
production decoder. The [pre-adoption and Node HTTP probes](agent-service-session-conformance.md)
show why request-owned cleanup and record-local validation are required; they
do not qualify a real scoped lease or compiled client. Qualification before exposure must exercise pre-adoption
cancellation, loss on first send, byte fragmentation (including partial UTF-8
and CR/LF framing), no release before drain, grant expiry during delivery and
blocked cleanup; spy on real dispatch and committed effects. Keep known and
unknown outcome tests across compiled browser/IDE/SDK clients distinct from
hosted acceptance, actual provider cancellation and restart recovery.
