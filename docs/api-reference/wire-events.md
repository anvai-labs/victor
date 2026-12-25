# Wire Events (v1) — the universal agent event contract

One versioned JSON schema for every surface: the framework's typed events
serialize to small wire documents that the web (SSE), CLI, and TUI all render
from. The agent loop stays legible everywhere — thinking → tool_call →
tool_result → content → stream_end — without per-surface reshaping.

Source of truth: `victor/framework/wire_events.py` (`WIRE_VERSION = 1`).
The contract is additive-only within a version: consumers must ignore unknown
keys and unknown event types.

## Event types

Every document carries `"v": 1` and an `"event"` discriminator.

### `thinking`

```json
{"v": 1, "event": "thinking", "content": "The user wants the failing test fixed…"}
```

### `tool_call`

```json
{"v": 1, "event": "tool_call", "tool": "read", "arguments": {"path": "victor/framework/agent.py"}, "call_id": "call-1"}
```

Arguments are JSON-safe and size-bounded (2 KB per value). `call_id`
(optional, additive) correlates this call with its `tool_result` — needed to
render parallel tool calls; when absent, results arrive in call order.

### `tool_result`

```json
{"v": 1, "event": "tool_result", "tool": "read", "success": true, "result": "…file output…", "call_id": "call-1", "elapsed_ms": 120, "truncated": false}
```

Failed tools (including framework `tool_error` events) arrive as
`"success": false`. `result` is always the human-readable output string —
never an internal payload object. Results are truncated at 16 KB — the stream
carries previews; full results belong to the conversation. Optional additive
fields: `call_id` (see `tool_call`), `elapsed_ms` (measured tool duration),
and `truncated` (present and `true` when the output was bounded upstream or
on the wire).

### `content`

```json
{"v": 1, "event": "content", "content": "The bug is in the retry loop: "}
```

Emitted incrementally; concatenate `content` fields to reconstruct the answer.
This holds unless the app asked for live replies, see below.

### `reply_start` and `reply_end`

Sent only to an app that asked for live replies: `"live_replies": true` in the body of
`POST /chat/wire-stream`, or `client.stream(message, live_replies=True)`.

```json
{"v": 1, "event": "reply_start", "reply_id": "b2", "replaces": "a1"}
{"v": 1, "event": "content", "reply_id": "b2", "content": "The bug is in "}
{"v": 1, "event": "reply_end", "reply_id": "b2", "outcome": "completed", "content": "The bug is in the retry loop."}
```

- `content` and `thinking` events between the two carry the same `reply_id`. They are
  what the model has written so far.
- `content` on `reply_end` is the final text. It takes the place of the pieces, and may be
  empty. **Do not join the pieces of several replies to rebuild the answer.**
- `outcome` is `completed`, `incomplete` (the provider cut the reply off) or `failed`.
  A failed reply has no `content`: discard what was shown of it.
- `replaces` names the failed reply that this one repeats, after a lost connection.
- Every `reply_start` gets exactly one `reply_end` while the app keeps reading.
- A turn may still arrive as plain `content` events without a `reply_id`. This happens when
  a policy has to check the reply first, when `agentic_loop.live_replies` is `off`, for
  providers whose text is still cleaned up, and for planned or exact-word answers.

### `error`

```json
{"v": 1, "event": "error", "message": "provider timeout after 120s"}
```

In-stream failures are surfaced as an `error` event *before* the terminal
`stream_end` — a consumer never sees a silently truncated stream.

### `stream_end`

```json
{"v": 1, "event": "stream_end"}
```

Exactly one per stream, always last.

## Consuming over SSE

The web server exposes the stream at `POST /chat/stream`
(`web/server/main.py`), framed as Server-Sent Events:

```bash
curl -N -X POST http://localhost:8000/chat/stream \
  -H "Content-Type: application/json" \
  -d '{"message": "Find and fix the failing test"}'
```

```
data: {"v": 1, "event": "thinking", "content": "…"}

data: {"v": 1, "event": "tool_call", "tool": "shell", "arguments": {"cmd": "pytest -x"}}

data: {"v": 1, "event": "tool_result", "tool": "shell", "success": true, "result": "1 failed…"}

data: {"v": 1, "event": "content", "content": "The failure is caused by…"}

data: {"v": 1, "event": "stream_end"}
```

Pass `"session_id"` (from `POST /session/token`) to continue an existing
conversation; the response's `X-Session-Id` header identifies the session
serving the stream.

## Session metrics

`GET /session/{session_id}/metrics` (same API key auth as the other REST
endpoints) returns per-session runtime telemetry — the framework's session
metrics (tokens, context size) plus the last turn's cost record — without
touching the websocket:

```
GET /session/<id>/metrics

{
  "session_id": "<id>",
  "metrics": {"context_tokens": 591745, ...},
  "last_turn": {"tokens_in": 12000, "cost_usd": 0.04, ...}
}
```

Returns `404` for an unknown session; agents without the telemetry port
return just `{"session_id": ...}`. Useful for watching context growth while
a long agent turn streams (e.g. detecting the runaway-context failure mode
behind repeated tool timeouts).

## Consuming in Python

```python
from victor.framework.client import VictorClient
from victor.framework.session_config import SessionConfig
from victor.framework.wire_events import stream_wire_events

client = VictorClient(SessionConfig())
async for wire in stream_wire_events(client, "Analyze this code"):
    print(wire["event"], wire.get("content", ""))
```

`stream_wire_events` guarantees the termination contract (one `stream_end`,
errors surfaced) regardless of how the underlying stream ends.

## Rendering wire events

`victor.ui.chat_app.event_mapping.map_wire_event` translates one wire event
into the same UI-agnostic `RenderAction` vocabulary the Chainlit chat app
renders from (token / thinking step / tool start / tool end / error), so any
Python surface consuming this contract inherits the reference render
semantics. Unknown event types map to an ignore action — additive contract
growth never crashes a renderer. Parity between the wire path and the
in-process path is pinned by
`tests/unit/ui/chat_app/test_wire_render_parity.py`.
