# Native session binding: unexposed qualification fixture

The [B1–B4 decision](https://github.com/anvai-labs/victor/discussions/2116#discussioncomment-20612887)
approves qualification in an **unexposed fixture only**. This composition is in
`tests/unit/web/native_session_fixture.py`. It is not imported by `victor serve`,
core FastAPI, or the web app; it does not listen on a socket. The
[tracker](victor-agent-service-plan.md) owns status. The decision does not accept
FEP-0039 or ADR-034 as a whole, and neither preview schema is a generation input.

## One store, one mutation owner, one sender

```text
raw ASGI authority + local fixture key → exact configured workspace / session
             → reserve and prepare → request publishes ready, or startup closes
             → compare expected revision and claim existing turn slot
                 reset: commit, or hide uncertain local state before release
                 turn:  request owns → response adopts → existing SSE sender drains
             → retire: hide immediately → wait for the claim → close → return slot
```

| Boundary | Fixture choice and evidence |
| --- | --- |
| Local credential and authority | Validate the configured literal loopback Host and ASGI peer, exactly one `Authorization: VictorKey …` in a fixture-only namespace, and a constant-time comparison using the standard library. No query, cookie, browser Origin, forwarded authority, Bearer, legacy key, or alternate auth path. The outer ASGI boundary authenticates before routing, target lookup, construction and dispatch. Refusal carries the configured challenge; automatic route redirects are disabled. This does not qualify provisioning, a real proxy, or hosted grants. |
| Admission and isolation | `InMemorySessionStore` uses its existing lock, reservation accounting and turn-slot map for all five operations. It rejects stale intent and rotates revisions both on claim and hand-back. Busy takes precedence over stale for visible targets. Missing and foreign selectors share the response. Revisioned sessions cannot be used or retired through the old unguarded API. A failed reset that may have partially changed state is hidden before releasing its claim and then retired. The fixture receives an operator-selected read-only runtime factory, not a request-defined runtime. |
| Handoff and streaming | Before adoption, the ASGI request owner releases an unstarted claim on cancellation. After adoption, `ChatSSEResponse` owns body pull and close. Failed first send does not invoke the runtime; revoke-during-send rechecks before dispatch. The test runtime observes a cooperative stop event while the sole sender keeps ownership through iterator cleanup, including a finalizer already running inside a pull or close. Cleanup failure visible to the fixture quarantines the claim. Emit only bounded v2 `content` and `turn_end` records. A runtime must explicitly establish success; EOF of the runtime source does not establish it. Stopped delivery may end as a truncated HTTP body, without a protected terminal. |
| Cleanup and capacity | Startup prepares but never publishes a session: only the still-authorized create request can publish. An observed disconnect or abandonment before handoff keeps cleanup with startup. Startup, reset, and close HTTP waiters have bounded waits independent of their admitted cleanup. Initialization and close failures never make unconfirmed capacity reusable. `DELETE` hides and signals a stop, then waits for the admitted owner; further requests see absence while capacity remains held. A close timeout returns `503 close_unconfirmed` without cancelling accepted retirement. Graceful ASGI shutdown atomically refuses reservations and late publication, retires remaining ready runtimes, and waits for accepted startups to clean up and retirements to finish. These tests use cooperative fixtures; a timeout is not a hard provider stop. |

The fixture uses one configurable cooperative phase budget, limits of 256 KiB
and 1,024 ASGI request frames, a 32 KiB UTF-8 message limit, and bounded SSE
record/response bytes. Empty request frames and empty source events both count
against their work allowances. Empty observations use the same source-event allowance
as emitted observations (1,024 examined events, with a cancellation checkpoint
at least every 32). These are fixture settings, not deployed limits.
The runtime interface grants only read-only tool execution, not external writes
or detached work. A framework turn can update its own conversation under the
claim, and reset is guarded by the same owner. No live model/provider, SDK
consumer, Kanidm verifier, or external tool is qualified.
The earlier incremental decoder is still a finite reference, not a production
client. Server delivery cannot retract bytes already in an in-flight send. A
lost `201` after publication is not replayable. A disconnect not yet observed
can race publication; the fixture does not qualify idle retirement for an
unreachable session in either case.

```bash
python -m pytest tests/unit/web/test_revisioned_session_store.py \
  tests/unit/web/test_native_session_fixture.py -q
```

## Scripted-provider framework qualification

`tests/unit/web/test_native_session_framework.py` uses the real `VictorClient`,
standard agentic loop, and local `read` tool. Only the provider replies and
optional task intelligence are scripted. The fixture bridge checks the runtime's
boolean `agentic_loop_success` metadata on the framework terminal after draining
its iterator. A compatibility `stream_end` success flag alone is not evidence.
A fault-injection case removes the runtime verdict but preserves the local file
read and completion text: v2 reports `unknown`, not `succeeded`. Separate cases
capture a real loop failure with partial content, and an explicit runtime
`cancelled` outcome while delivery remains authorized. The bridge independently
caps examined framework events at 1,024 (including filtered events), with a
checkpoint every 32; reaching the cap or seeing anything after a framework
terminal leaves the verdict unknown. Neither event bound limits work inside
an upstream pull or cleanup.

Disconnect tests pin both a quiet provider pull and an already-awaited provider
finalizer. The adapter signals the existing cancellation flag, keeps the claim
and framework turn lock held during drain, and publishes no disconnected terminal.
A contender cannot reset or dispatch; after provider teardown and lock release a
fresh revision allows reset and another real read. The scripted boundary releases
its gates cooperatively. The test does not establish a maximum stop latency for
silent providers, cleanup errors hidden by downstream adapters, or external
effect status after a crash. The tested marker is an internal runtime
seam, not a newly accepted public API field.

```bash
python -m pytest tests/unit/web/test_native_session_framework.py -q
```

## Private loopback HTTP qualification

The same framework-backed fixture runs under Uvicorn/h11 on an ephemeral
`127.0.0.1` listener in the tests. A test-only HTTPX observer applies the existing
incremental reference to a bounded response prefix, separately reporting the
transport end condition. This is not a shipped client. No proxy, WS, real key
provisioning or production route is involved.

| Wire observation | What the qualification establishes |
| --- | --- |
| A quiet body reaches the observer deadline before a terminal | `unknown`; the observer never reposts. The disconnect requests stop, but reset is busy through provider finalization. After hand-back the old revision is stale; an explicit reset and new read succeed. |
| A complete success terminal arrives while final HTTP framing is held | A subsequent body deadline does not erase the latched result. Before the deadline the lease can still be busy even though equivalent terminal bytes have been sent; the client must not infer readiness or the next revision. |
| DELETE races an already-running provider finalizer while the peer stays connected | The retiring session looks missing; capacity is still charged both before provider drain and while runtime close waits. The server sends neither a terminal nor final body framing. HTTPX/h11 reports an incomplete chunked read, separately from other transport failures, and the observer reports `unknown`. A new session fits only after confirmed close. |

The observer caps its classified prefix and total body-read time; it does not
bound HTTPX's internal socket buffers, server-side work inside a pull, or actual
provider stop latency. Timing out a response read may itself close the socket.
These tests do not guarantee that a terminal will be delivered or that another
ASGI server reports truncation the same way.

```bash
python -m pytest tests/unit/web/test_native_session_framework.py \
  tests/unit/web/test_native_session_probe.py \
  tests/unit/scripts/test_session_incremental_framing.py -q
```

Before exposure, qualify real local provisioning, supported ingress and clients,
real-provider stop/reclamation, effect policy, and configured lifecycle limits.
Hosted identity, browser/WS, SDK generation/migration, durable admission/recovery,
deployment, and release are separate decisions.
