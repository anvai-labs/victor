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
| Handoff and streaming | Before adoption, the ASGI request owner releases an unstarted claim on cancellation. After adoption, `ChatSSEResponse` owns body pull and close. Failed first send does not invoke the runtime; revoke-during-send rechecks before dispatch. The test runtime observes a cooperative stop event while the sole sender keeps ownership through iterator cleanup, including a finalizer already running inside a pull or close. Cleanup failure quarantines the claim. Emit only bounded v2 `content` and `turn_end` records. A runtime must explicitly establish success; EOF of the runtime source does not establish it. Stopped delivery may end as a truncated HTTP body, without a protected terminal. |
| Cleanup and capacity | Startup prepares but never publishes a session: only the still-authorized create request can publish. An observed disconnect or abandonment before handoff keeps cleanup with startup. Startup, reset, and close HTTP waiters have bounded waits independent of their admitted cleanup. Initialization and close failures never make unconfirmed capacity reusable. `DELETE` hides and signals a stop, then waits for the admitted owner; further requests see absence while capacity remains held. A close timeout returns `503 close_unconfirmed` without cancelling accepted retirement. Graceful ASGI shutdown atomically refuses reservations and late publication, retires remaining ready runtimes, and waits for accepted startups to clean up and retirements to finish. These tests use cooperative fixtures; a timeout is not a hard provider stop. |

The fixture uses one configurable cooperative phase budget, limits of 256 KiB
and 1,024 ASGI request frames, a 32 KiB UTF-8 message limit, and bounded SSE
record/response bytes. Empty request frames and empty source events both count
against their work allowances. Empty observations use the same source-event allowance
as emitted observations (1,024 examined events, with a cancellation checkpoint
at least every 32). These are fixture settings, not deployed limits.
The runtime interface assumes turns do not mutate session or external state and do not detach work. Reset is the only local mutation exercised. A
bound filesystem read verifies one authorized dispatch without writes; no real
model/provider, SDK consumer, Kanidm verifier, or external tool is qualified.
The earlier incremental decoder is still a finite reference, not a production
client. Server delivery cannot retract bytes already in an in-flight send. A
lost `201` after publication is not replayable. A disconnect not yet observed
can race publication; the fixture does not qualify idle retirement for an
unreachable session in either case.

```bash
python -m pytest tests/unit/web/test_revisioned_session_store.py \
  tests/unit/web/test_native_session_fixture.py -q
```

Before exposure, qualify real local provisioning, the supported ingress and
clients, actual framework runtime outcome and quiescence, effect policy and
bounded cleanup. Hosted identity, browser/WS, SDK generation/migration,
durable admission/recovery, deployment, and release are separate decisions.
