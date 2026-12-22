"""Unexposed FastAPI composition of the real store and SSE owners for B1–B4.

There is no import from a production composer or installable command. The only
runtime port is a trusted, cooperatively cancellable read-only fixture; no
request can supply a provider, tool, definition body or credential source.
"""

from __future__ import annotations

import asyncio
import math
from collections.abc import AsyncGenerator, AsyncIterator, Callable
from contextlib import asynccontextmanager
from typing import Protocol, cast

from fastapi import APIRouter, FastAPI, Request
from fastapi.routing import APIRoute
from starlette.responses import JSONResponse, Response
from starlette.types import ASGIApp, Receive, Scope, Send

from web.server.session_store import (
    InMemorySessionStore,
    RevisionedSession,
    SessionDraining,
    SessionLimitReached,
    SessionMutationLease,
    SessionRevisionChanged,
    SessionScope,
    SessionTurnConflict,
    WebSession,
)

from .native_session_profile import LoopbackProfile, Problem, Refused, read_command, refuse_replay
from .native_session_stream import (
    Content,
    End,
    OwnedFixtureResponse,
    RequestClaim,
    TurnProgress,
    cleanup,
    frames,
)

_PREFIX = "/v1/workspaces/{workspace_id}/sessions"
_PRINCIPAL = "local:user"
_DEFINITION = "read-only"
_NO_STORE = {"Cache-Control": "no-store"}


class ReadOnlyRuntime(Protocol):
    """Trusted test runtime: turns read only, with no detached work or mutation.

    A turn must observe its stop event during a quiet pull. Cleanup runs in the
    sender's task and is not interrupted by a transport stop. Reset can change
    local state; only successful return confirms its commit. Test observations
    of dispatch are not mutable conversation state.
    """

    async def initialize(self) -> None: ...

    def turn(
        self, message: str, stop_requested: asyncio.Event
    ) -> AsyncGenerator[Content | End, None]: ...

    async def reset(self) -> None: ...

    async def close(self) -> None: ...


class _PeerGone(Response):
    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        # No status or headers can be delivered after a known disconnect.
        return


def _metadata(snapshot: RevisionedSession) -> dict[str, str]:
    return {
        "session_id": snapshot.session.session_id,
        "definition_id": _DEFINITION,
        "definition_revision": "fixture-1",
        "revision": snapshot.revision,
        "state": "busy" if snapshot.busy else "ready",
    }


async def _initialize(runtime: ReadOnlyRuntime, stop_requested: asyncio.Event) -> None:
    initialization = asyncio.create_task(runtime.initialize())
    stopped = asyncio.create_task(stop_requested.wait())
    try:
        await asyncio.wait((initialization, stopped), return_when=asyncio.FIRST_COMPLETED)
        if stop_requested.is_set():
            raise Refused(Problem.UNAVAILABLE)
        initialization.result()
    finally:
        for task in (initialization, stopped):
            if not task.done():
                task.cancel()
        await asyncio.gather(initialization, stopped, return_exceptions=True)


def create_fixture(
    profile: LoopbackProfile,
    build: Callable[[], ReadOnlyRuntime],
    *,
    capacity: int = 1,
    budget: float = 2.0,
    route_class: type[APIRoute] = APIRoute,
) -> ASGIApp:
    """Compose a test-only ASGI app, never a listening server."""
    if not math.isfinite(budget) or budget <= 0:
        raise ValueError("fixture requires a finite positive phase budget")
    store = InMemorySessionStore(capacity)
    retirements: set[asyncio.Task[bool]] = set()
    startup_owners: set[asyncio.Task[None]] = set()
    reset_owners: set[asyncio.Task[RevisionedSession | Problem | None]] = set()

    async def retire(session: WebSession, lease: SessionMutationLease | None) -> bool:
        try:
            if lease is not None:
                await lease.settled.wait()
                if not lease.released.is_set():
                    return False
            await cast(ReadOnlyRuntime, session.agent).close()
            await store.finish_revisioned_drain(session)
        except (Exception, asyncio.CancelledError):
            return False  # Owned cleanup failed; do not cancel its HTTP waiter.
        return True

    def start_retirement(
        session: WebSession, lease: SessionMutationLease | None
    ) -> asyncio.Task[bool]:
        retirement = asyncio.create_task(retire(session, lease))
        retirements.add(retirement)
        retirement.add_done_callback(retirements.discard)
        return retirement

    async def take_retirement(scope: SessionScope) -> asyncio.Task[bool] | None:
        try:
            session, lease = await store.begin_revisioned_drain(scope)
        except SessionDraining:
            return None
        return start_retirement(session, lease)

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        try:
            yield
        finally:

            async def drain() -> None:
                pending, startups = await store.begin_revisioned_shutdown()
                for session, lease in pending:
                    start_retirement(session, lease)
                await asyncio.gather(*(startup.wait() for startup in startups), *retirements)
                if await store.count():
                    raise RuntimeError("fixture runtime cleanup unconfirmed at shutdown")

            await cleanup(drain())

    app = FastAPI(
        lifespan=lifespan, redirect_slashes=False, openapi_url=None, docs_url=None, redoc_url=None
    )
    router = APIRouter(prefix=_PREFIX, route_class=route_class)

    async def refuse(_request: Request, failure: Exception) -> JSONResponse:
        if not isinstance(failure, Refused):
            raise failure
        return failure.problem.response()

    app.add_exception_handler(Refused, refuse)

    def authorize(workspace: str, session_id: str = "") -> SessionScope:
        profile.require_current()
        if not store.accepting_owned:
            raise Refused(Problem.UNAVAILABLE)
        if workspace != profile.workspace:
            raise Refused(Problem.SESSION if session_id else Problem.TARGET)
        return SessionScope(_PRINCIPAL, profile.workspace, session_id)

    async def inspect(scope: SessionScope) -> RevisionedSession:
        snapshot = await store.inspect_revisioned(scope)
        if snapshot is None:
            raise Refused(Problem.SESSION)
        return snapshot

    async def claim(scope: SessionScope, expected: str) -> SessionMutationLease:
        try:
            return await store.claim_revisioned(scope, expected)
        except SessionDraining as exc:
            raise Refused(Problem.SESSION) from exc
        except SessionRevisionChanged as exc:
            raise Refused(Problem.STALE) from exc
        except SessionTurnConflict as exc:
            raise Refused(Problem.BUSY) from exc

    @router.post("")
    async def create(request: Request, workspace_id: str) -> Response:
        scope = authorize(workspace_id)
        command = await read_command(request, {"definition_id"}, budget)
        profile.require_current()
        if command["definition_id"] != _DEFINITION:
            raise Refused(Problem.TARGET)
        try:
            reservation = await store.reserve_owned_scope(scope.principal_id, scope.workspace_id)
        except SessionLimitReached as exc:
            raise Refused(Problem.CAPACITY) from exc
        except SessionDraining as exc:
            raise Refused(Problem.UNAVAILABLE) from exc
        startup = reservation.startup
        assert startup is not None

        prepared: asyncio.Future[ReadOnlyRuntime | Problem] = (
            asyncio.get_running_loop().create_future()
        )

        async def start() -> None:
            runtime = None
            try:
                profile.require_current()
                if startup.stop_requested.is_set():
                    raise Refused(Problem.UNAVAILABLE)
                runtime = build()
                await _initialize(runtime, startup.stop_requested)
                prepared.set_result(runtime)
                decisions = (
                    asyncio.create_task(startup.settled.wait()),
                    asyncio.create_task(startup.stop_requested.wait()),
                )
                try:
                    await asyncio.wait(decisions, return_when=asyncio.FIRST_COMPLETED)
                finally:
                    for task in decisions:
                        if not task.done():
                            task.cancel()
                    await asyncio.gather(*decisions, return_exceptions=True)
            except (Exception, asyncio.CancelledError) as exc:
                if not prepared.done():
                    prepared.set_result(
                        exc.problem if isinstance(exc, Refused) else Problem.UNAVAILABLE
                    )
            finally:
                if not startup.settled.is_set():
                    confirmed = False
                    try:
                        if runtime is not None:
                            await runtime.close()
                        confirmed = True
                    except (Exception, asyncio.CancelledError):
                        pass  # Settled startup, but no returned capacity.
                    finally:
                        await store.settle_owned_startup(reservation, cleanup_confirmed=confirmed)

        async def watch_peer() -> None:
            # The final body frame has already been consumed; this is the only
            # receiver until publication. Any further message ends preparation.
            try:
                await request.receive()
            except Exception:
                pass
            startup.stop_requested.set()

        owner = asyncio.create_task(start())
        startup_owners.add(owner)
        owner.add_done_callback(startup_owners.discard)
        peer = asyncio.create_task(watch_peer())
        try:
            async with asyncio.timeout(budget):
                await asyncio.wait((prepared, peer), return_when=asyncio.FIRST_COMPLETED)
                if peer.done():
                    return _PeerGone()
                ready = prepared.result()
                profile.require_current()
                if isinstance(ready, Problem):
                    raise Refused(ready)
                # Only this live request publishes. Until then the startup
                # task retains responsibility for closing the prepared runtime.
                session = await store.complete_initialization(reservation, ready)
        except (TimeoutError, SessionDraining) as exc:
            if peer.done():
                return _PeerGone()
            profile.require_current()
            raise Refused(Problem.UNAVAILABLE) from exc
        finally:
            peer.cancel()
            if not startup.settled.is_set():
                startup.stop_requested.set()
        assert session.revision is not None
        return JSONResponse(
            _metadata(RevisionedSession(session, session.revision, False)),
            201,
            headers={
                **_NO_STORE,
                "Location": f"{_PREFIX.format(workspace_id=scope.workspace_id)}/{session.session_id}",
            },
        )

    @router.get("/{session_id}")
    async def get(workspace_id: str, session_id: str) -> Response:
        snapshot = await inspect(authorize(workspace_id, session_id))
        profile.require_current()
        return JSONResponse(_metadata(snapshot), headers=_NO_STORE)

    @router.post("/{session_id}/reset")
    async def reset(request: Request, workspace_id: str, session_id: str) -> Response:
        scope = authorize(workspace_id, session_id)
        snapshot = await inspect(scope)
        command = await read_command(request, {"expected_revision"}, budget)
        profile.require_current()
        lease = await claim(scope, command["expected_revision"])
        runtime = cast(ReadOnlyRuntime, snapshot.session.agent)

        async def run_reset() -> RevisionedSession | Problem | None:
            try:
                profile.require_current()
                if lease.stop_requested.is_set():
                    raise Refused(Problem.SESSION)
                try:
                    async with asyncio.timeout(budget) as deadline:
                        await runtime.reset()
                    if deadline.expired():
                        raise TimeoutError("reset commit unconfirmed")
                except (Exception, asyncio.CancelledError) as exc:
                    # A failed reset may already have changed local state. Hide
                    # it before release; retirement waits for this exact lease.
                    await take_retirement(scope)
                    raise Refused(Problem.UNAVAILABLE) from exc
            except Refused as exc:
                return exc.problem
            finally:
                ready = await store.release_mutation(lease)
            return ready

        owner = asyncio.create_task(run_reset())
        reset_owners.add(owner)
        owner.add_done_callback(reset_owners.discard)
        try:
            async with asyncio.timeout(budget):
                ready = await asyncio.shield(owner)
        except TimeoutError as exc:
            profile.require_current()
            raise Refused(Problem.UNAVAILABLE) from exc
        profile.require_current()
        if isinstance(ready, Problem):
            raise Refused(ready)
        if ready is None:
            raise Refused(Problem.SESSION)
        return JSONResponse(_metadata(ready), headers=_NO_STORE)

    @router.post("/{session_id}/turns")
    async def turn(request: Request, workspace_id: str, session_id: str) -> Response:
        scope = authorize(workspace_id, session_id)
        snapshot = await inspect(scope)
        command = await read_command(request, {"message", "expected_revision"}, budget)
        profile.require_current()
        owner: RequestClaim = request.state.fixture_claim
        lease = owner.lease = await claim(scope, command["expected_revision"])
        runtime = cast(ReadOnlyRuntime, snapshot.session.agent)

        def can_start() -> bool:
            return not (profile.revoked.is_set() or lease.stop_requested.is_set())

        progress = TurnProgress()
        return OwnedFixtureResponse(
            frames(
                lambda: runtime.turn(command["message"], lease.stop_requested), can_start, progress
            ),
            owner,
            profile.revoked,
            budget,
            progress,
        )

    @router.delete("/{session_id}")
    async def close(request: Request, workspace_id: str, session_id: str) -> Response:
        scope = authorize(workspace_id, session_id)
        await inspect(scope)
        refuse_replay(request)
        profile.require_current()
        retirement = await take_retirement(scope)
        if retirement is None:
            raise Refused(Problem.SESSION)
        try:
            async with asyncio.timeout(budget):
                closed = await asyncio.shield(retirement)
        except TimeoutError:
            closed = False
        profile.require_current()
        return Response(status_code=204, headers=_NO_STORE) if closed else Problem.CLOSE.response()

    app.include_router(router)

    async def request_owner(scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await app(scope, receive, send)
            return
        # Enforce raw authority before routing can generate redirects/errors.
        try:
            profile.authenticate(Request(scope))
        except Refused as failure:
            await failure.problem.response()(scope, receive, send)
            return
        owner = RequestClaim(store)
        scope.setdefault("state", {})["fixture_claim"] = owner
        try:
            await app(scope, receive, send)
        finally:
            await owner.release_unadopted()

    return request_owner
