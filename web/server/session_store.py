"""Injectable session store for the web server (P0-B of the UX action plan).

Replaces the module-level ``SESSION_AGENTS``/``SESSION_TOKENS``/``SESSION_LOCK``
dicts in ``main.py`` with a typed, self-locking store behind a small protocol,
so alternative backends (service-backed, Redis) can drop in without touching
endpoint code.

Design notes (derived from the previous inline implementation's usage sites):

- Sessions are a typed entity (:class:`WebSession`), not stringly-keyed dicts.
- The store owns its lock. Critical sections cover only state mutation —
  callers construct agents *before* ``add()`` and shut them down *after*
  ``pop_idle()``/``pop_all()`` return. The previous implementation held the
  global lock across ``await agent.initialize()`` (one cold init blocked every
  other connect and heartbeat) and across ``await agent.shutdown()`` in the
  cleanup loop; the protocol shape makes that mistake impossible to repeat.
- The session cap is shared by ``add()`` and reservations. The web routes
  reserve before client construction and convert the reservation into a connected
  session atomically; ``has_capacity()`` is only advisory for token issuance.
- The token index lives with the store so removing a session always revokes
  its token in the same critical section.
- Scoped admission (ADR-034 / VAS-06b) reserves capacity before agent
  construction. A reservation is a time-bounded capability: only the exact
  immutable object returned by the store can advance RESERVED → INITIALIZING →
  ACTIVE. Scope keys hide a known session ID from another principal or
  workspace, while connection ownership and the single turn lease remain
  independent. Process-local scoped token indexes also record the store epoch;
  signing and the wire envelope remain a later VAS-06d concern.
"""

from __future__ import annotations

import asyncio
import time
import uuid
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Dict, List, Optional, Protocol, Tuple, runtime_checkable


@dataclass(frozen=True, slots=True)
class SessionScope:
    """Server-owned identity for one in-process chat session."""

    principal_id: str
    workspace_id: str
    session_id: str


def legacy_web_scope(session_id: str) -> SessionScope:
    """The one compatibility namespace used by the keyless/shared-key web app.

    This is not a verified user or workspace grant. Only the session ID comes
    from the transport; callers cannot choose either namespace component.
    """
    return SessionScope("legacy:shared", "legacy:default", session_id)


class SessionState(Enum):
    """Admission states used by the scoped in-memory store."""

    RESERVED = "reserved"
    INITIALIZING = "initializing"
    ACTIVE = "active"
    DRAINING = "draining"
    REMOVED = "removed"


@dataclass(frozen=True, slots=True)
class OwnedStartup:
    stop_requested: asyncio.Event = field(default_factory=asyncio.Event)
    settled: asyncio.Event = field(default_factory=asyncio.Event)


@dataclass(frozen=True, slots=True)
class SessionReservation:
    """A capacity reservation created before an agent is constructed."""

    reservation_id: str
    scope: SessionScope
    state: SessionState
    lease_expires_at: float
    startup: OwnedStartup | None = field(default=None, compare=False, repr=False)


@dataclass(frozen=True, slots=True)
class SessionTurnLease:
    """The single admitted turn for one scoped session."""

    scope: SessionScope
    turn_id: str


@dataclass(frozen=True, slots=True)
class SessionMutationLease(SessionTurnLease):
    """Exact request claim, retained until the mutation's owner drains."""

    stop_requested: asyncio.Event = field(default_factory=asyncio.Event, compare=False)
    released: asyncio.Event = field(default_factory=asyncio.Event, compare=False)
    settled: asyncio.Event = field(default_factory=asyncio.Event, compare=False)


@dataclass(frozen=True, slots=True)
class ScopedSessionToken:
    """Process-local token index fields; signing and wire format remain VAS-06d."""

    token: str
    token_nonce: str
    scope: SessionScope
    store_epoch: str
    issued_at: float
    expires_at: float


@dataclass
class WebSession:
    """State for one logical chat session served over the websocket."""

    session_id: str
    agent: Any
    session_token: Optional[str] = None
    scope: Optional[SessionScope] = None
    state: SessionState = SessionState.ACTIVE
    created_at: float = field(default_factory=time.time)
    last_activity: float = field(default_factory=time.time)
    connection_count: int = 0
    revision: str | None = None


@dataclass(frozen=True, slots=True)
class RevisionedSession:
    """Snapshot under the store lock; the runtime is borrowed, not a lease."""

    session: WebSession
    revision: str
    busy: bool


class SessionLimitReached(RuntimeError):
    """Raised when the store is at its session cap."""


class PrincipalSessionLimitReached(RuntimeError):
    """Raised when one principal already holds the configured session budget."""


class SessionReservationExpired(RuntimeError):
    """Raised when initialization is attempted after its bounded lease expired."""


class SessionReservationInvalid(RuntimeError):
    """Raised when a reservation token does not match current server state."""


class SessionConnectionLimitReached(RuntimeError):
    """Raised when a session already holds its configured connection bound."""


class SessionDraining(RuntimeError):
    """Raised when a draining session cannot admit more work or connections."""


class SessionTurnConflict(RuntimeError):
    """Raised when a session already owns an active turn."""


class SessionRevisionChanged(RuntimeError):
    """The caller's expected revision no longer represents current intent."""


class SessionTokenRejected(RuntimeError):
    """Raised when a process-local scoped token is invalid or no longer admitted."""


@runtime_checkable
class SessionStore(Protocol):
    """Minimal async protocol the web endpoints program against."""

    async def get(self, session_id: str) -> Optional[WebSession]: ...

    async def contains(self, session_id: str) -> bool: ...

    async def count(self) -> int: ...

    async def active_count(self) -> int: ...

    async def has_capacity(self, principal_id: Optional[str] = None) -> bool: ...

    async def touch(self, session_id: str) -> None: ...

    async def acquire_connection(self, session_id: str) -> Optional[WebSession]: ...

    async def release_connection(self, session_id: str) -> None: ...

    async def add(self, session: WebSession) -> Tuple[WebSession, bool]: ...

    async def pop_idle(self, idle_timeout: float) -> List[WebSession]: ...

    async def pop_all(self) -> List[WebSession]: ...

    async def bind_token(self, token: str, session_id: str) -> None: ...

    async def revoke_token(self, token: str) -> None: ...

    async def reserve_legacy_session(self) -> SessionReservation: ...

    async def discard_reservation(self, reservation: SessionReservation) -> None: ...

    async def reserve_scope(self, principal_id: str, workspace_id: str) -> SessionReservation: ...

    async def begin_initialization(self, reservation: SessionReservation) -> SessionReservation: ...

    async def complete_initialization(
        self,
        reservation: SessionReservation,
        agent: Any,
        *,
        connect: bool = False,
        session_token: Optional[str] = None,
    ) -> WebSession: ...

    async def fail_initialization(self, reservation: SessionReservation) -> None: ...

    async def get_scoped(self, scope: SessionScope) -> Optional[WebSession]: ...

    async def contains_scoped(self, scope: SessionScope) -> bool: ...

    async def touch_scoped(self, scope: SessionScope) -> None: ...

    async def acquire_scoped_connection(self, scope: SessionScope) -> Optional[WebSession]: ...

    async def release_scoped_connection(self, scope: SessionScope) -> None: ...

    async def acquire_turn(self, scope: SessionScope, turn_id: str) -> SessionTurnLease: ...

    async def release_turn(self, scope: SessionScope, turn_id: str) -> None: ...

    async def begin_drain(self, scope: SessionScope) -> WebSession: ...

    async def pop_scope(self, scope: SessionScope) -> Optional[WebSession]: ...

    async def bind_scoped_token(
        self,
        scope: SessionScope,
        token: str,
        token_nonce: str,
        issued_at: float,
        expires_at: float,
    ) -> ScopedSessionToken: ...

    async def resolve_scoped_token(
        self, token: ScopedSessionToken, expected_scope: SessionScope
    ) -> WebSession: ...

    async def revoke_scoped_token(self, token: str) -> None: ...


class InMemorySessionStore:
    """Single-process store with the same semantics the inline dicts had."""

    def __init__(
        self,
        max_sessions: int,
        *,
        max_sessions_per_principal: Optional[int] = None,
        max_connections_per_session: Optional[int] = None,
        reservation_lease_seconds: float = 30.0,
        clock: Optional[Callable[[], float]] = None,
    ) -> None:
        if max_sessions < 1:
            raise ValueError("max_sessions must be positive")
        if max_sessions_per_principal is not None and max_sessions_per_principal < 1:
            raise ValueError("max_sessions_per_principal must be positive")
        if max_connections_per_session is not None and max_connections_per_session < 1:
            raise ValueError("max_connections_per_session must be positive")
        if reservation_lease_seconds <= 0:
            raise ValueError("reservation_lease_seconds must be positive")

        self._max_sessions = max_sessions
        self._max_sessions_per_principal = max_sessions_per_principal
        self._max_connections_per_session = max_connections_per_session
        self._reservation_lease_seconds = reservation_lease_seconds
        self._clock = clock or time.monotonic
        self.store_epoch = uuid.uuid4().hex
        self._sessions: Dict[str, WebSession] = {}
        self._scoped_sessions: Dict[SessionScope, WebSession] = {}
        self._reservations: Dict[str, SessionReservation] = {}
        self._turn_leases: Dict[SessionScope, str | SessionMutationLease] = {}
        self._scoped_tokens: Dict[str, ScopedSessionToken] = {}
        self._token_nonces: Dict[Tuple[SessionScope, str], str] = {}
        self._scope_tokens: Dict[SessionScope, set[str]] = {}
        self._tokens: Dict[str, str] = {}
        self._lock = asyncio.Lock()
        self._accepting_owned = True

    @property
    def accepting_owned(self) -> bool:
        """Read the same shutdown fence used by owned reservation and publication."""
        return self._accepting_owned

    def _active_count(self) -> int:
        return len(self._scoped_sessions)

    def _principal_count(self, principal_id: str) -> int:
        return sum(
            1 for scope in self._scoped_sessions if scope.principal_id == principal_id
        ) + sum(
            1
            for reservation in self._reservations.values()
            if reservation.scope.principal_id == principal_id
        )

    def _expire_reservations(self) -> None:
        now = self._clock()
        expired = [
            reservation_id
            for reservation_id, reservation in self._reservations.items()
            if now >= reservation.lease_expires_at
        ]
        for reservation_id in expired:
            self._reservations.pop(reservation_id, None)

    def _assert_capacity(self, principal_id: str) -> None:
        if self._active_count() + len(self._reservations) >= self._max_sessions:
            raise SessionLimitReached(f"Session limit reached ({self._max_sessions})")
        if (
            self._max_sessions_per_principal is not None
            and self._principal_count(principal_id) >= self._max_sessions_per_principal
        ):
            raise PrincipalSessionLimitReached(
                f"Principal session limit reached ({self._max_sessions_per_principal})"
            )

    def _new_session_id(self, *, legacy: bool = False) -> str:
        while True:
            value = uuid.uuid4()
            session_id = str(value) if legacy else value.hex
            if session_id not in self._sessions and session_id not in self._reservations:
                return session_id

    def _admitted_reservation(
        self, reservation: SessionReservation, expected_state: SessionState
    ) -> SessionReservation:
        stored = self._reservations.get(reservation.reservation_id)
        if stored != reservation or stored.state is not expected_state:
            raise SessionReservationInvalid(
                f"Reservation {reservation.reservation_id} is no longer admitted"
            )
        if self._clock() >= stored.lease_expires_at:
            self._reservations.pop(stored.reservation_id, None)
            raise SessionReservationExpired(f"Reservation {stored.reservation_id} expired")
        return stored

    def _remove_session_locked(self, session: WebSession) -> None:
        scope = session.scope
        if scope is None:
            self._sessions.pop(session.session_id, None)
        else:
            self._scoped_sessions.pop(scope, None)
            if self._sessions.get(session.session_id) is session:
                self._sessions.pop(session.session_id, None)
            self._turn_leases.pop(scope, None)
            for token in self._scope_tokens.pop(scope, set()):
                record = self._scoped_tokens.pop(token, None)
                if record is not None:
                    self._token_nonces.pop((record.scope, record.token_nonce), None)
        if session.session_token:
            self._tokens.pop(session.session_token, None)
        session.state = SessionState.REMOVED

    def _unrevisioned_session(self, session_id: str) -> WebSession | None:
        session = self._sessions.get(session_id)
        return session if session is not None and session.revision is None else None

    async def get(self, session_id: str) -> Optional[WebSession]:
        async with self._lock:
            return self._unrevisioned_session(session_id)

    async def contains(self, session_id: str) -> bool:
        return await self.get(session_id) is not None

    async def count(self) -> int:
        async with self._lock:
            self._expire_reservations()
            return self._active_count() + len(self._reservations)

    async def active_count(self) -> int:
        async with self._lock:
            return self._active_count()

    async def has_capacity(self, principal_id: Optional[str] = None) -> bool:
        async with self._lock:
            self._expire_reservations()
            if self._active_count() + len(self._reservations) >= self._max_sessions:
                return False
            if principal_id is not None:
                limit = self._max_sessions_per_principal
                return limit is None or self._principal_count(principal_id) < limit
            return True

    async def touch(self, session_id: str) -> None:
        async with self._lock:
            session = self._unrevisioned_session(session_id)
            if session is not None:
                session.last_activity = time.time()

    async def acquire_connection(self, session_id: str) -> Optional[WebSession]:
        """Atomically touch + increment connection count for an existing session."""
        async with self._lock:
            session = self._unrevisioned_session(session_id)
            if session is None:
                return None
            if session.state is SessionState.DRAINING:
                raise SessionDraining(f"Session {session_id} is draining")
            if (
                self._max_connections_per_session is not None
                and session.connection_count >= self._max_connections_per_session
            ):
                raise SessionConnectionLimitReached(
                    f"Session connection limit reached ({self._max_connections_per_session})"
                )
            session.last_activity = time.time()
            session.connection_count += 1
            return session

    @staticmethod
    def _release_connection_locked(session: Optional[WebSession]) -> None:
        if session is not None and session.connection_count > 0:
            session.connection_count -= 1
            if session.connection_count == 0:
                session.last_activity = time.time()

    async def release_connection(self, session_id: str) -> None:
        async with self._lock:
            self._release_connection_locked(self._sessions.get(session_id))

    async def add(self, session: WebSession) -> Tuple[WebSession, bool]:
        """Insert a new session, enforcing the cap atomically.

        Returns ``(session, True)`` on insert, or ``(existing, False)`` if a
        concurrent connect already created this session id (the caller should
        discard its duplicate agent). Raises :class:`SessionLimitReached` at cap.
        """
        async with self._lock:
            self._expire_reservations()
            existing = self._sessions.get(session.session_id)
            if existing is not None:
                if existing.revision is not None:
                    raise SessionReservationInvalid("session identifier unavailable")
                return existing, False
            if session.session_id in self._reservations:
                raise SessionReservationInvalid(f"Session {session.session_id} is reserved")
            scope = session.scope or legacy_web_scope(session.session_id)
            self._assert_capacity(scope.principal_id)
            self._publish_session_locked(session)
            return session, True

    def _publish_session_locked(self, session: WebSession) -> None:
        if session.scope is None:
            session.scope = legacy_web_scope(session.session_id)
        self._scoped_sessions[session.scope] = session
        self._sessions[session.session_id] = session
        session.state = SessionState.ACTIVE
        if session.session_token:
            self._tokens[session.session_token] = session.session_id

    async def reserve_legacy_session(self) -> SessionReservation:
        """Claim a slot until startup *or its cleanup* completes.

        Unlike an externally held scoped lease, this reservation is owned by a
        running request. Expiring it mid-startup would let another client start
        before the previous one has stopped.
        """
        return await self._reserve_owned(legacy_web_scope, legacy=True)

    async def reserve_owned_scope(self, principal_id: str, workspace_id: str) -> SessionReservation:
        """Reserve before local startup; cleanup, not a timer, returns the slot."""
        if not principal_id or not workspace_id:
            raise ValueError("principal and workspace must be nonempty")
        return await self._reserve_owned(
            lambda session_id: SessionScope(principal_id, workspace_id, session_id), legacy=False
        )

    async def _reserve_owned(
        self, make_scope: Callable[[str], SessionScope], *, legacy: bool
    ) -> SessionReservation:
        async with self._lock:
            if not legacy and not self._accepting_owned:
                raise SessionDraining("owned startup is closed")
            self._expire_reservations()
            scope = make_scope(self._new_session_id(legacy=legacy))
            self._assert_capacity(scope.principal_id)
            reservation = SessionReservation(
                reservation_id=scope.session_id,
                scope=scope,
                state=SessionState.INITIALIZING,
                lease_expires_at=float("inf"),
                startup=None if legacy else OwnedStartup(),
            )
            self._reservations[reservation.reservation_id] = reservation
            return reservation

    async def discard_reservation(self, reservation: SessionReservation) -> None:
        """Discard exactly this reservation; no-op after publication or shutdown."""
        async with self._lock:
            key = reservation.reservation_id
            if self._reservations.get(key) is reservation and reservation.startup is None:
                del self._reservations[key]

    async def settle_owned_startup(
        self, reservation: SessionReservation, *, cleanup_confirmed: bool
    ) -> None:
        """End startup ownership; a failed close settles the task, not its capacity."""
        async with self._lock:
            startup = reservation.startup
            key = reservation.reservation_id
            if (
                self._reservations.get(key) is not reservation
                or startup is None
                or startup.settled.is_set()
            ):
                return
            if cleanup_confirmed:
                del self._reservations[key]
            startup.settled.set()

    async def reserve_scope(self, principal_id: str, workspace_id: str) -> SessionReservation:
        if not principal_id:
            raise ValueError("principal_id must not be empty")
        if not workspace_id:
            raise ValueError("workspace_id must not be empty")

        async with self._lock:
            self._expire_reservations()
            self._assert_capacity(principal_id)
            session_id = self._new_session_id()
            scope = SessionScope(principal_id, workspace_id, session_id)
            reservation = SessionReservation(
                reservation_id=session_id,
                scope=scope,
                state=SessionState.RESERVED,
                lease_expires_at=self._clock() + self._reservation_lease_seconds,
            )
            self._reservations[reservation.reservation_id] = reservation
            return reservation

    async def begin_initialization(self, reservation: SessionReservation) -> SessionReservation:
        async with self._lock:
            stored = self._admitted_reservation(reservation, SessionState.RESERVED)
            initializing = SessionReservation(
                reservation_id=stored.reservation_id,
                scope=stored.scope,
                state=SessionState.INITIALIZING,
                lease_expires_at=stored.lease_expires_at,
            )
            self._reservations[initializing.reservation_id] = initializing
            return initializing

    async def complete_initialization(
        self,
        reservation: SessionReservation,
        agent: Any,
        *,
        connect: bool = False,
        session_token: Optional[str] = None,
    ) -> WebSession:
        async with self._lock:
            stored = self._admitted_reservation(reservation, SessionState.INITIALIZING)
            startup = stored.startup
            if startup is not None:
                if (
                    not self._accepting_owned
                    or startup.stop_requested.is_set()
                    or startup.settled.is_set()
                ):
                    raise SessionDraining("owned startup is closed")
                if stored is not reservation or connect or session_token is not None:
                    raise ValueError(
                        "revisioned sessions require exact, connectionless initialization"
                    )
            session = WebSession(
                session_id=stored.scope.session_id,
                agent=agent,
                scope=stored.scope,
                session_token=session_token,
                connection_count=int(connect),
                revision=uuid.uuid4().hex if startup is not None else None,
            )
            del self._reservations[stored.reservation_id]
            self._publish_session_locked(session)
            if startup is not None:
                startup.settled.set()
            return session

    async def fail_initialization(self, reservation: SessionReservation) -> None:
        async with self._lock:
            stored = self._admitted_reservation(reservation, SessionState.INITIALIZING)
            if stored.startup is not None:
                raise SessionDraining("owned startup requires confirmed cleanup")
            self._reservations.pop(reservation.reservation_id, None)

    async def get_scoped(self, scope: SessionScope) -> Optional[WebSession]:
        async with self._lock:
            self._expire_reservations()
            session = self._scoped_sessions.get(scope)
            return session if session is not None and session.revision is None else None

    async def contains_scoped(self, scope: SessionScope) -> bool:
        return await self.get_scoped(scope) is not None

    async def touch_scoped(self, scope: SessionScope) -> None:
        async with self._lock:
            session = self._scoped_sessions.get(scope)
            if session is not None and session.revision is None:
                session.last_activity = time.time()

    async def acquire_scoped_connection(self, scope: SessionScope) -> Optional[WebSession]:
        async with self._lock:
            session = self._scoped_sessions.get(scope)
            if session is None or session.revision is not None:
                return None
            if session.state is SessionState.DRAINING:
                raise SessionDraining(f"Session {scope.session_id} is draining")
            if (
                self._max_connections_per_session is not None
                and session.connection_count >= self._max_connections_per_session
            ):
                raise SessionConnectionLimitReached(
                    f"Session connection limit reached ({self._max_connections_per_session})"
                )
            session.last_activity = time.time()
            session.connection_count += 1
            return session

    async def release_scoped_connection(self, scope: SessionScope) -> None:
        async with self._lock:
            self._release_connection_locked(self._scoped_sessions.get(scope))

    async def acquire_turn(self, scope: SessionScope, turn_id: str) -> SessionTurnLease:
        if not turn_id:
            raise ValueError("turn_id must not be empty")
        async with self._lock:
            session = self._scoped_sessions.get(scope)
            if session is None:
                raise SessionTurnConflict(f"Session {scope.session_id} was not found")
            if session.state is SessionState.DRAINING:
                raise SessionDraining(f"Session {scope.session_id} is draining")
            if session.revision is not None:
                raise SessionTurnConflict("revisioned session requires an expected revision")
            if scope in self._turn_leases:
                raise SessionTurnConflict(f"Session {scope.session_id} already has a turn")
            self._turn_leases[scope] = turn_id
            return SessionTurnLease(scope=scope, turn_id=turn_id)

    async def release_turn(self, scope: SessionScope, turn_id: str) -> None:
        async with self._lock:
            if self._turn_leases.get(scope) == turn_id:
                del self._turn_leases[scope]
                self._scoped_sessions[scope].last_activity = time.time()

    def _visible_revisioned(self, scope: SessionScope) -> WebSession | None:
        session = self._scoped_sessions.get(scope)
        if session is not None and session.state is SessionState.ACTIVE and session.revision:
            return session
        return None

    async def inspect_revisioned(self, scope: SessionScope) -> RevisionedSession | None:
        async with self._lock:
            session = self._visible_revisioned(scope)
            if session is None or session.revision is None:
                return None
            return RevisionedSession(session, session.revision, scope in self._turn_leases)

    async def claim_revisioned(self, scope: SessionScope, expected: str) -> SessionMutationLease:
        """Atomically compare ready state and its revision, then take the existing turn slot."""
        async with self._lock:
            session = self._visible_revisioned(scope)
            if session is None:
                raise SessionDraining("session unavailable")
            if scope in self._turn_leases:
                raise SessionTurnConflict("session busy")
            if session.revision != expected:
                raise SessionRevisionChanged("session changed")
            lease = SessionMutationLease(scope, uuid.uuid4().hex)
            self._turn_leases[scope] = lease
            session.revision = uuid.uuid4().hex
            return lease

    async def release_mutation(self, lease: SessionMutationLease) -> RevisionedSession | None:
        async with self._lock:
            if self._turn_leases.get(lease.scope) is not lease or lease.settled.is_set():
                return None
            session = self._scoped_sessions[lease.scope]
            del self._turn_leases[lease.scope]
            session.revision = uuid.uuid4().hex
            session.last_activity = time.time()
            lease.released.set()
            lease.settled.set()
            if session.state is SessionState.ACTIVE:
                return RevisionedSession(session, session.revision, False)
            return None

    async def quarantine_mutation(self, lease: SessionMutationLease) -> None:
        """Record unconfirmed cleanup without returning visibility or capacity."""
        async with self._lock:
            if self._turn_leases.get(lease.scope) is lease:
                self._scoped_sessions[lease.scope].state = SessionState.DRAINING
                lease.stop_requested.set()
                lease.settled.set()

    async def begin_revisioned_drain(
        self, scope: SessionScope
    ) -> tuple[WebSession, SessionMutationLease | None]:
        """Hide the target and signal its mutation under the same lock; keep capacity held."""
        async with self._lock:
            session = self._visible_revisioned(scope)
            if session is None:
                raise SessionDraining("session unavailable")
            return session, self._mark_revisioned_draining(scope, session)

    def _mark_revisioned_draining(
        self, scope: SessionScope, session: WebSession
    ) -> SessionMutationLease | None:
        session.state = SessionState.DRAINING
        lease = self._turn_leases.get(scope)
        if isinstance(lease, SessionMutationLease):
            lease.stop_requested.set()
            return lease
        return None

    async def begin_revisioned_shutdown(
        self,
    ) -> tuple[list[tuple[WebSession, SessionMutationLease | None]], list[asyncio.Event]]:
        """Stop admission/publication, take retirement, and return owned startups to await."""
        async with self._lock:
            self._accepting_owned = False
            active = [
                (session, self._mark_revisioned_draining(scope, session))
                for scope, session in self._scoped_sessions.items()
                if session.revision is not None and session.state is SessionState.ACTIVE
            ]
            startups = []
            for pending in self._reservations.values():
                if pending.startup is not None:
                    pending.startup.stop_requested.set()
                    startups.append(pending.startup.settled)
            return active, startups

    async def finish_revisioned_drain(self, session: WebSession) -> None:
        """Release capacity only after the caller confirms runtime close."""
        async with self._lock:
            if (
                session.scope is None
                or self._scoped_sessions.get(session.scope) is not session
                or session.state is not SessionState.DRAINING
                or session.revision is None
                or session.scope in self._turn_leases
            ):
                raise SessionTurnConflict("retirement is not ready to finish")
            self._remove_session_locked(session)

    async def begin_drain(self, scope: SessionScope) -> WebSession:
        async with self._lock:
            session = self._scoped_sessions.get(scope)
            if session is None or session.revision is not None:
                raise SessionDraining(f"Session {scope.session_id} was not found")
            session.state = SessionState.DRAINING
            return session

    async def pop_scope(self, scope: SessionScope) -> Optional[WebSession]:
        async with self._lock:
            session = self._scoped_sessions.get(scope)
            if session is None or session.revision is not None:
                return None
            self._remove_session_locked(session)
            return session

    async def pop_idle(self, idle_timeout: float) -> List[WebSession]:
        """Remove only unowned sessions idle longer than ``idle_timeout`` seconds.

        An admitted connection or turn owns the session regardless of age.
        Token revocation happens in the same critical section; agent shutdown
        is the caller's job, outside the lock.
        """
        now = time.time()
        async with self._lock:
            self._expire_reservations()
            expired = [
                session
                for scope, session in self._scoped_sessions.items()
                if session.revision is None
                and session.connection_count == 0
                and scope not in self._turn_leases
                and now - session.last_activity > idle_timeout
            ]
            for session in expired:
                self._remove_session_locked(session)
            return expired

    async def pop_all(self) -> List[WebSession]:
        async with self._lock:
            sessions = list(self._scoped_sessions.values())
            if any(session.revision is not None for session in sessions) or any(
                pending.startup is not None for pending in self._reservations.values()
            ):
                raise SessionDraining("owned sessions require confirmed retirement")
            for session in sessions:
                self._remove_session_locked(session)
            self._reservations.clear()
            self._tokens.clear()
            self._scoped_tokens.clear()
            self._token_nonces.clear()
            self._scope_tokens.clear()
            self._turn_leases.clear()
            return sessions

    async def bind_token(self, token: str, session_id: str) -> None:
        async with self._lock:
            self._tokens[token] = session_id

    async def revoke_token(self, token: str) -> None:
        async with self._lock:
            self._tokens.pop(token, None)

    async def bind_scoped_token(
        self,
        scope: SessionScope,
        token: str,
        token_nonce: str,
        issued_at: float,
        expires_at: float,
    ) -> ScopedSessionToken:
        if not token or not token_nonce:
            raise ValueError("token and token_nonce must not be empty")
        if expires_at <= issued_at:
            raise ValueError("expires_at must be later than issued_at")

        async with self._lock:
            session = self._scoped_sessions.get(scope)
            if session is None or session.revision is not None:
                raise SessionTokenRejected("session token scope mismatch")
            if token in self._scoped_tokens:
                raise ValueError("token is already bound")
            if (scope, token_nonce) in self._token_nonces:
                raise ValueError("token_nonce is already bound")
            record = ScopedSessionToken(
                token=token,
                token_nonce=token_nonce,
                scope=scope,
                store_epoch=self.store_epoch,
                issued_at=issued_at,
                expires_at=expires_at,
            )
            self._scoped_tokens[token] = record
            self._token_nonces[(scope, token_nonce)] = token
            self._scope_tokens.setdefault(scope, set()).add(token)
            return record

    async def resolve_scoped_token(
        self, token: ScopedSessionToken, expected_scope: SessionScope
    ) -> WebSession:
        async with self._lock:
            self._expire_reservations()
            if token.store_epoch != self.store_epoch:
                raise SessionTokenRejected("session token store epoch mismatch")
            if token.scope != expected_scope:
                raise SessionTokenRejected("session token scope mismatch")
            if self._clock() >= token.expires_at:
                raise SessionTokenRejected("session token expired")
            indexed = self._scoped_tokens.get(token.token)
            if (
                indexed is None
                or indexed != token
                or self._token_nonces.get((token.scope, token.token_nonce)) != token.token
            ):
                raise SessionTokenRejected("session token revoked")
            session = self._scoped_sessions.get(token.scope)
            if session is None:
                raise SessionTokenRejected("session token revoked")
            return session

    async def revoke_scoped_token(self, token: str) -> None:
        async with self._lock:
            record = self._scoped_tokens.pop(token, None)
            if record is None:
                return
            self._token_nonces.pop((record.scope, record.token_nonce), None)
            tokens = self._scope_tokens.get(record.scope)
            if tokens is not None:
                tokens.discard(token)
                if not tokens:
                    self._scope_tokens.pop(record.scope, None)


_session_store: Optional[SessionStore] = None


def get_session_store() -> SessionStore:
    """Return the process-wide session store (created lazily)."""
    global _session_store
    if _session_store is None:
        raise RuntimeError("Session store not configured — call set_session_store() at startup")
    return _session_store


def set_session_store(store: SessionStore) -> SessionStore:
    """Install the session store. Single mutation point for tests/backends."""
    global _session_store
    _session_store = store
    return store
