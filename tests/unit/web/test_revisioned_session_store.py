"""The versioned admission lane shares the real store lock and capacity."""

import asyncio

import pytest

from web.server import session_store as sessions


async def _ready(store):
    reservation = await store.reserve_owned_scope("local:user", "workspace")
    return (await store.complete_initialization(reservation, object())).scope


async def test_startup_slot_does_not_expire_before_runtime_cleanup():
    now = [0.0]
    store = sessions.InMemorySessionStore(1, clock=lambda: now[0])
    reservation = await store.reserve_owned_scope("local:user", "workspace")
    now[0] = 3600.0
    with pytest.raises(sessions.SessionLimitReached):
        await store.reserve_owned_scope("local:user", "workspace")
    await store.settle_owned_startup(reservation, cleanup_confirmed=True)
    assert await store.count() == 0


async def test_shutdown_closes_reservation_and_publication_under_one_store_lock():
    store = sessions.InMemorySessionStore(1)
    reservation = await store.reserve_owned_scope("local:user", "workspace")
    active, [settled] = await store.begin_revisioned_shutdown()
    assert not active and not settled.is_set()
    with pytest.raises(sessions.SessionDraining):
        await store.complete_initialization(reservation, object())
    with pytest.raises(sessions.SessionDraining):
        await store.reserve_owned_scope("local:user", "workspace")
    await store.settle_owned_startup(reservation, cleanup_confirmed=False)
    assert settled.is_set() and await store.count() == 1
    with pytest.raises(sessions.SessionDraining):
        await store.pop_all()


async def test_one_claim_checks_busy_before_stale_and_rotates_revision_twice():
    store = sessions.InMemorySessionStore(1)
    scope = await _ready(store)
    initial = await store.inspect_revisioned(scope)
    result = await asyncio.gather(
        *(store.claim_revisioned(scope, initial.revision) for _ in range(2)),
        return_exceptions=True,
    )
    claims = [item for item in result if isinstance(item, sessions.SessionMutationLease)]
    refusals = [item for item in result if isinstance(item, sessions.SessionTurnConflict)]
    assert len(claims) == len(refusals) == 1
    busy = await store.inspect_revisioned(scope)
    assert busy.busy and busy.revision != initial.revision
    await store.release_turn(scope, claims[0].turn_id)  # legacy API cannot release this owner
    assert (await store.inspect_revisioned(scope)).busy
    ready = await store.release_mutation(claims[0])
    assert not ready.busy and ready.revision not in {initial.revision, busy.revision}
    assert await store.release_mutation(claims[0]) is None
    for revision in (initial.revision, busy.revision):
        with pytest.raises(sessions.SessionRevisionChanged):
            await store.claim_revisioned(scope, revision)
    with pytest.raises(sessions.SessionTurnConflict):
        await store.acquire_turn(scope, "unguarded")


async def test_retirement_is_hidden_but_counts_until_drain_and_cleanup():
    store = sessions.InMemorySessionStore(1)
    scope = await _ready(store)
    info = await store.inspect_revisioned(scope)
    claim = await store.claim_revisioned(scope, info.revision)
    session, draining = await store.begin_revisioned_drain(scope)
    assert draining is claim and claim.stop_requested.is_set() and not claim.released.is_set()
    assert await store.inspect_revisioned(scope) is None
    with pytest.raises(sessions.SessionDraining):
        await store.begin_revisioned_drain(scope)
    with pytest.raises(sessions.SessionTurnConflict):
        await store.finish_revisioned_drain(session)
    await store.release_mutation(claim)
    assert claim.released.is_set()
    assert await store.pop_idle(-1) == []
    with pytest.raises(sessions.SessionLimitReached):
        await store.reserve_owned_scope("local:user", "workspace")
    await store.finish_revisioned_drain(session)
    assert await store.count() == 0
    assert (await _ready(store)) != scope


async def test_legacy_access_and_cleanup_do_not_bypass_owned_revisioned_retirement():
    store = sessions.InMemorySessionStore(1)
    scope = await _ready(store)
    assert await store.get(scope.session_id) is None
    assert not await store.contains(scope.session_id)
    assert await store.acquire_connection(scope.session_id) is None
    assert await store.acquire_scoped_connection(scope) is None
    assert await store.get_scoped(scope) is None and not await store.contains_scoped(scope)
    with pytest.raises(sessions.SessionDraining):
        await store.begin_drain(scope)
    assert await store.pop_scope(scope) is None
    with pytest.raises(sessions.SessionDraining):
        await store.pop_all()
    assert await store.count() == 1
    assert await store.inspect_revisioned(scope) is not None


async def test_foreign_scope_cannot_inspect_claim_or_close():
    store = sessions.InMemorySessionStore(1)
    scope = await _ready(store)
    foreign = sessions.SessionScope("local:other", scope.workspace_id, scope.session_id)
    assert await store.inspect_revisioned(foreign) is None
    with pytest.raises(sessions.SessionDraining):
        await store.claim_revisioned(foreign, "revision")
    with pytest.raises(sessions.SessionDraining):
        await store.begin_revisioned_drain(foreign)
    assert not (await store.inspect_revisioned(scope)).busy
