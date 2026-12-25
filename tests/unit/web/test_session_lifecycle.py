"""Web lifespan drains removed sessions through their owning client port."""

import asyncio
from types import SimpleNamespace

import pytest

from web.server.session_store import InMemorySessionStore, WebSession


@pytest.fixture
def runtime(monkeypatch):
    from web.server import main

    store = InMemorySessionStore(max_sessions=4)
    monkeypatch.setattr(main, "SESSION_STORE", store)
    monkeypatch.setattr(main, "_background_tasks", [])
    return main, store


@pytest.mark.parametrize("close_fails", [False, True])
@pytest.mark.parametrize("sync_legacy_close", [False, True])
async def test_lifespan_retires_modern_and_legacy_clients_without_retry(
    runtime, caplog, close_fails, sync_legacy_close
):
    main, store = runtime
    calls = []

    async def close():
        calls.append("client.close")
        if close_fails:
            raise RuntimeError("fixture client close failure")

    async def shutdown():
        calls.append("legacy.shutdown")

    async def close_provider():
        calls.append("legacy.provider.close")

    legacy = SimpleNamespace(shutdown=shutdown, provider=SimpleNamespace(close=close_provider))
    if sync_legacy_close:
        legacy.close = lambda: calls.append("unrelated.sync.close")
    modern = SimpleNamespace(close=close, shutdown=shutdown, provider=legacy.provider)
    await store.add(WebSession("modern", modern))
    await store.add(WebSession("legacy", legacy))

    await main.shutdown_event()
    await main.shutdown_event()

    assert calls == ["client.close", "legacy.shutdown", "legacy.provider.close"]
    assert await store.count() == 0
    if close_fails:
        assert "fixture client close failure" in caplog.text


@pytest.mark.parametrize("cancel_waiter", [False, True])
async def test_lifespan_waits_for_an_already_removed_idle_batch(
    runtime, monkeypatch, cancel_waiter
):
    main, store = runtime
    monkeypatch.setattr(main, "CLEANUP_INTERVAL", 0)
    monkeypatch.setattr(main, "SESSION_IDLE_TIMEOUT", 60)
    entered = asyncio.Event()
    finish_first = asyncio.Event()
    popping_remaining = asyncio.Event()
    calls = []

    class LegacyClient:
        def __init__(self, label):
            self.label = label

        async def shutdown(self):
            calls.append(f"start:{self.label}")
            if self.label == "first":
                entered.set()
                await finish_first.wait()
            calls.append(f"end:{self.label}")

    for label in ("first", "second"):
        await store.add(WebSession(label, LegacyClient(label), last_activity=0.0))

    real_pop_all = store.pop_all

    async def observe_pop_all():
        popping_remaining.set()
        return await real_pop_all()

    monkeypatch.setattr(store, "pop_all", observe_pop_all)
    await main.startup_event()
    (sweeper,) = main._background_tasks
    stopping = None
    try:
        async with asyncio.timeout(5):
            await entered.wait()
            assert await store.count() == 0
            # This independent operation must not be blocked by the slow close.
            await store.add(WebSession("remaining", LegacyClient("remaining")))
            stopping = asyncio.create_task(main.shutdown_event())
            while not sweeper.cancelling():
                await asyncio.sleep(0)
            assert not popping_remaining.is_set()
            if cancel_waiter:
                stopping.cancel()
                await asyncio.sleep(0)
                assert not stopping.done()
            finish_first.set()
            if cancel_waiter:
                with pytest.raises(asyncio.CancelledError):
                    await stopping
            else:
                await stopping
    finally:
        finish_first.set()
        if stopping is not None:
            await asyncio.gather(stopping, return_exceptions=True)
        else:
            await main.shutdown_event()

    assert calls == [
        "start:first",
        "end:first",
        "start:second",
        "end:second",
        "start:remaining",
        "end:remaining",
    ]
    assert await store.count() == 0
    assert main._background_tasks == []
