# Copyright 2026 Vijaykumar Singh <vijay@anvaiops.com>
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""VictorClient close-guard: close() must not tear down while a stream is active."""

from __future__ import annotations

import asyncio
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from victor.core.container import ServiceContainer
from victor.framework import client as client_mod
from victor.framework.agent import Agent
from victor.framework.client import VictorClient
from victor.framework.session_config import SessionConfig


def _client() -> VictorClient:
    c = VictorClient(SessionConfig.from_cli_flags())
    # No real agent/container so close() exercises only the drain guard.
    c._agent = None
    c._container = None
    return c


async def test_stream_raises_when_closing():
    c = _client()
    c._closing = True
    gen = c.stream("hello")
    with pytest.raises(RuntimeError, match="closing"):
        await gen.__anext__()


async def test_close_sets_closing_flag():
    c = _client()
    await c.close()
    assert c._closing is True


async def test_close_drains_active_stream_before_returning():
    c = _client()
    c._active_streams = 1

    async def _release():
        await asyncio.sleep(0.2)
        c._active_streams = 0

    releaser = asyncio.create_task(_release())
    started = time.monotonic()
    await c.close()
    elapsed = time.monotonic() - started

    assert c._closing is True
    assert elapsed >= 0.19, "close() should wait for the active stream to drain"
    assert c._active_streams == 0
    await releaser


async def test_close_force_proceeds_after_drain_timeout(monkeypatch, caplog):
    monkeypatch.setattr(client_mod, "_CLOSE_DRAIN_TIMEOUT_SECONDS", 0.3)
    c = _client()
    c._active_streams = 1  # never released -> must force after the (short) timeout

    started = time.monotonic()
    with caplog.at_level("WARNING"):
        await c.close()
    elapsed = time.monotonic() - started

    assert 0.3 <= elapsed < 2.0, "close() should force-proceed after the drain timeout"
    assert any("still active after drain timeout" in r.message for r in caplog.records)


async def test_close_drains_cold_construction_before_teardown_and_rejects_restart(monkeypatch):
    container = ServiceContainer()
    client = VictorClient(SessionConfig(), container=container)
    started = asyncio.Event()
    unwinding = asyncio.Event()
    release = asyncio.Event()
    agent = SimpleNamespace(close=AsyncMock())

    async def construct(**_):
        started.set()
        try:
            await release.wait()
        except asyncio.CancelledError:
            unwinding.set()
            await release.wait()
        # A factory can return its acquired agent while unwinding cancellation.
        return agent

    create = AsyncMock(side_effect=construct)
    monkeypatch.setattr(Agent, "create", create)
    initializer = asyncio.create_task(client.initialize())
    closing = None
    cleanup = None
    try:
        async with asyncio.timeout(5):
            await started.wait()
            closing = asyncio.create_task(client.close())
            cleanup = asyncio.create_task(unwinding.wait())
            done, _ = await asyncio.wait((closing, cleanup), return_when=asyncio.FIRST_COMPLETED)
            assert cleanup in done and not closing.done()
            assert not container._disposed
            release.set()
            with pytest.raises(RuntimeError, match="closing"):
                await initializer
            await closing
            assert container._disposed
            with pytest.raises(RuntimeError, match="closing"):
                await client.initialize()
        create.assert_awaited_once()
        agent.close.assert_awaited_once()
    finally:
        release.set()
        if cleanup is not None and not cleanup.done():
            cleanup.cancel()
        await asyncio.gather(
            *(task for task in (initializer, closing, cleanup) if task), return_exceptions=True
        )
        await client.close()


async def test_close_waits_for_failed_context_cleanup_without_interrupting_it(monkeypatch):
    container = ServiceContainer()
    client = VictorClient(SessionConfig(), container=container)
    cleanup_started = asyncio.Event()
    release = asyncio.Event()
    cleaned = asyncio.Event()

    class UnreadyAgent:
        @property
        def execution_context(self):
            raise RuntimeError("fixture context failed")

        async def close(self):
            cleanup_started.set()
            await release.wait()
            assert not container._disposed
            cleaned.set()

    monkeypatch.setattr(Agent, "create", AsyncMock(return_value=UnreadyAgent()))
    initializer = asyncio.create_task(client.initialize())
    closing = None
    try:
        async with asyncio.timeout(5):
            await cleanup_started.wait()
            closing = asyncio.create_task(client.close())
            await asyncio.sleep(0)
            release.set()
            with pytest.raises(RuntimeError, match="fixture context failed"):
                await initializer
            await closing
        assert cleaned.is_set()
        assert container._disposed
    finally:
        release.set()
        await asyncio.gather(
            *(task for task in (initializer, closing) if task), return_exceptions=True
        )
        await client.close()


async def test_close_is_fast_when_no_active_streams():
    c = _client()
    started = time.monotonic()
    await c.close()
    assert time.monotonic() - started < 0.1
