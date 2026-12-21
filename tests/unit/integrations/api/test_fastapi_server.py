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

"""Unit tests for victor/integrations/api/fastapi_server.py.

This module provides basic import and class-existence tests for the FastAPI server.
Comprehensive integration tests are in tests/integration/api/ and other test modules
in this directory (test_api_auth_boundary.py, test_fastapi_chat_wire_stream.py, etc.).
"""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest


def test_fastapi_server_import() -> None:
    """Verify fastapi_server module imports successfully."""
    from victor.integrations.api import fastapi_server

    assert fastapi_server is not None


def test_victor_fastapi_server_class_exists() -> None:
    """Verify VictorFastAPIServer class is defined."""
    from victor.integrations.api.fastapi_server import VictorFastAPIServer

    assert VictorFastAPIServer is not None


def test_victor_fastapi_server_requires_auth_or_explicit_opt_in() -> None:
    """VictorFastAPIServer should raise without api_keys or allow_unauthenticated."""
    from victor.integrations.api.fastapi_server import VictorFastAPIServer

    with pytest.raises(ValueError, match="api_keys.*allow_unauthenticated"):
        VictorFastAPIServer()


def test_victor_fastapi_server_signature_has_allow_unauthenticated() -> None:
    """VictorFastAPIServer.__init__ should accept allow_unauthenticated parameter."""
    import inspect

    from victor.integrations.api.fastapi_server import VictorFastAPIServer

    sig = inspect.signature(VictorFastAPIServer.__init__)
    params = sig.parameters
    assert "allow_unauthenticated" in params
    assert params["allow_unauthenticated"].default is None


def _fixture_server(tmp_path, monkeypatch):
    from victor.core import bootstrap
    from victor.core.container import ServiceContainer
    from victor.integrations.api import fastapi_server

    container = ServiceContainer()
    monkeypatch.setattr(bootstrap, "ensure_bootstrapped", lambda _settings: container)
    monkeypatch.setattr(fastapi_server, "load_fastapi_router_registrations", lambda **_: [])
    return fastapi_server.VictorFastAPIServer(
        workspace_root=str(tmp_path),
        enable_graphql=False,
        api_keys={"readiness-test-key": "fixture-operator"},
    )


async def test_cold_api_getters_wait_for_the_same_ready_client(tmp_path, monkeypatch):
    from victor.framework.agent import Agent

    server = _fixture_server(tmp_path, monkeypatch)
    constructing = asyncio.Event()
    joining = asyncio.Event()
    release = asyncio.Event()
    agent = SimpleNamespace(close=AsyncMock())

    async def construct(**_):
        constructing.set()
        await release.wait()
        return agent

    async def join():
        joining.set()
        return await server._get_victor_client()

    create = AsyncMock(side_effect=construct)
    monkeypatch.setattr(Agent, "create", create)
    first = asyncio.create_task(server._get_victor_client())
    second = None
    try:
        async with asyncio.timeout(5):
            await constructing.wait()
            second = asyncio.create_task(join())
            await joining.wait()
            assert not second.done(), "API published a client before it was initialized"
            release.set()
            client, joined = await asyncio.gather(first, second)
            assert client is joined
            assert await client.initialize() is agent
        create.assert_awaited_once()
    finally:
        release.set()
        await asyncio.gather(*(task for task in (first, second) if task), return_exceptions=True)
        if server._victor_client is not None:
            await server._victor_client.close()


async def test_api_discards_abandoned_cold_attempt_before_admitting_a_new_turn(
    tmp_path, monkeypatch
):
    from httpx import ASGITransport, AsyncClient

    from victor.framework.agent import Agent
    from victor.framework.task import TaskResult

    server = _fixture_server(tmp_path, monkeypatch)
    constructing = asyncio.Event()
    unwinding = asyncio.Event()
    release = asyncio.Event()
    joining = asyncio.Event()
    agent = SimpleNamespace(
        close=AsyncMock(), run=AsyncMock(return_value=TaskResult(content="ready"))
    )
    abandoned = SimpleNamespace(close=AsyncMock())

    async def construct(**_):
        if not constructing.is_set():
            constructing.set()
            try:
                await release.wait()
            except asyncio.CancelledError:
                # Even a factory that clears its cancellation must not publish a stale agent.
                asyncio.current_task().uncancel()
                unwinding.set()
                await release.wait()
            return abandoned
        return agent

    get_client = server._get_victor_client
    gets = 0

    async def observe_getter():
        nonlocal gets
        gets += 1
        if gets == 2:
            joining.set()
        return await get_client()

    monkeypatch.setattr(server, "_get_victor_client", observe_getter)
    create = AsyncMock(side_effect=construct)
    monkeypatch.setattr(Agent, "create", create)
    tasks = []
    try:
        async with AsyncClient(
            transport=ASGITransport(app=server.app), base_url="http://test"
        ) as http:

            async def chat(content, *, authorized=True):
                return await http.post(
                    "/chat",
                    json={"messages": [{"role": "user", "content": content}]},
                    headers={"Authorization": "Bearer readiness-test-key"} if authorized else {},
                )

            async with asyncio.timeout(5):
                assert (await chat("must not start", authorized=False)).status_code == 401
                create.assert_not_awaited()
                first = asyncio.create_task(chat("abandoned prompt"))
                tasks.append(first)
                await constructing.wait()
                first.cancel()
                await unwinding.wait()
                next_request = asyncio.create_task(chat("fresh prompt"))
                tasks.append(next_request)
                await joining.wait()
                assert not next_request.done()
                create.assert_awaited_once()
                release.set()
                with pytest.raises(asyncio.CancelledError):
                    await first
                response = await next_request
                assert response.status_code == 200
                assert response.json()["content"] == "ready"
            abandoned.close.assert_awaited_once()
            assert create.await_count == 2
            agent.run.assert_awaited_once_with("fresh prompt")
    finally:
        release.set()
        await asyncio.gather(*tasks, return_exceptions=True)
        if server._victor_client is not None:
            await server._victor_client.close()
