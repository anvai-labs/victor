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

"""``POST /chat/wire-stream`` — the v1 wire-event SSE surface for remote UIs.

Pins the three contract facts a remote consumer relies on: the payloads are
wire dicts (not the legacy ``type: content|tool_call`` shape), every stream
terminates with exactly one ``stream_end``, and the FEP-0020 attribution join
binds the authenticated subject for the whole streamed turn.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from httpx import ASGITransport, AsyncClient

from victor.core.context import get_auth_subject_id
from victor.integrations.api import fastapi_server
from victor.observability.request_correlation import get_request_correlation_id


class _WireStubClient:
    """Drives stream_sse() the way the real VictorClient does."""

    def __init__(self) -> None:
        self.subjects: list[str | None] = []

    async def stream(self, message: str):
        self.subjects.append(get_auth_subject_id())
        yield SimpleNamespace(event_type="content", content=f"wire:{message}")
        yield SimpleNamespace(
            event_type="tool_call", tool_name="read", metadata={"arguments": {"path": "x"}}
        )


def _create_server(monkeypatch, tmp_path: Path, client, **server_kwargs):
    monkeypatch.setattr(
        fastapi_server,
        "load_fastapi_router_registrations",
        lambda *, workspace_root: [],
    )
    server = fastapi_server.VictorFastAPIServer(
        workspace_root=str(tmp_path),
        enable_graphql=False,
        allow_unauthenticated=True,
        **server_kwargs,
    )

    async def _stub_client():
        return client

    server._get_victor_client = _stub_client  # type: ignore[method-assign]
    return server


async def _read_sse(response) -> list[dict]:
    events: list[dict] = []
    async for line in response.aiter_lines():
        if line.startswith("data: "):
            payload = json.loads(line[len("data: ") :])
            if isinstance(payload, dict):
                events.append(payload)
    return events


@pytest.mark.asyncio
async def test_wire_stream_emits_wire_contract_and_binds_subject(monkeypatch, tmp_path):
    stub = _WireStubClient()
    server = _create_server(monkeypatch, tmp_path, stub, api_keys={"sk-carol": "carol"})

    transport = ASGITransport(app=server.app)
    async with AsyncClient(transport=transport, base_url="http://test") as http:
        async with http.stream(
            "POST",
            "/chat/wire-stream",
            json={"messages": [{"role": "user", "content": "hello"}]},
            headers={"Authorization": "Bearer sk-carol"},
        ) as response:
            assert response.status_code == 200
            events = await _read_sse(response)

    kinds = [e.get("event") for e in events]
    # Request preamble, streamed content, tool_call, exactly one terminal stream_end.
    assert kinds[0] == "request"
    assert "content" in kinds
    assert "tool_call" in kinds
    assert kinds.count("stream_end") == 1
    assert kinds[-1] == "stream_end"
    content = next(e for e in events if e.get("event") == "content")
    assert content["content"] == "wire:hello"
    tool_call = next(e for e in events if e.get("event") == "tool_call")
    assert tool_call["tool"] == "read"
    # FEP-0020: the authenticated identity is bound for the streamed turn.
    assert stub.subjects == ["carol"]


@pytest.mark.parametrize("body", [{}, {"live_replies": False}, {"live_replies": True}])
async def test_live_replies_are_sent_only_to_an_app_that_asks(monkeypatch, tmp_path, body):
    asked = []

    class Client:
        async def stream(self, message: str, *, live_replies: bool = False):
            asked.append(live_replies)
            yield SimpleNamespace(event_type="content", content="hi")

    server = _create_server(monkeypatch, tmp_path, Client())
    async with AsyncClient(transport=ASGITransport(app=server.app), base_url="http://test") as http:
        response = await http.post(
            "/chat/wire-stream", json={"messages": [{"role": "user", "content": "hi"}], **body}
        )
    assert response.status_code == 200
    assert asked == [body.get("live_replies", False)]


@pytest.mark.asyncio
async def test_wire_stream_requires_messages_and_auth(monkeypatch, tmp_path):
    stub = _WireStubClient()
    server = _create_server(monkeypatch, tmp_path, stub, api_keys={"sk-carol": "carol"})

    transport = ASGITransport(app=server.app)
    async with AsyncClient(transport=transport, base_url="http://test") as http:
        empty = await http.post(
            "/chat/wire-stream",
            json={"messages": []},
            headers={"Authorization": "Bearer sk-carol"},
        )
        assert empty.status_code == 400

        unauthenticated = await http.post(
            "/chat/wire-stream",
            json={"messages": [{"role": "user", "content": "hi"}]},
        )
        assert unauthenticated.status_code == 401
    assert stub.subjects == []


@pytest.mark.parametrize("path", ["/chat/stream", "/chat/wire-stream"])
@pytest.mark.parametrize("spec_version", ["2.3", "2.4"])
@pytest.mark.parametrize("stage", ["model_pull", "transport_send"])
async def test_disconnect_drains_turn_before_asgi_returns(
    monkeypatch, tmp_path, path, spec_version, stage
):
    entered = asyncio.Event()
    disconnected = asyncio.Event()
    cleanup_started = asyncio.Event()
    release_cleanup = asyncio.Event()
    cleaned = asyncio.Event()
    cleanup_identity = []
    request_ids = []
    terminal = []

    class WaitingClient:
        async def stream(self, _message):
            try:
                if stage == "model_pull":
                    entered.set()
                    await asyncio.Event().wait()
                yield SimpleNamespace(event_type="content", content="fixture answer")
            finally:
                cleanup_started.set()
                await release_cleanup.wait()
                cleanup_identity.append((get_auth_subject_id(), get_request_correlation_id()))
                cleaned.set()

        stream_chat = stream

    server = _create_server(monkeypatch, tmp_path, WaitingClient(), api_keys={"sk-carol": "carol"})
    request_sent = False

    async def receive():
        nonlocal request_sent
        if not request_sent:
            request_sent = True
            return {
                "type": "http.request",
                "body": b'{"messages":[{"role":"user","content":"hello"}]}',
                "more_body": False,
            }
        if stage == "transport_send" and spec_version == "2.4":
            # ASGI 2.4 permits the closed send to fail before receive reports a disconnect.
            await asyncio.Event().wait()
        await disconnected.wait()
        return {"type": "http.disconnect"}

    async def send(message):
        if message["type"] == "http.response.start":
            request_ids.append(dict(message["headers"])[b"x-victor-request-id"].decode())
        body = message.get("body", b"")
        if b"stream_end" in body or b"[DONE]" in body:
            terminal.append(body)
        if b"fixture answer" in body:
            entered.set()
            await disconnected.wait()
            if spec_version == "2.4":
                raise BrokenPipeError("fixture peer closed")
            await asyncio.Event().wait()

    scope = {
        "type": "http",
        "asgi": {"version": "3.0", "spec_version": spec_version},
        "http_version": "1.1",
        "scheme": "http",
        "method": "POST",
        "path": path,
        "query_string": b"",
        "headers": [(b"content-type", b"application/json"), (b"authorization", b"Bearer sk-carol")],
        "client": ("127.0.0.1", 12345),
        "server": ("test", 80),
    }
    request = asyncio.create_task(server.app(scope, receive, send))
    try:
        async with asyncio.timeout(60):  # includes starting the services, slow on a busy runner
            await entered.wait()
        async with asyncio.timeout(5):
            disconnected.set()
            await cleanup_started.wait()
            assert not request.done(), "ASGI returned before the turn began draining"
            release_cleanup.set()
            await request
        assert cleaned.is_set()
        assert len(request_ids) == 1
        assert cleanup_identity == [("carol", request_ids[0])]
        assert not terminal, "disconnect must not synthesize successful completion"
    finally:
        release_cleanup.set()
        if not request.done():
            request.cancel()
        await asyncio.gather(request, return_exceptions=True)
