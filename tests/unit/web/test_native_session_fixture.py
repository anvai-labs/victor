"""Qualify the unmounted native binding against actual ASGI response ownership."""

import asyncio
import json
from contextlib import asynccontextmanager

import httpx
import pytest
from fastapi.routing import APIRoute

from web.server.session_store import InMemorySessionStore

from .native_session_fixture import Content, End, LoopbackProfile, create_fixture

_BASE = "/v1/workspaces/workspace/sessions"
_ORIGIN = "http://127.0.0.1:8031"
_KEY = b"fixture_not_a_real_secret_001"
_AUTH = [("Authorization", "vIcToRkEy " + _KEY.decode())]


class Runtime:
    def __init__(self):
        self.started = asyncio.Event()
        self.resume = asyncio.Event()
        self.finalizing = asyncio.Event()
        self.allow_finalize = asyncio.Event()
        self.allow_finalize.set()
        self.closing = asyncio.Event()
        self.allow_close = asyncio.Event()
        self.allow_close.set()
        self.resetting = asyncio.Event()
        self.allow_reset = asyncio.Event()
        self.allow_reset.set()
        self.events = [Content("héllo"), End("succeeded")]
        self.messages = []
        self.resets = 0
        self.closes = 0
        self.turn_factories = 0

    async def initialize(self):
        pass

    def turn(self, message, stop_requested):
        self.turn_factories += 1
        return self._turn(message, stop_requested)

    async def _turn(self, message, stop_requested):
        self.messages.append(message)
        self.started.set()
        try:
            waits = (
                asyncio.create_task(self.resume.wait()),
                asyncio.create_task(stop_requested.wait()),
            )
            try:
                await asyncio.wait(waits, return_when=asyncio.FIRST_COMPLETED)
            finally:
                for task in waits:
                    if not task.done():
                        task.cancel()
                await asyncio.gather(*waits, return_exceptions=True)
            if stop_requested.is_set():
                return
            for event in self.events:
                yield event
        finally:
            self.finalizing.set()
            await self.allow_finalize.wait()

    async def reset(self):
        self.resetting.set()
        await self.allow_reset.wait()
        self.resets += 1
        self.messages.clear()

    async def close(self):
        self.closing.set()
        await self.allow_close.wait()
        self.closes += 1


@asynccontextmanager
async def system(runtime, *, route_class=APIRoute, timeout=2.0):
    profile = LoopbackProfile("127.0.0.1:8031", "workspace", _KEY)
    constructed = []

    def build():
        constructed.append(runtime)
        return runtime

    app = create_fixture(profile, build, capacity=1, budget=timeout, route_class=route_class)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url=_ORIGIN
    ) as client:
        yield app, client, profile, constructed


async def _open(client):
    reply = await client.post(_BASE, json={"definition_id": "read-only"}, headers=_AUTH)
    assert reply.status_code == 201
    assert reply.headers["cache-control"] == "no-store"
    return reply.headers["location"], reply.json()["revision"]


def _turn(revision):
    return {"expected_revision": revision, "message": "read the fixture"}


async def _capture_turn(app, path, revision, **options):
    return await _capture_post(app, f"{path}/turns", _turn(revision), **options)


async def _capture_post(app, path, body, *, fail_start=False, after_start=None, disconnect=None):
    request = {"type": "http.request", "body": json.dumps(body).encode()}
    sent = []

    async def receive():
        if request:
            frame = request.copy()
            request.clear()
            return frame
        await (disconnect if disconnect is not None else asyncio.Event()).wait()
        return {"type": "http.disconnect"}

    async def send(frame):
        if fail_start and frame["type"] == "http.response.start":
            raise BrokenPipeError("fixture")
        sent.append(frame)
        if after_start and frame["type"] == "http.response.start":
            after_start()

    await app(
        {
            "type": "http",
            "asgi": {"version": "3.0", "spec_version": "2.4"},
            "http_version": "1.1",
            "scheme": "http",
            "method": "POST",
            "client": ("127.0.0.1", 12345),
            "path": path,
            "headers": [
                (b"host", b"127.0.0.1:8031"),
                (b"authorization", _AUTH[0][1].encode()),
                (b"content-type", b"application/json"),
            ],
            "query_string": b"",
        },
        receive,
        send,
    )
    return sent


@pytest.mark.parametrize(
    "headers",
    [
        [],
        [("Authorization", "Bearer " + _KEY.decode())],
        [("Authorization", "VictorKey " + _KEY.decode().upper())],
        _AUTH * 2,
        [("Authorization", _AUTH[0][1] + ", " + _AUTH[0][1])],
        _AUTH + [("Host", "foreign.test")],
        _AUTH + [("Host", "foreign.test"), ("X-Forwarded-Host", "127.0.0.1:8031")],
        _AUTH + [("Origin", _ORIGIN)],
    ],
)
async def test_refusal_is_pre_lookup_and_pre_construction(headers):
    async with system(Runtime()) as (_, client, _, constructed):
        reply = await client.post(_BASE, content=b"not JSON", headers=headers)
        assert reply.status_code == 401
        assert reply.headers["www-authenticate"] == 'VictorKey realm="victor-local"'
        assert reply.json()["code"] == "unauthenticated"
        assert not constructed


async def test_unmatched_alias_cannot_bypass_authority_or_redirect():
    async with system(Runtime()) as (_, client, _, constructed):
        path = f"{_BASE}/"
        rejected = await client.post(path, headers=_AUTH + [("Host", "untrusted.test")])
        missing = await client.post(path, headers=_AUTH)
        assert rejected.status_code == 401 and "location" not in rejected.headers
        assert rejected.headers["www-authenticate"] == 'VictorKey realm="victor-local"'
        assert missing.status_code == 404 and "location" not in missing.headers
        assert not constructed


async def test_hidden_targets_and_input_limits_do_not_start_work():
    runtime = Runtime()
    async with system(runtime) as (_, client, _, constructed):
        path, revision = await _open(client)
        assert (await client.get(path, headers=_AUTH)).json()["state"] == "ready"
        suffix = path.rsplit("/", 1)[1]
        foreign = f"/v1/workspaces/elsewhere/sessions/{suffix}"
        responses = [
            await client.post(f"{target}/turns", content=b"not JSON", headers=_AUTH)
            for target in (foreign, f"{_BASE}/absent")
        ]
        assert [(r.status_code, r.json()) for r in responses[:1]] == [
            (responses[1].status_code, responses[1].json())
        ]
        assert responses[0].status_code == 404
        assert (
            await client.post(
                f"{path}/turns",
                json=_turn(revision),
                headers=_AUTH + [("Idempotency-Key", "retry")],
            )
        ).status_code == 400
        assert (
            await client.post(
                f"{path}/turns", json={**_turn(revision), "message": "é" * 17_000}, headers=_AUTH
            )
        ).status_code == 413
        assert (
            await client.post(
                f"{path}/turns",
                content=b"x" * (256 * 1024 + 1),
                headers=_AUTH + [("Content-Type", "application/json")],
            )
        ).status_code == 413
        assert len(constructed) == 1 and runtime.messages == []


async def test_empty_request_frames_consume_the_input_allowance():
    seen = 0

    async def body():
        nonlocal seen
        for _ in range(2_000):
            seen += 1
            yield b""
        yield b'{"definition_id":"read-only"}'

    async with system(Runtime()) as (_, client, _, constructed):
        reply = await client.post(
            _BASE, content=body(), headers=_AUTH + [("Content-Type", "application/json")]
        )
        assert reply.status_code == 413 and seen == 1024 and not constructed


@pytest.mark.parametrize("first", ["turns", "reset"])
async def test_contenders_cannot_dispatch_or_reset_while_claim_is_held(first):
    runtime = Runtime()
    runtime.allow_reset.clear()
    other = "reset" if first == "turns" else "turns"
    async with system(runtime) as (_, client, _, _):
        path, revision = await _open(client)
        bodies = {"turns": _turn(revision), "reset": {"expected_revision": revision}}
        async with asyncio.TaskGroup() as group:
            winner = group.create_task(
                client.post(f"{path}/{first}", json=bodies[first], headers=_AUTH)
            )
            try:
                await asyncio.wait_for(
                    (runtime.started if first == "turns" else runtime.resetting).wait(), 1
                )
                loser = await client.post(f"{path}/{other}", json=bodies[other], headers=_AUTH)
                assert loser.status_code == 409 and loser.json()["code"] == "session_busy"
                busy = (await client.get(path, headers=_AUTH)).json()
                assert busy["state"] == "busy" and busy["revision"] != revision
                assert (len(runtime.messages), runtime.resets) == (
                    (1, 0) if first == "turns" else (0, 0)
                )
            finally:
                runtime.resume.set()
                runtime.allow_reset.set()
        assert winner.result().status_code == 200
        stale = await client.post(
            f"{path}/reset", json={"expected_revision": busy["revision"]}, headers=_AUTH
        )
        assert stale.status_code == 409 and stale.json()["code"] == "session_changed"
        fresh = (await client.get(path, headers=_AUTH)).json()
        assert fresh["state"] == "ready" and fresh["revision"] not in {revision, busy["revision"]}


@pytest.mark.parametrize("terminal", [End("succeeded"), End("failed"), None])
async def test_sse_outcome_uses_explicit_runtime_event_not_exhaustion(terminal):
    runtime = Runtime()
    runtime.resume.set()
    runtime.events = [Content("héllo")] + ([terminal] if terminal else [])
    async with system(runtime) as (_, client, _, _):
        path, revision = await _open(client)
        reply = await client.post(f"{path}/turns", json=_turn(revision), headers=_AUTH)
        assert reply.headers["content-type"].startswith("text/event-stream")
        assert reply.content.endswith(b"\n\n")
        frames = [
            json.loads(line.removeprefix("data: ")) for line in reply.text.strip().split("\n\n")
        ]
        assert frames == [
            {"v": 2, "event": "content", "content": "héllo"},
            {"v": 2, "event": "turn_end", "outcome": terminal.outcome if terminal else "unknown"},
        ]
        assert runtime.messages == ["read the fixture"]


async def test_empty_events_consume_the_work_allowance_and_release_the_claim():
    class Empty(Runtime):
        pulls = 0

        async def _turn(self, message, _stop_requested):
            try:
                for _ in range(5_000):
                    self.pulls += 1
                    yield Content("")
                yield End("succeeded")
            finally:
                self.finalizing.set()

    runtime = Empty()
    async with system(runtime) as (_, client, _, _):
        path, revision = await _open(client)
        reply = await client.post(f"{path}/turns", json=_turn(revision), headers=_AUTH)
        assert runtime.pulls == 1024 and runtime.finalizing.is_set()
        assert b'"outcome":"unknown"' in reply.content and b'"event":"content"' not in reply.content
        assert (await client.get(path, headers=_AUTH)).json()["state"] == "ready"


async def test_delete_revokes_admission_but_keeps_slot_until_turn_and_runtime_drain():
    runtime = Runtime()
    runtime.allow_finalize.clear()
    runtime.allow_close.clear()
    async with system(runtime) as (app, client, _, constructed):
        path, revision = await _open(client)
        async with asyncio.TaskGroup() as group:
            # Expected truncated response: httpx's in-process transport demands
            # a final ASGI body frame, which a stopped SSE sender does not write.
            turn = group.create_task(_capture_turn(app, path, revision))
            try:
                await asyncio.wait_for(runtime.started.wait(), 1)
                closing = group.create_task(client.delete(path, headers=_AUTH))
                await asyncio.wait_for(runtime.finalizing.wait(), 1)
                assert not runtime.closing.is_set()
                assert (await client.get(path, headers=_AUTH)).status_code == 404
                assert (await client.delete(path, headers=_AUTH)).status_code == 404
                assert (
                    await client.post(_BASE, json={"definition_id": "read-only"}, headers=_AUTH)
                ).status_code == 429
                runtime.allow_finalize.set()
                await asyncio.wait_for(runtime.closing.wait(), 1)
                assert (
                    await client.post(_BASE, json={"definition_id": "read-only"}, headers=_AUTH)
                ).status_code == 429
                assert len(constructed) == 1
            finally:
                runtime.allow_finalize.set()
                runtime.allow_close.set()
        assert closing.result().status_code == 204 and runtime.closes == 1
        assert [frame["type"] for frame in turn.result()] == ["http.response.start"]
        next_path, _ = await _open(client)
        assert next_path != path


@pytest.mark.parametrize("has_terminal", [True, False])
async def test_delete_during_an_already_awaited_turn_finalizer_keeps_its_claim(has_terminal):
    runtime = Runtime()
    if not has_terminal:
        runtime.events.pop()
    runtime.resume.set()
    runtime.allow_finalize.clear()
    async with system(runtime, timeout=0.25) as (app, client, _, _):
        path, revision = await _open(client)
        async with asyncio.TaskGroup() as group:
            stream = group.create_task(_capture_turn(app, path, revision))
            try:
                await asyncio.wait_for(runtime.finalizing.wait(), 1)
                close = await client.delete(path, headers=_AUTH)
                assert close.status_code == 503 and close.json()["code"] == "close_unconfirmed"
                assert not runtime.closing.is_set() and not stream.done()
                assert (
                    await client.post(_BASE, json={"definition_id": "read-only"}, headers=_AUTH)
                ).status_code == 429
            finally:
                runtime.allow_finalize.set()
        await asyncio.wait_for(runtime.closing.wait(), 1)
        assert not any(b"turn_end" in frame.get("body", b"") for frame in stream.result())


async def test_unconfirmed_turn_finalizer_quarantines_without_success_or_capacity_reuse():
    class BrokenFinalizer(Runtime):
        async def _turn(self, message, _stop_requested):
            try:
                yield End("succeeded")
            finally:
                raise RuntimeError("unconfirmed cleanup")

    async with system(BrokenFinalizer()) as (_, client, _, constructed):
        path, revision = await _open(client)
        reply = await client.post(f"{path}/turns", json=_turn(revision), headers=_AUTH)
        assert b'"outcome":"unknown"' in reply.content and b"succeeded" not in reply.content
        assert (await client.get(path, headers=_AUTH)).status_code == 404
        assert (
            await client.post(_BASE, json={"definition_id": "read-only"}, headers=_AUTH)
        ).status_code == 429
        assert len(constructed) == 1


@pytest.mark.parametrize("phase", ["pre-adoption", "first-send"])
async def test_admission_is_released_on_cancellation_and_failed_first_send(phase):
    entered = asyncio.Event()

    class Gap(APIRoute):
        def get_route_handler(self):
            handle = super().get_route_handler()

            async def wait_after_handler(request):
                response = await handle(request)
                if phase == "pre-adoption" and request.url.path.endswith("/turns"):
                    entered.set()
                    await asyncio.Event().wait()
                return response

            return wait_after_handler

    runtime = Runtime()
    async with system(runtime, route_class=Gap) as (app, client, _, _):
        path, revision = await _open(client)
        if phase == "pre-adoption":
            request = asyncio.create_task(_capture_turn(app, path, revision))
            try:
                await asyncio.wait_for(entered.wait(), 1)
            finally:
                request.cancel()
                await asyncio.gather(request, return_exceptions=True)
            assert request.cancelled()
        else:
            assert await _capture_turn(app, path, revision, fail_start=True) == []
        assert runtime.messages == [] and runtime.turn_factories == 0
        ready = (await client.get(path, headers=_AUTH)).json()
        assert ready["state"] == "ready" and ready["revision"] != revision
        assert (
            await client.post(
                f"{path}/reset", json={"expected_revision": ready["revision"]}, headers=_AUTH
            )
        ).status_code == 200


async def test_second_request_cancellation_cannot_release_a_draining_turn():
    runtime = Runtime()
    runtime.allow_finalize.clear()
    async with system(runtime) as (app, client, _, _):
        path, revision = await _open(client)
        request = asyncio.create_task(_capture_turn(app, path, revision))
        try:
            await asyncio.wait_for(runtime.started.wait(), 1)
            request.cancel()
            await asyncio.wait_for(runtime.finalizing.wait(), 1)
            request.cancel()
            ready = (await client.get(path, headers=_AUTH)).json()
            assert ready["state"] == "busy" and not request.done()
            assert (
                await client.post(f"{path}/turns", json=_turn(ready["revision"]), headers=_AUTH)
            ).json()["code"] == "session_busy"
        finally:
            runtime.allow_finalize.set()
            await asyncio.gather(request, return_exceptions=True)
        assert request.cancelled() and runtime.messages == ["read the fixture"]
        assert (await client.get(path, headers=_AUTH)).json()["state"] == "ready"


async def test_revocation_stops_protected_delivery_without_fabricating_an_outcome():
    runtime = Runtime()
    async with system(runtime) as (app, client, profile, _):
        path, revision = await _open(client)
        async with asyncio.TaskGroup() as group:
            request = group.create_task(_capture_turn(app, path, revision))
            await asyncio.wait_for(runtime.started.wait(), 1)
            profile.revoked.set()
        assert [frame["type"] for frame in request.result()] == ["http.response.start"]
        assert runtime.finalizing.is_set() and runtime.messages == ["read the fixture"]
        assert (await client.get(path, headers=_AUTH)).status_code == 401


async def test_revocation_during_first_send_never_invokes_the_runtime():
    runtime = Runtime()
    runtime.resume.set()
    async with system(runtime) as (app, client, profile, _):
        path, revision = await _open(client)
        sent = await _capture_turn(app, path, revision, after_start=profile.revoked.set)
        assert [frame["type"] for frame in sent] == ["http.response.start"]
        assert runtime.turn_factories == 0 and runtime.messages == []


async def test_reset_timeout_bounds_waiting_not_owned_cleanup():
    class SlowReset(Runtime):
        async def reset(self):
            self.resetting.set()
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                await self.allow_reset.wait()

    runtime = SlowReset()
    runtime.allow_reset.clear()
    async with system(runtime, timeout=0.25) as (_, client, _, _):
        path, revision = await _open(client)
        async with asyncio.TaskGroup() as group:
            reset = group.create_task(
                client.post(f"{path}/reset", json={"expected_revision": revision}, headers=_AUTH)
            )
            try:
                await asyncio.wait_for(runtime.resetting.wait(), 1)
                reply = await asyncio.wait_for(asyncio.shield(reset), 1)
                assert reply.status_code == 503
                assert (await client.get(path, headers=_AUTH)).json()["state"] == "busy"
            finally:
                runtime.allow_reset.set()
        await asyncio.wait_for(runtime.closing.wait(), 1)
        assert (await client.get(path, headers=_AUTH)).status_code == 404


async def test_partially_mutated_reset_is_never_handed_back_as_ready():
    class PartialReset(Runtime):
        async def reset(self):
            self.resets += 1  # Model a partial local mutation before failure.
            self.resetting.set()
            await self.allow_reset.wait()
            raise RuntimeError("reset did not commit")

    runtime = PartialReset()
    runtime.allow_reset.clear()
    runtime.allow_close.clear()
    async with system(runtime) as (_, client, _, _):
        path, revision = await _open(client)
        try:
            async with asyncio.TaskGroup() as group:
                failed = group.create_task(
                    client.post(
                        f"{path}/reset", json={"expected_revision": revision}, headers=_AUTH
                    )
                )
                try:
                    await asyncio.wait_for(runtime.resetting.wait(), 1)
                    assert (await client.get(path, headers=_AUTH)).json()["state"] == "busy"
                finally:
                    runtime.allow_reset.set()
            assert failed.result().status_code == 503 and runtime.resets == 1
            assert (await client.get(path, headers=_AUTH)).status_code == 404
            assert (
                await client.post(f"{path}/turns", json=_turn(revision), headers=_AUTH)
            ).status_code == 404
            assert runtime.turn_factories == 0
            await asyncio.wait_for(runtime.closing.wait(), 1)
            assert (
                await client.post(_BASE, json={"definition_id": "read-only"}, headers=_AUTH)
            ).status_code == 429
        finally:
            runtime.allow_close.set()
        async with asyncio.timeout(2):
            while not runtime.closes:
                await asyncio.sleep(0)


async def test_observed_disconnect_after_create_body_abandons_startup_without_publication():
    initializing = asyncio.Event()
    disconnect = asyncio.Event()
    let_initialize = asyncio.Event()

    class Starting(Runtime):
        async def initialize(self):
            initializing.set()
            await let_initialize.wait()

    runtime = Starting()
    runtime.allow_close.clear()
    async with system(runtime) as (app, client, _, constructed):
        async with asyncio.TaskGroup() as group:
            request = group.create_task(
                _capture_post(app, _BASE, {"definition_id": "read-only"}, disconnect=disconnect)
            )
            try:
                await asyncio.wait_for(initializing.wait(), 1)
                disconnect.set()
                await asyncio.wait_for(runtime.closing.wait(), 1)
                assert (
                    await client.post(_BASE, json={"definition_id": "read-only"}, headers=_AUTH)
                ).status_code == 429
                assert len(constructed) == 1
            finally:
                let_initialize.set()
                runtime.allow_close.set()
        assert request.result() == []


async def test_create_request_cancellation_before_accepting_handoff_cannot_strand_ready_state(
    monkeypatch,
):
    at_handoff = asyncio.Event()
    continue_handoff = asyncio.Event()
    complete = InMemorySessionStore.complete_initialization
    request = None

    async def gate_publication(store, *args, **kwargs):
        if asyncio.current_task() is request:
            at_handoff.set()
            await continue_handoff.wait()
            return await complete(store, *args, **kwargs)
        # Negative control: the startup task finished publication, but has not
        # handed the result to the waiting HTTP request yet.
        session = await complete(store, *args, **kwargs)
        at_handoff.set()
        await continue_handoff.wait()
        return session

    monkeypatch.setattr(InMemorySessionStore, "complete_initialization", gate_publication)
    runtime = Runtime()
    async with system(runtime) as (_, client, _, _):
        request = asyncio.create_task(
            client.post(_BASE, json={"definition_id": "read-only"}, headers=_AUTH)
        )
        try:
            await asyncio.wait_for(at_handoff.wait(), 1)
            request.cancel()
            await asyncio.gather(request, return_exceptions=True)
            assert request.cancelled()
        finally:
            continue_handoff.set()
        await asyncio.wait_for(runtime.closing.wait(), 1)
        assert runtime.closes == 1


async def test_cancelled_startup_waiter_cannot_publish_a_late_runtime():
    started = asyncio.Event()
    saw_cancel = asyncio.Event()
    can_return = asyncio.Event()

    class LateStartup(Runtime):
        async def initialize(self):
            started.set()
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                saw_cancel.set()
                await can_return.wait()

    runtime = LateStartup()
    async with system(runtime) as (_, client, _, constructed):
        create = asyncio.create_task(
            client.post(_BASE, json={"definition_id": "read-only"}, headers=_AUTH)
        )
        try:
            await asyncio.wait_for(started.wait(), 1)
            create.cancel()
            await asyncio.wait_for(saw_cancel.wait(), 1)
            assert (
                await client.post(_BASE, json={"definition_id": "read-only"}, headers=_AUTH)
            ).status_code == 429
        finally:
            can_return.set()
            await asyncio.gather(create, return_exceptions=True)
        assert create.cancelled()
        await asyncio.wait_for(runtime.closing.wait(), 1)
        assert runtime.closes == 1 and len(constructed) == 1


async def test_failed_startup_stays_counted_until_its_runtime_closes():
    class FailedStartup(Runtime):
        async def initialize(self):
            raise RuntimeError("private startup detail")

    runtime = FailedStartup()
    runtime.allow_close.clear()
    async with system(runtime, timeout=0.25) as (_, client, _, constructed):
        async with asyncio.TaskGroup() as group:
            first = group.create_task(
                client.post(_BASE, json={"definition_id": "read-only"}, headers=_AUTH)
            )
            try:
                await asyncio.wait_for(runtime.closing.wait(), 1)
                reply = await asyncio.wait_for(asyncio.shield(first), 1)
                assert reply.status_code == 503 and reply.json()["code"] == "service_unavailable"
                assert "private" not in reply.text and runtime.closes == 0
                other = await client.post(_BASE, json={"definition_id": "read-only"}, headers=_AUTH)
                assert other.status_code == 429 and len(constructed) == 1
            finally:
                runtime.allow_close.set()
        async with asyncio.timeout(2):
            while not runtime.closes:
                await asyncio.sleep(0)
        assert (
            await client.post(_BASE, json={"definition_id": "read-only"}, headers=_AUTH)
        ).status_code == 503
        assert len(constructed) == 2


async def test_cancelled_close_reports_unconfirmed_and_keeps_capacity():
    class CancelledClose(Runtime):
        async def close(self):
            self.closes += 1
            raise asyncio.CancelledError

    runtime = CancelledClose()
    async with system(runtime) as (_, client, _, constructed):
        path, _ = await _open(client)
        reply = await client.delete(path, headers=_AUTH)
        assert reply.status_code == 503 and reply.json()["code"] == "close_unconfirmed"
        assert (await client.get(path, headers=_AUTH)).status_code == 404
        assert (
            await client.post(_BASE, json={"definition_id": "read-only"}, headers=_AUTH)
        ).status_code == 429
        assert runtime.closes == 1 and len(constructed) == 1


async def test_close_timeout_is_not_capacity_reclamation():
    runtime = Runtime()
    runtime.allow_close.clear()
    async with system(runtime, timeout=0.25) as (_, client, _, constructed):
        path, _ = await _open(client)
        try:
            reply = await client.delete(path, headers=_AUTH)
            assert reply.status_code == 503 and reply.json()["code"] == "close_unconfirmed"
            assert runtime.closing.is_set() and runtime.closes == 0
            assert (await client.get(path, headers=_AUTH)).status_code == 404
            assert (
                await client.post(_BASE, json={"definition_id": "read-only"}, headers=_AUTH)
            ).status_code == 429
            assert len(constructed) == 1
        finally:
            runtime.allow_close.set()
        async with asyncio.timeout(2):
            while runtime.closes == 0:
                await asyncio.sleep(0)
        assert (await _open(client))[0] != path


async def test_a_permitted_turn_reads_only_the_bound_fixture_file(tmp_path):
    workspace = tmp_path / "fixture"
    workspace.mkdir()
    target = workspace / "sample.txt"
    target.write_text("fixture data", encoding="utf-8")
    reads = []

    class Reader(Runtime):
        async def _turn(self, message, _stop_requested):
            reads.append(message)
            yield Content(target.read_text(encoding="utf-8"))
            yield End("succeeded")

    async with system(Reader()) as (_, client, _, _):
        path, revision = await _open(client)
        denied = await client.post(f"{path}/turns", json=_turn(revision))
        assert denied.status_code == 401 and reads == []
        accepted = await client.post(f"{path}/turns", json=_turn(revision), headers=_AUTH)
        assert b'"content":"fixture data"' in accepted.content
        assert len(reads) == 1
        assert target.read_text(encoding="utf-8") == "fixture data"
        assert sorted(p.name for p in workspace.iterdir()) == ["sample.txt"]


@asynccontextmanager
async def _lifespan(app):
    incoming = asyncio.Queue()
    outgoing = asyncio.Queue()
    task = asyncio.create_task(
        app({"type": "lifespan", "asgi": {"version": "3.0"}}, incoming.get, outgoing.put)
    )
    started_shutdown = False

    def shutdown():
        nonlocal started_shutdown
        incoming.put_nowait({"type": "lifespan.shutdown"})
        started_shutdown = True

    try:
        incoming.put_nowait({"type": "lifespan.startup"})
        assert (await asyncio.wait_for(outgoing.get(), 1))["type"] == "lifespan.startup.complete"
        yield shutdown, task
    finally:
        if not started_shutdown:
            shutdown()
        await asyncio.wait_for(task, 2)
    assert outgoing.get_nowait()["type"] == "lifespan.shutdown.complete"


async def test_asgi_shutdown_retires_the_ready_runtime_once():
    runtime = Runtime()
    async with system(runtime) as (app, client, _, _):
        async with _lifespan(app):
            await _open(client)
        assert runtime.closes == 1


async def test_fixture_refusal_and_store_share_the_same_shutdown_cutoff(monkeypatch):
    waiting_for_fence = asyncio.Event()
    allow_fence = asyncio.Event()
    begin = InMemorySessionStore.begin_revisioned_shutdown

    async def gated_begin(store):
        waiting_for_fence.set()
        await allow_fence.wait()
        return await begin(store)

    monkeypatch.setattr(InMemorySessionStore, "begin_revisioned_shutdown", gated_begin)
    runtime = Runtime()
    async with system(runtime) as (app, client, _, _):
        async with _lifespan(app) as (shutdown, _):
            try:
                shutdown()
                await asyncio.wait_for(waiting_for_fence.wait(), 1)
                assert (await client.get(f"{_BASE}/absent", headers=_AUTH)).status_code == 404
                await _open(client)  # Admitted before the one authoritative cutoff.
            finally:
                allow_fence.set()
        assert runtime.closes == 1
        assert (await client.get(f"{_BASE}/absent", headers=_AUTH)).status_code == 503


async def test_shutdown_before_complete_body_prevents_late_reservation():
    waiting_body = asyncio.Event()
    allow_body = asyncio.Event()

    async def slow_body():
        waiting_body.set()
        await allow_body.wait()
        yield b'{"definition_id":"read-only"}'

    async with system(Runtime()) as (app, client, _, constructed):
        async with _lifespan(app) as (shutdown, lifespan):
            async with asyncio.TaskGroup() as group:
                create = group.create_task(
                    client.post(
                        _BASE,
                        content=slow_body(),
                        headers=_AUTH + [("Content-Type", "application/json")],
                    )
                )
                try:
                    await asyncio.wait_for(waiting_body.wait(), 1)
                    shutdown()
                    await asyncio.wait_for(lifespan, 1)
                finally:
                    allow_body.set()
        assert create.result().status_code == 503 and not constructed


async def test_shutdown_during_initialization_waits_for_owned_cleanup_and_refuses_publication():
    initializing = asyncio.Event()
    allow_initialize = asyncio.Event()

    class Starting(Runtime):
        async def initialize(self):
            initializing.set()
            await allow_initialize.wait()

    runtime = Starting()
    runtime.allow_close.clear()
    async with system(runtime) as (app, client, _, constructed):
        async with _lifespan(app) as (shutdown, lifespan):
            async with asyncio.TaskGroup() as group:
                create = group.create_task(
                    client.post(_BASE, json={"definition_id": "read-only"}, headers=_AUTH)
                )
                try:
                    await asyncio.wait_for(initializing.wait(), 1)
                    shutdown()
                    async with asyncio.timeout(1):
                        while (
                            await client.get(f"{_BASE}/absent", headers=_AUTH)
                        ).status_code != 503:
                            await asyncio.sleep(0)
                    allow_initialize.set()
                    await asyncio.wait_for(runtime.closing.wait(), 1)
                    assert (await asyncio.wait_for(asyncio.shield(create), 1)).status_code == 503
                    assert not lifespan.done()
                finally:
                    allow_initialize.set()
                    runtime.allow_close.set()
        assert create.result().status_code == 503
        assert runtime.closes == 1 and len(constructed) == 1
