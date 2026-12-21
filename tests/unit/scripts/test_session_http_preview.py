"""Falsifiable examples for the review-only session HTTP contract, not route tests."""

import asyncio
from pathlib import Path
from uuid import UUID

import pytest
import yaml
from fastapi import FastAPI, HTTPException
from httpx import ASGITransport, AsyncClient
from jsonschema import Draft202012Validator, ValidationError

from victor.integrations.api.chat_sse_response import ChatSSEResponse
from web.server.session_store import InMemorySessionStore, WebSession

_SPEC = (
    Path(__file__).resolve().parents[3]
    / "docs/architecture/contracts/session-http-preview.openapi.yaml"
)


@pytest.fixture(scope="module")
def preview():
    return yaml.safe_load(_SPEC.read_text(encoding="utf-8"))


def _validator(preview, name):
    # Only the components' JSON Schema dialect and examples are exercised here.
    return Draft202012Validator(
        {"$ref": f"#/components/schemas/{name}", "components": preview["components"]}
    )


@pytest.mark.parametrize(
    "name,valid,invalid",
    [
        (
            "SessionCreate",
            {"definition_id": "fixture"},
            [{"definition_id": "fixture", "principal_id": "other"}, {}, {"definition_id": "../fi"}],
        ),
        (
            "TurnStart",
            {"expected_revision": "r0", "message": "next"},
            [
                {"message": "next"},
                {"expected_revision": "r0", "message": ""},
                {"expected_revision": "r0", "message": "x" * 32769},
                {"expected_revision": "r0", "message": "next", "model": "caller-supplied"},
            ],
        ),
        ("Reset", {"expected_revision": "r0"}, [{}, {"expected_revision": 0}]),
        (
            "Session",
            {
                "session_id": str(UUID(int=1)),
                "definition_id": "fixture",
                "definition_revision": "d0",
                "revision": "r0",
                "state": "ready",
            },
            [
                {"session_id": "s", "revision": "r0", "state": "active"},
                {
                    "session_id": "s",
                    "definition_id": "fixture",
                    "definition_revision": "d0",
                    "revision": "r0",
                    "state": "draining",
                },
            ],
        ),
        (
            "ConflictProblem",
            {"type": "about:blank", "title": "Conflict", "status": 409, "code": "session_busy"},
            [
                {"type": "about:blank", "title": "Conflict", "status": 404, "code": "session_busy"},
                {
                    "type": "about:blank",
                    "title": "Conflict",
                    "status": 409,
                    "code": "capacity_exhausted",
                },
                {
                    "type": "about:blank",
                    "title": "Conflict",
                    "status": 409,
                    "code": "session_busy",
                    "run_id": "unsolicited-owner-data",
                },
            ],
        ),
    ],
)
def test_preview_json_schema_examples(preview, name, valid, invalid):
    for schema in preview["components"]["schemas"].values():
        Draft202012Validator.check_schema(schema)
    validator = _validator(preview, name)
    validator.validate(valid)
    for instance in invalid:
        with pytest.raises(ValidationError):
            validator.validate(instance)


def test_preview_only_acknowledges_ephemeral_operations(preview):
    operations = [
        operation
        for path in preview["paths"].values()
        for method, operation in path.items()
        if method != "parameters"
    ]
    assert preview["info"]["x-victor-status"] == "review-only"
    assert len(operations) == 5
    assert all("202" not in operation["responses"] for operation in operations)
    assert "security" in preview
    assert all("security" not in operation for operation in operations)  # No auth overrides.
    assert all(
        parameter["in"] != "query" for parameter in preview["components"]["parameters"].values()
    )


def test_preview_errors_bind_status_and_code_for_each_operation(preview):
    # Check the advertised HTTP status as well as standalone schema examples.
    components = preview["components"]
    for item in preview["paths"].values():
        for method, operation in item.items():
            if method == "parameters":
                continue
            for status, response in operation["responses"].items():
                if not status.startswith(("4", "5")):
                    continue
                if "$ref" in response:
                    response = components["responses"][response["$ref"].rsplit("/", 1)[1]]
                ref = response["content"]["application/problem+json"]["schema"]["$ref"]
                name = ref.rsplit("/", 1)[1]
                contract = components["schemas"][name]["allOf"][1]["properties"]
                assert contract["status"]["const"] == int(status)
                codes = contract["code"]
                for code in codes.get("enum", [codes.get("const")]):
                    _validator(preview, name).validate(
                        {
                            "type": "about:blank",
                            "title": "Fixture",
                            "status": int(status),
                            "code": code,
                        }
                    )


async def test_experiment_a_stream_cannot_replace_committed_http_status():
    """Exercise the real SSE response owner; the test router is not a Victor API."""
    app = FastAPI()
    dispatched = []

    async def never_admitted():
        raise HTTPException(409, "fixture conflict")
        yield "unreachable"

    async def accepted_body():
        dispatched.append("started")
        yield "data: fixture\n\n"

    @app.post("/after-headers")
    async def after_headers():
        return ChatSSEResponse(never_admitted())

    @app.post("/before-headers")
    async def before_headers():
        raise HTTPException(409, "fixture conflict")

    @app.post("/accepted")
    async def accepted():
        return ChatSSEResponse(accepted_body())

    transport = ASGITransport(app=app, raise_app_exceptions=False)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        late = await client.post("/after-headers")
        early = await client.post("/before-headers")
        valid = await client.post("/accepted")
    assert late.status_code == 200 and late.text == ""
    assert early.status_code == 409 and early.json() == {"detail": "fixture conflict"}
    assert valid.status_code == 200 and valid.text == "data: fixture\n\n"
    assert dispatched == ["started"]


async def test_experiment_transferred_claim_is_released_on_first_send_failure():
    """Exercise the existing response close hook, after a simulated handoff only."""
    sequence = []

    async def body():
        sequence.append("dispatched")
        yield "data: fixture\n\n"

    async def release():
        sequence.append("released")

    async def receive():
        await asyncio.Event().wait()

    async def send(frame):
        assert frame["type"] == "http.response.start"
        sequence.append("send_failed")
        raise BrokenPipeError("fixture")

    response = ChatSSEResponse(body(), on_close=release)
    async with asyncio.timeout(3):
        await response({"type": "http", "asgi": {"spec_version": "2.3"}}, receive, send)
    assert sequence == ["send_failed", "released"]


@pytest.mark.parametrize("guarded", [False, True])
def test_experiment_a_delayed_reset_needs_a_revision_even_without_overlap(guarded):
    """Tiny counterexample: serialization by itself says nothing about stale intent."""
    revision = 0
    history = ["original"]

    def mutate(expected, message=None):
        nonlocal revision
        if guarded and expected != revision:
            return "session_changed"
        revision += 1
        if message is None:
            history.clear()
        else:
            history.append(message)
        return "accepted"

    assert mutate(0) == "accepted"  # The first reset response is lost.
    assert mutate(1, "newer turn") == "accepted"
    retry = mutate(0)
    assert (retry, history) == (
        ("session_changed", ["newer turn"]) if guarded else ("accepted", [])
    )


@pytest.mark.parametrize("rotate_on_drain", [False, True])
def test_experiment_a_revision_observed_busy_is_not_a_ready_snapshot(rotate_on_drain):
    # A client can read metadata while the turn owns the claim and still lack
    # the transcript changes made before that turn is handed back as ready.
    revision_at_admission = 1
    observed_while_busy = revision_at_admission
    history = ["turn result committed during drain"]
    revision_at_ready = revision_at_admission + int(rotate_on_drain)
    if observed_while_busy == revision_at_ready:
        history.clear()  # Stale reset issued against the busy snapshot.
    assert history == (["turn result committed during drain"] if rotate_on_drain else [])


def test_experiment_json_schema_string_length_is_not_a_byte_limit(preview):
    message = "\U0001f642" * 8193
    _validator(preview, "TurnStart").validate({"expected_revision": "r0", "message": message})
    assert len(message) < 32768 < len(message.encode("utf-8"))


async def test_experiment_legacy_lookup_removal_is_not_runtime_retirement():
    """Characterize the legacy store with teardown explicitly held open."""
    closing = asyncio.Event()
    finish = asyncio.Event()

    class Client:
        async def close(self):
            closing.set()
            await finish.wait()

    store = InMemorySessionStore(max_sessions=1)
    session, _ = await store.add(WebSession("fixture", Client(), last_activity=0.0))
    assert not await store.has_capacity()
    removed = await store.pop_idle(1)
    assert removed == [session]
    task = asyncio.create_task(session.agent.close())
    try:
        async with asyncio.timeout(3):
            await closing.wait()
        assert await store.get("fixture") is None
        assert not task.done()
        assert await store.has_capacity()
    finally:
        finish.set()
        await task
