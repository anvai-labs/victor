"""Explicit loopback authority and bounded HTTP input for the unexposed fixture."""

from __future__ import annotations

import asyncio
import ipaddress
import json
import re
from dataclasses import dataclass, field
from enum import Enum
from secrets import compare_digest
from urllib.parse import urlsplit

from starlette.requests import Request
from starlette.responses import JSONResponse

_NO_STORE = {"Cache-Control": "no-store"}
_MAX_BODY = 256 * 1024
_MAX_MESSAGE = 32 * 1024
_MAX_REQUEST_FRAMES = 1024
_IDENTIFIER = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,127}")
_KEY = re.compile(rb"[A-Za-z0-9_-]{24,128}")


class Problem(Enum):
    AUTH = (401, "unauthenticated", "Unauthorized")
    INVALID = (400, "invalid_request", "Bad Request")
    TOO_LARGE = (413, "payload_too_large", "Content Too Large")
    TARGET = (404, "target_unavailable", "Not Found")
    SESSION = (404, "session_unavailable", "Not Found")
    BUSY = (409, "session_busy", "Conflict")
    STALE = (409, "session_changed", "Conflict")
    CAPACITY = (429, "capacity_exhausted", "Too Many Requests")
    UNAVAILABLE = (503, "service_unavailable", "Service Unavailable")
    CLOSE = (503, "close_unconfirmed", "Service Unavailable")

    def response(self) -> JSONResponse:
        status, code, title = self.value
        headers = dict(_NO_STORE)
        if self is Problem.AUTH:
            headers["WWW-Authenticate"] = 'VictorKey realm="victor-local"'
        return JSONResponse(
            {"type": "about:blank", "status": status, "title": title, "code": code},
            status,
            headers=headers,
            media_type="application/problem+json",
        )


class Refused(Exception):
    def __init__(self, problem: Problem) -> None:
        self.problem = problem


@dataclass(frozen=True, slots=True)
class LoopbackProfile:
    """One provisioned synthetic key; no provider credentials or hosted namespace."""

    authority: str
    workspace: str
    local_key: bytes = field(repr=False)
    revoked: asyncio.Event = field(default_factory=asyncio.Event, init=False, compare=False)

    def __post_init__(self) -> None:
        parsed = urlsplit(f"http://{self.authority}")
        address = ipaddress.ip_address(parsed.hostname or "")
        # Match the literal configured authority, not another spelling or a forwarded name.
        host = f"[{address}]" if address.version == 6 else str(address)
        if not address.is_loopback or not parsed.port or self.authority != f"{host}:{parsed.port}":
            raise ValueError("fixture requires a literal loopback authority and explicit port")
        if not _KEY.fullmatch(self.local_key) or not _IDENTIFIER.fullmatch(self.workspace):
            raise ValueError("invalid synthetic fixture provision")

    def require_current(self) -> None:
        if self.revoked.is_set():
            raise Refused(Problem.AUTH)

    def authenticate(self, request: Request) -> None:
        self.require_current()
        fields = request.scope["headers"]
        hosts = [value for name, value in fields if name.lower() == b"host"]
        auth = [value for name, value in fields if name.lower() == b"authorization"]
        try:
            local_peer = (
                request.client is not None and ipaddress.ip_address(request.client.host).is_loopback
            )
        except ValueError:
            local_peer = False
        if (
            not local_peer
            or request.scope.get("scheme") != "http"
            or hosts != [self.authority.encode("ascii")]
            or request.scope["query_string"]
            or len(auth) != 1
            or len(auth[0]) > 138
            or any(name.lower() in {b"cookie", b"origin"} for name, _ in fields)
        ):
            raise Refused(Problem.AUTH)
        scheme, _, key = auth[0].partition(b" ")
        if (
            scheme.lower() != b"victorkey"
            or not _KEY.fullmatch(key)
            or not compare_digest(key, self.local_key)
        ):
            raise Refused(Problem.AUTH)


def refuse_replay(request: Request) -> None:
    if "idempotency-key" in request.headers or "last-event-id" in request.headers:
        raise Refused(Problem.INVALID)


def _unique_members(pairs: list[tuple[str, object]]) -> dict[str, object]:
    value: dict[str, object] = {}
    for key, member in pairs:
        if key in value:
            raise ValueError("duplicate decoded member")
        value[key] = member
    return value


async def read_command(request: Request, fields: set[str], budget: float) -> dict[str, str]:
    """Decode after authority and target visibility, never echo an input value."""
    refuse_replay(request)
    if request.headers.get("content-type", "").partition(";")[0].lower() != "application/json":
        raise Refused(Problem.INVALID)
    body = bytearray()
    try:
        async with asyncio.timeout(budget):
            # Count raw ASGI receives, including empty continuations that
            # Request.stream() can skip without a scheduling checkpoint.
            for index in range(_MAX_REQUEST_FRAMES):
                if index and index % 32 == 0:
                    await asyncio.sleep(0)
                frame = await request.receive()
                if frame["type"] != "http.request":
                    raise Refused(Problem.INVALID)
                chunk = frame.get("body", b"")
                if len(chunk) > _MAX_BODY - len(body):
                    raise Refused(Problem.TOO_LARGE)
                body.extend(chunk)
                if not frame.get("more_body", False):
                    break
            else:
                raise Refused(Problem.TOO_LARGE)
        value = json.loads(body.decode("utf-8"), object_pairs_hook=_unique_members)
        if not isinstance(value, dict) or value.keys() != fields:
            raise Refused(Problem.INVALID)
        for key, item in value.items():
            if not isinstance(item, str) or not item:
                raise Refused(Problem.INVALID)
            if key == "message":
                if len(item.encode("utf-8")) > _MAX_MESSAGE:
                    raise Refused(Problem.TOO_LARGE)
            elif not _IDENTIFIER.fullmatch(item):
                raise Refused(Problem.INVALID)
    except TimeoutError as exc:
        raise Refused(Problem.UNAVAILABLE) from exc
    except (ValueError, RecursionError) as exc:
        raise Refused(Problem.INVALID) from exc
    return value
