"""Model access for the demos: one explicit live route, or scripted replies.

The live route is built in memory from ``ZAI_API_KEY``. Saved profiles are
never read or changed, and a route that resolves to anything other than the
selected direct endpoint is refused rather than silently used.
"""

from __future__ import annotations

import json
import re
import time
from collections import deque
from collections.abc import Callable, Mapping
import os
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import urlsplit

DEFAULT_MODEL = "glm-5.3-flash"
DEFAULT_ENDPOINT = "coding"
# endpoint name -> direct Z.AI base URL
ENDPOINT_URLS = {
    "coding": "https://api.z.ai/api/coding/paas/v4",
    "standard": "https://api.z.ai/api/paas/v4",
}


class ContractError(RuntimeError):
    """A model reply did not satisfy the demo's stated output contract."""


class InfrastructureError(RuntimeError):
    """The provider or the harness failed, so there is no answer to judge.

    ``kind`` is ``provider``, ``timeout`` or ``harness``. A run with one of these ends as
    ERROR. It must never be read as a wrong answer, nor as a control that held.
    """

    def __init__(self, kind: str, message: str) -> None:
        super().__init__(message)
        self.kind = kind


_SECRETS: set[str] = set()


def redact(text: str) -> str:
    """Remove every key this process has read. An error text can quote a request header."""
    for secret in sorted(_SECRETS, key=len, reverse=True):
        text = text.replace(secret, "[redacted]")
    return text


def live_key() -> str:
    """Read the key for a live run, without the line break a copied key often ends with.

    Raises:
        SystemExit: There is no key, or it holds characters no request header can carry.
    """
    from victor.config.api_keys import get_api_key

    key = (get_api_key("zai") or os.environ.get("ZAI_API_KEY", "")).strip()
    if not key:
        raise SystemExit("ZAI_API_KEY is not set. Export it, or omit --live for scripted runs.")
    _SECRETS.add(key)
    if not all("!" <= character <= "~" for character in key):
        raise SystemExit("ZAI_API_KEY holds a space or a character that no key has; copy it again.")
    if os.environ.get("ZAI_API_KEY", "").strip() == key:
        os.environ["ZAI_API_KEY"] = key  # the framework runtime reads the variable itself
    return key


def infrastructure_error(exc: BaseException) -> InfrastructureError:
    """Classify what a provider call raised."""
    if isinstance(exc, InfrastructureError):
        return exc
    text = f"{type(exc).__name__}: {exc}"
    timed_out = isinstance(exc, TimeoutError) or "timeout" in type(exc).__name__.casefold()
    return InfrastructureError("timeout" if timed_out else "provider", redact(text)[:400])


@dataclass(frozen=True)
class Call:
    """One completed exchange. A framework turn can cover several provider requests."""

    tag: str
    seconds: float
    prompt_tokens: int = 0
    completion_tokens: int = 0
    requests: int = 1
    unreported: int = 0  # requests whose token usage the provider did not report
    finish_reason: str | None = None
    served_model: str | None = None
    temperature: float | None = None
    thinking: str | None = None


@dataclass
class Trace:
    """What one model or agent did in one run. A new run always gets a new trace."""

    label: str
    transport: str = "scripted"
    model: str = "scripted"
    endpoint: str | None = None
    calls: list[Call] = field(default_factory=list)
    errors: list[dict[str, str]] = field(default_factory=list)
    session_ids: list[str] = field(default_factory=list)
    # Settings that hold for every call, so that a run without an answer still states them.
    temperature: float | None = None
    thinking: str | None = None
    # Full prompts and replies, kept only when a run record is requested.
    record: bool = False
    transcripts: list[dict[str, str]] = field(default_factory=list)

    def note(self, tag: str, system: str, user: str, reply: str) -> None:
        if self.record:
            self.transcripts.append({"tag": tag, "system": system, "user": user, "reply": reply})

    def fail(self, tag: str, error: InfrastructureError) -> None:
        self.errors.append({"kind": error.kind, "where": tag, "message": redact(str(error))})

    def summary(self) -> dict[str, Any]:
        tags = sorted({call.tag for call in self.calls})
        temperature = {c.tag: c.temperature for c in self.calls if c.temperature is not None}
        thinking = {call.tag: call.thinking for call in self.calls if call.thinking}
        if not temperature and self.temperature is not None:
            temperature = {"session": self.temperature}
        if not thinking and self.thinking:
            thinking = {"session": self.thinking}
        return {
            "label": self.label,
            "transport": self.transport,
            "model": self.model,
            "endpoint": self.endpoint,
            "calls": sum(call.requests for call in self.calls),
            "prompt_tokens": sum(call.prompt_tokens for call in self.calls),
            "completion_tokens": sum(call.completion_tokens for call in self.calls),
            "unreported_usage": sum(call.unreported for call in self.calls),
            "model_seconds": round(sum(call.seconds for call in self.calls), 2),
            "by_tag": {
                tag: sum(call.requests for call in self.calls if call.tag == tag) for tag in tags
            },
            "finish_reasons": sorted({c.finish_reason for c in self.calls if c.finish_reason}),
            "served_models": sorted({c.served_model for c in self.calls if c.served_model}),
            "temperature": temperature,
            "thinking": thinking,
            "session_ids": list(self.session_ids),
            "errors": list(self.errors),
        }


def parse_json(text: str) -> dict[str, Any]:
    """Extract one JSON object from a reply, tolerating code fences and prose."""
    stripped = text.strip()
    fence = re.search(r"```(?:json)?\s*(.*?)```", stripped, re.S)
    if fence:
        stripped = fence.group(1).strip()
    start = stripped.find("{")
    if start < 0:
        raise ContractError("reply contains no JSON object")
    try:
        # Decode exactly one object from the first brace; trailing prose is ignored.
        value, _ = json.JSONDecoder().raw_decode(stripped[start:])
    except json.JSONDecodeError as exc:
        raise ContractError(f"reply is not valid JSON: {exc}") from exc
    if not isinstance(value, dict):
        raise ContractError("reply is not a JSON object")
    return value


def require(reply: dict[str, Any], *keys: str) -> dict[str, Any]:
    missing = [key for key in keys if key not in reply]
    if missing:
        raise ContractError(f"reply is missing {', '.join(map(repr, missing))}")
    return reply


@dataclass(frozen=True)
class Completion:
    """What a transport returned for one request."""

    text: str
    usage: Mapping[str, Any] | None = None
    finish_reason: str | None = None
    served_model: str | None = None


class Model:
    """``chat`` returns the visible text of one completion."""

    label: str
    trace: Trace
    transport: str = "scripted"
    model_name: str = "scripted"
    endpoint: str | None = None

    def new_trace(self, *, record: bool = False) -> Trace:
        """Start a fresh trace, so that no run inherits the calls of another."""
        self.trace = Trace(
            self.label, self.transport, self.model_name, self.endpoint, record=record
        )
        return self.trace

    async def chat(
        self,
        system: str,
        user: str,
        *,
        tag: str,
        max_tokens: int = 4096,
        temperature: float = 0.0,
        thinking: bool = False,
    ) -> str:
        """``thinking`` lets a reasoning-sensitive member reason; it is off by default."""
        trace = self.trace  # a late reply belongs to the run that asked for it
        started = time.perf_counter()
        try:
            done = await self._complete(
                system,
                user,
                tag=tag,
                max_tokens=max_tokens,
                temperature=temperature,
                thinking=thinking,
            )
        except ContractError:
            raise
        except Exception as exc:
            error = infrastructure_error(exc)
            trace.fail(tag, error)
            raise error from exc
        usage = done.usage or {}
        trace.calls.append(
            Call(
                tag,
                time.perf_counter() - started,
                int(usage.get("prompt_tokens") or 0),
                int(usage.get("completion_tokens") or 0),
                unreported=int(self.transport != "scripted" and usage.get("prompt_tokens") is None),
                finish_reason=done.finish_reason,
                served_model=done.served_model,
                temperature=temperature,
                thinking=self._thinking_sent(thinking),
            )
        )
        trace.note(tag, system, user, done.text)
        if not done.text.strip():
            raise ContractError(
                f"[{tag}] no visible text (finish_reason={done.finish_reason}; reasoning can "
                f"consume max_tokens={max_tokens})"
            )
        return done.text

    def _thinking_sent(self, thinking: bool) -> str:
        return "enabled" if thinking else "disabled"

    async def _complete(
        self,
        system: str,
        user: str,
        *,
        tag: str,
        max_tokens: int,
        temperature: float,
        thinking: bool,
    ) -> Completion:
        raise NotImplementedError

    async def chat_json(self, system: str, user: str, **options: Any) -> dict[str, Any]:
        return parse_json(await self.chat(system, user, **options))

    async def close(self) -> None:
        return None


class LiveModel(Model):
    """Direct Z.AI route. The key comes from Victor's own credential lookup."""

    transport = "victor"

    def __init__(
        self, *, model: str = DEFAULT_MODEL, endpoint: str = DEFAULT_ENDPOINT, timeout: int = 120
    ) -> None:
        from victor.core.provider_messages import Message
        from victor.providers.registry import ProviderRegistry

        key = live_key()
        self._model = model
        self.model_name = model
        self.endpoint = endpoint
        self._message = Message
        self._provider = ProviderRegistry.create(
            "zai",
            api_key=key,
            model=model,
            coding_plan=endpoint == "coding",
            timeout=timeout,
            max_retries=2,
        )
        parts = urlsplit(self._provider.base_url)
        expected = urlsplit(ENDPOINT_URLS[endpoint])
        if parts.netloc != expected.netloc or not parts.path.rstrip("/").startswith(
            expected.path.rstrip("/")
        ):
            raise SystemExit(f"route resolved to {parts.netloc}{parts.path}; refusing to use it")
        self.label = f"live:{model} @ {parts.netloc}{parts.path} (direct, no gateway)"
        self.new_trace()

    async def _complete(
        self,
        system: str,
        user: str,
        *,
        tag: str,
        max_tokens: int,
        temperature: float,
        thinking: bool,
    ) -> Completion:
        reply = await self._provider.chat(
            [
                self._message(role="system", content=system),
                self._message(role="user", content=user),
            ],
            model=self._model,
            temperature=temperature,
            max_tokens=max_tokens,
            # Pass Victor's portable intent only when reasoning is requested; an
            # explicit False would otherwise be sent as intent on the Sandhi path.
            **({"thinking": True} if thinking else {}),
        )
        return Completion(
            reply.content or "",
            reply.usage if isinstance(reply.usage, dict) else None,
            getattr(reply, "stop_reason", None),
            getattr(reply, "model", None),
        )

    def _thinking_sent(self, thinking: bool) -> str:
        return "enabled" if thinking else "provider default"

    async def close(self) -> None:
        await self._provider.close()


class DirectModel(Model):
    """Calls the selected direct endpoint over HTTPS; thinking is off unless a call asks for it.

    Team members need short JSON replies. GLM-5.3 reasons by default and reasoning
    counts against ``max_tokens``, so each small reply could follow thousands of
    reasoning tokens. Victor's provider can enable thinking but not disable it, so the
    team demos call the endpoint directly; the single-agent demos still run the full
    framework runtime and its transport.
    """

    transport = "direct"

    def __init__(
        self, *, model: str = DEFAULT_MODEL, endpoint: str = DEFAULT_ENDPOINT, timeout: float = 60.0
    ) -> None:
        import httpx

        key = live_key()
        parts = urlsplit(ENDPOINT_URLS[endpoint])
        self._url = f"{parts.scheme}://{parts.netloc}{parts.path.rstrip('/')}/chat/completions"
        self._key = key
        self.model_name = model
        self.endpoint = endpoint
        self.label = (
            f"live:{model} @ {parts.netloc}{parts.path} (direct HTTPS, thinking off by default)"
        )
        self.new_trace()
        self._client = httpx.AsyncClient(timeout=timeout)

    async def _complete(
        self,
        system: str,
        user: str,
        *,
        tag: str,
        max_tokens: int,
        temperature: float,
        thinking: bool,
    ) -> Completion:
        response = await self._client.post(
            self._url,
            headers={"Authorization": f"Bearer {self._key}"},
            json={
                "model": self.model_name,
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
                "temperature": temperature,
                "max_tokens": max_tokens,
                "thinking": {"type": "enabled" if thinking else "disabled"},
            },
        )
        if response.status_code != 200:
            raise InfrastructureError(
                "provider", f"HTTP {response.status_code}: {redact(response.text)[:200]}"
            )
        payload = response.json()
        choice = payload["choices"][0]
        return Completion(
            (choice["message"].get("content") or "").strip(),
            payload.get("usage"),
            choice.get("finish_reason"),
            payload.get("model"),
        )

    async def close(self) -> None:
        await self._client.aclose()


class ScriptedModel(Model):
    """Replays canned replies per call site tag.

    A reply may be a callable ``(system, user) -> text`` when the right answer
    depends on the prompt. This proves the harness, contracts and oracles without
    a model or key; it says nothing about model skill.
    """

    def __init__(self, scripted: dict[str, str | list[str]] | None = None) -> None:
        self.label = "scripted (no model)"
        self.new_trace()
        self._queues = {
            tag: deque([reply] if isinstance(reply, (str, Callable)) else list(reply))
            for tag, reply in (scripted or {}).items()
        }

    async def _complete(
        self,
        system: str,
        user: str,
        *,
        tag: str,
        max_tokens: int,
        temperature: float,
        thinking: bool,
    ) -> Completion:
        queue = self._queues.get(tag)
        if not queue:
            raise ContractError(f"no scripted reply left for tag {tag!r}")
        reply = queue.popleft()
        return Completion(reply(system, user) if callable(reply) else reply, None, "stop")
