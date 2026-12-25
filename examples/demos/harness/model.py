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
from collections.abc import Callable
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


@dataclass(frozen=True)
class Call:
    tag: str
    seconds: float
    prompt_tokens: int = 0
    completion_tokens: int = 0


@dataclass
class Trace:
    label: str
    calls: list[Call] = field(default_factory=list)
    # Full prompts and replies, kept only when a run record is requested.
    record: bool = False
    transcripts: list[dict[str, str]] = field(default_factory=list)

    def note(self, tag: str, system: str, user: str, reply: str) -> None:
        if self.record:
            self.transcripts.append({"tag": tag, "system": system, "user": user, "reply": reply})

    def summary(self) -> dict[str, Any]:
        return {
            "label": self.label,
            "calls": len(self.calls),
            "prompt_tokens": sum(call.prompt_tokens for call in self.calls),
            "completion_tokens": sum(call.completion_tokens for call in self.calls),
            "model_seconds": round(sum(call.seconds for call in self.calls), 2),
            "by_tag": {
                tag: sum(1 for call in self.calls if call.tag == tag)
                for tag in sorted({call.tag for call in self.calls})
            },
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


class Model:
    """``chat`` returns the visible text of one completion."""

    label: str
    trace: Trace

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
        raise NotImplementedError

    async def chat_json(self, system: str, user: str, **options: Any) -> dict[str, Any]:
        return parse_json(await self.chat(system, user, **options))

    async def close(self) -> None:
        return None


class LiveModel(Model):
    """Direct Z.AI route. The key comes from Victor's own credential lookup."""

    def __init__(
        self, *, model: str = DEFAULT_MODEL, endpoint: str = DEFAULT_ENDPOINT, timeout: int = 120
    ) -> None:
        from victor.config.api_keys import get_api_key
        from victor.core.provider_messages import Message
        from victor.providers.registry import ProviderRegistry

        if not get_api_key("zai"):
            raise SystemExit("ZAI_API_KEY is not set. Export it, or omit --live for scripted runs.")
        self._model = model
        self.model_name = model
        self.endpoint = endpoint
        self._message = Message
        self._provider = ProviderRegistry.create(
            "zai", model=model, coding_plan=endpoint == "coding", timeout=timeout, max_retries=2
        )
        parts = urlsplit(self._provider.base_url)
        expected = urlsplit(ENDPOINT_URLS[endpoint])
        if parts.netloc != expected.netloc or not parts.path.rstrip("/").startswith(
            expected.path.rstrip("/")
        ):
            raise SystemExit(f"route resolved to {parts.netloc}{parts.path}; refusing to use it")
        self.label = f"live:{model} @ {parts.netloc}{parts.path} (direct, no gateway)"
        self.trace = Trace(self.label)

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
        started = time.perf_counter()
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
        usage = reply.usage if isinstance(reply.usage, dict) else {}
        self.trace.calls.append(
            Call(
                tag,
                time.perf_counter() - started,
                int(usage.get("prompt_tokens") or 0),
                int(usage.get("completion_tokens") or 0),
            )
        )
        if not (reply.content or "").strip():
            raise ContractError(
                f"[{tag}] no visible text (reasoning can consume max_tokens={max_tokens})"
            )
        self.trace.note(tag, system, user, reply.content)
        return reply.content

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

    def __init__(
        self, *, model: str = DEFAULT_MODEL, endpoint: str = DEFAULT_ENDPOINT, timeout: float = 60.0
    ) -> None:
        import httpx

        from victor.config.api_keys import get_api_key

        key = get_api_key("zai") or os.environ.get("ZAI_API_KEY", "")
        if not key:
            raise SystemExit("ZAI_API_KEY is not set. Export it, or omit --live for scripted runs.")
        parts = urlsplit(ENDPOINT_URLS[endpoint])
        self._url = f"{parts.scheme}://{parts.netloc}{parts.path.rstrip('/')}/chat/completions"
        self._key = key
        self.model_name = model
        self.endpoint = endpoint
        self.label = (
            f"live:{model} @ {parts.netloc}{parts.path} (direct HTTPS, thinking off by default)"
        )
        self.trace = Trace(self.label)
        self._client = httpx.AsyncClient(timeout=timeout)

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
        started = time.perf_counter()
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
            raise ContractError(f"[{tag}] HTTP {response.status_code}: {response.text[:200]}")
        payload = response.json()
        usage = payload.get("usage") or {}
        self.trace.calls.append(
            Call(
                tag,
                time.perf_counter() - started,
                int(usage.get("prompt_tokens") or 0),
                int(usage.get("completion_tokens") or 0),
            )
        )
        content = (payload["choices"][0]["message"].get("content") or "").strip()
        if not content:
            raise ContractError(
                f"[{tag}] empty content (finish_reason="
                f"{payload['choices'][0].get('finish_reason')})"
            )
        self.trace.note(tag, system, user, content)
        return content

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
        self.trace = Trace(self.label)
        self._queues = {
            tag: deque([reply] if isinstance(reply, (str, Callable)) else list(reply))
            for tag, reply in (scripted or {}).items()
        }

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
        queue = self._queues.get(tag)
        if not queue:
            raise ContractError(f"no scripted reply left for tag {tag!r}")
        self.trace.calls.append(Call(tag, 0.0))
        reply = queue.popleft()
        text = reply(system, user) if callable(reply) else reply
        self.trace.note(tag, system, user, text)
        return text
