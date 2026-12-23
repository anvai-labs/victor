"""llama.cpp replies reach Victor through the installed Sandhi binding, ``timings`` included.

llama-server adds a ``timings`` object to every Chat reply and to the last chunk of every
stream. Sandhi releases before 0.28.1 refused the whole reply for that unknown field, so a
llama.cpp model could not answer on the typed transport. The mocked-runtime tests in
``test_sandhi_transport.py`` cannot see a rule that lives inside the binding, so this runs
the real binding against a local stand-in for llama-server. The shapes are the ones recorded
from llama-server build b1-6ea215d (Sandhi #569).
"""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

pytest.importorskip("sandhi_gateway")

from victor.core.errors import ProviderError
from victor.providers.base import Message
from victor.providers.llamacpp_provider import LlamaCppProvider
from victor.providers.sandhi_transport import resolve_transport_class

MODEL = "qwen2.5-0.5b"
TIMINGS = {
    "cache_n": 5,
    "prompt_n": 25,
    "prompt_ms": 8.082,
    "prompt_per_token_ms": 0.32328,
    "prompt_per_second": 3093.29,
    "predicted_n": 8,
    "predicted_ms": 23.142,
    "predicted_per_token_ms": 2.89275,
    "predicted_per_second": 345.69,
}
USAGE = {
    "completion_tokens": 8,
    "prompt_tokens": 30,
    "total_tokens": 38,
    "prompt_tokens_details": {"cached_tokens": 5},
}
TOKENS = {"prompt_tokens": 30, "completion_tokens": 8, "total_tokens": 38}


def _envelope(**fields):
    return {
        "id": "chatcmpl-1",
        "created": 1797999851,
        "model": MODEL,
        "system_fingerprint": "b1-6ea215d",
        **fields,
    }


def _with_timings(frame, timings):
    if timings is not None:
        frame["timings"] = timings
    return frame


def _buffered(timings):
    return _with_timings(
        _envelope(
            object="chat.completion",
            choices=[
                {
                    "index": 0,
                    "finish_reason": "stop",
                    "message": {"role": "assistant", "content": "Hello!"},
                }
            ],
            usage=dict(USAGE),
        ),
        timings,
    )


def _chunk(delta, finish=None):
    return _envelope(
        object="chat.completion.chunk",
        choices=[{"index": 0, "delta": delta, "finish_reason": finish}],
    )


def _stream(timings, usage_chunk):
    """llama-server puts ``timings`` on the usage chunk when the caller asks for usage, and
    on the finish chunk when it does not."""
    finish = _chunk({}, "stop")
    frames = [_chunk({"role": "assistant", "content": "Hello"}), _chunk({"content": "!"}), finish]
    if usage_chunk:
        frames.append(
            _with_timings(
                _envelope(object="chat.completion.chunk", choices=[], usage=dict(USAGE)),
                timings,
            )
        )
    else:
        _with_timings(finish, timings)
    return "".join(f"data: {json.dumps(frame)}\n\n" for frame in frames) + "data: [DONE]\n\n"


class _StandIn(ThreadingHTTPServer):
    """Answers like llama-server and remembers each request it was sent."""

    def __init__(self):
        self.requests = []
        self.timings = dict(TIMINGS)
        # None follows the request, as llama-server does; a test can force either answer.
        self.usage_chunk = None
        super().__init__(("127.0.0.1", 0), _Handler)

    def reply(self, body):
        if body.get("stream"):
            asked = bool((body.get("stream_options") or {}).get("include_usage"))
            usage_chunk = asked if self.usage_chunk is None else self.usage_chunk
            return _stream(self.timings, usage_chunk).encode(), "text/event-stream"
        return json.dumps(_buffered(self.timings)).encode(), "application/json"


class _Handler(BaseHTTPRequestHandler):
    def do_POST(self):
        length = int(self.headers.get("content-length") or 0)
        body = json.loads(self.rfile.read(length) or b"{}")
        self.server.requests.append({"path": self.path, "body": body})
        payload, content_type = self.server.reply(body)
        self.send_response(200)
        self.send_header("content-type", content_type)
        self.send_header("content-length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self, *_args):
        pass


@pytest.fixture
def llama_server():
    server = _StandIn()
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        yield server
    finally:
        server.shutdown()
        server.server_close()


def _provider(server):
    cls = resolve_transport_class("llamacpp", LlamaCppProvider, {})
    return cls(api_key="not-needed", base_url=f"http://127.0.0.1:{server.server_address[1]}/v1")


def _tokens(usage):
    return {name: usage[name] for name in TOKENS}


async def _chat(server):
    provider = _provider(server)
    try:
        return await provider.chat([Message(role="user", content="hi")], model=MODEL)
    finally:
        await provider.close()


async def _stream_reply(server):
    provider = _provider(server)
    try:
        return [
            chunk
            async for chunk in provider.stream([Message(role="user", content="hi")], model=MODEL)
        ]
    finally:
        await provider.close()


@pytest.mark.asyncio
async def test_reply_with_timings_is_delivered_and_timings_stay_upstream(llama_server):
    reply = await _chat(llama_server)

    assert len(llama_server.requests) == 1, "the real binding must dial the stand-in"
    assert llama_server.requests[0]["path"].endswith("/chat/completions")
    assert reply.content == "Hello!"
    assert reply.stop_reason == "stop"
    assert _tokens(reply.usage) == TOKENS
    assert "timings" not in json.dumps(reply.raw_response)


@pytest.mark.asyncio
async def test_stream_with_timings_on_its_last_chunk_is_delivered(llama_server):
    chunks = await _stream_reply(llama_server)

    assert len(llama_server.requests) == 1
    assert llama_server.requests[0]["body"].get("stream") is True
    assert "".join(chunk.content for chunk in chunks) == "Hello!"
    assert chunks[-1].is_final
    assert chunks[-1].stop_reason == "stop"
    assert chunks[-1].usage is not None
    assert _tokens(chunks[-1].usage) == TOKENS


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "timings",
    [
        {"prompt_n": 25, "note": "opaque"},
        {"prompt_n": {"state": 1}},
        {"prompt_n": [25]},
        [25],
        "25",
    ],
    ids=["string", "object", "array", "list", "text"],
)
async def test_timings_that_are_not_plain_numbers_are_still_refused(llama_server, timings):
    llama_server.timings = timings

    with pytest.raises(ProviderError):
        await _chat(llama_server)


@pytest.mark.asyncio
async def test_stream_with_timings_that_are_not_plain_numbers_is_still_refused(llama_server):
    llama_server.timings = {"prompt_n": 25, "note": "opaque"}

    with pytest.raises(ProviderError):
        await _stream_reply(llama_server)


@pytest.mark.asyncio
@pytest.mark.parametrize("timings", [None, dict(TIMINGS)], ids=["without-timings", "with-timings"])
async def test_stream_without_the_usage_it_was_asked_for_is_refused(llama_server, timings):
    """Why the stand-in answers the usage request: Sandhi asks every stream for its usage and
    refuses one that does not report it, whatever else the last chunk carries."""
    llama_server.timings = timings
    llama_server.usage_chunk = False

    with pytest.raises(ProviderError, match="unqualified"):
        await _stream_reply(llama_server)

    asked = (llama_server.requests[0]["body"].get("stream_options") or {}).get("include_usage")
    assert asked is True
