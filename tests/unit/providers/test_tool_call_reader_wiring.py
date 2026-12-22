"""Every provider path refuses the calls of a cut-off or malformed reply (FEP-0053)."""

import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from victor.providers.azure_openai_provider import AzureOpenAIProvider
from victor.providers.base import CompletionResponse, StreamChunk
from victor.providers.bedrock_provider import BedrockProvider
from victor.providers.deepseek_provider import DeepSeekProvider
from victor.providers.httpx_openai_compat import HttpxOpenAICompatProvider
from victor.providers.huggingface_provider import HuggingFaceProvider
from victor.providers.openai_compat import iter_provider_sse_chunks
from victor.providers.vertex_provider import VertexAIProvider


class _Httpx(HttpxOpenAICompatProvider):
    """The shared base class is abstract, so its smallest real form is tested."""

    name = "httpx"

    def supports_streaming(self):
        return True

    def supports_tools(self):
        return True


GOOD, BROKEN = '{"path": "a"}', '{"path": '
OPENAI_FORMAT = [AzureOpenAIProvider, HuggingFaceProvider, _Httpx]
CASES = pytest.mark.parametrize(
    ("arguments", "reason", "runs"),
    [
        (GOOD, "tool_calls", True),
        (BROKEN, "tool_calls", False),
        (GOOD, "length", False),
        (GOOD, "error", False),
    ],
)


def _runs(calls):
    assert calls, "the call must be returned either way, so that it can be answered"
    return not any(call.get("_invalid") for call in calls)


def _bare(kind):
    provider = kind.__new__(kind)
    provider._provider_logger = MagicMock()
    return provider


def _delta(arguments):
    function = {"name": "write", "arguments": arguments}
    return {"delta": {"tool_calls": [{"index": 0, "id": "c1", "function": function}]}}


@CASES
@pytest.mark.parametrize("kind", OPENAI_FORMAT)
def test_openai_format_whole(kind, arguments, reason, runs):
    call = {"id": "c1", "function": {"name": "write", "arguments": arguments}}
    body = {"choices": [{"message": {"tool_calls": [call]}, "finish_reason": reason}]}

    assert _runs(_bare(kind)._parse_response(body, "m").tool_calls) is runs


@CASES
@pytest.mark.parametrize("kind", OPENAI_FORMAT)
def test_openai_format_streamed(kind, arguments, reason, runs):
    provider, calls = _bare(kind), []
    provider._parse_stream_chunk({"choices": [_delta(arguments)]}, calls)
    last = provider._parse_stream_chunk(
        {"choices": [{"delta": {}, "finish_reason": reason}]}, calls
    )

    assert _runs(last.tool_calls) is runs


@pytest.mark.parametrize(
    ("reason", "runs"),
    [("STOP", True), ("MAX_TOKENS", False), ("SAFETY", False), ("MODEL_ARMOR", False)],
)
def test_vertex(reason, runs):
    provider = _bare(VertexAIProvider)
    part = {"functionCall": {"name": "write", "args": {"path": "a"}}}
    body = {"candidates": [{"finishReason": reason, "content": {"parts": [part]}}]}

    assert _runs(provider._parse_response(body, "m").tool_calls) is runs
    assert _runs(provider._parse_stream_chunk(body, []).tool_calls) is runs


def _bedrock_block(name, arguments, closed=True):
    yield {"contentBlockStart": {"start": {"toolUse": {"toolUseId": name, "name": name}}}}
    yield {"contentBlockDelta": {"delta": {"toolUse": {"input": arguments}}}}
    if closed:
        yield {"contentBlockStop": {}}


@pytest.mark.parametrize(
    ("second", "reason", "runs"),
    [
        (("read", GOOD), "tool_use", True),
        (("read", GOOD), "max_tokens", False),
        (("read", BROKEN), "tool_use", False),
        (("", GOOD), "tool_use", False),
        (("read", GOOD, False), "tool_use", False),
    ],
    ids=["good", "cut off", "broken", "no name", "never closed"],
)
async def test_bedrock_streamed(second, reason, runs):
    events = [
        *_bedrock_block("write", GOOD),
        *_bedrock_block(*second),
        {"messageStop": {"stopReason": reason}},
    ]
    provider = _bare(BedrockProvider)
    provider._build_converse_request = lambda *args: {}
    client = SimpleNamespace(converse_stream=lambda **kwargs: {"stream": events})
    provider._get_client = AsyncMock(return_value=client)

    last = [chunk async for chunk in provider.stream([], model="m")][-1]

    assert len(last.tool_calls) == 2 and _runs(last.tool_calls) is runs


@pytest.mark.parametrize(("reason", "runs"), [("tool_use", True), ("max_tokens", False)])
def test_bedrock_whole(reason, runs):
    use = {"toolUse": {"toolUseId": "c1", "name": "write", "input": {"path": "a"}}}
    body = {"output": {"message": {"content": [use]}}, "stopReason": reason}

    assert _runs(_bare(BedrockProvider)._parse_converse_response(body, "m").tool_calls) is runs


def _dsml(*invokes):
    text = "".join(f'<|DSML|invoke name="write">{body}' for body in invokes)
    return f"<|DSML|tool_calls>{text}".replace("|", "｜")


_PARAM = '<|DSML|parameter name="path" string="{}">{}</|DSML|parameter>'
_CLOSE = "</|DSML|invoke>"
DSML_GOOD = _PARAM.format("true", "a") + _CLOSE


@pytest.mark.parametrize(
    ("text", "reason", "runs"),
    [
        (_dsml(DSML_GOOD), "stop", True),
        (_dsml(DSML_GOOD), "length", False),
        (_dsml(DSML_GOOD, '<|DSML|parameter name="path" string="true">b'), "stop", False),
        (_dsml(_PARAM.format("false", "[1,") + _CLOSE), "stop", False),
        (_dsml('<|DSML|parameter name="path" string="true">b'), "stop", False),
        (
            _dsml('<|DSML|parameter name="dry_run">true</|DSML|parameter>' + DSML_GOOD),
            "stop",
            False,
        ),
        (_dsml(_PARAM.format("true", "b") + DSML_GOOD), "stop", False),
        (_dsml(_PARAM.format("true", 'how <|DSML|invoke name="x"> works') + _CLOSE), "stop", True),
    ],
    ids=[
        "good",
        "cut off",
        "second call unfinished",
        "broken value",
        "only call unfinished",
        "unreadable parameter",
        "parameter given twice",
        "format quoted in an argument",
    ],
)
def test_deepseek_text_calls(text, reason, runs):
    provider = _bare(DeepSeekProvider)
    provider.text_response_mode = None
    reply = CompletionResponse(content=text, stop_reason=reason, model="m")

    assert _runs(provider._repair_dsml(reply).tool_calls) is runs


@pytest.mark.parametrize("lost", [False, True])
async def test_a_lost_line_refuses_the_calls(lost):
    """Without the lost fragment, the arguments below are valid but name another path."""

    async def lines():
        yield "data: " + json.dumps({"choices": [_delta('{"path": "/tmp')]})
        yield "data: {broken" if lost else ": comment"
        yield "data: " + json.dumps(
            {
                "choices": [
                    {"delta": {"tool_calls": [{"index": 0, "function": {"arguments": '"}'}}]}}
                ]
            }
        )
        yield 'data: {"choices": [{"delta": {}, "finish_reason": "tool_calls"}]}'
        yield "data: [DONE]"

    response = SimpleNamespace(aiter_lines=lines)
    parse = _bare(AzureOpenAIProvider)._parse_stream_chunk
    seen = [
        chunk.tool_calls
        async for chunk in iter_provider_sse_chunks(response, parse, StreamChunk)
        if chunk.tool_calls
    ]

    assert len(seen) == 2 and all(_runs(calls) is not lost for calls in seen)


async def test_a_lost_first_call_refuses_the_second():
    """The model asked for both, so running one alone may be wrong."""

    async def lines():
        yield "data: {broken"
        yield "data: " + json.dumps({"choices": [_delta(GOOD)]})
        yield 'data: {"choices": [{"delta": {}, "finish_reason": "tool_calls"}]}'

    parse = _bare(AzureOpenAIProvider)._parse_stream_chunk
    response = SimpleNamespace(aiter_lines=lines)
    chunks = [chunk async for chunk in iter_provider_sse_chunks(response, parse, StreamChunk)]

    assert _runs(chunks[-1].tool_calls) is False


def test_empty_stream_fields_are_ignored_and_whole_objects_accepted():
    provider, calls = _bare(AzureOpenAIProvider), []
    for delta in (
        {"tool_calls": None},
        {"tool_calls": [{"index": 0, "id": "c1", "function": {"name": "ls", "arguments": None}}]},
        {"tool_calls": [{"index": 0, "id": None, "function": {"arguments": {"path": "a"}}}]},
        {"tool_calls": [{"index": 0, "function": {"arguments": {"path": "a"}}}]},
        {"tool_calls": [{"index": 0, "function": {"arguments": ""}}]},
    ):
        provider._parse_stream_chunk({"choices": [{"delta": delta}]}, calls)
    last = provider._parse_stream_chunk(
        {"choices": [{"delta": {}, "finish_reason": "tool_calls"}]}, calls
    )

    assert last.tool_calls == [{"id": "c1", "name": "ls", "arguments": {"path": "a"}}]
