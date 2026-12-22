"""Controls for the bounded, test-only HTTP body observer."""

import httpx
import pytest

from .native_session_probe import observe_body

_TERMINAL = b'data: {"v":2,"event":"turn_end","outcome":"succeeded"}\r\n\r\n'


@pytest.mark.parametrize(
    "limit, outcome, transport",
    [
        (len(_TERMINAL) - 2, "unknown", "byte_limit"),
        (len(_TERMINAL), "succeeded", "byte_limit"),
        (len(_TERMINAL) + 5, "succeeded", "eof"),
    ],
)
async def test_body_allowance_bounds_observed_bytes_not_the_socket_chunk(limit, outcome, transport):
    class SplitBody(httpx.AsyncByteStream):
        async def __aiter__(self):
            yield _TERMINAL[:-3]
            yield _TERMINAL[-3:] + b"data:"

    response = httpx.Response(
        200, headers={"Content-Type": "text/event-stream"}, stream=SplitBody()
    )
    try:
        observed = await observe_body(response, max_bytes=limit)
        assert (observed.outcome, observed.transport) == (outcome, transport)
        assert observed.data == (_TERMINAL + b"data:")[:limit]
    finally:
        await response.aclose()


@pytest.mark.parametrize(
    "error_type, message, transfer_encoding, expected",
    [
        (httpx.RemoteProtocolError, "(incomplete chunked read)", "chunked", "incomplete_chunked"),
        (httpx.ReadError, "(incomplete chunked read)", "chunked", "transport_error"),
        (httpx.RemoteProtocolError, "invalid headers", "chunked", "transport_error"),
        (httpx.RemoteProtocolError, "(incomplete chunked read)", "identity", "transport_error"),
    ],
)
async def test_observer_does_not_label_arbitrary_transport_errors_truncated(
    error_type, message, transfer_encoding, expected
):
    class BrokenBody(httpx.AsyncByteStream):
        async def __aiter__(self):
            yield b"data: "
            raise error_type(message)

    response = httpx.Response(
        200,
        headers={"Content-Type": "text/event-stream", "Transfer-Encoding": transfer_encoding},
        stream=BrokenBody(),
    )
    try:
        observed = await observe_body(response)
        assert (observed.transport, observed.outcome) == (expected, "unknown")
    finally:
        await response.aclose()
