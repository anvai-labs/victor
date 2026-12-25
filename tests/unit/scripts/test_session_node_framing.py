"""Compare bounded framing decisions on bytes fetched by a real Node HTTP client."""

import asyncio
import json
import os
from pathlib import Path
import shutil
import socket

import pytest
import uvicorn
from fastapi import FastAPI
from jsonschema import Draft202012Validator
from starlette.responses import StreamingResponse

_ROOT = Path(__file__).resolve().parents[3]
_NODE = shutil.which("node")
_OK = b'data: {"v":2,"event":"turn_end","outcome":"succeeded"}'
_FAILED = b'data: {"v":2,"event":"turn_end","outcome":"failed"}'
_CASES = {
    "utf_crlf": (
        b'data: {"v":2,"event":"content","content":"\xc3\xa9"}\r\n\r\n' + _OK + b"\r\n\r\n",
        "succeeded",
        "succeeded",
    ),
    "unterminated": (_OK + b"\n", "unknown", "succeeded"),
    "later_terminal": (_FAILED + b"\n\n" + _OK + b"\n\n", "failed", "succeeded"),
    "duplicate_key": (
        b'data: {"v":2,"event":"turn_end","outcome":"failed","outc\\u006fme":"succeeded"}\n\n',
        "unknown",
        "succeeded",
    ),
    "later_bad_utf": (_OK + b"\n\ndata: \xff\n\n", "succeeded", None),
}


def _unique_members(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("ambiguous member")
        result[key] = value
    return result


def _strict_fixture_outcome(body, schema):
    """Bounded record oracle for the fixture corpus, not an incremental decoder."""
    assert len(body) <= 4096
    normalized = body.replace(b"\r\n", b"\n").replace(b"\r", b"\n")
    for record in normalized.split(b"\n\n")[:-1]:
        try:
            lines = record.decode("utf-8", errors="strict").split("\n")
            data = "\n".join(line[6:] for line in lines if line.startswith("data: "))
            if not data:
                continue
            frame = json.loads(data, object_pairs_hook=_unique_members)
        except ValueError:
            return "unknown"
        if not schema.is_valid(frame):
            return "unknown"
        if frame["event"] == "turn_end":
            return frame["outcome"]
    return "unknown"


@pytest.mark.skipif(not _NODE, reason="Node is required for the preview HTTP witness")
async def test_real_node_http_bytes_do_not_make_lenient_terminal_inference_safe():
    app = FastAPI()
    requests = []

    @app.get("/fixture/{case}")
    async def fixture(case: str):
        requests.append(case)
        body = _CASES[case][0]

        async def fragments():
            # Force writes through UTF-8 and CRLF boundaries without assuming
            # any particular coalescing of the bytes delivered by TCP/fetch.
            for byte in body:
                yield bytes([byte])
                await asyncio.sleep(0)

        return StreamingResponse(fragments(), media_type="text/event-stream")

    schema_path = _ROOT / "docs/architecture/contracts/session-stream-preview.schema.json"
    schema = Draft202012Validator(json.loads(schema_path.read_text(encoding="utf-8")))
    server = uvicorn.Server(uvicorn.Config(app, lifespan="off", ws="none", log_level="warning"))
    process = None
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
        running = asyncio.create_task(server.serve(sockets=[listener]))
        try:
            async with asyncio.timeout(16):
                while not server.started:
                    if running.done():
                        running.result()
                        pytest.fail("loopback server exited during startup")
                    await asyncio.sleep(0.02)
                process = await asyncio.create_subprocess_exec(
                    _NODE,
                    str(_ROOT / "tests/fixtures/session_conformance/observe_http_sse.cjs"),
                    f"http://127.0.0.1:{port}",
                    *_CASES,
                    env={"PATH": os.defpath},
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.PIPE,
                )
                stdout, stderr = await process.communicate()
                assert process.returncode == 0, stderr.decode(errors="replace")
        finally:
            if process is not None and process.returncode is None:
                process.kill()
                await process.communicate()
            server.should_exit = True
            await running

    evidence = json.loads(stdout)
    assert requests == list(_CASES)  # No POST, replay or alternate endpoint.
    assert set(evidence) == set(_CASES)
    for case, (wire, strict, lenient) in _CASES.items():
        captured = bytes.fromhex(evidence[case]["hex"])
        assert captured == wire
        assert _strict_fixture_outcome(captured, schema) == strict, case
        assert evidence[case]["lenient"] == lenient, case
