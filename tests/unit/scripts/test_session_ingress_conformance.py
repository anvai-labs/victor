"""Opt-in loopback nginx probe for the unmounted session auth draft.

Set VICTOR_PREVIEW_NGINX_IMAGE to a local, immutable nginx image ID on Linux.
No pulling, deployed endpoints, production credentials or real verifier involved.
"""

import asyncio
from contextlib import suppress
import json
import os
import re
import shutil
import socket
import sys
from uuid import uuid4

import pytest
import uvicorn
from fastapi import FastAPI, Request
from httpx import AsyncClient, HTTPError
from starlette.responses import JSONResponse

_IMAGE = os.environ.get("VICTOR_PREVIEW_NGINX_IMAGE")
_RECORDED_IMAGE = "sha256:1ed1b0e1d7652937d6cbdaf4018c7b6fc009a7dd6c3047351e2eddda745de43f"
_CHALLENGES = ['Bearer realm="victor"', 'VictorKey realm="victor-service"']


def _listener():
    listener = socket.socket()
    listener.bind(("127.0.0.1", 0))
    return listener


async def _stop_proxy(process, name):
    cleanup = await asyncio.create_subprocess_exec(
        "docker",
        "rm",
        "-f",
        name,
        stdout=asyncio.subprocess.DEVNULL,
        stderr=asyncio.subprocess.PIPE,
    )
    try:
        async with asyncio.timeout(10):
            _, error = await cleanup.communicate()
            if cleanup.returncode and b"No such container" not in error:
                raise RuntimeError(f"could not remove fixture proxy {name}")
            await process.communicate()
    finally:
        for child in (cleanup, process):
            if child.returncode is None:
                with suppress(ProcessLookupError):
                    child.kill()
                await child.communicate()


@pytest.mark.skipif(not _IMAGE, reason="opt in with a local immutable nginx image ID")
async def test_loopback_proxy_preserves_or_refuses_credential_ambiguity(tmp_path):
    assert sys.platform.startswith("linux") and shutil.which("docker")
    assert re.fullmatch(r"sha256:[0-9a-f]{64}", _IMAGE), "use a locally pinned image ID"
    app = FastAPI()
    observations = []

    @app.get("/probe")
    async def probe(request: Request):
        values = request.headers.getlist("authorization")
        accepted = values == ["Bearer synthetic-fixture"]
        observations.append((len(values), any("," in value for value in values), accepted))
        if accepted:
            return JSONResponse({"shape": "fixture"})
        response = JSONResponse({"code": "unauthenticated"}, status_code=401)
        for challenge in _CHALLENGES:
            response.headers.append("WWW-Authenticate", challenge)
        return response

    server = uvicorn.Server(uvicorn.Config(app, lifespan="off", ws="none", log_level="warning"))
    name = f"victor-ingress-probe-{uuid4().hex[:12]}"
    config = tmp_path / "nginx.conf"
    process = None
    with _listener() as upstream, _listener() as proxy_socket:
        upstream_port = upstream.getsockname()[1]
        proxy_port = proxy_socket.getsockname()[1]
        proxy_socket.close()  # nginx owns the proxy listener, admitted on loopback only.
        temp_paths = "\n".join(
            f"{part}_temp_path /tmp/{part};"
            for part in ("client_body", "proxy", "fastcgi", "uwsgi", "scgi")
        )
        config.write_text(
            f"""pid /tmp/nginx.pid;
worker_processes 1;
error_log stderr crit;
events {{}}
http {{
access_log off;
{temp_paths}
server {{
listen 127.0.0.1:{proxy_port};
location / {{ proxy_pass http://127.0.0.1:{upstream_port}; proxy_http_version 1.1; }}
}}
}}
""",
            encoding="utf-8",
        )
        running = asyncio.create_task(server.serve(sockets=[upstream]))
        try:
            async with asyncio.timeout(20):
                while not server.started:
                    if running.done():
                        running.result()
                        pytest.fail("fixture upstream exited during startup")
                    await asyncio.sleep(0.02)
                process = await asyncio.create_subprocess_exec(
                    "docker",
                    "run",
                    "--rm",
                    "--pull=never",
                    "--name",
                    name,
                    "--network=host",
                    "--read-only",
                    "--cap-drop=ALL",
                    "--security-opt=no-new-privileges",
                    "--tmpfs",
                    "/tmp:rw,nosuid,nodev",
                    "--user",
                    f"{os.getuid()}:{os.getgid()}",
                    "--mount",
                    f"type=bind,src={config},dst=/etc/nginx/probe.conf,readonly",
                    "--entrypoint",
                    "nginx",
                    _IMAGE,
                    "-c",
                    "/etc/nginx/probe.conf",
                    "-g",
                    "daemon off;",
                    stdout=asyncio.subprocess.DEVNULL,
                    stderr=asyncio.subprocess.PIPE,
                )
                async with AsyncClient(
                    base_url=f"http://127.0.0.1:{proxy_port}", trust_env=False
                ) as http:
                    for _ in range(80):
                        if process.returncode is not None:
                            _, stderr = await process.communicate()
                            pytest.fail(
                                "local nginx failed (check the loopback bind for a collision): "
                                + stderr.decode(errors="replace")
                            )
                        try:
                            absent = await http.get("/probe", timeout=0.2)
                            break
                        except HTTPError:
                            await asyncio.sleep(0.06)
                    else:
                        pytest.fail("loopback proxy did not accept requests")
                    assert absent.status_code == 401
                    assert absent.headers.get_list("www-authenticate") == _CHALLENGES
                    valid = await http.get(
                        "/probe", headers={"Authorization": "Bearer synthetic-fixture"}
                    )
                    assert valid.status_code == 200
                    before = len(observations)
                    duplicate = await http.get(
                        "/probe",
                        headers=[
                            ("Authorization", "Bearer synthetic-fixture"),
                            ("Authorization", "VictorKey other-synthetic-fixture"),
                        ],
                    )
                    assert duplicate.status_code in {400, 401}
                    if _IMAGE == _RECORDED_IMAGE:
                        assert duplicate.status_code == 400
                    if duplicate.status_code == 400:
                        assert len(observations) == before, "expected generic ingress rejection"
                    else:
                        assert observations[before:] == [(2, False, False)]
                    combined = await http.get(
                        "/probe",
                        headers={
                            "Authorization": "Bearer synthetic-fixture, VictorKey other-synthetic-fixture"
                        },
                    )
                    assert combined.status_code == 401
                    assert observations[-1] == (1, True, False)
                    assert sum(accepted for _, _, accepted in observations) == 1
                    print(
                        json.dumps(
                            {
                                "image": _IMAGE,
                                "duplicate": duplicate.status_code,
                                "combined": combined.status_code,
                                "challenge_lines": len(_CHALLENGES),
                                "upstream_observations": observations,
                            }
                        )
                    )
        finally:
            server.should_exit = True
            try:
                if process is not None:
                    await _stop_proxy(process, name)
            finally:
                await running
