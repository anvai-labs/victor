"""Header-selection counterexamples; no credentials are verified or deployed here."""

from pathlib import Path

import pytest
import yaml
from fastapi import FastAPI, Request
from httpx import ASGITransport, AsyncClient
from starlette.responses import JSONResponse


@pytest.mark.parametrize(
    "headers,count,combined",
    [
        ([("Authorization", "Bearer fixture")], 1, False),
        ([("authorization", "VictorKey fixture"), ("Authorization", "Bearer fixture")], 2, False),
        ([("Authorization", "Bearer fixture, VictorKey fixture")], 1, True),
    ],
)
async def test_experiment_header_convenience_lookup_loses_selection_evidence(
    headers, count, combined
):
    app = FastAPI()

    @app.get("/observe")
    async def observe(request: Request):
        values = request.headers.getlist("authorization")
        selected = request.headers.get("authorization")
        return {
            "raw_count": len(values),
            "convenience_count": int(selected is not None),
            "combined": any("," in value for value in values),
        }

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://fixture") as client:
        result = await client.get("/observe", headers=headers)
    assert result.json() == {"raw_count": count, "convenience_count": 1, "combined": combined}


async def test_experiment_asgi_can_advertise_two_challenges_without_combining_credentials():
    app = FastAPI()
    challenges = ['Bearer realm="victor"', 'VictorKey realm="victor-service"']

    @app.get("/challenge")
    async def challenge():
        response = JSONResponse({"code": "unauthenticated"}, status_code=401)
        for value in challenges:
            response.headers.append("WWW-Authenticate", value)
        return response

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://fixture") as client:
        result = await client.get("/challenge")
    assert result.status_code == 401
    assert result.headers.get_list("www-authenticate") == challenges


def test_session_preview_requires_one_configured_http_credential_scheme():
    path = Path(__file__).resolve().parents[3] / (
        "docs/architecture/contracts/session-http-preview.openapi.yaml"
    )
    preview = yaml.safe_load(path.read_text(encoding="utf-8"))
    assert preview["info"]["x-victor-status"] == "review-only"
    assert preview["security"] == [{"PreviewOAuthBearer": []}, {"PreviewVictorKey": []}]
    schemes = preview["components"]["securitySchemes"]
    assert {name: scheme["scheme"] for name, scheme in schemes.items()} == {
        "PreviewOAuthBearer": "bearer",
        "PreviewVictorKey": "VictorKey",
    }
    assert all(scheme["type"] == "http" for scheme in schemes.values())
    challenge = preview["components"]["responses"]["Unauthenticated"]["headers"]
    assert set(challenge) == {"WWW-Authenticate"}
    assert all(
        "security" not in operation
        for path in preview["paths"].values()
        for method, operation in path.items()
        if method != "parameters"
    )
