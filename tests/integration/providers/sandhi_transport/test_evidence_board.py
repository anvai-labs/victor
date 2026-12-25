"""Exercise CLI, provider registry, and Sandhi over two loopback HTTP servers."""

import json
from types import SimpleNamespace

import pytest
from typer.testing import CliRunner

from victor.ui.commands.review import review_app

pytestmark = pytest.mark.integration


def test_board_routes_isolated_requests(fixture_server, tmp_path, monkeypatch):
    pytest.importorskip("sandhi_gateway")
    servers = {}
    routes = [("zai", "glm-5.3"), ("inferflux", "edge-fixture")]
    for provider, model in routes:
        vote = {
            "analysis": f"private answer from {model}",
            "checks": {
                "C1": {"status": "support", "source": "ci", "quote": "42 passed", "reason": "count"}
            },
        }
        response = {
            "id": "fixture",
            "model": model,
            "object": "chat.completion",
            "created": 1,
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": json.dumps(vote)},
                    "finish_reason": "stop",
                }
            ],
            "usage": {"prompt_tokens": 12, "completion_tokens": 22, "total_tokens": 34},
        }
        servers[provider] = fixture_server(body=json.dumps(response).encode())

    from victor.config.profile_settings import ProfileConfig

    profile = ProfileConfig(
        provider="zai",
        model="glm-5.3",
        account="coding-fixture",
        coding_plan=True,
        gateway=None,
        base_url=servers["zai"].url + "/api/coding/paas/v4/",
    )

    def resolve(name, extras=None, *, account_name=None):
        if name == "zai":
            assert account_name == "coding-fixture"
            assert extras["coding_plan"] is True and extras["gateway"] is None
            return {"base_url": extras["base_url"], "coding_plan": True, "api_key": "fixture-key"}
        return {"base_url": servers[name].url, "api_key": "fixture-key"}

    settings = SimpleNamespace(
        load_profiles=lambda: {"zai-glm53-direct": profile}, get_provider_settings=resolve
    )
    monkeypatch.setattr("victor.config.settings.load_settings", lambda: settings)
    packet = tmp_path / "packet.json"
    packet.write_text(
        json.dumps(
            {
                "stage": "review",
                "subject": "commit 123",
                "criteria": {"C1": "passes tests"},
                "sources": {"ci": "pytest: 42 passed"},
            }
        )
    )
    result = CliRunner().invoke(
        review_app,
        ["board", str(packet), "--reviewers", "@zai-glm53-direct,inferflux:edge-fixture"],
    )
    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout)["verdict"] == "APPROVE"
    assert "fixture-key" not in result.stdout
    for name, model in routes:
        (request,) = servers[name].requests
        if name == "zai":
            assert request.path == "/api/coding/paas/v4/chat/completions"
        body = json.loads(request.body)
        assert body["model"] == model
        assert not body.get("tools")
        system, user = body["messages"]
        assert system["role"] == "system" and "JSON" in system["content"]
        assert "commit 123" not in system["content"]
        assert user["role"] == "user" and "commit 123" in user["content"]
        assert "private answer" not in json.dumps(body["messages"])
