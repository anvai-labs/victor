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
    for provider, model in [("lmstudio", "first"), ("vllm", "second")]:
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

    settings = SimpleNamespace(get_provider_settings=lambda name: {"base_url": servers[name].url})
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
        review_app, ["board", str(packet), "--reviewers", "lmstudio:first,vllm:second"]
    )
    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout)["verdict"] == "APPROVE"
    for name, model in [("lmstudio", "first"), ("vllm", "second")]:
        (request,) = servers[name].requests
        body = json.loads(request.body)
        assert body["model"] == model
        assert not body.get("tools")
        assert len(body["messages"]) == 1
        assert "private answer" not in body["messages"][0]["content"]
