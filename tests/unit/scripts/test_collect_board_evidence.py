"""Protected CI records create packets, never the reverse."""

import json

import pytest

from scripts.collect_board_evidence import collect, main
from victor.framework.evidence_board import run_board
from victor.framework.review import ReviewerSpec
from victor.providers.base import CompletionResponse

HEAD = "a" * 40
ROUTES = [ReviewerSpec("zai", "glm-5.3"), ReviewerSpec("anthropic", "beta")]


def record():
    return {
        "repository": "org/repo",
        "revision": HEAD,
        "subject": "check regression",
        "criteria": {"C1": "tests passed"},
        "bindings": {"C1": "ci"},
        "sources": {
            "ci": {
                "kind": "check",
                "command": "pytest private_suite",
                "exit_code": 0,
                "text": "1 passed\r\n",
            },
            "notes": {"kind": "artifact", "location": "file:1", "text": "✓"},
        },
        "routes": [
            {"provider": s.provider, "model": s.model, "family": s.model, "upstream": s.provider}
            for s in ROUTES
        ],
    }


@pytest.mark.parametrize("exit_code,verdict", [(0, "APPROVE"), (1, "REQUEST_CHANGES")])
async def test_collector_roundtrip(tmp_path, exit_code, verdict):
    source = tmp_path / "ci.json"
    output = tmp_path / "review"
    data = record()
    data["sources"]["ci"]["exit_code"] = exit_code
    source.write_text(json.dumps(data))
    args = [str(source), str(output), "--repository", "org/repo", "--revision", HEAD]
    assert main(args) == 0
    assert main(args) == 2  # no replacing an existing approval
    raw = (output / "packet.json").read_bytes().decode()
    policy = (output / "policy.json").read_bytes().decode()
    assert "private_suite" not in raw
    assert json.loads(raw)["sources"]["ci"] == "1 passed\r\n"

    async def ask(spec, prompt):
        assert exit_code == 0 and "private_suite" not in prompt
        return CompletionResponse(
            model=spec.model,
            content=json.dumps(
                {
                    "analysis": "test",
                    "checks": {
                        "C1": {
                            "status": "support",
                            "source": "ci",
                            "quote": "1 passed",
                            "reason": "result",
                        }
                    },
                }
            ),
        )

    result = await run_board(raw, ROUTES, revision=HEAD, policy_raw=policy, ask=ask)
    assert result["verdict"] == verdict
    assert len(result["members"]) == (0 if exit_code else 2)


@pytest.mark.parametrize(
    "case",
    [
        "duplicate",
        "wrong_revision",
        "repository",
        "extra",
        "exit",
        "oversize",
        "aliases",
        "missing",
        "same_family",
    ],
)
def test_invalid_records_rejected(case):
    data = record()
    if case == "wrong_revision":
        data["revision"] = "b" * 40
    if case == "repository":
        data["repository"] = "other/repo"
    if case == "extra":
        data["sources"]["ci"]["sha256"] = "a" * 64
    if case == "exit":
        data["sources"]["ci"]["exit_code"] = False
    if case == "oversize":
        data["sources"]["ci"]["text"] = "x" * 8193
    if case == "aliases":
        data["routes"][0]["provider"] = "zai"
        data["routes"][1]["provider"] = "zhipu"
    if case == "missing":
        del data["sources"]["ci"]["text"]
    if case == "same_family":
        data["routes"][1]["family"] = ROUTES[0].model
    raw = json.dumps(data)
    if case == "duplicate":
        raw = raw.replace('"exit_code":', '"exit_code":1,"exit_code":')
    with pytest.raises(ValueError):
        collect(raw, "org/repo", HEAD)
