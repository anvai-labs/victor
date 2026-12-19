"""An external policy, not the model, determines which evidence counts."""

import hashlib
import json

import pytest
from typer.testing import CliRunner

from victor.framework.evidence_board import run_board
from victor.framework.review import ReviewerSpec
from victor.providers.base import CompletionResponse
from victor.ui.commands.review import review_app

ROUTES = [ReviewerSpec("zai", "glm-5.3"), ReviewerSpec("anthropic", "b")]
SHA = "a" * 40
PACKET = json.dumps(
    {
        "stage": "review",
        "subject": "build",
        "criteria": {"C": "tests pass"},
        "sources": {"log": "42 passed", "note": "42 passed"},
    }
)


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


def policy():
    return {
        "repository": "org/project",
        "revision": SHA,
        "packet_sha256": digest(PACKET),
        "sources": {
            "log": {
                "kind": "check",
                "sha256": digest("42 passed"),
                "command": "pytest private_suite",
                "exit_code": 0,
            },
            "note": {"kind": "artifact", "sha256": digest("42 passed"), "location": "report.md:1"},
        },
        "bindings": {"C": "log"},
        "routes": [
            {"provider": "zai", "model": "glm-5.3", "family": "one", "upstream": "east"},
            {"provider": "anthropic", "model": "b", "family": "two", "upstream": "west"},
        ],
    }


async def ask(spec, prompt):
    assert "private_suite" not in prompt and "east" not in prompt
    return CompletionResponse(
        model=spec.model,
        content=json.dumps(
            {
                "analysis": "ok",
                "checks": {
                    "C": {
                        "source": "log",
                        "status": "support",
                        "quote": "42 passed",
                        "reason": "observed",
                    }
                },
            }
        ),
    )


async def run(p, invoke=ask, revision=SHA):
    return await run_board(PACKET, ROUTES, policy_raw=json.dumps(p), revision=revision, ask=invoke)


async def test_policy_cannot_select_local_profile():
    from victor.framework.board_policy import ProfileReviewer

    trusted = policy()
    trusted["routes"][0]["profile"] = "reviewer-a"
    with pytest.raises(ValueError, match="route order"):
        await run(trusted, lambda *_: pytest.fail("dispatched"))
    specs = [ProfileReviewer("zai", "glm-5.3", profile_name="reviewer-a"), ROUTES[1]]
    report = await run_board(PACKET, specs, policy_raw=json.dumps(trusted), revision=SHA, ask=ask)
    assert report["verdict"] == "APPROVE"
    assert report["members"][0]["profile"] == "reviewer-a"
    assert report["provenance"]["routes"][0]["profile"] == "reviewer-a"
    with pytest.raises(ValueError, match="route order"):
        await run_board(PACKET, specs, policy_raw=json.dumps(policy()), revision=SHA, ask=ask)


async def test_pinned_report():
    report = await run(policy())
    assert report["verdict"] == "APPROVE"
    assert report["provenance"]["policy_sha256"] == digest(json.dumps(policy()))
    assert report["provenance"]["revision"] == SHA
    assert "private_suite" not in json.dumps(report)


@pytest.mark.parametrize(
    "fault",
    [
        "packet",
        "source",
        "missing",
        "revision",
        "family",
        "upstream",
        "model",
        "bindings",
        "exit",
        "unknown",
    ],
)
async def test_mismatch_prevents_dispatch(fault):
    p = policy()
    if fault == "packet":
        p["packet_sha256"] = "0" * 64
    if fault == "source":
        p["sources"]["log"]["sha256"] = "0" * 64
    if fault == "missing":
        del p["sources"]["note"]
    if fault == "family":
        p["routes"][1]["family"] = "one"
    if fault == "upstream":
        p["routes"][1]["upstream"] = "east"
    if fault == "model":
        p["routes"][1]["model"] = "other"
    if fault == "bindings":
        p["bindings"] = {}
    if fault == "exit":
        p["sources"]["log"]["exit_code"] = False
    if fault == "unknown":
        p["bindings"]["C"] = "unknown"
    with pytest.raises(ValueError):
        await run(p, lambda *_: pytest.fail("dispatched"), "b" * 40 if fault == "revision" else SHA)


async def test_same_quote_from_wrong_source_cannot_approve():
    async def wrong(spec, prompt):
        result = await ask(spec, prompt)
        return result.model_copy(update={"content": result.content.replace('"log"', '"note"')})

    assert (await run(policy(), wrong))["verdict"] == "INCOMPLETE"


def test_failed_check_blocks_before_provider_setup(tmp_path):
    p = policy()
    p["sources"]["log"]["exit_code"] = 1
    packet = tmp_path / "packet"
    packet.write_text(PACKET)
    manifest = tmp_path / "manifest"
    manifest.write_text(json.dumps(p))
    result = CliRunner().invoke(
        review_app,
        [
            "board",
            str(packet),
            "--policy",
            str(manifest),
            "--revision",
            SHA,
            "--reviewers",
            "zai:glm-5.3,anthropic:b",
        ],
    )
    assert result.exit_code == 1, result.output
    report = json.loads(result.stdout)
    assert report["members"] == [] and report["verdict"] == "REQUEST_CHANGES"
    assert report["provenance"]["failed_checks"] == ["log"]
