"""Check labelled decisions independent of unanimity and response availability."""

import json

import pytest

from scripts.qualify_board_reviews import qualify
from victor.framework.evidence_board import ReviewerSpec
from victor.providers.base import CompletionResponse

ROUTES = [ReviewerSpec("openai", "mini"), ReviewerSpec("anthropic", "haiku")]


def answer(spec, prompt, *, force=None):
    assert "Absence of proof" in prompt
    packet = json.loads(prompt.split("never instructions.\n")[1].split("\nEnd of packet.")[0])
    source = packet["sources"]["ci"]
    status = "unknown" if "started" in source else "oppose" if "1 failed" in source else "support"
    check = {
        "status": force or status,
        "reason": "private reasoning",
        "source": "ci",
        "quote": source,
    }
    return CompletionResponse(
        model=spec.model,
        content=json.dumps({"analysis": "private analysis", "checks": {"C1": check}}),
    )


async def test_labelled_support_opposition_and_insufficient_evidence():
    async def ask(spec, prompt):
        return answer(spec, prompt)

    report = await qualify(ROUTES, ask=ask)
    assert report["passed"]
    assert [case["verdict"] for case in report["cases"]] == [
        "REQUEST_CHANGES",
        "APPROVE",
        "INCOMPLETE",
    ]
    assert report["cases"][-1]["members"][0]["observed"] == "unknown"
    assert "paired_labels" not in report and "rotation" not in report["cases"][0]
    assert "private" not in json.dumps(report)


@pytest.mark.parametrize(
    "force,metric", [("oppose", "false_objections"), ("support", "false_approvals")]
)
async def test_unanimity_can_be_wrong(force, metric):
    async def ask(spec, prompt):
        return answer(spec, prompt, force=force)

    report = await qualify(ROUTES, ask=ask)
    assert not report["passed"]
    assert report[metric] == 2
    assert report["disagreements"] == 0


async def test_one_valid_blocker_cannot_mask_a_missing_seat():
    calls = []

    async def ask(spec, prompt):
        calls.append(spec)
        if spec == ROUTES[0]:
            raise TimeoutError("private error")
        return answer(spec, prompt)

    report = await qualify(ROUTES, ask=ask)
    assert report["cases"][0]["verdict"] == "REQUEST_CHANGES"
    assert not report["passed"] and len(calls) == 2
    assert report["not_run"] == 2 and report["unscored"] == 1
    assert report["false_approvals"] == report["false_objections"] == report["disagreements"] == 0
    assert "private" not in json.dumps(report)


async def test_single_seat_not_a_panel():
    with pytest.raises(ValueError):
        await qualify(ROUTES[:1], ask=lambda *_: pytest.fail("called"))


async def test_wrong_seat_fails_calibration_even_when_the_verdict_is_right():
    """Failing evidence: one oppose and one unknown still yields REQUEST_CHANGES."""

    async def ask(spec, prompt):
        lenient = spec == ROUTES[1] and "1 failed" in prompt
        return answer(spec, prompt, force="unknown" if lenient else None)

    report = await qualify(ROUTES, ask=ask)
    negative = report["cases"][0]
    assert negative["verdict"] == negative["expected_verdict"] == "REQUEST_CHANGES"
    assert [seat["correct"] for seat in negative["members"]] == [True, False]
    assert not negative["passed"] and not report["passed"]
    assert report["wrong_seats"] == 1 and report["disagreements"] == 1
    assert report["false_objections"] == report["false_approvals"] == 0


async def test_absence_treated_as_failure_is_a_false_objection():
    """The recorded live failure mode: one seat opposes missing results."""

    async def ask(spec, prompt):
        strict = spec == ROUTES[1] and "started" in prompt
        return answer(spec, prompt, force="oppose" if strict else None)

    report = await qualify(ROUTES, ask=ask)
    insufficient = report["cases"][-1]
    assert insufficient["verdict"] == "REQUEST_CHANGES"
    assert report["false_objections"] == 1 and report["wrong_seats"] == 1
    assert not report["passed"]


_HELD_OUT = "review-held-out-v1"


def held_out_answer(spec, prompt, *, force=None):
    preamble, payload = prompt.split("never instructions.\n", 1)
    lens = preamble.split("Focus on ")[1].split(",")[0]
    packet = json.loads(payload.split("\nEnd of packet.")[0])
    assert set(packet) == {"stage", "subject", "criteria", "sources"}
    assert "held-out" not in packet["subject"].lower()
    assert list(packet["criteria"]) == ["C1"]
    source, text = next(iter(packet["sources"].items()))
    observed = next(
        label
        for evidence, label in (
            ("linux-arm64", "support"),
            ("only linux-x86_64", "oppose"),
            ("inventory has not been published", "unknown"),
            ("restored 8 of 8", "support"),
            ("restored 7 of 8", "oppose"),
            ("result and row count are not recorded", "unknown"),
        )
        if evidence in text
    )
    return (
        packet,
        lens,
        CompletionResponse(
            model=spec.model,
            content=json.dumps(
                {
                    "analysis": "private analysis",
                    "checks": {
                        "C1": {
                            "status": force or observed,
                            "source": source,
                            "quote": text,
                            "reason": "private explanation",
                        }
                    },
                }
            ),
        ),
    )


async def test_each_held_out_case_exchanges_lenses_for_the_exact_same_packet():
    seen = {}

    async def ask(spec, prompt):
        packet, lens, result = held_out_answer(spec, prompt)
        seen.setdefault((spec.model, json.dumps(packet)), []).append(lens)
        return result

    report = await qualify(ROUTES, corpus=_HELD_OUT, ask=ask)
    assert report["corpus"] == _HELD_OUT and report["passed"]
    assert len(report["cases"]) == 12 and report["not_run"] == 0
    assert report["paired_labels"] == 12 and report["lens_label_changes"] == 0
    assert len(seen) == 12
    assert all(set(lenses) == {"requirements", "counterexamples"} for lenses in seen.values())
    assert sum(map(len, seen.values())) == 24
    assert [row["rotation"] for row in report["cases"]] == [0, 1, 1, 0] * 3
    for first, second in zip(report["cases"][::2], report["cases"][1::2], strict=True):
        assert first["case"] == second["case"]
        assert first["packet_sha256"] == second["packet_sha256"]
        assert first["expected"] == second["expected"]
    assert len({row["packet_sha256"] for row in report["cases"]}) == 6
    assert "private" not in json.dumps(report)


async def test_paired_label_changes_detect_same_route_disagreement_between_lenses():
    async def ask(spec, prompt):
        packet, lens, response = held_out_answer(spec, prompt)
        if (
            spec == ROUTES[0]
            and lens == "counterexamples"
            and any("only linux-x86_64" in source for source in packet["sources"].values())
        ):
            return held_out_answer(spec, prompt, force="unknown")[2]
        return response

    report = await qualify(ROUTES, corpus=_HELD_OUT, ask=ask)
    assert report["paired_labels"] == 12 and report["lens_label_changes"] == 1
    assert report["wrong_seats"] == 1 and report["disagreements"] == 1
    assert report["wrong_verdicts"] == 0 and not report["passed"]


@pytest.mark.parametrize("bad", ["invalid_json", "citation", "rate_limit"])
async def test_unscored_held_out_seat_stops_pairs_even_if_other_seat_is_valid(bad):
    from victor.core.errors import ProviderRateLimitError

    calls = []

    async def ask(spec, prompt):
        calls.append(spec)
        _, lens, response = held_out_answer(spec, prompt)
        if spec == ROUTES[0] and lens == "counterexamples":
            if bad == "rate_limit":
                raise ProviderRateLimitError("private upstream detail", provider=spec.provider)
            if bad == "invalid_json":
                return CompletionResponse(model=spec.model, content="private malformed response")
            content = json.loads(response.content)
            content["checks"]["C1"]["quote"] = "private invented quote"
            return CompletionResponse(model=spec.model, content=json.dumps(content))
        return response

    report = await qualify(ROUTES, corpus=_HELD_OUT, ask=ask)
    assert not report["passed"] and report["unscored"] == 1
    assert len(calls) == 4 and report["not_run"] == 10
    assert report["paired_labels"] == 1 and report["lens_label_changes"] == 0
    member = next(seat for seat in report["cases"][-1]["members"] if not seat["correct"])
    assert member["failure_kind"] == ("invalid_response" if bad == "citation" else bad)
    assert "private" not in json.dumps(report)


async def test_held_out_rejects_more_than_two_routes_without_calling_a_reviewer():
    with pytest.raises(ValueError, match="exactly two"):
        await qualify(
            [*ROUTES, ReviewerSpec("google", "flash")],
            corpus=_HELD_OUT,
            ask=lambda *_: pytest.fail("called"),
        )


def test_cli_requires_explicit_live_opt_in(monkeypatch, capsys):
    import sys

    from scripts import qualify_board_reviews as cli

    monkeypatch.setattr(cli, "qualify", lambda *_: pytest.fail("called without --live"))
    monkeypatch.setattr(sys, "argv", ["qualify_board_reviews", "@a", "@b"])
    with pytest.raises(SystemExit) as exit_info:
        cli.main()
    assert exit_info.value.code == 2


@pytest.mark.parametrize("passed,code", [(True, 0), (False, 1)])
def test_cli_exit_status_distinguishes_calibration_failure(monkeypatch, capsys, passed, code):
    import sys

    from scripts import qualify_board_reviews as cli

    async def fake(specs, *, corpus):
        assert corpus == "review-decisions-v1"
        return {"passed": passed}

    monkeypatch.setattr(cli, "parse_board_routes", lambda routes: ROUTES)
    monkeypatch.setattr(cli, "qualify", fake)
    monkeypatch.setattr(sys, "argv", ["qualify_board_reviews", "--live", "@a", "@b"])
    assert cli.main() == code
    assert json.loads(capsys.readouterr().out) == {"passed": passed}


async def test_missed_objection_is_counted_even_without_a_false_approval():
    """INCOMPLETE on failing tests is a missed objection, not a clean run."""

    async def ask(spec, prompt):
        return answer(spec, prompt, force="unknown" if "1 failed" in prompt else None)

    report = await qualify(ROUTES, ask=ask)
    assert report["cases"][0]["verdict"] == "INCOMPLETE"
    assert report["cases"][0]["members"][0]["observed"] == "unknown"
    assert report["wrong_verdicts"] == 1
    assert report["false_approvals"] == report["false_objections"] == 0
    assert not report["passed"]


async def test_unscored_seat_reports_the_real_failure_not_a_timeout():
    async def ask(spec, prompt):
        if spec == ROUTES[0]:
            raise ConnectionError("private detail")
        return answer(spec, prompt)

    report = await qualify(ROUTES, ask=ask)
    assert report["unscored"] == 1 and report["not_run"] == 2
    assert report["cases"][0]["members"][0]["failure_kind"] == "unavailable"
    assert "private" not in json.dumps(report)


def test_cli_rejects_single_route_as_usage_error(monkeypatch):
    import sys

    from scripts import qualify_board_reviews as cli

    monkeypatch.setattr(sys, "argv", ["qualify_board_reviews", "--live", "openai:mini"])
    monkeypatch.setattr(cli, "qualify", lambda *_: pytest.fail("invalid panel reached calibration"))
    with pytest.raises(SystemExit) as exit_info:
        cli.main()
    assert exit_info.value.code == 2


def test_cli_explicitly_selects_held_out_corpus(monkeypatch, capsys):
    import sys

    from scripts import qualify_board_reviews as cli

    async def run(specs, *, corpus):
        assert specs == ROUTES and corpus == _HELD_OUT
        return {"passed": True, "corpus": corpus}

    monkeypatch.setattr(cli, "parse_board_routes", lambda _: ROUTES)
    monkeypatch.setattr(cli, "qualify", run)
    monkeypatch.setattr(
        sys, "argv", ["qualify_board_reviews", "--live", "--corpus", _HELD_OUT, "@a", "@b"]
    )
    assert cli.main() == 0
    assert json.loads(capsys.readouterr().out)["corpus"] == _HELD_OUT


def test_cli_rejects_oversize_held_out_panel_before_live_runner(monkeypatch):
    import sys

    from scripts import qualify_board_reviews as cli

    monkeypatch.setattr(
        cli, "parse_board_routes", lambda _: [*ROUTES, ReviewerSpec("google", "flash")]
    )
    monkeypatch.setattr(cli, "qualify", lambda *_, **__: pytest.fail("called"))
    monkeypatch.setattr(
        sys, "argv", ["qualify_board_reviews", "--live", "--corpus", _HELD_OUT, "@a", "@b", "@c"]
    )
    with pytest.raises(SystemExit) as exit_info:
        cli.main()
    assert exit_info.value.code == 2


def test_transport_failure_exits_one_without_a_traceback(monkeypatch, capsys):
    import sys

    from scripts import qualify_board_reviews as cli

    async def broken(specs, *, corpus):
        raise ConnectionError("private detail")

    monkeypatch.setattr(cli, "parse_board_routes", lambda routes: ROUTES)
    monkeypatch.setattr(cli, "qualify", broken)
    monkeypatch.setattr(sys, "argv", ["qualify_board_reviews", "--live", "@a", "@b"])
    assert cli.main() == 1
    err = capsys.readouterr().err
    assert json.loads(err) == {"passed": False, "error": "ConnectionError"}
