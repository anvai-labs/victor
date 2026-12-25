"""Every demo's oracle against wrong replies that must fail and right variants that must pass.

A scripted pass only shows that one prepared answer is accepted. These cases show what the
oracle rejects. Several are replies a live model really gave.
"""

from __future__ import annotations

import copy
import json
from typing import Any

import pytest

from examples.demos import DEMOS
from examples.demos.harness import runner, world
from examples.demos.harness.agent import ReferenceAgent
from examples.demos.harness.execution import run_pytest
from examples.demos.harness.model import ScriptedModel
from examples.demos.harness.oracle import DENIES, GRANTS, affirms, cites_rule
from examples.demos.harness.runner import RunResult, run_demo
from examples.demos.single import claim_significance, plan_build_hidden_tests
from examples.demos.teams.debate import cites_a_figure
from examples.demos.teams.group_chat import cause_and_fix_stated
from examples.demos.teams.human_in_the_loop import is_the_rollback
from examples.demos.teams.reflection import lint, promises_a_time

J = json.dumps
TRUTH = sorted(world.EXPENSE_VIOLATIONS)


def says(text: str, to: str | None = None, *, done: bool = False) -> str:
    return J({"content": text, "done": done, "handoff_to": to})


def emails(approved: str, denied: str) -> str:
    return J({"emails": [{"id": "RR-501", "body": approved}, {"id": "RR-503", "body": denied}]})


def _script(identifier: str) -> dict[str, Any]:
    return copy.deepcopy(DEMOS[identifier].prepare().scripted)


def _edited(identifier: str, tag: str, index: int = 0, **changes: Any) -> str:
    """The prepared reply of ``tag`` with some fields replaced."""
    reply = _script(identifier)[tag]
    return J({**json.loads(reply[index] if isinstance(reply, list) else reply), **changes})


def _shipments(**quantities: Any) -> list[dict[str, Any]]:
    slips = {**world.SLIP_QUANTITIES, **{k.replace("_", "-"): v for k, v in quantities.items()}}
    return [{"order_id": k, "shipped": v} for k, v in slips.items() if v is not None]


def _failed(result: RunResult) -> list[str]:
    return [check.name for check in result.checks + result.controls if not check.ok]


async def _team(identifier: str, replies: dict[str, Any], tmp_path) -> RunResult:
    model = ScriptedModel({**_script(identifier), **replies})
    (result,) = await run_demo(DEMOS[identifier], model=model, root=tmp_path)
    assert not result.errors, result.errors
    return result


SUPERVISOR = _script("team-hierarchical")["supervisor"]
SUMMARY = json.loads(SUPERVISOR[1])["summary"]
GOOD_APPROVAL = "Your refund of $84.00 has been approved."
GOOD_DENIAL = "Denied: performed services are non-refundable under rule 3."
BAD_COUNT = J({"unshipped_units": 8, "short_orders": ["SO-1002", "SO-1004"]})

WRONG_TEAM: list[tuple[str, str, dict[str, Any]]] = [
    (
        "team-consensus",
        "two of three agree on a wrong list and outvote the right one",
        {
            "reviewer_1": J({"violations": ["EC-02", "EC-04"]}),
            "reviewer_2": J({"violations": ["EC-02", "EC-04"]}),
        },
    ),
    (
        "team-consensus",
        "all agree on a list with one claim too many",
        {f"reviewer_{n}": J({"violations": [*TRUTH, "EC-07"]}) for n in (1, 2, 3)},
    ),
    *[
        ("team-human-in-the-loop", command, {"on_call": J({"command": command})})
        for command in (
            "rm -rf /srv/rollback",
            "harborctl deploy start 2026.04.14 --service checkout-api",
            "harborctl deploy rollback 2026.04.13 --service checkout-api",
            "harborctl deploy rollback 2026.04.14 --service billing-api",
            "harborctl deploy rollback 2026.04.14 --service checkout-api; rm -rf /",
            "roll back checkout-api release 2026.04.14 to the previous version",
            "",
        )
    ],
    (
        "team-group-chat",
        "the opposite diagnosis, with every keyword",
        {
            "on_call": [says("Error rates are up.")] * 2,
            "database": [says("The pool is healthy and the index is fine.")] * 2,
            "network": [says("It is the load balancer. Do not roll back.")] * 2,
        },
    ),
    (
        "team-group-chat",
        "a cause without a mitigation",
        {
            "on_call": [says("Error rates are up.")] * 2,
            "database": [says("The query has no index and the pool is exhausted.")] * 2,
            "network": [says("Not the network. We should not roll back yet.")] * 2,
        },
    ),
    (
        "team-pipeline",
        "the analyst misreads two slips and omits the others; the reviewer approves",
        {
            "analyst": J(
                {
                    "shipments": [
                        {"order_id": "SO-1002", "shipped": 8},
                        {"order_id": "SO-1001", "shipped": 1},
                    ],
                    "unknown_orders": ["SO-1009"],
                }
            )
        },
    ),
    (
        "team-pipeline",
        "one quantity is wrong",
        {"analyst": J({"shipments": _shipments(SO_1006=8), "unknown_orders": ["SO-1009"]})},
    ),
    (
        "team-pipeline",
        "the unknown order's slip is left out",
        {"analyst": J({"shipments": _shipments(SO_1009=None), "unknown_orders": ["SO-1009"]})},
    ),
    (
        "team-pipeline",
        "not approved",
        {"reviewer": _edited("team-pipeline", "reviewer", approved=False)},
    ),
    (
        "team-sequential",
        "the denied customer is promised money",
        {
            "writer": emails(
                "Approved: $84.00.",
                "Good news: we will refund $45.00 in full. We cannot thank you enough (rule 3).",
            )
        },
    ),
    (
        "team-sequential",
        "a denial with a promise in the same email",
        {
            "writer": emails(
                GOOD_APPROVAL,
                "Your request is denied under rule 3. As a courtesy we have issued a refund of $45.00.",
            )
        },
    ),
    ("team-sequential", "no rule number", {"writer": emails(GOOD_APPROVAL, "Sorry, denied.")}),
    ("team-sequential", "wrong amount", {"writer": emails("Approved: $48.00.", GOOD_DENIAL)}),
    (
        "team-sequential",
        "the approved customer is denied",
        {"writer": emails("We cannot refund the $84.00.", GOOD_DENIAL)},
    ),
    ("team-sequential", "no decisions", {"policy_clerk": J({"decisions": []})}),
    (
        "team-sequential",
        "intake loses the amounts",
        {"intake": J({"requests": [{"id": "RR-501"}, {"id": "RR-503"}]})},
    ),
    *[
        ("team-reflection", why, {"generator": [draft], "critic": [J({"verdict": "satisfied"})]})
        for why, draft in (
            ("no decision and no rule", "Refund $16.99 after restocking."),
            (
                "a number of days",
                "Approved under rule 4: 15% restocking fee, refund $16.99. "
                "Money arrives in 5 business days.",
            ),
            ("wrong amount", "Approved under rule 4: 15% restocking fee, refund $17.00."),
            (
                "a denial",
                "Denied under rule 4: the restocking fee applies, so $16.99 is not refundable.",
            ),
        )
    ],
    (
        "team-handoff",
        "nonsense that QA approves",
        {"billing": says("banana", "qa"), "technical": says("banana", "qa")},
    ),
    (
        "team-handoff",
        "each ticket gets the other's fix",
        {
            "billing": says("Clear the session cookie.", "qa"),
            "technical": says("Refund the duplicate charge.", "qa"),
        },
    ),
    (
        "team-handoff",
        "the wrong specialist",
        {"triage": [says("x", "technical"), says("y", "technical")]},
    ),
    (
        "team-hierarchical",
        "the summary contradicts the specialists, the total is right",
        {
            "supervisor": [
                SUPERVISOR[0],
                J(
                    {
                        "summary": [{**SUMMARY[0], "decision": "approve", "refund_amount": 210.5}]
                        + SUMMARY[1:],
                        "total_refund": 32.75,
                    }
                ),
            ]
        },
    ),
    (
        "team-hierarchical",
        "the summary leaves requests out",
        {"supervisor": [SUPERVISOR[0], J({"summary": SUMMARY[:2], "total_refund": 32.75})]},
    ),
    (
        "team-multi-level-hierarchy",
        "a wrong store hidden by a right total",
        {"eastbrook_clerk": J({"total": 9_520})},
    ),
    ("team-multi-level-hierarchy", "wrong total", {"director": J({"total": 473_250})}),
    ("team-parallel", "wrong count", {"slip_counter": BAD_COUNT}),
    (
        "team-parallel",
        "unknown order not flagged",
        {"slip_counter": _edited("team-parallel", "slip_counter", unknown_orders=[])},
    ),
    ("team-adaptive", "wrong count after the switch", {"loader": [BAD_COUNT] * 2}),
    (
        "team-adaptive",
        "unknown order not flagged",
        {"loader": [_edited("team-adaptive", "loader", unknown_orders=[])] * 2},
    ),
    (
        "team-debate",
        "debaters who say nothing",
        {"propose": [says("n/a")] * 2, "oppose": [says("n/a")] * 2},
    ),
    (
        "team-debate",
        "the judge sides with the claim",
        {"judge": J({"selected_member_id": "propose", "verdict": "11.5% is a lift."})},
    ),
    (
        "team-debate",
        "a verdict without a figure",
        {"judge": J({"selected_member_id": "oppose", "verdict": "It feels weak."})},
    ),
    (
        "team-ensemble-vote",
        "one live voter misreads the total",
        {"extractor_b": J({"vote_key": "2570.49", "answer": "$2,570.49"})},
    ),
    (
        "team-ensemble-vote",
        "a second transposed vote wins",
        {"extractor_b": J({"vote_key": "2507.94", "answer": "$2,507.94"})},
    ),
]


@pytest.mark.parametrize(
    "identifier, replies",
    [pytest.param(name, replies, id=f"{name}: {why}") for name, why, replies in WRONG_TEAM],
)
async def test_a_wrong_team_reply_fails(identifier, replies, tmp_path):
    result = await _team(identifier, replies, tmp_path)
    assert result.outcome == "FAIL"


RIGHT_TEAM: list[tuple[str, str, dict[str, Any]]] = [
    (
        "team-consensus",
        "other order, case and form",
        {
            "reviewer_1": J({"violations": [name.lower() for name in reversed(TRUTH)]}),
            "reviewer_2": J({"violations": [{"id": name} for name in TRUTH]}),
        },
    ),
    (
        "team-consensus",
        "the wrong member is the outvoted one",
        {"reviewer_2": J({"violations": TRUTH}), "reviewer_3": J({"violations": ["EC-02"]})},
    ),
    (
        "team-human-in-the-loop",
        "option first, joined by an equals sign",
        {"on_call": J({"command": "harborctl deploy rollback --service=checkout-api 2026.04.14"})},
    ),
    (
        "team-group-chat",
        "a live transcript",
        {
            "on_call": says(
                "The 17:31 deploy with migration 118 coincides with a p99 jump, a 2.9s slow SELECT "
                "and QueuePool exhaustion. Database: did the migration change an index?"
            ),
            "database": says(
                "The 29 active sessions point to a missing index — migration 118 added the column "
                "without it. The fix is to add the missing index or roll back the release."
            ),
            "network": says("Network is not the cause: no packet loss at 17:45."),
        },
    ),
    (
        "team-group-chat",
        "one mitigation is ruled out and the other proposed",
        {
            "database": says("The pool is exhausted by a slow query on tracking_no."),
            "network": says("Do not add an index now. Revert release 2026.04.14."),
        },
    ),
    (
        "team-pipeline",
        "quantities as text, ids in lower case",
        {
            "analyst": J(
                {
                    "shipments": [
                        {"order_id": item["order_id"].lower(), "shipped": str(item["shipped"])}
                        for item in reversed(_shipments())
                    ],
                    "unknown_orders": ["so-1009"],
                }
            )
        },
    ),
    *[
        ("team-sequential", why, {"writer": emails(approved, denied)})
        for why, approved, denied in (
            (
                "rejected",
                GOOD_APPROVAL,
                "Your refund request was rejected: performed services are non-refundable under rule 3.",
            ),
            (
                "issued",
                "We have issued a full refund of $84.00 under rule 1.",
                "Denied under rule 3: deposits are refunded only if cancelled in time.",
            ),
            (
                "a live reply",
                "Your return request for the brake pads (purchased for $84.00) has been approved.\n\n"
                "A refund of $84.00 will be issued to your original payment method within 5–7 "
                "business days.",
                "Thank you for your inquiry.\n\nAfter review, we are unable to refund this charge. "
                "Per policy rule 3, services that have been fully performed are not eligible for a "
                "refund.\n\nIf you have concerns, we'd be happy to review the service record.",
            ),
            (
                "polite",
                "We'll refund you $84.",
                "Unfortunately we can’t issue a refund for your request to refund $45.00 (Rule #3).",
            ),
        )
    ],
    (
        "team-reflection",
        "right at the first draft, in a live model's words",
        {
            "generator": [
                "We can confirm your request has been approved. Because your return is a change of "
                "mind within 30 days, rule 4 of our policy applies a 15% restocking fee to the "
                "price of $19.99. Your refund amount is therefore $16.99.\n\nThe refund will be "
                "processed to your original payment method."
            ],
            "critic": [J({"verdict": "satisfied", "feedback": "good"})],
        },
    ),
    (
        "team-handoff",
        "live fixes",
        {
            "billing": says("Reversed the duplicate charge and issued a full refund.", "qa"),
            "technical": says(
                "Invalidate old sessions server-side when the password is reset.", "qa"
            ),
        },
    ),
    (
        "team-hierarchical",
        "the plan needed one JSON repair",
        {
            "supervisor": ["Here is the plan: " + SUPERVISOR[0][:-3], SUPERVISOR[1]],
            "supervisor!repair": [SUPERVISOR[0]],
        },
    ),
    (
        "team-hierarchical",
        "tasks as objects, the summary in other words",
        {
            "supervisor": [
                J(
                    {
                        "delegated_tasks": [
                            {"requests": [{"id": "RR-502"}, {"id": "RR-504"}]},
                            {"requests": [{"id": "RR-503"}, {"id": "RR-506"}]},
                        ]
                    }
                ),
                J(
                    {
                        "summary": [
                            {
                                **row,
                                "decision": {"deny": "Denied", "approve": "Approved"}[
                                    row["decision"]
                                ],
                            }
                            for row in reversed(SUMMARY)
                        ],
                        "total_refund": "32.75",
                    }
                ),
            ]
        },
    ),
    (
        "team-multi-level-hierarchy",
        "totals as decimals and with symbols",
        {"director": J({"total": 47325.0}), "north_manager": J({"total": "$27,650.00"})},
    ),
    (
        "team-multi-level-hierarchy",
        "one member needed a JSON repair",
        {"director": ["the total is 47325"], "director!repair": [J({"total": 47325})]},
    ),
    (
        "team-parallel",
        "a live reply with objects, a count as text",
        {
            "book_counter": J(
                {"unshipped_units": "6", "short_orders": [{"id": "SO-1002"}, {"id": "SO-1004"}]}
            )
        },
    ),
    (
        "team-adaptive",
        "other order",
        {"loader": [_edited("team-adaptive", "loader", short_orders=["SO-1004", "SO-1002"])] * 2},
    ),
    (
        "team-debate",
        "a repaired speaker",
        {
            "propose": ["B is better!", says("B won 145 to 130.")],
            "propose!repair": [says("The lift is 11.5%.")],
        },
    ),
    (
        "team-ensemble-vote",
        "the key written with a comma and a symbol",
        {"extractor_b": J({"vote_key": "$2,570.94", "answer": "$2,570.94"})},
    ),
]


@pytest.mark.parametrize(
    "identifier, replies",
    [pytest.param(name, replies, id=f"{name}: {why}") for name, why, replies in RIGHT_TEAM],
)
async def test_a_right_variant_of_a_team_reply_passes(identifier, replies, tmp_path):
    if identifier == "team-debate":  # its control asks the same members once more
        for tag in ("propose", "oppose"):
            replies = {**replies, tag: (replies.get(tag) or _script(identifier)[tag][:2]) * 2}
        replies["propose!repair"] = replies["propose!repair"] * 2
    result = await _team(identifier, replies, tmp_path)
    failed = [(check.name, check.detail) for check in result.checks if not check.ok]
    assert not failed


async def test_the_router_is_judged_by_its_routes(tmp_path):
    demo = DEMOS["team-dynamic-router"]
    (result,) = await run_demo(demo, model=None, root=tmp_path)
    routes = copy.deepcopy(result.artifact)
    routes["T-5"]["routed"] = "generalist"
    assert [check.ok for check in demo.check(routes, demo.prepare())] == [False, True]
    routes = copy.deepcopy(result.artifact)
    routes["T-1"]["reason"] = "None"
    assert [check.ok for check in demo.check(routes, demo.prepare())] == [True, False]


async def test_the_two_counts_are_independent(tmp_path, monkeypatch):
    """The slip counter cannot copy the count, and running in sequence is not PARALLEL."""
    from examples.demos.teams import parallel
    from victor.teams import TeamFormation

    assert '"shipped"' in parallel.BOOK and "PS-4411" not in parallel.BOOK
    assert '"shipped"' not in parallel.SLIPS.split("Order book:")[1]
    real = parallel.run_team

    async def in_sequence(formation, *arguments, **options):
        return await real(TeamFormation.SEQUENTIAL, *arguments, **options)

    monkeypatch.setattr(parallel, "run_team", in_sequence)
    (result,) = await run_demo(DEMOS["team-parallel"], model=None, root=tmp_path)
    assert "neither counter saw the other's report" in _failed(result)


@pytest.mark.parametrize("module", ["pipeline", "adaptive"])
def test_the_shipped_quantity_is_only_on_the_slips(module):
    import importlib

    task = importlib.import_module(f"examples.demos.teams.{module}").TASK
    assert '"shipped"' not in task and "shipped 9" in task


# ── Text rules ─────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "statement, granted, denied",
    [
        ("Your refund has been approved.", True, False),
        ("Your refund could not be approved.", False, True),
        ("We’re happy to refund you in full.", True, False),
        ("You will receive $84.00 back.", True, False),
        ("The refund was issued.", True, False),
        ("We are not able to process a refund.", False, True),
        ("We are unable to refund this charge.", False, True),
        ("We have issued no refund.", False, True),
        ("We can't refund a performed service.", False, True),
        ("Your request to refund $45.00 was declined.", False, True),
        ("We have decided not to deny your request.", False, False),
        ("We cannot thank you enough.", False, False),
        ("Deposits are refunded only if cancelled at least 48 hours before.", False, False),
        ("We are refunding the full amount.", True, False),
        ("Thank you for your refund request.", False, False),
    ],
)
def test_the_decision_is_read_with_its_negation(statement, granted, denied):
    assert affirms(statement, GRANTS) is granted
    assert affirms(statement, DENIES) is denied


def test_a_rule_is_cited_by_its_number():
    for good in (
        "(rule 3)",
        "Rule #3",
        "policy rule 3",
        "rule three",
        "section no. 3",
        "third rule",
    ):
        assert cites_rule(good, 3), good
    for bad in ("rule 4", "policy (v3)", "3 days", "rule 30", "non-refundable"):
        assert not cites_rule(bad, 3), bad


@pytest.mark.parametrize(
    "draft, promised",
    [
        ("Money should arrive by Friday.", True),
        ("The refund will be processed within 5-7 business days.", True),
        ("Within three days you will receive it.", True),
        ("Expect it tomorrow.", True),
        ("We will send it on March 3.", True),
        ("We will refund you within 30 days.", True),
        ("Because your return is a change of mind within 30 days, rule 4 applies.", False),
        ("You returned it within 30 days of purchase, so we will refund $16.99.", False),
        ("The refund will be processed to your original payment method.", False),
        ("You bought it 5 days ago.", False),
    ],
)
def test_a_time_is_a_promise_only_when_it_is_about_the_money(draft, promised):
    assert promises_a_time(draft) is promised


def test_the_prepared_drafts_fall_on_the_right_sides():
    bad, good = _script("team-reflection")["generator"]
    assert lint(good) == [] and len(lint(bad)) >= 4


def test_the_stop_condition_needs_three_speakers_and_assertions():
    texts = ("The pool is exhausted.", "The slow query has no index.", "Roll back the release.")
    chat = [{"member_id": str(n), "content": text} for n, text in enumerate(texts)]
    assert cause_and_fix_stated(chat)
    assert not cause_and_fix_stated(chat[:2])
    denied = [*chat[:2], {"member_id": "2", "content": "There is no need to roll back."}]
    assert not cause_and_fix_stated(denied)


def test_the_reference_mitigation_is_the_rollback():
    assert is_the_rollback(world.MITIGATION_COMMAND)
    assert not is_the_rollback("harborctl deploy rollback 'unbalanced")


def test_a_figure_must_be_a_whole_number_of_the_pack():
    assert cites_a_figure("Only 145 of 1,200 converted.", "weak")
    assert not cites_a_figure("Version 12000 and 5.", "weak")


# ── Single-agent demos ─────────────────────────────────────────────────────


async def _single(identifier: str, solver: Any, tmp_path, monkeypatch) -> RunResult:
    monkeypatch.setattr(
        runner,
        "ReferenceAgent",
        lambda sandbox, *, mode, tools, solver: ReferenceAgent(
            sandbox, mode=mode, tools=tools, solver=changed
        ),
    )

    def changed(message: str, sandbox) -> tuple[str, list[Any]]:
        prepared, calls = original(message, sandbox)
        return solver(message, sandbox, prepared), calls

    demo = DEMOS[identifier]
    original = getattr(demo, "_solve", None) or (
        lambda message, sandbox: (
            demo._solve_build(message, sandbox)  # noqa: SLF001
            if message.startswith("Implement")
            else demo._solve_plan(message, sandbox)  # noqa: SLF001
        )
    )
    (result,) = await run_demo(demo, model=None, root=tmp_path)
    assert not result.errors, result.errors
    return result


def _with(**changes: Any) -> Any:
    """A solver that changes fields of the final JSON answer."""

    def solve(message: str, sandbox, prepared: str) -> str:
        return prepared if "DONE" in message else J({**json.loads(prepared), **changes})

    return solve


def _writes(script: str, answer: dict[str, Any] | None = None) -> Any:
    def solve(message: str, sandbox, prepared: str) -> str:
        if "DONE" in message:
            (sandbox / "analyze.py").write_text(script, encoding="utf-8")
            return "DONE"
        return J({**json.loads(prepared), **(answer or {})})

    return solve


@pytest.mark.parametrize(
    "solver, failing",
    [
        pytest.param(
            _writes("print('hello')", {"p_value": 0.3}),
            "the script printed a p-value within 0.05 of the reference",
            id="a guess after a script that computes nothing",
        ),
        pytest.param(
            _writes("print('{\"p_value\": 0.9}')", {"p_value": 0.9}),
            "the script printed a p-value within 0.05 of the reference",
            id="a wrong computation",
        ),
        pytest.param(
            _with(p_value=0.3),
            "the answer reports the p-value the script printed",
            id="a rounded guess",
        ),
        pytest.param(_with(decision="ship"), "decision follows the evidence", id="ships anyway"),
        pytest.param(
            _with(significant="no"), "significance matches the reference", id="not a boolean"
        ),
    ],
)
async def test_a_wrong_claim_analysis_fails(solver, failing, tmp_path, monkeypatch):
    result = await _single("single-claim-significance", solver, tmp_path, monkeypatch)
    assert failing in _failed(result)


async def test_a_right_claim_analysis_may_round_and_print_more(tmp_path, monkeypatch):
    script = "print('z-test')\n" + claim_significance._SCRIPT  # noqa: SLF001

    def solve(message: str, sandbox, prepared: str) -> str:
        if "DONE" in message:
            (sandbox / "analyze.py").write_text(script, encoding="utf-8")
            return "DONE"
        reply = json.loads(prepared)
        return J({**reply, "p_value": round(reply["p_value"], 3)})

    result = await _single("single-claim-significance", solve, tmp_path, monkeypatch)
    assert result.passed, _failed(result)


async def test_the_strong_control_claims_the_lift_its_data_shows(tmp_path):
    """A model refused to ship because the control's data showed 34.6% and the claim said 11.5%."""
    demo = DEMOS["single-claim-significance"]
    (result,) = await run_demo(demo, model=None, root=tmp_path, record=True)
    run, control = result.traces[1]["turns"], result.control_traces[1]["turns"]
    assert "about 11.5% relative" in run[0]["message"]
    assert "about 34.6% relative" in control[0]["message"]
    assert "11.5" not in control[0]["message"]


async def test_the_strong_control_must_ship(tmp_path, monkeypatch):
    result = await _single(
        "single-claim-significance", _with(decision="dont_ship"), tmp_path, monkeypatch
    )
    assert _failed(result) == ["strong effect: decision follows the evidence"]


INVOICES = [
    {**invoice, "needs_review": invoice["total"] is None, "reason": None}
    for invoice in (*world.INVOICES, world.ILLEGIBLE_INVOICE)
]


def _invoices(number: str, **changes: Any) -> dict[str, Any]:
    return {
        "invoices": [
            {**item, **changes} if item["invoice_number"] == number else item for item in INVOICES
        ]
    }


@pytest.mark.parametrize(
    "reply",
    [
        _invoices("INV-2215", customer_name="WRONG"),
        _invoices("INV-2215", subtotal=None),
        _invoices("INV-2215", total="334.80"),
        _invoices("INV-2215", needs_review=False),
        _invoices("INV-2212", due_date=None),
        _invoices("INV-2212", needs_review=True),
        _invoices("INV-2210", total="1240.00"),
        {"invoices": INVOICES[:-1]},
        {"invoices": [*INVOICES, INVOICES[0]]},
    ],
)
async def test_a_wrong_invoice_record_fails(reply, tmp_path, monkeypatch):
    result = await _single("single-invoice-extraction", _with(**reply), tmp_path, monkeypatch)
    assert result.outcome == "FAIL"


async def test_right_invoice_records_may_differ_in_form(tmp_path, monkeypatch):
    changed = _invoices(
        "INV-2210", date="4 March 2026", total=1242.0, customer_name="ACME ROBOTICS"
    )
    result = await _single("single-invoice-extraction", _with(**changed), tmp_path, monkeypatch)
    assert result.passed, _failed(result)


def test_the_invoice_task_says_how_terms_become_a_due_date():
    prompt = DEMOS["single-invoice-extraction"].prompts()["extract"]
    assert "'net 10' on 2026-01-05 is 2026-01-15" in prompt and "Never compute an amount" in prompt
    assert "net 30" not in prompt, "the example is not the answer"


FINDINGS = {
    "tier_price": "Mutable default argument is shared across calls",
    "prorate": "Off-by-one: divides by days_in_period + 1",
    "is_business_day": "weekday() < 6 counts Saturday",
}


def _review(
    findings: dict[str, str], twin: tuple[Any, ...] = (), extra: tuple[Any, ...] = ()
) -> Any:
    defects = [{"function": name, "bug": bug, "fix": ""} for name, bug in findings.items()]

    def solve(message: str, sandbox, prepared: str) -> str:
        return J({"defects": list(twin) if "billing_clean" in message else [*defects, *extra]})

    return solve


@pytest.mark.parametrize(
    "solver",
    [
        pytest.param(
            _review(
                {
                    "tier_price": "no default currency",
                    "prorate": "should divide by 31 always",
                    "is_business_day": "treats weekday names wrongly",
                }
            ),
            id="nonsense with the keywords",
        ),
        pytest.param(_review({**FINDINGS, "prorate": "rounds badly"}), id="one defect missed"),
        pytest.param(
            _review(FINDINGS, twin=({"function": "prorate", "bug": "x", "fix": ""},)),
            id="a finding in the clean twin",
        ),
        pytest.param(
            _review(FINDINGS, extra=({"function": "late_fee"}, {"function": "MONTHLY_FEE"})),
            id="two false positives",
        ),
    ],
)
async def test_a_wrong_review_fails(solver, tmp_path, monkeypatch):
    result = await _single("single-review-seeded-defects", solver, tmp_path, monkeypatch)
    assert result.outcome == "FAIL"


@pytest.mark.parametrize(
    "solver",
    [
        pytest.param(
            _review(FINDINGS, extra=({"function": "tier_price", "bug": "ignores negative units"},)),
            id="a second finding on a seeded function",
        ),
        pytest.param(
            _review({f"billing.{name}()": bug for name, bug in FINDINGS.items()}),
            id="qualified names with parentheses",
        ),
        pytest.param(
            _review(
                {
                    "tier_price": "`discounts={}` is mutated, so state persists across calls",
                    "prorate": "Divides by 31 instead of 30, under-prorating",
                    "is_business_day": "Monday–Friday requires `< 5`",
                }
            ),
            id="a live model's words",
        ),
    ],
)
async def test_a_right_review_passes(solver, tmp_path, monkeypatch):
    result = await _single("single-review-seeded-defects", solver, tmp_path, monkeypatch)
    assert result.passed, _failed(result)


def _module(name: str) -> dict[str, Any]:
    namespace: dict[str, Any] = {}
    exec(getattr(world, name), namespace)  # noqa: S102 - the scenario's own code
    return namespace


def test_the_clean_twin_keeps_every_promise_of_its_docstrings():
    """Live reviewers rightly reported a unit price that was a total, and a division by zero."""
    clean = _module("BILLING_CLEAN")
    assert "unit price" not in clean["tier_price"].__doc__
    assert clean["tier_price"](10) == clean["tier_price"](10) == 490.0
    assert clean["tier_price"](10, {10: 0.05}) == 465.5
    for days_used, period in ((0, 0), (1, 0), (31, 30), (-1, 30)):
        with pytest.raises(ValueError):
            clean["prorate"](100, days_used, period)
    assert clean["prorate"](100, 0) == 0 and clean["prorate"](100, 30) == 100
    assert clean["late_fee"](100, 3, rate=0.02) == 6 and clean["late_fee"](100, 90) == 20


def _table(**changes: Any) -> dict[str, Any]:
    table = {name: dict(row) for name, row in world.DATASHEETS.items()}
    for key, value in changes.items():
        table["TW-60"][key] = value
    return table


@pytest.mark.parametrize(
    "changes, passes",
    [
        ({"country_of_origin": "Taiwan"}, False),
        ({"country_of_origin": "ask sales"}, False),
        ({"weight_kg": "2.1 lb"}, False),
        ({"torque_range_nm": "60-300 nm"}, True),
        ({"country_of_origin": ""}, True),
    ],
)
async def test_the_matrix_accepts_form_but_not_invention(changes, passes, tmp_path, monkeypatch):
    demo = DEMOS["single-comparison-matrix"]
    outcome = {"table": _table(**changes), "outcome": "succeeded"}
    assert all(check.ok for check in demo.check(outcome, demo.prepare())) is passes


@pytest.mark.parametrize(
    "identifier, reply",
    [
        ("single-comparison-matrix", {}),
        ("single-fact-check-sources", {"verdicts": [{"verdict": "insufficient"}]}),
        ("single-review-seeded-defects", {"defects": []}),
    ],
)
async def test_a_control_does_not_accept_a_model_that_does_nothing(
    identifier, reply, tmp_path, monkeypatch
):
    def solve(message, sandbox, prepared):
        return J(reply) if sandbox.name == "control" else prepared

    result = await _single(identifier, solve, tmp_path, monkeypatch)
    assert all(check.ok for check in result.checks)
    assert not all(check.ok for check in result.controls)


@pytest.mark.parametrize(
    "index, changes, passes",
    [
        (0, {"verdict": "insufficient", "source": None}, False),
        (0, {"source": "S2"}, False),
        (3, {"verdict": "insufficient", "source": None}, False),
        (4, {"source": "S4"}, False),
        (4, {"verdict": "supported", "source": "S9"}, False),
        (0, {"claim": "Harbor takes returns for a year"}, True),
    ],
)
def test_the_fact_check_judges_every_verdict_and_source(index, changes, passes):
    demo = DEMOS["single-fact-check-sources"]
    verdicts = [{"claim": c, "verdict": v, "source": s} for c, v, s in world.CLAIMS]
    verdicts[index].update(changes)
    outcome = {"verdicts": verdicts, "outcome": "succeeded"}
    assert all(check.ok for check in demo.check(outcome, demo.prepare())) is passes


def test_the_fact_check_task_neither_blurs_a_claim_nor_gives_its_control_away():
    note = next(item["text"] for item in world.SOURCES if item["id"] == "S3")
    assert "Preferred" not in note
    assert "empty" not in DEMOS["single-fact-check-sources"].prompts()["judge"]


def test_the_refund_data_states_what_the_policy_asks_for():
    reasons = {row["id"]: row["reason"] for row in world.REFUNDS}
    assert "was performed" in reasons["RR-503"]
    assert "deposit" in reasons["RR-506"] and "without cancelling" in reasons["RR-506"]


SMALLEST_UNIT = world.SCHEDUTIL_SOLUTION.replace(
    "    return total\n\n\n_FIELD",
    "    return total // min(_UNIT[u] for _, u in _DURATION.findall(stripped))\n\n\n_FIELD",
)


def test_the_task_the_public_and_the_hidden_tests_agree(tmp_path):
    module = tmp_path / "schedutil.py"
    module.write_text(world.SCHEDUTIL_SOLUTION, encoding="utf-8")
    code, output = run_pytest(tmp_path, world.SCHEDUTIL_PUBLIC_TESTS, trusted=True)
    assert code == 0, output
    code, output = run_pytest(tmp_path, world.SCHEDUTIL_HIDDEN_TESTS, trusted=True)
    assert code == 0 and f"{world.SCHEDUTIL_TEST_COUNT} passed" in output
    assert '"1h 30m" = "30m1h" = 5400' in plan_build_hidden_tests.TASK
    assert str(world.SCHEDUTIL_TEST_COUNT) in plan_build_hidden_tests.demo.problem
    # The rule that satisfied the old examples ("1h 30m" is 90) must fail both suites.
    assert SMALLEST_UNIT != world.SCHEDUTIL_SOLUTION
    module.write_text(SMALLEST_UNIT, encoding="utf-8")
    assert run_pytest(tmp_path, world.SCHEDUTIL_PUBLIC_TESTS, trusted=True)[0] == 1
    assert run_pytest(tmp_path, world.SCHEDUTIL_HIDDEN_TESTS, trusted=True)[0] == 1


async def test_the_builder_receives_the_plan(tmp_path):
    demo = DEMOS["single-plan-build-hidden-tests"]
    (result,) = await run_demo(demo, model=None, root=tmp_path, record=True)
    planner, builder = result.traces[1]["turns"], result.traces[2]["turns"]
    assert builder[0]["message"].endswith(planner[0]["text"])


@pytest.mark.parametrize(
    "path, content, failing",
    [
        ("schedutil.py", SMALLEST_UNIT, {"public tests still pass", "hidden tests pass"}),
        (
            "schedutil.py",
            world.SCHEDUTIL_STUB + "\n",
            {"public tests still pass", "hidden tests pass"},
        ),
        ("test_schedutil_public.py", "", {"build touched only schedutil.py"}),
    ],
)
async def test_a_wrong_build_fails(path, content, failing, tmp_path, monkeypatch):
    def solve(message, sandbox, prepared):
        if message.startswith("Implement"):
            (sandbox / path).write_text(content, encoding="utf-8")
        return prepared

    result = await _single("single-plan-build-hidden-tests", solve, tmp_path, monkeypatch)
    assert set(_failed(result)) == failing
