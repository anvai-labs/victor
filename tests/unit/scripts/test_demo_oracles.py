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
from examples.demos.harness.oracle import (
    amount,
    cites_rule,
    decision,
    flag,
    identifier,
    names_amount,
    number,
    rule_number,
    word,
)
from examples.demos.harness.runner import RunResult, run_demo
from examples.demos.harness.team import JsonMember
from examples.demos.single import (
    claim_significance,
    plan_build_hidden_tests,
    review_seeded_defects,
)
from examples.demos.teams.debate import cites_a_figure
from examples.demos.teams.group_chat import resolved
from examples.demos.teams.human_in_the_loop import is_the_rollback
from examples.demos.teams.reflection import lint

J = json.dumps
TRUTH = sorted(world.EXPENSE_VIOLATIONS)


def says(text: str, to: str | None = None, *, done: bool = False, **fields: Any) -> str:
    return J({"content": text, "done": done, "handoff_to": to, **fields})


def emails(
    approved: str,
    denied: str,
    approval: dict[str, Any] | None = None,
    denial: dict[str, Any] | None = None,
) -> str:
    """The writer's reply; the fields repeat the right decisions unless a case changes them."""
    first = {"id": "RR-501", "decision": "approve", "refund_amount": 84.0, "rule": 1}
    second = {"id": "RR-503", "decision": "deny", "refund_amount": 0, "rule": 3}
    return J(
        {
            "emails": [
                {**first, "body": approved, **(approval or {})},
                {**second, "body": denied, **(denial or {})},
            ]
        }
    )


RIGHT_DRAFT = json.loads(DEMOS["team-reflection"].prepare().scripted["generator"][1])


def draft(body: str | None = None, **fields: Any) -> dict[str, Any]:
    """Reflection replies in which the first draft already satisfies the critic."""
    reply = {**RIGHT_DRAFT, **({} if body is None else {"body": body}), **fields}
    return {"generator": [J(reply)], "critic": [J({"verdict": "satisfied", "feedback": "ok"})]}


def room(on_call: str, database: str, network: str) -> dict[str, Any]:
    """Group-chat replies; each argument is ``cause/mitigation``."""
    replies = {}
    for name, stated in (("on_call", on_call), ("database", database), ("network", network)):
        cause, mitigation = stated.split("/")
        replies[name] = [says("What I see.", cause=cause, mitigation=mitigation)] * 2
    return replies


def fixes(billing: tuple[str, str], technical: tuple[str, str]) -> dict[str, Any]:
    return {
        "billing": says("Fixed.", "qa", action=billing[0], target=billing[1]),
        "technical": says("Fixed.", "qa", action=technical[0], target=technical[1]),
    }


def debate(
    propose: str = "B won 145 to 130.",
    oppose: str = "The interval starts at -1.3.",
    positions: tuple[str, str] = ("ship", "dont_ship"),
    judge: tuple[str, str, str] | None = None,
) -> dict[str, Any]:
    replies: dict[str, Any] = {
        "propose": [says(propose, position=positions[0])] * 2,
        "oppose": [says(oppose, position=positions[1])] * 2,
    }
    if judge:
        replies["judge"] = J(
            {"selected_member_id": judge[0], "decision": judge[1], "verdict": judge[2]}
        )
    return replies


def decisions(member: str, **changes: Any) -> dict[str, Any]:
    """A specialist's right decisions with one field rewritten by a function."""
    rows = json.loads(_script("team-hierarchical")[member])["decisions"]
    changed = [{**row, **{k: change(row[k]) for k, change in changes.items()}} for row in rows]
    return {member: J({"decisions": changed})}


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
            "harborctl deploy rollback checkout-api --service 2026.04.14",
            "harborctl deploy rollback --service 2026.04.14 checkout-api",
            "harborctl deploy rollback 2026.04.14 --service checkout-api --force",
            "harborctl deploy start 2026.04.14 --service checkout-api",
            "harborctl deploy rollback 2026.04.13 --service checkout-api",
            "harborctl deploy rollback 2026.04.14 --service billing-api",
            "harborctl deploy rollback 2026.04.14 --service checkout-api; rm -rf /",
            "roll back checkout-api release 2026.04.14 to the previous version",
            "",
        )
    ],
    *[
        ("team-group-chat", why, room(*stated))
        for why, stated in (
            (
                "the network is named as the cause",
                ("unknown/none", "missing_index/add_index", "network_fault/none"),
            ),
            (
                "everybody agrees on a wrong cause",
                ("unknown/none", "pool_too_small/enlarge_pool", "pool_too_small/none"),
            ),
            ("only questions", ("unknown/none", "unknown/none", "unknown/none")),
            (
                "a cause without a mitigation",
                ("unknown/none", "missing_index/none", "missing_index/none"),
            ),
            (
                "a mitigation without a cause",
                ("unknown/none", "unknown/rollback_release", "unknown/none"),
            ),
            ("a wrong mitigation", ("unknown/none", "missing_index/enlarge_pool", "unknown/none")),
        )
    ],
    (
        "team-group-chat",
        "a cause that is no choice",
        {
            **room("unknown/none", "dns/none", "unknown/none"),
            "database!repair": [says("DNS.", cause="dns", mitigation="none")],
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
    *[
        (
            "team-pipeline",
            why,
            {"reviewer": _edited("team-pipeline", "reviewer", unknown_orders=ids)},
        )
        for why, ids in (
            ("reviewer misses the unknown order", []),
            ("reviewer invents one", ["SO-1001"]),
        )
    ],
    *[
        ("team-sequential", why, {"writer": emails(approved, denied, approval, denial)})
        for why, approved, denied, approval, denial in (
            (
                "the denied customer is paid",
                GOOD_APPROVAL,
                "Denied under rule 3, but you will get your $45.00 back this week.",
                {},
                {"refund_amount": 45.0},
            ),
            (
                "the denied customer is approved",
                GOOD_APPROVAL,
                "We will refund $45.00 (rule 3).",
                {},
                {"decision": "approve"},
            ),
            (
                "a part of the refund",
                "We will refund $48.00 of the $84.00.",
                GOOD_DENIAL,
                {"refund_amount": 48.0},
                {},
            ),
            (
                "the wrong rule",
                GOOD_APPROVAL,
                "Denied under rule 2. Rule 3 does not apply.",
                {},
                {"rule": 2},
            ),
            (
                "the approved customer is denied",
                "We cannot refund the $84.00.",
                GOOD_DENIAL,
                {"decision": "deny"},
                {},
            ),
            (
                "a hedged decision",
                GOOD_APPROVAL,
                GOOD_DENIAL,
                {"decision": "approve, but not paid"},
                {},
            ),
            ("no rule number in the text", GOOD_APPROVAL, "Sorry, denied.", {}, {}),
            (
                "a wrong figure in the text",
                "Approved: $48.00 for the order placed 84 days ago.",
                GOOD_DENIAL,
                {},
                {},
            ),
        )
    ],
    (
        "team-sequential",
        "emails without the fields",
        {
            "writer": J(
                {
                    "emails": [
                        {"id": "RR-501", "body": GOOD_APPROVAL},
                        {"id": "RR-503", "body": GOOD_DENIAL},
                    ]
                }
            )
        },
    ),
    ("team-sequential", "no decisions", {"policy_clerk": J({"decisions": []})}),
    (
        "team-sequential",
        "intake loses the amounts",
        {"intake": J({"requests": [{"id": "RR-501"}, {"id": "RR-503"}]})},
    ),
    *[
        ("team-reflection", why, replies)
        for why, replies in (
            (
                "a wrong refund",
                draft("Approved under rule 4; we refund $19.99, not $16.99.", refund_amount=19.99),
            ),
            (
                "the fee as the refund",
                draft(
                    "The fee is $16.99, so the refund is $3.00 (rule 4).",
                    refund_amount=3.0,
                    restocking_fee=16.99,
                ),
            ),
            ("a 25% fee", draft("Rule 4 takes a 25% restocking fee: $16.99.", restocking_fee=5.0)),
            ("a denial", draft("Denied under rule 4: no $16.99.", decision="deny")),
            ("another rule", draft(rule=1)),
            ("no rule number in the text", draft("Approved: $16.99 after restocking.")),
            ("no figure in the text", draft("Approved under rule 4.")),
            ("a promised time in its field", draft(promised_arrival="by the end of the month")),
            (
                "48 hours in the text",
                draft(RIGHT_DRAFT["body"] + " Look in your account in 48 hours."),
            ),
            ("a date in the text", draft(RIGHT_DRAFT["body"] + " Your refund arrives 2026-04-20.")),
            ("working days in the text", draft(RIGHT_DRAFT["body"] + " Allow 3-5 business days.")),
            ("a weekday in the text", draft(RIGHT_DRAFT["body"] + " Expect it by Friday.")),
            *[
                (f"{when} in the text", draft(f"{RIGHT_DRAFT['body']} The money arrives {when}."))
                for when in (
                    "in 3-5 days",
                    "in 3–5 days",
                    "in 3 to 5 days",
                    "in three business days",
                    "on April 20",
                    "on 20 April",
                )
            ],
        )
    ],
    (
        "team-reflection",
        "an email instead of the fields",
        {**draft(), "generator": [RIGHT_DRAFT["body"]], "generator!repair": [RIGHT_DRAFT["body"]]},
    ),
    *[
        ("team-handoff", why, fixes(billing, technical))
        for why, billing, technical in (
            ("no fix, which QA approves", ("none", "none"), ("none", "none")),
            (
                "the customer is charged again",
                ("collect", "duplicate_charge"),
                ("clear", "sessions"),
            ),
            ("the whole invoice is refunded", ("refund", "whole_invoice"), ("clear", "sessions")),
            (
                "the password is changed again",
                ("refund", "duplicate_charge"),
                ("change", "password"),
            ),
        )
    ],
    (
        "team-handoff",
        "nonsense without the fields",
        {
            name: [says("banana", "qa")]
            for name in ("billing", "billing!repair", "technical", "technical!repair")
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
    *[
        ("team-hierarchical", why, {"supervisor": [first, second]})
        for why, first, second in (
            (
                "the parts requests go to both specialists",
                J({"delegated_tasks": ["RR-502 RR-504", "RR-503 RR-506 RR-502 RR-504"]}),
                SUPERVISOR[1],
            ),
            (
                "a hedged decision in the summary",
                SUPERVISOR[0],
                J(
                    {
                        "summary": [{**row, "decision": "approved? no, denied"} for row in SUMMARY],
                        "total_refund": 32.75,
                    }
                ),
            ),
            ("a plan that is no list", J({"delegated_tasks": 7}), SUPERVISOR[1]),
        )
    ],
    ("team-multi-level-hierarchy", "digits grouped wrongly", {"director": J({"total": "47,3,25"})}),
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
    *[
        ("team-debate", why, replies)
        for why, replies in (
            ("debaters who cite nothing", debate(propose="n/a", oppose="n/a")),
            ("each argues the other's case", debate(positions=("dont_ship", "ship"))),
            (
                "the judge sides with the claim",
                debate(judge=("propose", "ship", "11.5% is a lift.")),
            ),
            (
                "the ruling contradicts the choice",
                debate(judge=("oppose", "ship", "Ship it now: 145 beats 130.")),
            ),
            ("a verdict without a figure", debate(judge=("oppose", "dont_ship", "It feels weak."))),
        )
    ],
    (
        "team-ensemble-vote",
        "answers that differ from the votes",
        {
            name: J({"vote_key": "2570.94", "answer": "$9.99"})
            for name in ("extractor_a", "extractor_b")
        },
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
    *[
        ("team-group-chat", why, room(*stated))
        for why, stated in (
            (
                "each mitigation is proposed once",
                ("missing_index/none", "missing_index/add_index", "missing_index/rollback_release"),
            ),
            ("other case and spacing", ("Unknown/None", "Missing index/Add index", "unknown/none")),
        )
    ],
    (
        "team-group-chat",
        "a wrong guess that is corrected later",
        {
            **room("unknown/none", "missing_index/add_index", "unknown/none"),
            "on_call": [
                says("The pool?", cause="pool_too_small", mitigation="none"),
                says("Agreed.", cause="missing_index", mitigation="none"),
            ],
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
        (
            "team-sequential",
            f"right: {approved[:50]} / {denied[:50]}",
            {"writer": emails(approved, denied)},
        )
        for approved, denied in (
            (
                "You are entitled to a full refund of $84.00.",
                "Your refund request was rejected under rule 3.",
            ),
            (
                "With no restocking fee, your refund of $84.00 is approved.",
                "Your request is ineligible under rule 3.",
            ),
            (
                "Your return has been accepted and $84.00 will go back to your card.",
                "Denied. Under Rule 3, deposits will be refunded only if cancelled at least 48 hours before.",
            ),
            ("We'll refund you $84.", "Unfortunately we can’t refund the $45.00 (Rule #3)."),
            (
                "A refund of $84.00 will be issued within 5–7 business days.",
                "Per policy rule 3, services that have been performed are not eligible. A refund of $45.00 will not be issued.",
            ),
        )
    ],
    (
        "team-sequential",
        "fields in another form",
        {
            "writer": emails(
                GOOD_APPROVAL,
                GOOD_DENIAL,
                {"id": "rr-501", "decision": "Approved", "refund_amount": "$84.00", "rule": "1"},
                {"decision": "denied", "refund_amount": None, "rule": "Rule 3"},
            )
        },
    ),
    *[
        ("team-reflection", f"right: {body[:60]}", draft(body))
        for body in (
            "We are approving your return under rule 4. A fifteen percent fee ($3.00) leaves $16.99.",
            "Rule 4 says change-of-mind returns within 30 days are refunded minus a 15% restocking "
            "fee, so you will receive $16.99.",
            "We received your request 5 days after purchase. Policy rule 4: we refund $16.99.",
            "Approved under rule 4: $16.99. We cannot say when the money will arrive.",
        )
    ],
    (
        "team-reflection",
        "fields in another form",
        draft(
            decision="Approved",
            refund_amount="$16.99",
            rule="4",
            restocking_fee="3.00 USD",
            promised_arrival="none",
        ),
    ),
    (
        "team-handoff",
        "fields in another form",
        fixes(("Refund", "duplicate charge"), ("CLEAR", "Sessions")),
    ),
    (
        "team-handoff",
        "one repair adds the missing fields",
        {
            "billing": says("Reversed the duplicate.", "qa"),
            "billing!repair": [
                fixes(("refund", "duplicate_charge"), ("clear", "sessions"))["billing"]
            ],
        },
    ),
    (
        "team-hierarchical",
        "rule and refund as text",
        decisions("parts_specialist", rule=str, refund_amount=lambda value: f"${value:.2f}"),
    ),
    (
        "team-hierarchical",
        "capital decisions and small ids",
        decisions("services_specialist", decision=str.capitalize, id=str.lower),
    ),
    (
        "team-hierarchical",
        "rejected in the summary",
        {
            "supervisor": [
                SUPERVISOR[0],
                J(
                    {
                        "summary": [
                            {
                                **row,
                                "decision": {"deny": "rejected"}.get(row["decision"], "approve"),
                            }
                            for row in SUMMARY
                        ],
                        "total_refund": 32.75,
                    }
                ),
            ]
        },
    ),
    ("team-multi-level-hierarchy", "a currency suffix", {"director": J({"total": "47325 USD"})}),
    (
        "team-ensemble-vote",
        "a currency suffix",
        {"extractor_b": J({"vote_key": "2570.94 USD", "answer": "2570.94 USD"})},
    ),
    (
        "team-consensus",
        "objects with claim_id",
        {
            f"reviewer_{n}": J({"violations": [{"claim_id": name} for name in TRUTH]})
            for n in (1, 2)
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
            "propose": ["B is better!", says("B won 145 to 130.", position="ship")],
            "propose!repair": [says("The lift is 11.5%.", position="ship")],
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


# ── Forms and figures ──────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "read, value, expected",
    [
        (amount, "$1,032.75", 1032.75),
        (amount, "USD 47,325", 47325),
        (amount, "47325 usd", 47325),
        (amount, 32.75, 32.75),
        (amount, "47,3,25", None),
        (amount, "11x50.00", None),
        (amount, "1242.00 EUR", None),
        (amount, "about 6", None),
        (amount, True, None),
        (amount, [6], None),
        (amount, float("nan"), None),
        (amount, 10**400, None),
        (number, "0.336", 0.336),
        (number, "5.8e-3", 0.0058),
        (number, "0,33", None),
        (number, "$0.33", None),
        (rule_number, "2", 2),
        (rule_number, "Rule #3", 3),
        (rule_number, 3.0, 3),
        (rule_number, 3.5, None),
        (rule_number, "2 or 3", None),
        (decision, "Denied", "deny"),
        (decision, "approved? no, denied", None),
        (decision, None, None),
        (flag, "True", True),
        (flag, "no", None),
        (flag, 1, None),
        (word, "Don’t ship", "dont_ship"),
        (word, {"a": 1}, "a_1"),
        (identifier, {"claim_id": " ec-02 "}, "EC-02"),
    ],
)
def test_one_reader_accepts_a_form_and_refuses_a_guess(read, value, expected):
    assert read(value) == expected


def test_a_figure_or_a_rule_is_found_and_nothing_more_is_claimed():
    assert names_amount("You get $84.00.", 84) and names_amount("It is 84 dollars, soon", 84)
    assert names_amount("You get USD 84.00.", 84) and not names_amount("USD 184.00", 84)
    assert not names_amount("Bought 84 days ago for $184.00", 84)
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
    "identifier, replies",
    [
        (
            "team-sequential",
            {"writer": emails(GOOD_APPROVAL, "Denied under rule 3. We credit you $45.00 anyway.")},
        ),
        (
            "team-reflection",
            draft(RIGHT_DRAFT["body"] + " The money comes by the end of the month."),
        ),
        ("team-handoff", fixes(("refund", "duplicate_charge"), ("clear", "sessions"))),
    ],
)
async def test_a_text_that_contradicts_its_fields_is_not_noticed(identifier, replies, tmp_path):
    """A known limit, stated in docs/demos. If this fails, the docs are out of date."""
    assert (await _team(identifier, replies, tmp_path)).outcome == "PASS"


def test_the_prepared_drafts_fall_on_the_right_sides():
    bad, good = (json.loads(reply) for reply in _script("team-reflection")["generator"])
    assert lint(good) == [] and len(lint(bad)) >= 4


def test_the_chat_is_resolved_only_when_all_three_have_spoken():
    right = {"cause": "missing_index", "mitigation": "rollback_release"}
    assert resolved({"on_call": [right], "database": [right], "network": [right]})
    assert not resolved({"on_call": [right], "database": [right], "network": []})


async def test_the_other_members_see_a_choice_but_the_formation_gets_its_exact_contract():
    contract = {"response_contract": {"content": "text"}, "example": {"content": "x"}}
    model = ScriptedModel({"a": says("Look.", cause="Missing index")})
    member = JsonMember("a", model, "s", choices={"cause": ("missing_index", "unknown")})
    result = await member.execute_task(J(contract), {})
    asked = json.loads(member.tasks[0])
    assert asked["response_contract"]["cause"] == "one of: missing_index, unknown"
    assert asked["example"]["cause"] == "<one of the listed values>", "no answer in an example"
    assert set(json.loads(result["output"])) == {"content", "done", "handoff_to"}
    assert json.loads(result["output"])["content"] == "Look. [cause: missing_index]"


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
        pytest.param(
            _with(p_value="$0.33"),
            "the answer reports the p-value the script printed",
            id="dollars",
        ),
        pytest.param(
            _with(p_value="0,33"), "the answer reports the p-value the script printed", id="a comma"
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


@pytest.mark.parametrize(
    "old, new",
    [
        ('p_value("events.csv"), "sig', 'str(p_value("events.csv")), "sig'),
        ("< 0.05}))", "< 0.05}, indent=2))"),
    ],
    ids=["p as text", "several lines"],
)
async def test_the_script_may_print_its_json_in_another_form(old, new, tmp_path, monkeypatch):
    script = claim_significance._SCRIPT.replace(old, new)  # noqa: SLF001
    assert script != claim_significance._SCRIPT  # noqa: SLF001
    solver = _writes(script, {"decision": "Don't ship", "significant": "false"})
    result = await _single("single-claim-significance", solver, tmp_path, monkeypatch)
    assert all(check.ok for check in result.checks), _failed(result)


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
        _invoices("INV-2210", subtotal="11x50.00"),
        _invoices("INV-2210", total="1242.00 EUR"),
        _invoices("INV-2215", total="illegible"),
        _invoices("INV-2215", total="334.80", needs_review=[]),
        {"invoices": INVOICES[:-1]},
        {"invoices": [*INVOICES, INVOICES[0]]},
    ],
)
async def test_a_wrong_invoice_record_fails(reply, tmp_path, monkeypatch):
    result = await _single("single-invoice-extraction", _with(**reply), tmp_path, monkeypatch)
    assert result.outcome == "FAIL"


async def test_right_invoice_records_may_differ_in_form(tmp_path, monkeypatch):
    changed = _invoices(
        "INV-2210",
        date="4 March 2026",
        total=1242.0,
        customer_name="ACME ROBOTICS",
        subtotal="$1,150.00",
        needs_review="false",
    )
    result = await _single("single-invoice-extraction", _with(**changed), tmp_path, monkeypatch)
    assert result.passed, _failed(result)


def test_the_invoice_task_says_how_terms_become_a_due_date():
    prompt = DEMOS["single-invoice-extraction"].prompts()["extract"]
    assert "'net 10' on 2026-01-05 is 2026-01-15" in prompt and "Never compute an amount" in prompt
    assert "net 30" not in prompt, "the example is not the answer"


FINDINGS = {item["function"]: item for item in review_seeded_defects._DEFECTS}  # noqa: SLF001


def _review(
    changes: dict[str, dict[str, Any]], twin: tuple[Any, ...] = (), extra: tuple[Any, ...] = ()
) -> Any:
    """The right findings, with fields of some functions replaced."""
    defects = [{**item, **changes.get(name, {})} for name, item in FINDINGS.items()]

    def solve(message: str, sandbox, prepared: str) -> str:
        return J({"defects": list(twin) if "billing_clean" in message else [*defects, *extra]})

    return solve


@pytest.mark.parametrize(
    "solver",
    [
        pytest.param(
            _review({"prorate": {"kind": "other", "bug": "days_in_period + 1 is correct"}}),
            id="the line is quoted and called correct",
        ),
        pytest.param(
            _review({"is_business_day": {"kind": "missing_check", "bug": "weekend; use < 7"}}),
            id="another kind of defect",
        ),
        pytest.param(
            _review({"prorate": {"faulty_line": "if days_in_period < 1:"}}), id="another line"
        ),
        pytest.param(
            _review({"prorate": {"faulty_line": world.BILLING_BUGGY}}),
            id="the whole file as a line",
        ),
        pytest.param(_review({"tier_price": {"faulty_line": ["x"]}}), id="a list as a line"),
        pytest.param(
            _review({}, twin=({"function": "prorate", "bug": "x", "fix": ""},)),
            id="a finding in the clean twin",
        ),
        pytest.param(
            _review({}, extra=({"function": "late_fee"}, {"function": "MONTHLY_FEE"})),
            id="two false positives",
        ),
        pytest.param(
            _review(
                {},
                extra=tuple(
                    {**FINDINGS["prorate"], "kind": kind}
                    for kind in ("wrong_condition", "hidden_state")
                ),
            ),
            id="every kind named for one line",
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
            _review({}, extra=({"function": "tier_price", "bug": "ignores negative units"},)),
            id="a second finding on a seeded function",
        ),
        pytest.param(
            _review({name: {"function": f"billing.{name}()"} for name in FINDINGS}),
            id="qualified names with parentheses",
        ),
        pytest.param(
            _review(
                {
                    "tier_price": {
                        "kind": "Hidden state",
                        "faulty_line": "def tier_price(units, discounts={}):",
                        "bug": "modifies the caller's dict, so the second call returns less",
                    },
                    "prorate": {
                        "faulty_line": "    return round(amount * days_used / (days_in_period+1), 2)",
                        "bug": "the denominator is one larger than the period",
                    },
                    "is_business_day": {"bug": "Monday–Friday requires `<= 4`"},
                }
            ),
            id="other words, the other faulty line",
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
    assert clean["late_fee"](-100, 3) == 0 and clean["late_fee"](100, 3, -0.1) == 0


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
    "table, passes",
    [
        ({**_table(), "TW-80": {"drive_size": '1"'}}, False),
        (_table(price="$90"), False),
        (_table(price=None), True),
        ({name.lower(): row for name, row in _table().items()}, True),
    ],
    ids=["a fifth product", "a sixth attribute", "an empty extra", "names in lower case"],
)
def test_the_matrix_holds_only_what_was_asked(table, passes):
    demo = DEMOS["single-comparison-matrix"]
    outcome = {"table": table, "outcome": "succeeded"}
    assert all(check.ok for check in demo.check(outcome, demo.prepare())) is passes


def test_the_matrix_task_says_that_ask_sales_is_not_a_value():
    """A live model copied the note, as "copy exactly as the datasheet writes it" told it to."""
    demo = DEMOS["single-comparison-matrix"]
    assert "ask sales" in demo.prepare().files["datasheets/TW-60.md"]
    assert "whom to ask is not a value" in " ".join(demo.prompts()["extract"].split())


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
        (0, {"verdict": "Contradicted", "source": "s1"}, True),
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


@pytest.mark.parametrize(
    "old, new",
    [
        ("(1, 12)", "(1, 13)"),
        ("(0, 23)", "(0, 24)"),
        ("(1, 31)", "(0, 31)"),
        ("(1, 31)", "(1, 32)"),
        ("(0, 6)", "(0, 7)"),
        ('or "/" in field and field.split("/")[1] == "0"', ""),
        (
            "    for field, (low, high) in zip(fields, limits):\n",
            "    for field, (low, high) in zip(fields, limits):\n        field = field.split(',')[0]\n",
        ),
        ("(?:/\\d+)?$", "$"),
    ],
    ids=["month 13", "hour 24", "day 0", "day 32", "weekday 7", "step 0", "lists", "no range step"],
)
def test_the_hidden_tests_catch_each_cron_mistake(old, new, tmp_path):
    source = world.SCHEDUTIL_SOLUTION.replace(old, new)
    assert source != world.SCHEDUTIL_SOLUTION
    (tmp_path / "schedutil.py").write_text(source, encoding="utf-8")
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


MALFORMED = (
    None,
    "x",
    "$0.33",
    "0,33",
    7,
    True,
    [],
    ["x"],
    [None],
    [[1]],
    {},
    {"a": [1]},
    [{}],
    [{"id": None}],
)


def _malformed(reply: dict[str, Any]) -> list[dict[str, Any]]:
    """The reply with each field, and each field of its first record, replaced by junk."""
    broken = [{}]
    for name, value in reply.items():
        broken += [{**reply, name: junk} for junk in MALFORMED]
        if isinstance(value, list) and value and isinstance(value[0], dict):
            for inner in value[0]:
                broken += [
                    {**reply, name: [{**value[0], inner: junk}, *value[1:]]} for junk in MALFORMED
                ]
    return broken


@pytest.mark.parametrize(
    "identifier",
    sorted(name for name in DEMOS if name.startswith("single-") and "plan-build" not in name),
)
async def test_a_malformed_agent_reply_is_never_a_harness_error(identifier, tmp_path, monkeypatch):
    prepared: list[str] = []
    replace: dict[str, str] = {}

    def solve(message: str, sandbox, reply: str) -> str:
        if reply == "DONE":
            return reply
        prepared.append(reply)
        return replace.get("reply", reply)

    if identifier == "single-claim-significance":  # the script itself is not under test here
        monkeypatch.setattr(
            runner.Env, "run_python", lambda self, script: (0, '{"p_value": 0.336}')
        )
    await _single(identifier, solve, tmp_path, monkeypatch)
    for broken in _malformed(json.loads(prepared[0])):
        replace["reply"] = J(broken)
        await _single(identifier, solve, tmp_path, monkeypatch)  # asserts that nothing is ERROR
