"""HIERARCHICAL: a supervisor delegates by kind, specialists decide, the supervisor synthesizes."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from ..harness.model import parse_json
from ..harness.oracle import amount, entries, identifiers, refund_problems, rows
from ..harness.runner import Check, DemoBase, Env, Inputs
from ..harness.team import FunctionMember, JsonMember, run_team
from ..harness.world import REFUND_POLICY, REFUND_TRUTH, REFUNDS
from victor.teams import AgentMessage, MessageType, TeamFormation

SUPERVISOR = (
    "You are the refund desk supervisor. Planning: split the refund requests between your two "
    "specialists by kind. Return only JSON with exactly two delegated_tasks in this order: the "
    "first for parts_specialist (the parts requests), the second for services_specialist (the "
    "service requests); each task lists its request ids with amount, days and reason. Synthesis: "
    'when you receive specialist results, return only JSON: {"summary": [{"id": "...", "decision": '
    '"approve" or "deny", "refund_amount": number}], "total_refund": number}.'
)
SPECIALIST = (
    "You are a refunds specialist. Decide each request you are given using this policy:\n"
    + REFUND_POLICY
    + '\nReturn only JSON: {"decisions": [{"id": "...", "decision": "approve" or "deny", '
    '"refund_amount": number, "rule": <rule number>}]}.'
)
REQUEST_IDS = ["RR-502", "RR-504", "RR-503", "RR-506"]  # two parts, then two services
TASK = "Decide these refund requests:\n" + json.dumps(
    [row for identifier in REQUEST_IDS for row in REFUNDS if row["id"] == identifier]
)


def _plan_metadata(reply: dict[str, Any]) -> dict[str, Any]:
    """Turn the supervisor's JSON plan into the task messages the formation hands specialists."""
    if "delegated_tasks" not in reply:
        return {}
    tasks = [
        AgentMessage(sender_id="supervisor", message_type=MessageType.TASK, content=str(content))
        for content in entries(reply["delegated_tasks"])
    ]
    return {"delegated_tasks": tasks}


def _truth_decisions(ids: list[str]) -> list[dict[str, Any]]:
    return [
        {
            "id": identifier,
            "decision": REFUND_TRUTH[identifier][0],
            "refund_amount": REFUND_TRUTH[identifier][1],
            "rule": REFUND_TRUTH[identifier][2],
        }
        for identifier in ids
    ]


class HierarchicalRefundDesk(DemoBase):
    id = "team-hierarchical"
    title = "Hierarchical refund desk: supervisor, two specialists, synthesis"
    domain = "business operations"
    capability = "HIERARCHICAL formation (plan → delegated specialists → synthesis)"
    problem = (
        "A supervisor splits four refund requests between a parts specialist and a services "
        "specialist, then synthesizes their decisions into one summary with a total."
    )
    shows = ["delegation through metadata", "specialists run in parallel", "supervisor synthesis"]

    def prompts(self) -> dict[str, str]:
        return {"supervisor": SUPERVISOR, "specialist": SPECIALIST, "task": TASK}

    def prepare(self) -> Inputs:
        return Inputs(
            scripted={
                "supervisor": [
                    json.dumps(
                        {
                            "delegated_tasks": [
                                "Decide parts refunds RR-502 ($210.50, 120 days, arrived damaged) and "
                                "RR-504 ($32.75, 55 days, defective).",
                                "Decide services refunds RR-503 ($45.00, 10 days, performed) and "
                                "RR-506 ($150.00 deposit, 75 days, missed appointment).",
                            ]
                        }
                    ),
                    json.dumps({"summary": _truth_decisions(REQUEST_IDS), "total_refund": 32.75}),
                ],
                "parts_specialist": json.dumps(
                    {"decisions": _truth_decisions(["RR-502", "RR-504"])}
                ),
                "services_specialist": json.dumps(
                    {"decisions": _truth_decisions(["RR-503", "RR-506"])}
                ),
            }
        )

    async def run(self, inputs: Inputs, sandbox: Path, env: Env) -> dict[str, Any]:
        members = [
            JsonMember("supervisor", env.model, SUPERVISOR, role="supervisor", lift=_plan_metadata),
            JsonMember("parts_specialist", env.model, SPECIALIST, think=True),
            JsonMember("services_specialist", env.model, SPECIALIST, think=True),
        ]
        result = await run_team(TeamFormation.HIERARCHICAL, members, TASK)
        supervisor = result["member_results"]["supervisor"]  # replaced by the synthesis
        # The first accepted reply. The first raw reply may be one that needed a repair.
        plan = parse_json(members[0].accepted[0]) if members[0].accepted else {}
        specialists = {
            key: rows(parse_json(value.output).get("decisions"), f"decisions of {key}")
            for key, value in result["member_results"].items()
            if key != "supervisor"
        }
        return {
            "success": result["success"],
            "delegated": entries(plan.get("delegated_tasks")),
            "synthesis": parse_json(supervisor.output),
            "decisions": specialists,
        }

    def check(self, outcome: dict[str, Any], inputs: Inputs) -> list[Check]:
        delegated = [
            (task.content if hasattr(task, "content") else str(task)).upper()
            for task in outcome["delegated"]
        ]
        decided = [item for decisions in outcome["decisions"].values() for item in decisions]
        problems = refund_problems(decided, REQUEST_IDS)
        summary = rows(outcome["synthesis"].get("summary"), "summary")
        contradictions = refund_problems(summary, REQUEST_IDS, rule=False)
        return [
            Check("team succeeded", outcome["success"] is True),
            Check(
                "supervisor delegated two tasks: parts first, services second",
                len(delegated) == 2
                and all(f"RR-50{number}" in delegated[0] for number in (2, 4))
                and all(f"RR-50{number}" in delegated[1] for number in (3, 6))
                and not any(f"RR-50{number}" in delegated[0] for number in (3, 6))
                and not any(f"RR-50{number}" in delegated[1] for number in (2, 4)),
                " | ".join(delegated)[:160],
            ),
            Check(
                "each request decided exactly once across the specialists",
                identifiers(decided) == sorted(REQUEST_IDS),
                str(identifiers(decided)),
            ),
            Check("specialist decisions match the policy", not problems, "; ".join(problems)),
            Check(
                "supervisor synthesized a $32.75 total",
                amount(outcome["synthesis"].get("total_refund")) == 32.75,
                json.dumps(outcome["synthesis"])[:120],
            ),
            Check(
                "the summary repeats the specialists' four decisions",
                not contradictions,
                "; ".join(contradictions),
            ),
        ]

    async def controls(self, inputs: Inputs, sandbox: Path, env: Env) -> list[Check]:
        members = [
            FunctionMember("supervisor", lambda task, context: "Please handle all four requests."),
            FunctionMember(
                "parts_specialist",
                lambda task, context: json.dumps({"decisions": _truth_decisions(REQUEST_IDS)}),
            ),
            FunctionMember(
                "services_specialist",
                lambda task, context: json.dumps({"decisions": _truth_decisions(REQUEST_IDS)}),
            ),
        ]
        result = await run_team(TeamFormation.HIERARCHICAL, members, TASK)
        supervisor = result["member_results"]["supervisor"]
        return [
            Check(
                "a supervisor that does not delegate gets no synthesis phase",
                "total_refund" not in supervisor.output and len(members[1].tasks) == 1,
                supervisor.output[:60],
            ),
        ]


demo = HierarchicalRefundDesk()
