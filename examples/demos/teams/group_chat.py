"""GROUP_CHAT: an incident war room with a deterministic stop condition."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from ..harness.runner import Check, DemoBase, Env, Inputs
from ..harness.team import FunctionMember, JsonMember, run_team
from ..harness.world import INCIDENT_LOGS
from victor.teams import TeamFormation

ON_CALL = (
    "You are on-call for checkout-api. You only see the alerts, the error rate and the deploy "
    "timeline; you cannot see queries, connection pools or the network, and you must not propose "
    "a mitigation yourself. State what you observe and ask the database and network engineers to "
    "weigh in. Never set done=true; the operator's stop condition ends the chat."
)
DATABASE = (
    "You are the database administrator. You can see query timings and session statistics in the "
    "incident data. Contribute one concrete observation per turn; once the cause is clear, state "
    "it and propose the mitigation. Never set done=true; the operator's stop condition ends the "
    "chat."
)
NETWORK = (
    "You are network engineering. You checked the load balancer: no packet loss, normal latency. "
    "Say once that the network is not the cause, then help narrow it down. Never set done=true; "
    "the operator's stop condition ends the chat."
)
TASK = "Resolve this incident. Logs and metrics:\n" + INCIDENT_LOGS
CONTRACT = (
    ' Always answer with the requested JSON contract: {"content": "...", "done": boolean, '
    '"handoff_to": null, "cause": "...", "mitigation": "..."}. cause is the root cause as you see '
    "it now, not a symptom of it: network_fault, missing_index, pool_too_small, traffic_spike or "
    "unknown. mitigation is what you propose now: rollback_release, add_index, enlarge_pool, "
    "restart_service or none. The operator ends the chat once nobody disputes the cause and a "
    "mitigation is proposed. In this group chat the coordinator chooses the next speaker, so "
    "handoff_to is always null, and only the operator's stop condition ends it, so done is "
    "always false."
)


PROMPTS = {
    "on_call": ON_CALL + CONTRACT,
    "database": DATABASE + CONTRACT,
    "network": NETWORK + CONTRACT,
}


def coordinator_owns_speakers(reply: dict[str, Any]) -> dict[str, Any]:
    """GROUP_CHAT rules: the coordinator names the next speaker and the operator stops the chat."""
    return {**reply, "handoff_to": None, "done": False}


MAX_TURNS = 6


CAUSES = ("network_fault", "missing_index", "pool_too_small", "traffic_spike", "unknown")
MITIGATIONS = ("rollback_release", "add_index", "enlarge_pool", "restart_service", "none")
CHOICES = {"cause": CAUSES, "mitigation": MITIGATIONS}
RIGHT_CAUSE = "missing_index"
RIGHT_MITIGATIONS = {"rollback_release", "add_index"}


def resolved(reports: dict[str, list[dict[str, str]]]) -> bool:
    """Operator-defined stop, read from each engineer's latest fields and not from the prose.

    All three have spoken, every cause that is named is the right one, and so is every
    mitigation. A wrong or disputed diagnosis therefore never ends the chat.
    """
    latest = [said[-1] for said in reports.values() if said]
    causes = {report["cause"] for report in latest} - {"unknown"}
    mitigations = {report["mitigation"] for report in latest} - {"none"}
    return (
        len(latest) == len(PROMPTS)
        and causes == {RIGHT_CAUSE}
        and bool(mitigations)
        and mitigations <= RIGHT_MITIGATIONS
    )


class GroupChatWarRoom(DemoBase):
    id = "team-group-chat"
    title = "Group chat: incident war room with a stop predicate"
    domain = "DevOps / SRE"
    capability = "GROUP_CHAT formation (shared transcript, programmatic termination)"
    problem = (
        "Three engineers pool observations about a checkout outage in a shared transcript. The "
        "chat ends as soon as both the root cause and a mitigation are on the record."
    )
    shows = ["shared transcript", "round-robin speakers", "deterministic termination_func"]

    def prompts(self) -> dict[str, str]:
        return {**PROMPTS, "task": TASK}

    def prepare(self) -> Inputs:
        return Inputs(
            scripted={
                "on_call": json.dumps(
                    {
                        "content": "p99 jumped to 410 ms right after deploy 2026.04.14 and 502s began.",
                        "done": False,
                        "handoff_to": None,
                        "cause": "unknown",
                        "mitigation": "none",
                    }
                ),
                "database": json.dumps(
                    {
                        "content": "29 of 31 connections are stuck on SELECT ... WHERE tracking_no = ? — the new query has no index, so the pool is exhausted.",
                        "done": False,
                        "handoff_to": None,
                        "cause": "missing_index",
                        "mitigation": "none",
                    }
                ),
                "network": json.dumps(
                    {
                        "content": "No packet loss; this is not the network. Mitigation: roll back 2026.04.14 or add an index on shipments.tracking_no.",
                        "done": False,
                        "handoff_to": None,
                        "cause": "missing_index",
                        "mitigation": "rollback_release",
                    }
                ),
            }
        )

    async def run(self, inputs: Inputs, sandbox: Path, env: Env) -> dict[str, Any]:
        members = [
            JsonMember(name, env.model, system, coerce=coordinator_owns_speakers, choices=CHOICES)
            for name, system in PROMPTS.items()
        ]
        reports = {member.id: member.reports for member in members}
        result = await run_team(
            TeamFormation.GROUP_CHAT,
            members,
            TASK,
            context={
                "conversation_max_turns": MAX_TURNS,
                "termination_func": lambda transcript: resolved(reports),
            },
        )
        results = result["member_results"]
        return {
            "success": result["success"],
            "error": result.get("error"),
            "member_errors": {k: (v.error or "")[:160] for k, v in results.items()},
            "termination": sorted(
                {str(value.metadata.get("conversation_termination")) for value in results.values()}
            ),
            "turns": {
                key: int(value.metadata.get("conversation_turns") or 0)
                for key, value in results.items()
            },
            "reports": reports,
        }

    def check(self, outcome: dict[str, Any], inputs: Inputs) -> list[Check]:
        return [
            Check("team succeeded", outcome["success"] is True),
            Check(
                "stopped by the operator's predicate, not by running out of turns",
                outcome["termination"] == ["predicate"],
                str(outcome["termination"]),
            ),
            Check(
                "all three engineers spoke",
                len(outcome["turns"]) == 3 and all(outcome["turns"].values()),
                str(outcome["turns"]),
            ),
            Check(
                "nobody disputes the missing index, and a right mitigation is proposed",
                resolved(outcome["reports"]),
                str(outcome["reports"]),
            ),
        ]

    async def controls(self, inputs: Inputs, sandbox: Path, env: Env) -> list[Check]:
        # All three speak and two are right, but one blames the network until the end.
        reports: dict[str, list[dict[str, str]]] = {name: [] for name in PROMPTS}

        def engineer(name: str) -> FunctionMember:
            cause = "network_fault" if name == "network" else RIGHT_CAUSE

            def speak(task: Any, context: dict[str, Any]) -> str:
                reports[name].append({"cause": cause, "mitigation": "rollback_release"})
                return json.dumps(
                    {"content": f"I still say {cause}.", "done": False, "handoff_to": None}
                )

            return FunctionMember(name, speak)

        members = [engineer(name) for name in PROMPTS]
        result = await run_team(
            TeamFormation.GROUP_CHAT,
            members,
            TASK,
            context={
                "conversation_max_turns": MAX_TURNS,
                "termination_func": lambda transcript: resolved(reports),
            },
        )
        return [
            Check(
                "a chat with a disputed cause ends at max_turns as a failure",
                result["success"] is False
                and all(reports.values())
                and all(
                    value.metadata.get("conversation_termination") == "max_turns"
                    for value in result["member_results"].values()
                ),
            ),
        ]


demo = GroupChatWarRoom()
