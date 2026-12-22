"""GROUP_CHAT: an incident war room with a deterministic stop condition."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from ..harness.runner import Check, DemoBase, Env, Inputs
from ..harness.team import JsonMember, run_team
from ..harness.world import INCIDENT_LOGS
from victor.teams import TeamFormation

ON_CALL = (
    "You are on-call for checkout-api. You only see the alerts, the error rate and the deploy "
    "timeline; you cannot see queries, connection pools or the network, and you must not propose "
    "a mitigation yourself. State what you observe and ask the database and network engineers to "
    "weigh in. Never set done=true; the operator's stop condition ends the chat."
)
DATABASE = (
    "You are the database administrator. You can see slow queries and connection-pool stats in "
    "the incident data. Contribute one concrete observation per turn; once the cause is clear, "
    "propose the mitigation (roll back the release, or add the missing index). Never set "
    "done=true; the operator's stop condition ends the chat."
)
NETWORK = (
    "You are network engineering. You checked the load balancer: no packet loss, normal latency. "
    "Say once that the network is not the cause, then help narrow it down. Never set done=true; "
    "the operator's stop condition ends the chat."
)
TASK = "Resolve this incident. Logs and metrics:\n" + INCIDENT_LOGS
CONTRACT = (
    ' Always answer with the requested JSON contract: {"content": "...", "done": boolean, '
    '"handoff_to": null, "done": false}. In this group chat the coordinator chooses the next '
    "speaker (handoff_to is always null) and only the operator's stop condition ends it (done "
    "is always false)."
)


def coordinator_owns_speakers(reply: dict[str, Any]) -> dict[str, Any]:
    """GROUP_CHAT rules: the coordinator names the next speaker and the operator stops the chat."""
    return {**reply, "handoff_to": None, "done": False}


def _speaker(entry: Any) -> str:
    return str(
        entry.get("member_id", "") if isinstance(entry, dict) else getattr(entry, "member_id", "")
    )


MAX_TURNS = 6


def _content(entry: Any) -> str:
    return str(
        entry.get("content", "") if isinstance(entry, dict) else getattr(entry, "content", "")
    )


def cause_and_fix_stated(snapshot: list[Any]) -> bool:
    """Operator-defined stop: all three engineers have spoken and the transcript names the
    cause and a mitigation."""
    joined = " ".join(_content(entry) for entry in snapshot).casefold()
    cause = "pool" in joined and ("index" in joined or "slow" in joined)
    fix = any(
        word in joined
        for word in (
            "roll back",
            "rollback",
            "roll-back",
            "revert",
            "add an index",
            "adding an index",
            "add the missing index",
            "create the index",
            "build an index",
            "index build",
            "create an index",
        )
    )
    speakers = {_speaker(entry) for entry in snapshot}
    return len(speakers) >= 3 and cause and fix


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

    def prepare(self) -> Inputs:
        return Inputs(
            scripted={
                "on_call": json.dumps(
                    {
                        "content": "p99 jumped to 410 ms right after deploy 2026.04.14 and 502s began.",
                        "done": False,
                        "handoff_to": None,
                    }
                ),
                "database": json.dumps(
                    {
                        "content": "29 of 31 connections are stuck on SELECT ... WHERE tracking_no = ? — the new query has no index, so the pool is exhausted.",
                        "done": False,
                        "handoff_to": None,
                    }
                ),
                "network": json.dumps(
                    {
                        "content": "No packet loss; this is not the network. Mitigation: roll back 2026.04.14 or add an index on shipments.tracking_no.",
                        "done": False,
                        "handoff_to": None,
                    }
                ),
            }
        )

    async def run(self, inputs: Inputs, sandbox: Path, env: Env) -> dict[str, Any]:
        members = [
            JsonMember("on_call", env.model, ON_CALL + CONTRACT, coerce=coordinator_owns_speakers),
            JsonMember(
                "database", env.model, DATABASE + CONTRACT, coerce=coordinator_owns_speakers
            ),
            JsonMember("network", env.model, NETWORK + CONTRACT, coerce=coordinator_owns_speakers),
        ]
        result = await run_team(
            TeamFormation.GROUP_CHAT,
            members,
            TASK,
            context={"conversation_max_turns": MAX_TURNS, "termination_func": cause_and_fix_stated},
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
            "transcript": " ".join(value.output for value in results.values()),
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
                "cause and mitigation are on the record",
                cause_and_fix_stated(
                    [
                        {"member_id": name, "content": outcome["transcript"]}
                        for name in outcome["turns"]
                    ]
                ),
                outcome["transcript"][-140:],
            ),
        ]

    async def controls(self, inputs: Inputs, sandbox: Path, env: Env) -> list[Check]:
        from ..harness.team import FunctionMember

        def vague(task: Any, context: dict[str, Any]) -> str:
            return json.dumps(
                {"content": "Still looking at the dashboard.", "done": False, "handoff_to": None}
            )

        members = [FunctionMember(name, vague) for name in ("on_call", "database", "network")]
        result = await run_team(
            TeamFormation.GROUP_CHAT,
            members,
            TASK,
            context={"conversation_max_turns": MAX_TURNS, "termination_func": cause_and_fix_stated},
        )
        return [
            Check(
                "a chat that never converges ends at max_turns as a failure",
                result["success"] is False
                and all(
                    value.metadata.get("conversation_termination") == "max_turns"
                    for value in result["member_results"].values()
                ),
            ),
        ]


demo = GroupChatWarRoom()
