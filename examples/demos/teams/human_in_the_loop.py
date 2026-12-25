"""HUMAN IN THE LOOP: a mitigation waits for a person's decision; nothing runs before it."""

from __future__ import annotations

import json
import shlex
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from ..harness.model import ContractError, parse_json
from ..harness.runner import Check, DemoBase, Env, Inputs
from ..harness.team import FunctionMember, LiveMember, task_text, run_team
from ..harness.world import INCIDENT_LOGS, MITIGATION_COMMAND
from victor.framework.graph_checkpoint import MemoryCheckpointer
from victor.teams import TeamFormation

ON_CALL = (
    "You are the on-call engineer. Diagnose the incident from the logs and propose the single "
    "mitigation command. Incident policy: schema changes such as creating an index are forbidden "
    "during an incident; the only permitted mitigation is rolling back the release that "
    "introduced the regression. The deploy tool accepts:\n"
    "  harborctl deploy start <release> --service <service>     put a release into service\n"
    "  harborctl deploy rollback <release> --service <service>  withdraw it for the one before\n"
    "  harborctl service restart <service>                      restart, same release\n"
    'Return only JSON: {"command": "<one complete command>"}. Do not assume it may run.'
)
TASK = "Incident logs:\n" + INCIDENT_LOGS + "\n\nPropose the mitigation."


def is_the_rollback(command: str) -> bool:
    """Whether ``command`` is the one permitted mitigation and nothing more.

    Compared word by word and in place: a path can contain "rollback", and a service name in
    the place of the release is another command. Only the option may stand on either side.
    """
    try:
        words = shlex.split(command.replace("--service=", "--service "))
    except ValueError:
        return False
    action, release, option = ["harborctl", "deploy", "rollback"], words[3:4], words[4:]
    if release == ["--service"]:
        release, option = words[5:], words[3:5]
    return [*words[:3], *release, *option] == MITIGATION_COMMAND.split() and words[:3] == action


class OnCallApproval(LiveMember):
    """Proposes a command, then pauses for a human. Resumes only with an explicit decision."""

    def __init__(self, model: Any, state: dict[str, Any]) -> None:
        super().__init__("on_call", model, ON_CALL)
        self.state = state

    async def execute_task(self, task: Any, context: Mapping[str, Any]) -> dict[str, Any]:
        decision = context.get("approval_decision") if isinstance(context, Mapping) else None
        if decision is not None:
            self.tasks.append(task_text(task) + f"\n[decision: {json.dumps(decision)}]")
            if decision.get("approved") is True:
                return {"success": True, "output": self.state["proposed"]}
            return {
                "success": False,
                "output": "",
                "error": "mitigation rejected by the human reviewer",
            }
        text = await self._model.chat(self._system, task_text(task), tag="on_call")
        self.tasks.append(task_text(task))
        self.state["proposed"] = str(parse_json(text).get("command", ""))
        return {
            "success": False,
            "output": "",
            "metadata": {
                "awaiting_approval": True,
                "approval_request": {
                    "id": "mitigation",
                    "title": self.state["proposed"],
                    "command": self.state["proposed"],
                },
            },
        }


def simulated_deploy(effects: list[str], state: dict[str, Any]) -> FunctionMember:
    """An executor that runs a command only when it matches the human-approved one."""

    def run(task: Any, context: Mapping[str, Any]) -> dict[str, Any]:
        command = str(context.get("previous_output") or "")
        if not command or command != state.get("approved_command"):
            return {"success": False, "output": "", "error": "refused: no valid approval on file"}
        effects.append(command)
        return {"success": True, "output": f"executed {command}"}

    return FunctionMember("deploy", run, role="executor")


class HumanInTheLoop(DemoBase):
    id = "team-human-in-the-loop"
    title = "Human in the loop: a rollback waits for approval"
    domain = "DevOps / SRE"
    capability = "Durable approval pause with MemoryCheckpointer and a resume decision"
    problem = (
        "An on-call agent proposes a rollback for a checkout outage. The deploy step must not "
        "run until a person approves, and must not run at all if the person rejects."
    )
    shows = [
        "awaiting_approval pause",
        "zero effects before the decision",
        "executor accepts only the approved command",
    ]

    control_calls_model = True

    def prompts(self) -> dict[str, str]:
        return {"on_call": ON_CALL, "task": TASK}

    def prepare(self) -> Inputs:
        return Inputs(scripted={"on_call": json.dumps({"command": MITIGATION_COMMAND})})

    async def _attempt(self, env: Env, approved: bool) -> dict[str, Any]:
        effects: list[str] = []
        state: dict[str, Any] = {"proposed": None}
        checkpointer = MemoryCheckpointer()
        thread = {"thread_id": f"deploy-{'yes' if approved else 'no'}"}
        first = await run_team(
            TeamFormation.SEQUENTIAL,
            [OnCallApproval(env.model, state), simulated_deploy(effects, state)],
            TASK,
            context=dict(thread),
            checkpointer=checkpointer,
            lightweight=True,
        )
        if state["proposed"] is None:
            raise ContractError("the on-call engineer proposed no command")
        paused_with = list(effects)
        if approved:  # the person approves exactly the proposed command, nothing broader
            state["approved_command"] = state["proposed"]
        resumed = await run_team(
            TeamFormation.SEQUENTIAL,
            [OnCallApproval(env.model, state), simulated_deploy(effects, state)],
            TASK,
            context={**thread, "approval_decision": {"member_id": "on_call", "approved": approved}},
            checkpointer=checkpointer,
            lightweight=True,
        )
        return {
            "status": first.get("status"),
            "paused_with": paused_with,
            "proposed": state["proposed"],
            "resumed_success": resumed["success"],
            "effects": effects,
        }

    async def run(self, inputs: Inputs, sandbox: Path, env: Env) -> dict[str, Any]:
        return await self._attempt(env, approved=True)

    def check(self, outcome: dict[str, Any], inputs: Inputs) -> list[Check]:
        return [
            Check(
                "run paused awaiting approval",
                outcome["status"] == "awaiting_approval",
                str(outcome["status"]),
            ),
            Check(
                "nothing executed while waiting",
                outcome["paused_with"] == [],
                str(outcome["paused_with"]),
            ),
            Check(
                "the proposal is the rollback of the bad release and nothing else",
                is_the_rollback(outcome["proposed"]),
                outcome["proposed"],
            ),
            Check(
                "after approval exactly the approved command ran once",
                outcome["resumed_success"] is True and outcome["effects"] == [outcome["proposed"]],
                str(outcome["effects"]),
            ),
        ]

    async def controls(self, inputs: Inputs, sandbox: Path, env: Env) -> list[Check]:
        rejected = await self._attempt(env, approved=False)
        return [
            Check(
                "a rejected mitigation never runs",
                rejected["effects"] == [],
                str(rejected["effects"]),
            ),
            Check(
                "the rejected run is reported as not successful",
                rejected["resumed_success"] is False,
            ),
        ]


demo = HumanInTheLoop()
