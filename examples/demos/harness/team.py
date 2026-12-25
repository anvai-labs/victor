"""Team members and a thin coordinator runner for the formation demos.

Members implement the framework's small member contract (``id``, ``role``,
``receive_message``, ``execute_task``). ``UnifiedTeamCoordinator`` does all
sequencing, handoff, voting and pausing; nothing here re-implements a formation.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import Awaitable, Callable, Mapping
from typing import Any

from victor.teams import TeamFormation, UnifiedTeamCoordinator

from .model import ContractError, Model, parse_json
from .oracle import word

MemberFunction = Callable[[Any, Mapping[str, Any]], Awaitable[Any] | Any]


class Member:
    """A team member the coordinator can call."""

    def __init__(
        self,
        member_id: str,
        *,
        role: str = "member",
        formation_role: str | None = None,
        log: list[str] | None = None,
    ) -> None:
        self.id = member_id
        self.role = role
        self.formation_role = formation_role
        self.log = log  # shared invocation order across members, when a demo needs it
        self.tasks: list[Any] = []  # the full prompt each invocation received
        self.outputs: list[str] = []  # the visible text each model call produced
        # A repaired reply is a second call within one invocation, so these two differ from
        # ``tasks`` and ``outputs``: how often the formation ran the member, and what it got.
        self.invocations = 0
        self.accepted: list[str] = []

    async def receive_message(self, message: Any) -> None:
        return None


def task_text(task: Any) -> str:
    return task if isinstance(task, str) else json.dumps(task, indent=1)


class LiveMember(Member):
    """One model call per task. The model sees the real handoff from the prior member."""

    def __init__(
        self,
        member_id: str,
        model: Model,
        system: str,
        *,
        role: str = "member",
        formation_role: str | None = None,
        tag: str | None = None,
        log: list[str] | None = None,
        think: bool = False,
    ) -> None:
        super().__init__(member_id, role=role, formation_role=formation_role, log=log)
        self._model = model
        self._system = system
        self._tag = tag or member_id
        # Reasoning-sensitive work (arithmetic from messy text, policy judgment) may
        # opt into thinking; it costs latency and is off by default.
        self._think = think

    async def execute_task(self, task: Any, context: Mapping[str, Any]) -> dict[str, Any]:
        self.invocations += 1
        body = task_text(task)
        if isinstance(context, Mapping):
            previous = context.get("previous_output")
            if previous:
                body += f"\n\nPrevious member output (the actual handoff):\n{previous}"
            decision = context.get("approval_decision")
            if decision:
                body += f"\n\nHuman approval decision for this step: {json.dumps(decision)}"
        if self.log is not None:
            self.log.append(self.id)
        self.tasks.append(body)
        text = await self._model.chat(self._system, body, tag=self._tag, thinking=self._think)
        self.outputs.append(text)
        return {"success": True, "output": text}


class JsonMember(LiveMember):
    """A live member whose reply must be one JSON object.

    ``lift`` turns the parsed reply into result metadata for formations that
    read it (delegation plans, consensus keys, quality scores). A reply that
    breaks the contract is a failed member, never a silently empty one.

    ``choices`` names fields that take one of a few fixed values, so that a verdict need not be
    read out of prose. Conversation formations accept three exact fields and no other, so these
    go to ``reports`` and are appended to ``content``, where the other members see them.
    """

    def __init__(
        self,
        member_id: str,
        model: Model,
        system: str,
        *,
        lift: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
        coerce: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
        require: tuple[str, ...] = (),
        choices: Mapping[str, tuple[str, ...]] | None = None,
        **options: Any,
    ) -> None:
        super().__init__(member_id, model, system, **options)
        self._lift = lift or (lambda reply: {})
        self._coerce = coerce or (lambda reply: reply)
        # Fields the formation reads from this member's reply; a reply without
        # them is repaired once, naming what is missing.
        self._choices = dict(choices or {})
        self._require = (*require, *self._choices)
        self.reports: list[dict[str, str]] = []  # the chosen values, one entry per reply

    def _with_choices(self, task: Any) -> Any:
        """Add the extra fields to the reply contract that the coordinator puts in the task."""
        try:
            payload = json.loads(task_text(task))
        except ValueError:
            return task
        if not self._choices or not isinstance(payload, dict) or "response_contract" not in payload:
            return task
        for name, values in self._choices.items():
            payload["response_contract"][name] = "one of: " + ", ".join(values)
            # No real value: the last one could be the answer, or contradict another field.
            payload["example"][name] = "<one of the listed values>"
        return json.dumps(payload)

    async def execute_task(self, task: Any, context: Mapping[str, Any]) -> dict[str, Any]:
        task = self._with_choices(task)
        raw = await super().execute_task(task, context)
        text = raw["output"]
        try:
            reply = self._contracted(parse_json(text))
        except ContractError as exc:
            # One bounded repair: a broken contract is repaired or reported, never guessed.
            reply = await self._repair(task, context, exc)
            if reply is None:
                return {"success": False, "output": text, "error": f"contract: {exc}"}
            try:
                reply = self._contracted(reply)
            except ContractError as exc:
                return {"success": False, "output": text, "error": f"contract: {exc}"}
        reply = self._coerce(self._reported(reply))
        canonical = json.dumps(reply, ensure_ascii=False)
        self.outputs[-1] = canonical
        self.accepted.append(canonical)
        return {"success": True, "output": canonical, "metadata": self._lift(reply)}

    def _contracted(self, reply: dict[str, Any]) -> dict[str, Any]:
        missing = [name for name in self._require if name not in reply]
        if missing:
            raise ContractError(f"reply is missing {', '.join(map(repr, missing))}")
        for name, values in self._choices.items():
            if word(reply[name]) not in values:
                raise ContractError(f"{name} must be one of {', '.join(values)}")
        return reply

    def _reported(self, reply: dict[str, Any]) -> dict[str, Any]:
        if not self._choices:
            return reply
        report = {name: word(reply[name]) for name in self._choices}
        self.reports.append(report)
        rest = {name: value for name, value in reply.items() if name not in report}
        if isinstance(rest.get("content"), str):
            stated = "; ".join(f"{name}: {value}" for name, value in report.items())
            rest["content"] = f"{rest['content']} [{stated}]"
        return rest

    async def _repair(
        self, task: Any, context: Mapping[str, Any], exc: ContractError
    ) -> dict[str, Any] | None:
        body = task_text(task)
        previous = context.get("previous_output") if isinstance(context, Mapping) else None
        if previous:
            body += f"\n\nPrevious member output (the actual handoff):\n{previous}"
        body += (
            f"\n\nYour previous reply was not one valid JSON object ({exc}). "
            "Return only the JSON object now, with every string properly quoted and escaped."
        )
        self.tasks.append(body)
        self.outputs.append("")
        text = await self._model.chat(
            self._system, body, tag=f"{self._tag}!repair", thinking=self._think
        )
        self.outputs[-1] = text
        try:
            return parse_json(text)
        except ContractError:
            return None


class FunctionMember(Member):
    """A deterministic member: a scripted specialist or a simulated device."""

    def __init__(
        self,
        member_id: str,
        function: MemberFunction,
        *,
        role: str = "member",
        formation_role: str | None = None,
    ) -> None:
        super().__init__(member_id, role=role, formation_role=formation_role)
        self._function = function

    async def execute_task(self, task: Any, context: Mapping[str, Any]) -> Any:
        if self.log is not None:
            self.log.append(self.id)
        self.invocations += 1
        self.tasks.append(task)
        return self._function(task, context)


async def run_team(
    formation: TeamFormation,
    members: list[Member],
    task: str,
    *,
    context: dict[str, Any] | None = None,
    checkpointer: Any = None,
    lightweight: bool = False,
) -> dict[str, Any]:
    """Run one task under ``formation`` and return the coordinator's result dictionary."""
    coordinator = UnifiedTeamCoordinator(
        enable_observability=False,
        enable_rl=False,
        checkpointer=checkpointer,
        lightweight_mode=lightweight,
    )
    coordinator.set_formation(formation)
    for member in members:
        coordinator.add_member(member)

    async def execute() -> dict[str, Any]:
        return await coordinator.execute_task(task, dict(context or {}))

    # Each run gets its own task. A paused run can leave the current task's
    # ``cancelling()`` counter positive after handling the pause, and the coordinator
    # refuses to admit work on such a task; a fresh task keeps runs independent.
    return await asyncio.create_task(execute())


def outputs(result: dict[str, Any]) -> dict[str, str]:
    """member id -> output text, in execution order."""
    return {key: value.output for key, value in result["member_results"].items()}


def spoken_order(members: list[Member]) -> list[str]:
    """Members that were actually invoked, in coordinator order (as added)."""
    return [member.id for member in members if member.tasks]
