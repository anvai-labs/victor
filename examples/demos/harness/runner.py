"""Demo contract, run environment and the pass/fail loop.

A demo is a problem statement plus an independent oracle. ``run_demo`` prepares
a fresh sandbox per run, executes the demo, evaluates its checks and once runs
its negative control. Exit code 0 means every run and the control passed.
"""

from __future__ import annotations

import copy
import json
import shutil
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from .agent import Agent, FrameworkAgent, ReferenceAgent, Solver
from .model import ContractError, DirectModel, LiveModel, Model, ScriptedModel, Trace, parse_json


@dataclass(frozen=True)
class Check:
    name: str
    ok: bool
    detail: str = ""


@dataclass
class Inputs:
    """Synthetic files and canned replies (the latter only for scripted runs)."""

    files: dict[str, str] = field(default_factory=dict)
    data: dict[str, Any] = field(default_factory=dict)
    scripted: dict[str, str | list[str]] = field(default_factory=dict)

    def write(self, sandbox: Path) -> None:
        for relative, content in self.files.items():
            path = sandbox / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(content, encoding="utf-8")


@runtime_checkable
class Demo(Protocol):
    id: str
    title: str
    domain: str
    capability: str
    problem: str
    shows: list[str]

    def prepare(self) -> Inputs: ...

    async def run(self, inputs: Inputs, sandbox: Path, env: "Env") -> Any: ...

    def check(self, outcome: Any, inputs: Inputs) -> list[Check]: ...

    async def controls(self, inputs: Inputs, sandbox: Path, env: "Env") -> list[Check]: ...


class DemoBase:
    """Attributes and defaults shared by every template."""

    id: str = ""
    title: str = ""
    domain: str = ""
    capability: str = ""
    problem: str = ""
    shows: list[str] = []

    def prepare(self) -> Inputs:
        return Inputs()

    async def controls(self, inputs: Inputs, sandbox: Path, env: "Env") -> list[Check]:
        return []


class Env:
    """What a demo may use: one model, agents in a sandbox, and traces."""

    def __init__(self, *, model: Model, live: bool, record: bool = False) -> None:
        self.model = model
        self.live = live
        self.record = record
        self._agents: list[Agent] = []

    def agent(self, sandbox: Path, *, mode: str, tools: list[str], solver: Solver) -> Agent:
        if self.live:
            agent: Agent = FrameworkAgent(
                sandbox,
                mode=mode,
                tools=tools,
                model=self.model.model_name,
                endpoint=self.model.endpoint,
            )
        else:
            agent = ReferenceAgent(sandbox, mode=mode, tools=tools, solver=solver)
        agent.record = self.record
        self._agents.append(agent)
        return agent

    async def close(self) -> None:
        # LIFO: an agent created while another is open captured the other's relocated
        # state as its "previous", so restoring in reverse unwinds the nesting.
        for agent in reversed(self._agents):
            await agent.close()
        self._agents.clear()

    async def json_turn(
        self, agent: Agent, message: str, *, fields: tuple[str, ...] = ()
    ) -> tuple[dict[str, Any], Any]:
        """One agent turn that must end in one JSON object with ``fields``.

        A runtime agent, unlike a team member, had no contract repair; a reply
        with a stray quote failed the whole run. Mirror the members: one bounded
        repair that names what was wrong, then a hard failure if it persists.
        """
        turn = await agent.turn(message)
        try:
            return _contracted(parse_json(turn.text), fields), turn
        except ContractError as exc:
            repair = await agent.turn(
                f"Your previous reply was not one valid JSON object ({exc}). Return only "
                "the JSON object now, with every string properly quoted and escaped"
                + (f" and these fields present: {', '.join(fields)}." if fields else ".")
            )
        return _contracted(parse_json(repair.text), fields), repair

    def traces(self) -> list[dict[str, Any]]:
        summaries = [self.model.trace.summary()]
        if self.record:
            summaries[0]["transcripts"] = list(self.model.trace.transcripts)
        for agent in self._agents:
            entry = {**Trace(agent.label).summary()}
            if self.record:
                entry["turns"] = list(agent.turns)
            summaries.append(entry)
        return summaries


@dataclass
class RunResult:
    run: int
    passed: bool
    checks: list[Check]
    controls: list[Check]
    artifact: Any = None
    error: str | None = None
    traces: list[dict[str, Any]] = field(default_factory=list)


def _evaluate(demo: Demo, outcome: Any, inputs: Inputs, error: str | None) -> list[Check]:
    if error is not None:
        return [Check("run completed", False, error)]
    try:
        return list(demo.check(outcome, inputs))
    except Exception as exc:  # an oracle crash is a failed run, never a pass
        return [Check("oracle evaluated the outcome", False, f"{type(exc).__name__}: {exc}")]


async def _execute(
    demo: Demo, inputs: Inputs, sandbox: Path, env: Env
) -> tuple[Any, str | None, list[dict[str, Any]]]:
    try:
        return await demo.run(inputs, sandbox, env), None, env.traces()
    except ContractError as exc:
        return None, f"ContractError: {exc}", env.traces()
    except Exception as exc:
        return None, f"{type(exc).__name__}: {exc}", env.traces()
    finally:
        await env.close()  # closes agents LIFO and clears them; traces were captured above


async def run_demo(
    demo: Demo,
    *,
    model: Model | None,
    runs: int = 1,
    root: Path | None = None,
    record: bool = False,
) -> list[RunResult]:
    """Run ``demo`` ``runs`` times (plus one negative control on the first run)."""
    inputs = demo.prepare()
    live = isinstance(model, (DirectModel, LiveModel))
    results: list[RunResult] = []
    base = ((root or Path("build/demos")) / demo.id).resolve()
    if base.exists():
        shutil.rmtree(base)
    for run in range(1, runs + 1):
        sandbox = base / f"run-{run}"
        sandbox.mkdir(parents=True)
        inputs.write(sandbox)
        run_model = model or ScriptedModel(copy.deepcopy(inputs.scripted))
        # The record is per run: a shared live model must not carry earlier runs' text.
        run_model.trace.record = record
        run_model.trace.transcripts.clear()
        env = Env(model=run_model, live=live, record=record)
        outcome, error, traces = await _execute(demo, inputs, sandbox, env)
        checks = _evaluate(demo, outcome, inputs, error)
        controls: list[Check] = []
        if run == 1:
            control_sandbox = base / "control"
            control_sandbox.mkdir()
            inputs.write(control_sandbox)
            control_model = model or ScriptedModel(copy.deepcopy(inputs.scripted))
            control_model.trace.record = record
            control_model.trace.transcripts.clear()
            control_env = Env(model=control_model, live=live, record=record)
            try:
                controls = list(await demo.controls(inputs, control_sandbox, control_env))
            except Exception as exc:
                controls = [
                    Check("negative control completed", False, f"{type(exc).__name__}: {exc}")
                ]
            finally:
                control_traces = control_env.traces()
                await control_env.close()
            traces = traces + control_traces
        passed = all(check.ok for check in checks + controls)
        results.append(RunResult(run, passed, checks, controls, outcome, error, traces))
    return results


def summary(demo: Demo, results: list[RunResult]) -> dict[str, Any]:
    """JSON-safe evidence record for one demo."""
    return {
        "id": demo.id,
        "title": demo.title,
        "domain": demo.domain,
        "capability": demo.capability,
        "problem": demo.problem,
        "shows": demo.shows,
        "passed": all(result.passed for result in results),
        "runs": [
            {
                "run": result.run,
                "passed": result.passed,
                "error": result.error,
                "checks": [asdict(check) for check in result.checks],
                "controls": [asdict(check) for check in result.controls],
                "traces": result.traces,
                "artifact": _json_safe(result.artifact),
            }
            for result in results
        ],
    }


def _contracted(reply: dict[str, Any], fields: tuple[str, ...]) -> dict[str, Any]:
    missing = [name for name in fields if name not in reply]
    if missing:
        raise ContractError(f"reply is missing {', '.join(map(repr, missing))}")
    return reply


def _json_safe(value: Any) -> Any:
    try:
        json.dumps(value)
        return value
    except (TypeError, ValueError):
        return repr(value)[:2000]


def print_summary(demo: Demo, results: list[RunResult]) -> None:
    print(f"\n== {demo.id} — {demo.title}")
    print(f"   domain: {demo.domain} | capability: {demo.capability}")
    for result in results:
        mark = "PASS" if result.passed else "FAIL"
        print(f"   run {result.run}: {mark}")
        for check in result.checks + result.controls:
            print(
                f"     [{'ok' if check.ok else 'XX'}] {check.name}"
                + (f" — {check.detail}" if check.detail and not check.ok else "")
            )
        for trace in result.traces:
            if trace["calls"]:
                print(
                    f"     trace: {trace['label']} calls={trace['calls']} "
                    f"tokens={trace['prompt_tokens']}+{trace['completion_tokens']} "
                    f"model={trace['model_seconds']}s"
                )
            elif trace["label"].startswith("framework") or trace["label"].startswith("reference"):
                print(f"     agent: {trace['label']}")
