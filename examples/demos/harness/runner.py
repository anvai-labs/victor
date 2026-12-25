"""Demo contract, run environment and the pass/fail loop.

A demo is a problem statement plus an independent oracle. ``run_demo`` prepares
a fresh sandbox per run, executes the demo, evaluates its checks and once runs
its negative control. Every run ends as one of three outcomes:

- PASS: every check and the control passed.
- FAIL: the model answered, and a check or the control did not pass.
- ERROR: the provider, a time limit or the harness failed. Nothing was judged, so an ERROR
  says nothing about the model and belongs in no pass rate.
"""

from __future__ import annotations

import asyncio
import copy
import functools
import hashlib
import json
import shutil
import subprocess
import time
import uuid
from collections.abc import Awaitable, Callable
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from . import execution
from .agent import Agent, FrameworkAgent, ReferenceAgent, Solver
from .model import ContractError, InfrastructureError, Model, ScriptedModel, parse_json, redact

# 1 had cumulative usage, no identity fields and no ERROR outcome.
SCHEMA_VERSION = 2
PASS, FAIL, ERROR = "PASS", "FAIL", "ERROR"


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
    control_calls_model: bool

    def prompts(self) -> dict[str, str]: ...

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
    # True when the control judges a model's reply. Such a control proves nothing unless a
    # model call completed, so the runner fails it when none did.
    control_calls_model: bool = False

    def prompts(self) -> dict[str, str]:
        """The fixed prompt text of this demo by name; it identifies the prompt version."""
        return {}

    def prepare(self) -> Inputs:
        return Inputs()

    async def controls(self, inputs: Inputs, sandbox: Path, env: "Env") -> list[Check]:
        return []


class Env:
    """What a demo may use: one model, agents in a sandbox, and traces."""

    def __init__(
        self,
        *,
        model: Model,
        live: bool,
        record: bool = False,
        allow_unsandboxed: bool = False,
    ) -> None:
        self.model = model
        # The demo's own reference code may run without a sandbox; a model's may not.
        self._trusted = not live or allow_unsandboxed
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

    def expect_code(self) -> None:
        """Say that model-written code will run, so that a refusal comes before any model call.

        Raises:
            InfrastructureError: There is no sandbox and the user did not accept that.
        """
        if not self._trusted:
            execution.require_sandbox()

    def run_python(self, script: Path) -> tuple[int, str]:
        """Run a script the agent wrote; see ``execution.run_python``."""
        return execution.run_python(script, trusted=self._trusted)

    def run_pytest(self, sandbox: Path, tests: str) -> tuple[int, str]:
        """Judge a module the agent wrote; see ``execution.run_pytest``."""
        return execution.run_pytest(sandbox, tests, trusted=self._trusted)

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
        """Summaries of this attempt only: the model first, then each agent."""
        summaries = [self.model.trace.summary()]
        if self.record:
            summaries[0]["transcripts"] = list(self.model.trace.transcripts)
        for agent in self._agents:
            entry = agent.trace.summary()
            if self.record:
                entry["turns"] = list(agent.turns)
            summaries.append(entry)
        return summaries


@dataclass
class RunResult:
    run: int
    outcome: str
    checks: list[Check]
    controls: list[Check]
    artifact: Any = None
    # Contract failure that ended the run: the model answered, but not in the agreed form.
    error: str | None = None
    # Provider, timeout and harness failures; any entry makes the outcome ERROR.
    errors: list[dict[str, str]] = field(default_factory=list)
    traces: list[dict[str, Any]] = field(default_factory=list)
    control_traces: list[dict[str, Any]] = field(default_factory=list)
    started_at: str = ""
    wall_seconds: float = 0.0
    run_id: str = ""

    @property
    def passed(self) -> bool:
        return self.outcome == PASS


@dataclass
class _Attempt:
    """One execution of a demo or of its control."""

    value: Any = None
    error: str | None = None
    failures: list[dict[str, str]] = field(default_factory=list)
    traces: list[dict[str, Any]] = field(default_factory=list)


def _failure(kind: str, where: str, message: str) -> dict[str, str]:
    return {"kind": kind, "where": where, "message": redact(message)[:400]}


async def _attempt(
    operation: Callable[[Env], Awaitable[Any]], env: Env, *, where: str, limit: float | None
) -> _Attempt:
    """Run ``operation`` and sort whatever goes wrong into a contract or another failure.

    A team swallows a member's exception and reports a failed member, so the traces are read
    for provider failures even when the operation returned normally.
    """
    attempt = _Attempt()
    raised: dict[str, str] | None = None
    deadline = asyncio.timeout(limit)
    try:
        async with deadline:
            attempt.value = await operation(env)
    except ContractError as exc:
        attempt.error = redact(f"ContractError: {exc}")
    except InfrastructureError as exc:
        raised = _failure(exc.kind, where, str(exc))
    except Exception as exc:
        if deadline.expired():
            raised = _failure("timeout", where, f"no result within {limit:g} seconds")
        else:
            raised = _failure("harness", where, f"{type(exc).__name__}: {exc}")
    finally:
        attempt.traces = env.traces()
        try:
            await env.close()  # closes agents LIFO and clears them; traces were read above
        except Exception as exc:
            attempt.failures.append(_failure("harness", "close", f"{type(exc).__name__}: {exc}"))
    attempt.failures += [error for trace in attempt.traces for error in trace["errors"]]
    if raised and raised["message"] not in {item["message"] for item in attempt.failures}:
        attempt.failures.append(raised)
    return attempt


def _evaluate(demo: Demo, attempt: _Attempt, inputs: Inputs) -> list[Check]:
    if attempt.failures:
        return []  # nothing was answered, so there is nothing to judge
    if attempt.error is not None:
        return [Check("run completed", False, attempt.error)]
    try:
        return list(demo.check(attempt.value, inputs))
    except ContractError as exc:
        return [Check("the reply has the agreed form", False, str(exc))]
    except Exception as exc:  # the oracle itself broke: never a pass, and not the model's fault
        attempt.failures.append(_failure("harness", "oracle", f"{type(exc).__name__}: {exc}"))
        return []


def _control_checks(demo: Demo, attempt: _Attempt) -> list[Check]:
    if attempt.failures:
        return []
    if attempt.error is not None:
        return [Check("negative control completed", False, attempt.error)]
    checks = list(attempt.value)
    if demo.control_calls_model:
        calls = sum(trace["calls"] for trace in attempt.traces)
        checks.append(Check("the control got an answer from the model", calls > 0, f"{calls}"))
    return checks


def _positive(runs: int) -> int:
    if runs < 1:
        raise ValueError(f"runs must be at least 1, got {runs}")
    return runs


async def run_demo(
    demo: Demo,
    *,
    model: Model | None,
    runs: int = 1,
    root: Path | None = None,
    record: bool = False,
    limit: float | None = None,
    allow_unsandboxed: bool = False,
    on_result: Callable[[RunResult], None] | None = None,
) -> list[RunResult]:
    """Run ``demo`` ``runs`` times (plus one negative control on the first run).

    Args:
        demo: The demo.
        model: A shared model, or None for a scripted one per attempt.
        runs: How many times to run it; at least 1.
        root: Where the sandboxes go.
        record: Keep every prompt and reply in the traces.
        limit: Seconds allowed for each run and for the control; None means no limit.
        allow_unsandboxed: Run model-written code even where there is no sandbox for it.
        on_result: Called as soon as each run ends, so a caller can save it.

    Raises:
        ValueError: ``runs`` is below 1.
    """
    _positive(runs)
    inputs = demo.prepare()
    live = model is not None and model.transport != "scripted"
    results: list[RunResult] = []
    base = ((root or Path("build/demos")) / demo.id).resolve()
    if base.exists():
        shutil.rmtree(base)

    def environment() -> Env:
        used = model or ScriptedModel(copy.deepcopy(inputs.scripted))
        used.new_trace(record=record)
        return Env(model=used, live=live, record=record, allow_unsandboxed=allow_unsandboxed)

    def sandbox(name: str) -> Path:
        path = base / name
        path.mkdir(parents=True)
        inputs.write(path)
        return path

    for run in range(1, runs + 1):
        started_at = datetime.now(timezone.utc).isoformat(timespec="milliseconds")
        started = time.perf_counter()
        place = sandbox(f"run-{run}")
        attempt = await _attempt(
            lambda env, place=place: demo.run(inputs, place, env),
            environment(),
            where="run",
            limit=limit,
        )
        checks = _evaluate(demo, attempt, inputs)
        failures = list(attempt.failures)
        seconds = time.perf_counter() - started
        controls: list[Check] = []
        control_traces: list[dict[str, Any]] = []
        if run == 1 and not failures:
            place = sandbox("control")
            control = await _attempt(
                lambda env, place=place: demo.controls(inputs, place, env),
                environment(),
                where="control",
                limit=limit,
            )
            controls, control_traces = _control_checks(demo, control), control.traces
            failures += [
                {**item, "where": f"control: {item['where']}"} for item in control.failures
            ]
        passed = bool(checks) and all(check.ok for check in checks + controls)
        result = RunResult(
            run=run,
            outcome=ERROR if failures else PASS if passed else FAIL,
            checks=checks,
            controls=controls,
            artifact=attempt.value,
            error=attempt.error,
            errors=failures,
            traces=attempt.traces,
            control_traces=control_traces,
            started_at=started_at,
            wall_seconds=round(seconds, 3),
            run_id=uuid.uuid4().hex,
        )
        results.append(result)
        if on_result is not None:
            on_result(result)
    return results


# ── Records ────────────────────────────────────────────────────────────────


@functools.cache
def source_version() -> dict[str, Any]:
    """The commit the demos come from, and whether tracked files differ from it."""

    def git(*arguments: str) -> str | None:
        try:
            done = subprocess.run(
                ["git", *arguments],
                cwd=Path(__file__).parent,
                capture_output=True,
                text=True,
                timeout=10,
            )
        except (OSError, subprocess.SubprocessError):
            return None
        return done.stdout.strip() if done.returncode == 0 else None

    changes = git("status", "--porcelain", "--untracked-files=no")
    return {
        "commit": git("rev-parse", "HEAD"),
        "modified": None if changes is None else bool(changes),
    }


def prompt_hash(demo: Demo) -> str:
    """Identify the prompt version: equal text gives an equal hash, on any run."""
    text = json.dumps(demo.prompts(), sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def usage(traces: list[dict[str, Any]]) -> dict[str, Any]:
    """Add up what one attempt spent."""
    total: dict[str, Any] = {
        name: sum(trace[name] for trace in traces)
        for name in ("calls", "prompt_tokens", "completion_tokens", "unreported_usage")
    }
    total["model_seconds"] = round(sum(trace["model_seconds"] for trace in traces), 2)
    return total


def run_record(demo: Demo, result: RunResult) -> dict[str, Any]:
    """One JSON-safe line about one run: what ran, on what, what it cost and how it ended."""
    # The traces that made calls say which route was used; the first is the shared model.
    used = [trace for trace in result.traces if trace["calls"] or trace["errors"]]
    route = used[0] if used else result.traces[0]

    def gathered(name: str) -> Any:
        """One value when every call shares it, otherwise the value of each member."""
        values = {tag: value for trace in used for tag, value in trace[name].items()}
        distinct = set(values.values())
        return distinct.pop() if len(distinct) == 1 else values or None

    return {
        "schema_version": SCHEMA_VERSION,
        "run_id": result.run_id,
        "demo": demo.id,
        "run": result.run,
        "outcome": result.outcome,
        "passed": result.passed,
        "started_at": result.started_at,
        "wall_seconds": result.wall_seconds,
        **source_version(),
        "transport": route["transport"],
        "model": route["model"],
        "served_models": sorted({name for trace in used for name in trace["served_models"]}),
        "endpoint": route["endpoint"],
        "temperature": gathered("temperature"),
        "thinking": gathered("thinking"),
        "prompt_hash": prompt_hash(demo),
        "session_ids": [
            session
            for trace in result.traces + result.control_traces
            for session in trace["session_ids"]
        ],
        "isolation": execution.isolation(),
        "usage": usage(result.traces),
        "control_usage": usage(result.control_traces),
        "error": result.error,
        "errors": result.errors,
        "checks": [asdict(check) for check in result.checks],
        "controls": [asdict(check) for check in result.controls],
        "traces": result.traces,
        "control_traces": result.control_traces,
        "artifact": _json_safe(result.artifact),
    }


def demo_outcome(results: list[RunResult]) -> str:
    """FAIL if any run failed, else ERROR if any run had no verdict, else PASS."""
    outcomes = {result.outcome for result in results}
    return FAIL if FAIL in outcomes else ERROR if ERROR in outcomes or not outcomes else PASS


def summary(demo: Demo, results: list[RunResult]) -> dict[str, Any]:
    """JSON-safe evidence record for one demo."""
    outcome = demo_outcome(results)
    return {
        "schema_version": SCHEMA_VERSION,
        "id": demo.id,
        "title": demo.title,
        "domain": demo.domain,
        "capability": demo.capability,
        "problem": demo.problem,
        "shows": demo.shows,
        "outcome": outcome,
        "passed": outcome == PASS,
        "runs": [run_record(demo, result) for result in results],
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
        print(f"   run {result.run}: {result.outcome} in {result.wall_seconds:.1f}s")
        for failure in result.errors:
            print(
                f"     [!!] {failure['kind']} failure at {failure['where']}: {failure['message']}"
            )
        for check in result.checks + result.controls:
            print(
                f"     [{'ok' if check.ok else 'XX'}] {check.name}"
                + (f" — {check.detail}" if check.detail and not check.ok else "")
            )
        for phase, traces in (("run", result.traces), ("control", result.control_traces)):
            for trace in traces:
                if trace["calls"]:
                    print(
                        f"     {phase}: {trace['label']} calls={trace['calls']} "
                        f"tokens={trace['prompt_tokens']}+{trace['completion_tokens']} "
                        f"model={trace['model_seconds']}s"
                        + (
                            f" ({trace['unreported_usage']} call(s) without reported usage)"
                            if trace["unreported_usage"]
                            else ""
                        )
                    )
