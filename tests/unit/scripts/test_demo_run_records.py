"""Demo run records: what a run cost, what it ran on, and PASS, FAIL or ERROR."""

from __future__ import annotations

import asyncio
import copy
import json
import os
from collections.abc import Iterator
from types import SimpleNamespace
from typing import Any

import httpx
import pytest
import respx

from examples.demos import DEMOS
from examples.demos import __main__ as cli
from examples.demos.harness import model as model_module
from examples.demos.harness import runner
from examples.demos.harness.agent import FrameworkAgent, ReferenceAgent
from examples.demos.harness.model import (
    Completion,
    ContractError,
    DirectModel,
    InfrastructureError,
    ScriptedModel,
)
from examples.demos.harness.runner import Check, DemoBase, run_demo, run_record

TEAMS = sorted(name for name in DEMOS if name.startswith("team-"))


class Metered(ScriptedModel):
    """One shared model, as with ``--live``: answers from the script and reports usage."""

    transport = "direct"
    model_name = "stub-model"
    endpoint = "coding"

    def __init__(self, demo: Any, attempts: int) -> None:
        super().__init__(
            {
                tag: (list(reply) if isinstance(reply, list) else [reply]) * attempts
                for tag, reply in demo.prepare().scripted.items()
            }
        )

    async def _complete(self, system: str, user: str, **options: Any) -> Completion:
        done = await super()._complete(system, user, **options)
        usage = {"prompt_tokens": 100, "completion_tokens": 10}
        return Completion(done.text, usage, "stop", "stub-model-2026")


class Broken(ScriptedModel):
    """A provider that never answers."""

    transport = "direct"

    def __init__(self, error: Exception) -> None:
        super().__init__({})
        self._error = error

    async def _complete(self, system: str, user: str, **options: Any) -> Completion:
        raise self._error


# ── Usage ──────────────────────────────────────────────────────────────────


async def test_identical_runs_report_equal_usage_and_nothing_carries_over(tmp_path):
    sequential, router = DEMOS["team-sequential"], DEMOS["team-dynamic-router"]
    model = Metered(sequential, 3)
    results = await run_demo(sequential, model=model, runs=3, root=tmp_path)
    records = [run_record(sequential, result) for result in results]
    for record in records:
        assert (record["usage"]["calls"], record["usage"]["prompt_tokens"]) == (3, 300)
        assert record["usage"]["completion_tokens"] == 30
    assert records[0]["control_usage"]["calls"] == 0, "this control calls no model"

    # The next demo of the same sweep shares the model and starts from zero.
    model._queues = Metered(router, 3)._queues  # noqa: SLF001
    first, second = await run_demo(router, model=model, runs=2, root=tmp_path)
    assert run_record(router, first)["usage"]["calls"] == 6
    assert run_record(router, first)["control_usage"]["calls"] == 2, "kept apart from the run"
    assert run_record(router, second)["usage"]["calls"] == 6
    assert run_record(router, second)["control_usage"]["calls"] == 0


class FakeClient:
    """Stands in for ``VictorClient``: replays events and the runtime's turn reports."""

    def __init__(self, turns: list[tuple[list[Any], dict[str, Any]]]) -> None:
        self._turns = turns
        self._report: dict[str, Any] = {}

    async def stream(self, message: str):
        events, report = self._turns.pop(0)
        for event in events:
            if isinstance(event, Exception):
                raise event
            yield event
        if report:
            self._report = report

    def get_last_turn_cost(self) -> dict[str, Any]:
        return self._report

    async def close(self) -> None:
        return None


def _event(kind: str, content: str = "", success: bool = True, **metadata: Any) -> Any:
    return SimpleNamespace(
        event_type=kind,
        content=content,
        success=success,
        metadata=metadata,
        arguments={},
        tool_name=None,
    )


ANSWER = [_event("content", "hello"), _event("stream_end", agentic_loop_success=True)]


def _report(task: str, prompt: int, requests: int = 2, errors: int = 0) -> dict[str, Any]:
    answered = requests - errors
    return {
        "task_id": task,
        "request_count": requests,
        "api_prompt_tokens": prompt,
        "api_completion_tokens": 7,
        "metadata": {
            "model": "stub-model",
            "usage_coverage": {"unknown": errors, "partial": 0, "reported": answered},
            "invocation_outcomes": {"success": answered, "error": errors},
        },
    }


def _framework_agent(tmp_path, *turns) -> FrameworkAgent:
    agent = FrameworkAgent(
        tmp_path, mode="explore", tools=["read"], model="stub-model", endpoint="coding"
    )
    agent._client = FakeClient(list(turns))  # noqa: SLF001 - no provider in a unit test
    return agent


async def test_a_framework_agent_reports_the_usage_of_each_turn(tmp_path):
    agent = _framework_agent(tmp_path, (ANSWER, _report("t1", 500)), (ANSWER, _report("t2", 900)))
    await agent.turn("one")
    await agent.turn("two")
    summary = agent.trace.summary()
    assert (summary["calls"], summary["prompt_tokens"], summary["completion_tokens"]) == (
        4,
        1400,
        14,
    )
    assert summary["unreported_usage"] == 0 and summary["served_models"] == ["stub-model"]
    assert (summary["transport"], summary["model"]) == ("framework", "stub-model")


async def test_a_turn_without_its_own_report_is_not_billed_with_the_previous_one(tmp_path):
    agent = _framework_agent(tmp_path, (ANSWER, _report("t1", 500)), (ANSWER, {}))
    await agent.turn("one")
    await agent.turn("two")
    summary = agent.trace.summary()
    assert summary["prompt_tokens"] == 500
    assert summary["unreported_usage"] == 1, "an unknown cost is shown, not counted as zero"


# ── ERROR is not FAIL ──────────────────────────────────────────────────────


@pytest.mark.parametrize("identifier", TEAMS)
async def test_an_outage_is_an_error_that_names_its_cause(identifier, tmp_path):
    demo = DEMOS[identifier]
    model = Broken(ConnectionError("could not connect to the provider"))
    (result,) = await run_demo(demo, model=model, root=tmp_path)
    record = run_record(demo, result)
    assert record["outcome"] == "ERROR" and record["passed"] is False
    assert record["checks"] == record["controls"] == [], "nothing was answered, nothing is judged"
    assert {error["kind"] for error in record["errors"]} == {"provider"}
    assert "could not connect" in json.dumps(record["errors"])


@pytest.mark.parametrize("identifier", TEAMS)
async def test_an_answered_but_wrong_run_is_a_failure_not_an_error(identifier, tmp_path):
    demo = DEMOS[identifier]
    nonsense = {
        tag: (lambda system, user: "I would rather talk about the weather.")
        for tag in demo.prepare().scripted
    }
    model = ScriptedModel({tag: [reply] * 12 for tag, reply in nonsense.items()})
    for tag in list(model._queues):  # noqa: SLF001
        model._queues[f"{tag}!repair"] = copy.copy(model._queues[tag])  # noqa: SLF001
    (result,) = await run_demo(demo, model=model, root=tmp_path)
    if identifier != "team-dynamic-router":  # judged by its routes, whatever is replied
        assert result.outcome == "FAIL" and not result.errors


@pytest.mark.parametrize(
    "response, kind, text",
    [
        (httpx.Response(429, text="slow down"), "provider", "HTTP 429: slow down"),
        (httpx.Response(500, text="oops"), "provider", "HTTP 500"),
        (httpx.Response(200, text="<html>proxy</html>"), "provider", "JSONDecodeError"),
        (httpx.Response(200, json={"error": "none"}), "provider", "KeyError"),
        (httpx.ReadTimeout("read timed out"), "timeout", "ReadTimeout"),
        (httpx.ConnectError("no route"), "provider", "ConnectError"),
    ],
)
async def test_the_direct_route_reports_infrastructure_failures(monkeypatch, response, kind, text):
    monkeypatch.setattr("victor.config.api_keys.get_api_key", lambda name: "not-a-real-key")
    model = DirectModel()
    with respx.mock(assert_all_called=True) as router:
        route = router.post(url__regex=r".*/chat/completions")
        if isinstance(response, Exception):
            route.mock(side_effect=response)
        else:
            route.mock(return_value=response)
        with pytest.raises(InfrastructureError, match=text) as caught:
            await model.chat("system", "user", tag="clerk")
    await model.close()
    assert caught.value.kind == kind and not model.trace.calls
    assert [error["where"] for error in model.trace.errors] == ["clerk"]


async def test_an_empty_or_cut_off_reply_is_the_models_failure_and_is_recorded(monkeypatch):
    monkeypatch.setattr("victor.config.api_keys.get_api_key", lambda name: "not-a-real-key")
    model = DirectModel()
    payload = {
        "model": "glm-served",
        "usage": {"prompt_tokens": 9, "completion_tokens": 4096},
        "choices": [{"finish_reason": "length", "message": {"content": ""}}],
    }
    with respx.mock:
        respx.post(url__regex=r".*/chat/completions").respond(json=payload)
        with pytest.raises(ContractError, match="finish_reason=length"):
            await model.chat("system", "user", tag="clerk", thinking=True)
    await model.close()
    summary = model.trace.summary()
    assert summary["errors"] == [] and summary["completion_tokens"] == 4096
    assert summary["finish_reasons"] == ["length"] and summary["served_models"] == ["glm-served"]
    assert summary["thinking"] == {"clerk": "enabled"} and summary["temperature"] == {"clerk": 0.0}


async def test_a_framework_turn_that_ends_in_a_provider_error_raises(tmp_path):
    down = [
        _event("error", "transport error: connection refused", False),
        _event("stream_end", success=False),
    ]
    agent = _framework_agent(
        tmp_path,
        (down, _report("t1", 0, requests=4, errors=4)),
        ([TimeoutError("read timed out")], {}),
        ([_event("error", "retrying", False), *ANSWER], _report("t3", 50)),
    )
    with pytest.raises(InfrastructureError, match="connection refused") as caught:
        await agent.turn("one")
    assert caught.value.kind == "provider"
    summary = agent.trace.summary()
    assert summary["calls"] == 0, "a refused request is not a completed call"
    assert summary["thinking"] == {"session": "reasoning_effort=low"}
    with pytest.raises(InfrastructureError) as caught:
        await agent.turn("two")
    assert caught.value.kind == "timeout"
    assert (await agent.turn("three")).text == "hello", "an error the runtime recovered from"


class Tiny(DemoBase):
    """A demo whose run, oracle and control are given by the test."""

    id = "tiny"

    def __init__(self, run=None, check=None, controls=None, *, calls_model=False) -> None:
        self._run, self._check, self._controls = run, check, controls
        self.control_calls_model = calls_model

    async def run(self, inputs, sandbox, env):
        return await self._run(env) if self._run else "answer"

    def check(self, outcome, inputs):
        return self._check(outcome) if self._check else [Check("answered", True)]

    async def controls(self, inputs, sandbox, env):
        return await self._controls(env) if self._controls else [Check("held", True)]


async def test_a_run_over_its_time_limit_is_a_timeout_error(tmp_path):
    async def forever(env):
        await asyncio.sleep(60)

    (result,) = await run_demo(Tiny(run=forever), model=None, root=tmp_path, limit=0.05)
    assert result.outcome == "ERROR"
    assert [(e["kind"], e["message"]) for e in result.errors] == [
        ("timeout", "no result within 0.05 seconds")
    ]


async def test_a_broken_oracle_is_a_harness_error_and_a_broken_reply_is_not(tmp_path):
    (crash,) = await run_demo(Tiny(check=lambda o: 1 / 0), model=None, root=tmp_path)
    assert crash.outcome == "ERROR" and crash.errors[0]["kind"] == "harness"

    def unreadable(outcome):
        raise ContractError("verdicts is not a list of objects")

    (reply,) = await run_demo(Tiny(check=unreadable), model=None, root=tmp_path)
    assert reply.outcome == "FAIL" and not reply.errors
    (empty,) = await run_demo(Tiny(check=lambda o: []), model=None, root=tmp_path)
    assert empty.outcome == "FAIL", "an oracle that checks nothing does not pass"


async def test_a_control_error_is_an_error_and_a_control_without_a_call_fails(tmp_path):
    async def crash(env):
        raise OSError("disk full")

    (result,) = await run_demo(Tiny(controls=crash), model=None, root=tmp_path)
    assert result.outcome == "ERROR" and result.errors[0]["where"].startswith("control")
    (result,) = await run_demo(Tiny(calls_model=True), model=None, root=tmp_path)
    assert result.outcome == "FAIL"
    assert [check.name for check in result.controls if not check.ok] == [
        "the control got an answer from the model"
    ]


@pytest.mark.parametrize("identifier", sorted(DEMOS))
async def test_controls_declare_whether_they_call_the_model(identifier, tmp_path):
    demo = DEMOS[identifier]
    (result,) = await run_demo(demo, model=None, root=tmp_path)
    calls = sum(trace["calls"] for trace in result.control_traces)
    assert (calls > 0) is demo.control_calls_model


# ── Malformed replies belong to the model ──────────────────────────────────

JUNK = (None, "x", "$0.33", "0,33", 7, True, [], ["x"], [None], [[1]], {}, [{}], [{"id": None}])


def _malformed(reply: dict[str, Any]) -> Iterator[dict[str, Any]]:
    yield {}
    for key, value in reply.items():
        for junk in JUNK:
            yield {**reply, key: junk}
        if isinstance(value, list) and value and isinstance(value[0], dict):
            for inner in value[0]:
                for junk in (None, "x", [], {}):
                    yield {**reply, key: [{**value[0], inner: junk}, *value[1:]]}


@pytest.mark.parametrize("identifier", TEAMS)
async def test_no_malformed_member_reply_is_blamed_on_the_harness(identifier, tmp_path):
    demo = DEMOS[identifier]
    for tag, scripted in demo.prepare().scripted.items():
        replies = scripted if isinstance(scripted, list) else [scripted]
        for index, reply in enumerate(replies):
            try:
                parsed = json.loads(reply)
            except (TypeError, ValueError):  # a callable or plain text
                continue
            for junk in _malformed(parsed):
                changed = [*replies[:index], json.dumps(junk), *replies[index + 1 :]]
                script = {**copy.deepcopy(demo.prepare().scripted), tag: changed}
                (result,) = await run_demo(demo, model=ScriptedModel(script), root=tmp_path)
                assert not result.errors, (tag, junk, result.errors)


@pytest.mark.parametrize(
    "identifier, field",
    [
        ("single-review-seeded-defects", "defects"),
        ("single-fact-check-sources", "verdicts"),
        ("single-invoice-extraction", "invoices"),
        ("single-comparison-matrix", "TW-40"),
        ("single-claim-significance", "p_value"),
    ],
)
async def test_no_malformed_agent_reply_is_blamed_on_the_harness(
    identifier, field, tmp_path, monkeypatch
):
    base = {"significant": False, "p_value": 0.3, "decision": "dont_ship"}
    for junk in JUNK:
        text = json.dumps({**base, field: junk})
        monkeypatch.setattr(
            runner,
            "ReferenceAgent",
            lambda sandbox, *, mode, tools, solver, text=text: ReferenceAgent(
                sandbox, mode=mode, tools=tools, solver=lambda message, place: (text, [])
            ),
        )
        (result,) = await run_demo(DEMOS[identifier], model=None, root=tmp_path)
        assert result.outcome == "FAIL" and not result.errors, (junk, result.errors)


# ── Identity ───────────────────────────────────────────────────────────────


async def test_a_record_says_what_ran_and_on_what(tmp_path):
    demo = DEMOS["team-debate"]
    (result,) = await run_demo(demo, model=Metered(demo, 2), root=tmp_path)
    record = run_record(demo, result)
    assert record["schema_version"] == runner.SCHEMA_VERSION
    assert (record["demo"], record["run"], record["outcome"]) == ("team-debate", 1, "PASS")
    assert (record["transport"], record["model"], record["endpoint"]) == (
        "direct",
        "stub-model",
        "coding",
    )
    assert record["served_models"] == ["stub-model-2026"] and record["temperature"] == 0.0
    assert record["thinking"] == {"propose": "disabled", "oppose": "disabled", "judge": "enabled"}
    assert record["started_at"].endswith("+00:00") and record["wall_seconds"] >= 0
    assert record["commit"] is None or len(record["commit"]) == 40
    assert len(record["prompt_hash"]) == 16 and len(record["run_id"]) == 32
    json.dumps(record)


async def test_a_single_agent_record_carries_its_session_and_settings(tmp_path, monkeypatch):
    def framework(sandbox, *, mode, tools, model, endpoint):
        reply, _ = DEMOS["single-fact-check-sources"]._solve("", sandbox)  # noqa: SLF001
        events = [_event("content", reply), _event("stream_end", agentic_loop_success=True)]
        agent = _framework_agent(tmp_path, (events, _report("t1", 800)))
        agent.trace.temperature = 0.7
        agent.trace.session_ids.append(f"session-{sandbox.name}")
        return agent

    monkeypatch.setattr(runner, "FrameworkAgent", framework)
    demo = DEMOS["single-fact-check-sources"]
    (result,) = await run_demo(demo, model=Metered(demo, 1), root=tmp_path / "out")
    record = run_record(demo, result)
    assert record["outcome"] == "PASS", record["errors"] + record["checks"] + record["controls"]
    assert (record["transport"], record["temperature"]) == ("framework", 0.7)
    assert record["session_ids"] == ["session-run-1", "session-control"]
    assert record["usage"]["prompt_tokens"] == 800
    assert record["control_usage"]["prompt_tokens"] == 800


@pytest.mark.parametrize("identifier", sorted(DEMOS))
async def test_the_prompt_hash_covers_every_prompt_that_is_sent(identifier, tmp_path, monkeypatch):
    demo = DEMOS[identifier]
    (result,) = await run_demo(demo, model=None, root=tmp_path, record=True)
    declared = list(demo.prompts().values())
    for trace in result.traces + result.control_traces:
        for call in trace.get("transcripts", []):
            assert call["system"] in declared, call["tag"]
        for turn in trace.get("turns", []):
            assert any(prompt in turn["message"] for prompt in declared), turn["message"][:80]
    before = runner.prompt_hash(demo)
    assert before == runner.prompt_hash(demo)
    name = next(iter(demo.prompts()))
    changed = {**demo.prompts(), name: demo.prompts()[name] + " Be brief."}
    monkeypatch.setattr(type(demo), "prompts", lambda self: changed)
    assert runner.prompt_hash(demo) != before


# ── The command line ───────────────────────────────────────────────────────


@pytest.mark.parametrize("runs", ["0", "-1", "two"])
def test_the_command_rejects_a_run_count_below_one(runs, tmp_path, capsys):
    with pytest.raises(SystemExit) as caught:
        cli.main(["run", "team-parallel", "--runs", runs, "--out", str(tmp_path / "out")])
    assert caught.value.code == 2
    assert "passed" not in capsys.readouterr().out and not (tmp_path / "out").exists()


@pytest.mark.parametrize("runs", [0, -1])
async def test_the_runner_rejects_a_run_count_below_one(runs, tmp_path):
    with pytest.raises(ValueError, match="at least 1"):
        await run_demo(Tiny(), model=None, runs=runs, root=tmp_path)


def test_an_interrupted_sweep_keeps_the_finished_runs(tmp_path, monkeypatch):
    calls = []

    async def interrupted(env):
        calls.append(1)
        if len(calls) == 3:
            raise KeyboardInterrupt

    monkeypatch.setattr(cli, "DEMOS", {"tiny": Tiny(run=interrupted)})
    with pytest.raises(KeyboardInterrupt):
        cli.main(["run", "tiny", "--runs", "4", "--out", str(tmp_path)])
    lines = (tmp_path / "runs.jsonl").read_text(encoding="utf-8").splitlines()
    assert [json.loads(line)["run"] for line in lines] == [1, 2]

    # A later sweep adds its lines and is told apart by its id.
    calls.extend([1] * 5)
    assert cli.main(["run", "tiny", "--out", str(tmp_path)]) == 0
    records = [
        json.loads(line)
        for line in (tmp_path / "runs.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert len(records) == 3 and len({record["sweep_id"] for record in records}) == 2
    evidence = _evidence(tmp_path)
    assert evidence["finished"] is True and len(evidence["demos"]) == 1
    assert evidence["sweep_id"] == records[-1]["sweep_id"]


def _evidence(out):
    return json.loads((out / "evidence.json").read_text(encoding="utf-8"))


def test_an_interrupted_sweep_does_not_leave_the_older_result_as_current(tmp_path, monkeypatch):
    calls = []

    async def interrupted(env):
        calls.append(1)
        if len(calls) == 3:
            raise KeyboardInterrupt

    demos = {"first": Tiny(run=interrupted), "second": Tiny()}
    for name, demo in demos.items():
        demo.id = name
    monkeypatch.setattr(cli, "DEMOS", demos)
    assert cli.main(["run", "--out", str(tmp_path)]) == 0
    older = _evidence(tmp_path)
    assert older["finished"] is True and older["requested"]["demos"] == ["first", "second"]
    with pytest.raises(KeyboardInterrupt):
        cli.main(["run", "--runs", "2", "--out", str(tmp_path)])
    newer = _evidence(tmp_path)
    assert newer["finished"] is False and newer["demos"] == []
    assert newer["sweep_id"] != older["sweep_id"]
    last = json.loads((tmp_path / "runs.jsonl").read_text(encoding="utf-8").splitlines()[-1])
    assert last["sweep_id"] == newer["sweep_id"]


@pytest.fixture
def key(monkeypatch):
    """A key as copied with its line break; no other test sees it."""
    monkeypatch.setattr(model_module, "_SECRETS", set())
    monkeypatch.setenv("ZAI_API_KEY", "fake-secret-KEY-123\n")
    monkeypatch.setattr("victor.config.api_keys.get_api_key", lambda name: "fake-secret-KEY-123\n")
    return "fake-secret-KEY-123"


async def test_a_key_that_ends_in_a_line_break_works(key):
    model = DirectModel()
    with respx.mock:
        route = respx.post(url__regex=r".*/chat/completions").respond(
            json={"choices": [{"message": {"content": "ok"}}]}
        )
        assert await model.chat("system", "user", tag="clerk") == "ok"
    await model.close()
    assert route.calls[0].request.headers["authorization"] == f"Bearer {key}"
    assert os.environ["ZAI_API_KEY"] == key, "the framework runtime reads the variable itself"


@pytest.mark.parametrize("value", ["", " \n", "fakeKEY–dash", "two words"])
def test_a_key_that_no_header_can_carry_is_refused_without_showing_it(value, monkeypatch):
    monkeypatch.setattr(model_module, "_SECRETS", set())
    monkeypatch.delenv("ZAI_API_KEY", raising=False)
    monkeypatch.setattr("victor.config.api_keys.get_api_key", lambda name: value)
    with pytest.raises(SystemExit, match="ZAI_API_KEY") as caught:
        DirectModel()
    assert not value.strip() or value not in str(caught.value)


def test_no_error_text_carries_the_key(key, tmp_path, monkeypatch, capsys):
    """Also when the text is cut in the middle of the key, or a server repeats the header."""
    padding = "x" * 385  # the limit of 400 characters would fall inside the key

    async def leaks(env):
        raise RuntimeError(f"{padding}Bearer {key}")

    monkeypatch.setattr(
        cli, "DEMOS", {"tiny": Tiny(run=leaks), "team-parallel": DEMOS["team-parallel"]}
    )
    with respx.mock:
        respx.post(url__regex=r".*/chat/completions").respond(401, text=f"bad header Bearer {key}")
        code = cli.main(["run", "--live", "--runs", "1", "--out", str(tmp_path)])
    assert code == 3
    printed = capsys.readouterr()
    texts = [path.read_text(encoding="utf-8") for path in tmp_path.glob("*.json*")]
    assert len(texts) == 2 and "[redacted]" in "".join(texts)
    for text in (*texts, printed.out, printed.err):
        assert key[:8] not in text


async def _raise_provider(env):
    raise InfrastructureError("provider", "HTTP 503")


@pytest.mark.parametrize(
    "demos, code",
    [
        ({"good": Tiny()}, 0),
        ({"good": Tiny(), "wrong": Tiny(check=lambda o: [Check("answered", False)])}, 1),
        ({"good": Tiny(), "down": Tiny(run=_raise_provider)}, 3),
        (
            {
                "down": Tiny(run=_raise_provider),
                "wrong": Tiny(check=lambda o: [Check("answered", False)]),
            },
            1,
        ),
    ],
)
def test_the_exit_code_separates_a_failure_from_no_verdict(
    demos, code, tmp_path, monkeypatch, capsys
):
    for name, demo in demos.items():
        demo.id = name
    monkeypatch.setattr(cli, "DEMOS", demos)
    assert cli.main(["run", "--out", str(tmp_path)]) == code
    printed = capsys.readouterr().out
    assert ("no verdict" in printed) is ("down" in demos)
    if "down" in demos:
        assert "provider failure at run: HTTP 503" in printed
