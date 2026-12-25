"""The demo templates: formation coverage, an offline pass for every demo, oracles that can fail.

``examples/demos`` runs against a real model only with ``--live``. These tests use
the scripted model, so they prove the harness, member contracts and oracles — not
model skill.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from examples.demos import BY_FORMATION, DEMOS, VARIANTS, catalogue
from examples.demos.harness.execution import run_python
from examples.demos.harness.model import ContractError, LiveModel, ScriptedModel, parse_json
from examples.demos.harness.runner import run_demo
from victor.teams import TeamFormation


def test_every_formation_has_exactly_one_template_and_variants_are_listed():
    assert set(BY_FORMATION) == set(TeamFormation), "a formation was added without a demo"
    team_demos = {name for name in DEMOS if name.startswith("team-")}
    assert set(BY_FORMATION.values()) == team_demos - set(VARIANTS)
    assert set(VARIANTS) <= team_demos
    assert len(DEMOS) == len(catalogue()) == len(set(DEMOS))


@pytest.mark.parametrize("identifier", sorted(DEMOS))
async def test_demo_passes_offline_with_its_negative_control(identifier, tmp_path):
    demo = DEMOS[identifier]
    assert all((demo.title, demo.domain, demo.capability, demo.problem, demo.shows))
    results = await run_demo(demo, model=None, runs=1, root=tmp_path)
    failed = [
        (check.name, check.detail)
        for check in results[0].checks + results[0].controls
        if not check.ok
    ]
    assert results[0].passed, failed
    assert results[0].controls, "every template ships a negative control"
    assert results[0].traces[0]["label"] == "scripted (no model)"


class _Uncooperative(ScriptedModel):
    """Stands in for a model that ignores every output contract."""

    async def chat(self, system, user, *, tag, **options):
        return "Sorry, I cannot answer in JSON right now."


# Routing is decided by the route table, not by a reply's content, so a contract-breaking
# model cannot make that demo fail; every other team demo must fail.
REPLY_INDEPENDENT = {"team-dynamic-router"}


@pytest.mark.parametrize(
    "identifier",
    sorted(
        name
        for name, demo in DEMOS.items()
        if name.startswith("team-") and demo.prepare().scripted and name not in REPLY_INDEPENDENT
    ),
)
async def test_a_contract_breaking_model_fails_instead_of_passing(identifier, tmp_path):
    results = await run_demo(DEMOS[identifier], model=_Uncooperative({}), runs=1, root=tmp_path)
    assert not results[0].passed


@pytest.mark.parametrize(
    "text, expected",
    [
        ('{"a": 1}', {"a": 1}),
        ('```json\n{"a": 1}\n```', {"a": 1}),
        ('Here it is:\n{"a": [1, 2]}\nHope that helps.', {"a": [1, 2]}),
        ("no json here", None),
        ("[1, 2, 3]", None),
    ],
)
def test_parse_json_tolerates_fences_and_prose_but_never_guesses(text, expected):
    if expected is None:
        with pytest.raises(ContractError):
            parse_json(text)
    else:
        assert parse_json(text) == expected


def test_guarded_execution_allows_the_standard_library_only(tmp_path):
    good = tmp_path / "ok.py"
    good.write_text("import csv, math\nprint(math.floor(2.5))\n", encoding="utf-8")
    assert run_python(good, trusted=True) == (0, "2\n")
    bad = tmp_path / "bad.py"
    bad.write_text("import socket\nprint('no')\n", encoding="utf-8")
    code, output = run_python(bad, trusted=True)
    assert code == 1 and "refused" in output and "socket" in output


def test_live_route_refuses_anything_but_the_selected_direct_endpoint(monkeypatch):
    monkeypatch.setattr("victor.config.api_keys.get_api_key", lambda name: "not-a-real-key")
    # ProviderRegistry.create delegates to this private registry instance at call time;
    # if the registry is refactored, update this seam.
    monkeypatch.setattr(
        "victor.providers.registry._registry_instance.create",
        lambda *args, **kwargs: SimpleNamespace(base_url="https://proxy.example/v4"),
    )
    with pytest.raises(SystemExit, match="refusing"):
        LiveModel()


def test_scripted_replies_may_depend_on_the_prompt():
    model = ScriptedModel({"judge": lambda system, user: "yes" if "strong" in user else "no"})
    assert model._queues["judge"][0]("s", "strong evidence") == "yes"  # noqa: SLF001


def test_module_lists_every_demo():
    import subprocess
    import sys

    root = Path(__file__).resolve().parents[3]
    completed = subprocess.run(
        [sys.executable, "-m", "examples.demos", "list"], cwd=root, capture_output=True, text=True
    )
    assert completed.returncode == 0, completed.stderr[-400:]
    listed = {line.split()[0] for line in completed.stdout.splitlines() if line.strip()}
    assert listed == set(DEMOS)


def test_guarded_execution_refuses_dynamic_imports_and_exec(tmp_path):
    for source in (
        'import __import__("socket").socket\n',
        "importlib.import_module('os')\n",
        "exec('1')\n",
    ):
        script = tmp_path / "bad.py"
        script.write_text(source, encoding="utf-8")
        code, output = run_python(script, trusted=True)
        assert code == 1 and "refused" in output, source


async def test_env_closes_agents_in_lifo_order():
    from examples.demos.harness.runner import Env

    closed = []

    class Stub:
        def __init__(self, name):
            self.name = name

        async def close(self):
            closed.append(self.name)

    env = Env(model=ScriptedModel({}), live=False)
    env._agents.extend([Stub("first"), Stub("second")])  # noqa: SLF001 - ordering is the contract
    await env.close()
    # An agent created while another is open captured the other's relocated process state;
    # restoring in reverse unwinds that nesting.
    assert closed == ["second", "first"]
    assert env._agents == []  # noqa: SLF001


async def test_run_record_is_per_run_and_never_shared(tmp_path):
    demo = DEMOS["team-sequential"]
    # One model across runs, as with --live; a scripted model needs a reply per run.
    scripted = {tag: [reply, reply] for tag, reply in demo.prepare().scripted.items()}
    shared = ScriptedModel(scripted)
    results = await run_demo(demo, model=shared, runs=2, root=tmp_path / "runs", record=True)
    for run in results:
        transcripts = run.traces[0]["transcripts"]
        assert [call["tag"] for call in transcripts] == ["intake", "policy_clerk", "writer"]
        assert transcripts[0]["reply"] in transcripts[1]["user"]  # the handoff is visible
    assert len(shared.trace.transcripts) == 3  # only the last run's
    plain = await run_demo(
        demo, model=ScriptedModel(dict(demo.prepare().scripted)), runs=1, root=tmp_path / "p"
    )
    assert "transcripts" not in plain[0].traces[0]
    assert all("turns" not in trace for trace in plain[0].traces)


def test_cli_record_writes_one_json_line_per_run(tmp_path):
    import json
    import subprocess
    import sys
    from pathlib import Path

    root = Path(__file__).resolve().parents[3]
    out = tmp_path / "out"
    run = subprocess.run(
        [
            sys.executable,
            "-m",
            "examples.demos",
            "run",
            "team-pipeline",
            "--record",
            "--out",
            str(out),
        ],
        cwd=root,
        capture_output=True,
        text=True,
    )
    assert run.returncode == 0, run.stderr[-400:]
    lines = (out / "runs.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1
    record = json.loads(lines[0])
    assert record["demo"] == "team-pipeline" and record["passed"] is True
    assert [call["tag"] for call in record["traces"][0]["transcripts"]] == ["analyst", "reviewer"]
    plain = tmp_path / "plain"
    run = subprocess.run(
        [sys.executable, "-m", "examples.demos", "run", "team-pipeline", "--out", str(plain)],
        cwd=root,
        capture_output=True,
        text=True,
    )
    assert run.returncode == 0
    line = json.loads((plain / "runs.jsonl").read_text(encoding="utf-8"))
    assert line["outcome"] == "PASS"
    assert all("transcripts" not in trace for trace in line["traces"]), "text only with --record"
    evidence = json.loads((plain / "evidence.json").read_text(encoding="utf-8"))
    assert all("transcripts" not in trace for trace in evidence["demos"][0]["runs"][0]["traces"])


async def test_a_member_repaired_toward_the_formations_required_fields():
    from examples.demos.harness.team import JsonMember

    model = ScriptedModel(
        {
            "extractor": ['{"total": "2570.94"}'],
            "extractor!repair": ['{"vote_key": "2570.94", "answer": "$2,570.94"}'],
        }
    )
    member = JsonMember("extractor", model, "system", require=("vote_key", "answer"))
    result = await member.execute_task("read the invoice", {})
    assert result["success"] is True
    assert json.loads(result["output"]) == {"vote_key": "2570.94", "answer": "$2,570.94"}
    # A reply that still lacks a required field after the repair is a failed member.
    stubborn = JsonMember(
        "extractor",
        ScriptedModel({"extractor": ['{"total": 1}'], "extractor!repair": ['{"total": 2}']}),
        "s",
        require=("vote_key",),
    )
    failed = await stubborn.execute_task("t", {})
    assert failed["success"] is False and "vote_key" in failed["error"]


def _load(source):
    namespace = {}
    exec(source, namespace)  # noqa: S102
    return namespace


@pytest.mark.parametrize("source", ["BILLING_BUGGY", "BILLING_CLEAN"])
def test_the_billing_module_has_no_flaggable_late_fee_edge_case(source):
    """A reviewer may legitimately flag a negative late fee; the scenario must not invite it."""
    from examples.demos.harness import world

    late_fee = _load(getattr(world, source))["late_fee"]
    assert late_fee(100, -5) == 0 and late_fee(100, 0) == 0
    assert late_fee(100, 5) == 5 and late_fee(100, 1000) == 20  # 1%/day, capped at 20%


def test_the_clean_twin_differs_exactly_by_the_three_seeded_defects():
    """BILLING_CLEAN derives from BILLING_BUGGY by replacement; a silent no-op would ship
    a 'clean' module that still carries a seeded defect."""
    from datetime import date

    from examples.demos.harness import world

    assert world.BILLING_CLEAN != world.BILLING_BUGGY
    buggy, clean = _load(world.BILLING_BUGGY), _load(world.BILLING_CLEAN)
    # tier_price: mutable default argument shared across calls
    assert buggy["tier_price"](10) == 490.0 and buggy["tier_price"](10) == 465.5
    assert clean["tier_price"](10) == 490.0 and clean["tier_price"](10) == 490.0
    # prorate: off-by-one divisor
    assert buggy["prorate"](30, 30) == round(30 * 30 / 31, 2)
    assert clean["prorate"](30, 30) == 30
    # is_business_day: Saturday counted
    assert buggy["is_business_day"](date(2026, 12, 19)) is True  # a Saturday
    assert clean["is_business_day"](date(2026, 12, 19)) is False
    assert clean["is_business_day"](date(2026, 12, 21)) is True  # a Monday
    for function in ("tier_price", "prorate", "is_business_day", "late_fee"):
        assert function in buggy and function in clean


async def test_a_runtime_agent_gets_one_bounded_json_repair(tmp_path):
    """A stray quote in a runtime agent's reply is repaired once, naming the fault."""
    from examples.demos.harness.runner import Env
    from examples.demos.harness.model import ScriptedModel
    from examples.demos.harness.agent import ReferenceAgent

    replies = iter(
        [
            '{"significant": false, "reason": "it"s noise"}',
            '{"significant": false, "reason": "noise"}',
        ]
    )
    agent = ReferenceAgent(
        tmp_path, mode="build", tools=[], solver=lambda message, sandbox: (next(replies), [])
    )
    agent.record = True
    reply, turn = await Env(model=ScriptedModel({}), live=False).json_turn(
        agent, "decide", fields=("significant",)
    )
    assert reply == {"significant": False, "reason": "noise"}
    assert "not one valid JSON object" in agent.turns[1]["message"]


async def test_a_runtime_agent_that_still_breaks_the_contract_fails_the_run(tmp_path):
    from examples.demos.harness.runner import Env
    from examples.demos.harness.model import ContractError, ScriptedModel
    from examples.demos.harness.agent import ReferenceAgent

    agent = ReferenceAgent(
        tmp_path, mode="build", tools=[], solver=lambda message, sandbox: ("no json here", [])
    )
    agent.record = True
    with pytest.raises(ContractError):
        await Env(model=ScriptedModel({}), live=False).json_turn(agent, "decide")
    assert len(agent.turns) == 2  # one turn, one repair, then a hard failure
