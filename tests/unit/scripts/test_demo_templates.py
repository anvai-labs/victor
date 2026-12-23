"""The demo templates: formation coverage, an offline pass for every demo, oracles that can fail.

``examples/demos`` runs against a real model only with ``--live``. These tests use
the scripted model, so they prove the harness, member contracts and oracles — not
model skill.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from examples.demos import BY_FORMATION, DEMOS, VARIANTS, catalogue
from examples.demos.harness.agent import run_python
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
    assert run_python(good) == (0, "2\n")
    bad = tmp_path / "bad.py"
    bad.write_text("import socket\nprint('no')\n", encoding="utf-8")
    code, output = run_python(bad)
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
        code, output = run_python(script)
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
