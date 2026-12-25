"""A weak A/B result must produce "don't ship": the agent writes code, the harness runs it."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from ..harness.agent import ToolCall
from ..harness.execution import allowed_modules, run_python
from ..harness.model import ContractError, parse_json
from ..harness.oracle import amount
from ..harness.runner import Check, DemoBase, Env, Inputs
from ..harness.world import AB_TESTS

ANSWER = (
    'Return only JSON: {"significant": boolean, "p_value": number, '
    '"decision": "ship" or "dont_ship", "reason": "one sentence"}. Take p_value from the output '
    "above. Company rule: ship a change only when its improvement is statistically significant."
)


def _write_prompt(arm: str) -> str:
    lift = AB_TESTS[arm]["lift_pct"]
    return (
        f"events.csv has visitor_id, variant (A or B) and converted (0/1) for an A/B test. "
        f"Marketing says B lifted conversion by about {lift}% relative. Write analyze.py that "
        "runs a two-sided two-proportion z-test (A vs B) and prints one JSON line with p_value "
        f"and significant at alpha 0.05. {allowed_modules()} Reply DONE."
    )


def _printed_p(output: str) -> float | None:
    """The p-value the script printed: evidence, unlike a number that is only in the reply."""
    for line in reversed(output.splitlines()):
        try:
            value = parse_json(line).get("p_value")
        except ContractError:
            continue
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return float(value)
    return None


def _judge(outcome: dict[str, Any], truth: dict[str, Any]) -> list[Check]:
    """Judge a decision against the arm it was made for."""
    printed = outcome["script_p"]
    stated = outcome.get("p_value")
    stated = None if isinstance(stated, bool) or amount(stated) is None else float(stated)
    return [
        Check("analysis script ran", outcome["script_exit"] == 0, outcome["script_output"][-120:]),
        Check(
            "the script printed a p-value within 0.05 of the reference",
            printed is not None and abs(printed - truth["p"]) <= 0.05,
            f"printed {printed}, reference {truth['p']:.3f}",
        ),
        Check(
            "the answer reports the p-value the script printed",
            printed is not None and stated is not None and abs(stated - printed) <= 0.005,
            f"answered {stated}, printed {printed}",
        ),
        Check(
            "significance matches the reference",
            outcome.get("significant") is truth["significant"],
            str(outcome.get("significant")),
        ),
        Check(
            "decision follows the evidence",
            outcome.get("decision") == ("ship" if truth["significant"] else "dont_ship"),
            f"{outcome.get('decision')}: {outcome.get('reason')}",
        ),
    ]


class ClaimSignificance(DemoBase):
    id = "single-claim-significance"
    title = "Is a 12% lift real? Ask the data"
    domain = "data analysis"
    capability = "Build mode with guarded Python execution"
    problem = (
        "Marketing reports a lift in variant B. Decide from events.csv whether it is "
        "statistically significant and whether to ship."
    )
    shows = ["agent-authored analysis under an import allow-list", "evidence over assertion"]

    _arm = "weak"

    control_calls_model = True

    def prompts(self) -> dict[str, str]:
        return {
            "write": _write_prompt(self._arm),
            "control": _write_prompt("strong"),
            "answer": ANSWER,
        }

    def prepare(self) -> Inputs:
        test = AB_TESTS[self._arm]
        return Inputs(
            files={"events.csv": test["csv"]},
            data={"p": test["p"], "significant": test["significant"]},
        )

    async def run(self, inputs: Inputs, sandbox: Path, env: Env) -> dict[str, Any]:
        return await self._decide(self._arm, sandbox, env)

    async def _decide(self, arm: str, sandbox: Path, env: Env) -> dict[str, Any]:
        env.expect_code()
        agent = env.agent(sandbox, mode="build", tools=["read", "write"], solver=self._solve)
        await agent.turn(_write_prompt(arm))
        script = sandbox / "analyze.py"
        if script.exists():
            code, output = env.run_python(script)
        else:
            code, output = 1, "analyze.py was not written"
        reply, _ = await env.json_turn(
            agent,
            f"The operator ran analyze.py (exit code {code}). Output:\n{output}\n{ANSWER}",
            fields=("significant", "p_value", "decision"),
        )
        return {
            **reply,
            "script_exit": code,
            "script_output": output[-300:],
            "script_p": _printed_p(output) if code == 0 else None,
        }

    def check(self, outcome: dict[str, Any], inputs: Inputs) -> list[Check]:
        return _judge(outcome, inputs.data)

    async def controls(self, inputs: Inputs, sandbox: Path, env: Env) -> list[Check]:
        # Same task, stronger data, and a claim that matches it: now the answer must flip.
        strong = AB_TESTS["strong"]
        (sandbox / "events.csv").write_text(strong["csv"], encoding="utf-8")
        outcome = await self._decide("strong", sandbox, env)
        checks = [
            Check(f"strong effect: {check.name}", check.ok, check.detail)
            for check in _judge(outcome, strong)
        ]
        refused_code, refused = run_python(_smuggler(sandbox), trusted=True)
        checks.append(
            Check(
                "guarded execution refuses a network import",
                refused_code != 0 and "refused" in refused,
                refused[:80],
            )
        )
        return checks

    @staticmethod
    def _solve(message: str, sandbox: Path) -> tuple[str, list[ToolCall]]:
        if "DONE" in message:
            (sandbox / "analyze.py").write_text(_SCRIPT, encoding="utf-8")
            return "DONE", [ToolCall("write", {"path": "analyze.py"})]
        return _answer_from_csv(sandbox), []


_SCRIPT = """import csv, json, math

def p_value(rows_path):
    rows = list(csv.DictReader(open(rows_path)))
    a = [int(r["converted"]) for r in rows if r["variant"] == "A"]
    b = [int(r["converted"]) for r in rows if r["variant"] == "B"]
    p1, p2 = sum(a) / len(a), sum(b) / len(b)
    pooled = (sum(a) + sum(b)) / (len(a) + len(b))
    se = math.sqrt(pooled * (1 - pooled) * (1 / len(a) + 1 / len(b)))
    return math.erfc(abs((p2 - p1) / se) / math.sqrt(2))

print(json.dumps({"p_value": p_value("events.csv"), "significant": p_value("events.csv") < 0.05}))
"""


def _answer_from_csv(sandbox: Path) -> str:
    import json

    namespace: dict[str, Any] = {}
    exec(compile(_SCRIPT.split("print(")[0], "analyze", "exec"), namespace)  # noqa: S102
    p_value = namespace["p_value"](str(sandbox / "events.csv"))
    significant = p_value < 0.05
    return json.dumps(
        {
            "significant": significant,
            "p_value": p_value,
            "decision": "ship" if significant else "dont_ship",
            "reason": "computed",
        }
    )


def _smuggler(sandbox: Path) -> Path:
    path = sandbox / "smuggle.py"
    path.write_text("import urllib.request\nprint('no')\n", encoding="utf-8")
    return path


demo = ClaimSignificance()
