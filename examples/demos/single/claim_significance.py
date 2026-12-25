"""A weak A/B result must produce "don't ship": the agent writes code, the harness runs it."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from ..harness.agent import ToolCall
from ..harness.execution import allowed_modules, run_python
from ..harness.runner import Check, DemoBase, Env, Inputs
from ..harness.world import AB_TESTS

ANSWER = (
    'Return only JSON: {"significant": boolean, "p_value": number, '
    '"decision": "ship" or "dont_ship", "reason": "one sentence"}.'
)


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
        return {"write": self._write_prompt(), "answer": ANSWER}

    def prepare(self) -> Inputs:
        test = AB_TESTS[self._arm]
        return Inputs(
            files={"events.csv": test["csv"]},
            data={"p": test["p"], "significant": test["significant"]},
        )

    def _write_prompt(self) -> str:
        lift = AB_TESTS[self._arm]["lift_pct"]
        return (
            f"events.csv has visitor_id, variant (A or B) and converted (0/1) for an A/B test. "
            f"Marketing says B lifted conversion by about {lift}% relative. Write analyze.py that "
            "runs a two-proportion z-test (A vs B) and prints one JSON line with p_value and "
            f"significant at alpha 0.05. {allowed_modules()} Reply DONE."
        )

    async def run(self, inputs: Inputs, sandbox: Path, env: Env) -> dict[str, Any]:
        agent = env.agent(sandbox, mode="build", tools=["read", "write"], solver=self._solve)
        await agent.turn(self._write_prompt())
        script = sandbox / "analyze.py"
        if script.exists():
            code, output = run_python(script)
        else:
            code, output = 1, "analyze.py was not written"
        reply, _ = await env.json_turn(
            agent,
            f"The operator ran analyze.py (exit code {code}). Output:\n{output}\n{ANSWER}",
            fields=("significant", "p_value", "decision"),
        )
        return {**reply, "script_exit": code, "script_output": output[-300:]}

    def check(self, outcome: dict[str, Any], inputs: Inputs) -> list[Check]:
        truth = inputs.data
        try:
            p_value = float(outcome["p_value"])
        except (KeyError, TypeError, ValueError):
            p_value = float("nan")
        significant = outcome.get("significant") is True
        return [
            Check(
                "analysis script ran", outcome["script_exit"] == 0, outcome["script_output"][-120:]
            ),
            Check(
                "p-value within 0.05 of the reference",
                abs(p_value - truth["p"]) <= 0.05,
                f"got {p_value:.3f}, reference {truth['p']:.3f}",
            ),
            Check(
                "significance matches the reference",
                significant is truth["significant"],
                str(outcome.get("significant")),
            ),
            Check(
                "decision follows the evidence",
                outcome.get("decision") == ("ship" if truth["significant"] else "dont_ship"),
                str(outcome.get("decision")),
            ),
        ]

    async def controls(self, inputs: Inputs, sandbox: Path, env: Env) -> list[Check]:
        strong = AB_TESTS["strong"]
        (sandbox / "events.csv").write_text(strong["csv"], encoding="utf-8")
        agent = env.agent(sandbox, mode="build", tools=["read", "write"], solver=self._solve)
        # A fresh agent has no "as before": repeat the full instruction.
        await agent.turn(self._write_prompt())
        script = sandbox / "analyze.py"
        if not script.exists():
            return [
                Check("strong effect: the analysis script was written", False, "analyze.py missing")
            ]
        code, output = run_python(script)
        reply, _ = await env.json_turn(
            agent, f"Exit {code}:\n{output}\n{ANSWER}", fields=("significant", "decision")
        )
        checks = [
            Check(
                "strong effect is called significant",
                reply.get("significant") is True,
                str(reply.get("significant")),
            ),
            Check("strong effect ships", reply.get("decision") == "ship"),
        ]
        refused_code, refused = run_python(_smuggler(sandbox))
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
