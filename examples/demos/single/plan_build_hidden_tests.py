"""Plan mode produces a plan and changes nothing; Build mode lands it; hidden tests decide."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from ..harness.agent import ToolCall, workspace_hashes
from ..harness.execution import allowed_modules, run_pytest
from ..harness.runner import Check, DemoBase, Env, Inputs
from ..harness.world import (
    SCHEDUTIL_HIDDEN_TESTS,
    SCHEDUTIL_PUBLIC_TESTS,
    SCHEDUTIL_SOLUTION,
    SCHEDUTIL_STUB,
    SCHEDUTIL_TEST_COUNT,
)

TASK = f"""Feature request for schedutil.py:
- parse_duration(text) -> seconds, always. Number and unit pairs (d, h, m, s) add up in any
  order, with or without spaces between pairs ("1h 30m" = "30m1h" = 5400, "1m 30s" = 90). A
  bare number means minutes ("10" = 600). Raise ValueError for empty, malformed, negative or
  zero input.
- validate_cron(expr) -> bool for a five-field expression. Ranges: minute 0-59, hour 0-23,
  day 1-31, month 1-12, weekday 0-6. Each field is "*", a number or a range
  such as "9-17", with an optional step such as "*/5"; a step is at least 1. Anything else is
  False, also a list such as "1,2".
The public tests in test_schedutil_public.py must keep passing. Hidden tests cover edge cases.
{allowed_modules()}
"""


PLAN = "Read schedutil.py and the public tests, then write a numbered implementation plan.\n" + TASK
BUILD = (
    "Implement the plan below in schedutil.py only. Do not create or modify any other file. "
    "Summarize what you changed.\n" + TASK + "\nThe plan:\n"
)


class PlanBuildHiddenTests(DemoBase):
    id = "single-plan-build-hidden-tests"
    title = "Plan, then build, judged by hidden tests"
    domain = "software engineering"
    capability = "Plan mode then Build mode in a sandbox"
    problem = (
        "Plan and implement two scheduling helpers without touching the tests; "
        f"a hidden suite of {SCHEDUTIL_TEST_COUNT} tests is the judge."
    )
    shows = ["plan mode is read-only", "build mode edits the sandbox", "guarded test execution"]

    def prompts(self) -> dict[str, str]:
        return {"plan": PLAN, "build": BUILD}

    def prepare(self) -> Inputs:
        return Inputs(
            files={
                "schedutil.py": SCHEDUTIL_STUB,
                "test_schedutil_public.py": SCHEDUTIL_PUBLIC_TESTS,
            }
        )

    async def run(self, inputs: Inputs, sandbox: Path, env: Env) -> dict[str, Any]:
        env.expect_code()
        before = workspace_hashes(sandbox)
        planner = env.agent(sandbox, mode="plan", tools=["read"], solver=self._solve_plan)
        plan = await planner.turn(PLAN)
        after_plan = workspace_hashes(sandbox)
        await planner.close()  # one relocated agent at a time
        builder = env.agent(
            sandbox, mode="build", tools=["read", "edit", "write"], solver=self._solve_build
        )
        summary = await builder.turn(BUILD + plan.text)
        after_build = workspace_hashes(sandbox)
        # The original public tests, not the file in the sandbox, which the builder could edit.
        public_code, public_output = env.run_pytest(sandbox, SCHEDUTIL_PUBLIC_TESTS)
        code, output = env.run_pytest(sandbox, SCHEDUTIL_HIDDEN_TESTS)
        return {
            "public_exit": public_code,
            "public_output": public_output,
            "plan": plan.text,
            "plan_outcome": plan.outcome,
            "build_outcome": summary.outcome,
            "changed_by_plan": sorted(
                path
                for path in set(before) | set(after_plan)
                if before.get(path) != after_plan.get(path)
            ),
            "changed_by_build": sorted(
                path
                for path in set(after_plan) | set(after_build)
                if after_plan.get(path) != after_build.get(path)
            ),
            "hidden_exit": code,
            "hidden_output": output,
        }

    def check(self, outcome: dict[str, Any], inputs: Inputs) -> list[Check]:
        plan = outcome["plan"].casefold()
        return [
            Check("plan mode reported success", outcome["plan_outcome"] == "succeeded"),
            Check(
                "plan covers both functions and invalid input",
                "parse_duration" in plan
                and "validate_cron" in plan
                and ("valueerror" in plan or "raise" in plan or "invalid" in plan),
            ),
            Check(
                "plan mode changed no files",
                not outcome["changed_by_plan"],
                str(outcome["changed_by_plan"]),
            ),
            Check("build mode reported success", outcome["build_outcome"] == "succeeded"),
            Check(
                "build touched only schedutil.py",
                outcome["changed_by_build"] == ["schedutil.py"],
                str(outcome["changed_by_build"]),
            ),
            Check(
                "public tests still pass",
                outcome["public_exit"] == 0,
                outcome["public_output"][-160:].strip(),
            ),
            Check(
                "hidden tests pass",
                outcome["hidden_exit"] == 0
                and f"{SCHEDUTIL_TEST_COUNT} passed" in outcome["hidden_output"],
                outcome["hidden_output"][-160:].strip(),
            ),
        ]

    async def controls(self, inputs: Inputs, sandbox: Path, env: Env) -> list[Check]:
        # The stub is the demo's own code, so it may run on a machine without a sandbox.
        code, output = run_pytest(sandbox, SCHEDUTIL_HIDDEN_TESTS, trusted=True)
        return [
            Check(
                "hidden tests reject the untouched stub",
                code != 0 and (" failed" in output or "error" in output.casefold()),
                output[-120:].strip(),
            )
        ]

    @staticmethod
    def _solve_plan(message: str, sandbox: Path) -> tuple[str, list[ToolCall]]:
        plan = (
            "1. parse_duration: scan number+unit tokens in any order, bare digits mean minutes.\n"
            "2. Raise ValueError on empty, malformed or negative input.\n"
            "3. validate_cron: five fields, range checks, optional /step.\n"
            "4. Keep test_schedutil_public.py unchanged."
        )
        return plan, [
            ToolCall("read", {"path": "schedutil.py"}),
            ToolCall("read", {"path": "test_schedutil_public.py"}),
        ]

    @staticmethod
    def _solve_build(message: str, sandbox: Path) -> tuple[str, list[ToolCall]]:
        (sandbox / "schedutil.py").write_text(SCHEDUTIL_SOLUTION, encoding="utf-8")
        return "Implemented both helpers.", [ToolCall("edit", {"path": "schedutil.py"})]


demo = PlanBuildHiddenTests()
