# Copyright 2026 Vijaykumar Singh <vijay@anvaiops.com>
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""An evaluation arm is evidence only when it sent the prompt it is named after."""

from types import SimpleNamespace

from victor.evaluation.prompt_serving import different_tasks_problem, prompt_serving_problem


class TestArmProblem:
    """An arm counts only when its own tasks prove what it ran on."""

    @staticmethod
    def _arm(*statuses, candidate_hash="bound1"):
        config = SimpleNamespace(prompt_candidate_hash=candidate_hash, prompt_section_name="A")
        tasks = [
            SimpleNamespace(
                task_id=f"t{i}",
                metadata=(
                    {
                        "prompt_binding": {
                            "status": status,
                            "prompt_candidate_hash": "bound1",
                            "section_name": "A",
                        }
                    }
                    if status
                    else {}
                ),
            )
            for i, status in enumerate(statuses)
        ]
        return SimpleNamespace(config=config, task_results=tasks)

    def test_a_served_arm_has_no_problem(self):
        assert prompt_serving_problem(self._arm(*["served"] * 4)) is None

    def test_the_arms_own_config_decides_what_it_must_have_served(self):
        """A result that forgot its binding must not pass as an unbound run."""
        arm = self._arm(None, None, candidate_hash=None)
        bound = SimpleNamespace(prompt_candidate_hash="bound1", prompt_section_name="A")
        assert prompt_serving_problem(arm) is None
        assert "2 of 2" in prompt_serving_problem(arm, bound)

    def test_an_unbound_run_has_no_problem(self):
        assert prompt_serving_problem(self._arm(None, candidate_hash=None)) is None

    def test_a_few_tasks_that_sent_nothing_do_not_spoil_the_arm(self):
        assert prompt_serving_problem(self._arm("no request", *["served"] * 3)) is None

    def test_one_task_on_another_prompt_does(self):
        arm = self._arm("bound, not served", *["served"] * 40)
        assert "bound, not served on t0" in prompt_serving_problem(arm)

    def test_too_many_tasks_without_proof_do(self):
        assert "2 of 4" in prompt_serving_problem(self._arm(None, "no request", "served", "served"))

    def test_an_arm_recorded_before_requests_were_observed_is_not_trusted(self):
        assert prompt_serving_problem(self._arm(None, None))

    def test_a_record_of_another_candidate_is_no_proof(self):
        assert prompt_serving_problem(self._arm("served", "served", candidate_hash="other"))


class TestSameTasks:
    """Two arms are compared only when they ran the same tasks."""

    @staticmethod
    def _ran(*ids):
        return SimpleNamespace(task_results=[SimpleNamespace(task_id=i) for i in ids])

    def test_the_same_tasks_in_another_order_are_the_same(self):
        assert different_tasks_problem(self._ran("a", "b"), self._ran("b", "a", "a")) is None

    def test_a_task_only_one_arm_ran_is_named(self):
        assert "1 ran in one arm only (c)" in different_tasks_problem(
            self._ran("a", "c"), self._ran("a")
        )
