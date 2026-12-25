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

"""Served prompt identities must survive from the runtime into the artifact.

The producer half of eval attribution: the adapter reads every
request the agent sends to build a per-task record, and the harness unions
those across tasks into ``observed_prompt_identities`` on the saved result.
"""

from types import SimpleNamespace

from victor.evaluation.harness import _collect_observed_prompt_identities


class TestHarnessAggregation:
    def _result(self, *per_task_identities):
        tasks = [
            SimpleNamespace(metadata={"prompt_identities": list(identities)})
            for identities in per_task_identities
        ]
        return SimpleNamespace(task_results=tasks)

    def test_unions_across_tasks(self):
        result = self._result(
            [{"prompt_candidate_hash": "h1", "section_name": "A", "provider": "zai"}],
            [{"prompt_candidate_hash": "h2", "section_name": "B", "provider": "zai"}],
        )
        observed = _collect_observed_prompt_identities(result)
        assert {o["prompt_candidate_hash"] for o in observed} == {"h1", "h2"}

    def test_same_identity_across_tasks_appears_once(self):
        entry = {"prompt_candidate_hash": "h1", "section_name": "A", "provider": "zai"}
        result = self._result([entry], [dict(entry)], [dict(entry)])
        assert len(_collect_observed_prompt_identities(result)) == 1

    def test_entries_without_a_hash_are_dropped(self):
        result = self._result(
            [{"prompt_candidate_hash": None, "section_name": "A"}, "not-a-dict"],
        )
        assert _collect_observed_prompt_identities(result) == []

    def test_tasks_without_metadata_are_tolerated(self):
        result = SimpleNamespace(
            task_results=[SimpleNamespace(metadata=None), SimpleNamespace(metadata={})]
        )
        assert _collect_observed_prompt_identities(result) == []

    def test_empty_run_yields_empty_list(self):
        assert _collect_observed_prompt_identities(SimpleNamespace(task_results=[])) == []
