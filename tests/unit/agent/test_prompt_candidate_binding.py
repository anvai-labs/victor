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

"""What an agent's requests carried is read from the requests, not the configuration.

Binding to a real agent is covered in
``tests/unit/evaluation/test_prompt_candidate_serving.py``.
"""

from types import SimpleNamespace

import pytest

from victor.agent.optimization_injector import OptimizationInjector
from victor.agent.prompt_candidate_binding import (
    BINDING_NO_REQUEST,
    BINDING_NOT_SERVED,
    BINDING_SERVED,
    ServedPromptObserver,
    shipped_section_text,
)


def _payload(section, candidate_hash="h1", text=None):
    return {
        "text": text or f"text of {candidate_hash}",
        "provider": "zai",
        "prompt_candidate_hash": candidate_hash,
        "section_name": section,
        "strategy_name": "gepa",
        "source": "candidate",
    }


def _request(*prompts):
    roles = ["system"] + ["user"] * (len(prompts) - 1)
    return [SimpleNamespace(role=r, content=c) for r, c in zip(roles, prompts)]


class TestObservation:
    """What the artifact names was read from a request, never from the configuration."""

    SECTION = "GROUNDING_RULES"

    def _observer(self, *resolved, binding=None):
        injector = OptimizationInjector()
        for payload in resolved:
            injector._remember(payload)
        return ServedPromptObserver(injector, binding)

    def test_accumulates_across_requests_without_duplicates(self):
        observer = self._observer(_payload("A", "h1"), _payload("B", "h2"))
        for _ in range(3):
            observer.observe(_request("system with text of h1"))
        observer.observe(_request("system", "prefix with text of h2"))
        assert [i["prompt_candidate_hash"] for i in observer.served_identities()] == ["h1", "h2"]

    def test_a_candidate_that_was_chosen_but_not_sent_is_not_named(self):
        observer = self._observer(_payload("A", "h1"))
        observer.observe(_request("a prompt without it"))
        assert observer.served_identities() == []

    def test_text_in_tool_output_or_a_reply_is_not_a_prompt(self):
        observer = self._observer(_payload("A", "h1"))
        observer.observe(
            [SimpleNamespace(role=r, content="text of h1") for r in ("tool", "assistant")]
        )
        assert observer.served_identities() == []

    def test_the_bound_candidate_is_reported_served(self):
        binding = _payload(self.SECTION, "bound1")
        observer = self._observer(binding=binding)
        observer.observe(_request("start\ntext of bound1\nend"))
        assert observer.binding_report()["status"] == BINDING_SERVED
        assert observer.served_identities()[0]["prompt_candidate_hash"] == "bound1"

    @pytest.mark.parametrize(
        "prompt, reason",
        [
            ("nothing of the section", "neither the bound nor the shipped"),
            ("text of bound1 and again text of bound1", "appears 2 times"),
            (f"text of bound1 {shipped_section_text('GROUNDING_RULES')}", "still there"),
            (shipped_section_text("GROUNDING_RULES"), "appears 0 times"),
        ],
    )
    def test_a_binding_that_did_not_arrive_is_reported_not_served(self, prompt, reason):
        observer = self._observer(binding=_payload(self.SECTION, "bound1"))
        observer.observe(_request(prompt))
        report = observer.binding_report()
        assert report["status"] == BINDING_NOT_SERVED
        assert reason in report["reason"]
        assert observer.served_identities() == []

    def test_one_bad_request_spoils_the_task(self):
        observer = self._observer(binding=_payload(self.SECTION, "bound1"))
        observer.observe(_request("text of bound1"))
        observer.observe(_request(shipped_section_text(self.SECTION)))
        assert observer.binding_report()["status"] == BINDING_NOT_SERVED

    def test_a_request_that_lost_the_section_spoils_the_task(self):
        observer = self._observer(binding=_payload(self.SECTION, "bound1"))
        observer.observe(_request("text of bound1"))
        observer.observe(_request("You are a code analyst."))
        report = observer.binding_report()
        assert report["status"] == BINDING_NOT_SERVED
        assert "neither" in report["reason"]

    def test_a_request_without_a_system_prompt_is_counted_as_auxiliary(self):
        """Planning asks for its summary in one user message, as a plain dict."""
        observer = self._observer(binding=_payload(self.SECTION, "bound1"))
        observer.observe(_request("text of bound1"))
        observer.observe([{"role": "user", "content": "Summarise the plan."}])
        report = observer.binding_report()
        assert report["status"] == BINDING_SERVED
        assert (report["requests"], report["auxiliary_requests"]) == (2, 1)

    def test_auxiliary_requests_alone_prove_nothing(self):
        observer = self._observer(binding=_payload(self.SECTION, "bound1"))
        observer.observe([{"role": "user", "content": "Summarise the plan."}])
        report = observer.binding_report()
        assert (report["status"], report["reason"]) == (
            BINDING_NOT_SERVED,
            "no request carried the bound text",
        )

    def test_a_parent_inside_its_child_is_not_credited(self):
        parent, child = _payload("A", "p", "RULE A"), _payload("A", "c", "RULE A\nRULE B")
        observer = self._observer(parent, child)
        observer.observe(_request("x RULE A\nRULE B y"))
        assert [i["prompt_candidate_hash"] for i in observer.served_identities()] == ["c"]

        bound = self._observer(parent, binding={**child, "section_name": self.SECTION})
        bound.observe(_request("x RULE A\nRULE B y"))
        assert [i["prompt_candidate_hash"] for i in bound.served_identities()] == ["c"]

        observer.observe(_request("RULE A alone"))
        assert {i["prompt_candidate_hash"] for i in observer.served_identities()} == {"p", "c"}

    def test_without_a_request_there_is_nothing_to_report_as_served(self):
        observer = self._observer(binding=_payload(self.SECTION, "bound1"))
        assert observer.binding_report()["status"] == BINDING_NO_REQUEST

    def test_reset_starts_a_new_record(self):
        observer = self._observer(binding=_payload(self.SECTION, "bound1"))
        observer.observe(_request("text of bound1"))
        observer.reset()
        assert observer.served_identities() == []
        assert observer.binding_report()["status"] == BINDING_NO_REQUEST
