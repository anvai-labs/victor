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

"""The preamble reports a section as evolved when its own agent serves it so."""

import pytest

from victor.agent.optimization_injector import BASELINE_CANDIDATE_HASH, OptimizationInjector
from victor.agent.prompting.builder import PromptBuilder
from victor.framework.preamble import PreambleManager


@pytest.mark.parametrize("bound", [True, False])
def test_evolved_status_follows_the_agents_injector(bound):
    injector = OptimizationInjector()
    if bound:
        injector.bind_prompt_candidate(
            section_name="GROUNDING_RULES",
            prompt_candidate_hash=BASELINE_CANDIDATE_HASH,
            provider="zai",
        )
    builder = PromptBuilder()
    builder.set_optimization_injector(injector)

    assert PreambleManager(builder)._is_section_evolved("GROUNDING_RULES") is bound
