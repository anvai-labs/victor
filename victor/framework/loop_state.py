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

"""What the loop itself remembers about a run between its turns, as plain versioned data.

:class:`AgenticLoop` keeps the memory of a run in several places: the turn decision
(:class:`~victor.agent.turn_policy.TurnState`), three completion gates, the criteria builder
and a few counters of its own. :class:`LoopState` holds all of those, so a run can be saved
between two turns and continued later, in another process or by the shared core.

    saved = loop.snapshot_loop_state()          # LoopState
    text = saved.model_dump_json()
    loop.restore_loop_state(LoopState.model_validate_json(text))

A new run and a run continued from an empty state start the same way: the loop's per-run
reset is a restore of :meth:`LoopState.empty`.

Not included: the run's state, the dictionary the loop is given and adds to. Three of the
keys it adds are the framework's own and still need a typed home: ``low_confidence_retries``
(a bounded retry budget, which a continued run would start over), ``_successful_tool_evidence``
and ``degradation_events``. The other keys are named by the caller and filled from tool
results, such as collected criteria entries and completion markers. A run continued from
:class:`LoopState` alone therefore needs its state as well to decide exactly as the
original did.

:class:`LoopState` holds file names, shell commands, tool errors and the previous assistant
answer word for word, which may include secrets. Filter it before writing it anywhere a turn
record would be filtered.
"""

from __future__ import annotations

from typing import Annotated, List, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field

from victor.agent.search_novelty import Count
from victor.agent.turn_policy import CriteriaBuilderHistory, TurnState
from victor.framework.criteria_gate import CriteriaGateHistory
from victor.framework.effect_gate import EffectGateHistory, EffectLedgerHistory
from victor.framework.per_turn_auditor import PerTurnAuditorHistory

LOOP_STATE_SCHEMA_VERSION: Literal["victor.loop.state.v1"] = "victor.loop.state.v1"

# An evaluation score. A value that JSON cannot carry (NaN or infinity) is refused when the
# state is saved, not when the saved state is read back.
Score = Annotated[float, Field(allow_inf_nan=False)]


class _Part(BaseModel):
    """A section of the saved loop state. Every field is required and nothing else is read."""

    model_config = ConfigDict(extra="forbid")


class LoopCounters(_Part):
    """The counters the loop keeps outside the gates."""

    # Every evaluation score, for the adaptive plateau and extension check and the run report.
    progress_scores: List[Score] = Field(default_factory=list)
    # The scores the backslide guard reads to compare a turn with the one before it.
    score_history: List[Score] = Field(default_factory=list)
    # Verification retries spent, bounded by the loop's ``max_verify_retries``.
    verify_retries: Count = 0
    # The diagnostics last injected into the conversation, so only newer ones are injected again.
    last_lsp_signature: Optional[str] = None


class LoopState(_Part):
    """Everything the loop itself remembers about a run, as plain versioned data.

    Every part is required: a missing version or section is refused rather than read as an
    empty memory. Thresholds and other configuration are not part of it; a loop that restores
    a state keeps its own. A dictionary or JSON text is validated when it is restored; a
    :class:`LoopState` object is trusted as it is.
    """

    schema_version: Literal["victor.loop.state.v1"]
    turn: TurnState
    effect_gate: EffectGateHistory
    criteria_gate: CriteriaGateHistory
    per_turn_auditor: PerTurnAuditorHistory
    criteria_builder: CriteriaBuilderHistory
    counters: LoopCounters

    @classmethod
    def empty(cls) -> LoopState:
        """The memory of a run that has not started."""
        return cls(
            schema_version=LOOP_STATE_SCHEMA_VERSION,
            turn=TurnState.empty(),
            effect_gate=EffectGateHistory(ledger=EffectLedgerHistory()),
            criteria_gate=CriteriaGateHistory(),
            per_turn_auditor=PerTurnAuditorHistory(),
            criteria_builder=CriteriaBuilderHistory(),
            counters=LoopCounters(),
        )
