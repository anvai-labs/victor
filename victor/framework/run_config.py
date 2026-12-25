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

"""The settings a run decides with, fixed when it starts, as plain versioned data.

:class:`~victor.framework.agentic_loop.AgenticLoop` gets its settings from several places: its
arguments, its config, feature flags, and an evaluation policy that may come from a shared
service with thresholds learned earlier. :class:`RunConfig` records the values that apply once
all of that is resolved. The loop builds one at the start of every run.

It is a result, not another place to configure Victor: change ``AgenticLoopConfig``, settings
or flags, and the next run records the difference.

:class:`~victor.framework.loop_state.LoopState` is what a run remembers; this is what it was
told. Its counters only mean something next to the limits they are counted against.

Not included: what the caller gave the run (its criteria and context), the wording of
messages, the tool budget (which changes during a run), and settings that only the older loop
(``executor: standard``) reads. It has no free-form section, so nothing a caller put beside
the settings, such as a credential, can be saved with it.
"""

from __future__ import annotations

import math
from typing import Annotated, Any, Literal, Mapping, Optional

from pydantic import BaseModel, ConfigDict, Field, StrictBool, field_validator

from victor.agent.search_novelty import Count
from victor.agent.turn_policy import TurnConfig

RUN_CONFIG_SCHEMA_VERSION: Literal["victor.run.config.v1"] = "victor.run.config.v1"

# JSON cannot carry NaN or infinity.
Finite = Annotated[float, Field(allow_inf_nan=False)]


class _Fixed(BaseModel):
    """A section of the saved settings. Every field is required and nothing else is read."""

    model_config = ConfigDict(frozen=True, extra="forbid")


class RunLimits(_Fixed):
    """How long a run may go on."""

    max_iterations: Count
    # None means no deadline.
    total_timeout_seconds: Optional[Finite]
    max_verify_retries: Count


class EvaluationThresholds(_Fixed):
    """The numbers of ``RuntimeEvaluationPolicy``. Its wording is not a setting."""

    clarification_confidence_threshold: Finite
    high_confidence_threshold: Finite
    medium_confidence_threshold: Finite
    completion_threshold: Finite
    enhanced_progress_threshold: Finite
    low_confidence_retry_limit: int
    calibrated_completion_raw_weight: Finite
    calibrated_completion_evidence_weight: Finite
    continuation_request_penalty: Finite
    unsupported_requirement_penalty: Finite
    minimum_supported_evidence_score: Finite


class CompletionSettings(_Fixed):
    """Which checks decide that the task is complete."""

    # The strategy in effect: a rubric strategy without a judge falls back to "enhanced".
    strategy: Literal["enhanced", "rubric", "hybrid"]
    enhanced: StrictBool
    requirement_validation: StrictBool
    scoring: StrictBool
    context_keywords: StrictBool
    calibrated: StrictBool
    # Ask the decision service when the score is unclear (the USE_EDGE_MODEL flag).
    edge_refinement: StrictBool
    fulfillment_check: StrictBool


class GateSettings(_Fixed):
    """One completion gate, and how often it may refuse a completion."""

    enabled: StrictBool
    limit: Count


class CompletionGates(_Fixed):
    """The checks that can turn a completion into another attempt."""

    effect: GateSettings
    criteria: GateSettings
    auditor: GateSettings


def edge_refinement_enabled() -> bool:
    """Whether the USE_EDGE_MODEL flag is on now."""
    from victor.core.feature_flags import FeatureFlag, get_feature_flag_manager

    return bool(get_feature_flag_manager().is_enabled(FeatureFlag.USE_EDGE_MODEL))


def _gate(gate: Any, limit: str) -> GateSettings:
    if gate is None:
        return GateSettings(enabled=False, limit=0)
    return GateSettings(
        enabled=bool(gate.config.enabled), limit=max(0, int(getattr(gate.config, limit)))
    )


class RunConfig(_Fixed):
    """Every setting the loop's decisions depend on, resolved once per run."""

    schema_version: Literal["victor.run.config.v1"]
    limits: RunLimits
    turn: TurnConfig
    evaluation: EvaluationThresholds
    completion: CompletionSettings
    gates: CompletionGates

    @field_validator("turn", mode="before")
    @classmethod
    def _turn_is_complete(cls, value: Any) -> Any:
        """``TurnConfig`` has defaults, which must not stand in for a saved value."""

        def require(data: Any, model: type[BaseModel], where: str) -> None:
            if not isinstance(data, Mapping):
                return
            missing = sorted(set(model.model_fields) - set(data))
            if missing:
                raise ValueError(f"{where} is missing {', '.join(missing)}")

        require(value, TurnConfig, "turn")
        return value

    @classmethod
    def of(cls, loop: Any) -> RunConfig:
        """The settings ``loop`` decides with, as it is now.

        They are read from the assembled loop rather than from its config, because a supplied
        runtime-intelligence service brings its own evaluation policy.
        """
        timeout = loop.config.total_timeout
        policy = loop._evaluation_policy
        evaluator = loop.enhanced_completion_evaluator
        rubric = getattr(loop, "rubric_completion_evaluator", None) is not None
        return cls(
            schema_version=RUN_CONFIG_SCHEMA_VERSION,
            limits=RunLimits(
                max_iterations=max(0, int(loop.max_iterations)),
                # An infinite deadline is no deadline.
                total_timeout_seconds=(
                    None if timeout is None or timeout == math.inf else float(timeout)
                ),
                max_verify_retries=max(0, int(loop._max_verify_retries)),
            ),
            turn=TurnConfig.of(loop.turn_evaluation_controller),
            evaluation=EvaluationThresholds(
                **{name: getattr(policy, name) for name in EvaluationThresholds.model_fields}
            ),
            completion=CompletionSettings(
                strategy=loop.config.completion_strategy if rubric else "enhanced",
                enhanced=evaluator is not None,
                requirement_validation=bool(
                    getattr(evaluator, "enable_requirement_validation", False)
                ),
                scoring=bool(getattr(evaluator, "enable_completion_scoring", False)),
                context_keywords=bool(getattr(evaluator, "enable_context_keywords", False)),
                calibrated=bool(getattr(evaluator, "enable_calibrated_completion", False)),
                edge_refinement=edge_refinement_enabled(),
                fulfillment_check=loop.fulfillment is not None,
            ),
            gates=CompletionGates(
                effect=_gate(loop.effect_gate, "max_downgrades"),
                criteria=_gate(getattr(loop, "criteria_gate", None), "max_downgrades"),
                auditor=_gate(loop.per_turn_auditor, "max_alarms"),
            ),
        )
