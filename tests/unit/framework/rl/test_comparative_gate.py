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

"""Approval must mean "better than the prompt we ship", not "cleared 50%".

The old gate compared a candidate's absolute pass rate to a fixed threshold, so
it approved candidates that were *worse* than the seed whenever the benchmark
was easy, and rejected ones that beat the seed whenever it was hard. Neither
outcome is about the candidate.
"""

import sqlite3

import pytest

from victor.agent.optimization_injector import BASELINE_CANDIDATE_HASH
from victor.evaluation.harness import (
    PromptCandidateEvaluationRun,
    PromptCandidateEvaluationSpec,
    PromptCandidateEvaluationSuiteResult,
)
from victor.evaluation.protocol import (
    BenchmarkFailureCategory,
    BenchmarkType,
    EvaluationConfig,
    EvaluationResult,
    TaskResult,
    TaskStatus,
)
from victor.framework.rl.learners.prompt_optimizer import (
    PromptCandidate,
    PromptOptimizerLearner,
)

SECTION = "COMPLETION_GUIDANCE"
PROVIDER = "zai"


def served(candidate_hash: str, section: str = SECTION) -> dict:
    """Task metadata of a request that carried the bound candidate."""
    return {
        "prompt_binding": {
            "status": "served",
            "prompt_candidate_hash": candidate_hash,
            "section_name": section,
        }
    }


def base_config() -> EvaluationConfig:
    return EvaluationConfig(benchmark=BenchmarkType.HUMAN_EVAL, model="glm-5.2", provider=PROVIDER)


def make_arm(candidate_hash: str, outcomes: list[bool]) -> PromptCandidateEvaluationRun:
    """One arm over tasks task-0..N, passing where ``outcomes`` is True."""
    config = EvaluationConfig(
        benchmark=BenchmarkType.HUMAN_EVAL,
        model="glm-5.2",
        provider=PROVIDER,
        prompt_candidate_hash=candidate_hash,
        prompt_section_name=SECTION,
    )
    return PromptCandidateEvaluationRun(
        spec=PromptCandidateEvaluationSpec(
            section_name=SECTION, prompt_candidate_hash=candidate_hash, provider=PROVIDER
        ),
        config=config,
        result=EvaluationResult(
            config=config,
            task_results=[
                TaskResult(
                    task_id=f"task-{i}",
                    status=TaskStatus.PASSED if ok else TaskStatus.FAILED,
                    metadata=served(candidate_hash),
                )
                for i, ok in enumerate(outcomes)
            ],
        ),
        label=f"{SECTION}:{candidate_hash}",
    )


def suite(*arms: PromptCandidateEvaluationRun) -> PromptCandidateEvaluationSuiteResult:
    return PromptCandidateEvaluationSuiteResult(base_config=base_config(), runs=list(arms))


def outcomes(pattern: str) -> list[bool]:
    """'PPFF' -> [True, True, False, False]. Keeps the arms readable."""
    return [ch == "P" for ch in pattern]


@pytest.fixture
def learner():
    """A learner that already knows the candidate hashes the arms will name.

    ``sync_evaluation_suite`` only approves a candidate it can record against, so
    an arm for an unknown hash is dropped before any gate runs.
    """
    conn = sqlite3.connect(":memory:")
    try:
        learner = PromptOptimizerLearner(name="test", db_connection=conn)
        learner._candidates[learner._candidate_key(SECTION, PROVIDER)] = [
            PromptCandidate(
                section_name=SECTION,
                provider=PROVIDER,
                text=f"candidate {name}",
                text_hash=name,
                generation=1,
                parent_hash="seed",
                requires_benchmark=True,
            )
            for name in ("cand-worse", "cand-better", "cand-marginal", "cand-tied", "cand-a")
        ]
        yield learner
    finally:
        conn.close()


class TestTheGateIsComparative:
    def test_a_winner_worse_than_the_seed_is_rejected_however_high_its_rate(self, learner):
        """The failure the absolute threshold could not see.

        The candidate passes 60% — comfortably over a 0.5 bar — while losing to
        the seed on the same tasks. The old gate approved exactly this.
        """
        baseline = make_arm(BASELINE_CANDIDATE_HASH, outcomes("PPPPPPPPFF"))
        weaker = make_arm("cand-worse", outcomes("PPPPPPFFFF"))

        result = learner.sync_evaluation_suite(suite(baseline, weaker))

        decision = result.decisions[0]
        assert decision.score == pytest.approx(0.6), "clears the old absolute bar"
        assert decision.paired_contrast.effect == -2
        assert decision.passed is False
        assert result.approved_prompt_candidate_hash is None

    def test_a_candidate_that_beats_the_seed_on_shared_tasks_is_approved(self, learner):
        baseline = make_arm(BASELINE_CANDIDATE_HASH, outcomes("PFFFFFFFFF"))
        better = make_arm("cand-better", outcomes("PPPPPPPFFF"))

        result = learner.sync_evaluation_suite(suite(baseline, better))

        decision = result.decisions[0]
        assert decision.paired_contrast.effect == 6
        assert decision.passed is True
        assert result.approved_prompt_candidate_hash == "cand-better"

    @pytest.mark.parametrize(
        "won, lost, approved",
        [
            (1, 0, False),
            (4, 0, False),
            (5, 0, True),  # one-sided p = 1/32
            (8, 6, False),
            (9, 5, False),  # a lead of one standard deviation, which used to pass
            (10, 4, False),  # p = 0.09, likewise
            (11, 3, True),  # p = 0.029
        ],
    )
    def test_the_lead_must_be_beyond_luck(self, learner, won, lost, approved):
        baseline = make_arm(BASELINE_CANDIDATE_HASH, [False] * won + [True] * lost)
        candidate = make_arm("cand-marginal", [True] * won + [False] * lost)

        result = learner.sync_evaluation_suite(suite(baseline, candidate))

        assert result.decisions[0].passed is approved
        assert (result.approved_prompt_candidate_hash == "cand-marginal") is approved

    def test_the_best_of_several_arms_needs_a_clearer_win(self, learner):
        """Five wins to none is luck often enough when four candidates try for it."""
        baseline = make_arm(BASELINE_CANDIDATE_HASH, [False] * 7)
        lucky = make_arm("cand-better", [True] * 5 + [False] * 2)
        others = [make_arm(h, [False] * 7) for h in ("cand-worse", "cand-tied", "cand-a")]

        assert (
            not learner.sync_evaluation_suite(suite(baseline, lucky, *others)).decisions[0].passed
        )

        clear = make_arm("cand-better", [True] * 7)
        assert learner.sync_evaluation_suite(suite(baseline, clear, *others)).decisions[0].passed

    def test_a_tie_does_not_pass(self, learner):
        baseline = make_arm(BASELINE_CANDIDATE_HASH, outcomes("PPFFPPFF"))
        tied = make_arm("cand-tied", outcomes("PPFFFFPP"))

        result = learner.sync_evaluation_suite(suite(baseline, tied))

        assert result.decisions[0].paired_contrast.effect == 0
        assert result.decisions[0].passed is False


def _error(task):
    task.status, task.error_message = TaskStatus.ERROR, "docker: image pull failed"


def _environment(task):
    task.status = TaskStatus.FAILED
    task.failure_category = BenchmarkFailureCategory.ENVIRONMENT_ERROR


def _throttle(task):
    task.status, task.error_message = TaskStatus.FAILED, "429 rate limit exceeded"


def _no_proof(task):
    task.metadata = {}


class TestATaskWithoutAVerdictCannotHelpTheCandidate:
    @pytest.mark.parametrize("breakage", [_error, _environment, _throttle])
    def test_tasks_the_baseline_never_finished_are_not_wins(self, learner, breakage):
        baseline = make_arm(BASELINE_CANDIDATE_HASH, outcomes("F" * 8 + "P" * 12))
        for task in baseline.result.task_results[:8]:
            breakage(task)

        result = learner.sync_evaluation_suite(
            suite(baseline, make_arm("cand-better", outcomes("P" * 20)))
        )

        contrast = result.decisions[0].paired_contrast
        assert (contrast.variant_only_pass, contrast.omitted) == (0, 8)
        assert result.approved_prompt_candidate_hash is None

    @pytest.mark.parametrize("breakage", [_error, _throttle, _no_proof])
    def test_a_candidate_cannot_win_by_dropping_its_losses(self, learner, breakage):
        baseline = make_arm(BASELINE_CANDIDATE_HASH, outcomes("F" * 5 + "P" * 95))
        candidate = make_arm("cand-better", outcomes("P" * 76 + "F" * 24))
        for task in candidate.result.task_results[76:]:
            breakage(task)

        result = learner.sync_evaluation_suite(suite(baseline, candidate))

        contrast = result.decisions[0].paired_contrast
        assert (contrast.variant_only_pass, contrast.baseline_only_pass) == (5, 0)
        assert contrast.one_sided_p < 0.05 < contrast.worst_case_p
        assert result.approved_prompt_candidate_hash is None

    def test_a_win_that_survives_the_worst_case_is_approved(self, learner):
        baseline = make_arm(BASELINE_CANDIDATE_HASH, outcomes("F" * 12 + "P" * 8))
        candidate = make_arm("cand-better", outcomes("P" * 20))
        _error(candidate.result.task_results[-1])

        result = learner.sync_evaluation_suite(suite(baseline, candidate))

        assert result.decisions[0].paired_contrast.omitted == 1
        assert result.approved_prompt_candidate_hash == "cand-better"

    def test_running_out_of_time_is_a_verdict(self, learner):
        baseline = make_arm(BASELINE_CANDIDATE_HASH, outcomes("P" * 10))
        candidate = make_arm("cand-worse", outcomes("F" * 10))
        for task in candidate.result.task_results:
            task.status = TaskStatus.TIMEOUT

        result = learner.sync_evaluation_suite(suite(baseline, candidate))

        assert result.decisions[0].paired_contrast.baseline_only_pass == 10


class TestAnApprovalCanBeLost:
    @staticmethod
    def _stored(learner):
        return learner.get_candidate(
            section_name=SECTION, provider=PROVIDER, text_hash="cand-better"
        )

    def _measure(self, learner, seed: str, candidate: str, *others):
        return learner.sync_evaluation_suite(
            suite(
                make_arm(BASELINE_CANDIDATE_HASH, outcomes(seed)),
                make_arm("cand-better", outcomes(candidate)),
                *others,
            )
        )

    def test_a_later_clear_loss_withdraws_it(self, learner):
        self._measure(learner, "F" * 10, "P" * 10)
        assert self._stored(learner).benchmark_passed is True
        self._stored(learner).is_active = True

        result = self._measure(learner, "P" * 10, "F" * 10, make_arm("cand-a", [True] * 10))

        assert self._stored(learner).benchmark_passed is False
        assert self._stored(learner).is_active is False
        assert [d.worse for d in result.decisions] == [False, True]
        assert result.to_dict()["decisions"][1]["worse"] is True

    @pytest.mark.parametrize("seed, candidate", [("PPPPFF", "FFFFPP"), ("PPPP", "FFFF")])
    def test_a_loss_that_luck_explains_does_not(self, learner, seed, candidate):
        self._measure(learner, "F" * 10, "P" * 10)

        self._measure(learner, seed, candidate)

        assert self._stored(learner).benchmark_passed is True

    def test_a_loss_without_a_baseline_says_nothing(self, learner):
        self._measure(learner, "F" * 10, "P" * 10)
        learner.sync_evaluation_suite(suite(make_arm("cand-better", [False] * 20)))
        assert self._stored(learner).benchmark_passed is True


class TestOnlyAServedArmIsEvidence:
    """An arm is named after a prompt; its requests say whether it ran that prompt."""

    @staticmethod
    def unserve(arm, status="bound, not served"):
        for task in arm.result.task_results:
            task.metadata = {
                "prompt_binding": {**task.metadata["prompt_binding"], "status": status}
            }
        return arm

    def test_a_winner_that_was_not_served_is_neither_recorded_nor_approved(self, learner):
        baseline = make_arm(BASELINE_CANDIDATE_HASH, outcomes("PFFFFFFFFF"))
        better = self.unserve(make_arm("cand-better", outcomes("PPPPPPPPPP")))

        result = learner.sync_evaluation_suite(suite(baseline, better))

        assert result.decisions == []
        assert result.approved_prompt_candidate_hash is None
        stored = learner.get_candidate(
            section_name=SECTION, provider=PROVIDER, text_hash="cand-better"
        )
        assert stored.benchmark_runs == 0

    def test_a_seed_that_was_not_served_is_no_reference(self, learner):
        baseline = self.unserve(make_arm(BASELINE_CANDIDATE_HASH, outcomes("PFFFFFFFFF")))
        better = make_arm("cand-better", outcomes("PPPPPPPPPP"))

        result = learner.sync_evaluation_suite(suite(baseline, better))

        assert result.decisions == []

    def test_an_arm_without_a_record_is_not_trusted(self, learner):
        baseline = make_arm(BASELINE_CANDIDATE_HASH, outcomes("PFFFFFFFFF"))
        better = make_arm("cand-better", outcomes("PPPPPPPPPP"))
        for task in better.result.task_results:
            task.metadata = {}

        result = learner.sync_evaluation_suite(suite(baseline, better))

        assert result.decisions == []


class TestTheBaselineIsNeverACandidate:
    def test_the_seed_is_not_ranked_scored_or_approved(self, learner):
        """Ranking the referent alongside the arms lets it win its own experiment."""
        baseline = make_arm(BASELINE_CANDIDATE_HASH, outcomes("PPPPPPPPPP"))
        candidate = make_arm("cand-a", outcomes("PPPPPFFFFF"))

        result = learner.sync_evaluation_suite(suite(baseline, candidate))

        hashes = [d.prompt_candidate_hash for d in result.decisions]
        assert BASELINE_CANDIDATE_HASH not in hashes
        assert result.best_prompt_candidate_hash == "cand-a"
        assert result.promoted_prompt_candidate_hash is None

    def test_a_suite_of_only_a_baseline_decides_nothing(self, learner):
        result = learner.sync_evaluation_suite(suite(make_arm(BASELINE_CANDIDATE_HASH, [True])))
        assert result.decisions == []
        assert result.approved_prompt_candidate_hash is None


class TestWithoutABaseline:
    def test_nothing_is_approved_and_the_log_says_why(self, learner, caplog):
        """A perfect score still does not say the candidate is better than the seed."""
        candidate = make_arm("cand-a", outcomes("PPPPPPPPPP"))

        with caplog.at_level("WARNING"):
            result = learner.sync_evaluation_suite(suite(candidate), min_pass_rate=0.0)

        assert result.decisions[0].recorded is True
        assert result.decisions[0].paired_contrast is None
        assert result.decisions[0].passed is False
        assert result.approved_prompt_candidate_hash is None
        assert "no baseline arm" in caplog.text
        assert "--include-baseline" in caplog.text


class TestReporting:
    def test_the_contrast_reaches_the_serialized_output(self, learner):
        baseline = make_arm(BASELINE_CANDIDATE_HASH, outcomes("PFFFFFFFFF"))
        better = make_arm("cand-better", outcomes("PPPPPPPFFF"))

        payload = learner.sync_evaluation_suite(suite(baseline, better)).to_dict()

        contrast = payload["decisions"][0]["paired_contrast"]
        assert contrast["effect"] == 6
        assert contrast["n_paired"] == 10
        assert "mcnemar_p" in contrast
        assert contrast["one_sided_p"] == pytest.approx(1 / 64)

    def test_a_run_without_a_contrast_serializes_as_null(self, learner):
        payload = learner.sync_evaluation_suite(suite(make_arm("cand-a", [True]))).to_dict()
        assert payload["decisions"][0]["paired_contrast"] is None


class TestAnAbortedArmIsNotRecorded:
    """Recording a throttled arm is worse than recording nothing.

    A candidate nobody evaluated acquired "failed benchmark (0.00 over 1 runs)",
    which every later audit, promotion check, and Thompson draw then treats as a
    real measurement. The arm posted 0/24 in 128 seconds because the provider
    had stopped answering, not because the prompt was bad.
    """

    @staticmethod
    def throttled_arm(candidate_hash: str, n: int = 10):
        config = EvaluationConfig(
            benchmark=BenchmarkType.HUMAN_EVAL,
            model="kimi-k3",
            provider=PROVIDER,
            prompt_candidate_hash=candidate_hash,
            prompt_section_name=SECTION,
        )
        return PromptCandidateEvaluationRun(
            spec=PromptCandidateEvaluationSpec(
                section_name=SECTION, prompt_candidate_hash=candidate_hash, provider=PROVIDER
            ),
            config=config,
            result=EvaluationResult(
                config=config,
                task_results=[
                    TaskResult(
                        task_id=f"task-{i}",
                        status=TaskStatus.FAILED,
                        error_message="rate limited (429) (provider=moonshot)",
                    )
                    for i in range(n)
                ],
            ),
            label=f"{SECTION}:{candidate_hash}",
        )

    def test_it_is_skipped_rather_than_scored_zero(self, learner, caplog):
        baseline = make_arm(BASELINE_CANDIDATE_HASH, outcomes("PPPPPPPPPP"))

        with caplog.at_level("WARNING"):
            result = learner.sync_evaluation_suite(suite(baseline, self.throttled_arm("cand-a")))

        assert result.decisions == [], "an untested arm must not become a decision"
        assert "never evaluated" in caplog.text
        assert "rate-limited" in caplog.text

    def test_a_healthy_arm_beside_a_throttled_one_still_counts(self, learner):
        baseline = make_arm(BASELINE_CANDIDATE_HASH, outcomes("PFFFFFFFFF"))
        good = make_arm("cand-better", outcomes("PPPPPPPFFF"))

        result = learner.sync_evaluation_suite(
            suite(baseline, good, self.throttled_arm("cand-worse"))
        )

        recorded = [d.prompt_candidate_hash for d in result.decisions]
        assert recorded == ["cand-better"]
        assert result.approved_prompt_candidate_hash == "cand-better"

    def test_a_few_throttled_tasks_do_not_discard_the_arm(self, learner):
        """Only a dominated arm is aborted; stragglers just drop their pairs."""
        baseline = make_arm(BASELINE_CANDIDATE_HASH, outcomes("PFFFFFFFFF"))
        mostly_fine = make_arm("cand-better", outcomes("PPPPPPPFFF"))
        mostly_fine.result.task_results[-1] = TaskResult(
            task_id="task-9", status=TaskStatus.FAILED, error_message="rate limited (429)"
        )

        result = learner.sync_evaluation_suite(suite(baseline, mostly_fine))

        assert [d.prompt_candidate_hash for d in result.decisions] == ["cand-better"]
        assert result.decisions[0].paired_contrast.n_paired == 9


class TestCrossProviderRecording:
    """A candidate evolved under one provider but measured under another must
    still be recordable.

    Serving already resolves this: ``optimization_injector`` falls back to
    ``find_candidate_any_provider`` so the candidate's *text* is injected when
    the run's provider differs from where it was evolved. Recording used
    ``_find_candidate`` with no such fallback, so a cross-provider run that
    cleared the gate reported ``recorded=False`` and was silently dropped —
    ``decision.passed = passed AND recorded``. In practice every candidate is
    measured cross-provider (evolved under whichever provider had quota,
    benchmarked under whichever has it now), so this discarded every real
    result. An n=60 run measured a +9/60 winner this way and reported "no
    candidate met the threshold" because the result could not be written back.
    """

    STORED_PROVIDER = "moonshot"
    RUN_PROVIDER = "deepseek"

    @pytest.fixture
    def cross_learner(self):
        """One candidate stored under STORED_PROVIDER; arms will name RUN_PROVIDER."""
        conn = sqlite3.connect(":memory:")
        try:
            learner = PromptOptimizerLearner(name="test", db_connection=conn)
            learner._candidates[learner._candidate_key(SECTION, self.STORED_PROVIDER)] = [
                PromptCandidate(
                    section_name=SECTION,
                    provider=self.STORED_PROVIDER,
                    text="candidate measured under a different provider",
                    text_hash="cand-cross",
                    generation=1,
                    parent_hash="seed",
                    requires_benchmark=True,
                )
            ]
            yield learner
        finally:
            conn.close()

    @staticmethod
    def _arm(
        candidate_hash: str, outcomes: list[bool], provider: str
    ) -> PromptCandidateEvaluationRun:
        config = EvaluationConfig(
            benchmark=BenchmarkType.HUMAN_EVAL,
            model="glm-5.2",
            provider=provider,
            prompt_candidate_hash=candidate_hash,
            prompt_section_name=SECTION,
        )
        return PromptCandidateEvaluationRun(
            spec=PromptCandidateEvaluationSpec(
                section_name=SECTION, prompt_candidate_hash=candidate_hash, provider=provider
            ),
            config=config,
            result=EvaluationResult(
                config=config,
                task_results=[
                    TaskResult(
                        task_id=f"task-{i}",
                        status=TaskStatus.PASSED if ok else TaskStatus.FAILED,
                        metadata=served(candidate_hash),
                    )
                    for i, ok in enumerate(outcomes)
                ],
            ),
            label=f"{SECTION}:{candidate_hash}",
        )

    def test_record_benchmark_result_attributes_across_providers(self, cross_learner):
        """The direct recording call must find the candidate by section+hash
        even when the run provider differs from where it was stored."""
        recorded = cross_learner.record_benchmark_result(
            section_name=SECTION,
            provider=self.RUN_PROVIDER,
            text_hash="cand-cross",
            score=0.7,
            passed=True,
        )

        assert recorded is not None, "cross-provider result was silently dropped"
        assert recorded.benchmark_runs >= 1
        assert recorded.benchmark_passed is True

    def test_a_gate_clearing_cross_provider_run_is_approved(self, cross_learner):
        """The n=60 scenario: a winner stored under moonshot, measured under
        deepseek, beating the seed by enough to be beyond luck."""
        baseline = self._arm(BASELINE_CANDIDATE_HASH, outcomes("PFFFFFFFFF"), self.RUN_PROVIDER)
        winner = self._arm("cand-cross", outcomes("PPPPPPPFFF"), self.RUN_PROVIDER)

        result = cross_learner.sync_evaluation_suite(suite(baseline, winner))

        decision = result.decisions[0]
        assert decision.paired_contrast.effect == 6, "the measurement itself is valid"
        assert (
            decision.passed is True
        ), "a gate-clearing result must not be discarded for provider mismatch"
        assert result.approved_prompt_candidate_hash == "cand-cross"
        assert decision.recorded is True
