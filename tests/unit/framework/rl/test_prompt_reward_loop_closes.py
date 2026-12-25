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

"""From an inert candidate to one that is served, and what does not get it there.

Each link, the serve gate and reward resolution, has its own unit test. These follow
one candidate from the state GEPA writes (``alpha=beta=1, sample_count=0``): checked
results move its posterior, and only a benchmark suite's approval gets it served
(FEP-0017).
"""

import sqlite3
from datetime import datetime

import pytest

from victor.framework.rl.base import RLOutcome
from victor.framework.rl.learners.prompt_optimizer import (
    PromptCandidate,
    PromptOptimizerLearner,
    should_serve_candidate,
)

SECTION = "COMPLETION_GUIDANCE"
PROVIDER = "moonshot"
CANDIDATE_HASH = "cafebabe1234"


@pytest.fixture
def learner():
    conn = sqlite3.connect(":memory:")
    try:
        yield PromptOptimizerLearner(name="loop_test", db_connection=conn)
    finally:
        conn.close()


def _fresh_candidate(learner, **overrides) -> PromptCandidate:
    """A candidate in exactly the state ``evolve()`` leaves behind."""
    candidate = PromptCandidate(
        section_name=SECTION,
        provider=PROVIDER,
        text="TASK COMPLETION (MANDATORY): signal completion once.",
        text_hash=CANDIDATE_HASH,
        generation=1,
        parent_hash="deadbeef0000",
    )
    for key, value in overrides.items():
        setattr(candidate, key, value)
    learner._candidates.setdefault(learner._candidate_key(SECTION, PROVIDER), []).append(candidate)
    return candidate


def _recommend(learner):
    return learner.get_recommendation(
        provider=PROVIDER, model="kimi-k3", task_type="default", section_name=SECTION
    )


def _reward(learner, *, success: bool, score: float) -> None:
    learner.record_outcome(
        RLOutcome(
            provider=PROVIDER,
            model="kimi-k3",
            task_type="default",
            success=success,
            quality_score=score,
            timestamp=datetime.now(),
            metadata={
                "prompt_section": SECTION,
                "prompt_candidate_hash": CANDIDATE_HASH,
                "verdict_source": "hidden_tests",
            },
        )
    )


class TestLoopCloses:
    def test_a_fresh_candidate_starts_inert(self, learner):
        candidate = _fresh_candidate(learner)
        assert (candidate.alpha, candidate.beta_val, candidate.sample_count) == (1.0, 1.0, 0)

    def test_a_fresh_candidate_is_not_served(self, learner):
        _fresh_candidate(learner)
        assert should_serve_candidate(_recommend(learner)) is False

    def test_serve_then_reward_moves_the_posterior(self, learner):
        candidate = _fresh_candidate(learner)

        _reward(learner, success=True, score=0.9)

        assert candidate.sample_count == 1
        assert candidate.alpha > 1.0
        assert candidate.scores["completion_score"] > 0.0

    def test_checked_results_alone_do_not_serve_it(self, learner):
        """The comparison with the shipped prompt decides, not the candidate's own record."""
        _fresh_candidate(learner)
        for _ in range(6):
            _reward(learner, success=True, score=0.9)

        proven = _recommend(learner)
        assert proven.confidence == 1.0 and proven.is_baseline is False
        assert should_serve_candidate(proven) is False

    def test_failures_push_the_posterior_the_other_way(self, learner):
        candidate = _fresh_candidate(learner)

        for _ in range(5):
            _reward(learner, success=False, score=0.1)

        assert candidate.beta_val > candidate.alpha
        assert candidate.sample_count == 5

    def test_benchmark_approved_candidate_serves_without_any_samples(self, learner):
        _fresh_candidate(learner, benchmark_passed=True, benchmark_runs=4)
        rec = _recommend(learner)
        assert rec.metadata["benchmark_passed"] is True
        # The suite-validation path must not be blocked by is_baseline.
        assert should_serve_candidate(rec) is True


class TestBenchmarkGateHasAnExit:
    """Approval by a suite is the one way out of the gate.

    A pending candidate can still be recommended, so that evolution can build on
    it, but no chat is given it.
    """

    def test_pending_candidate_is_recommendable(self, learner):
        _fresh_candidate(learner, requires_benchmark=True, benchmark_passed=False)
        assert _recommend(learner) is not None

    def test_pending_candidate_is_never_served_on_merit(self, learner):
        candidate = _fresh_candidate(learner, requires_benchmark=True, benchmark_passed=False)
        # Even with a posterior that would make any normal candidate proven.
        candidate.alpha, candidate.sample_count = 50.0, 40
        rec = _recommend(learner)
        assert rec.confidence > 0.6
        assert should_serve_candidate(rec) is False

    def test_a_passing_benchmark_restores_the_merit_path(self, learner):
        candidate = _fresh_candidate(learner, requires_benchmark=True, benchmark_passed=False)
        rec = _recommend(learner)
        assert should_serve_candidate(rec) is False

        candidate.benchmark_passed = True

        rec = _recommend(learner)
        assert should_serve_candidate(rec) is True

    @pytest.mark.parametrize("active", [False, True])
    def test_a_validated_candidate_is_never_displaced_by_a_pending_one(self, learner, active):
        """An approved candidate must keep priority — pending is a fallback, not a peer."""
        _fresh_candidate(learner, is_active=active, requires_benchmark=True, benchmark_passed=False)
        approved = PromptCandidate(
            section_name=SECTION,
            provider=PROVIDER,
            text="benchmark-approved text",
            text_hash="approved00001",
            generation=2,
            parent_hash="deadbeef0000",
            benchmark_passed=True,
            benchmark_runs=3,
        )
        learner._candidates[learner._candidate_key(SECTION, PROVIDER)].append(approved)

        rec = _recommend(learner)
        assert rec.metadata["prompt_candidate_hash"] == "approved00001"
