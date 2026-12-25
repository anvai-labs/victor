# Copyright 2026 Vijaykumar Singh <vijay@anvaiops.com>
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""Ending a chat says nothing about the prompt candidate it ran on (FEP-0017)."""

import sqlite3
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from victor.framework.rl.learners.prompt_optimizer import PromptCandidate, PromptOptimizerLearner
from victor.ui.commands.utils import graceful_shutdown


async def test_ending_a_chat_does_not_reward_the_active_candidate():
    section = "ASI_TOOL_EFFECTIVENESS_GUIDANCE"
    connection = sqlite3.connect(":memory:")
    learner = PromptOptimizerLearner(name="test", db_connection=connection)
    candidate = PromptCandidate(section, "text", "active", 1, "p", provider="zai", is_active=True)
    learner._candidates[learner._candidate_key(section, "zai")] = [candidate]
    coordinator = SimpleNamespace(
        get_learner=lambda name: learner if name == "prompt_optimizer" else None
    )
    agent = SimpleNamespace(
        provider=SimpleNamespace(name="zai", model="m", close=AsyncMock()),
        message_count=4,
        get_session_metrics=lambda: {"tool_calls": 9},
        graceful_shutdown=AsyncMock(return_value={}),
        shutdown=AsyncMock(),
    )

    with patch("victor.framework.rl.coordinator.get_rl_coordinator", return_value=coordinator):
        await graceful_shutdown(agent)

    agent.shutdown.assert_awaited_once()
    assert (candidate.sample_count, candidate.alpha, candidate.beta_val) == (0, 1.0, 1.0)
    connection.close()
