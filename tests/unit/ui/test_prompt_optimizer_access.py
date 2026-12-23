# Copyright 2026 Vijaykumar Singh <vijay@anvaiops.com>
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""Tests for the reason the UI gives when no prompt optimizer can be had."""

from types import SimpleNamespace

from victor.ui.prompt_optimizer_access import missing_prompt_optimizer_reason


def test_an_allowlist_that_excludes_the_learner_is_named():
    coordinator = SimpleNamespace(get_active_learner_names=lambda: {"model_selector"})

    reason = missing_prompt_optimizer_reason(coordinator)

    assert "active_learners" in reason
    assert "model_selector" in reason
    assert "log" not in reason


def test_an_empty_allowlist_is_still_the_reason():
    coordinator = SimpleNamespace(get_active_learner_names=lambda: set())

    assert "active_learners" in missing_prompt_optimizer_reason(coordinator)


def test_without_an_allowlist_the_log_is_pointed_to():
    coordinator = SimpleNamespace(get_active_learner_names=lambda: None)

    reason = missing_prompt_optimizer_reason(coordinator)

    assert "log" in reason
    assert "active_learners" not in reason


def test_a_coordinator_that_cannot_name_its_allowlist_still_gets_a_reason():
    assert "log" in missing_prompt_optimizer_reason(SimpleNamespace())
