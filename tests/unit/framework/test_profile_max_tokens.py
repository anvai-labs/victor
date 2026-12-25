"""A profile's ``max_tokens`` must reach the session when the caller does not pin a budget."""

import inspect

from victor.config.profile_settings import ProfileConfig
from victor.config.settings import Settings
from victor.framework.agent import Agent
from victor.framework.agent_factory import AgentFactory


def test_agent_create_leaves_the_budget_to_the_profile_unless_given():
    parameter = inspect.signature(Agent.create).parameters["max_tokens"]
    assert parameter.default is None


def _synthesized_max_tokens(tmp_path, *, max_tokens, profile_max_tokens) -> int:
    settings = Settings(working_directory=str(tmp_path))
    fields = {"provider": "inferflux", "model": "synthetic-model"}
    if profile_max_tokens is not None:
        fields["max_tokens"] = profile_max_tokens
    profile = ProfileConfig(**fields)  # the field's own default is 4096
    settings.load_profiles = lambda: {"default": profile}
    factory = AgentFactory(
        settings,
        profile="default",
        provider="zai",
        model="glm-5.3-flash",
        max_tokens=max_tokens,
        enable_observability=False,
    )
    factory._apply_profile_overrides()  # noqa: SLF001 - the seam that merges the budget
    return settings.load_profiles()["default"].max_tokens


def test_profile_max_tokens_is_honoured_when_the_caller_does_not_pin_one(tmp_path):
    assert _synthesized_max_tokens(tmp_path, max_tokens=None, profile_max_tokens=8192) == 8192


def test_an_explicit_budget_still_wins(tmp_path):
    assert _synthesized_max_tokens(tmp_path, max_tokens=4096, profile_max_tokens=8192) == 4096


def test_a_profile_without_a_budget_keeps_the_4096_default(tmp_path):
    assert _synthesized_max_tokens(tmp_path, max_tokens=None, profile_max_tokens=None) == 4096
