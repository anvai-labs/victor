"""Z.AI's API reasons by default on GLM-5.x; Victor can enable thinking, and must be able to turn it off."""

from victor.providers.zai_provider import ZAIProvider


def _params(*, disable_thinking: bool, thinking: bool) -> dict:
    provider = ZAIProvider(
        api_key="synthetic-key", model="glm-5.3-flash", disable_thinking=disable_thinking
    )
    return provider._get_provider_params(
        "glm-5.3-flash", 0.0, 4096, thinking=thinking
    )  # noqa: SLF001


def test_thinking_is_sent_only_when_requested():
    assert "thinking" not in _params(disable_thinking=False, thinking=False)
    assert _params(disable_thinking=False, thinking=True)["thinking"] == {"type": "enabled"}


def test_disable_thinking_sends_the_explicit_off_switch():
    assert _params(disable_thinking=True, thinking=False)["thinking"] == {"type": "disabled"}


def test_enabling_thinking_wins_over_the_default_off_switch():
    assert _params(disable_thinking=True, thinking=True)["thinking"] == {"type": "enabled"}


def test_a_profile_extra_reaches_the_provider(tmp_path, monkeypatch):
    """``disable_thinking: true`` in a profile is carried into the constructed provider."""
    from unittest.mock import Mock, patch

    from victor.config.profile_settings import ProfileConfig, resolve_profile_settings
    from victor.config.settings import Settings

    profile = ProfileConfig(
        provider="zai", model="glm-5.3-flash", gateway=None, disable_thinking=True
    )
    settings = Settings()
    accounts = Mock()
    accounts.config_path.exists.return_value = False
    accounts.get_account.return_value = None
    with (
        patch.object(Settings, "get_config_dir", classmethod(lambda cls: tmp_path)),
        patch.object(Settings, "_central_config_layers", return_value=[]),
        patch("victor.config.api_keys.get_api_key", return_value="synthetic-key"),
        patch("victor.config.accounts.get_account_manager", return_value=accounts),
        patch("httpx.get"),
    ):
        provider_settings = resolve_profile_settings(settings, profile)
    assert provider_settings["disable_thinking"] is True
    provider = ZAIProvider(**provider_settings)
    assert provider._get_provider_params(
        "glm-5.3-flash", 0.0, 4096, thinking=False
    )[  # noqa: SLF001
        "thinking"
    ] == {"type": "disabled"}


def test_a_non_boolean_flag_is_refused_rather_than_coerced():
    import pytest

    with pytest.raises(ValueError, match="disable_thinking must be a boolean"):
        ZAIProvider(api_key="synthetic-key", model="glm-5.3-flash", disable_thinking="false")


_CONFIGURABLE = {"thinking": {"supported": True, "can_disable": True}}
_NOT_CONFIGURABLE = {"thinking": {"supported": True, "can_disable": False}}


def _request(monkeypatch, descriptor, **kwargs):
    from victor.core.provider_messages import Message

    provider = ZAIProvider(api_key="synthetic-key", model="glm-5.3-flash", disable_thinking=True)
    monkeypatch.setattr(provider, "_sandhi_model_descriptor", lambda model: descriptor)
    return provider._neutral_request(  # noqa: SLF001
        [Message(role="user", content="hi")], "glm-5.3-flash", 0.0, 4096, None, **kwargs
    )


def test_the_off_switch_reaches_the_sandhi_request_payload(monkeypatch):
    """The runtime uses the Sandhi transport, which reads a portable thinking intent
    from the request kwargs rather than ``_get_provider_params``."""
    assert _request(monkeypatch, _CONFIGURABLE)["thinking"] == {"enabled": False}


def test_a_request_level_thinking_intent_is_never_overridden(monkeypatch):
    assert _request(monkeypatch, _CONFIGURABLE, thinking=True)["thinking"] == {"enabled": True}


def test_an_unconfigurable_model_keeps_the_api_default_and_warns_once(monkeypatch, caplog):
    import logging

    from victor.core.provider_messages import Message

    provider = ZAIProvider(api_key="synthetic-key", model="glm-5.3-flash", disable_thinking=True)
    monkeypatch.setattr(provider, "_sandhi_model_descriptor", lambda model: _NOT_CONFIGURABLE)
    with caplog.at_level(logging.WARNING, logger="victor.providers.zai_provider"):
        for _ in range(2):
            request = provider._neutral_request(  # noqa: SLF001
                [Message(role="user", content="hi")], "glm-5.3-flash", 0.0, 4096, None
            )
            assert "thinking" not in request
    warnings = [r for r in caplog.records if "disable_thinking is set" in r.getMessage()]
    assert len(warnings) == 1
    assert "does not declare configurable thinking" in warnings[0].getMessage()


def test_an_endpoint_suffixed_model_name_is_looked_up_by_its_model(monkeypatch):
    seen = []

    def descriptor(model):
        seen.append(model)
        return _CONFIGURABLE

    from victor.core.provider_messages import Message

    provider = ZAIProvider(api_key="synthetic-key", model="glm-5.3-flash", disable_thinking=True)
    monkeypatch.setattr(provider, "_sandhi_model_descriptor", descriptor)
    request = provider._neutral_request(  # noqa: SLF001
        [Message(role="user", content="hi")], "glm-5.3-flash:coding", 0.0, 4096, None
    )
    assert seen == ["glm-5.3-flash"]
    assert request["thinking"] == {"enabled": False}
