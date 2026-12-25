"""Characterisation of provider route resolution, rung by rung.

A session's provider binding has one route: ``lib`` (in-process Sandhi sends to the
provider directly) or ``gateway`` (an external Sandhi process receives the request).
These tests pin today's behaviour so later changes read as diffs of facts.

Ladder, lowest to highest:

0. absent configuration → lib mode
1. ``~/.victor/profiles.d/*.yaml`` (written by ``victor profiles pull``)
2. ``profiles.yaml`` → ``providers:`` section, user wins key by key
3. named-profile extras, including ``gateway: null``
4. session overrides (CLI flags / ``ProviderOverrideConfig``)

The tests use synthetic hosts and keys only.
"""

from __future__ import annotations

import logging
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import httpx
import yaml

from victor.config.profile_settings import resolve_profile_settings
from victor.config.settings import Settings
from victor.framework.agent_factory import AgentFactory
from victor.framework.session_config import ProviderOverrideConfig, SessionConfig

GATEWAY = {
    "url": "https://synthetic-gateway.example.test/v1",
    "virtual_key": "synthetic-virtual-key",
    "protocol": "chat_completions",
}
PULLED = {"providers": {"zai": {"gateway": GATEWAY}}}
CODING = "https://api.z.ai/api/coding/paas/v4"
STANDARD = "https://api.z.ai/api/paas/v4"


def _write(tmp_path: Path, *, user: dict | None = None, central: dict | None = None) -> None:
    (tmp_path / "profiles.yaml").write_text(yaml.safe_dump(user or {}), encoding="utf-8")
    if central is not None:
        (tmp_path / "profiles.d").mkdir()
        (tmp_path / "profiles.d" / "sandhi-zai.yaml").write_text(
            yaml.safe_dump(central), encoding="utf-8"
        )


def _named_accounts() -> Mock:
    """An account manager whose ``selected-account`` pairs an endpoint with a key."""
    accounts = Mock()
    accounts.config_path.exists.return_value = True
    accounts.get_account.return_value = SimpleNamespace(
        auth=SimpleNamespace(method="api_key"), endpoint="http://synthetic-account.invalid"
    )
    accounts.resolve_provider_config.return_value = {"api_key": "synthetic-account-key"}
    return accounts


def _isolated(tmp_path: Path, accounts: Mock | None = None):
    """Point Settings at ``tmp_path`` and remove every live credential, account or probe."""
    if accounts is None:
        accounts = Mock()
        accounts.config_path.exists.return_value = False
        accounts.get_account.return_value = None
    return (
        patch.object(Settings, "get_config_dir", classmethod(lambda cls: tmp_path)),
        patch("victor.config.api_keys.get_api_key", return_value="synthetic-key"),
        patch("victor.config.accounts.get_account_manager", return_value=accounts),
        patch("httpx.get"),
    )


def resolve(
    tmp_path: Path,
    *,
    overrides: dict | None = None,
    central: dict | None = None,
    user: dict | None = None,
) -> dict:
    """Rungs 0-2 plus rung 4 at the registry (``Settings.get_provider_settings``)."""
    _write(tmp_path, user=user, central=central)
    settings = Settings()
    isolated = _isolated(tmp_path)
    for item in isolated:
        item.start()
    try:
        return settings.get_provider_settings("zai", dict(overrides or {}))
    finally:
        for item in isolated:
            item.stop()


def runtime_kwargs(
    tmp_path: Path,
    *,
    overrides: dict,
    base_profile: dict,
    central: dict | None = None,
    accounts: Mock | None = None,
) -> dict:
    """Mirror the profile-less session path.

    ``Agent.create`` passes ``profile or "default"``; ``_apply_profile_overrides`` clones that
    profile, applies the session overrides and re-registers it; ``orchestrator_creation`` then
    resolves the synthesized profile's extras through the registry.
    """
    _write(tmp_path, user={"profiles": {"default": base_profile}}, central=central)
    settings = Settings()
    isolated = _isolated(tmp_path, accounts)
    for item in isolated:
        item.start()
    try:
        factory = AgentFactory(
            settings,
            profile="default",
            provider="zai",
            model="glm-5.3-flash",
            profile_overrides=dict(overrides),
            enable_observability=False,
        )
        factory._apply_profile_overrides()  # noqa: SLF001 - the seam under characterisation
        return resolve_profile_settings(settings, settings.load_profiles()["default"])
    finally:
        for item in isolated:
            item.stop()


# ── rung 0: absent ─────────────────────────────────────────────────────────


def test_rung_0_absent_configuration_is_lib_mode(tmp_path):
    result = resolve(tmp_path)
    assert "gateway" not in result
    assert str(result["base_url"]).rstrip("/").startswith(STANDARD)


# ── rung 1: pulled drop dir ────────────────────────────────────────────────


def test_rung_1_pulled_block_selects_gateway_mode(tmp_path):
    result = resolve(tmp_path, central=PULLED)
    assert result["gateway"]["url"] == "https://synthetic-gateway.example.test"
    assert result["gateway"]["virtual_key"] == "synthetic-virtual-key"


# ── rung 2: user providers section ─────────────────────────────────────────


def test_rung_2_user_section_wins_key_by_key(tmp_path):
    result = resolve(tmp_path, central=PULLED, user={"providers": {"zai": {"timeout": 5}}})
    assert result["gateway"]["url"] == "https://synthetic-gateway.example.test"
    assert result["timeout"] == 5


def test_rung_2_user_section_null_selects_lib_mode_over_a_pulled_block(tmp_path):
    result = resolve(tmp_path, central=PULLED, user={"providers": {"zai": {"gateway": None}}})
    assert "gateway" not in result


# ── rungs 3 and 4 at the registry: profile extras and session overrides ────


def test_null_gateway_in_overrides_selects_lib_mode_and_the_coding_endpoint(tmp_path):
    result = resolve(tmp_path, central=PULLED, overrides={"gateway": None, "coding_plan": True})
    assert "gateway" not in result
    assert str(result["base_url"]).rstrip("/").startswith(CODING)


def test_gateway_in_overrides_selects_gateway_mode(tmp_path):
    result = resolve(tmp_path, overrides={"gateway": GATEWAY})
    assert result["gateway"]["url"] == "https://synthetic-gateway.example.test"


def test_explicit_base_url_in_overrides_means_direct_at_the_registry(tmp_path):
    result = resolve(tmp_path, central=PULLED, overrides={"base_url": CODING, "coding_plan": True})
    assert "gateway" not in result
    assert result["base_url"] == CODING


def test_coding_plan_alone_keeps_a_pulled_gateway_and_drops_the_endpoint(tmp_path):
    """The coding endpoint only exists in lib mode; behind a gateway it is not even set."""
    result = resolve(tmp_path, central=PULLED, overrides={"coding_plan": True})
    assert result["gateway"]["url"] == "https://synthetic-gateway.example.test"
    assert "base_url" not in result


# ── the session runtime path ───────────────────────────────────────────────


def test_runtime_without_a_base_gateway_uses_the_pulled_block(tmp_path):
    base = {"provider": "inferflux", "model": "synthetic-model"}
    kwargs = runtime_kwargs(
        tmp_path, overrides={"coding_plan": True}, base_profile=base, central=PULLED
    )
    assert kwargs["gateway"]["url"] == "https://synthetic-gateway.example.test"


def test_runtime_provider_switch_should_not_carry_the_base_profile_gateway(tmp_path):
    base = {"provider": "inferflux", "model": "synthetic-model", "gateway": GATEWAY}
    kwargs = runtime_kwargs(
        tmp_path, overrides={"base_url": CODING, "coding_plan": True}, base_profile=base
    )
    assert "gateway" not in kwargs
    assert kwargs["base_url"] == CODING  # the session's own route


def test_runtime_provider_switch_leaves_the_old_providers_transport_behind(tmp_path):
    """Gateway, endpoint, coding plan, auth mode, account and credential are provider-bound."""
    base = {
        "provider": "inferflux",
        "model": "synthetic-model",
        "gateway": GATEWAY,
        "base_url": "http://synthetic-inferflux.invalid/v1",
        "coding_plan": True,
        "auth_mode": "oauth",
        "account": "inferflux-account",
        "api_key": "synthetic-inferflux-key",
    }
    kwargs = runtime_kwargs(tmp_path, overrides={}, base_profile=base)
    # Nothing from the old provider's transport survives; what arrives is zai's own.
    assert not {"gateway", "coding_plan", "auth_mode", "account"} & set(kwargs)
    assert kwargs["api_key"] != "synthetic-inferflux-key"
    assert kwargs["base_url"] != "http://synthetic-inferflux.invalid/v1"
    assert kwargs["base_url"].rstrip("/").startswith(STANDARD)


def test_runtime_keeps_transport_when_only_the_model_changes(tmp_path):
    """Same provider, different model: the route and credential stay; the context window goes."""
    base = {
        "provider": "zai",
        "model": "glm-5.1",
        "gateway": GATEWAY,
        "account": "zai-account",
        "context": {"max_context_tokens": 24576},
    }
    _write(tmp_path, user={"profiles": {"default": base}})
    settings = Settings()
    isolated = _isolated(tmp_path)
    for item in isolated:
        item.start()
    try:
        factory = AgentFactory(
            settings,
            profile="default",
            provider="zai",
            model="glm-5.3-flash",
            enable_observability=False,
        )
        factory._apply_profile_overrides()  # noqa: SLF001
        synthesized = settings.load_profiles()["default"]
        assert synthesized.gateway == GATEWAY and synthesized.account == "zai-account"
        assert synthesized.context is None or not getattr(
            synthesized.context, "max_context_tokens", None
        )
        kwargs = resolve_profile_settings(settings, synthesized)
        assert kwargs["gateway"]["url"] == "https://synthetic-gateway.example.test"
    finally:
        for item in isolated:
            item.stop()


def test_runtime_null_gateway_override_wins_over_the_cloned_gateway(tmp_path):
    """The rung-4 "none": the existing plumbing already carries it to the provider."""
    base = {"provider": "inferflux", "model": "synthetic-model", "gateway": GATEWAY}
    kwargs = runtime_kwargs(
        tmp_path, overrides={"gateway": None, "coding_plan": True}, base_profile=base
    )
    assert "gateway" not in kwargs
    assert str(kwargs["base_url"]).rstrip("/").startswith(CODING)


def test_resolution_logs_no_secrets(tmp_path, caplog):
    with caplog.at_level(logging.DEBUG):
        resolve(tmp_path, central=PULLED)
        runtime_kwargs(
            tmp_path,
            overrides={"coding_plan": True},
            base_profile={"provider": "inferflux", "model": "m", "gateway": GATEWAY},
        )
    assert "synthetic-virtual-key" not in caplog.text


# ── rung 4, the explicit "none": lib mode as a session override ────────────


def test_lib_mode_override_is_the_explicit_none():
    override = ProviderOverrideConfig(
        provider="zai", model="glm-5.3-flash", coding_plan=True, lib_mode=True
    )
    assert override.is_active
    assert override.to_profile_overrides() == {
        "coding_plan": True,
        "gateway": None,
        "lib_mode": True,
    }
    assert ProviderOverrideConfig().to_profile_overrides() == {}
    assert not ProviderOverrideConfig().is_active


def test_lib_mode_reaches_the_provider_on_the_session_runtime_path(tmp_path):
    """The provider-bound transport defect is bypassed, not fixed: the override wins."""
    base = {"provider": "inferflux", "model": "synthetic-model", "gateway": GATEWAY}
    override = ProviderOverrideConfig(
        provider="zai", model="glm-5.3-flash", coding_plan=True, lib_mode=True
    )
    kwargs = runtime_kwargs(
        tmp_path, overrides=override.to_profile_overrides(), base_profile=base, central=PULLED
    )
    assert (
        "gateway" not in kwargs and "lib_mode" not in kwargs
    )  # the marker never reaches a provider
    assert str(kwargs["base_url"]).rstrip("/").startswith(CODING)


def test_cli_flags_expose_lib_mode_only_with_a_provider_selection():
    selected = SessionConfig.from_cli_flags(
        provider="zai", model="glm-5.3-flash", coding_plan=True, lib_mode=True
    )
    assert selected.provider_override.lib_mode is True
    assert selected.provider_override.to_profile_overrides() == {
        "coding_plan": True,
        "gateway": None,
        "lib_mode": True,
    }
    bare = SessionConfig.from_cli_flags(lib_mode=True)  # like --coding-plan: needs --provider
    assert bare.provider_override.lib_mode is False


def test_chat_cli_declares_lib_mode_next_to_coding_plan():
    import inspect

    import typer

    from victor.ui.commands import chat

    params = inspect.signature(chat.chat).parameters
    option = params["lib_mode"].default
    assert isinstance(option, typer.models.OptionInfo)
    assert option.param_decls == ("--lib-mode",)
    assert "--lib-mode" in params["coding_plan"].default.help


def test_route_report_names_mode_host_and_source_without_secrets(tmp_path, caplog):
    gateway_dir, lib_dir = tmp_path / "gateway", tmp_path / "lib"
    gateway_dir.mkdir()
    lib_dir.mkdir()
    with caplog.at_level(logging.INFO, logger="victor.config.provider_config_registry"):
        resolve(gateway_dir, central=PULLED, overrides={"coding_plan": True})
        resolve(
            lib_dir,
            central=PULLED,
            overrides={"gateway": None, "coding_plan": True, "lib_mode": True},
        )
    lines = [record.getMessage() for record in caplog.records if "route:" in record.getMessage()]
    assert any(
        "route: gateway -> synthetic-gateway.example.test" in line and "configuration" in line
        for line in lines
    ), lines
    assert any(
        "route: lib -> api.z.ai" in line and "configured gateway ignored" in line for line in lines
    ), lines
    assert "synthetic-virtual-key" not in "\n".join(lines)


def test_route_report_strips_userinfo_and_survives_a_malformed_url(tmp_path, caplog):
    """The line names a host, never credentials embedded in a URL; a bad URL never raises."""
    first, second = tmp_path / "first", tmp_path / "second"
    first.mkdir()
    second.mkdir()
    with caplog.at_level(logging.INFO, logger="victor.config.provider_config_registry"):
        resolve(first, overrides={"gateway": None, "base_url": "https://sk-live@example.test/v1"})
        resolve(second, overrides={"gateway": None, "base_url": "http://[::1"})
    lines = [record.getMessage() for record in caplog.records if "route:" in record.getMessage()]
    assert any("lib -> example.test" in line for line in lines), lines
    assert "sk-live" not in "\n".join(lines)
    assert any("lib -> ?" in line for line in lines), lines


def test_lib_mode_supersedes_even_an_incomplete_block_that_would_otherwise_be_refused(tmp_path):
    """Explicit intent: --lib-mode overrides every configured block, partial ones included."""
    result = resolve(
        tmp_path,
        central={"providers": {"zai": {"gateway": {"virtual_key": "synthetic-virtual-key"}}}},
        overrides={"gateway": None},
    )
    assert "gateway" not in result


# ── accounts: an endpoint and its key travel together ──────────────────────


def resolve_with_default_account(
    tmp_path: Path, *, overrides: dict, account_name: str | None = None
):
    """A provider-default account in ``config.yaml`` offers an endpoint and a key."""
    _write(tmp_path)
    settings = Settings()
    accounts = Mock()
    accounts.config_path.exists.return_value = True
    accounts.get_account.return_value = SimpleNamespace(
        auth=SimpleNamespace(method="api_key"), endpoint="http://synthetic-account.invalid"
    )
    accounts.resolve_provider_config.return_value = {"api_key": "synthetic-account-key"}
    isolated = (
        patch.object(Settings, "get_config_dir", classmethod(lambda cls: tmp_path)),
        patch("victor.config.api_keys.get_api_key", return_value="synthetic-env-key"),
        patch("victor.config.accounts.get_account_manager", return_value=accounts),
        patch("httpx.get", return_value=httpx.Response(200)),
    )
    for item in isolated:
        item.start()
    try:
        result = settings.get_provider_settings("zai", dict(overrides), account_name=account_name)
    finally:
        for item in isolated:
            item.stop()
    return result, accounts


def test_provider_default_account_pairs_its_endpoint_with_its_key_even_with_coding_plan(tmp_path):
    """Today's fact: an account's endpoint wins over ``--coding-plan`` and keeps its own key."""
    result, _ = resolve_with_default_account(tmp_path, overrides={"coding_plan": True})
    assert result["base_url"] == "http://synthetic-account.invalid"
    assert result["api_key"] == "synthetic-account-key"


def test_lib_mode_uses_the_providers_own_endpoint_and_credential(tmp_path):
    result, accounts = resolve_with_default_account(
        tmp_path, overrides={"gateway": None, "coding_plan": True, "lib_mode": True}
    )
    assert "gateway" not in result and "lib_mode" not in result
    assert str(result["base_url"]).rstrip("/").startswith(CODING)
    assert result["api_key"] == "synthetic-env-key"
    accounts.get_account.assert_not_called()


def test_lib_mode_keeps_a_named_account(tmp_path):
    result, accounts = resolve_with_default_account(
        tmp_path, overrides={"gateway": None}, account_name="selected-account"
    )
    assert "gateway" not in result
    assert result["base_url"] == "http://synthetic-account.invalid"
    assert result["api_key"] == "synthetic-account-key"
    accounts.get_account.assert_called_once_with(name="selected-account")


def test_a_profiles_own_null_gateway_keeps_its_configured_endpoint(tmp_path):
    """``gateway: null`` in a profile is rung 3, not --lib-mode: its endpoint survives."""
    central = {"providers": {"zai": {"base_url": "http://synthetic-direct.invalid/v1"}}}
    profile = resolve(tmp_path, central=central, overrides={"gateway": None})
    assert profile["base_url"] == "http://synthetic-direct.invalid/v1"
    (tmp_path / "flag").mkdir()
    flag = resolve(
        tmp_path / "flag", central=central, overrides={"gateway": None, "lib_mode": True}
    )
    assert str(flag["base_url"]).rstrip("/").startswith(STANDARD)  # inherited endpoint dropped


def test_runtime_lib_mode_keeps_a_named_account_from_the_profile(tmp_path):
    """A profile's ``account:`` is an explicit pairing; the session marker does not drop it.

    The account belongs to the profile's provider, so this holds when the override keeps
    that provider (a provider switch drops the account with the rest of its transport).
    """
    base = {
        "provider": "zai",
        "model": "glm-5.1",
        "gateway": GATEWAY,
        "account": "selected-account",
    }
    override = ProviderOverrideConfig(
        provider="zai", model="glm-5.3-flash", coding_plan=True, lib_mode=True
    )
    kwargs = runtime_kwargs(
        tmp_path,
        overrides=override.to_profile_overrides(),
        base_profile=base,
        accounts=_named_accounts(),
    )
    assert "gateway" not in kwargs and "lib_mode" not in kwargs
    assert kwargs["base_url"] == "http://synthetic-account.invalid"
    assert kwargs["api_key"] == "synthetic-account-key"


def test_runtime_unattributed_transport_does_not_travel_into_the_override_provider(tmp_path):
    """A base profile with a gateway but no provider cannot lend that gateway to the switch."""
    base = {"model": "synthetic-model", "gateway": GATEWAY}
    kwargs = runtime_kwargs(tmp_path, overrides={}, base_profile=base)
    assert "gateway" not in kwargs
