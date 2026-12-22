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
from unittest.mock import Mock, patch

import pytest
import yaml

from victor.config.profile_settings import resolve_profile_settings
from victor.config.settings import Settings
from victor.framework.agent_factory import AgentFactory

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


def _isolated(tmp_path: Path):
    """Point Settings at ``tmp_path`` and remove every live credential, account or probe."""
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
    tmp_path: Path, *, overrides: dict, base_profile: dict, central: dict | None = None
) -> dict:
    """Mirror the profile-less session path.

    ``Agent.create`` passes ``profile or "default"``; ``_apply_profile_overrides`` clones that
    profile, applies the session overrides and re-registers it; ``orchestrator_creation`` then
    resolves the synthesized profile's extras through the registry.
    """
    _write(tmp_path, user={"profiles": {"default": base_profile}}, central=central)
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


def test_runtime_clones_the_default_profile_gateway_across_a_provider_switch(tmp_path):
    """Documents today's defect: the default profile's ``gateway`` extra is carried into the
    synthesized profile, so it counts as profile intent and beats an explicit ``base_url``."""
    base = {"provider": "inferflux", "model": "synthetic-model", "gateway": GATEWAY}
    kwargs = runtime_kwargs(
        tmp_path, overrides={"base_url": CODING, "coding_plan": True}, base_profile=base
    )
    assert kwargs["gateway"]["url"] == "https://synthetic-gateway.example.test"
    assert kwargs["base_url"] == CODING  # contradictory intent reaches the provider


@pytest.mark.xfail(
    strict=True,
    reason="provider transport must be provider-bound: a provider switch drops the base profile's gateway",
)
def test_runtime_provider_switch_should_not_carry_the_base_profile_gateway(tmp_path):
    base = {"provider": "inferflux", "model": "synthetic-model", "gateway": GATEWAY}
    kwargs = runtime_kwargs(
        tmp_path, overrides={"base_url": CODING, "coding_plan": True}, base_profile=base
    )
    assert "gateway" not in kwargs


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

