"""The pinned Sandhi binding is the runtime's only source of model thinking descriptors.

Z.AI's GLM-5.x models reason by default and cannot switch reasoning off: the vendor's
model pages state ``thinking.type`` only supports ``enabled``. So the catalog declares an
effort ladder and no ``can_disable``, and what makes a turn fast is an admitted ``low``
effort, not an off switch. These tests read the installed binding and the real transport
rather than a fixture, so a pin that drops the descriptors fails here instead of silently
slowing every flash turn back to the default ``max``.

Facts below are from the vendor's model pages (docs.z.ai), read 2026-12-23.
"""

import json

import pytest

sandhi_gateway = pytest.importorskip(
    "sandhi_gateway", reason="the pinned Sandhi binding is not installed"
)

# ``vision`` follows each model's page: GLM-5.3-Flash and GLM-5.4 list image, video and
# file input; ``glm-5.3`` does not, and the Sandhi catalog pins that.
GLM_5_X = {"glm-5.3": False, "glm-5.3-flash": True, "glm-5.4": True}


def _catalog() -> dict:
    return {model["id"]: model for model in json.loads(sandhi_gateway.provider_models_json("zai"))}


@pytest.mark.parametrize(("model_id", "vision"), sorted(GLM_5_X.items()))
def test_the_catalog_carries_the_documented_glm_5_x_descriptors(
    model_id: str, vision: bool
) -> None:
    model = _catalog()[model_id]
    assert model["max_input_tokens"] == 1_000_000
    assert model["max_output_tokens"] == 131_072
    assert model["capabilities"]["vision"] is vision
    assert model["capabilities"]["reasoning"] is True
    assert model["thinking"]["effort"] == {"values": ["low", "high", "max"], "default": "max"}
    # The sanitized projection omits a false flag entirely.
    assert model["thinking"].get("can_disable", False) is False


def test_no_glm_5_x_model_admits_a_disable() -> None:
    """A ``can_disable`` here would send an off switch the API ignores and report it as honoured."""
    for model_id in GLM_5_X:
        thinking = _catalog()[model_id]["thinking"]
        assert thinking.get("supported") is True, model_id
        assert thinking.get("can_disable", False) is False, model_id


def _flash_provider():
    from victor.providers.zai_provider import ZAIProvider

    # ``gateway=None`` is the session's explicit direct route: descriptors come from the
    # installed binding, not from a gateway the test machine may have configured.
    return ZAIProvider(
        api_key="synthetic-key",
        model="glm-5.3-flash",
        gateway=None,
        disable_thinking=True,
    )


def test_the_runtime_admits_a_low_effort_for_the_flash_model() -> None:
    provider = _flash_provider()
    descriptor = provider._sandhi_model_descriptor("glm-5.3-flash")  # noqa: SLF001
    assert descriptor is not None and descriptor["id"] == "glm-5.3-flash"
    assert provider._reasoning_effort_values("glm-5.3-flash") == (  # noqa: SLF001
        "low",
        "high",
        "max",
    )
    assert provider.supports_reasoning_effort("glm-5.3-flash") is True


async def test_the_off_switch_is_refused_for_a_reasoning_only_model() -> None:
    """``disable_thinking: true`` must not claim an effect the vendor does not offer."""
    assert await _flash_provider().supports_thinking_disable_async("glm-5.3-flash") is False
