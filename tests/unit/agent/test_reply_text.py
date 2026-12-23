"""Which providers have their reply text kept."""

from types import SimpleNamespace

import pytest
import yaml

from victor.agent.reply_text import ReplyText, keeps_reply_text
from victor.agent.response_sanitizer import ResponseSanitizer
from victor.agent.tool_calling.registry import ToolCallingAdapterRegistry
from victor.config.tool_settings import ToolSettings
from victor.providers.registry import ProviderRegistry


def _settings(value="auto"):
    return SimpleNamespace(tools=SimpleNamespace(typed_replies=value))


KEPT = {"anthropic", "bedrock", "deepseek", "mistral", "moonshot", "openai", "qwen", "xai", "zai"}


@pytest.mark.parametrize(("alias", "vendor"), sorted(ProviderRegistry.get_aliases().items()))
def test_text_is_kept_only_for_vendors_that_label_every_part(alias, vendor):
    """A new provider keeps the old clean-up until somebody decides otherwise."""
    adapter = ToolCallingAdapterRegistry.get_adapter(alias, "some-model")

    assert keeps_reply_text(alias, adapter, _settings()) is (vendor in KEPT)
    assert keeps_reply_text(alias, adapter, _settings("off")) is False


@pytest.mark.parametrize(
    ("base_url", "kept"),
    [
        (None, True),
        ("https://api.openai.com/v1", True),
        ("https://chatgpt.com/backend-api/codex", True),
        ("http://127.0.0.1:8080/v1", False),
        ("https://openai.com.example.org/v1", False),
    ],
)
def test_the_openai_provider_can_point_at_a_local_server(base_url, kept):
    adapter = ToolCallingAdapterRegistry.get_adapter("openai", "some-model")
    provider = SimpleNamespace(base_url=base_url)

    assert keeps_reply_text("openai", adapter, _settings(), provider) is kept


@pytest.mark.parametrize("vendor", sorted(KEPT))
@pytest.mark.parametrize(
    ("fields", "kept"),
    [
        ({"base_url": "http://127.0.0.1:8080/v1"}, False),
        ({"base_url": "http://192.168.1.20:8000/v1"}, False),
        ({"base_url": "http://gpu-box:8000/v1"}, False),
        ({"base_url": "http://127.0.0.1:8787/v1", "_auth_mode": "gateway"}, True),
    ],
)
def test_a_vendor_name_on_a_local_server_does_not_count(vendor, fields, kept):
    adapter = ToolCallingAdapterRegistry.get_adapter(vendor, "some-model")
    provider = SimpleNamespace(**fields)
    wrapped = SimpleNamespace(_base_provider=provider)  # how a team member's arrives

    assert keeps_reply_text(vendor, adapter, _settings(), provider) is kept
    assert keeps_reply_text(vendor, adapter, _settings(), wrapped) is kept


@pytest.mark.parametrize(
    ("text", "value"),
    [("off", "off"), ("'off'", "off"), ("on", "auto"), ("auto", "auto")],
)
def test_the_setting_can_be_written_in_yaml(text, value):
    fields = yaml.safe_load(f"typed_replies: {text}")

    assert ToolSettings(**fields).typed_replies == value


@pytest.mark.parametrize("name", ["VICTOR_TOOLS__TYPED_REPLIES", "VICTOR_TYPED_REPLIES"])
def test_the_setting_can_be_set_in_the_environment(monkeypatch, name):
    from victor.config.settings import Settings

    monkeypatch.setenv(name, "off")

    assert Settings().tools.typed_replies == "off"


@pytest.mark.parametrize(
    ("model", "kept"),
    [
        ("qwen3:8b", True),
        ("Llama3.2", True),
        ("qwen2.5-coder:7b", False),  # writes its calls into the answer
        ("qwen3-coder:30b", False),
        ("somebody/qwen3:8b", False),
        ("mistral", False),
    ],
)
def test_ollama_text_is_kept_for_measured_models_and_never_searched(model, kept):
    adapter = ToolCallingAdapterRegistry.get_adapter("ollama", model)
    example = 'For example:\n```json\n{"name": "read", "arguments": {"path": "a"}}\n```'
    provider = SimpleNamespace(base_url="http://localhost:11434")

    assert keeps_reply_text("ollama", adapter, _settings(), provider) is kept
    assert keeps_reply_text("ollama", adapter, _settings("off"), provider) is False
    assert bool(adapter.parse_tool_calls(example, None).tool_calls) is not kept


def test_only_the_adapter_of_ollama_speaks_for_ollama():
    """After a switch of provider the adapter of the previous one must not count."""
    adapter = ToolCallingAdapterRegistry.get_adapter("openai", "qwen3")

    assert keeps_reply_text("ollama", adapter, _settings()) is False


def test_an_adapter_that_does_not_say_keeps_the_old_clean_up():
    assert keeps_reply_text("openai", SimpleNamespace(), _settings()) is False


def test_an_adapter_that_searches_text_always_says_so():
    """Keeping the text while still searching it would show a call and also run it."""
    from victor.agent.tool_calling import adapters

    text = 'write(path="a", content="b") {"name": "read", "arguments": {"path": "a"}}'
    for name in dir(adapters):
        kind = getattr(adapters, name)
        if isinstance(kind, type) and getattr(kind, "searches_text", True) is False:
            assert not kind("m").parse_tool_calls(text, None).tool_calls, name


def test_the_policy_only_steps_aside_for_kept_text():
    keep = False
    policy = ReplyText(ResponseSanitizer(), lambda: keep)
    example = "Use the tag <function> here."

    assert policy.sanitize(example) != example
    assert policy.is_garbage_content("JSON parsing is slow")
    keep = True
    assert policy.sanitize(example) == example == policy.strip_markup(example)
    assert not policy.is_garbage_content("JSON parsing is slow")
    assert not policy.has_tool_format_confusion("read(path='a')\nread(path='b')")
    assert policy.is_valid_tool_name("read") and not policy.is_valid_tool_name("")
