"""Which providers have their reply text kept."""

from types import SimpleNamespace

import pytest

from victor.agent.reply_text import ReplyText, keeps_reply_text
from victor.agent.response_sanitizer import ResponseSanitizer
from victor.agent.tool_calling.registry import ToolCallingAdapterRegistry


def _settings(value="auto"):
    return SimpleNamespace(tools=SimpleNamespace(typed_replies=value))


@pytest.mark.parametrize(
    ("provider", "kept"),
    [
        *((name, True) for name in ("anthropic", "openai", "bedrock", "zai", "deepseek", "groq")),
        *((name, False) for name in ("ollama", "lmstudio", "google", "vllm", "llamacpp", "mlx")),
    ],
)
def test_text_is_kept_only_when_it_holds_nothing_but_the_answer(provider, kept):
    adapter = ToolCallingAdapterRegistry.get_adapter(provider, "some-model")

    assert keeps_reply_text(provider, adapter, _settings()) is kept
    assert keeps_reply_text(provider, adapter, _settings("off")) is False


def test_an_adapter_that_does_not_say_keeps_the_old_clean_up():
    assert keeps_reply_text("custom", SimpleNamespace(), _settings()) is False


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
