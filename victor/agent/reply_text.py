# Copyright 2026 Vijaykumar Singh <vijay@anvaiops.com>
# Licensed under the Apache License, Version 2.0 (the "License").

"""Decide whether the text of a reply is kept as the model wrote it (FEP-0053)."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

# These servers may put reasoning or tool calls inside the answer text. They keep the
# old clean-up until each has been measured and has a reader for its own format.
_TEXT_CARRIES_MORE = frozenset(
    {
        "ollama",
        "lmstudio",
        "google",
        "gemini",
        "vllm",
        "llamacpp",
        "llama-cpp",
        "llama.cpp",
        "mlx",
        "mlx-lm",
        "huggingface",
        "replicate",
    }
)


def keeps_reply_text(provider_name: Any, tool_adapter: Any, settings: Any) -> bool:
    """Whether replies of this provider carry nothing but the answer in their text."""
    tools = getattr(settings, "tools", None)
    if getattr(tools, "typed_replies", "auto") == "off":
        return False
    return (
        getattr(tool_adapter, "searches_text", True) is False
        and str(provider_name or "").strip().lower() not in _TEXT_CARRIES_MORE
    )


class ReplyText:
    """Clean reply text only for providers whose text may carry more than the answer.

    ``keeps_text`` is asked each time, because a session can change its provider.
    """

    def __init__(self, sanitizer: Any, keeps_text: Callable[[], bool]) -> None:
        self._sanitizer = sanitizer
        self._keeps_text = keeps_text

    @property
    def keeps_text(self) -> bool:
        return self._keeps_text()

    def sanitize(self, text: str) -> str:
        return text if self.keeps_text else self._sanitizer.sanitize(text)

    def strip_markup(self, text: str) -> str:
        return text if self.keeps_text else self._sanitizer.strip_markup(text)

    def is_garbage_content(self, text: str) -> bool:
        return not self.keeps_text and self._sanitizer.is_garbage_content(text)

    def has_tool_format_confusion(self, text: str | None) -> bool:
        if self.keeps_text:
            return False
        detect = getattr(self._sanitizer, "has_tool_format_confusion", None)
        return bool(detect(text)) if callable(detect) else False

    def is_valid_tool_name(self, name: str) -> bool:
        return self._sanitizer.is_valid_tool_name(name)


__all__ = ["ReplyText", "keeps_reply_text"]
