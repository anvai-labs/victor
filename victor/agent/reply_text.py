# Copyright 2026 Vijaykumar Singh <vijay@anvaiops.com>
# Licensed under the Apache License, Version 2.0 (the "License").

"""Decide whether the text of a reply is kept as the model wrote it (FEP-0053)."""

from __future__ import annotations

from collections.abc import Callable
from ipaddress import ip_address
from typing import Any
from urllib.parse import urlsplit

from victor.providers.registry import ProviderRegistry

# Vendors that serve their own models and label reasoning and tool calls themselves.
# Every other provider keeps the old clean-up until it has been measured: local servers
# and hosts of open models may put reasoning or calls inside the answer text.
_LABELS_EVERY_PART = frozenset(
    {"anthropic", "bedrock", "deepseek", "mistral", "moonshot", "openai", "qwen", "xai", "zai"}
)
_OPENAI_HOSTS = ("openai.com", "chatgpt.com")


def _is_another_server(vendor: str, provider: Any) -> bool:
    """Whether the vendor's provider was pointed at a compatible server instead."""
    provider = getattr(provider, "_base_provider", provider)  # a team member's is wrapped
    base_url = getattr(provider, "base_url", None)
    if not isinstance(base_url, str) or not base_url:
        return False
    if getattr(provider, "_auth_mode", None) == "gateway":
        return False  # Sandhi, which passes the vendor's labelled parts on
    host = urlsplit(base_url).hostname or ""
    if vendor == "openai":
        return not any(host == known or host.endswith(f".{known}") for known in _OPENAI_HOSTS)
    try:
        return not ip_address(host).is_global
    except ValueError:
        return "." not in host or host.endswith((".local", ".internal", ".lan"))


def keeps_reply_text(
    provider_name: Any, tool_adapter: Any, settings: Any, provider: Any = None
) -> bool:
    """Whether replies of this provider carry nothing but the answer in their text."""
    tools = getattr(settings, "tools", None)
    if getattr(tools, "typed_replies", "auto") == "off":
        return False
    name = str(provider_name or "").strip().lower()
    name = ProviderRegistry.get_aliases().get(name, name)
    if getattr(tool_adapter, "searches_text", True) is not False:
        return False
    if name == "ollama":  # Its own adapter decides per model.
        return getattr(tool_adapter, "provider_name", None) == "ollama"
    return name in _LABELS_EVERY_PART and not _is_another_server(name, provider)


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
