# Copyright 2025 Vijaykumar Singh <vijay@anvaiops.com>
# SPDX-License-Identifier: Apache-2.0
"""Z.AI model and endpoint-selection policy over Sandhi's typed runtime."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any, Dict, List, Optional

from victor.providers.openai_compat_model_policy import get_openai_compat_provider_spec
from victor.providers.sandhi_openai_compat_policy import SandhiOpenAICompatPolicy

if TYPE_CHECKING:
    from victor.core.provider_messages import Message
    from victor.core.provider_messages import ToolDefinition

logger = logging.getLogger(__name__)

_SPEC = get_openai_compat_provider_spec("zai")
ZAI_BASE_URLS = {name: f"{url}/" for name, url in _SPEC.endpoint_options.items()}
ZAI_MODELS = {model: dict(metadata) for model, metadata in _SPEC.models.items()}


class ZAIProvider(SandhiOpenAICompatPolicy):
    """Victor selects a declared Z.AI plan/region; Sandhi owns those endpoint facts."""

    CONFIG_KEY = "zai"
    DEFAULT_TIMEOUT = 300

    def __init__(
        self,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        timeout: int = DEFAULT_TIMEOUT,
        max_retries: int = 3,
        non_interactive: Optional[bool] = None,
        coding_plan: bool = False,
        endpoint: Optional[str] = None,
        model: Optional[str] = None,
        endpoint_profile: Optional[str] = None,
        disable_thinking: bool = False,
        **kwargs: Any,
    ) -> None:
        # Z.AI's API reasons by default on GLM-5.x and reasoning counts against
        # max_tokens. Callers that enable thinking per request still win; this
        # option only supplies the explicit off switch the API otherwise lacks.
        if not isinstance(disable_thinking, bool):
            raise ValueError("disable_thinking must be a boolean")
        self._disable_thinking = disable_thinking
        self._warned_thinking_not_configurable = False
        suffix_endpoint: Optional[str] = None
        if model and ":" in model:
            candidate = model.rsplit(":", 1)[1]
            if candidate == "anthropic":
                raise ValueError(
                    "Z.AI's Anthropic endpoint is a different protocol and is not admitted "
                    "through the OpenAI-compatible provider"
                )
            if candidate in self.provider_spec().endpoint_options:
                suffix_endpoint = candidate
        selected = endpoint or ("coding" if coding_plan else None) or suffix_endpoint or "standard"
        if selected == "anthropic":
            raise ValueError(
                "Z.AI's Anthropic endpoint is a different protocol and is not admitted "
                "through the OpenAI-compatible provider"
            )
        if selected not in self.provider_spec().endpoint_options:
            available = ", ".join(sorted(self.provider_spec().endpoint_options))
            raise ValueError(f"unknown Z.AI endpoint {selected!r}; expected one of {available}")
        resolved_base = base_url or self.provider_spec().endpoint_options[selected]
        super().__init__(
            api_key=api_key,
            base_url=resolved_base,
            timeout=timeout,
            max_retries=max_retries,
            non_interactive=non_interactive,
            endpoint_profile=endpoint_profile or "openai_terminal_chunk_usage",
            **kwargs,
        )

    def _neutral_request(
        self,
        messages: List[Message],
        model: str,
        temperature: float,
        max_tokens: int,
        tools: Optional[List[ToolDefinition]],
        **kwargs: Any,
    ) -> Dict[str, Any]:
        # The Sandhi transport reads a portable thinking intent from the request
        # kwargs, not from ``_get_provider_params``. Supply the explicit "off"
        # unless the caller stated its own intent, and only when the model's
        # Sandhi descriptor declares configurable thinking: the binding rejects
        # the intent with a 400 for models it does not know that way.
        if self._disable_thinking and kwargs.get("thinking") is None:
            # Endpoint-suffixed spellings ("glm-5.3-flash:coding") name the same model.
            descriptor = self._sandhi_model_descriptor(self._clean_model_name(model))
            thinking = descriptor.get("thinking") if isinstance(descriptor, dict) else None
            if (
                isinstance(thinking, dict)
                and thinking.get("supported") is True
                and thinking.get("can_disable") is True
            ):
                kwargs["thinking"] = {"enabled": False}
            elif not self._warned_thinking_not_configurable:
                self._warned_thinking_not_configurable = True
                logger.warning(
                    "disable_thinking is set for %s, but its Sandhi descriptor does not "
                    "declare configurable thinking; the API default applies",
                    model,
                )
        return super()._neutral_request(messages, model, temperature, max_tokens, tools, **kwargs)

    def _clean_model_name(self, model: str) -> str:
        if model and ":" in model:
            name, suffix = model.rsplit(":", 1)
            if suffix in self.provider_spec().endpoint_options:
                return name
        return model

    def _get_provider_params(
        self,
        model: str,
        temperature: float,
        max_tokens: int,
        thinking: bool = False,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        effort = kwargs.get("reasoning_effort")
        if effort is not None and effort not in ("low", "high", "max"):
            raise ValueError("GLM-5.3 reasoning_effort must be low, high or max")
        params: Dict[str, Any] = {"temperature": temperature, "max_tokens": max_tokens}
        if thinking:
            params["thinking"] = {"type": "enabled"}
        elif self._disable_thinking:
            params["thinking"] = {"type": "disabled"}
        return params

    def _extract_response_metadata(self, message: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        reasoning = message.get("reasoning_content")
        return {"reasoning_content": reasoning} if reasoning else None

    def _extract_stream_metadata(self, delta: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        reasoning = delta.get("reasoning_content")
        return {"reasoning_content": reasoning, "thinking_mode": True} if reasoning else None

    def context_window(self, model: Optional[str] = None) -> int:
        return super().context_window(self._clean_model_name(model or ""))

    def get_context_window(self, model: str) -> int:
        return self.context_window(model)


__all__ = ["ZAI_BASE_URLS", "ZAI_MODELS", "ZAIProvider"]
