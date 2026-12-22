# Copyright 2025 Vijaykumar Singh <vijay@anvaiops.com>
# SPDX-License-Identifier: Apache-2.0
"""DeepSeek model/repair policy over Sandhi's typed runtime."""

from __future__ import annotations

import logging
from contextlib import aclosing
import re
import uuid
from typing import Any, AsyncIterator, Dict, List, Optional

from victor.core.json_utils import json_loads
from victor.providers.base import CompletionResponse, Message, StreamChunk, ToolDefinition
from victor.providers.openai_compat_model_policy import get_openai_compat_provider_spec
from victor.providers.sandhi_openai_compat_policy import SandhiOpenAICompatPolicy
from victor.providers.tool_call_reader import finish_tool_calls

logger = logging.getLogger(__name__)
_SPEC = get_openai_compat_provider_spec("deepseek")
DEFAULT_BASE_URL = _SPEC.base_url
DEEPSEEK_MODELS = {model: dict(metadata) for model, metadata in _SPEC.models.items()}


class DeepSeekProvider(SandhiOpenAICompatPolicy):
    """Victor model constraints and malformed-DSML repair for DeepSeek."""

    CONFIG_KEY = "deepseek"
    DEFAULT_TIMEOUT = 120
    RETRY_ATTEMPTS = 5
    MAX_API_TIMEOUT = 120

    def __init__(self, *args: Any, timeout: int = DEFAULT_TIMEOUT, **kwargs: Any) -> None:
        super().__init__(*args, timeout=min(timeout, self.MAX_API_TIMEOUT), **kwargs)

    def _get_provider_params(
        self, model: str, temperature: float, max_tokens: int, **kwargs: Any
    ) -> Dict[str, Any]:
        params: Dict[str, Any] = {"max_tokens": max_tokens}
        if not self._is_reasoner(model):
            params["temperature"] = temperature
        return params

    @staticmethod
    def _is_reasoner(model: str) -> bool:
        normalized = model.lower()
        return "reasoner" in normalized or "r1" in normalized

    def _filter_tools_for_model(
        self, model: str, tools: Optional[List[ToolDefinition]]
    ) -> Optional[List[ToolDefinition]]:
        return None if tools and self._is_reasoner(model) else tools

    def get_context_window(self, model: str) -> int:
        return self.context_window(model)

    _DSML_OPEN = re.compile(r"<｜{1,2}DSML｜{1,2}tool_calls\s*>", re.IGNORECASE)
    _DSML_INVOKE = re.compile(
        r'<｜{1,2}DSML｜{1,2}invoke\s+name="([^"]+)"\s*>(.*?)</｜{0,2}DSML｜{0,2}invoke\s*>',
        re.DOTALL | re.IGNORECASE,
    )
    _DSML_INVOKE_OPEN = re.compile(r"<｜{1,2}DSML｜{1,2}invoke\b", re.IGNORECASE)
    _DSML_PARAM = re.compile(
        r'<｜{1,2}DSML｜{1,2}parameter\s+name="([^"]+)"\s+string="(true|false)"\s*>(.*?)</｜{0,2}DSML｜{0,2}parameter\s*>',
        re.DOTALL | re.IGNORECASE,
    )

    @classmethod
    def _parse_dsml_tool_calls(
        cls, content: str, finish_reason: Optional[str] = None
    ) -> Optional[List[Dict[str, Any]]]:
        if not cls._DSML_OPEN.search(content):
            return None
        calls: List[Dict[str, Any]] = []
        for invoke in cls._DSML_INVOKE.finditer(content):
            calls.append(
                {
                    "id": f"call_{uuid.uuid4().hex[:8]}",
                    "name": invoke.group(1).strip(),
                    "arguments": cls._parse_dsml_arguments(invoke.group(2)),
                }
            )
        # An opening tag outside the complete calls belongs to an unfinished one.
        unfinished = cls._DSML_INVOKE_OPEN.search(cls._DSML_INVOKE.sub("", content))
        if unfinished:
            name = re.match(r'\s+name="([^"]+)"', unfinished.string[unfinished.end() :])
            calls.append({"name": name.group(1) if name else "unknown", "arguments": "{"})
        return finish_tool_calls(calls, finish_reason)

    @classmethod
    def _parse_dsml_arguments(cls, body: str) -> Any:
        """Arguments of one call, or its raw text when any part cannot be read.

        The text is not JSON, so the shared reader then refuses the reply.
        """
        arguments: Dict[str, Any] = {}
        for name, is_text, raw in cls._DSML_PARAM.findall(body):
            name, raw = name.strip(), raw.strip()
            if name in arguments:
                return body
            try:
                arguments[name] = raw if is_text.lower() == "true" else json_loads(raw)
            except Exception:
                return body
        # Leaving out a parameter could turn, say, a dry run into a real one.
        return body if cls._DSML_PARAM.sub("", body).strip() else arguments

    def _parse_response(self, result: Dict[str, Any], model: str) -> CompletionResponse:
        return self._repair_dsml(super()._parse_response(result, model))

    def _completion_from_typed(self, response: Dict[str, Any], model: str) -> CompletionResponse:
        return self._repair_dsml(super()._completion_from_typed(response, model))

    def _repair_dsml(self, response: CompletionResponse) -> CompletionResponse:
        if self.text_response_mode == "structured":
            return response
        if response.tool_calls:
            return response
        calls = self._parse_dsml_tool_calls(response.content or "", response.stop_reason)
        if not calls:
            return response
        logger.debug("deepseek: recovered %d tool call(s) from DSML content", len(calls))
        return response.model_copy(
            update={"content": "", "tool_calls": calls, "stop_reason": "tool_calls"}
        )

    async def stream(
        self,
        messages: List[Message],
        *,
        model: str,
        temperature: float = 0.7,
        max_tokens: int = 4096,
        tools: Optional[List[ToolDefinition]] = None,
        **kwargs: Any,
    ) -> AsyncIterator[StreamChunk]:
        buffered: List[StreamChunk] = []
        async with aclosing(
            super().stream(
                messages,
                model=model,
                temperature=temperature,
                max_tokens=max_tokens,
                tools=tools,
                **kwargs,
            )
        ) as upstream:
            async for chunk in upstream:
                if self.text_response_mode == "structured":
                    yield chunk
                else:
                    buffered.append(chunk)
        if self.text_response_mode == "structured":
            return
        if any(chunk.tool_calls for chunk in buffered):
            for chunk in buffered:
                yield chunk
            return
        finish_reason = next((c.stop_reason for c in reversed(buffered) if c.stop_reason), None)
        calls = self._parse_dsml_tool_calls(
            "".join(chunk.content for chunk in buffered), finish_reason
        )
        if calls:
            yield StreamChunk(content="", tool_calls=calls, stop_reason="tool_calls", is_final=True)
            return
        for chunk in buffered:
            yield chunk


__all__ = ["DEEPSEEK_MODELS", "DEFAULT_BASE_URL", "DeepSeekProvider"]
