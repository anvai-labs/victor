# Copyright 2025 Vijaykumar Singh <vijay@anvaiops.com>
# SPDX-License-Identifier: Apache-2.0

"""Turn the tool calls a provider reports into calls that are safe to run (FEP-0053).

Every provider path uses :func:`finish_tool_calls`, streamed or not, so they share one
rule: if any call in a reply is malformed, or the reply was cut off, none of its calls
run. Each call is still returned, marked ``_invalid`` with a reason, so the pipeline
answers it with an error and the conversation stays valid for the provider.

No I/O and no imports beyond the standard library: this moves to the shared core.
"""

from __future__ import annotations

import json
from typing import Any, Dict, Iterable, List, Mapping, NoReturn, Optional, Tuple

# Finish reasons that mean the model did not get to the end of its reply.
_CUT_OFF_REASONS = frozenset(
    {
        "length",
        "max_tokens",
        "model_context_window_exceeded",
        "content_filter",
        "content_filtered",
        "guardrail_intervened",
        "safety",
        "recitation",
        "blocklist",
        "prohibited_content",
        "spii",
        "malformed_function_call",
    }
)


def _unique_keys(pairs: List[Tuple[str, Any]]) -> Dict[str, Any]:
    result: Dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"the key {key!r} appears twice")
        result[key] = value
    return result


def _reject_constant(name: str) -> NoReturn:
    raise ValueError(f"{name} is not valid JSON")


def parse_arguments(raw: Any) -> Dict[str, Any]:
    """Read tool-call arguments without repairing them.

    No arguments at all means an empty object. Line breaks inside strings are accepted
    although JSON wants them escaped, because their meaning is clear.

    Raises:
        ValueError: The arguments are not one complete JSON object with unique keys.
    """
    if raw is None:
        return {}
    if isinstance(raw, str):
        if not raw.strip():
            return {}
        try:
            raw = json.loads(
                raw,
                strict=False,
                object_pairs_hook=_unique_keys,
                parse_constant=_reject_constant,
            )
        except json.JSONDecodeError as exc:
            raise ValueError(f"they are not complete JSON ({exc.msg})") from None
        except RecursionError:
            raise ValueError("they are nested too deeply") from None
    if not isinstance(raw, dict):
        raise ValueError(f"they must be one JSON object, not {type(raw).__name__}")
    return raw


def finish_tool_calls(
    calls: Optional[Iterable[Mapping[str, Any]]], finish_reason: Any = None
) -> Optional[List[Dict[str, Any]]]:
    """Return the calls of one finished reply, ready to run or all marked invalid.

    Args:
        calls: The provider's calls, each with ``id``, ``name`` and ``arguments``.
            Arguments are the provider's own text, or an object it already decoded.
        finish_reason: Why the reply ended, in the provider's words.
    """
    finished: List[Dict[str, Any]] = []
    problems: Dict[int, str] = {}
    # Providers that number calls from 1 leave an empty first entry. It is not a call.
    present = [
        call for call in calls or () if call.get("name") or call.get("id") or call.get("arguments")
    ]
    for index, call in enumerate(present):
        name = call.get("name")
        arguments: Dict[str, Any] = {}
        if not isinstance(name, str) or not name.strip():
            name = "unknown"
            problems[index] = "The tool call has no tool name."
        else:
            try:
                arguments = parse_arguments(call.get("arguments"))
            except ValueError as exc:
                problems[index] = f"The arguments for '{name}' could not be read: {exc}."
        finished.append({"id": call.get("id"), "name": name, "arguments": arguments})
    if not finished:
        return None

    reason = str(getattr(finish_reason, "value", finish_reason) or "").lower()
    if reason in _CUT_OFF_REASONS:
        shared = f"The reply was cut off ({reason}), so its tool calls cannot be trusted."
        problems = dict.fromkeys(range(len(finished)), shared)
    for index, item in enumerate(finished):
        if problems:
            item["_invalid"] = True
            item["_error"] = (
                f"{problems[index]} Nothing was run. Send the call again."
                if index in problems
                else "Not run, because another call in the same reply was malformed. "
                "Send this call again too."
            )
    return finished


class ToolCallBuffer:
    """Collect the tool calls of one streamed reply from its fragments."""

    def __init__(self) -> None:
        self._calls: Dict[int, Dict[str, Any]] = {}

    def start(self, index: int, call_id: Any, name: Any) -> None:
        self._calls[index] = {"id": call_id, "name": name, "arguments": ""}

    def append(self, index: int, fragment: str) -> None:
        call = self._calls.setdefault(index, {"id": None, "name": "", "arguments": ""})
        call["arguments"] += fragment

    def finish(self, finish_reason: Any = None) -> Optional[List[Dict[str, Any]]]:
        return finish_tool_calls(
            (self._calls[index] for index in sorted(self._calls)), finish_reason
        )


__all__ = ["ToolCallBuffer", "finish_tool_calls", "parse_arguments"]
