# Copyright 2025 Vijaykumar Singh <vijay@anvaiops.com>
# SPDX-License-Identifier: Apache-2.0

"""Turn the tool calls a provider reports into calls that are safe to run (FEP-0053).

Every path for calls that a provider labels as calls uses :func:`finish_tool_calls`,
streamed or not, so they share one rule: if any call in a reply is malformed, or the reply
was cut off, none of its calls run. Each call is still returned, marked ``_invalid`` with a
reason, so the pipeline answers it with an error and the conversation stays valid for the
provider. Calls found in answer text by the older text parsers do not pass through here.

No I/O and no imports beyond the standard library: this moves to the shared core.
"""

from __future__ import annotations

import json
import math
import uuid
from typing import Any, Dict, Iterable, List, Mapping, NoReturn, Optional, Tuple

# The outcome kind the pipeline reports for a call that is refused here.
MALFORMED_TOOL_CALL = "malformed_tool_call"

# Finish reasons that mean the reply was longer than allowed.
_TOO_LONG_REASONS = frozenset(
    {"length", "max_tokens", "model_length", "model_context_window_exceeded"}
)
# Other finish reasons that mean the model did not get to the end of its reply.
_CUT_OFF_REASONS = _TOO_LONG_REASONS | frozenset(
    {
        "content_filter",
        "content_filtered",
        "guardrail_intervened",
        "safety",
        "recitation",
        "blocklist",
        "prohibited_content",
        "spii",
        "model_armor",
        "sensitive",
        "language",
        "malformed_function_call",
        "unexpected_tool_call",
        "error",
        "network_error",
        "insufficient_system_resource",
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


def _finite(text: str) -> float:
    value = float(text)
    if not math.isfinite(value):
        raise ValueError(f"the number {text} is too large")
    return value


def _reason_text(finish_reason: Any) -> str:
    return str(getattr(finish_reason, "value", finish_reason) or "").lower()


def is_cut_off(finish_reason: Any) -> bool:
    """Whether the model did not get to the end of its reply."""
    return _reason_text(finish_reason) in _CUT_OFF_REASONS


def parse_arguments(raw: Any) -> Dict[str, Any]:
    """Read tool-call arguments without repairing them.

    No arguments at all, or ``null``, means an empty object. Line breaks inside strings are accepted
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
                parse_float=_finite,
            )
        except json.JSONDecodeError as exc:
            raise ValueError(f"they are not complete JSON ({exc.msg})") from None
        except RecursionError:
            raise ValueError("they are nested too deeply") from None
        if raw is None:
            return {}
    if not isinstance(raw, dict):
        raise ValueError(f"they must be one JSON object, not {type(raw).__name__}")
    return raw


def _refuse(call: Dict[str, Any], error: str) -> None:
    call["_invalid"] = True
    call["_error"] = error
    call["_outcome"] = MALFORMED_TOOL_CALL


def refuse_tool_calls(calls: Optional[List[Dict[str, Any]]], problem: str) -> None:
    """Mark every call of a reply invalid because of a problem with the whole reply."""
    for call in calls or ():
        if not call.get("_invalid"):
            _refuse(call, f"{problem} Nothing was run. Send the call again.")


def without_marks(calls: Any) -> Any:
    """Return the calls as the model made them, without Victor's own marks.

    Calls that carry no marks are returned as they are, not copied.
    """

    def marks(call: Any) -> List[Any]:
        return [key for key in call if str(key).startswith("_")] if isinstance(call, dict) else []

    if not isinstance(calls, (list, tuple)) or not any(marks(call) for call in calls):
        return calls
    return [
        {key: call[key] for key in call if key not in marks(call)} if marks(call) else call
        for call in calls
    ]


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
        # A call without an id could not be answered.
        call_id = call.get("id") or f"call_{uuid.uuid4().hex[:12]}"
        finished.append({"id": call_id, "name": name, "arguments": arguments})
    if not finished:
        return None

    reason = _reason_text(finish_reason)
    if reason in _CUT_OFF_REASONS:
        advice = (
            "The same call would be cut off again. Send a smaller one, for example by writing "
            "a large file in several parts."
            if reason in _TOO_LONG_REASONS
            else "Send the call again."
        )
        for item in finished:
            _refuse(item, f"The reply was cut off ({reason}). Nothing was run. {advice}")
    elif problems:
        for index, item in enumerate(finished):
            _refuse(
                item,
                (
                    f"{problems[index]} Nothing was run. Send the call again."
                    if index in problems
                    else "Not run, because another call in the same reply was malformed. "
                    "Send this call again too."
                ),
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


__all__ = [
    "MALFORMED_TOOL_CALL",
    "ToolCallBuffer",
    "finish_tool_calls",
    "parse_arguments",
    "refuse_tool_calls",
    "without_marks",
]
