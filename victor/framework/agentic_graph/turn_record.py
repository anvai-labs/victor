# Copyright 2026 Vijaykumar Singh <vijay@anvaiops.com>
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Durable ACT observations for the StateGraph agentic loop.

``TurnResult`` remains the live runtime primitive returned by ACT.  It may carry
provider-specific metadata and run-local objects, and therefore is not a durable
graph-state value.  ``TurnRecord`` is the explicit JSON-safe projection needed by
EVALUATE, publication, and checkpoint/resume.  A run-owned channel retains only
the latest completed record for timeout recovery; it never transports live
objects through a module-global ContextVar.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from datetime import date, time, timedelta
from decimal import Decimal
from enum import Enum
from pathlib import PurePath
from typing import Any, Dict, List, Literal, Optional
from uuid import UUID

from pydantic import BaseModel, Field

from victor.providers.tool_call_reader import without_marks

TURN_RECORD_SCHEMA_VERSION = "victor.turn.record.v1"

# Exact lowercase field names that must never enter durable turn state.  This is
# deliberately a fail-closed denylist for common credential/raw-provider fields;
# unknown object types are rejected separately by _durable_value().
_NON_DURABLE_FIELD_NAMES = frozenset(
    {
        "access_token",
        "api_key",
        "authorization",
        "client_secret",
        "credential",
        "credentials",
        "password",
        "provider_response",
        "raw_provider_response",
        "raw_response",
        "refresh_token",
        "secret",
        "virtual_key",
    }
)


# Names such as "X-Api-Key", "dbPassword" or "auth" also say that a value is a credential.
# Plural "tokens" and paging tokens do not: usage counts must not withhold a turn.
_WORD_BREAK = re.compile(r"(?<=[a-z0-9])(?=[A-Z])|[^A-Za-z0-9]+")
_CREDENTIAL_NAME = re.compile(
    r"(?:^|_)(?:auth|authorization|passwords?|passwd|passphrase|secrets?|credentials?|cookies?"
    r"|(?:api|secret|private|access|virtual|signing|encryption)_?keys?"
    r"|(?<!next_)(?<!page_)(?<!continuation_)token)$"
)

_NOT_STORED = "[not stored]"
# What a tool result keeps when its turn handled a credential: which call it was, and
# how the pipeline judged it. Everything a tool returned is left out.
_RESULT_FACTS = (
    "id",
    "call_id",
    "tool_call_id",
    "name",
    "tool",
    "tool_name",
    "success",
    "skipped",
    "outcome_kind",
    "block_source",
    "retryable",
)
# Plain values that cannot hold a named field. Any other object might.
_PLAIN_TYPES = (str, bytes, int, float, Enum, PurePath, date, time, timedelta, Decimal, UUID)


def _durable_value(value: Any, *, omit: bool = False) -> Any:
    """Return a JSON-compatible projection without accepting runtime handles.

    By default a sensitive field or an unsupported value raises. With ``omit`` the
    field is dropped and the value becomes a short marker.
    """
    if isinstance(value, float) and not math.isfinite(value):
        if omit:
            return "[not stored: non-finite float]"
        raise TypeError("Non-finite floats are not JSON-compatible")
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, Enum):
        return _durable_value(value.value, omit=omit)
    if isinstance(value, dict):
        durable: Dict[str, Any] = {}
        for key, item in value.items():
            durable_key = str(key)
            if durable_key.lower() in _NON_DURABLE_FIELD_NAMES:
                if omit:
                    continue  # the checkpoint refuses the name itself, so drop it
                raise ValueError(f"Refusing durable turn field {durable_key!r}")
            durable[durable_key] = _durable_value(item, omit=omit)
        return durable
    if isinstance(value, (set, frozenset)):
        projected = [_durable_value(item, omit=omit) for item in value]
        return sorted(
            projected,
            key=lambda item: json.dumps(item, sort_keys=True, separators=(",", ":")),
        )
    if isinstance(value, (list, tuple)):
        return [_durable_value(item, omit=omit) for item in value]
    if isinstance(value, BaseModel):
        return _durable_value(value.model_dump(mode="json"), omit=omit)
    if omit:
        return f"[not stored: {type(value).__name__}]"
    raise TypeError(f"Value of type {type(value).__name__} is not JSON-compatible")


def _names_credential(name: Any) -> bool:
    if isinstance(name, bytes):
        name = name.decode(errors="replace")
    words = _WORD_BREAK.sub("_", str(name)).strip("_").lower()
    return bool(_CREDENTIAL_NAME.search(words))


def _named_pairs(value: Any) -> List[Any]:
    """Fields of ``value``, including ``{"name": ..., "value": ...}`` and header lists."""
    pairs = list(value.items())
    if "value" in value:
        pairs += [(value[key], value["value"]) for key in ("name", "key") if value.get(key)]
    for key, items in value.items():
        if str(key).lower().endswith("headers") and isinstance(items, (list, tuple)):
            pairs += [i for i in items if isinstance(i, (list, tuple)) and len(i) == 2]
    return pairs


def _may_hold_credential(value: Any) -> bool:
    """Whether ``value`` has a filled credential field, or an object nobody can check."""
    if value is None or isinstance(value, _PLAIN_TYPES):
        return False
    if isinstance(value, BaseModel):
        value = value.model_dump()
    if isinstance(value, dict):
        for key, item in _named_pairs(value):
            if item and not isinstance(item, bool) and _names_credential(key):
                # A number of a "token" is a count or a limit, not a credential.
                if not (isinstance(item, (int, float)) and str(key).lower().endswith("token")):
                    return True
            if _may_hold_credential(item):
                return True
        return False
    if isinstance(value, (list, tuple, set, frozenset)):
        return any(_may_hold_credential(item) for item in value)
    return True


def _unique_fields(pairs: List[Any]) -> Dict[str, Any]:
    fields = dict(pairs)
    if len(fields) != len(pairs):
        raise ValueError("A field appears twice, so one of its values cannot be seen")
    return fields


def _call_arguments(call: Any) -> List[Any]:
    """Arguments of a tool call or its result. Some providers send them as JSON text.

    Raises:
        ValueError: The text cannot be read.
    """
    if not isinstance(call, dict):
        return []
    found = []
    function = call.get("function")
    function = function if isinstance(function, dict) else {}
    for arguments in (call.get("arguments"), call.get("args"), function.get("arguments")):
        if isinstance(arguments, (str, bytes)) and arguments.strip():
            arguments = json.loads(arguments, object_pairs_hook=_unique_fields)
            if arguments is not None and not isinstance(arguments, (dict, list)):
                raise ValueError("Tool-call arguments are not an object")
        found.append(arguments)
    return found


def _turn_may_hold_credential(result: Any) -> bool:
    response = getattr(result, "response", None)
    calls = getattr(response, "tool_calls", None)
    calls = calls if isinstance(calls, (list, tuple)) else ()
    results = getattr(result, "tool_results", None)
    try:
        return _may_hold_credential(
            [
                results,
                getattr(result, "follow_up_suggestions", None),
                getattr(response, "metadata", None),
                getattr(response, "usage", None),
                calls,
                [_call_arguments(call) for call in (*calls, *(results or ()))],
            ]
        )
    except Exception:
        return True  # it cannot be read, so it cannot be cleared either


def _call_facts(call: Any) -> Dict[str, Any]:
    call = call if isinstance(call, dict) else {}
    function = call.get("function")
    name = call.get("name") or (function.get("name") if isinstance(function, dict) else None)
    facts = {"id": call.get("id"), "name": name}
    return {key: item for key, item in facts.items() if isinstance(item, str)}


def _result_facts(result: Any) -> Dict[str, Any]:
    result = result if isinstance(result, dict) else {}
    facts = {
        key: result[key] for key in _RESULT_FACTS if isinstance(result.get(key), (str, bool, int))
    }
    return {**facts, "result": _NOT_STORED, "arguments_unavailable": True}


class TurnResponseRecord(BaseModel):
    """Durable completion-response projection used by turn evaluation."""

    content: str = ""
    role: str = "assistant"
    tool_calls: Optional[List[Dict[str, Any]]] = None
    stop_reason: Optional[str] = None
    usage: Optional[Dict[str, Any]] = None
    model: Optional[str] = None
    metadata: Dict[str, Any] = Field(default_factory=dict)

    @classmethod
    def from_response(cls, response: Any, *, omit: bool = False) -> "TurnResponseRecord":
        tool_calls = without_marks(getattr(response, "tool_calls", None))
        stop_reason = getattr(response, "stop_reason", None)
        usage = getattr(response, "usage", None)
        model = getattr(response, "model", None)
        metadata = getattr(response, "metadata", None)
        content = getattr(response, "content", "")
        if content is None:
            content = ""
        elif not isinstance(content, str):
            raise TypeError(
                f"Completion content of type {type(content).__name__} is not JSON-compatible"
            )
        return cls(
            content=content,
            role=str(_durable_value(getattr(response, "role", "assistant")) or "assistant"),
            tool_calls=(
                _durable_value(tool_calls, omit=omit)
                if isinstance(tool_calls, (list, tuple))
                else None
            ),
            stop_reason=(
                _durable_value(stop_reason) if isinstance(stop_reason, (str, Enum)) else None
            ),
            usage=_durable_value(usage, omit=omit) if isinstance(usage, dict) else None,
            model=_durable_value(model) if isinstance(model, (str, Enum)) else None,
            metadata=_durable_value(metadata, omit=omit) if isinstance(metadata, dict) else {},
        )

    @classmethod
    def facts_only(cls, response: Any) -> "TurnResponseRecord":
        """Keep the answer and the names of the called tools, but nothing the tools handled."""
        content = getattr(response, "content", "")
        content = content if isinstance(content, str) else ""
        metadata = getattr(response, "metadata", None)
        if isinstance(metadata, dict) and metadata.get("deterministic_tool_execution"):
            # This "answer" is a heading followed by the output of the tool.
            content = content.partition("\n")[0]
        calls = getattr(response, "tool_calls", None)
        return cls(
            content=content,
            tool_calls=(
                [_call_facts(call) for call in calls] if isinstance(calls, (list, tuple)) else None
            ),
        )

    def to_completion_response(self) -> Any:
        from victor.core.provider_messages import CompletionResponse

        return CompletionResponse(
            content=self.content,
            role=self.role,
            tool_calls=self.tool_calls,
            stop_reason=self.stop_reason,
            usage=self.usage,
            model=self.model,
            metadata=self.metadata,
        )


class TurnRecord(BaseModel):
    """Versioned, serializable observation of one completed ACT boundary."""

    schema_version: Literal["victor.turn.record.v1"] = TURN_RECORD_SCHEMA_VERSION
    response: TurnResponseRecord
    tool_results: List[Dict[str, Any]] = Field(default_factory=list)
    follow_up_suggestions: List[Dict[str, Any]] = Field(default_factory=list)
    has_tool_calls: bool = False
    tool_calls_count: int = 0
    all_tools_blocked: bool = False
    is_qa_response: bool = False
    disposition: str = "continue"
    tool_signatures: List[str] = Field(default_factory=list)

    @classmethod
    def from_turn_result(cls, result: Any, *, omit: bool = False) -> "TurnRecord":
        """Project one turn into JSON-safe values.

        A credential field or an unsupported value raises. A running loop uses ``omit``
        instead, because its tools have already run and storing them must not end the
        run. Unsupported values then become markers. If the turn handled a credential,
        or holds something that cannot be checked, only its facts and the answer are stored: a credential can be
        echoed in tool text in too many forms to search for. EVALUATE reads the live turn.

        A credential that appears only as text, with no field naming it, is not noticed.
        """
        disposition = getattr(result, "disposition", None)
        from victor.agent.services.turn_execution_runtime import TurnDisposition

        if disposition is None:
            disposition_value = TurnDisposition.CONTINUE.value
        elif isinstance(disposition, TurnDisposition):
            disposition_value = disposition.value
        elif isinstance(disposition, str) and disposition in {
            member.value for member in TurnDisposition
        }:
            disposition_value = disposition
        else:
            raise TypeError(f"Unknown turn disposition: {disposition!r}")
        tool_results = getattr(result, "tool_results", None)
        follow_ups = getattr(result, "follow_up_suggestions", None)
        facts: Dict[str, Any] = {
            "has_tool_calls": bool(getattr(result, "has_tool_calls", False)),
            "tool_calls_count": int(getattr(result, "tool_calls_count", 0) or 0),
            "all_tools_blocked": bool(getattr(result, "all_tools_blocked", False)),
            "is_qa_response": bool(getattr(result, "is_qa_response", False)),
            "disposition": disposition_value,
        }
        response = getattr(result, "response", None)
        if not (omit and _turn_may_hold_credential(result)):
            try:
                signatures = getattr(result, "tool_signatures", None)
                return cls(
                    response=TurnResponseRecord.from_response(response, omit=omit),
                    tool_results=(
                        _durable_value(tool_results, omit=omit)
                        if isinstance(tool_results, (list, tuple))
                        else []
                    ),
                    follow_up_suggestions=(
                        _durable_value(follow_ups, omit=omit)
                        if isinstance(follow_ups, (list, tuple))
                        else []
                    ),
                    tool_signatures=(
                        sorted(_durable_value(signatures))
                        if isinstance(signatures, (set, frozenset, list, tuple))
                        else []
                    ),
                    **facts,
                )
            except Exception:
                if not omit:
                    raise
        return cls(
            response=TurnResponseRecord.facts_only(response),
            tool_results=(
                [_result_facts(item) for item in tool_results]
                if isinstance(tool_results, (list, tuple))
                else []
            ),
            **facts,
        )

    def to_turn_result(self) -> Any:
        from victor.agent.services.turn_execution_runtime import (
            TurnDisposition,
            TurnResult,
        )

        return TurnResult(
            response=self.response.to_completion_response(),
            tool_results=self.tool_results,
            follow_up_suggestions=self.follow_up_suggestions,
            has_tool_calls=self.has_tool_calls,
            tool_calls_count=self.tool_calls_count,
            all_tools_blocked=self.all_tools_blocked,
            is_qa_response=self.is_qa_response,
            disposition=TurnDisposition(self.disposition),
        )

    @property
    def content(self) -> str:
        return self.response.content


@dataclass
class TurnRecordChannel:
    """Latest-record holder owned by one StateGraph run or stream.

    The agentic-loop graph executes ACT/EVALUATE sequentially.  Parallel team or
    workflow graphs must not use this channel; their state values are their own
    durable observation contracts.
    """

    _latest: Optional[TurnRecord] = None
    _latest_live: Any = None

    def publish(self, record: TurnRecord) -> None:
        self._latest = record.model_copy(deep=True)

    def publish_live(self, result: Any) -> None:
        """Cache the run-local ACT object without serializing it into graph state."""
        self._latest_live = result

    @property
    def latest(self) -> Optional[TurnRecord]:
        return self._latest.model_copy(deep=True) if self._latest is not None else None

    @property
    def latest_live(self) -> Any:
        return self._latest_live

    def clear(self) -> None:
        self._latest = None
        self._latest_live = None
