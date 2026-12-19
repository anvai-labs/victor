# Copyright 2025 Vijaykumar Singh <vijay@anvaiops.com>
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

"""Compact UTF-8 JSON for persisted data and tool messages, using the standard library."""

from __future__ import annotations

import json
import math
from dataclasses import fields, is_dataclass
from datetime import date, time
from enum import Enum
from typing import Any, Never, Optional, Union
from uuid import UUID


def _reject_constant(value: str) -> Never:
    raise json.JSONDecodeError("Invalid JSON number", value, 0)


def _finite_float(value: str) -> float:
    number = float(value)
    if not math.isfinite(number):
        _reject_constant(value)
    return number


def json_dumps(
    obj: Any,
    *,
    sort_keys: bool = False,
    indent: bool = False,
    ensure_ascii: bool = False,
    default: Optional[Any] = None,
    separators: Any = None,
    **_extra: Any,
) -> str:
    """Keep the existing wire format: UTF-8, compact or two-space indented."""

    def encode(value: Any) -> Any:
        if isinstance(value, Enum):
            return value.value
        if isinstance(value, (date, time)):
            return value.isoformat()
        if isinstance(value, UUID):
            return str(value)
        if is_dataclass(value) and not isinstance(value, type):
            return {
                f.name: getattr(value, f.name) for f in fields(value) if not f.name.startswith("_")
            }
        if default is not None:
            return default(value)
        raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")

    def dump(value: Any) -> str:
        return json.dumps(
            value,
            default=encode,
            ensure_ascii=False,
            sort_keys=sort_keys,
            indent=2 if indent else None,
            separators=None if indent else (",", ":"),
        )

    try:
        text = dump(obj)
        # Parse nonfinite tokens without rewriting quoted strings or invoking
        # the caller's default callback a second time.
        if "NaN" in text or "Infinity" in text:
            text = dump(json.loads(text, parse_constant=lambda _: None))
        if not text.isascii():
            text.encode("utf-8")
        return text
    except (ValueError, RecursionError) as exc:
        raise TypeError("Cannot encode value as UTF-8 JSON") from exc


def json_dumps_bytes(
    obj: Any,
    *,
    sort_keys: bool = False,
    default: Optional[Any] = None,
) -> bytes:
    """Serialize to the same UTF-8 representation as the text facade."""
    return json_dumps(obj, sort_keys=sort_keys, default=default).encode("utf-8")


def json_loads(data: Union[str, bytes, bytearray, memoryview]) -> Any:
    """Decode UTF-8 only and reject non-JSON numbers and unpaired surrogates."""
    if not isinstance(data, (str, bytes, bytearray, memoryview)):
        raise json.JSONDecodeError("Expected text or a byte buffer", "", 0)
    try:
        if isinstance(data, memoryview):
            data = data.tobytes()
        text = data if isinstance(data, str) else data.decode("utf-8")
        result = json.loads(text, parse_constant=_reject_constant, parse_float=_finite_float)
        if "\\u" in text:
            json.dumps(result, ensure_ascii=False).encode("utf-8")
        elif isinstance(data, str) and not text.isascii():
            text.encode("utf-8")
    except json.JSONDecodeError:
        raise
    except (ValueError, RecursionError) as exc:
        raise json.JSONDecodeError("Invalid UTF-8 JSON", "", 0) from exc
    return result
