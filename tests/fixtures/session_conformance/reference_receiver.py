"""Bounded incremental v2 classification reference for tests, not a consumer SDK."""

from decimal import Decimal, InvalidOperation
import json
from pathlib import Path
import re
from collections.abc import Iterable
from typing import NoReturn, cast

from jsonschema import Draft202012Validator


def load_schema() -> Draft202012Validator:
    root = Path(__file__).resolve().parents[3]
    content = (root / "docs/architecture/contracts/session-stream-preview.schema.json").read_text(
        encoding="utf-8"
    )
    return Draft202012Validator(json.loads(content))


def _unique_names(pairs: Iterable[tuple[str, object]]) -> dict[str, object]:
    names: dict[str, object] = {}
    for key, value in pairs:
        if key in names:
            raise ValueError("repeated decoded member name")
        names[key] = value
    return names


def _invalid_constant(value: str) -> NoReturn:
    raise ValueError(f"not JSON: {value}")


class ReferenceReceiver:
    """One bounded record buffer and a terminal/fault latch."""

    def __init__(self, schema: Draft202012Validator, limit: int) -> None:
        self.schema = schema
        self.limit = limit
        self.record = bytearray()
        self.line_size = 0
        self.skip_lf = False
        self.outcome: str | None = None
        self.peak = 0

    def feed(self, chunk: bytes) -> None:
        for byte in chunk:
            if self.outcome is not None:
                return  # Classification is separate from HTTP drain.
            if self.skip_lf:
                self.skip_lf = False
                if byte == 10:
                    continue
            if byte in (10, 13):
                self.skip_lf = byte == 13
                if self.line_size == 0:
                    self._complete_record()
                    self.record.clear()
                    continue
                byte = 10
                self.line_size = 0
            else:
                self.line_size += 1
            if len(self.record) == self.limit:
                self.outcome = "unknown"
                self.record.clear()
                return
            self.record.append(byte)
            self.peak = max(self.peak, len(self.record))

    def _complete_record(self) -> None:
        try:
            decoded = self.record.decode("utf-8", errors="strict")
            lines = []
            for row in decoded.split("\n"):
                field, _, value = row.partition(":")
                if field == "data":
                    lines.append(value.removeprefix(" "))
            if not lines:
                return
            frame = json.loads(
                "\n".join(lines),
                object_pairs_hook=_unique_names,
                parse_constant=_invalid_constant,
                parse_float=Decimal,
            )
        except (ValueError, InvalidOperation, RecursionError):
            self.outcome = "unknown"
            return
        event = frame.get("event") if isinstance(frame, dict) else None
        if (
            isinstance(event, str)
            and frame.get("v") == 2
            and re.fullmatch(r"[a-z][a-z0-9_]{0,63}", event)
            and event not in {"content", "turn_end"}
        ):
            return
        if not self.schema.is_valid(frame):
            self.outcome = "unknown"
        elif event == "turn_end":
            self.outcome = cast(str, frame["outcome"])

    def finish(self) -> str:
        return self.outcome or "unknown"
