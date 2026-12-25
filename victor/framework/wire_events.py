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

"""Versioned JSON wire contract for agent events (UX P1).

One schema for every surface: the framework's typed events serialize to small,
versioned JSON documents that the web (SSE/WebSocket), CLI, and TUI all render
from — the agent loop stays legible everywhere without per-surface reshaping.

Wire shape (``v`` is the contract version; additive-only within a version):

    {"v": 1, "event": "thinking",    "content": "..."}
    {"v": 1, "event": "tool_call",   "tool": "read", "arguments": {...},
             "call_id": "..."}                                   # call_id optional
    {"v": 1, "event": "tool_result", "tool": "read", "success": true, "result": "...",
             "call_id": "...", "elapsed_ms": 120, "truncated": true}  # last 3 optional
    {"v": 1, "event": "content",     "content": "..."}
    {"v": 1, "event": "reply_start", "reply_id": "...", "replaces": "..."}  # replaces optional
    {"v": 1, "event": "reply_end",   "reply_id": "...", "outcome": "completed", "content": "..."}
                              # FEP-0053, only for a consumer that asked for live replies;
                              # content/thinking then carry reply_id, and reply_end's content
                              # replaces them
    {"v": 1, "event": "error",       "message": "..."}
    {"v": 1, "event": "stream_end"}
    {"v": 1, "event": "stream_end", "error": "...", "success": false}   # UX-02: failure keys,
                                                                   # present only on a failed end
    {"v": 1, "event": "progress",   "content": "50% complete · indexing"}  # UX-02 status line
    {"v": 1, "event": "milestone",  "content": "step 2 of 7"}             # UX-02 plan milestone
    {"v": 1, "event": "member_start","member_id": "m1", "index": 0,
             "formation": "sequential"}                          # ADR-023 team lanes
    {"v": 1, "event": "member_completed", "member_id": "m1", "success": true,
             "content": "..."}                # also member_error (success:false); index/content optional

Design notes:
- ``to_wire_event`` returns ``None`` for event types outside the v1 contract
  (tool_progress, stage_change, …) — they can be admitted additively later.
- ``TOOL_ERROR`` maps onto ``tool_result`` with ``success: false`` — tool
  fidelity stays closed over the tool_call/tool_result pair.
- ``progress``/``milestone`` (UX-02) and the ``stream_end`` failure keys were
  admitted additively within v1 — consumers must already tolerate new event
  kinds and new optional keys (FEP-0039 forward-compatibility rule).
- Tool results are made JSON-safe and size-bounded: UIs render previews;
  full results belong to the conversation, not the event stream.
- ``tool_result.result`` is always the human-readable output string, never the
  internal tool-pipeline payload dict; ``call_id`` correlates parallel tool
  calls with their results, ``elapsed_ms`` carries the measured duration, and
  ``truncated`` flags output bounded upstream or on the wire (all additive,
  UX P3).
"""

from __future__ import annotations

import json
from contextlib import aclosing
from typing import Any, AsyncIterator, Dict, Optional

from victor.core.async_utils import aclosing_if_supported
from victor.core.provider_messages import REPLY_METADATA_KEY

WIRE_VERSION = 1

# The v1 contract core: these event types cross the wire on every surface.
# progress/milestone joined additively for UX-02 plan/progress delivery.
WIRE_EVENT_TYPES = frozenset(
    {
        "thinking",
        "tool_call",
        "tool_result",
        "content",
        "error",
        "stream_end",
        "progress",
        "milestone",
        "reply_start",
        "reply_end",
    }
)

# Additive team-member lifecycle events (ADR-023 / FEP-0028 pillar 3). Emitted only during
# multi-agent team turns; consumers that don't render lanes ignore them. Kept separate from
# the core set (eight types since UX-02 admitted progress/milestone).
from victor.framework.member_event_sink import (
    MEMBER_THROTTLED,
    MEMBER_SPOKE,
    MEMBER_HANDOFF,
    TEAM_FORMATION_WARNING,
)

MEMBER_WIRE_EVENT_TYPES = frozenset(
    {
        "member_start",
        "member_completed",
        "member_error",
        MEMBER_THROTTLED,
        MEMBER_SPOKE,
        MEMBER_HANDOFF,
    }
)

# Tool results larger than this are truncated on the wire (UIs show previews;
# the full result lives in the conversation, not the event stream).
MAX_RESULT_CHARS = 16_384


def _json_safe(value: Any, *, max_chars: int = MAX_RESULT_CHARS) -> Any:
    """Coerce an arbitrary tool result into a JSON-safe, size-bounded value."""
    if value is None or isinstance(value, (bool, int, float)):
        return value
    if not isinstance(value, str):
        try:
            json.dumps(value)
        except (TypeError, ValueError):
            value = str(value)
        else:
            return value
    if len(value) > max_chars:
        return value[:max_chars] + f"… [truncated {len(value) - max_chars} chars]"
    return value


def _reply_details(event: Any) -> Dict[str, Any]:
    """Which live reply an event belongs to, if any."""
    details = (getattr(event, "metadata", None) or {}).get(REPLY_METADATA_KEY)
    return details if isinstance(details, dict) else {}


def to_wire_event(event: Any) -> Optional[Dict[str, Any]]:
    """Serialize a client stream event to the versioned wire shape.

    Accepts anything matching the ``VictorClient.stream()`` event surface
    (``event_type``/``content``/``tool_name``/``arguments``/``result``/
    ``success``). Returns ``None`` for event types outside the v1 contract.
    """
    event_type = str(getattr(event, "event_type", "") or "")

    if event_type in ("content", "thinking"):
        content = getattr(event, "content", None)
        if not content:
            return None
        wire_text = {"v": WIRE_VERSION, "event": event_type, "content": content}
        reply = _reply_details(event)
        if reply.get("id"):
            wire_text["reply_id"] = reply["id"]
        return wire_text

    if event_type in ("reply_start", "reply_end"):
        reply = _reply_details(event)
        wire_reply = {"v": WIRE_VERSION, "event": event_type, "reply_id": reply.get("id")}
        # An end without content (a failed attempt) voids what was shown of it.
        for key in ("replaces",) if event_type == "reply_start" else ("outcome", "content"):
            if reply.get(key) is not None:
                wire_reply[key] = reply[key]
        return wire_reply

    if event_type == "tool_call":
        wire: Dict[str, Any] = {
            "v": WIRE_VERSION,
            "event": "tool_call",
            "tool": getattr(event, "tool_name", None) or "tool",
        }
        arguments = getattr(event, "arguments", None)
        if isinstance(arguments, dict) and arguments:
            wire["arguments"] = _json_safe_arguments(arguments)
        call_id = _extract_call_id(event)
        if call_id:
            wire["call_id"] = call_id
        return wire

    if event_type in ("tool_result", "tool_error"):
        success = bool(getattr(event, "success", True)) and event_type != "tool_error"
        wire = {
            "v": WIRE_VERSION,
            "event": "tool_result",
            "tool": getattr(event, "tool_name", None) or "tool",
            "success": success,
        }
        raw_result = getattr(event, "result", None)
        if isinstance(raw_result, dict) and (
            "result" in raw_result or "original_result" in raw_result
        ):
            # The client surface flattens the internal tool-pipeline payload
            # onto ``result`` (original_result, elapsed, follow_up_suggestions,
            # was_pruned, …). Only contract fields cross the wire: the
            # human-readable output string plus measured duration/truncation.
            display = raw_result.get("original_result") or raw_result.get("result")
            wire["result"] = _json_safe(display)
            wire["success"] = success and bool(raw_result.get("success", True))
            elapsed = raw_result.get("elapsed")
            if isinstance(elapsed, (int, float)) and elapsed > 0:
                wire["elapsed_ms"] = int(elapsed * 1000)
            truncated = bool(raw_result.get("was_pruned")) or _was_bounded(display, wire["result"])
            if truncated:
                wire["truncated"] = True
        else:
            wire["result"] = _json_safe(raw_result)
            if _was_bounded(raw_result, wire["result"]):
                wire["truncated"] = True
        call_id = _extract_call_id(event)
        if call_id:
            wire["call_id"] = call_id
        return wire

    if event_type == "error":
        # Bounded to the SAME cap as the failing stream_end's ``error`` below:
        # the chat UI dedupes the inline error against the terminal card by
        # string equality — asymmetric truncation would print long errors twice.
        return {
            "v": WIRE_VERSION,
            "event": "error",
            "message": _json_safe(
                str(getattr(event, "content", None) or "unknown error"), max_chars=1_024
            ),
        }

    if event_type == "stream_end":
        # UX-02 failed terminal outcomes on remote UIs: carry the error (bounded)
        # so a failed turn is visible beyond the embedded app; clean ends stay bare.
        metadata = getattr(event, "metadata", None) or {}
        error = metadata.get("error") or metadata.get("agentic_loop_error")
        wire_end: Dict[str, Any] = {"v": WIRE_VERSION, "event": "stream_end"}
        if error:
            wire_end["error"] = _json_safe(str(error), max_chars=1_024)
        if getattr(event, "success", True) is False:
            wire_end["success"] = False
        return wire_end

    if event_type in ("progress", "milestone"):
        # UX-02 plan/progress delivery on remote UIs. The PRODUCTION path
        # (stream_wire_events -> client.stream) feeds _StreamEvents whose text
        # is already composed onto ``content`` by ``_to_stream_event``; reading
        # only ``event.milestone`` dropped every canonical factory event (that
        # attribute exists solely on the raw events direct callers hand us).
        # ``content`` is final when present — never recompose it.
        text = str(getattr(event, "content", "") or "")
        if not text:
            text = str(getattr(event, "milestone", "") or "")
            if not text and event_type == "progress":
                fraction = getattr(event, "progress", None)
                text = (
                    f"{int(fraction * 100)}% complete" if isinstance(fraction, (int, float)) else ""
                )
            metadata = getattr(event, "metadata", None) or {}
            status = metadata.get("status") or metadata.get("message")
            # Same-string guard as the client composer: the thinking producer
            # mirrors the milestone text in metadata["status"].
            if status and str(status) != text:
                text = f"{text} · {status}" if text else str(status)
        if not text:
            return None
        return {"v": WIRE_VERSION, "event": event_type, "content": _json_safe(text, max_chars=512)}

    if event_type == "custom":
        # Team member lifecycle events (ADR-023) are the only CUSTOM sub-types admitted
        # to the wire; every other custom event stays outside the v1 contract (None).
        metadata = getattr(event, "metadata", None) or {}
        custom_type = str(metadata.get("custom_type", ""))
        if custom_type == TEAM_FORMATION_WARNING:
            return {
                "v": WIRE_VERSION,
                "event": custom_type,
                "level": "warning",
                "formation": metadata.get("formation"),
                "reason": metadata.get("reason"),
                "content": str(getattr(event, "content", "")),
            }
        if custom_type.startswith("member_"):
            member_wire: Dict[str, Any] = {
                "v": WIRE_VERSION,
                "event": custom_type,
                "member_id": getattr(event, "member_id", None) or metadata.get("member_id"),
            }
            content = getattr(event, "content", None)
            if content:
                member_wire["content"] = _json_safe(content, max_chars=2_048)
            index = metadata.get("member_index")
            if index is not None:
                member_wire["index"] = index
            formation = metadata.get("formation")
            if formation:
                member_wire["formation"] = formation
            if custom_type in ("member_completed", "member_error"):
                member_wire["success"] = bool(getattr(event, "success", True))
            if custom_type == MEMBER_SPOKE:
                member_wire["transcript_sequence"] = metadata.get("transcript_sequence")
            if custom_type == MEMBER_HANDOFF:
                member_wire["target_member_id"] = metadata.get("target_member_id")
                member_wire["sequence"] = metadata.get("sequence")
            if custom_type == MEMBER_THROTTLED:
                member_wire["concurrency_limit"] = metadata.get("concurrency_limit")
                member_wire["level"] = "warning"
            return member_wire

    if event_type == "awaiting_approval":
        # FEP-0029 durable pause: without this branch a single-agent ASK pause
        # ended the wire stream as a bare stream_end — invisible to remote UIs.
        metadata = getattr(event, "metadata", None) or {}
        approval = metadata.get("approval_request")
        pause: Dict[str, Any] = {
            "v": WIRE_VERSION,
            "event": "awaiting_approval",
            "content": _json_safe(
                getattr(event, "content", None) or "paused for approval", max_chars=2_048
            ),
        }
        if isinstance(approval, dict):
            pause["approval_request"] = _json_safe(approval, max_chars=4_096)
        run_id = metadata.get("run_id")
        if run_id:
            pause["run_id"] = run_id
        # FEP-0032/FOU-D4: a graph-interrupted run rides the same durable-pause
        # envelope (no new v1 event type) with its resume position.
        graph_pause = metadata.get("paused")
        if isinstance(graph_pause, dict):
            pause["paused"] = True
            thread_id = graph_pause.get("thread_id")
            if thread_id:
                pause["thread_id"] = thread_id
            next_node = graph_pause.get("next_node")
            if next_node:
                pause["next_node"] = next_node
        return pause

    return None  # outside the v1 contract (tool_progress, stage_change, ...)


def _json_safe_arguments(arguments: Dict[str, Any]) -> Dict[str, Any]:
    return {str(key): _json_safe(value, max_chars=2_048) for key, value in arguments.items()}


def _extract_call_id(event: Any) -> Optional[str]:
    """Best-effort tool call id, correlating parallel tool_call/tool_result pairs.

    Mirrors the chat UI's extraction: the id may ride on the event itself or in
    its metadata/payload under a few historical key names.
    """
    for attr in ("tool_call_id", "call_id"):
        value = getattr(event, attr, None)
        if value:
            return str(value)
    for container in (getattr(event, "metadata", None), getattr(event, "result", None)):
        if isinstance(container, dict):
            for key in ("tool_call_id", "id", "call_id"):
                value = container.get(key)
                if value:
                    return str(value)
    return None


def _was_bounded(original: Any, on_wire: Any) -> bool:
    """True when the wire value is a truncation of the original string."""
    return isinstance(original, str) and isinstance(on_wire, str) and len(on_wire) != len(original)


def encode_sse(wire_event: Dict[str, Any]) -> str:
    """Frame one wire event as a Server-Sent Events ``data:`` record."""
    return f"data: {json.dumps(wire_event, ensure_ascii=False)}\n\n"


async def stream_wire_events(
    client: Any, message: str, *, live_replies: bool = False
) -> AsyncIterator[Dict[str, Any]]:
    """Drive ``client.stream(message)`` and yield v1 wire events.

    While consumed, the stream terminates with exactly one ``stream_end``;
    an in-stream exception surfaces as an ``error`` event. An early close or
    cancellation instead drains the source without synthesizing completion.

    ``live_replies`` shows each reply while it is written, for a consumer that handles
    ``reply_start`` and ``reply_end``.
    """
    ended = False
    options = {"live_replies": True} if live_replies else {}
    try:
        async with aclosing_if_supported(client.stream(message, **options)) as events:
            async for event in events:
                wire = to_wire_event(event)
                if wire is None:
                    continue
                if wire["event"] == "stream_end":
                    if ended:
                        continue
                    ended = True
                yield wire
    except Exception as exc:  # surface, then terminate — never truncate silently
        yield {"v": WIRE_VERSION, "event": "error", "message": str(exc)}
    if not ended:
        yield {"v": WIRE_VERSION, "event": "stream_end"}


async def stream_sse(
    client: Any, message: str, *, live_replies: bool = False
) -> AsyncIterator[str]:
    """SSE-framed variant of :func:`stream_wire_events` for HTTP surfaces."""
    async with aclosing(stream_wire_events(client, message, live_replies=live_replies)) as events:
        async for wire in events:
            yield encode_sse(wire)
