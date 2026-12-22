# Copyright 2026 Vijaykumar Singh <vijay@anvaiops.com>
#
# Licensed under the Apache License, Version 2.0 (the "License").

"""What displays share for replies that are shown while they are written (FEP-0053)."""

from __future__ import annotations

import inspect
from typing import Any, Dict

#: Shown when a dropped connection made the model start its reply again.
RESTARTED_NOTE = "connection lost, the reply starts again"


def live_reply_options(stream: Any) -> Dict[str, bool]:
    """Options that ask ``stream`` for live replies, if it can deliver them."""
    try:
        parameters = inspect.signature(stream).parameters.values()
    except (TypeError, ValueError):
        return {}
    asks = any(p.name == "live_replies" for p in parameters)
    return {"live_replies": True} if asks else {}


def same_text(shown: str, final: str) -> bool:
    """Whether the finished reply differs from what is on screen only in outer spacing."""
    return shown.strip() == final.strip()
