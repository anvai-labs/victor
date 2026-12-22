"""Victor demo templates.

One runnable, self-checking problem per domain and per team formation. Every demo
ships an independent oracle and a negative control, runs offline against scripted
replies, and runs live with ``python -m examples.demos run --live``.
"""

from typing import Any

from .harness.runner import Demo
from .single import DEMOS as SINGLE

DEMOS: dict[str, Demo] = {demo.id: demo for demo in SINGLE}


def catalogue() -> list[dict[str, Any]]:
    return [
        {
            "id": demo.id,
            "title": demo.title,
            "domain": demo.domain,
            "capability": demo.capability,
            "problem": demo.problem,
            "shows": demo.shows,
        }
        for demo in DEMOS.values()
    ]


__all__ = ["DEMOS", "catalogue"]
