# Copyright 2026 Vijaykumar Singh <vijay@anvaiops.com>
#
# Licensed under the Apache License, Version 2.0 (the "License");

"""A Rich ``Live`` that follows the end of text that outgrows the screen."""

from __future__ import annotations

from typing import Iterator

from rich.console import Console, ConsoleOptions, RenderableType
from rich.live import Live
from rich.segment import Segment


class _Tail:
    def __init__(self, renderable: RenderableType, live: Live) -> None:
        self._renderable, self._live = renderable, live

    def __rich_console__(self, console: Console, options: ConsoleOptions) -> Iterator:
        # Live switches to "visible" when it stops, and then everything is printed.
        if self._live.vertical_overflow == "visible":
            yield self._renderable
            return
        lines = console.render_lines(self._renderable, options, pad=False)
        for index, line in enumerate(lines[-options.size.height :]):
            if index:
                yield Segment.line()
            yield from line


class TailLive(Live):
    """Rich cuts tall content at the bottom, which hides the text that is arriving."""

    def update(self, renderable: RenderableType, *, refresh: bool = False) -> None:
        super().update(_Tail(renderable, self), refresh=refresh)
