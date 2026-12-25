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

"""Where a session came from, recorded separately from how it ran.

``run_kind`` says *how* a run executes, and its innermost scope wins: a delegate
inside a benchmark is a ``delegate``. That makes it unable to say where the work
started. The run source answers that, so here the *outermost* source wins: a
delegate or a workflow inside a demo is still ``demo``.

``chat`` is the default, not a claim. It never hides a more specific source, so
a demo started from inside a chat scope is still recorded as a demo.

Open a scope only where the whole session's origin is known, before the agent is
built: ``session_start`` is logged during construction. No entry point sets
``workflow`` yet, because a workflow can run inside a chat and is then only part
of that session.

The prompt learner filters on this field. Demo sessions run against a small
invented world, and learning from them teaches the model that world.
"""

from __future__ import annotations

import functools
import os
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any, Callable, Coroutine, Final, Iterator, TypeVar, cast

F = TypeVar("F", bound=Callable[..., Coroutine[Any, Any, Any]])

RUN_SOURCE_ENV: Final = "VICTOR_RUN_SOURCE"


class RunSource:
    """Canonical run sources. String constants so they serialize as themselves."""

    CHAT: Final = "chat"
    DEMO: Final = "demo"
    WORKFLOW: Final = "workflow"  # defined, but not set by any entry point yet
    BENCHMARK: Final = "benchmark"

    ALL: Final = frozenset({CHAT, DEMO, WORKFLOW, BENCHMARK})


_run_source: ContextVar[str] = ContextVar("victor_run_source", default="")


def _from_env() -> str:
    """Seed value from the environment, ignoring anything unrecognized."""
    raw = os.environ.get(RUN_SOURCE_ENV, "").strip().lower()
    return raw if raw in RunSource.ALL else RunSource.CHAT


def current_run_source() -> str:
    """Where the work on this call stack came from; ``chat`` when nothing said."""
    return _run_source.get() or _from_env()


@contextmanager
def run_source_scope(source: str) -> Iterator[str]:
    """Mark everything emitted inside this block as coming from ``source``.

    An enclosing source other than ``chat`` is kept, whether it was set by a
    scope or by the environment, so nested work never loses its origin.

    Args:
        source: One of ``RunSource.ALL``.

    Yields:
        The source in effect, which is the enclosing one when that was kept.

    Raises:
        ValueError: If ``source`` is not a known run source.
    """
    if source not in RunSource.ALL:
        raise ValueError(f"Unknown run source {source!r}; expected one of {sorted(RunSource.ALL)}")
    enclosing = current_run_source()
    effective = source if enclosing == RunSource.CHAT else enclosing
    token = _run_source.set(effective)
    try:
        yield effective
    finally:
        _run_source.reset(token)


def tagged_source(source: str) -> Callable[[F], F]:
    """Decorate an async entry point so its whole subtree comes from ``source``.

    The counterpart of ``run_kind.tagged_run``. For coroutine functions only: an
    async generator would leak the source to its consumer between items.
    """

    def decorate(func: F) -> F:
        @functools.wraps(func)
        async def wrapper(*args: object, **kwargs: object) -> object:
            with run_source_scope(source):
                return await func(*args, **kwargs)

        return cast(F, wrapper)

    return decorate


__all__ = [
    "RUN_SOURCE_ENV",
    "RunSource",
    "current_run_source",
    "run_source_scope",
    "tagged_source",
]
