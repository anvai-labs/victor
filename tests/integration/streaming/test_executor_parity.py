# Copyright 2026 Vijaykumar Singh <vijay@anvaiops.com>
#
# Licensed under the Apache License, Version 2.0 (the "License").

"""Both loop executors must behave the same (FEP-0052 phase 1).

``test_run_stream_parity`` compares buffered with streamed runs on whichever
executor is the default. This battery pins the executor and compares the two.
"""

from unittest.mock import patch

import pytest

from victor.core.errors import ProviderConnectionError
from victor.framework import agentic_loop_executor

from .parity_harness import (
    SCENARIOS,
    ScriptedProvider,
    TurnScript,
    build_streaming_orchestrator,
    capture_buffered_transcript,
    capture_transcript,
)

pytestmark = [pytest.mark.integration, pytest.mark.agents]

CAPTURE = {"buffered": capture_buffered_transcript, "streamed": capture_transcript}


class _FailingProvider(ScriptedProvider):
    """Raise ``error`` for the first ``failures`` calls."""

    def __init__(self, error, failures):
        super().__init__([TurnScript(content="The answer is 42.")])
        self.error, self.failures, self.calls = error, failures, 0

    def _maybe_fail(self):
        self.calls += 1
        if self.calls <= self.failures:
            raise self.error

    async def chat(self, *args, **kwargs):
        self._maybe_fail()
        return await super().chat(*args, **kwargs)

    async def stream(self, *args, **kwargs):
        self._maybe_fail()
        async for chunk in super().stream(*args, **kwargs):
            yield chunk


async def _run(stategraph, mode, provider, message, **build):
    orch = build_streaming_orchestrator(provider, **build)
    with patch.object(
        agentic_loop_executor, "use_stategraph_executor", lambda _executor=None: stategraph
    ):
        return await CAPTURE[mode](orch, message)


@pytest.mark.parametrize("mode", CAPTURE)
@pytest.mark.parametrize("scenario", SCENARIOS, ids=[s.id for s in SCENARIOS])
async def test_executors_agree(scenario, mode):
    results = []
    for stategraph in (False, True):
        provider = ScriptedProvider(list(scenario.turns))
        transcript = await _run(
            stategraph,
            mode,
            provider,
            scenario.message,
            tool_names=scenario.tools,
            max_iterations=scenario.max_iterations,
            failing_tool_names=scenario.failing_tools,
        )
        results.append(
            (transcript.tool_calls, transcript.content, transcript.error, provider.offer_sizes)
        )

    assert results[0] == results[1]


@pytest.mark.parametrize("stategraph", [False, True], ids=["standard", "stategraph"])
async def test_a_dropped_connection_is_retried(stategraph):
    """One dropped connection used to end a streamed StateGraph run with an internal error."""
    provider = _FailingProvider(ProviderConnectionError("dropped"), failures=1)

    transcript = await _run(stategraph, "streamed", provider, "What is 6 times 7?")

    assert transcript.error is None
    assert "42" in transcript.content
    assert provider.calls == 2


@pytest.mark.parametrize("stategraph", [False, True], ids=["standard", "stategraph"])
async def test_an_unexpected_error_stops_the_run(stategraph):
    """It used to be shown as an answer and repeated for 61 model calls."""
    provider = _FailingProvider(ValueError("bug"), failures=1000)

    transcript = await _run(stategraph, "streamed", provider, "What is 6 times 7?")

    assert transcript.error == "ValueError: bug"
    assert transcript.content == ""
    assert provider.calls == 1


@pytest.mark.parametrize("stategraph", [False, True], ids=["standard", "stategraph"])
async def test_a_failed_buffered_run_is_not_reported_as_success(stategraph):
    """The graph's failure flag was ignored, so a crash looked like an empty success."""
    provider = _FailingProvider(ValueError("bug"), failures=1000)
    orch = build_streaming_orchestrator(provider)
    with patch.object(
        agentic_loop_executor, "use_stategraph_executor", lambda _executor=None: stategraph
    ):
        response = await orch.chat("What is 6 times 7?")

    assert (response.metadata or {}).get("agentic_loop_success") is False
