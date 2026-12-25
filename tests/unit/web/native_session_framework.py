"""Connect the unmounted session fixture to an actual framework client."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncGenerator

from victor.agent.orchestrator import AgentOrchestrator
from victor.core.async_utils import aclosing_if_supported
from victor.framework.client import VictorClient

from .native_session_stream import Content, End, Outcome

_MAX_FRAMEWORK_EVENTS = 1_024
_CHECKPOINT_INTERVAL = 32


class FrameworkFixtureRuntime:
    """Fixture-only bridge; the framework still owns the turn and its iterator."""

    def __init__(self, client: VictorClient) -> None:
        self._client = client
        self._owner: AgentOrchestrator | None = None

    async def initialize(self) -> None:
        agent = await self._client.initialize()
        agent.set_tools(["read"])
        owner = agent.get_orchestrator()
        if not isinstance(owner, AgentOrchestrator) or owner.get_enabled_tools() != {"read"}:
            raise RuntimeError("fixture requires exactly the read tool")
        self._owner = owner

    async def reset(self) -> None:
        await self._client.reset_conversation()

    async def close(self) -> None:
        await self._client.close()

    async def turn(
        self, message: str, stop_requested: asyncio.Event
    ) -> AsyncGenerator[Content | End, None]:
        owner = self._owner
        if owner is None:
            raise RuntimeError("framework fixture runtime is not ready")
        if stop_requested.is_set():
            return

        async def relay_stop() -> None:
            await stop_requested.wait()
            # Signal the existing runtime owner. Do not cancel an active pull
            # that might already be awaiting provider/iterator finalization.
            owner.request_cancellation()

        relay = asyncio.create_task(relay_stop())
        outcome: Outcome | None = None
        saw_end = False
        try:
            async with aclosing_if_supported(self._client.stream(message)) as events:
                # The SSE budget cannot count upstream events hidden by this adapter.
                for index in range(_MAX_FRAMEWORK_EVENTS):
                    if index and index % _CHECKPOINT_INTERVAL == 0:
                        await asyncio.sleep(0)
                    if stop_requested.is_set():
                        return
                    try:
                        event = await anext(events)
                    except StopAsyncIteration:
                        break
                    if stop_requested.is_set():
                        return
                    if saw_end:
                        return  # Further events invalidate completion evidence.
                    metadata = event.metadata
                    if event.event_type == "stream_end":
                        saw_end = True
                        explicit = metadata.get("agentic_loop_success")
                        if type(explicit) is bool and event.success is explicit:
                            if explicit:
                                outcome = "succeeded"
                            elif metadata.get("cancelled") is True:
                                outcome = "cancelled"
                            else:
                                outcome = "failed"
                    elif (
                        event.event_type == "content"
                        and event.content
                        and "agentic_loop_success" not in metadata
                        and metadata.get("source") != "completion_summary_fallback"
                    ):
                        yield Content(event.content)
                else:
                    # No exhaustion under the cap, even if the last event looked terminal.
                    return
        finally:
            relay.cancel()
            await asyncio.gather(relay, return_exceptions=True)
        if outcome is not None and not stop_requested.is_set():
            yield End(outcome)
