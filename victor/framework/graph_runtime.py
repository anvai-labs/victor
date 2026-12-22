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

"""Runtime helpers for compiled StateGraph execution."""

from __future__ import annotations

from victor.core.errors import ProviderPolicyError, is_terminal_agent_error

import asyncio
import logging
import sys
import time
from collections import deque
from contextlib import suppress
from dataclasses import dataclass, field
from typing import (
    Any,
    AsyncIterator,
    Awaitable,
    Callable,
    List,
    NotRequired,
    Optional,
    Tuple,
    TypedDict,
    Union,
    Unpack,
)

NodeLifecycleObserver = Callable[[str, str, Any, Optional[str], float], Awaitable[None]]

logger = logging.getLogger(__name__)


class _GraphExecutionKwargs(TypedDict):
    """Keyword contract shared by the compiled-graph execution entry points.

    ``run_graph_execution`` and ``stream_graph_execution`` forward this exact
    parameter set to ``_run_graph_execution_loop``. The streaming entry point
    accepts it via ``**kwargs: Unpack[_GraphExecutionKwargs]`` so its call
    sites stay mypy-checked without duplicating the parameter list.

    Fields are grouped by role (graph position, runtime collaborators,
    execution callbacks, behavioral options) rather than mirroring the loop's
    declaration order.
    """

    # Graph position / identity
    state: Any
    current_node: str
    end_node_token: str
    entry_point: str
    node_count: int
    thread_id: str
    # Runtime collaborators
    iteration_controller: Any
    timeout_manager: Any
    interrupt_handler: Any
    node_executor: Any
    checkpoint_manager: Any
    event_emitter: Any
    # Execution callbacks
    hook: Optional[Any]
    validate_state: Optional[Callable[[str, Any], Optional[str]]]
    snapshot_state: Callable[[Any], Any]
    get_next_node: Callable[[str, Any], Union[str, List[Any], Tuple[str, ...]]]
    execute_parallel: Callable[[List[Any], Any, Any, Any], Awaitable[Any]]
    # Behavioral options
    record_state_history: NotRequired[bool]
    sequential_fanout: NotRequired[bool]
    node_observer: NotRequired[Optional[NodeLifecycleObserver]]


@dataclass
class GraphRuntimeOutcome:
    """Internal outcome for compiled graph execution helpers."""

    state: Any
    success: bool
    error: Optional[str] = None
    iterations: int = 0
    duration: float = 0.0
    node_history: List[str] = field(default_factory=list)
    state_history: List[Tuple[str, Any]] = field(default_factory=list)
    interrupted: bool = False
    next_node: Optional[str] = None


def _resolve_resume_target(
    get_next_node: Callable[[str, Any], Union[str, List[Any], Tuple[str, ...]]],
    node_id: str,
    state: Any,
) -> Optional[str]:
    """Successor of a node interrupted after, when it is a single node (FEP-0032).

    Resolved once, at interrupt time, and persisted so resume does not re-run the
    router. A fan-out successor, or a router that fails here, leaves it unresolved:
    the checkpoint still marks the node completed and resume resolves it then.
    """
    try:
        target = get_next_node(node_id, state)
    except ProviderPolicyError:
        raise
    except Exception as error:
        logger.warning("Could not resolve the successor of %s at interrupt: %s", node_id, error)
        return None
    return target if isinstance(target, str) else None


async def run_graph_execution(
    *,
    state: Any,
    current_node: str,
    end_node_token: str,
    entry_point: str,
    node_count: int,
    thread_id: str,
    iteration_controller: Any,
    timeout_manager: Any,
    interrupt_handler: Any,
    node_executor: Any,
    checkpoint_manager: Any,
    event_emitter: Any,
    hook: Optional[Any],
    validate_state: Optional[Callable[[str, Any], Optional[str]]],
    snapshot_state: Callable[[Any], Any],
    get_next_node: Callable[[str, Any], Union[str, List[Any], Tuple[str, ...]]],
    execute_parallel: Callable[[List[Any], Any, Any, Any], Awaitable[Any]],
    record_state_history: bool = False,
    sequential_fanout: bool = False,
    node_observer: Optional[NodeLifecycleObserver] = None,
) -> GraphRuntimeOutcome:
    """Run compiled graph execution using focused collaborators."""
    return await _run_graph_execution_loop(
        state=state,
        current_node=current_node,
        end_node_token=end_node_token,
        entry_point=entry_point,
        node_count=node_count,
        thread_id=thread_id,
        iteration_controller=iteration_controller,
        timeout_manager=timeout_manager,
        interrupt_handler=interrupt_handler,
        node_executor=node_executor,
        checkpoint_manager=checkpoint_manager,
        event_emitter=event_emitter,
        hook=hook,
        validate_state=validate_state,
        snapshot_state=snapshot_state,
        get_next_node=get_next_node,
        execute_parallel=execute_parallel,
        record_state_history=record_state_history,
        sequential_fanout=sequential_fanout,
        node_observer=node_observer,
        on_node_complete=None,
    )


async def stream_graph_execution(
    **kwargs: Unpack[_GraphExecutionKwargs],
) -> AsyncIterator[Any]:
    """Stream compiled graph execution using the same runtime path as invoke().

    Accepts the same keyword arguments as ``run_graph_execution`` (see
    ``_GraphExecutionKwargs``); ``Unpack`` keeps call sites mypy-checked.
    """
    queue: asyncio.Queue[Any] = asyncio.Queue()
    sentinel = object()
    snapshot_state = kwargs["snapshot_state"]

    async def _on_node_complete(node_id: str, node_state: Any) -> None:
        await queue.put((node_id, snapshot_state(node_state)))

    async def _runner() -> GraphRuntimeOutcome:
        try:
            return await _run_graph_execution_loop(
                **kwargs,
                on_node_complete=_on_node_complete,
            )
        finally:
            await queue.put(sentinel)

    runner = asyncio.create_task(_runner())
    try:
        while True:
            item = await queue.get()
            if item is sentinel:
                break
            yield item
    finally:
        # The generator owns this task: close and consumer cancellation must
        # stop downstream work before returning to the caller.
        if not runner.done():
            runner.cancel()
        with suppress(asyncio.CancelledError):
            await runner
    outcome = runner.result()
    if not outcome.success:
        raise RuntimeError(outcome.error or "Graph execution failed")


async def _run_graph_execution_loop(
    *,
    state: Any,
    current_node: str,
    end_node_token: str,
    entry_point: str,
    node_count: int,
    thread_id: str,
    iteration_controller: Any,
    timeout_manager: Any,
    interrupt_handler: Any,
    node_executor: Any,
    checkpoint_manager: Any,
    event_emitter: Any,
    hook: Optional[Any],
    validate_state: Optional[Callable[[str, Any], Optional[str]]],
    snapshot_state: Callable[[Any], Any],
    get_next_node: Callable[[str, Any], Union[str, List[Any], Tuple[str, ...]]],
    execute_parallel: Callable[[List[Any], Any, Any, Any], Awaitable[Any]],
    on_node_complete: Optional[Callable[[str, Any], Awaitable[None]]],
    record_state_history: bool = False,
    sequential_fanout: bool = False,
    node_observer: Optional[NodeLifecycleObserver] = None,
) -> GraphRuntimeOutcome:
    """Shared compiled graph execution loop for invoke() and stream()."""
    timeout_manager.start()
    event_emitter.emit_graph_started(
        entry_point=entry_point,
        node_count=node_count,
        thread_id=thread_id,
    )

    node_history: List[str] = []
    state_history: List[Tuple[str, Any]] = []
    routing_state = checkpoint_manager.routing_state if sequential_fanout else None
    # PERF-2: Use deque for O(1) popleft instead of O(n) list.pop(0)
    pending_nodes = deque(routing_state["pending_nodes"][1:]) if routing_state else deque()
    visited_nodes = set(routing_state["visited_nodes"]) if routing_state else set()

    # Index queued siblings without changing FIFO order. Materialize a fresh
    # snapshot only after the checkpoint manager accepts a write.
    if sequential_fanout:
        queued = set(pending_nodes)

        def snapshot_frontier() -> dict[str, list[str]]:
            return {"pending_nodes": list(pending_nodes), "visited_nodes": sorted(visited_nodes)}

        checkpoint_manager.snapshot_frontier = snapshot_frontier

    active_node: Optional[str] = None
    node_start_time = time.time()
    # Last node whose completion was durably checkpointed; under sparse
    # ``checkpoint_after_nodes`` the graph tail completes unrecorded, and the
    # completion boundary below must cover the gap (FEP-0032, FOU-C2 item 24).
    last_checkpointed_node: Optional[str] = None
    # Last real node that completed (never a ``send:`` pseudo-history entry).
    last_completed_node: Optional[str] = None
    # Applies to the first node only: a resume continues past the interrupt it paused at.
    resume_past_interrupt = checkpoint_manager.resume_past_interrupt
    checkpoint_manager.resume_past_interrupt = None

    async def report_node_error(message: str) -> None:
        nonlocal active_node
        failed_node = active_node
        active_node = None
        if node_observer is not None and failed_node is not None:
            await node_observer("error", failed_node, state, message, time.time() - node_start_time)

    try:
        while current_node != end_node_token:
            should_continue, error = iteration_controller.should_continue(current_node)
            if not should_continue:
                logger.warning("Iteration limit reached: %s", error)
                return GraphRuntimeOutcome(
                    state=state,
                    success=False,
                    error=error,
                    iterations=iteration_controller.iterations,
                    duration=timeout_manager.get_elapsed(),
                    node_history=node_history,
                    state_history=state_history,
                )

            bypass_interrupt = current_node == resume_past_interrupt
            resume_past_interrupt = None
            if interrupt_handler.should_interrupt_before(current_node) and not bypass_interrupt:
                logger.info("Interrupt before node: %s", current_node)
                if sequential_fanout:
                    pending_nodes.appendleft(current_node)
                await checkpoint_manager.save_checkpoint(
                    thread_id, current_node, state, next_node=current_node, paused_before=True
                )
                return GraphRuntimeOutcome(
                    state=state,
                    success=True,
                    iterations=iteration_controller.iterations,
                    duration=timeout_manager.get_elapsed(),
                    node_history=node_history,
                    state_history=state_history,
                    interrupted=True,
                    next_node=current_node,
                )

            active_node = current_node
            if node_observer is not None:
                await node_observer("start", current_node, state, None, 0.0)
            if hook:
                await hook.before_node(current_node, state)

            node_start_time = time.time()
            event_emitter.emit_node_start(
                node_id=current_node,
                iteration=iteration_controller.iterations,
            )

            success, error, state = await node_executor.execute(
                node_id=current_node,
                state=state,
                timeout_manager=timeout_manager,
            )

            if hook:
                await hook.after_node(current_node, state, error if not success else None)

            if not success:
                await report_node_error(str(error or "Node execution failed"))
                return GraphRuntimeOutcome(
                    state=state,
                    success=False,
                    error=error,
                    iterations=iteration_controller.iterations,
                    duration=timeout_manager.get_elapsed(),
                    node_history=node_history,
                    state_history=state_history,
                )

            if validate_state is not None:
                validation_error = validate_state(current_node, state)
                if validation_error is not None:
                    await report_node_error(validation_error)
                    return GraphRuntimeOutcome(
                        state=state,
                        success=False,
                        error=validation_error,
                        iterations=iteration_controller.iterations,
                        duration=timeout_manager.get_elapsed(),
                        node_history=node_history,
                        state_history=state_history,
                    )

            logger.debug("Executed node: %s", current_node)
            node_history.append(current_node)
            last_completed_node = current_node
            next_target = None
            if sequential_fanout:
                visited_nodes.add(current_node)
                next_target = get_next_node(current_node, state)
                if isinstance(next_target, list):
                    raise ValueError(
                        "Dynamic Send cannot be combined with sequential fan-out; "
                        "pending Send directives require separate checkpoint semantics"
                    )
                targets = next_target if isinstance(next_target, tuple) else (next_target,)
                for target in targets:
                    if (
                        target != end_node_token
                        and target not in visited_nodes
                        and target not in queued
                    ):
                        pending_nodes.append(target)
                        queued.add(target)
            interrupt_after = interrupt_handler.should_interrupt_after(current_node)
            resume_target: Optional[str] = None
            if interrupt_after:
                if sequential_fanout:
                    resume_target = pending_nodes[0] if pending_nodes else end_node_token
                else:
                    resume_target = _resolve_resume_target(get_next_node, current_node, state)
            try:
                saved_checkpoint = await checkpoint_manager.save_checkpoint(
                    thread_id, current_node, state, next_node=resume_target, completed=True
                )
            except Exception as checkpoint_error:
                recovery_observer = getattr(node_observer, "observe_checkpoint_failure", None)
                if recovery_observer is not None:
                    await recovery_observer(
                        current_node,
                        state,
                        str(checkpoint_error),
                        time.time() - node_start_time,
                    )
                raise
            if saved_checkpoint:
                last_checkpointed_node = current_node
            if node_observer is not None:
                await node_observer(
                    "complete", current_node, state, None, time.time() - node_start_time
                )
            active_node = None
            if record_state_history:
                state_history.append((current_node, snapshot_state(state)))
            if on_node_complete is not None:
                await on_node_complete(current_node, state)

            event_emitter.emit_node_complete(
                node_id=current_node,
                iteration=iteration_controller.iterations,
                duration=time.time() - node_start_time,
            )

            if interrupt_after:
                logger.info("Interrupt after node: %s", current_node)
                return GraphRuntimeOutcome(
                    state=state,
                    success=True,
                    iterations=iteration_controller.iterations,
                    duration=timeout_manager.get_elapsed(),
                    node_history=node_history,
                    state_history=state_history,
                    interrupted=True,
                    next_node=resume_target,
                )

            if sequential_fanout:
                # PERF-2: Use deque.popleft() for O(1) instead of list.pop(0) for O(n)
                current_node = pending_nodes.popleft() if pending_nodes else end_node_token
                queued.discard(current_node)
                continue

            next_target = get_next_node(current_node, state)
            if isinstance(next_target, list):
                state = await execute_parallel(
                    next_target,
                    node_executor,
                    timeout_manager,
                    state,
                )
                for send in next_target:
                    node_history.append(f"send:{send.node}")

                join_node = next((send.join_at for send in next_target if send.join_at), None)
                if join_node is not None:
                    logger.debug("Fan-out complete, continuing at join node '%s'", join_node)
                    current_node = join_node
                else:
                    current_node = end_node_token
            else:
                current_node = next_target

        completed_node = last_completed_node
        if completed_node is not None and completed_node != last_checkpointed_node:
            # FEP-0032 / FOU-C2 item 24: with sparse ``checkpoint_after_nodes``
            # (the agentic-loop executor compiles with ``{"act"}``) the last
            # per-node checkpoint of a *completed* run sat mid-graph, so the
            # thread's durable state claimed the completed tail was still
            # pending and a later resume re-executed it. Record the END
            # boundary; skipped when redundant (full checkpointing already
            # persisted the final node, whose resume resolves to END).
            try:
                await checkpoint_manager.save_checkpoint(
                    thread_id, completed_node, state, next_node=end_node_token, completed=True
                )
            except Exception as checkpoint_error:
                recovery_observer = getattr(node_observer, "observe_checkpoint_failure", None)
                if recovery_observer is not None:
                    await recovery_observer(
                        completed_node,
                        state,
                        str(checkpoint_error),
                        time.time() - node_start_time,
                    )
                raise
        event_emitter.emit_graph_completed(
            success=True,
            iterations=iteration_controller.iterations,
            duration=timeout_manager.get_elapsed(),
            node_count=len(node_history),
        )
        return GraphRuntimeOutcome(
            state=state,
            success=True,
            iterations=iteration_controller.iterations,
            duration=timeout_manager.get_elapsed(),
            node_history=node_history,
            state_history=state_history,
        )
    except asyncio.TimeoutError:
        await report_node_error("Execution timeout")
        event_emitter.emit_graph_error(
            error="Execution timeout",
            iterations=iteration_controller.iterations,
            duration=timeout_manager.get_elapsed(),
        )
        return GraphRuntimeOutcome(
            state=state,
            success=False,
            error="Execution timeout",
            iterations=iteration_controller.iterations,
            duration=timeout_manager.get_elapsed(),
            node_history=node_history,
            state_history=state_history,
        )
    except ProviderPolicyError:
        raise
    except Exception as error:
        if is_terminal_agent_error(error):
            raise error
        await report_node_error(str(error))
        logger.error("Graph execution failed: %s", error, exc_info=True)

        import os

        if os.environ.get("VICTOR_STREAM_TRACEBACK"):
            import traceback as _tb

            _tb.print_exception(type(error), error, error.__traceback__, file=sys.stderr)
        event_emitter.emit_graph_error(
            error=str(error),
            iterations=iteration_controller.iterations,
            duration=timeout_manager.get_elapsed(),
        )
        return GraphRuntimeOutcome(
            state=state,
            success=False,
            error=str(error),
            iterations=iteration_controller.iterations,
            duration=timeout_manager.get_elapsed(),
            node_history=node_history,
            state_history=state_history,
        )
