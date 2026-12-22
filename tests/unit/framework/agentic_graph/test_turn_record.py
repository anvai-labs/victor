"""Durable ACT-boundary projection contracts."""

import pytest

from victor.agent.services.turn_execution_runtime import TurnDisposition, TurnResult
from victor.core.provider_messages import CompletionResponse
from victor.framework.config import CheckpointConfig, GraphConfig
from victor.framework.graph import END, MemoryCheckpointer, StateGraph
from victor.framework.agentic_graph.turn_record import (
    TURN_RECORD_SCHEMA_VERSION,
    TurnRecord,
    TurnRecordChannel,
)


def _turn(content: str = "completed") -> TurnResult:
    return TurnResult(
        response=CompletionResponse(content=content),
        disposition=TurnDisposition.COMPLETION_CANDIDATE,
    )


def test_turn_record_is_versioned_json_and_excludes_live_response_object():
    turn = _turn()
    # Even an accidentally attached raw provider/runtime value must not become durable state.
    turn.raw_response = object()

    record = TurnRecord.from_turn_result(turn)
    durable = record.model_dump(mode="json")

    assert durable["schema_version"] == TURN_RECORD_SCHEMA_VERSION
    assert durable["response"]["content"] == "completed"
    assert durable["disposition"] == "completion_candidate"
    assert "raw_response" not in durable


def test_turn_record_reconstructs_evaluator_turn_result():
    turn = _turn("resume me")
    restored = TurnRecord.from_turn_result(turn).to_turn_result()

    assert isinstance(restored, TurnResult)
    assert restored.content == "resume me"
    assert restored.disposition is TurnDisposition.COMPLETION_CANDIDATE


def test_channels_isolate_latest_records_between_runs():
    first = TurnRecordChannel()
    second = TurnRecordChannel()

    first.publish(TurnRecord.from_turn_result(_turn("one")))
    second.publish(TurnRecord.from_turn_result(_turn("two")))
    first.publish(TurnRecord.from_turn_result(_turn("one-again")))

    assert first.latest is not None and first.latest.content == "one-again"
    assert second.latest is not None and second.latest.content == "two"


def test_turn_record_rejects_embedded_credential_fields():
    turn = _turn()
    turn.response.metadata = {"api_key": "not-a-real-secret"}

    with pytest.raises(ValueError, match="Refusing durable turn field 'api_key'"):
        TurnRecord.from_turn_result(turn)


def test_turn_record_rejects_embedded_unknown_values():
    turn = _turn()
    turn.response.metadata = {"runtime_handle": object()}

    with pytest.raises(TypeError, match="not JSON-compatible"):
        TurnRecord.from_turn_result(turn)


def test_turn_record_rejects_unknown_disposition():
    turn = _turn()
    turn.disposition = "keep-going"

    with pytest.raises(TypeError, match="Unknown turn disposition: 'keep-going'"):
        TurnRecord.from_turn_result(turn)


def test_turn_record_projects_sorted_json_values():
    turn = _turn()
    turn.response.metadata = {"tags": {"b", "a"}}

    record = TurnRecord.from_turn_result(turn)

    assert record.response.metadata["tags"] == ["a", "b"]


def test_turn_record_rejects_non_string_completion_content():
    turn = _turn()
    turn.response.content = object()

    with pytest.raises(TypeError, match="Completion content of type object is not JSON-compatible"):
        TurnRecord.from_turn_result(turn)


def test_turn_record_rejects_non_finite_numbers():
    turn = _turn()
    turn.response.metadata = {"score": float("inf")}

    with pytest.raises(TypeError, match="Non-finite floats are not JSON-compatible"):
        TurnRecord.from_turn_result(turn)


async def test_graph_evaluator_prefers_run_local_act_for_evaluation():
    from unittest.mock import AsyncMock

    from victor.framework.agentic_loop import _GraphEvaluatorAdapter

    durable = TurnRecord.from_turn_result(_turn("durable"))
    live = _turn("live")
    evaluate = AsyncMock(return_value="evaluated")
    adapter = _GraphEvaluatorAdapter(evaluate, _live_action_result=lambda: live)
    perception = object()

    assert await adapter.evaluate(perception, durable, {}) == "evaluated"
    evaluate.assert_awaited_once_with(perception, live, {})


def test_stategraph_executor_receives_run_local_turn_channel():
    """The run-owned live ACT cache must reach the graph composition boundary."""
    from victor.framework.agentic_loop import AgenticLoop

    loop = AgenticLoop.__new__(AgenticLoop)
    loop.orchestrator = None
    loop.turn_executor = object()
    loop.runtime_intelligence = None
    loop.execution_context_override = None
    loop.fulfillment = None
    loop.max_iterations = 2
    loop.enable_fulfillment_check = True
    loop.enable_adaptive_iterations = True
    channel = TurnRecordChannel()

    executor = loop._create_stategraph_executor(turn_record_channel=channel)

    assert executor.turn_record_channel is channel


async def test_completed_act_record_survives_durable_checkpoint_failure():
    from types import SimpleNamespace
    from unittest.mock import AsyncMock

    from victor.framework.agentic_graph.executor import _turn_record_observer
    from victor.framework.agentic_graph.nodes import act_node
    from victor.framework.agentic_graph.state import AgenticLoopStateModel

    class FailingCheckpointer(MemoryCheckpointer):
        async def save(self, _checkpoint):
            raise RuntimeError("durable write failed")

    completed_turn = _turn("completed")
    turn_executor = SimpleNamespace(execute_turn=AsyncMock(return_value=completed_turn))
    channel = TurnRecordChannel()

    async def act(state):
        return await act_node(state, turn_executor=turn_executor, turn_record_channel=channel)

    graph = StateGraph(AgenticLoopStateModel)
    graph.add_node("act", act)
    graph.set_entry_point("act")
    graph.add_edge("act", END)
    config = GraphConfig(
        checkpoint=CheckpointConfig(
            checkpointer=FailingCheckpointer(),
            checkpoint_after_nodes={"act"},
        )
    )

    result = await graph.compile().invoke(
        AgenticLoopStateModel(query="task"),
        config=config,
        thread_id="checkpoint-failure",
        node_observer=_turn_record_observer(channel),
    )

    assert result.success is False
    assert result.error == "durable write failed"
    assert channel.latest is not None
    assert channel.latest.content == "completed"
    assert channel.latest_live is completed_turn


def test_a_running_turn_omits_values_that_cannot_be_stored():
    """Storing the turn must neither keep a secret nor end a run whose tools already ran."""
    from pathlib import Path

    from victor.agent.services.turn_execution_runtime import TurnResult
    from victor.core.provider_messages import CompletionResponse

    turn = TurnResult(
        response=CompletionResponse(content="ok"),
        tool_results=[{"success": True, "result": {"password": "hunter2", "at": Path("/x")}}],
    )

    record = TurnRecord.from_turn_result(turn, omit=True)

    assert "hunter2" not in record.model_dump_json()
    # The checkpoint writer refuses the field name, not only its value.
    assert "password" not in record.tool_results[0]["result"]
    assert record.tool_results[0]["success"] is True
    assert record.tool_results[0]["result"]["at"] == "[not stored: PosixPath]"
    with pytest.raises(ValueError, match="password"):
        TurnRecord.from_turn_result(turn)


def test_a_dropped_credential_is_also_removed_from_the_same_data_as_text():
    """Tools return their data as fields and as text; dropping the field kept the text."""
    import json

    from victor.agent.services.turn_execution_runtime import TurnResult
    from victor.core.provider_messages import CompletionResponse

    raw = {
        "user": "bob",
        "password": "hunter2",
        "api_key": 'a"b\\c-long',
        "nested": {"credentials": ["hunter2-extended"]},
        "secret": "no",
    }
    turn = TurnResult(
        response=CompletionResponse(content="ok"),
        tool_results=[
            {"raw_output": raw, "result": str(raw)},
            {"result": json.dumps(raw), "note": "no change for bob"},
        ],
    )

    record = TurnRecord.from_turn_result(turn, omit=True)

    stored = json.dumps(record.tool_results)
    for hidden in ("hunter2", "extended", "c-long"):
        assert hidden not in stored
    assert "bob" in record.tool_results[0]["result"]
    # Very short values would match ordinary words, so they are left alone.
    assert record.tool_results[1]["note"] == "no change for bob"
    # The live turn is untouched.
    assert turn.tool_results[0]["raw_output"]["password"] == "hunter2"


def test_a_raw_provider_response_field_does_not_blank_the_result_text():
    from victor.agent.services.turn_execution_runtime import TurnResult
    from victor.core.provider_messages import CompletionResponse

    turn = TurnResult(
        response=CompletionResponse(content="ok"),
        tool_results=[{"raw_response": "the file text", "result": "the file text"}],
    )

    record = TurnRecord.from_turn_result(turn, omit=True)

    assert record.tool_results == [{"result": "the file text"}]


def _stored_results(*results):
    from victor.agent.services.turn_execution_runtime import TurnResult
    from victor.core.provider_messages import CompletionResponse

    turn = TurnResult(response=CompletionResponse(content="ok"), tool_results=list(results))
    return TurnRecord.from_turn_result(turn, omit=True).tool_results


def test_removing_a_credential_does_not_damage_the_rest_of_the_result():
    """It used to rename keys and the tool itself when a value matched a common word."""
    (stored,) = _stored_results(
        {
            "name": "read",
            "success": True,
            "raw_output": {"credentials": {"scope": "read", "field": "success"}},
            "result": "already read",
        }
    )
    assert stored["name"] == "read" and stored["success"] is True
    assert stored["result"] == "already [not stored]"


def test_a_credential_held_as_bytes_is_removed_from_text():
    raw = {"password": b"hunter2"}
    (stored,) = _stored_results({"raw_output": raw, "result": str(raw)})
    assert "hunter2" not in str(stored)


def test_many_credentials_drop_the_text_instead_of_searching_it_repeatedly():
    raw = {"credentials": [f"token-{index:05d}" for index in range(3000)]}
    (stored,) = _stored_results({"raw_output": raw, "result": str(raw), "note": "kept"})
    assert stored["result"] == "[not stored]" and stored["note"] == "kept"
