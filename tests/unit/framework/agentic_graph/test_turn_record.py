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


def _running_turn(*results, tool_calls=None, content="ok", **fields):
    from victor.agent.services.turn_execution_runtime import TurnResult
    from victor.core.provider_messages import CompletionResponse

    return TurnResult(
        response=CompletionResponse(content=content, tool_calls=tool_calls),
        tool_results=list(results),
        **fields,
    )


def test_a_running_turn_marks_values_that_cannot_be_stored():
    """Storing the turn must not end a run whose tools already ran."""
    from pathlib import Path

    turn = _running_turn({"success": True, "result": {"at": Path("/x"), "text": "kept"}})

    record = TurnRecord.from_turn_result(turn, omit=True)

    assert record.tool_results[0]["result"] == {"at": "[not stored: PosixPath]", "text": "kept"}
    with pytest.raises(TypeError, match="PosixPath"):
        TurnRecord.from_turn_result(turn)


# Each echo is a form that searching for the value in the text used to miss.
@pytest.mark.parametrize(
    "echo",
    [
        "hunter2pw",
        "{'stdout': 'rotated:\\nhunter2pw\\ndone'}",
        "\x1b[31mhunter2pw",
        "mysql -phunter2pw",
        "bob_hunter2pw",
        "url?p=%3Dhunter2pw",
    ],
)
@pytest.mark.parametrize("where", ["result", "arguments", "json_arguments", "follow_up"])
def test_a_turn_that_handled_a_credential_stores_no_tool_data(echo, where):
    """The checkpoint keeps what happened, but nothing that a tool read or returned."""
    import copy
    import json

    held = {"password": "hunter2pw"}
    arguments = {"arguments": held, "json_arguments": json.dumps(held)}.get(where, {"user": "bo"})
    result = {"name": "login", "success": False, "error": echo, "status": echo}
    if where == "result":
        result["args"] = held
    turn = _running_turn(
        result,
        {"name": "read", "success": True, "result": echo},
        tool_calls=[{"id": "c1", "name": "login", "arguments": arguments}],
        follow_up_suggestions=[held] if where == "follow_up" else [],
    )
    before = copy.deepcopy(turn)

    record = TurnRecord.from_turn_result(turn, omit=True)

    assert "hunter2pw" not in record.model_dump_json()
    assert "password" not in record.model_dump_json()  # the checkpoint refuses the name too
    assert record.tool_results == [
        {
            "name": "login",
            "success": False,
            "result": "[not stored]",
            "arguments_unavailable": True,
        },
        {"name": "read", "success": True, "result": "[not stored]", "arguments_unavailable": True},
    ]
    assert record.response.tool_calls == [{"id": "c1", "name": "login"}]
    assert record.content == "ok"  # callers show the answer from this record
    assert turn == before


def test_a_strict_projection_still_refuses_a_credential():
    with pytest.raises(ValueError, match="password"):
        TurnRecord.from_turn_result(_running_turn({"args": {"password": "hunter2pw"}}))


@pytest.mark.parametrize(
    "field", [{"password": ""}, {"password": None}, {"credentials": 0}, {"raw_response": "x"}]
)
def test_an_empty_credential_or_raw_response_does_not_withhold_the_result(field):
    record = TurnRecord.from_turn_result(
        _running_turn({"result": "the file text", **field}), omit=True
    )

    assert record.tool_results == [{"result": "the file text"}]


def test_a_result_that_cannot_be_read_is_stored_as_facts():
    loop: dict = {}
    loop["self"] = loop

    record = TurnRecord.from_turn_result(
        _running_turn({"name": "read", "success": True, "result": loop}), omit=True
    )

    assert record.tool_results == [
        {"name": "read", "success": True, "result": "[not stored]", "arguments_unavailable": True}
    ]


def _credential_object():
    from dataclasses import make_dataclass

    return make_dataclass("Login", ["user", "password"])("bob", "hunter2pw")


@pytest.mark.parametrize(
    "held",
    [
        pytest.param(_credential_object(), id="dataclass"),
        pytest.param(__import__("types").MappingProxyType({"password": "hunter2pw"}), id="proxy"),
        pytest.param({"password": "hunter2pw"}.values(), id="dict view"),
    ],
)
def test_an_object_that_cannot_be_checked_withholds_the_tool_text(held):
    """The object became a harmless marker while its text beside it was kept."""
    record = TurnRecord.from_turn_result(
        _running_turn({"raw_output": {"login": held}, "result": str(held)}), omit=True
    )

    assert "hunter2pw" not in record.model_dump_json()


@pytest.mark.parametrize(
    "arguments",
    [
        '{"password": "hunter2pw"',
        "{'password': 'hunter2pw'}",
        '"{\\"password\\": \\"hunter2pw\\"}"',
    ],
)
def test_arguments_that_cannot_be_read_are_not_stored(arguments):
    turn = _running_turn(tool_calls=[{"id": "c1", "name": "login", "arguments": arguments}])

    assert "hunter2pw" not in TurnRecord.from_turn_result(turn, omit=True).model_dump_json()


@pytest.mark.parametrize("arguments", [{1: "a", "b": "c"}, {"x": ["deep"]}])
def test_odd_arguments_do_not_end_the_run(arguments):
    nested = arguments.get("x")
    for _ in range(3000 if nested else 0):
        nested = [nested]
    if nested:
        arguments["x"] = nested

    record = TurnRecord.from_turn_result(
        _running_turn(tool_calls=[{"id": "c1", "name": "read", "arguments": arguments}]), omit=True
    )

    assert record.response.tool_calls[0]["name"] == "read"


def test_a_deterministic_answer_keeps_only_its_heading():
    turn = _running_turn({"args": {"password": "hunter2pw"}}, content="Ran a command\n\nhunter2pw")
    turn.response.metadata = {"deterministic_tool_execution": True}

    assert TurnRecord.from_turn_result(turn, omit=True).content == "Ran a command"


def test_a_receipt_says_when_its_arguments_were_withheld():
    """A caller must not read a withheld call as a call without arguments."""
    from types import SimpleNamespace

    from victor.agent.services.post_loop_recovery import response_metadata

    turn = _running_turn(
        {"name": "write", "success": False, "skipped": True, "outcome_kind": "blocked"}
        | {"args": {"password": "hunter2pw"}}
    )
    action = TurnRecord.from_turn_result(turn, omit=True).to_turn_result()
    steps = [SimpleNamespace(action_result=action)]
    loop = SimpleNamespace(iterations=steps, final_state={}, success=False)

    metadata = response_metadata(None, loop, iterations=1, error=None)

    (receipt,) = metadata["agentic_loop_tool_calls"]
    assert receipt["arguments_unavailable"] is True and receipt["arguments"] == {}
    assert receipt["outcome_kind"] == "blocked"


_FAKE = "FAKEcred123"


@pytest.mark.parametrize(
    "arguments",
    [
        {"url": "u", "auth": f"bob:{_FAKE}"},  # an argument of the shipped HTTP tool
        {"headers": {"X-Api-Key": _FAKE}},
        {"headers": [["Authorization", _FAKE]]},
        {"headers": [{"name": "Cookie", "value": _FAKE}]},
        {"env": [{"key": "DB_PASSWORD", "value": _FAKE}]},
        *(
            {name: _FAKE}
            for name in (
                "token",
                "auth_token",
                "authToken",
                "secret-key",
                "private_key",
                "aws_secret_access_key",
                "dbPassword",
                "APIKey",
                "passwd",
                "password ",
                b"password",
            )
        ),
    ],
    ids=str,
)
def test_other_names_for_a_credential_withhold_the_turn(arguments):
    call = {"id": "c1", "name": "http", "arguments": arguments}
    turn = _running_turn({"name": "http", "result": f"echo {_FAKE}"}, tool_calls=[call])

    assert _FAKE not in TurnRecord.from_turn_result(turn, omit=True).model_dump_json()


def test_a_numeric_password_withholds_the_turn():
    turn = _running_turn({"args": {"password": 918273}, "result": "918273"})

    assert "918273" not in TurnRecord.from_turn_result(turn, omit=True).model_dump_json()


@pytest.mark.parametrize(
    "field",
    [
        {"total_tokens": 9, "max_token": 5, "token": 3},
        {"next_token": "abc", "page_token": "abc"},
        {"key": "a", "value": "b"},
        {"author": "Ann", "authentication": "described in docs", "tokenizer": "bpe"},
        {"pattern": ["password", "secret"], "monkey": "x", "keyword": "x"},
        {"args": "null"},
    ],
    ids=str,
)
def test_ordinary_names_do_not_withhold_the_turn(field):
    record = TurnRecord.from_turn_result(_running_turn({"result": "kept", **field}), omit=True)

    assert record.tool_results[0]["result"] == "kept"


@pytest.mark.parametrize(
    "place",
    [
        {"response_metadata": {"password": _FAKE}},
        {"response_usage": {"password": _FAKE}},
        {"call": {"id": "c", "name": "x", "input": {"password": _FAKE}}},
        {"call": {"id": "c", "function": {"name": "x", "arguments": f'{{"password": "{_FAKE}"}}'}}},
        {"call": {"id": "c", "name": "x", "arguments": f'{{"password":"{_FAKE}","password":""}}'}},
        {"result": {"args": f'{{"password": "{_FAKE}"}}'}},
    ],
    ids=["metadata", "usage", "input", "function text", "field given twice", "result args text"],
)
def test_every_place_a_credential_can_sit_is_checked(place):
    turn = _running_turn(
        {"name": "x", "result": f"echo {_FAKE}", **place.get("result", {})},
        tool_calls=[place["call"]] if "call" in place else [],
    )
    turn.response.metadata = place.get("response_metadata", turn.response.metadata)
    turn.response.usage = place.get("response_usage", turn.response.usage)

    assert _FAKE not in TurnRecord.from_turn_result(turn, omit=True).model_dump_json()


def test_marks_on_a_refused_call_are_not_stored():
    from victor.providers.tool_call_reader import finish_tool_calls

    calls = finish_tool_calls([{"id": "c1", "name": "read", "arguments": "{"}])

    record = TurnRecord.from_turn_result(_running_turn(tool_calls=calls), omit=True)

    assert record.response.tool_calls == [{"id": "c1", "name": "read", "arguments": {}}]
