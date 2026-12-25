# Copyright 2026 Vijaykumar Singh <vijay@anvaiops.com>
# SPDX-License-Identifier: Apache-2.0
"""The prompt learner never uses demo sessions unless a caller names them."""

import json
import sqlite3
import types

import pytest

from victor.framework.rl.learners.prompt_optimizer import PromptOptimizerLearner
from victor.framework.rl.learners.trace_collection import (
    _UNMARKED_DEMO_OPENINGS,
    TraceCollector,
    is_demo_prompt,
)

MARKER = "(Reference run-0a1b2c3d: answer from the files of this run only.)"
COLLECT = pytest.mark.parametrize("collect", ["collect_v1", "collect_v2"])


def _session(sid, *, source=None, prompt="fix the bug"):
    """A session of three events, as the usage logger writes them."""
    events = [
        ("session_start", {"provider": "zai", "model": "m"}, source),
        ("user_prompt", {"content": prompt}, source),
        ("tool_result", {"tool_name": "read", "success": True}, source),
        ("tool_result", {"tool_name": "read", "success": True}, source),
    ]
    return [
        {
            "session_id": sid,
            "event_type": kind,
            "data": data,
            **({"run_source": label} if label else {}),
        }
        for kind, data, label in events
    ]


@pytest.fixture
def logs(tmp_path, monkeypatch):
    import victor.config.settings as settings

    # The agent's settings read their user profile from here too, so the stub must carry
    # every directory the runtime asks for, not only the one the tests write to.
    monkeypatch.setattr(
        settings,
        "get_project_paths",
        lambda: types.SimpleNamespace(
            global_logs_dir=tmp_path, global_victor_dir=tmp_path / "victor"
        ),
    )

    def write(*sessions):
        with open(tmp_path / "usage.jsonl", "w") as f:
            f.writelines(json.dumps(event) + "\n" for events in sessions for event in events)

    write.path = tmp_path / "usage.jsonl"
    return write


def _ids(collect, **kwargs):
    return {t.session_id for t in getattr(TraceCollector(lambda: {}), collect)(**kwargs)}


@COLLECT
def test_demos_are_excluded_before_the_window_is_cut(logs, collect):
    demos = [_session(f"d{i}", source="demo") for i in range(5)]
    logs(_session("real1", source="chat"), _session("real2", source="chat"), *demos)
    assert _ids(collect, limit=2) == {"real1", "real2"}


@COLLECT
def test_a_demo_is_admitted_only_when_named(logs, collect):
    logs(_session("c", source="chat"), _session("d", source="demo"), _session("old"))
    assert _ids(collect) == {"c", "old"}
    assert _ids(collect, sources=["demo"]) == {"d"}
    assert _ids(collect, sources="demo") == {"d"}
    assert _ids(collect, sources=["chat", "unknown"]) == {"c", "old"}


@COLLECT
def test_logged_demos_without_a_label_are_recognised(logs, collect):
    marked = f"Review billing.py\n\n{MARKER}"
    logs(
        _session("legacy", prompt=marked),
        # An older harness on a newer runtime is stamped with the default label.
        _session("defaulted", source="chat", prompt=marked),
        _session("real"),
    )
    before = logs.path.read_bytes()
    assert _ids(collect) == {"real"}
    assert _ids(collect, sources=["demo"]) == {"legacy", "defaulted"}
    assert logs.path.read_bytes() == before


@pytest.mark.parametrize(
    "prompt",
    [
        "run the demos in examples/demos and tell me what fails",
        "what does 'Reference run-0a1b2c3d' mean?",
        f"why does the demo harness append {MARKER}",
        f"The log says\n\n{MARKER}\n\nwhat is that?",
        "Compare\n\n(Reference run-7: answer from the files of this run only.)",
        "",
        None,
    ],
)
def test_a_chat_about_demos_is_not_a_demo(logs, prompt):
    assert not is_demo_prompt(prompt)
    logs(_session("chat", prompt=prompt))
    assert _ids("collect_v1") == {"chat"}


def test_only_a_user_prompt_can_carry_the_marker(logs):
    """An agent that reads a demo transcript is still working for a person."""
    events = _session("chat")
    events[-1]["data"]["result"] = f"x\n\n{MARKER}"
    events.append(
        {
            "session_id": "chat",
            "event_type": "assistant_response",
            "data": {"content": f"x\n\n{MARKER}"},
        }
    )
    logs(events)
    assert _ids("collect_v1") == {"chat"}


@pytest.mark.parametrize("part", ["workflow", "benchmark"])
def test_a_chat_that_ran_something_else_is_still_a_chat(logs, part):
    logs(_session("c", source="chat") * 10 + _session("c", source=part))
    (trace,) = TraceCollector(lambda: {}).collect_v1()
    assert trace.run_source == "chat"


@pytest.mark.parametrize("first", ["chat", "benchmark"])
def test_one_demo_event_marks_the_whole_session(logs, first):
    events = _session("s", source=first)
    events[2]["run_source"] = "demo"
    logs(events)
    assert _ids("collect_v1") == set()
    assert _ids("collect_v1", sources=["demo"]) == {"s"}


def _at(timestamp, prompt):
    return [{**event, "timestamp": timestamp} for event in _session("s", prompt=prompt)]


@COLLECT
@pytest.mark.parametrize("opening", _UNMARKED_DEMO_OPENINGS)
def test_unmarked_demo_runs_are_recognised_only_in_their_window(logs, collect, opening):
    prompt = opening + " And the rest of the task."
    logs(_at("2026-12-22T21:00:00.000000+00:00", prompt))
    assert _ids(collect) == set()
    assert _ids(collect, sources=["demo"]) == {"s"}

    for outside in ("2026-12-22T19:29:59+00:00", "2026-12-22T23:16:00+00:00", None):
        logs(_at(outside, prompt))
        assert _ids(collect) == {"s"}, outside


@pytest.mark.parametrize(
    "prompt",
    [
        "Review billing.py in this workspace for defects.",
        "Write analyze.py as before.",
        "Read sources.md and claims.txt and summarise them",
        "Why did the demo say: Write analyze.py as before. Reply DONE.",
        "Fix the bug in calc.py.",
    ],
)
def test_a_similar_chat_in_the_window_is_kept(logs, prompt):
    logs(_at("2026-12-22T21:00:00+00:00", prompt))
    assert _ids("collect_v1") == {"s"}


def test_records_without_a_source_stay_readable(logs):
    logs(_session("old"))
    (trace,) = TraceCollector(lambda: {}).collect_v1()
    assert trace.run_source == "unknown"


@pytest.mark.parametrize("collect", ["collect_v1", "collect_v2", "collect_from_conversations"])
def test_a_misspelt_source_is_refused(logs, collect):
    logs(_session("c"))
    with pytest.raises(ValueError, match="demos"):
        _ids(collect, sources=["demos"])


@pytest.fixture
def store(tmp_path, monkeypatch):
    """A real conversation store; sessions are added oldest first."""
    from victor.agent.conversation import store as store_module
    from victor.agent.conversation.types import MessageRole

    real = store_module.ConversationStore(db_path=tmp_path / "project.db")
    monkeypatch.setattr(store_module, "ConversationStore", lambda: real)

    def add(prompt):
        sid = real.create_session(project_path=str(tmp_path)).session_id
        real.add_message(sid, MessageRole.USER, prompt)
        for name in ("read", "edit"):
            real.add_message(sid, MessageRole.TOOL, "done", tool_name=name)
        return sid

    return add


def test_the_store_has_no_chat_label(store):
    sid = store("fix the bug")
    assert _ids("collect_from_conversations", sources=["chat"]) == set()
    assert _ids("collect_from_conversations", sources=["chat", "unknown"]) == {sid}


def test_conversation_store_demos_are_excluded_before_the_limit(store):
    real = store("fix the bug, not a demo")
    demos = {store(f"Review billing.py\n\n{MARKER}") for _ in range(3)}
    assert _ids("collect_from_conversations", limit=1) == {real}
    assert _ids("collect_from_conversations", sources=["demo"]) == demos


class _Strategy:
    """Records the evidence it is given and proposes nothing."""

    def __init__(self):
        self.seen = None

    def reflect(self, traces, *args, **kwargs):
        self.seen = {t.session_id for t in traces}
        return ""


@pytest.fixture
def learner(monkeypatch):
    built = PromptOptimizerLearner(name="t", db_connection=sqlite3.connect(":memory:"))
    built._strategy = _Strategy()
    monkeypatch.setattr(built, "_collect_traces_from_conversations", lambda **kwargs: [])
    return built


def test_evolve_reflects_on_demos_only_when_asked(logs, learner):
    logs(
        *[_session(f"c{i}", source="chat") for i in range(6)],
        *[_session(f"d{i}", source="demo") for i in range(60)],
    )
    learner.evolve("TEST", "text")
    assert learner._strategy.seen == {f"c{i}" for i in range(6)}

    learner.evolve("TEST", "text", evidence_sources=["demo"])
    assert learner._strategy.seen and all(s.startswith("d") for s in learner._strategy.seen)


async def test_a_demo_turn_never_reaches_the_learner(logs, tmp_path, monkeypatch):
    """The harness's own turn, with a stubbed client that logs as the runtime does."""
    import victor.config.model_capabilities as model_capabilities
    from examples.demos.harness.agent import FrameworkAgent
    from victor.observability.analytics.enhanced_logger import EnhancedUsageLogger

    # The agent's real settings read the user's profile through the `logs` fixture's stub, but
    # only when this module-level cache is cold. Another test usually warms it first; whether
    # it did must not decide this test.
    monkeypatch.setattr(model_capabilities, "_tool_capable_patterns_cache", None)

    usage = EnhancedUsageLogger(log_file=logs.path, enabled=True)

    class _Client:
        async def stream(self, message):
            usage.log_event("user_prompt", {"content": message})
            for _ in range(2):
                usage.log_event("tool_result", {"tool_name": "read", "success": True})
            yield types.SimpleNamespace(event_type="content", content="ok", metadata={})

        def get_last_turn_cost(self):
            return {"task_id": "turn-1", "request_count": 1}

    agent = FrameworkAgent(
        tmp_path, mode="review", tools=["read"], model="glm-5.3-flash", endpoint="coding"
    )
    agent._client, agent._reference = _Client(), "run-0a1b2c3d"
    turn = await agent.turn("Review billing.py")
    assert turn.text == "ok"

    events = [json.loads(line) for line in logs.path.read_text().splitlines()]
    assert {event["run_source"] for event in events} == {"demo"}
    # The reference line alone is enough, as it is for the sessions already logged.
    assert is_demo_prompt(events[0]["data"]["content"])
    assert _ids("collect_v2") == set()
    assert _ids("collect_v2", sources=["demo"]) == {usage.session_id}
