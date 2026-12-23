"""What the per-turn decision remembers is plain data (FEP-0052, phase 1).

A decision may depend only on ``TurnState``, the turn's observation and the thresholds. If any
detector kept something outside its state, continuing a run from a saved state would decide
differently, so the tests here continue every turn from a saved state and compare.
"""

import json

import pytest
from pydantic import ValidationError

from victor.agent.search_novelty import NoveltyConfig, NoveltyHistory, SearchNoveltyTracker
from victor.agent.turn_policy import (
    MAX_ALL_BLOCKED,
    ContentRepetitionDetector,
    PlateauDetector,
    PlateauHistory,
    RepetitionHistory,
    SpinDetector,
    SpinDetectorConfig,
    SpinHistory,
    SpinState,
    TurnEvaluationController,
    TurnObservation,
    TurnState,
)

LONG_WORDS = (
    "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu nu xi omicron pi rho "
    "sigma tau upsilon"
).split()
SHORT = [
    "Searching the same corner again.",
    "The same files come back once more.",
    "And again the same two files.",
    "Nothing new in this search either.",
]


def _long(turn):
    """Over 800 characters, and sharing no word with another turn's text."""
    line = " ".join(f"{word}{turn}" for word in LONG_WORDS) + ". "
    return line * (800 // len(line) + 1)


def _search(query, *paths):
    return {
        "tool_name": "code_search",
        "success": True,
        "args": {"query": query},
        "result_items": [{"path": path} for path in paths],
    }


def _look(turn, results, content=None):
    """A turn that searched; ``content`` defaults to a long, distinct answer."""
    return TurnObservation(
        content=_long(turn) if content is None else content,
        productive_count=1,
        has_tool_calls=True,
        tool_names={"code_search"},
        tool_count=1,
        tool_signatures={f"code_search:{turn}"},
        tool_results=list(results),
        iteration=turn,
        max_iterations=12,
    )


def _shell(turn, content="Running the tests."):
    return TurnObservation(
        content=content,
        productive_count=1,
        has_tool_calls=True,
        tool_names={"shell"},
        tool_count=1,
        tool_signatures={f"shell:{turn}"},
        iteration=turn,
        max_iterations=8,
    )


def _use(turn, tool, *, call=None, blocked=False, content="", limit=20):
    """A turn that made one call; ``call`` defaults to one no other turn makes."""
    return TurnObservation(
        content=content,
        productive_count=0 if blocked else 1,
        has_tool_calls=True,
        all_blocked=blocked,
        tool_names={tool},
        tool_count=1,
        tool_signatures={call or f"{tool}:{turn}"},
        iteration=turn,
        max_iterations=limit,
    )


def _similar(turn):
    """Shares eight of twelve words with another turn's text: alike, but no near-duplicate."""
    shared = "checking whether parser handles nested quotes inside comments"
    return f"{shared} first{turn} second{turn}"


def _idle(turn, content):
    return TurnObservation(content=content, iteration=turn, max_iterations=8)


FRESH = [_search("q1", "a.py", "b.py"), _search("q2", "c.py", "d.py")]
SEEN = [_search("q3", "a.py", "b.py")]

# (observations, the nudge kinds and stop reasons they must produce). Between them the runs depend
# on every remembered field; see test_forgetting_any_field_changes_what_is_decided.
RUNS = {
    "search-saturation": (
        # Short answers, so that "enough findings and an answer" cannot end the run first.
        [
            _look(1, FRESH, SHORT[0]),
            _look(2, FRESH, SHORT[1]),
            _look(3, SEEN, SHORT[2]),
            _look(4, SEEN, SHORT[3]),
            _look(5, SEEN, SHORT[0]),
        ],
        {"synthesize"},
        {"search_saturated"},
    ),
    "fulfilled": (
        [_look(1, FRESH), _look(2, FRESH), _look(3, SEEN), _look(4, SEEN)],
        set(),
        {"fulfilled"},
    ),
    "spin-plateau-budget": (
        [
            _idle(1, "Still thinking."),
            _idle(2, "Not done yet."),
            _idle(3, "Working on it."),
            _shell(4),
            _shell(5),
            _shell(6),
        ],
        {"repetition_break", "plateau", "budget_warning"},
        set(),
    ),
    "repeated-answer": (
        [
            TurnObservation(
                content="I have now fixed the bug in the parser. " * 2,
                has_tool_calls=True,
                tool_names={"edit"},
                tool_count=1,
                tool_signatures={f"edit:{turn}"},
                iteration=turn,
                max_iterations=8,
            )
            for turn in (1, 2, 3)
        ],
        set(),
        {"content_repetition"},
    ),
    "repeated-short-answer": (
        [_use(turn, "edit", content="All of the tests pass now.") for turn in (1, 2, 3)],
        set(),
        {"content_repetition"},
    ),
    "similar-answers": (
        [_use(turn, "edit", content=_similar(turn)) for turn in (1, 2, 3)],
        set(),
        {"content_repetition"},
    ),
    "answered-early": (
        [
            _look(1, FRESH),
            _look(2, FRESH, SHORT[1]),
            _look(3, SEEN, SHORT[2]),
            _look(4, SEEN, SHORT[3]),
        ],
        set(),
        {"fulfilled"},
    ),
    "same-call": ([_use(turn, "shell", call="shell:same") for turn in (1, 2, 3)], set(), set()),
    "all-blocked": (
        [_use(turn, "shell", blocked=True) for turn in range(1, MAX_ALL_BLOCKED + 1)],
        {"different_tools", "plateau"},
        set(),
    ),
    "only-reading": ([_use(turn, "read") for turn in range(1, 6)], {"code_search"}, set()),
    "reading-after-a-search": (
        [_use(1, "code_search")] + [_use(turn, "read") for turn in range(2, 7)],
        set(),
        set(),
    ),
}

# The loop treats an answer differently once a tool was used, so one run ends without one.
RUNS["answer-after-a-tool"] = ([_use(1, "edit"), _idle(2, "Here is the answer.")], set(), set())

# The runs that end because of the spin state, which the loop reads next to the decision.
SPUN_OUT = {"same-call", "all-blocked", "spin-plateau-budget"}

FIELDS = [
    f"{section}.{name}"
    for section, history in (
        ("spin", SpinHistory),
        ("content_repetition", RepetitionHistory),
        ("plateau", PlateauHistory),
        ("search_novelty", NoveltyHistory),
    )
    for name in history.model_fields
] + ["best_content_len"]


def _kinds(decisions):
    return {decision.nudge_kind for decision, *_ in decisions if decision.nudge_kind}


def _stops(decisions):
    return {decision.stop_reason for decision, *_ in decisions if decision.stop}


def _forget(state, field):
    """``state`` with one remembered field back at its starting value."""
    empty = TurnEvaluationController().snapshot()
    section, _, name = field.rpartition(".")
    if not section:
        return state.model_copy(update={name: getattr(empty, name)})
    start = getattr(getattr(empty, section), name)
    return state.model_copy(
        update={section: getattr(state, section).model_copy(update={name: start})}
    )


def _run(observations, *, continue_from_saved, record_spin, forget=None):
    """Decide every turn, optionally rebuilding everything from the saved state first.

    Returns, for each turn, everything the loop decides on (the decision, the spin state and
    whether any tool was used so far), and the state saved after it.
    """
    controller = TurnEvaluationController()
    decisions, states = [], []
    for observation in observations:
        if continue_from_saved:
            saved = TurnState.model_validate_json(controller.snapshot().model_dump_json())
            if forget:
                saved = _forget(saved, forget)
            spin = SpinDetector(
                config=controller.spin_detector.config,
                **saved.spin.model_dump(),
            )
            controller = TurnEvaluationController(
                spin_detector=spin,
                nudge_policy=controller.nudge_policy,
                enable_plateau_nudge=controller._enable_plateau_nudge,
                enable_budget_warning=controller._enable_budget_warning,
                enable_search_novelty=controller._enable_search_novelty,
            )
            controller.restore(saved)
        if not record_spin:
            # The loop records the turn itself and asks the controller only to judge it.
            controller.spin_detector.record_turn(
                has_tool_calls=observation.has_tool_calls,
                all_blocked=observation.all_blocked,
                tool_names=observation.tool_names,
                tool_count=observation.tool_count,
                tool_signatures=observation.tool_signatures,
            )
        decision = controller.evaluate(observation, record_spin=record_spin)
        spin = controller.spin_detector
        decisions.append((decision, spin.state, spin.total_tool_calls > 0))
        states.append(controller.snapshot())
    return decisions, states


@pytest.mark.parametrize("name", sorted(RUNS))
def test_the_runs_reach_the_decisions_they_list(name):
    observations, nudges, stops = RUNS[name]

    decisions, _ = _run(observations, continue_from_saved=False, record_spin=True)

    assert _kinds(decisions) == nudges
    assert _stops(decisions) == stops
    assert (SpinState.TERMINATED in {spin for _, spin, _ in decisions}) == (name in SPUN_OUT)


@pytest.mark.parametrize("field", FIELDS)
def test_forgetting_any_field_changes_what_is_decided(field):
    """So a detector that kept such a value outside its state would be caught below."""
    changed = [
        name
        for name, (observations, _, _) in RUNS.items()
        if _run(observations, continue_from_saved=True, record_spin=True, forget=field)[0]
        != _run(observations, continue_from_saved=False, record_spin=True)[0]
    ]

    assert changed


@pytest.mark.parametrize("record_spin", [True, False], ids=["controller-records", "loop-records"])
@pytest.mark.parametrize("name", sorted(RUNS))
def test_a_run_continued_from_its_saved_state_decides_the_same(name, record_spin):
    observations = RUNS[name][0]

    whole, whole_states = _run(observations, continue_from_saved=False, record_spin=record_spin)
    resumed, resumed_states = _run(observations, continue_from_saved=True, record_spin=record_spin)

    assert resumed == whole
    assert resumed_states == whole_states


def test_that_comparison_fails_when_the_saved_state_is_dropped(monkeypatch):
    """Otherwise the test above would pass for a detector that remembers nothing."""
    observations = RUNS["search-saturation"][0]
    whole, _ = _run(observations, continue_from_saved=False, record_spin=True)
    monkeypatch.setattr(TurnEvaluationController, "restore", lambda self, state: None)

    resumed, _ = _run(observations, continue_from_saved=True, record_spin=True)

    assert resumed != whole
    assert "synthesize" in _kinds(whole) and "synthesize" not in _kinds(resumed)


def test_a_saved_state_does_not_change_when_the_run_goes_on():
    controller = TurnEvaluationController()
    controller.evaluate(_look(1, FRESH), record_spin=True)
    saved = controller.snapshot()

    controller.evaluate(_look(2, FRESH), record_spin=True)
    controller.evaluate(_look(3, SEEN), record_spin=True)

    assert saved.spin.total_tool_calls == 1
    assert saved.spin.turn_signatures == [{"code_search:1"}]
    assert saved.search_novelty.seen_files == {"a.py", "b.py", "c.py", "d.py"}
    assert saved.search_novelty.search_turns == 1
    assert saved.search_novelty.consecutive_low == 0
    assert (
        saved.content_repetition.content_hashes
        and len(saved.content_repetition.content_hashes) == 1
    )
    assert controller.snapshot().search_novelty.search_turns == 3
    assert controller.snapshot().search_novelty.consecutive_low == 1


def test_state_round_trips_through_json():
    controller = TurnEvaluationController(
        content_repetition=ContentRepetitionDetector(min_content_len=5, history=3),
        plateau=PlateauDetector(window=2),
        search_novelty=SearchNoveltyTracker(config=NoveltyConfig(min_search_turns=1)),
    )
    for observation in RUNS["search-saturation"][0] + RUNS["repeated-answer"][0]:
        controller.evaluate(observation, record_spin=True)
    saved = controller.snapshot()

    text = saved.model_dump_json()
    loaded = TurnState.model_validate_json(text)

    assert loaded == saved
    assert json.loads(text)["spin"]["turn_signatures"][-1] == ["edit:3"]
    assert loaded.search_novelty.seen_files == {"a.py", "b.py", "c.py", "d.py"}
    assert loaded.content_repetition.repetition_count >= 1


@pytest.mark.parametrize("container", [set, frozenset, tuple, list])
def test_repeated_calls_are_noticed_after_a_restore_whatever_held_them(container):
    controller = TurnEvaluationController()
    states = []
    for _ in range(3):
        controller.restore(controller.snapshot())
        states.append(
            controller.spin_detector.record_turn(
                has_tool_calls=True, tool_count=2, tool_signatures=container(["read:a", "b"])
            )
        )

    assert states == [SpinState.NORMAL, SpinState.NORMAL, SpinState.TERMINATED]


def test_the_detector_does_not_keep_the_callers_own_set():
    detector = SpinDetector()
    signatures = {"read:a"}
    detector.record_turn(has_tool_calls=True, tool_signatures=signatures)

    signatures.add("read:b")

    assert detector.turn_signatures == [{"read:a"}]


def test_json_lists_sets_in_a_fixed_order():
    names = [f"{letter}.py" for letter in "hgfedcba"]
    controller = TurnEvaluationController()
    controller.evaluate(_look(1, [_search("q", *names)]), record_spin=False)
    controller.spin_detector.record_turn(has_tool_calls=True, tool_signatures=set(names))

    data = json.loads(controller.snapshot().model_dump_json())

    assert data["search_novelty"]["seen_files"] == sorted(names)
    assert data["spin"]["turn_signatures"] == [sorted(names)]


def test_restoring_an_earlier_state_replays_the_decision_made_after_it():
    observations = RUNS["fulfilled"][0]
    controller = TurnEvaluationController()
    controller.evaluate(observations[0], record_spin=True)
    controller.evaluate(observations[1], record_spin=True)
    after_two = controller.snapshot()
    expected = controller.evaluate(observations[2], record_spin=True)

    controller.evaluate(observations[3], record_spin=True)
    assert controller.snapshot() != after_two

    controller.restore(after_two)
    assert controller.evaluate(observations[2], record_spin=True) == expected


def test_restore_replaces_the_memory_and_leaves_the_thresholds_alone():
    donor = TurnEvaluationController()
    donor.evaluate(_look(1, FRESH), record_spin=True)
    donor.evaluate(_idle(2, "No tools here."), record_spin=True)
    saved = donor.snapshot()

    controller = TurnEvaluationController(
        spin_detector=SpinDetector(config=SpinDetectorConfig(max_no_tool_turns=9)),
        enable_budget_warning=False,
    )
    controller.evaluate(_shell(7), record_spin=True)
    controller.restore(saved)

    assert controller.snapshot() == saved
    assert controller.spin_detector.config.max_no_tool_turns == 9
    assert controller._enable_budget_warning is False
    assert controller.evaluate(_idle(3, "Still no tools."), record_spin=True) == donor.evaluate(
        _idle(3, "Still no tools."), record_spin=True
    )


def test_restoring_from_live_detectors_does_not_bring_their_thresholds():
    donor = SpinDetector(config=SpinDetectorConfig(max_no_tool_turns=99), total_tool_calls=4)
    controller = TurnEvaluationController()

    controller.restore(controller.snapshot().model_copy(update={"spin": donor}))

    assert controller.spin_detector.total_tool_calls == 4
    assert (
        controller.spin_detector.config.max_no_tool_turns == SpinDetectorConfig().max_no_tool_turns
    )


@pytest.mark.parametrize(
    "change",
    [
        {"schema_version": "victor.turn.state.v2"},
        {"iteration": 4},
        {"spin": {"total_tool_calls": "many"}},
        {"spin": {"total_tool_calls": "7"}},
        {"spin": {"total_tool_calls": -1}},
        {"spin": {"has_used_code_search": "yes"}},
        {"spin": {"config": {}}},
        {"best_content_len": True},
        {"plateau": {"scores": ["1.5"]}},
        {"search_novelty": {"seen_files": "a.py"}},
    ],
)
def test_state_that_does_not_match_the_schema_is_refused(change):
    saved = json.loads(TurnEvaluationController().snapshot().model_dump_json())
    TurnState.model_validate_json(json.dumps(saved))

    with pytest.raises(ValidationError):
        TurnState.model_validate_json(json.dumps({**saved, **change}))


@pytest.mark.parametrize("part", sorted(TurnState.model_fields))
def test_state_with_a_missing_part_is_refused(part):
    saved = json.loads(TurnEvaluationController().snapshot().model_dump_json())
    del saved[part]

    with pytest.raises(ValidationError):
        TurnState.model_validate_json(json.dumps(saved))


@pytest.mark.parametrize(
    ("detector", "history", "thresholds"),
    [
        (SpinDetector, SpinHistory, {"REPETITION_THRESHOLD", "config"}),
        (ContentRepetitionDetector, RepetitionHistory, {"min_content_len", "history"}),
        (PlateauDetector, PlateauHistory, {"window", "tolerance", "ceiling"}),
        (SearchNoveltyTracker, NoveltyHistory, {"config"}),
    ],
)
def test_a_detector_is_its_history_plus_thresholds(detector, history, thresholds):
    assert set(history.model_fields) | thresholds == set(detector.model_fields)

    fresh = detector()
    fresh.reset()
    assert history(**{name: getattr(fresh, name) for name in history.model_fields}) == history()
