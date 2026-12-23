"""Single turn decisions on and just beside each threshold (see ``turn_decision_corpus.py``).

A run rarely lands exactly on a threshold, so a port that compares with ``>`` where the policy
compares with ``>=`` could replay every recorded run. Each case here starts from a state
written by hand, and most differ from their neighbours in one respect only.
"""

from __future__ import annotations

import hashlib
from typing import Any, Dict, Iterator, List, Optional

from victor.agent.action_authorizer import ActionIntent
from victor.agent.turn_policy import (
    TURN_STATE_SCHEMA_VERSION,
    TurnConfig,
    TurnObservation,
    TurnState,
)

from .turn_decision_corpus import controller_with, record_turn

_QUIET = {"enable_budget_warning": False}


def _config(changes: Dict[str, Any]) -> TurnConfig:
    """The default thresholds with ``changes``; a group may be given in part."""
    merged = TurnConfig().model_dump()
    for name, value in changes.items():
        merged[name] = {**merged[name], **value} if isinstance(value, dict) else value
    return TurnConfig.model_validate(merged)


def _state(given: Dict[str, Any]) -> TurnState:
    parts = ("spin", "content_repetition", "plateau", "search_novelty")
    return TurnState.model_validate(
        {
            "schema_version": TURN_STATE_SCHEMA_VERSION,
            "best_content_len": given.get("best_content_len", 0),
            **{part: given.get(part, {}) for part in parts},
        }
    )


def _case(
    name: str,
    given: Optional[Dict[str, Any]] = None,
    turn: Optional[Dict[str, Any]] = None,
    config: Optional[Dict[str, Any]] = None,
    *,
    spin_recorded: bool = False,
) -> Dict[str, Any]:
    controller = controller_with(_config(config or {}))
    controller.restore(_state(given or {}))
    observation = TurnObservation(**{"iteration": 1, "max_iterations": 20, **(turn or {})})
    row = record_turn(controller, observation, record_spin=not spin_recorded)
    return {**row, "kind": "edge", "name": name}


def _words(count: int) -> str:
    """``count`` different seven-letter words: 10 of them are 79 characters."""
    return " ".join(f"wordx{index:02d}" for index in range(count))


def _hash(content: str) -> str:
    return hashlib.md5(content.encode(), usedforsecurity=False).hexdigest()


def _calls(*names: str, blocked: bool = False, **changes: Any) -> Dict[str, Any]:
    return {
        "has_tool_calls": True,
        "all_blocked": blocked,
        "productive_count": 0 if blocked else len(names),
        "tool_names": set(names),
        "tool_count": len(names),
        "tool_signatures": {f"{name}:a" for name in names},
        "tool_results": [{"tool_name": name, "success": not blocked} for name in names],
        **changes,
    }


def _found(*files: str, also: str = "", **changes: Any) -> Dict[str, Any]:
    """A search that returned ``files``, with a call of the tool ``also`` beside it."""
    turn = _calls("code_search", *([also] if also else []))
    turn["tool_results"][0]["result_items"] = [{"path": file} for file in files]
    return {**turn, **changes}


def _repetition() -> Iterator[Dict[str, Any]]:
    ten = {"content_repetition": {"previous_content": _words(10), "repetition_count": 1}}
    # Overlap is shared words over all words: 8 of 10 is 0.8, and so on.
    for name, words in [
        ("overlap of exactly 0.8", 8),
        ("overlap of 0.7", 7),
        ("overlap of 0.6", 6),
        ("overlap of exactly 0.5", 5),
        ("overlap of exactly 0.3", 3),
    ]:
        yield _case(name, ten, {"content": _words(words)})
    for name, before, words in [
        ("overlap just under 0.8", 19, 15),
        ("overlap just above 0.3", 13, 4),
    ]:
        given = {"content_repetition": {"previous_content": _words(before), "repetition_count": 1}}
        yield _case(name, given, {"content": _words(words)})
    first = {"content_repetition": {"previous_content": _words(10)}}
    yield _case("a first overlap of 0.6", first, {"content": _words(6)})

    for length in (50, 51):
        text = "a" * length
        given = {"content_repetition": {"previous_content": text, "repetition_count": 1}}
        yield _case(f"a repeat of {length} characters", given, {"content": text})
    for length in (20, 21):
        given = {"content_repetition": {"repetition_count": 1}}
        yield _case(f"an answer of {length} characters", given, {"content": "b" * length})
    padded = {"content": "  " + "b" * 20 + "  "}
    yield _case("20 characters with spaces around them", ten, padded)

    answer = _words(4)
    same, other = _hash(answer), _hash("another answer")
    for name, hashes in [
        ("the third equal answer in a row", [same, same]),
        ("the third equal answer after another", [other, same, same]),
        ("the second equal answer in a row", [other, same]),
        ("three equal answers with another between", [same, other, same]),
    ]:
        yield _case(name, {"content_repetition": {"content_hashes": hashes}}, {"content": answer})
    for count in (4, 5):
        hashes = [_hash(str(index)) for index in range(count)]
        given = {"content_repetition": {"content_hashes": hashes}}
        yield _case(f"{count} remembered answers", given, {"content": answer})
    spaced = {"content": answer.upper().replace(" ", "\n  ")}
    given = {"content_repetition": {"content_hashes": [same, same]}}
    yield _case("an equal answer in other case and spacing", given, spaced)


def _spin() -> Iterator[Dict[str, Any]]:
    for count in (9, 10):
        given = {"spin": {"turn_signatures": [[f"read:{index}"] for index in range(count)]}}
        yield _case(f"{count} remembered turns of calls", given, _calls("read"))
    for name, turns in [
        ("the calls of the turn before", [["x"], ["read:a"]]),
        ("the calls of two turns before", [["read:a"], ["x"]]),
        ("the calls of three turns before", [["read:a"], ["x"], ["y"]]),
    ]:
        given = {"spin": {"turn_signatures": turns, "repetition_count": 1}}
        yield _case(name, given, _calls("read"))
    # A terminated run is not nudged, a blocked one is: that shows which state was reached.
    for repeats in (0, 1):
        given = {
            "spin": {
                "turn_signatures": [["read:a"]],
                "repetition_count": repeats,
                "consecutive_all_blocked": 1,
            }
        }
        turn = _calls("read", blocked=True)
        yield _case(f"blocked, with {repeats} repeats before", given, turn, _QUIET)
    for blocked in (0, 1, 2, 3):
        given = {"spin": {"consecutive_all_blocked": blocked}}
        turn = _calls("read", blocked=True)
        yield _case(f"blocked after {blocked} blocked turns", given, turn, _QUIET)
    for silent in (0, 1, 2):
        given = {"spin": {"consecutive_no_tool_turns": silent}}
        yield _case(f"no tools after {silent} turns without", given, {}, _QUIET)
    given = {
        "spin": {
            "consecutive_no_tool_turns": 2,
            "consecutive_all_blocked": 2,
            "consecutive_read_only_turns": 4,
        }
    }
    yield _case("a call that ends a silent, blocked stretch", given, _calls("shell"))
    yield _case("the turn is in the history already", given, _calls("read"), spin_recorded=True)

    for read_only in (3, 4):
        given = {"spin": {"consecutive_read_only_turns": read_only}}
        name = f"reading after {read_only} turns of reading"
        yield _case(name, given, _calls("read", "ls", "grep"), _QUIET)
        writing = {**_calls("read"), "intent": ActionIntent.WRITE_ALLOWED}
        yield _case(f"{name}, edits allowed", given, writing, _QUIET)
    used = {"spin": {"consecutive_read_only_turns": 4, "has_used_code_search": True}}
    yield _case("reading for long after a code search", used, _calls("read"), _QUIET)
    # The nudge policy has thresholds of its own.
    early = {**_QUIET, "nudge": {"read_only_escalation_threshold": 2}}
    given = {"spin": {"consecutive_read_only_turns": 1}}
    yield _case("a nudge policy that speaks up earlier", given, _calls("read"), early)
    late = {**_QUIET, "spin": {"read_only_escalation_threshold": 2}}
    yield _case("the same threshold on the spin history", given, _calls("read"), late)


def _novelty() -> Iterator[Dict[str, Any]]:
    def given(low: int = 2, turns: int = 5, files: int = 1, longest: int = 0) -> Dict[str, Any]:
        seen = [f"f{index}.py" for index in range(files)]
        return {
            "search_novelty": {"seen_files": seen, "consecutive_low": low, "search_turns": turns},
            "best_content_len": longest,
        }

    again = _found("f0.py", iteration=2)
    yield _case("a third search without news", given(), again)
    yield _case("a second search without news", given(low=1), again)
    yield _case("the same in the first iteration", given(), {**again, "iteration": 1})
    yield _case("the guard is off", given(), again, {"enable_search_novelty": False})
    for iteration in (3, 4):
        turn = {**again, "iteration": iteration}
        config = {"min_iterations_before_force_complete": 4}
        yield _case(f"iteration {iteration} of at least 4", given(), turn, config)
    for tool in ("edit", "write", "create_file", "replace_in_file", "edit_files", "read"):
        turn = _found("f0.py", also=tool, iteration=2)
        yield _case(f"a third search without news, beside {tool}", given(), turn)
    for turns in (1, 2):
        yield _case(f"after {turns} searches", given(turns=turns), again)
    half = {"novelty": {"novelty_ratio_threshold": 0.5}}
    yield _case("exactly the needed share of news", given(), _found("f0.py", "new.py"), half)
    yield _case("less than it", given(files=2), _found("f0.py", "f1.py", "new.py"), half)
    failed = _found("new.py")
    failed["tool_results"][0]["success"] = False
    yield _case("a failed search", given(), failed)

    def ready(**changes: Any) -> Dict[str, Any]:
        return given(**{"low": 0, "files": 3, "longest": 800, **changes})

    last = _found("f0.py", iteration=4)
    yield _case("answered, enough found, nothing new", ready(), last)
    yield _case("the longest answer is a little short", ready(longest=799), last)
    yield _case("too few files found", ready(files=2), last)
    yield _case("one iteration too early", ready(), {**last, "iteration": 3})
    yield _case("the last search found something", ready(), _found("f0.py", "n.py", iteration=4))
    yield _case("no search this turn", ready(low=1), _calls("read", iteration=4))
    yield _case("still editing", ready(), _found("f0.py", also="write", iteration=4))
    yield _case("the check is off", ready(), last, {"enable_fulfillment_complete": False})
    answer = {**last, "content": _words(100) + "."}
    yield _case("the answer comes with the search", ready(longest=0), answer)


def _plateau() -> Iterator[Dict[str, Any]]:
    def scores(*values: float) -> Dict[str, Any]:
        return {"plateau": {"scores": list(values)}}

    yield _case("scores exactly the tolerance apart", scores(0.05, 0.0), {}, _QUIET)
    yield _case("scores just within it", scores(0.049, 0.0), {}, _QUIET)
    yield _case("one score short of the window", scores(0.0), {}, _QUIET)
    yield _case("an old score outside the window", scores(0.9, 0.0, 0.0), {}, _QUIET)
    off = {**_QUIET, "enable_plateau_nudge": False}
    yield _case("a plateau that may not nudge", scores(0.0, 0.0), {}, off)
    writing = {"intent": ActionIntent.WRITE_ALLOWED}
    yield _case("a plateau, edits allowed", scores(0.0, 0.0), writing, _QUIET)
    yield _case("a productive plateau", scores(0.6, 0.6), _calls("shell", "edit"), _QUIET)
    yield _case("flat above the ceiling", scores(0.9, 0.9), _calls("shell", "edit", "a"), _QUIET)
    low = {**_QUIET, "plateau": {"ceiling": 0.3}}
    yield _case("flat exactly at the ceiling", scores(0.29, 0.29), _calls("shell"), low)
    narrow = {**_QUIET, "plateau": {"window": 2, "tolerance": 0.2}}
    yield _case("a shorter window", scores(0.1), {}, narrow)
    yield _case("a long answer counts no more than 0.7", {}, {"content": _words(200)}, _QUIET)
    many = _calls("shell", "edit", "a", "b")
    yield _case("a score counts no more than 1", {}, many, _QUIET)


def _budget() -> Iterator[Dict[str, Any]]:
    for iteration in (3, 4, 7):
        turn = _calls("shell", iteration=iteration, max_iterations=7)
        yield _case(f"iteration {iteration} of 7", {}, turn)
    writing = _calls("shell", iteration=4, max_iterations=7, intent=ActionIntent.WRITE_ALLOWED)
    yield _case("past half, edits allowed", {}, writing)
    yield _case("past half, warnings off", {}, writing, _QUIET)
    # Which nudge is sent when several apply.
    seen = {"seen_files": ["f0.py"], "consecutive_low": 1, "search_turns": 5}
    late = {"iteration": 15}
    yield _case("search and budget", {"search_novelty": seen}, _found("f0.py", **late))
    flat = {"plateau": {"scores": [0.0, 0.0]}}
    yield _case("plateau and budget", flat, late)
    silent = {**flat, "spin": {"consecutive_no_tool_turns": 1}}
    yield _case("silence, plateau and budget", silent, late)
    unproductive = _found("f0.py", productive_count=0, **late)
    yield _case("search, plateau and budget", {**flat, "search_novelty": seen}, unproductive)


def edge_rows() -> List[Dict[str, Any]]:
    rows = [*_repetition(), *_spin(), *_novelty(), *_plateau(), *_budget()]
    names = [row["name"] for row in rows]
    if len(set(names)) != len(names):
        raise ValueError("two edge cases have the same name")
    return rows
