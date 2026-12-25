"""The feedback directory index: a load reads only what changed and answers the same."""

from __future__ import annotations

import errno
import inspect
import json
import os
import sys
import threading
import time
import types
from pathlib import Path
from typing import Any, Optional

import pytest

from victor.evaluation import runtime_feedback as rf
from victor.evaluation import runtime_feedback_index as rfi
from victor_contracts.runtime_evaluation import RuntimeEvaluationFeedback

CANONICAL = rf.RUNTIME_EVALUATION_FEEDBACK_FILENAME
ANSWERS = rfi.ANSWERS_FILENAME
PAYLOADS = rfi.PAYLOADS_FILENAME
INDEX_FILES = {ANSWERS, PAYLOADS}
SCOPED = rf.runtime_evaluation_feedback_scope_from_context({"provider": "zai", "model": "m1"})
OTHER = rf.runtime_evaluation_feedback_scope_from_context({"provider": "other", "model": "m2"})
UNTRUSTED = ["truncated", "not-json", "other-schema", "other-code", "malformed-entry", "extra-key"]
DAY = 24 * 3600


@pytest.fixture(autouse=True)
def nothing_remembered():
    """A process that has not answered yet, before and after every test."""
    rfi.clear_remembered_answers()
    yield
    rfi.clear_remembered_answers()


@pytest.fixture(autouse=True)
def settled(monkeypatch):
    """A clock a minute ahead, so the files a test has just written count as quiet.

    Only the tests of the quiet period itself put the clock back.
    """
    monkeypatch.setattr(rfi, "_now", lambda: time.time() + 60)


@pytest.fixture
def just_written(monkeypatch):
    """The real clock: files a test has just written count as recently changed."""
    monkeypatch.setattr(rfi, "_now", time.time)


@pytest.fixture
def reads(monkeypatch):
    """Count every result file a load or a plain read reads, by name."""
    counted: list[str] = []
    read = rf._load_feedback_payload_file

    def counting(path: Path):
        counted.append(Path(path).name)
        return read(path)

    monkeypatch.setattr(rf, "_load_feedback_payload_file", counting)
    return counted


@pytest.fixture
def aggregations(monkeypatch):
    """Count every time an answer is aggregated from the files."""
    counted: list[Any] = []
    aggregate = rf._aggregate_feedback_directory

    def counting(files, target_path, scope):
        counted.append(scope)
        return aggregate(files, target_path, scope)

    monkeypatch.setattr(rf, "_aggregate_feedback_directory", counting)
    return counted


def _result(
    completion: float,
    *,
    source: str = "benchmark_truth_feedback",
    saved_at: str = "2026-04-25T00:00:00+00:00",
) -> dict[str, Any]:
    return {
        "runtime_evaluation_feedback": {
            "completion_threshold": completion,
            "enhanced_progress_threshold": completion / 2,
            "minimum_supported_evidence_score": completion + 0.05,
            "metadata": {
                "source": source,
                "validated_evaluation_truth": source != "heuristic_runtime_feedback",
                "truth_alignment_rate": 0.9,
                "task_count": 10,
                "saved_at": saved_at,
            },
        }
    }


def _write(directory: Path, name: str, record: Any) -> Path:
    path = directory / name
    path.write_text(json.dumps(record, indent=2))
    return path


def _history(directory: Path, count: int = 6) -> list[Path]:
    """``count`` validated results with different thresholds and times."""
    return [
        _write(
            directory,
            f"eval_guide_202604{index + 1:02d}_010101.json",
            _result(0.5 + index / 20, saved_at=f"2026-04-{index + 1:02d}T00:00:00+00:00"),
        )
        for index in range(count)
    ]


def _target(directory: Path) -> Path:
    return directory / CANONICAL


def _plain(directory: Path, scope=None) -> Optional[RuntimeEvaluationFeedback]:
    """What a load answers by reading every file, with nothing remembered.

    It reads the files itself, so a test that counts reads takes it first.
    """
    files = rf._DirectoryFiles(directory)
    return rf._aggregate_feedback_directory(files, _target(directory), scope)


def _load(directory: Path, scope=None) -> Optional[RuntimeEvaluationFeedback]:
    return rf.load_runtime_evaluation_feedback(_target(directory), scope=scope)


def _new_process() -> None:
    """Forget what this process remembers, as a process that has just started would."""
    rfi.clear_remembered_answers()


def _document(directory: Path, part: str) -> dict[str, Any]:
    """One index file as it is on disk."""
    return json.loads((directory / rfi._FILENAME[part]).read_text())[part]


def _files(directory: Path) -> set[str]:
    return {path.name for path in directory.iterdir() if path.is_file()}


def _damaged(document: dict[str, Any], part: str, damage: str) -> str:
    """The text to put in an index file's place to make it one that cannot be trusted."""
    if damage == "truncated":
        return json.dumps(document)[:200]
    if damage == "not-json":
        return "[]"
    if damage == "other-schema":
        return json.dumps({**document, "schema": "something.else.v9"})
    if damage == "other-code":
        return json.dumps({**document, "logic": "0" * 64})
    if damage == "malformed-entry":
        return json.dumps({**document, part: {next(iter(document[part])): {}}})
    assert damage == "extra-key"
    return json.dumps({**document, "extra": {}})


def _opened(directory: Path, logic: str) -> rfi.FeedbackIndex:
    return rfi.FeedbackIndex(
        directory,
        patterns=rf._DIRECTORY_READ_PATTERNS,
        read=rf._load_feedback_payload_file,
        logic=logic,
    )


def _rewritten_payload(directory: Path, name: str, payload: Any) -> None:
    """Put ``payload`` in the place of the remembered read of ``name``."""
    document = json.loads((directory / PAYLOADS).read_text())
    document["payloads"][name]["payload"] = payload
    (directory / PAYLOADS).write_text(json.dumps(document))
    _new_process()


# --- the answer is the same, and comes from fewer reads --------------------------------------------


@pytest.mark.parametrize(
    "scope",
    [None, SCOPED, OTHER, {"provider": "zai"}],
    ids=["unscoped", "scoped", "other", "partial"],
)
def test_the_answer_equals_a_plain_read_before_and_after_remembering(tmp_path, scope):
    _history(tmp_path)
    _write(
        tmp_path,
        "eval_runtime_20260425_020202.json",
        _result(0.3, source="heuristic_runtime_feedback"),
    )
    _write(tmp_path, "eval_broken_20260425_030303.json", {"not": "a result"})
    _write(tmp_path, "experiment_memory.json", {"experiments": [1, 2, 3]})
    expected = _plain(tmp_path, scope)
    assert expected is not None

    first = _load(tmp_path, scope)
    second = _load(tmp_path, scope)
    _new_process()
    third = _load(tmp_path, scope)

    assert first == second == third == expected


def test_the_canonical_file_alone_is_the_answer_until_a_result_exists(tmp_path):
    rf.save_runtime_evaluation_feedback(
        RuntimeEvaluationFeedback(completion_threshold=0.66, metadata={"benchmark": "guide"}),
        path=_target(tmp_path),
    )
    assert _load(tmp_path) == _plain(tmp_path)
    assert _load(tmp_path).completion_threshold == pytest.approx(0.66)

    _history(tmp_path, 2)

    assert _load(tmp_path) == _plain(tmp_path)
    assert _load(tmp_path).completion_threshold != pytest.approx(0.66)


def test_a_directory_with_only_unvalidated_results_answers_like_a_plain_read(tmp_path, reads):
    _write(
        tmp_path,
        "eval_runtime_20260425_020202.json",
        _result(0.3, source="heuristic_runtime_feedback"),
    )

    assert _load(tmp_path) is None
    assert _plain(tmp_path) is None

    reads.clear()
    _new_process()
    assert _load(tmp_path) is None
    assert reads == [], "the result was read again although it cannot contribute"


def test_an_empty_directory_answers_nothing_and_is_not_indexed(tmp_path):
    assert _load(tmp_path) is None
    assert _load(tmp_path) == _plain(tmp_path)
    assert _files(tmp_path) == set()


def test_live_topology_feedback_is_part_of_the_answer(tmp_path):
    scope = rf.RuntimeEvaluationFeedbackScope(provider="openai", model="gpt-5", task_type="edit")
    _write(
        tmp_path,
        "eval_guide_20260420_010101.json",
        _result(0.6, saved_at="2026-04-20T00:00:00+00:00"),
    )
    rf.save_session_topology_runtime_feedback(
        RuntimeEvaluationFeedback(
            metadata={
                "topology_feedback_coverage": 1.0,
                "avg_topology_reward": 0.88,
                "avg_topology_confidence": 0.81,
                "topology_actions": {"team_plan": 4},
                "topology_final_actions": {"team_plan": 4},
                "topology_kinds": {"team": 4},
                "topology_final_kinds": {"team": 4},
                "topology_execution_modes": {"team_execution": 4},
                "topology_providers": {"anthropic": 4},
                "topology_formations": {"parallel": 4},
                "task_count": 4,
            }
        ),
        base_path=_target(tmp_path),
        scope=scope,
    )
    expected = _plain(tmp_path, scope)

    first = _load(tmp_path, scope)
    _new_process()

    assert first == _load(tmp_path, scope) == expected
    assert first.metadata["topology_feedback_live_artifact_count"] == 1
    assert sorted(_document(tmp_path, "payloads")) == sorted(_files(tmp_path) - INDEX_FILES)


def test_the_file_a_caller_names_is_part_of_the_question(tmp_path):
    _history(tmp_path, 2)
    named = tmp_path / "named_feedback.json"
    rf.save_runtime_evaluation_feedback(
        RuntimeEvaluationFeedback(enhanced_progress_threshold=0.41), path=named
    )

    through_named = rf.load_runtime_evaluation_feedback(named)
    through_canonical = _load(tmp_path)

    assert through_named.enhanced_progress_threshold == pytest.approx(0.41)
    assert through_canonical == _plain(tmp_path)
    assert through_canonical.enhanced_progress_threshold != pytest.approx(0.41)


def test_a_result_without_a_path_of_its_own_gets_the_absolute_path_of_its_file(
    tmp_path, monkeypatch
):
    _history(tmp_path, 2)
    expected = _plain(tmp_path)
    monkeypatch.chdir(tmp_path)

    first = rf.load_runtime_evaluation_feedback(Path(".") / CANONICAL)
    _new_process()
    second = rf.load_runtime_evaluation_feedback(_target(tmp_path))

    assert first == second == expected
    assert expected.metadata["source_result_path"] == str(
        _target(tmp_path).parent / "eval_guide_20260402_010101.json"
    )


# --- what a load reads -----------------------------------------------------------------------------


def test_the_first_load_reads_every_file_and_the_next_none(tmp_path, reads):
    written = _history(tmp_path)
    expected = _plain(tmp_path)
    reads.clear()

    first = _load(tmp_path)
    assert sorted(reads) == sorted(path.name for path in written)
    assert first == expected

    reads.clear()
    assert _load(tmp_path) == expected
    assert reads == []

    _new_process()
    assert _load(tmp_path) == expected
    assert reads == []


def test_a_new_process_reads_only_what_is_new(tmp_path, reads):
    _history(tmp_path, 4)
    _load(tmp_path)
    added = _write(
        tmp_path,
        "eval_guide_20260501_010101.json",
        _result(0.9, saved_at="2026-05-01T00:00:00+00:00"),
    )
    changed = _write(
        tmp_path,
        "eval_guide_20260402_010101.json",
        _result(0.15, saved_at="2026-04-02T00:00:00+00:00"),
    )
    expected = _plain(tmp_path)
    _new_process()
    reads.clear()

    assert _load(tmp_path) == expected
    assert sorted(reads) == sorted([added.name, changed.name])


def test_a_removed_file_is_read_no_longer(tmp_path, reads):
    written = _history(tmp_path, 3)
    _load(tmp_path)
    removed = written.pop()
    removed.unlink()
    expected = _plain(tmp_path)
    _new_process()
    reads.clear()

    assert _load(tmp_path) == expected
    assert reads == []
    assert removed.name not in _document(tmp_path, "payloads")


def test_removing_every_result_leaves_no_index_behind(tmp_path):
    for path in _history(tmp_path, 3):
        _load(tmp_path)
        path.unlink()
        _new_process()

    assert _load(tmp_path) is None
    assert _files(tmp_path) == set()


def test_a_file_that_is_not_a_result_is_never_read_again(tmp_path, reads):
    _write(tmp_path, "eval_broken_20260425_030303.json", {"not": "a result"})
    _history(tmp_path, 2)
    expected = _plain(tmp_path)
    _load(tmp_path)
    _new_process()
    reads.clear()

    assert _load(tmp_path) == expected
    assert reads == []


def test_files_that_are_not_read_do_not_invalidate_the_answer(tmp_path, aggregations):
    _history(tmp_path, 3)
    _write(tmp_path, "experiment_memory.json", {"experiments": [1]})
    _write(tmp_path, "eval_manifest_2026.jsonl", '{"task": 1}\n')
    expected = _plain(tmp_path)
    aggregations.clear()
    _load(tmp_path)
    assert len(aggregations) == 1

    _write(tmp_path, "experiment_memory.json", {"experiments": [1, 2, 3]})
    _write(tmp_path, "eval_manifest_2026.jsonl", '{"task": 1}\n{"task": 2}\n')
    _new_process()

    assert _load(tmp_path) == expected
    assert aggregations == [None], "an answer was computed again for files no load reads"


def test_a_scope_is_its_own_question(tmp_path, reads, aggregations):
    _history(tmp_path, 3)
    expected = [_plain(tmp_path), _plain(tmp_path, SCOPED)]
    aggregations.clear()

    unscoped = _load(tmp_path)
    scoped = _load(tmp_path, SCOPED)
    assert [unscoped, scoped] == expected
    assert len(aggregations) == 2

    reads.clear()
    aggregations.clear()
    _new_process()
    assert [_load(tmp_path), _load(tmp_path, SCOPED)] == expected
    assert reads == []
    assert aggregations == []


def test_a_process_with_its_answer_kept_opens_only_the_answers_file(tmp_path, reads, monkeypatch):
    _history(tmp_path, 150)
    expected = _plain(tmp_path)
    _load(tmp_path)
    _new_process()
    opened: list[str] = []
    read_text = Path.read_text

    def noting(path: Path, *args, **kwargs):
        opened.append(path.name)
        return read_text(path, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", noting)
    reads.clear()

    assert _load(tmp_path) == expected
    assert opened == [ANSWERS], "the payloads file was read although the answer was kept"
    assert reads == []
    # The payloads file grows with the results; the answers file does not.
    assert (tmp_path / PAYLOADS).stat().st_size > 10 * (tmp_path / ANSWERS).stat().st_size


# --- a change must not be hidden -------------------------------------------------------------------


def test_results_that_just_changed_are_read_again_and_nothing_is_indexed(tmp_path, just_written):
    history = _history(tmp_path, 3)
    _write(tmp_path, "eval_guide_20260501_010101.json", _result(0.9))
    expected = _plain(tmp_path)

    for _ in range(2):
        _new_process()
        assert _load(tmp_path) == expected

    assert _files(tmp_path) == {path.name for path in history} | {
        "eval_guide_20260501_010101.json"
    }, "something was written down about results that are still changing"


def test_results_saved_during_a_run_are_indexed_once_the_run_is_over(
    tmp_path, reads, aggregations, monkeypatch
):
    # What an evaluation run does: build an agent for each task, with a result saved to
    # the folder before each build. While results arrive nothing is written; the older
    # history is still taken from the index. The quiet period is shortened and the clock
    # is this test's, so that results can settle without waiting for the real one.
    quarter = 0.05
    monkeypatch.setattr(rfi, "QUIET_AFTER_SECONDS", 4 * quarter)
    clock = [time.time()]
    monkeypatch.setattr(rfi, "_now", lambda: clock[0])
    history = _history(tmp_path, 3)
    time.sleep(6 * quarter)
    clock[0] = time.time() + 1
    _load(tmp_path)
    written = {name: (tmp_path / name).stat().st_mtime_ns for name in INDEX_FILES}

    saved: list[Path] = []
    for task in range(3):
        time.sleep(6 * quarter)
        saved.append(
            _write(
                tmp_path,
                f"eval_guide_2026060{task + 1}_010101.json",
                _result(0.6, saved_at=f"2026-06-0{task + 1}T00:00:00+00:00"),
            )
        )
        # A quarter of the quiet period after the result was saved: it is fresh, and
        # every earlier result has had more than the quiet period to settle.
        clock[0] = saved[-1].stat().st_ctime + quarter
        expected = _plain(tmp_path)
        _new_process()
        reads.clear()

        assert _load(tmp_path) == expected
        assert sorted(reads) == sorted(
            path.name for path in saved
        ), "the older history was not taken from the index"
        assert {
            name: (tmp_path / name).stat().st_mtime_ns for name in INDEX_FILES
        } == written, "the index was written while results were still arriving"

    # The run is over and its results have settled: one load reads them, and writes.
    clock[0] = time.time() + 60
    expected = _plain(tmp_path)
    _new_process()
    reads.clear()
    assert _load(tmp_path) == expected
    assert sorted(reads) == sorted(path.name for path in saved)
    assert {name: (tmp_path / name).stat().st_mtime_ns for name in INDEX_FILES} != written
    assert sorted(_document(tmp_path, "payloads")) == sorted(path.name for path in history + saved)

    aggregations.clear()
    _new_process()
    reads.clear()
    assert _load(tmp_path) == expected
    assert reads == []
    assert aggregations == [], "the answer was computed again after the run was over"


def test_a_rewrite_of_the_same_size_right_after_a_read_is_seen(
    tmp_path, just_written, reads, monkeypatch
):
    # The kernel stamps a change with a coarse clock, so a rewrite can carry the very
    # stamp an earlier read saw. That is forced here: the listing stays the one taken
    # before the rewrite, so the stamp cannot report the change. The file changed
    # moments ago, so it is read again all the same.
    name = "eval_guide_20260401_010101.json"
    path = _write(tmp_path, name, _result(0.55))
    size = path.stat().st_size
    listing = rfi.list_files(tmp_path, rf._DIRECTORY_READ_PATTERNS, others=(_target(tmp_path),))
    monkeypatch.setattr(rfi, "list_files", lambda *args, **kwargs: listing)

    before = _load(tmp_path).completion_threshold
    _write(tmp_path, name, _result(0.65))
    assert path.stat().st_size == size
    reads.clear()

    assert _load(tmp_path).completion_threshold == pytest.approx(0.65)
    assert sorted(reads) == [name], "the rewrite was not read"
    assert before == pytest.approx(0.55)


def test_once_a_result_has_been_quiet_its_read_is_remembered(tmp_path, reads, monkeypatch):
    clock = [time.time()]
    monkeypatch.setattr(rfi, "_now", lambda: clock[0])
    _history(tmp_path, 3)
    expected = _plain(tmp_path)
    reads.clear()

    _load(tmp_path)
    _new_process()
    reads.clear()
    assert _load(tmp_path) == expected
    assert len(reads) == 3, "results that changed moments ago were not read again"

    clock[0] += 2 * rfi.QUIET_AFTER_SECONDS
    reads.clear()
    assert _load(tmp_path) == expected
    assert len(reads) == 3
    _new_process()
    reads.clear()
    assert _load(tmp_path) == expected
    assert reads == [], "results that had been quiet were read again"


def test_a_result_dated_in_the_future_does_not_switch_the_index_off(tmp_path, reads):
    # Set by hand, or by a copy from a machine whose clock runs ahead. No later write
    # can reproduce such a time, so it is no reason to distrust the stamp.
    ahead = _write(tmp_path, "eval_guide_20260501_010101.json", _result(0.9))
    hour = time.time()
    os.utime(ahead, (hour + DAY, hour + DAY))
    _history(tmp_path, 2)
    expected = _plain(tmp_path)
    reads.clear()

    _load(tmp_path)
    _new_process()
    reads.clear()
    assert _load(tmp_path) == expected
    assert reads == []
    assert ahead.name in _document(tmp_path, "payloads")


def test_a_modification_time_ahead_of_the_clock_is_as_old_as_the_last_inode_change():
    now = 1_800_000_000_000_000_000
    quiet = now - int(10 * rfi.QUIET_AFTER_SECONDS * 1e9)
    settled = now - int(rfi.QUIET_AFTER_SECONDS * 1e9)
    changed_at = rfi.Stamp(10, now + DAY * 10**9, quiet, 1).last_change_ns(now)
    assert changed_at <= settled, "a time set ahead of the clock kept the file fresh"
    stepped_back = rfi.Stamp(10, quiet, now + DAY * 10**9, 1).last_change_ns(now)
    assert stepped_back > now, "a clock stepped back must leave the file fresh"
    # Windows reports the time of creation in place of the last inode change, so a
    # result written a second ago has an old one there. Its modification time alone
    # has to keep it fresh.
    just_written = rfi.Stamp(10, now - 10**9, quiet, 7).last_change_ns(now)
    assert just_written > settled, "a result written a second ago counted as quiet"


def test_a_result_just_written_counts_as_changed_where_the_inode_time_is_the_creation_time(
    tmp_path, monkeypatch
):
    """Windows reports the time of creation where Linux and macOS report the last inode
    change, so there a result written moments ago has an old one."""
    name = "eval_guide_20260401_010101.json"
    _write(tmp_path, name, _result(0.55))
    monkeypatch.setattr(rfi.os, "scandir", _scandir_wrapping(_InodeTimeIsCreationTime))

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(rfi, "_now", time.time)
        assert _load(tmp_path) == _plain(tmp_path)
    assert _files(tmp_path) == {name}, "a result written moments ago was indexed"

    _new_process()
    assert _load(tmp_path) == _plain(tmp_path)
    assert PAYLOADS in _files(tmp_path), "a result quiet for a minute was not indexed"


# --- the index files -------------------------------------------------------------------------------


def test_the_index_sits_beside_the_results_and_is_no_result_itself(tmp_path):
    written = _history(tmp_path, 3)

    _load(tmp_path)

    assert sorted(_document(tmp_path, "payloads")) == sorted(path.name for path in written)
    assert _files(tmp_path) == {*(path.name for path in written), *INDEX_FILES}
    listing = rfi.list_files(tmp_path, rf._DIRECTORY_READ_PATTERNS)
    assert sorted(listing.inside) == sorted(path.name for path in written)


@pytest.mark.parametrize("damage", UNTRUSTED)
def test_an_answers_file_that_cannot_be_trusted_is_answered_again(tmp_path, damage, aggregations):
    _history(tmp_path, 3)
    expected = _plain(tmp_path)
    _load(tmp_path)
    document = json.loads((tmp_path / ANSWERS).read_text())
    (tmp_path / ANSWERS).write_text(_damaged(document, "answers", damage))
    _new_process()
    aggregations.clear()

    assert _load(tmp_path) == expected
    assert len(aggregations) == 1, "an answer was taken from a file that is not trusted"
    document = json.loads((tmp_path / ANSWERS).read_text())
    assert document["schema"] == rfi.SCHEMA
    assert document["logic"] != "0" * 64


@pytest.mark.parametrize("damage", UNTRUSTED)
def test_a_payloads_file_that_cannot_be_trusted_reads_every_result_again(
    tmp_path, damage, reads, aggregations
):
    _history(tmp_path, 3)
    expected = _plain(tmp_path, SCOPED)
    _load(tmp_path)
    document = json.loads((tmp_path / PAYLOADS).read_text())
    (tmp_path / PAYLOADS).write_text(_damaged(document, "payloads", damage))
    _new_process()
    reads.clear()
    aggregations.clear()

    assert _load(tmp_path, SCOPED) == expected
    assert len(reads) == 3, "a remembered result was reused from a file that is not trusted"
    assert json.loads((tmp_path / PAYLOADS).read_text())["schema"] == rfi.SCHEMA


def test_a_stamp_written_as_true_and_false_is_not_a_result(tmp_path, reads):
    _history(tmp_path, 2)
    expected = _plain(tmp_path, SCOPED)
    _load(tmp_path)
    document = json.loads((tmp_path / PAYLOADS).read_text())
    for entry in document["payloads"].values():
        entry["stamp"] = [True] * 4
    (tmp_path / PAYLOADS).write_text(json.dumps(document))
    _new_process()
    reads.clear()

    assert _load(tmp_path, SCOPED) == expected
    assert len(reads) == 2


@pytest.mark.parametrize(
    "in_its_place",
    [
        5,
        "a result",
        ["a", "list"],
        {"metadata": "not a mapping"},
        {"completion_threshold": "0.7", "metadata": {}},
        {"completion_threshold": True, "metadata": {}},
        {"completion_threshold": 0.7},
    ],
)
def test_an_entry_that_is_not_what_reading_a_result_produces_is_read_again(
    tmp_path, reads, in_its_place
):
    name = "eval_guide_20260401_010101.json"
    written = _history(tmp_path, 3)
    expected = _plain(tmp_path, SCOPED)
    _load(tmp_path)
    _rewritten_payload(tmp_path, name, in_its_place)
    reads.clear()

    assert _load(tmp_path, SCOPED) == expected
    assert sorted(reads) == [name], "something that is not a result was used as one"
    assert sorted(_document(tmp_path, "payloads")) == sorted(path.name for path in written)
    _new_process()
    reads.clear()
    assert _load(tmp_path, SCOPED) == expected
    assert reads == []


def test_an_answer_kept_for_another_state_of_the_directory_is_not_used(tmp_path, reads):
    _history(tmp_path, 2)
    _load(tmp_path)
    document = json.loads((tmp_path / ANSWERS).read_text())
    question = next(iter(document["answers"]))
    document["answers"][question]["answer"] = {"feedback": {"completion_threshold": 0.01}}
    document["answers"][question]["state"] = "f" * 64
    (tmp_path / ANSWERS).write_text(json.dumps(document))
    expected = _plain(tmp_path)
    _new_process()
    reads.clear()

    assert _load(tmp_path) == expected
    assert reads == [], "the files did not change, so they were not read again"
    assert _document(tmp_path, "answers")[question]["answer"] != {
        "feedback": {"completion_threshold": 0.01}
    }


@pytest.mark.parametrize(
    "in_its_place",
    [
        {"feedback": {"no": "thresholds"}},
        {"feedback": {"completion_threshold": 0.5}},
        {"feedback": "0.5"},
        {"thresholds": {}},
        "not even a mapping",
    ],
)
def test_anything_but_a_kept_answer_in_its_place_is_answered_again(
    tmp_path, aggregations, in_its_place
):
    _history(tmp_path, 2)
    _load(tmp_path)
    document = json.loads((tmp_path / ANSWERS).read_text())
    document["answers"][next(iter(document["answers"]))]["answer"] = in_its_place
    (tmp_path / ANSWERS).write_text(json.dumps(document))
    expected = _plain(tmp_path)
    _new_process()
    aggregations.clear()

    assert _load(tmp_path) == expected
    assert len(aggregations) == 1, "something that is not an answer was used as one"


def test_changed_code_invalidates_what_was_remembered(tmp_path):
    _history(tmp_path, 3)
    with rfi.feedback_index(
        tmp_path,
        patterns=rf._DIRECTORY_READ_PATTERNS,
        read=rf._load_feedback_payload_file,
        logic="a",
    ) as first:
        for name in first.names(rf.FEEDBACK_RESULT_PATTERN):
            first.payload(name)
        first.remember("question", "answer", {"feedback": None})
    assert _opened(tmp_path, "a").answer_kept("question") == (True, {"feedback": None})

    after = _opened(tmp_path, "b")
    assert after.answer_kept("question") == (False, None)
    for name in after.names(rf.FEEDBACK_RESULT_PATTERN):
        after.payload(name)
    after.flush()

    assert after.read_count == 3, "results remembered by other code were reused"
    assert after.version != _opened(tmp_path, "a").version


def test_the_digest_changes_with_a_note():
    assert rfi.logic_digest(rf, note="one") != rfi.logic_digest(rf, note="two")


def test_the_digest_covers_the_module_each_helper_is_defined_in(monkeypatch):
    """A digest of a package covers its ``__init__`` alone, and the helpers the aggregation
    calls are re-exported through one."""
    before = rf._index_logic()
    for helper in (rf._clamp, rf._coerce_text_list, rf._extract_value):
        module = sys.modules[helper.__module__]
        source = inspect.getsource

        def changed(asked, module=module, source=source):
            text = source(asked)
            return f"{text}\n# a change to the helper" if asked is module else text

        monkeypatch.setattr(rfi.inspect, "getsource", changed)
        monkeypatch.setattr(rf, "_INDEX_LOGIC", None)
        assert rf._index_logic() != before, f"a change to {module.__name__} is not seen"


def test_without_a_digest_of_the_code_nothing_is_kept_in_a_file(tmp_path, monkeypatch):
    _history(tmp_path, 3)
    monkeypatch.setattr(rf, "_INDEX_LOGIC", "")

    first = _load(tmp_path)

    assert first == _plain(tmp_path)
    assert _load(tmp_path) == first, "the process still remembers"
    assert _files(tmp_path) == {path.name for path in tmp_path.glob("eval_*.json")}


def test_a_directory_that_cannot_be_written_still_answers(tmp_path):
    _history(tmp_path, 3)
    expected = _plain(tmp_path)
    _new_process()
    tmp_path.chmod(0o500)
    try:
        try:
            (tmp_path / "probe").write_text("x")
        except OSError:
            pass
        else:
            (tmp_path / "probe").unlink()
            pytest.skip("this process may write to a directory without write permission")

        assert _load(tmp_path) == expected
        assert _files(tmp_path) == {path.name for path in tmp_path.glob("eval_*.json")}
    finally:
        tmp_path.chmod(0o700)


def test_a_failed_write_leaves_nothing_behind_and_the_next_process_reads_again(
    tmp_path, reads, monkeypatch
):
    _history(tmp_path, 3)
    expected = _plain(tmp_path)
    replace = os.replace

    def refusing(source, destination):
        raise PermissionError("read-only file system")

    monkeypatch.setattr(rfi.os, "replace", refusing)
    assert _load(tmp_path) == expected
    assert _files(tmp_path) == {path.name for path in tmp_path.glob("eval_*.json")}

    monkeypatch.setattr(rfi.os, "replace", replace)
    _new_process()
    reads.clear()
    assert _load(tmp_path) == expected
    assert len(reads) == 3


def test_a_file_that_cannot_be_written_for_what_it_holds_is_reported_once(
    tmp_path, caplog, monkeypatch
):
    read = rf._load_feedback_payload_file

    def with_a_number_json_cannot_carry(path):
        payload = read(path)
        if payload is not None:
            payload["metadata"]["a_number"] = float("nan")
        return payload

    monkeypatch.setattr(rf, "_load_feedback_payload_file", with_a_number_json_cannot_carry)
    results = _history(tmp_path, 2)
    expected = _plain(tmp_path)
    attempts: list[Path] = []
    write = rfi._write_document

    def counting(path, document):
        attempts.append(path)
        return write(path, document)

    monkeypatch.setattr(rfi, "_write_document", counting)
    rfi._UNWRITABLE.clear()
    later = "eval_guide_20260501_010101.json"
    with caplog.at_level("WARNING", logger="victor.evaluation.runtime_feedback_index"):
        _load(tmp_path)
        _new_process()
        assert _load(tmp_path) == expected
        # A new result makes the next load compute its answer again, and so try to
        # write the payloads file a second time.
        _write(tmp_path, later, _result(0.8))
        _new_process()
        assert _load(tmp_path) == _plain(tmp_path)

    payloads_writes = [path.name for path in attempts].count(PAYLOADS)
    assert payloads_writes == 2, "the second load did not try to write the payloads file"
    assert _files(tmp_path) == {path.name for path in results} | {
        ANSWERS,
        later,
    }, "the payloads file was written with a number JSON cannot carry"
    reported = [record for record in caplog.records if "could not be written" in record.message]
    assert len(reported) == 1
    assert PAYLOADS in reported[0].message


class _Unlistable:
    """What ``os.scandir`` returns for a directory that may not be listed."""

    def __init__(self, *args, **kwargs) -> None:
        raise PermissionError("no permission to list the directory")


class _StopsHalfWay:
    """What ``os.scandir`` returns when it fails after a few entries, as it does when
    the process has run out of file descriptors. It yields no more than ``limit``."""

    def __init__(self, entries: list[Any], limit: int) -> None:
        self.entries = entries
        self.limit = limit

    def __enter__(self) -> "_StopsHalfWay":
        return self

    def __exit__(self, *exception: Any) -> bool:
        return False

    def __iter__(self):
        for index, entry in enumerate(self.entries):
            if index >= self.limit:
                raise OSError("no file descriptors left")
            yield entry


class _EntryWrapper:
    """A directory entry that answers every question as the real one does, but one."""

    def __init__(self, entry: Any) -> None:
        self._entry = entry

    def __getattr__(self, name: str) -> Any:
        return getattr(self._entry, name)


class _CannotBeExamined(_EntryWrapper):
    """An entry that is there and cannot be examined, as after an I/O error."""

    def is_file(self) -> bool:
        raise OSError(errno.EIO, "Input/output error", self._entry.name)


class _InodeTimeIsCreationTime(_EntryWrapper):
    """An entry as Windows reports it: a file written moments ago has an old change time."""

    created_ns: int = int((time.time() - DAY) * 1e9)

    def stat(self) -> Any:
        status = self._entry.stat()
        return types.SimpleNamespace(
            st_size=status.st_size,
            st_mtime_ns=status.st_mtime_ns,
            st_ctime_ns=self.created_ns,
            st_ino=status.st_ino,
        )


def _scandir_wrapping(wrap):
    """A stand-in for ``os.scandir`` that lists the real entries, each passed to ``wrap``."""
    real = os.scandir

    def scandir(directory="."):
        with real(directory) as entries:
            seen = [wrap(entry) for entry in entries]
        return _StopsHalfWay(seen, len(seen))

    return scandir


def _listing_that(lists: str, named: str = ""):
    """A stand-in for ``os.scandir`` that ends the way ``lists`` says.

    "not at all": the directory may not be listed. "half way": the listing fails
    after two entries. "half way, named file seen": it fails right after the entry
    called ``named``. "half way, named file not seen": right before it.
    """
    real = os.scandir

    def scandir(directory="."):
        if lists == "not at all":
            return _Unlistable()
        with real(directory) as entries:
            seen = list(entries)
        if lists == "half way, named file seen":
            seen.sort(key=lambda entry: entry.name != named)
            return _StopsHalfWay(seen, 1)
        if lists == "half way, named file not seen":
            seen.sort(key=lambda entry: entry.name == named)
            return _StopsHalfWay(seen, len(seen) - 1)
        return _StopsHalfWay(seen, 2)

    return scandir


UNLISTED = ["not at all", "half way", "half way, named file seen", "half way, named file not seen"]


@pytest.mark.parametrize("lists", ["not at all", "half way"])
def test_a_directory_that_cannot_be_listed_in_full_answers_like_an_empty_one_and_keeps_its_index(
    tmp_path, reads, monkeypatch, lists
):
    _history(tmp_path, 3)
    expected = _plain(tmp_path)
    _load(tmp_path)
    indexed = _files(tmp_path)
    scandir = os.scandir

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(rfi.os, "scandir", _listing_that(lists))
        _new_process()
        assert _load(tmp_path) is None, "an answer was given from half a listing"

    assert _files(tmp_path) == indexed, "a directory that could not be listed lost its index"
    assert os.scandir is scandir
    reads.clear()
    assert _load(tmp_path) == expected
    assert reads == [], "the index was not used after the directory could be listed again"


@pytest.mark.parametrize("lists", UNLISTED)
def test_nothing_seen_of_a_listing_that_did_not_finish_is_used(tmp_path, monkeypatch, lists):
    _history(tmp_path, 4)
    _load(tmp_path)

    monkeypatch.setattr(rfi.os, "scandir", _listing_that(lists, CANONICAL))
    listing = rfi.list_files(tmp_path, rf._DIRECTORY_READ_PATTERNS)

    assert listing.listed is False
    assert listing.inside == {}
    index = rfi.FeedbackIndex(
        tmp_path, patterns=rf._DIRECTORY_READ_PATTERNS, read=rf._load_feedback_payload_file
    )
    assert CANONICAL not in index
    assert index.names(rf.FEEDBACK_RESULT_PATTERN) == []
    assert index.payload(CANONICAL) is None


@pytest.mark.parametrize("lists", UNLISTED)
def test_a_directory_that_cannot_be_listed_still_answers_from_the_file_a_caller_named(
    tmp_path, lists
):
    # A load without the index sees no results then, and reads the file a caller
    # named on its own. That file is the refreshed aggregate of those results, so
    # it is the best answer there is while the directory cannot be listed.
    _history(tmp_path, 2)
    _write(tmp_path, CANONICAL, _result(0.9))
    with_results = _plain(tmp_path)
    alone = tmp_path / "alone"
    alone.mkdir()
    _write(alone, CANONICAL, _result(0.9))
    from_alone = _plain(alone)
    assert from_alone is not None
    assert from_alone.completion_threshold == pytest.approx(0.9)
    assert with_results != from_alone, "the results do not move the answer off the file named"

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(rfi.os, "scandir", _listing_that(lists, CANONICAL))
        _new_process()
        assert _load(tmp_path) == from_alone, "the file a caller named was not answered from"

    _new_process()
    assert _load(tmp_path) == with_results, "a load that could not list was remembered"


def _scandir_where_cannot_be_examined(names: set[str]):
    """A stand-in for ``os.scandir`` whose entries named in ``names`` cannot be examined."""

    def wrap(entry: Any) -> Any:
        return _CannotBeExamined(entry) if entry.name in names else entry

    return _scandir_wrapping(wrap)


def test_a_result_that_cannot_be_examined_is_left_out_like_one_that_cannot_be_read(
    tmp_path, reads, monkeypatch
):
    results = _history(tmp_path, 4)
    blind = {results[0].name, results[2].name}
    read = rf._load_feedback_payload_file

    def unreadable(path):
        # What reading a result gives after the I/O error that keeps it from being
        # examined: nothing, as for a file that is not there.
        return None if Path(path).name in blind else read(path)

    monkeypatch.setattr(rf, "_load_feedback_payload_file", unreadable)
    expected = _plain(tmp_path)
    monkeypatch.setattr(rfi.os, "scandir", _scandir_where_cannot_be_examined(blind))

    assert _load(tmp_path) == expected, "a result that could not be examined changed the answer"
    _new_process()
    reads.clear()
    assert _load(tmp_path) == expected
    assert reads == [], "the results that could be examined were read again"


def test_a_directory_whose_results_cannot_all_be_examined_keeps_its_index(
    tmp_path, reads, aggregations
):
    results = _history(tmp_path, 3)
    expected = _load(tmp_path)
    indexed = _files(tmp_path)

    blind = {path.name for path in results}

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(rfi.os, "scandir", _scandir_where_cannot_be_examined(blind))
        _new_process()
        assert _load(tmp_path) is None, "an answer was given without examining a result"

    assert _files(tmp_path) == indexed, "the index was lost while no result could be examined"
    _new_process()
    reads.clear()
    aggregations.clear()
    assert _load(tmp_path) == expected
    assert reads == [] and aggregations == [], "the index was not used once it could be seen"


def test_the_canonical_file_is_left_out_too_when_it_cannot_be_examined(
    tmp_path, reads, aggregations
):
    """A canonical file that can be read but not examined is not answered from: the
    directory may hold results that should come before it. What is remembered of the
    other files still is, so the directory seen in full costs one aggregation."""
    _write(tmp_path, CANONICAL, _result(0.6))
    expected = _load(tmp_path)
    assert expected == _plain(tmp_path)
    indexed = _files(tmp_path)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(rfi.os, "scandir", _scandir_where_cannot_be_examined({CANONICAL}))
        _new_process()
        assert _load(tmp_path) != expected, "the canonical file was read without being examined"

    assert _files(tmp_path) == indexed, "the index was lost while a file could not be examined"
    _new_process()
    reads.clear()
    aggregations.clear()
    assert _load(tmp_path) == expected
    assert aggregations == [None], "the answer was not computed once for the whole directory"
    assert reads == [], "a result was read again although its read was remembered"


# --- what is remembered ---------------------------------------------------------------------------


def test_a_caller_cannot_change_what_is_remembered(tmp_path):
    _history(tmp_path, 3)
    expected = _plain(tmp_path)
    first = _load(tmp_path)

    first.metadata["source"] = "changed"
    first.metadata["added"] = {"by": "the caller"}

    again = _load(tmp_path)
    assert again == expected
    assert again.metadata["source"] != "changed"
    assert "added" not in again.metadata


def test_an_answer_json_would_change_is_remembered_in_the_process_alone(
    tmp_path, aggregations, monkeypatch
):
    _history(tmp_path, 2)
    aggregate = rf._aggregate_feedback_payloads

    def with_a_tuple(payloads, *, scope=None):
        feedback = aggregate(payloads, scope=scope)
        feedback.metadata["order"] = ("a", "b")
        return feedback

    monkeypatch.setattr(rf, "_aggregate_feedback_payloads", with_a_tuple)
    first = _load(tmp_path)
    assert first.metadata["order"] == ("a", "b")

    assert _load(tmp_path) == first
    assert len(aggregations) == 1, "the process does not remember it"
    _new_process()
    assert _load(tmp_path) == first
    assert len(aggregations) == 2, "a file cannot hold it, so it was answered again"
    assert not (tmp_path / ANSWERS).exists()


@pytest.mark.parametrize(
    "metadata",
    [{}, {"saved_at": "not a date"}, {"saved_at": 12345}],
    ids=["no time", "unparseable time", "numeric time"],
)
def test_reading_a_result_always_gives_it_a_time(metadata, tmp_path):
    # The aggregation weighs results by age against the newest one. That follows from
    # the files and the scope alone only because a result never leaves the reader
    # without a time: its own, or that of its file.
    record = _result(0.7)
    record["runtime_evaluation_feedback"]["metadata"] = metadata
    path = _write(tmp_path, "eval_a.json", record)

    payload = rf._load_feedback_payload_file(path)

    assert rf._parse_timestamp(payload["metadata"]["saved_at"]) is not None


def test_refreshing_the_canonical_aggregate_keeps_the_answers_equal(tmp_path):
    _history(tmp_path, 4)
    before = _load(tmp_path, SCOPED)

    rf.refresh_runtime_evaluation_feedback_aggregate(tmp_path)

    expected = _plain(tmp_path, SCOPED)
    _new_process()
    assert _load(tmp_path, SCOPED) == expected == before
    assert (tmp_path / CANONICAL).exists()


def test_answers_are_bounded(tmp_path, monkeypatch):
    _history(tmp_path, 2)
    monkeypatch.setattr(rfi, "ANSWERS_PER_DIRECTORY", 3)
    memory = rfi.Memory(capacity=4)
    monkeypatch.setattr(rfi, "_MEMORY", memory)
    scopes = [
        rf.runtime_evaluation_feedback_scope_from_context({"model": f"m{index}"})
        for index in range(6)
    ]
    expected = [_plain(tmp_path, scope) for scope in scopes]

    assert [_load(tmp_path, scope) for scope in scopes] == expected

    assert len(_document(tmp_path, "answers")) == 3
    assert len(memory._answers) == 4


def test_concurrent_loads_agree_with_a_plain_read(tmp_path):
    _history(tmp_path, 8)
    scopes = [None, SCOPED, OTHER]
    expected = [_plain(tmp_path, scope) for scope in scopes]
    answers: list[tuple[int, Any]] = []
    errors: list[BaseException] = []

    def ask(index: int, count: int) -> None:
        try:
            for _ in range(count):
                answers.append((index, _load(tmp_path, scopes[index])))
        except BaseException as error:  # noqa: BLE001 - reported below
            errors.append(error)

    threads = [threading.Thread(target=ask, args=(index, 6)) for index in range(len(scopes))]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert errors == []
    assert dict(answers) == dict(enumerate(expected))
    assert len(answers) == 18


# --- the pieces ------------------------------------------------------------------------------------


def test_a_digest_of_the_code_differs_per_module_and_is_empty_without_source():
    assert len(rfi.logic_digest(rf)) == 64
    assert rfi.logic_digest(rf) == rfi.logic_digest(rf)
    assert rfi.logic_digest(rf) != rfi.logic_digest(rfi)
    assert rfi.logic_digest(rf, rfi) != rfi.logic_digest(rf)
    assert rfi.logic_digest(types.ModuleType("nowhere")) == ""


def test_listing_names_what_a_load_reads_and_nothing_else(tmp_path):
    _write(tmp_path, "eval_a.json", _result(0.5))
    _write(tmp_path, "runtime_topology_feedback.x.y.json", _result(0.5))
    _write(tmp_path, CANONICAL, _result(0.5))
    _write(tmp_path, "experiment_memory.json", {})
    (tmp_path / "eval_directory.json").mkdir()
    (tmp_path / "eval_broken_link.json").symlink_to(tmp_path / "nowhere.json")
    for name in INDEX_FILES:
        (tmp_path / name).write_text("{}")
    (tmp_path / "elsewhere").mkdir()
    outside = _write(tmp_path / "elsewhere", "named.json", _result(0.5))

    listing = rfi.list_files(
        tmp_path,
        rf._DIRECTORY_READ_PATTERNS,
        others=(outside, tmp_path / "missing.json"),
    )

    assert sorted(listing.inside) == [
        "eval_a.json",
        CANONICAL,
        "runtime_topology_feedback.x.y.json",
    ]
    assert list(listing.others) == [os.path.abspath(outside)]
    assert listing.listed
    assert listing.quiet
    assert listing.digest("code") == listing.digest("code")
    assert listing.digest("code") != listing.digest("other code")
    assert rfi.Listing(listing.inside, listing.others, frozenset(), listed=False).quiet is False


def test_a_listing_names_what_changed_moments_ago(tmp_path, just_written):
    fresh = _write(tmp_path, "eval_fresh.json", _result(0.5))
    older = _write(tmp_path, "eval_older.json", _result(0.5))
    hour_ago = time.time() - 3600
    os.utime(older, (hour_ago, hour_ago))
    # On Linux and macOS an old modification time does not make a file quiet: setting
    # it is a change too, and the time of that change cannot be set back.
    if os.name == "posix":
        assert older.stat().st_ctime > time.time() - 60

    listing = rfi.list_files(tmp_path, rf._DIRECTORY_READ_PATTERNS, others=(fresh,))

    assert listing.fresh == {fresh.name, older.name, os.path.abspath(fresh)}
    assert not listing.quiet


def test_a_listing_changes_with_content_and_with_replacement(tmp_path):
    path = _write(tmp_path, "eval_a.json", _result(0.5))
    before = rfi.list_files(tmp_path, rf._DIRECTORY_READ_PATTERNS)

    _write(tmp_path, path.name, _result(0.9))
    rewritten = rfi.list_files(tmp_path, rf._DIRECTORY_READ_PATTERNS)
    _write(tmp_path, "replacement.json", _result(0.5))
    (tmp_path / "replacement.json").replace(path)
    replaced = rfi.list_files(tmp_path, rf._DIRECTORY_READ_PATTERNS)

    assert before.digest("code") != rewritten.digest("code")
    assert before.digest("code") != replaced.digest("code")


def test_clearing_the_process_memory_forgets_every_answer(tmp_path, reads):
    _history(tmp_path, 2)
    expected = _plain(tmp_path)
    _load(tmp_path)
    reads.clear()

    rfi.clear_remembered_answers()
    assert _load(tmp_path) == expected

    assert reads == [], "the file still answers"
