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

"""Dedicated tests for the read-before-overwrite guard.

The suite-wide conftest disables this guard by default (it is a *model*-safety
feature, default ON in production). These tests re-enable it per test via
``monkeypatch.delenv`` and exercise the ON path against ``write()`` (now a facade
over ``edit(create)``) and ``edit()`` directly.
"""

import os
import tempfile
import time

import pytest

from victor.tools.file_editor_tool import edit
from victor.tools.filesystem import (
    ReadStateTracker,
    _editor_available,
    enforce_read_before_write,
    get_read_state,
    read,
    write,
)

# edit() requires the optional victor-coding extra; the "changed files" CI job
# installs only .[dev], so skip the direct-edit() tests there. write() tests are
# NOT skipped — write() has a direct-write fallback that covers that environment.
requires_editor = pytest.mark.skipif(
    not _editor_available(), reason="Enhanced editor (victor-coding) not available"
)


@pytest.fixture(autouse=True)
def _enable_gate_and_reset_read_state(monkeypatch):
    """Enable the guard (prod default ON) and start each test with an empty read-set."""
    monkeypatch.delenv("VICTOR_ENFORCE_READ_BEFORE_WRITE", raising=False)
    monkeypatch.setenv("VICTOR_DISABLE_WORKSPACE_GUARD", "1")
    get_read_state().clear()
    yield
    get_read_state().clear()


def _write_file(path: str, content: str = "original\n") -> None:
    with open(path, "w", encoding="utf-8") as f:
        f.write(content)


# ---------------------------------------------------------------------------
# ReadStateTracker unit tests (no tool machinery)
# ---------------------------------------------------------------------------


def test_read_state_tracker_records_and_checks():
    tracker = ReadStateTracker()
    with tempfile.NamedTemporaryFile(mode="w", suffix=".txt", delete=False) as f:
        f.write("hi")
        path = f.name
    try:
        assert tracker.is_current(path) is False  # never read
        tracker.record(path)
        assert tracker.is_current(path) is True
        tracker.clear()
        assert tracker.is_current(path) is False
    finally:
        os.unlink(path)


def test_read_state_tracker_mtime_change_invalidates():
    tracker = ReadStateTracker()
    with tempfile.NamedTemporaryFile(mode="w", suffix=".txt", delete=False) as f:
        f.write("v1")
        path = f.name
    try:
        tracker.record(path)
        assert tracker.is_current(path) is True
        # Externally change mtime (simulates a concurrent edit after our read).
        os.utime(path, ns=(10**18, 10**18))
        assert tracker.is_current(path) is False
    finally:
        os.unlink(path)


def test_read_state_tracker_missing_file_is_noop():
    tracker = ReadStateTracker()
    tracker.record("/does/not/exist/xyz.txt")  # must not raise
    assert tracker.is_current("/does/not/exist/xyz.txt") is False


def test_enforce_read_before_write_direct():
    with tempfile.NamedTemporaryFile(mode="w", suffix=".txt", delete=False) as f:
        f.write("x")
        path = f.name
    try:
        from pathlib import Path

        fp = Path(path)
        # Unread existing file -> blocked
        with pytest.raises(PermissionError):
            enforce_read_before_write(fp)
        # force=True opts out
        enforce_read_before_write(fp, force=True)
        # Non-existent file -> allowed (creating new)
        enforce_read_before_write(fp.parent / "brand_new_does_not_exist.txt")
    finally:
        os.unlink(path)


# ---------------------------------------------------------------------------
# write() facade + gate integration
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_write_blocks_overwrite_of_unread_existing_file():
    with tempfile.NamedTemporaryFile(mode="w", suffix=".txt", delete=False) as f:
        f.write("original\n")
        path = f.name
    try:
        result = await write(path, "clobbered\n")
        # Blocked by the gate (returns the structured failure, not a string).
        assert isinstance(result, dict)
        assert result.get("success") is False
        assert "Refusing" in result.get("error", "") or "not read" in result.get("error", "")
        # File is unchanged.
        assert open(path).read() == "original\n"
    finally:
        os.unlink(path)


@pytest.mark.asyncio
async def test_write_allows_overwrite_after_read():
    with tempfile.NamedTemporaryFile(mode="w", suffix=".txt", delete=False) as f:
        f.write("original\n")
        path = f.name
    try:
        await read(path=path)  # registers the read
        result = await write(path, "new content\n")
        assert isinstance(result, str)
        assert "Successfully" in result
        assert "modified" in result
        assert open(path).read() == "new content\n"
    finally:
        os.unlink(path)


@pytest.mark.asyncio
async def test_write_force_overrides_gate():
    with tempfile.NamedTemporaryFile(mode="w", suffix=".txt", delete=False) as f:
        f.write("original\n")
        path = f.name
    try:
        result = await write(path, "forced\n", force=True)
        assert isinstance(result, str)
        assert "Successfully" in result
        assert open(path).read() == "forced\n"
    finally:
        os.unlink(path)


@pytest.mark.asyncio
async def test_write_new_file_allowed_without_read():
    # A brand-new file never needs a prior read.
    path = os.path.join(tempfile.mkdtemp(), "brand_new_file.txt")
    try:
        result = await write(path, "created\n")
        assert isinstance(result, str)
        assert "Successfully" in result
        assert "created" in result
        assert open(path).read() == "created\n"
    finally:
        if os.path.exists(path):
            os.unlink(path)


@pytest.mark.asyncio
async def test_env_disable_lets_unread_overwrite_through(monkeypatch):
    monkeypatch.setenv("VICTOR_ENFORCE_READ_BEFORE_WRITE", "0")
    with tempfile.NamedTemporaryFile(mode="w", suffix=".txt", delete=False) as f:
        f.write("original\n")
        path = f.name
    try:
        result = await write(path, "overwritten\n")
        assert isinstance(result, str)
        assert "Successfully" in result
    finally:
        os.unlink(path)


@pytest.mark.asyncio
async def test_mtime_change_after_read_re_blocks_write():
    with tempfile.NamedTemporaryFile(mode="w", suffix=".txt", delete=False) as f:
        f.write("v1\n")
        path = f.name
    try:
        await read(path=path)  # read recorded with current mtime
        os.utime(path, ns=(10**18, 10**18))  # file changed on disk after our read
        result = await write(path, "v2\n")
        assert isinstance(result, dict)
        assert result.get("success") is False
    finally:
        os.unlink(path)


# ---------------------------------------------------------------------------
# edit() pre-pass gate integration
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
@requires_editor
async def test_edit_create_blocks_unread_overwrite():
    with tempfile.NamedTemporaryFile(mode="w", suffix=".txt", delete=False) as f:
        f.write("original\n")
        path = f.name
    try:
        result = await edit(ops=[{"type": "create", "path": path, "content": "x\n"}])
        assert result.get("success") is False
        assert result.get("operations_applied") == 0
        assert open(path).read() == "original\n"
    finally:
        os.unlink(path)


@pytest.mark.asyncio
@requires_editor
async def test_edit_modify_blocks_unread():
    with tempfile.NamedTemporaryFile(mode="w", suffix=".txt", delete=False) as f:
        f.write("original\n")
        path = f.name
    try:
        result = await edit(ops=[{"type": "modify", "path": path, "new_content": "x\n"}])
        assert result.get("success") is False
        assert open(path).read() == "original\n"
    finally:
        os.unlink(path)


@pytest.mark.asyncio
@requires_editor
async def test_edit_modify_after_read_succeeds():
    with tempfile.NamedTemporaryFile(mode="w", suffix=".txt", delete=False) as f:
        f.write("original\n")
        path = f.name
    try:
        await read(path=path)
        result = await edit(ops=[{"type": "modify", "path": path, "new_content": "edited\n"}])
        assert result.get("success") is True
        assert open(path).read() == "edited\n"
    finally:
        os.unlink(path)


@pytest.mark.asyncio
@requires_editor
async def test_edit_modify_force_overrides_gate():
    with tempfile.NamedTemporaryFile(mode="w", suffix=".txt", delete=False) as f:
        f.write("original\n")
        path = f.name
    try:
        result = await edit(
            ops=[{"type": "modify", "path": path, "new_content": "forced\n", "force": True}]
        )
        assert result.get("success") is True
        assert open(path).read() == "forced\n"
    finally:
        os.unlink(path)


@pytest.mark.asyncio
@requires_editor
async def test_edit_replace_still_protected_by_exact_match():
    # replace is already byte-exact-protected; with the gate ON and unread it
    # must still fail (the old_str won't be resolved from an un-read working copy
    # in the pre-pass). Read first to isolate the byte-match path.
    with tempfile.NamedTemporaryFile(mode="w", suffix=".txt", delete=False) as f:
        f.write("alpha\nbeta\n")
        path = f.name
    try:
        await read(path=path)
        result = await edit(
            ops=[{"type": "replace", "path": path, "old_str": "alpha", "new_str": "ALPHA"}]
        )
        assert result.get("success") is True
        assert "ALPHA" in open(path).read()
    finally:
        os.unlink(path)


# ---------------------------------------------------------------------------
# A file the agent wrote this session is content it has seen
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_write_can_revise_a_file_it_just_created():
    """Creating a file and then rewriting it must not be refused as unread.

    A small model that is refused repeats the same call until its retry budget
    runs out; a live demo run failed exactly this way.
    """
    path = os.path.join(tempfile.mkdtemp(), "notes.txt")
    first = await write(path, "first note\n")
    second = await write(path, "first note\nsecond note\n")
    assert isinstance(first, str) and "created" in first
    assert isinstance(second, str) and "Successfully" in second
    assert open(path).read() == "first note\nsecond note\n"


@pytest.mark.asyncio
async def test_own_write_does_not_cover_a_later_external_change():
    """Recording a write keeps the guard's other promise: a change made on disk
    afterwards still requires a fresh read."""
    path = os.path.join(tempfile.mkdtemp(), "notes.txt")
    await write(path, "mine\n")
    time.sleep(0.01)
    with open(path, "w") as external:
        external.write("changed elsewhere\n")
    st = os.stat(path)
    os.utime(path, ns=(st.st_atime_ns, st.st_mtime_ns + 1_000_000))
    result = await write(path, "clobber\n")
    assert isinstance(result, dict) and result.get("success") is False
    assert open(path).read() == "changed elsewhere\n"


@pytest.mark.asyncio
@requires_editor
async def test_edit_can_revise_a_file_it_just_created():
    path = os.path.join(tempfile.mkdtemp(), "new.txt")
    first = await edit(ops=[{"type": "create", "path": path, "content": "v1\n"}])
    # ``create`` refuses an existing file by design; a rewrite of one is ``modify``,
    # which is also what ``write()`` delegates to for an existing file.
    second = await edit(ops=[{"type": "modify", "path": path, "new_content": "v2\n"}])
    assert first.get("success") is True
    assert second.get("success") is True
    assert open(path).read() == "v2\n"


@pytest.mark.asyncio
@requires_editor
async def test_edit_can_modify_the_same_file_twice_in_a_row():
    with tempfile.NamedTemporaryFile(mode="w", suffix=".txt", delete=False) as f:
        f.write("original\n")
        path = f.name
    try:
        await read(path=path)
        first = await edit(ops=[{"type": "modify", "path": path, "new_content": "once\n"}])
        second = await edit(ops=[{"type": "modify", "path": path, "new_content": "twice\n"}])
        assert first.get("success") is True
        assert second.get("success") is True
        assert open(path).read() == "twice\n"
    finally:
        os.unlink(path)


# ---------------------------------------------------------------------------
# Recording must mean the agent saw what it would overwrite
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_forced_blind_overwrite_does_not_count_as_read():
    """``force`` bypasses the gate; it does not satisfy it. The agent has still
    not seen the file it overwrote blind."""
    with tempfile.NamedTemporaryFile(mode="w", suffix=".txt", delete=False) as f:
        f.write("original\n")
        path = f.name
    try:
        blind = await write(path, "blind\n", force=True)
        assert isinstance(blind, str) and "Successfully" in blind
        again = await write(path, "again\n")
        assert isinstance(again, dict) and again.get("success") is False
        assert open(path).read() == "blind\n"
    finally:
        os.unlink(path)


@pytest.mark.asyncio
@requires_editor
async def test_edit_records_only_the_files_it_committed():
    """One failed op rolls its whole file back; that file stays unseen."""
    d = tempfile.mkdtemp()
    a, b = os.path.join(d, "a.txt"), os.path.join(d, "b.txt")
    with open(a, "w") as f:
        f.write("alpha\n")
    with open(b, "w") as f:
        f.write("beta\n")
    await read(path=a)
    result = await edit(
        ops=[
            {"type": "modify", "path": a, "new_content": "ALPHA\n"},
            {"type": "replace", "path": b, "old_str": "not present", "new_str": "x"},
        ]
    )
    assert result.get("failed"), result
    assert open(a).read() == "ALPHA\n"
    assert open(b).read() == "beta\n"
    unseen = await write(b, "clobber\n")
    assert isinstance(unseen, dict) and unseen.get("success") is False
    seen = await write(a, "again\n")
    assert isinstance(seen, str) and "Successfully" in seen


@pytest.mark.asyncio
@requires_editor
async def test_preview_records_nothing():
    """A preview queues and shows an edit without writing it."""
    with tempfile.NamedTemporaryFile(mode="w", suffix=".txt", delete=False) as f:
        f.write("original\n")
        path = f.name
    try:
        result = await edit(
            ops=[{"type": "modify", "path": path, "new_content": "x\n", "force": True}],
            preview=True,
            commit=False,
        )
        assert result.get("operations_applied") == 0
        assert open(path).read() == "original\n"
        again = await write(path, "clobber\n")
        assert isinstance(again, dict) and again.get("success") is False
    finally:
        os.unlink(path)


@pytest.mark.asyncio
@requires_editor
async def test_edit_forced_blind_overwrite_does_not_count_as_read():
    with tempfile.NamedTemporaryFile(mode="w", suffix=".txt", delete=False) as f:
        f.write("original\n")
        path = f.name
    try:
        blind = await edit(
            ops=[{"type": "modify", "path": path, "new_content": "blind\n", "force": True}]
        )
        assert blind.get("success") is True
        again = await write(path, "again\n")
        assert isinstance(again, dict) and again.get("success") is False
    finally:
        os.unlink(path)


@pytest.mark.asyncio
@requires_editor
async def test_refused_edit_records_nothing():
    with tempfile.NamedTemporaryFile(mode="w", suffix=".txt", delete=False) as f:
        f.write("original\n")
        path = f.name
    try:
        refused = await edit(ops=[{"type": "modify", "path": path, "new_content": "x\n"}])
        assert refused.get("success") is False
        again = await write(path, "clobber\n")
        assert isinstance(again, dict) and again.get("success") is False
        assert open(path).read() == "original\n"
    finally:
        os.unlink(path)


@pytest.mark.asyncio
async def test_append_passes_through_the_same_gate():
    """Appending shows the model none of the existing content, so it is gated
    like any other overwrite and a forced append stays unseen."""
    with tempfile.NamedTemporaryFile(mode="w", suffix=".txt", delete=False) as f:
        f.write("original\n")
        path = f.name
    try:
        refused = await write(path, "more\n", mode="append")
        assert isinstance(refused, dict) and refused.get("success") is False
        blind = await write(path, "more\n", mode="append", force=True)
        assert isinstance(blind, str) and "Successfully" in blind
        again = await write(path, "clobber\n")
        assert isinstance(again, dict) and again.get("success") is False
    finally:
        os.unlink(path)
