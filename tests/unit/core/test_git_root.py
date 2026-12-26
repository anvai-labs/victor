# Copyright 2026 Vijaykumar Singh <vijay@anvaiops.com>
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

"""The repository-boundary rule shared by project-root, database and instruction discovery."""

from __future__ import annotations

from pathlib import Path

import pytest

from victor.core.git_root import is_git_repository_root


def _dir(tmp_path: Path, name: str, *entries: str) -> Path:
    directory = tmp_path / name
    directory.mkdir()
    for entry in entries:
        path = directory / entry
        path.parent.mkdir(parents=True, exist_ok=True)
        if entry.endswith("/"):
            path.mkdir()
        else:
            path.touch()
    return directory


@pytest.mark.parametrize(
    ("entries", "expected"),
    [
        pytest.param((".git/HEAD",), True, id="git-dir-with-HEAD"),
        pytest.param((".git/HEAD", ".git/config", ".git/objects/x"), True, id="full-git-dir"),
        pytest.param((".git/config",), False, id="git-dir-without-HEAD"),
        pytest.param((".git/",), False, id="empty-git-dir"),
        pytest.param((".git/HEAD/",), False, id="HEAD-is-a-directory"),
        pytest.param((), False, id="no-git"),
        pytest.param(("HEAD",), False, id="HEAD-outside-git"),
    ],
)
def test_which_git_markers_count(tmp_path: Path, entries: tuple[str, ...], expected: bool):
    assert is_git_repository_root(_dir(tmp_path, "case", *entries)) is expected


def test_a_git_file_counts(tmp_path: Path):
    """A worktree or a submodule keeps a ``.git`` file that points at its git directory."""
    work = tmp_path / "work"
    work.mkdir()
    (work / ".git").write_text("gitdir: ../main/.git/worktrees/work\n")

    assert is_git_repository_root(work) is True


def test_a_dangling_git_symlink_does_not_count(tmp_path: Path):
    """A link to a git directory that is gone is not a repository."""
    stale = tmp_path / "stale"
    stale.mkdir()
    (stale / ".git").symlink_to(tmp_path / "gone")

    assert is_git_repository_root(stale) is False
