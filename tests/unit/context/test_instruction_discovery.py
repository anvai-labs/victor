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

"""How an instruction file's scope is decided."""

from pathlib import Path

from victor.context.instruction_discovery import _classify_scope, _find_git_root


def test_the_nearest_git_root_wins(tmp_path: Path):
    outer = tmp_path / "outer"
    (outer / ".git").mkdir(parents=True)
    (outer / ".git" / "HEAD").touch()
    inner = outer / "inner"
    inner.mkdir()
    (inner / ".git").mkdir()
    (inner / ".git" / "HEAD").touch()
    leaf = inner / "pkg"
    leaf.mkdir()

    assert _find_git_root(leaf) == inner.resolve()
    sibling = outer / "sibling"
    sibling.mkdir()
    assert _find_git_root(sibling) == outer.resolve()


def test_an_empty_git_directory_is_not_a_root(tmp_path: Path):
    """Git opens no repository in a ``.git`` directory without a ``HEAD``."""
    outer = tmp_path / "outer"
    (outer / ".git").mkdir(parents=True)
    (outer / ".git" / "HEAD").touch()
    inner = outer / "inner"
    inner.mkdir()
    (inner / ".git").mkdir()
    (inner / "pkg").mkdir()

    assert _find_git_root(inner / "pkg") == outer.resolve()


def test_a_git_file_is_a_root(tmp_path: Path):
    """A worktree or a submodule keeps a ``.git`` file that points at its git directory."""
    work = tmp_path / "work"
    (work / "pkg").mkdir(parents=True)
    (work / ".git").write_text("gitdir: ../main/.git/worktrees/work\n")

    assert _find_git_root(work / "pkg") == work.resolve()


def test_a_file_between_the_workspace_and_the_git_root_is_project_scope(tmp_path: Path):
    (tmp_path / ".git").mkdir()
    (tmp_path / ".git" / "HEAD").touch()
    workspace = tmp_path / "pkg" / "src"
    workspace.mkdir(parents=True)

    assert _classify_scope(workspace, workspace, tmp_path) == "workspace"
    assert _classify_scope(workspace.parent, workspace, tmp_path) == "project"
    assert _classify_scope(tmp_path, workspace, tmp_path) == "project"


def test_a_file_outside_the_git_root_is_user_scope(tmp_path: Path):
    workspace = tmp_path / "pkg"
    workspace.mkdir()
    elsewhere = tmp_path.parent / "elsewhere"

    assert _classify_scope(workspace.parent, workspace, None) == "user"
    assert _classify_scope(elsewhere, workspace, workspace.parent) == "user"
