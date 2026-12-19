"""Operational permissions and task write restrictions must both hold."""

import asyncio

import pytest

from victor.core.mode_controller import AgentMode, AgentModeController
from victor.tools.filesystem import enforce_sandbox_path
from victor.tools.write_path_policy import (
    WritePathPolicy,
    get_active_write_policy,
    set_active_write_policy,
)


@pytest.mark.parametrize("mode", list(AgentMode))
def test_task_grant_cannot_expand_mode(mode, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        "victor.core.mode_controller.get_mode_controller", lambda: AgentModeController(mode)
    )
    set_active_write_policy(WritePathPolicy.full_access())
    note = tmp_path / ".victor/sandbox/note.md"
    enforce_sandbox_path(note)
    if mode is AgentMode.BUILD:
        enforce_sandbox_path(tmp_path / "main.py")
    else:
        with pytest.raises(PermissionError):
            enforce_sandbox_path(tmp_path / "main.py")
    set_active_write_policy(WritePathPolicy.read_only())
    with pytest.raises(PermissionError):
        enforce_sandbox_path(note)


def test_analysis_task_can_write_sandbox_but_not_project_under_temp(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    mode = AgentModeController(AgentMode.REVIEW)
    monkeypatch.setattr("victor.core.mode_controller.get_mode_controller", lambda: mode)
    policy = WritePathPolicy.analysis_safe()
    set_active_write_policy(policy)
    assert not policy.allows(tmp_path / "main.py")
    enforce_sandbox_path(tmp_path / ".victor/sandbox/note.md")
    assert (tmp_path / ".victor/sandbox").is_dir()
    with pytest.raises(PermissionError):
        enforce_sandbox_path(tmp_path / "docs/report.md")
    mode.switch_mode(AgentMode.BUILD)
    enforce_sandbox_path(tmp_path / "docs/report.md")
    with pytest.raises(PermissionError):
        enforce_sandbox_path(tmp_path / "docs/unsafe.py")


def test_sandbox_root_cannot_redirect_to_project(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        "victor.core.mode_controller.get_mode_controller",
        lambda: AgentModeController(AgentMode.DELEGATE),
    )
    (tmp_path / ".victor").mkdir(exist_ok=True)
    (tmp_path / ".victor/sandbox").symlink_to(tmp_path, target_is_directory=True)
    with pytest.raises(PermissionError):
        enforce_sandbox_path(tmp_path / "main.py")


async def test_concurrent_task_policies_do_not_overwrite_each_other():
    readonly = WritePathPolicy.read_only()
    set_active_write_policy(readonly)

    async def worker():
        assert get_active_write_policy() is readonly
        assert await asyncio.to_thread(get_active_write_policy) is readonly
        set_active_write_policy(WritePathPolicy.full_access())
        assert get_active_write_policy() != readonly

    await asyncio.create_task(worker())
    assert get_active_write_policy() is readonly
