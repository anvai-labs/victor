"""Direct regression coverage for task write grants."""

from pathlib import Path

import pytest

from victor.tools.write_path_policy import WritePathPolicy


@pytest.mark.parametrize("path", ["main.py", "docs/notes.md", ".victor/sandbox/report.txt"])
def test_intersection_never_adds_permissions(path, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    target = Path(path)
    policies = [
        WritePathPolicy.read_only(),
        WritePathPolicy.analysis_safe(),
        WritePathPolicy.full_access(),
    ]
    for parent in policies:
        for child in policies:
            assert parent.intersect(child).allows(target) == (
                parent.allows(target) and child.allows(target)
            )


def test_temporary_checkout_is_not_scratch(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    policy = WritePathPolicy.analysis_safe()
    assert not policy.allows(tmp_path / "main.py")
    assert policy.allows(tmp_path / ".victor/sandbox/report.txt")
