"""The data files a vertical reads at run time must be declared in its wheel."""

from fnmatch import fnmatchcase
from pathlib import Path
import tomllib

import pytest

_ROOT = Path(__file__).resolve().parents[3] / "verticals"


@pytest.mark.parametrize("vertical", ["coding", "dataanalysis", "devops", "rag", "research"])
def test_vertical_declares_workflow_yaml_as_package_data(vertical):
    root = _ROOT / f"victor-{vertical}"
    package = f"victor_{vertical}.workflows"
    workflows = sorted((root / f"victor_{vertical}" / "workflows").glob("*.yaml"))
    assert workflows, f"{package} must ship its built-in workflow definitions"
    config = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))
    patterns = config["tool"]["setuptools"].get("package-data", {}).get(package, [])
    missing = [
        path.name for path in workflows if not any(fnmatchcase(path.name, p) for p in patterns)
    ]
    assert not missing, f"{package} wheel omits {missing}"


@pytest.mark.parametrize("vertical", ["coding", "dataanalysis", "devops", "rag", "research"])
def test_vertical_declares_its_tool_dependencies_as_package_data(vertical):
    """Without the file, an installed vertical silently has no tool dependencies."""
    root = _ROOT / f"victor-{vertical}"
    assert (root / f"victor_{vertical}" / "tool_dependencies.yaml").is_file()
    config = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))
    package_data = config["tool"]["setuptools"].get("package-data", {})
    assert "tool_dependencies.yaml" in package_data.get(f"victor_{vertical}", [])
