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

"""The configuration a start reads is really read.

Ten loaders that run while a chat starts read their YAML through
``victor.core.yaml_utils.safe_load``, the C loader PyYAML ships. Every one of
them catches its own mistakes and carries on with built-in defaults, so a
broken load is only a log line: the process then runs with a different catalogue
than the one shipped, and nothing fails.

Each test here makes a loader read the file it ships with and compares the
result with what PyYAML's own pure loader makes of the same text. A loader that
falls back, raises inside its handler, or reads a different file cannot pass.
The tenth, ``victor.config.config_loaders``, is covered in
``test_config_loaders.py``.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Iterator

import pytest
import yaml

import victor
from victor.agent import task_tool_config_loader, unified_task_tracker
from victor.agent.tool_calling import capabilities as tool_calling_capabilities
from victor.config import api_keys, metrics_capabilities, model_capabilities
from victor.core import yaml_utils
from victor.processing.serialization import capabilities as serialization_capabilities
from victor.processing.serialization import tool_config as serialization_tool_config
from victor.providers import openai_compat_model_policy

PACKAGE_DIR = Path(victor.__file__).parent
CONFIG_DIR = PACKAGE_DIR / "config"
FAILED_TO_LOAD = "failed to load"
MODEL_CAPABILITIES = CONFIG_DIR / "model_capabilities.yaml"
TASK_TOOL_CONFIG = CONFIG_DIR / "task_tool_config.yaml"


def _pure(path: Path) -> Any:
    """What PyYAML's pure loader makes of a file: the reference for the C loader."""
    with open(path, encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def _same(left: Any, right: Any) -> bool:
    """Equal values in the same order.

    Key order matters: a catalogue is searched in order, so a loader that
    reordered its entries could change which one wins.
    """
    if isinstance(left, dict) and isinstance(right, dict):
        return list(left) == list(right) and all(_same(left[key], right[key]) for key in left)
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(_same(a, b) for a, b in zip(left, right))
    return type(left) is type(right) and left == right


@pytest.fixture(autouse=True)
def _singletons_reload_afterwards() -> Iterator[None]:
    """Leave the two process-wide loaders empty, so a later test loads them afresh."""
    yield
    for loader in (
        tool_calling_capabilities.ModelCapabilityLoader,
        unified_task_tracker.UnifiedTaskConfigLoader,
    ):
        loader._instance = None
        loader._config = None


@pytest.fixture(autouse=True)
def _read_through_the_facade(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Fail a test whose loader went back to the pure loader: that gives the same
    data several times slower, so nothing else would notice."""
    used: list[Any] = []
    load = yaml.load

    def recording(stream: Any, Loader: Any) -> Any:  # noqa: N803 - PyYAML's own name
        used.append(Loader)
        return load(stream, Loader)

    monkeypatch.setattr(yaml, "load", recording)
    yield
    assert yaml_utils._SafeLoader in used, "nothing was read through victor.core.yaml_utils"


def test_the_c_loader_agrees_with_the_pure_loader_on_every_shipped_file() -> None:
    """Differential parity of the C loader on the corpus it is used for."""
    if yaml_utils._SafeLoader is yaml.SafeLoader:
        pytest.skip("this PyYAML has no C loader; the facade is the pure loader")
    files = sorted(PACKAGE_DIR.rglob("*.yaml"))
    assert len(files) >= 15
    for path in files:
        text = path.read_text(encoding="utf-8")
        assert _same(yaml_utils.safe_load(text), yaml.safe_load(text)), f"{path} loads differently"


def test_model_capabilities_read_the_shipped_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setattr(model_capabilities, "_tool_capable_patterns_cache", None)
    expected: dict[str, list[str]] = {}
    model_capabilities._extract_tool_capable_patterns(_pure(MODEL_CAPABILITIES), expected)
    with caplog.at_level(logging.WARNING, logger="victor.config.model_capabilities"):
        # A profiles.yaml that does not exist: only the shipped file is in play.
        loaded = model_capabilities._load_tool_capable_patterns_from_yaml(
            tmp_path / "profiles.yaml"
        )
    assert FAILED_TO_LOAD not in caplog.text.lower()
    assert expected, "the shipped file names no tool-capable model"
    assert loaded == expected


def test_metrics_capabilities_read_the_shipped_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    path = CONFIG_DIR / "provider_metrics.yaml"
    monkeypatch.setattr(metrics_capabilities, "_config_cache", None)
    # A config directory without profiles.yaml: only the shipped file is in play.
    monkeypatch.setattr(
        "victor.config.settings.Settings.get_config_dir", classmethod(lambda cls: tmp_path)
    )
    with caplog.at_level(logging.WARNING, logger="victor.config.metrics_capabilities"):
        loaded = metrics_capabilities._load_config()
    assert FAILED_TO_LOAD not in caplog.text.lower()
    assert loaded, "provider_metrics.yaml was not loaded"
    assert _same(loaded, _pure(path))


def test_api_key_registry_is_read(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """The provider-to-variable map is built from the registry while the module is imported."""
    path = api_keys._get_registry_path()
    reference = _pure(path)
    assert reference.get("providers"), "the registry names no provider"

    monkeypatch.setattr(api_keys, "_REGISTRY_CACHE", None)
    with caplog.at_level(logging.WARNING, logger="victor.config.api_keys"):
        loaded = api_keys._load_registry()
    assert FAILED_TO_LOAD not in caplog.text.lower()
    assert _same(loaded, reference)

    # What the import itself made of it: one wrong name here is a provider whose
    # key is looked up under the wrong variable.
    for name, entry in reference["providers"].items():
        if not (isinstance(entry, dict) and entry.get("env_var")):
            continue
        assert api_keys.PROVIDER_ENV_VARS[name] == entry["env_var"], name
        for alias in entry.get("aliases", []):
            assert api_keys.PROVIDER_ENV_VARS[alias] == entry["env_var"], alias


def test_tool_serialization_config_is_read(caplog: pytest.LogCaptureFixture) -> None:
    reference = _pure(MODEL_CAPABILITIES)["tool_serialization"]
    registry = serialization_tool_config.ToolSerializationRegistry()
    with caplog.at_level(logging.WARNING, logger="victor.processing.serialization.tool_config"):
        registry._load_config()
    assert FAILED_TO_LOAD not in caplog.text.lower()
    assert reference, "model_capabilities.yaml has no tool_serialization section"
    assert _same(registry._config, reference)
    assert registry._category_map, "no tool was put in a category"


def test_serialization_capabilities_are_read(caplog: pytest.LogCaptureFixture) -> None:
    reference = _pure(MODEL_CAPABILITIES)
    registry = serialization_capabilities.CapabilityRegistry()
    with caplog.at_level(logging.WARNING, logger="victor.processing.serialization.capabilities"):
        registry._load_config()
    assert FAILED_TO_LOAD not in caplog.text.lower()
    assert _same(registry._config, reference)


def test_tool_calling_capabilities_are_read(caplog: pytest.LogCaptureFixture) -> None:
    reference = _pure(MODEL_CAPABILITIES)
    assert reference["models"], "model_capabilities.yaml describes no model"
    loader = tool_calling_capabilities.ModelCapabilityLoader()
    with caplog.at_level(logging.WARNING, logger="victor.agent.tool_calling.capabilities"):
        loader.reload()
    assert FAILED_TO_LOAD not in caplog.text.lower()
    assert _same(loader._config, reference)


def test_task_tool_config_is_read(caplog: pytest.LogCaptureFixture) -> None:
    expected = task_tool_config_loader._normalize_task_tool_config(_pure(TASK_TOOL_CONFIG))
    loader = task_tool_config_loader.TaskToolConfigLoader()
    with caplog.at_level(logging.WARNING, logger="victor.agent.task_tool_config_loader"):
        loaded = loader.load_config()
    assert FAILED_TO_LOAD not in caplog.text.lower()
    assert expected["task_types"], "task_tool_config.yaml describes no task type"
    assert _same(loaded, expected)


def test_unified_task_config_is_read(caplog: pytest.LogCaptureFixture) -> None:
    loader = unified_task_tracker.UnifiedTaskConfigLoader()
    expected = loader._normalize_task_types(_pure(TASK_TOOL_CONFIG).get("task_types", {}))
    with caplog.at_level(logging.WARNING, logger="victor.agent.unified_task_tracker"):
        loader.reload()
    assert FAILED_TO_LOAD not in caplog.text.lower()
    assert expected, "task_tool_config.yaml describes no task type"
    assert _same(loader._config["task_types"], expected)


def test_openai_compat_policy_is_read() -> None:
    reference = _pure(openai_compat_model_policy._CONFIG_PATH)
    specs = openai_compat_model_policy._load_specs()
    assert reference["providers"], "the policy file names no provider"
    assert {name.lower() for name in reference["providers"]} <= set(specs)
