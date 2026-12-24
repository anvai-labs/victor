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

"""The shipped configuration is really what the config loaders hand out.

``_load_yaml_cached`` catches its own mistakes and answers None, and every
accessor built on it then falls back to hard-coded defaults without a word. So
each test here reads a shipped file for real and compares what an accessor
returns with what PyYAML's own pure loader makes of the same file.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Iterator

import pytest
import yaml

from victor.config import config_loaders
from victor.core import yaml_utils

FAILED_TO_LOAD = "failed to load"


def _pure(path: Path) -> Any:
    """What PyYAML's pure loader makes of a file: the reference for the C loader."""
    with open(path, encoding="utf-8") as handle:
        return yaml.safe_load(handle)


@pytest.fixture(autouse=True)
def _nothing_cached_before_or_after() -> Iterator[None]:
    config_loaders.invalidate_config_cache()
    yield
    config_loaders.invalidate_config_cache()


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


@pytest.mark.parametrize(
    ("cache_key", "attribute"),
    [
        ("provider_limits", "PROVIDER_LIMITS_FILE"),
        ("stage_keywords", "STAGE_KEYWORDS_FILE"),
        ("logging_config", "LOGGING_CONFIG_FILE"),
    ],
)
def test_a_shipped_file_is_read_as_the_pure_loader_reads_it(
    cache_key: str, attribute: str, caplog: pytest.LogCaptureFixture
) -> None:
    path = getattr(config_loaders, attribute)
    with caplog.at_level(logging.WARNING, logger="victor.config.config_loaders"):
        data = config_loaders._load_yaml_cached(path, cache_key)
    assert FAILED_TO_LOAD not in caplog.text.lower()
    assert data, f"{path.name} was not loaded"
    assert data == _pure(path)
    assert list(data) == list(_pure(path)), "the sections came back in another order"


def test_provider_limits_come_from_the_shipped_file() -> None:
    reference = _pure(config_loaders.PROVIDER_LIMITS_FILE)
    limits = config_loaders.get_all_provider_limits()
    assert set(limits) == set(reference["providers"])
    for name, entry in reference["providers"].items():
        assert limits[name].context_window == entry["context_window"], name
        assert limits[name].rate_limit_rpm == entry.get("rate_limit_rpm", 60), name


def test_a_models_own_limit_is_applied_over_its_providers() -> None:
    reference = _pure(config_loaders.PROVIDER_LIMITS_FILE)
    pattern, override = next(
        (pattern, entry["context_window"])
        for pattern, entry in reference["models"].items()
        if entry.get("context_window", 128000) != 128000
    )
    # The first pattern in the file that sets a context window of its own, and a
    # model name that matches it.
    model = pattern.rstrip("*")

    assert config_loaders.get_provider_limits("openai", model).context_window == override
    assert config_loaders.get_provider_limits("openai").context_window == (
        reference["providers"]["openai"]["context_window"]
    )


def test_stage_keywords_come_from_the_shipped_file() -> None:
    reference = _pure(config_loaders.STAGE_KEYWORDS_FILE)
    stages = config_loaders.get_stage_keywords()
    assert set(stages) == set(reference["stages"])
    for name, entry in reference["stages"].items():
        assert stages[name].keywords == entry["keywords"], name
        assert stages[name].weight == entry["weight"], name
