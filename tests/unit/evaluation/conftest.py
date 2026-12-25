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

"""Keep the evaluation tests out of the developer's own profile.

``secure_paths`` finds the Victor directory through the passwd database, not
``$HOME``, so the home sandbox in ``tests/unit/conftest.py`` does not cover it.
The harness saves its results there, and a chat start calibrates itself from the
results it finds: a test's result would change how the developer's agents behave.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from victor.config import secure_paths
from victor.evaluation.field_data import FIELD_DATA_ENV


@pytest.fixture(autouse=True)
def victor_dir(tmp_path_factory: pytest.TempPathFactory, monkeypatch: pytest.MonkeyPatch) -> Path:
    """The Victor directory evaluation code sees during a test."""
    directory = tmp_path_factory.mktemp("victor-dir")
    monkeypatch.setattr(secure_paths, "get_victor_dir", lambda: directory)
    return directory


@pytest.fixture(autouse=True)
def switches_from_settings_only(monkeypatch: pytest.MonkeyPatch) -> None:
    """The env overrides win over settings by design; these tests are about the settings.

    A developer shell that exports either switch would otherwise decide whether the
    recorder is active. Set to on, it turns "a disabled recorder writes nothing" red;
    set to off, it empties the store and makes the privacy grep-pin pass while
    verifying nothing. A test that is about the override sets it itself.
    """
    monkeypatch.delenv(FIELD_DATA_ENV, raising=False)
    monkeypatch.delenv("VICTOR_PER_TURN_AUDITOR", raising=False)
