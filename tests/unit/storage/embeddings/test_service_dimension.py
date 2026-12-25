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

"""The width of an embedding model can be asked for without loading the model."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from victor.storage.embeddings.service import DEFAULT_EMBEDDING_MODEL, EmbeddingService

REPO_ROOT = Path(__file__).resolve().parents[4]


def test_the_width_is_unknown_until_the_model_is_loaded():
    service = EmbeddingService(model_name=DEFAULT_EMBEDDING_MODEL)

    assert service.known_dimension is None
    assert service.is_loaded is False


def test_the_known_width_is_the_loaded_models(monkeypatch: pytest.MonkeyPatch) -> None:
    service = EmbeddingService(model_name=DEFAULT_EMBEDDING_MODEL)
    monkeypatch.setattr(service, "_model", object())
    monkeypatch.setattr(service, "_dimension", 1024)

    assert service.is_loaded is True
    assert service.known_dimension == 1024
    assert service.dimension == 1024


def test_asking_for_the_known_width_loads_nothing(monkeypatch: pytest.MonkeyPatch) -> None:
    """``dimension`` loads the model to learn its width. ``known_dimension`` must
    not: it is what a chat start asks for."""
    service = EmbeddingService(model_name=DEFAULT_EMBEDDING_MODEL)
    loads: list[int] = []
    monkeypatch.setattr(service, "_ensure_model_loaded", lambda: loads.append(1))

    assert service.known_dimension is None
    assert loads == []
    assert service.dimension == 384
    assert loads == [1]


def test_importing_the_service_loads_no_model():
    """In a fresh process, importing the service loads neither torch nor transformers.
    They are left to the first text that is embedded."""
    code = (
        "import json, sys\n"
        "import victor.storage.embeddings.service\n"
        "heavy = {'torch', 'transformers', 'sentence_transformers'}\n"
        "print('LOADED:' + json.dumps(sorted({m.split('.')[0] for m in sys.modules} & heavy)))\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        timeout=180,
    )

    assert result.returncode == 0, f"importing the service failed:\n{result.stderr}"
    loaded = next(
        line[len("LOADED:") :] for line in result.stdout.splitlines() if line.startswith("LOADED:")
    )
    assert json.loads(loaded) == []
