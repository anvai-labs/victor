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

"""The OpenAI SDK is loaded by the first client that needs it, not by importing a provider.

``victor.providers.sandhi_transport`` builds on ``OpenAIProvider`` and is imported while
the first agent of a process is built. With a module-level import the SDK, about a quarter
of a second, was paid on the way to every first prompt, whatever provider it went to.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

REPO_ROOT = Path(__file__).resolve().parents[3]

# Imported before it is known which provider an agent uses: the provider module itself,
# the transport that builds on it, the registry and the agent factory.
AGENT_IMPORT_PATH = (
    "import victor.providers.openai_provider\n"
    "import victor.providers.registry\n"
    "import victor.providers.sandhi_transport\n"
    "import victor.agent.orchestrator_factory\n"
)

CODE = f"""
import json, sys
{AGENT_IMPORT_PATH}
print("LOADED:" + json.dumps(sorted(name for name in sys.modules if name == "openai" or name.startswith("openai."))))
"""


def test_importing_the_provider_modules_does_not_load_the_openai_sdk():
    result = subprocess.run(
        [sys.executable, "-c", CODE],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        timeout=180,
    )

    assert result.returncode == 0, f"importing the providers failed:\n{result.stderr}"
    loaded = json.loads(
        next(
            line[len("LOADED:") :]
            for line in result.stdout.splitlines()
            if line.startswith("LOADED:")
        )
    )
    assert loaded == [], (
        "importing the provider modules loaded the OpenAI SDK "
        f"({loaded[:3]}). Keep `from openai import ...` inside the code that builds an "
        "OpenAI client; see victor/providers/openai_provider.py."
    )


def test_building_an_openai_client_still_gets_the_sdk_client():
    from victor.providers.openai_provider import OpenAIProvider

    with patch("openai.AsyncOpenAI") as sdk_client:
        provider = OpenAIProvider(api_key="sk-test-not-a-real-key")

    assert provider.client is sdk_client.return_value
    _, kwargs = sdk_client.call_args
    assert kwargs["api_key"] == "sk-test-not-a-real-key"
