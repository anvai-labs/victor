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

"""A live renderer started by one test must not outlive it.

Keep the registering test the only test in this module: the sentinel below
observes the state at the end of the module, so the claim holds only while the
test that registers is also the last one to run.
"""

from __future__ import annotations

import pytest


@pytest.fixture(scope="module", autouse=True)
def no_live_console_outlives_its_test():
    """Checked once the last test of this module has had its per-test cleanup.

    Module scope is torn down after the function-scoped fixtures of the last test, so
    this observes the state the next test on this worker would be born into.
    """
    yield
    from victor.runtime.live_console import live_display_active

    assert not live_display_active(), (
        "a live console registered by a test outlived it: every later test on this worker "
        "would have its console output suppressed"
    )


def test_a_live_console_registered_by_a_test_is_gone_once_the_test_is_over():
    """``LiveDisplayRenderer.start()`` registers process-wide; tests rarely call ``cleanup()``."""
    from victor.runtime.live_console import live_display_active, register_live_console

    register_live_console(object())
    assert live_display_active()
