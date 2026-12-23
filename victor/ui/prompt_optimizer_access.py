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

"""Why an explicit request could not get the prompt optimizer.

Shared by the two on-demand entry points, the ``/prompt-optimize`` slash command
and ``victor benchmark evolve``, so they give the same answer for the same
coordinator.
"""

from __future__ import annotations

from typing import Any


def missing_prompt_optimizer_reason(coordinator: Any) -> str:
    """Say why the coordinator lent no prompt optimizer to an explicit request.

    Args:
        coordinator: The RL coordinator the request was made of

    Returns:
        The allowlist that excludes the learner, or a pointer to the log
    """
    active = getattr(coordinator, "get_active_learner_names", None)
    allowlist = active() if callable(active) else None
    if allowlist is not None and "prompt_optimizer" not in allowlist:
        return (
            f"'prompt_optimizer' is outside the active_learners allowlist "
            f"({', '.join(sorted(allowlist)) or 'empty'})."
        )
    return "the RL coordinator could not create it; see the log for the reason."
