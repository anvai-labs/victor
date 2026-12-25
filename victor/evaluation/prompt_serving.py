# Copyright 2026 Vijaykumar Singh <vijay@anvaiops.com>
# SPDX-License-Identifier: Apache-2.0

"""Whether an evaluation arm sent the prompt it is named after.

An arm's configuration says which candidate was meant to be served. The record
each task keeps of its own requests says which one was. These checks read only
the record, so a comparison cannot count an arm that never ran its prompt.
"""

from __future__ import annotations

from typing import Any, Optional

#: Share of an arm's attempted tasks that may lack proof of the prompt they ran on.
MAX_UNPROVEN_TASK_SHARE = 0.25


def served_bound_prompt(task: Any, config: Any) -> bool:
    """Whether this task's own requests carried the candidate its arm is named after."""
    report = (getattr(task, "metadata", None) or {}).get("prompt_binding")
    return (
        isinstance(report, dict)
        and report.get("status") == "served"
        and report.get("prompt_candidate_hash") == getattr(config, "prompt_candidate_hash", None)
        and report.get("section_name") == getattr(config, "prompt_section_name", None)
    )


def different_tasks_problem(baseline: Any, result: Any) -> Optional[str]:
    """Say how two arms' task lists differ, or None when both ran the same tasks.

    Dropping the tasks only one arm ran would leave a comparison on whichever
    tasks happened to be shared, so the arms are not compared at all.
    """
    ran, other = (
        {task.task_id for task in getattr(arm, "task_results", None) or []}
        for arm in (baseline, result)
    )
    if ran == other:
        return None
    only = sorted(ran ^ other)
    return (
        f"the arms ran different tasks: {len(only)} ran in one arm only "
        f"({', '.join(only[:3])}{', ...' if len(only) > 3 else ''})"
    )


def prompt_serving_problem(result: Any, config: Any = None) -> Optional[str]:
    """Say why an arm is not evidence about the candidate it names, or None if it is.

    Only what the requests showed counts. An arm recorded before requests were
    observed has nothing to show, and is reported as such rather than trusted.

    Args:
        result: The evaluation result of one arm
        config: The arm's own configuration, when it is known apart from the result.
            It names the candidate the arm will be credited to.

    Returns:
        A reason, or None for an unbound run or an arm that served its candidate
    """
    config = config or getattr(result, "config", None)
    if not getattr(config, "prompt_candidate_hash", None):
        return None
    from victor.evaluation.harness import was_throttled

    attempted = [t for t in getattr(result, "task_results", []) or [] if not was_throttled(t)]
    if not attempted:
        return None  # throttled or empty, which is reported as such
    for task in attempted:
        report = (getattr(task, "metadata", None) or {}).get("prompt_binding")
        if isinstance(report, dict) and report.get("status") not in {"served", "no request"}:
            return f"bound, not served on {task.task_id}: {report.get('reason') or 'no reason'}"
    unproven = sum(1 for task in attempted if not served_bound_prompt(task, config))
    if unproven == len(attempted) or unproven / len(attempted) > MAX_UNPROVEN_TASK_SHARE:
        return (
            f"bound, not served: {unproven} of {len(attempted)} tasks have no request "
            "that shows the bound prompt"
        )
    return None
