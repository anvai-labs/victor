# Copyright 2025 Vijaykumar Singh <vijay@anvaiops.com>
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

"""Pure aggregation of a team formation's member results.

Extracted from ``UnifiedTeamCoordinator._execute_formation`` (co-design backlog
item 30): the per-formation success/output rules and the paused-run status,
as functions with no coordinator state.
"""

from __future__ import annotations

from typing import Any, Dict, List, Mapping, Optional, Tuple

from victor.teams.types import MemberResult, TeamFormation, TeamResult

__all__ = [
    "aggregate_member_results",
    "apply_pause_status",
    "team_control_metadata",
    "team_result_from_mapping",
    "team_stopped",
]


def aggregate_member_results(
    active_formation: TeamFormation,
    member_results_list: List[MemberResult],
    effective_context: Mapping[str, Any],
) -> Tuple[bool, str, int, Optional[str]]:
    """Return ``(success, final_output, total_tool_calls, error)`` for a formation run.

    A failed outcome always carries an ``error``. Failure reasons are never returned as
    ``final_output``; formations whose failure has no completed product (conversations,
    ensembles) return an empty output.
    """
    # Build final output
    if not member_results_list:
        success = False
    elif active_formation == TeamFormation.PARALLEL:
        # PARALLEL members are independent by contract (redundancy,
        # diverse perspectives): the team succeeds when at least one
        # member delivered. Failed members stay visible in
        # member_results instead of failing the whole team.
        success = any(r.success for r in member_results_list)
    else:
        success = all(r.success for r in member_results_list)
    final_outputs = [r.output for r in member_results_list if r.success]
    total_tool_calls = sum(r.tool_calls_used for r in member_results_list)

    # Determine final output based on formation
    # For pipeline, use only the last stage's output
    # For other formations, join all outputs
    if active_formation == TeamFormation.PIPELINE and final_outputs:
        final_output = final_outputs[-1]  # Last stage's output only
    else:
        final_output = "\n\n".join(final_outputs)

    if active_formation == TeamFormation.PARALLEL:
        failed = [result for result in member_results_list if not result.success]
        if failed:
            summary = "Member failures:\n" + "\n".join(
                f"- {result.member_id}: {result.error or 'execution failed'}" for result in failed
            )
            final_output = f"{final_output}\n\n{summary}" if final_output else summary
    if active_formation == TeamFormation.CONSENSUS and member_results_list:
        metadata = member_results_list[0].metadata
        success = success and bool(
            metadata.get("consensus_achieved") or "consensus_decision" in metadata
        )
        if "consensus_decision" in metadata:
            final_output = metadata["consensus_decision"]

    reason: Optional[str] = None
    if member_results_list and "ensemble_success" in member_results_list[0].metadata:
        metadata = member_results_list[0].metadata
        success = bool(metadata["ensemble_success"]) and all(r.success for r in member_results_list)
        final_output = metadata["ensemble_decision"] if success else ""
        reason = None if success else str(metadata.get("ensemble_error") or "Ensemble failed")

    if member_results_list and "conversation_success" in member_results_list[0].metadata:
        metadata = member_results_list[0].metadata
        success = bool(metadata["conversation_success"]) and all(
            r.success for r in member_results_list
        )
        final_output = metadata["conversation_output"] if success else ""
        termination = metadata.get("conversation_termination")
        if success:
            reason = None
        elif termination == "max_turns":
            reason = "Conversation ended at max_turns without completion"
        elif termination in ("error", "capture_error"):
            # Only these terminations store the failure reason in conversation_output;
            # otherwise it is turn content and the failed member explains the outcome.
            reason = str(metadata.get("conversation_output") or "Conversation failed")

    if (
        active_formation == TeamFormation.REFLECTION
        and effective_context.get("capture_member_usage", False)
        and member_results_list
        and "reflection_success" in member_results_list[0].metadata
    ):
        metadata = member_results_list[0].metadata
        success = bool(metadata["reflection_success"]) and all(
            r.success for r in member_results_list
        )
        final_output = metadata["reflection_output"]

    error = None if success else (reason or _failure_reason(active_formation, member_results_list))
    return success, final_output, total_tool_calls, error


def _failure_reason(formation: TeamFormation, results: List[MemberResult]) -> str:
    """Explain a failed outcome from the members that did not deliver."""
    if not results:
        return "Team produced no member results"
    failed = [f"{r.member_id}: {r.error or 'execution failed'}" for r in results if not r.success]
    if failed:
        return failed[0] if formation != TeamFormation.PARALLEL else "; ".join(failed)
    if formation == TeamFormation.CONSENSUS:
        return "Consensus was not achieved"
    return "Team did not complete"


def team_result_from_mapping(result: Mapping[str, Any], *, formation: TeamFormation) -> TeamResult:
    """Normalize coordinator and delegate results without discarding lifecycle evidence."""
    members: Dict[str, MemberResult] = {}
    for key, value in result.get("member_results", {}).items():
        member_id = str(key)
        if isinstance(value, MemberResult):
            members[member_id] = value
        elif isinstance(value, Mapping):
            members[member_id] = MemberResult.from_dict(
                {
                    **value,
                    "member_id": str(value.get("member_id") or member_id),
                    "success": value.get("success") is True,
                }
            )
        else:
            raise TypeError("Expected member result or mapping")
    control = team_control_metadata(result)
    return TeamResult(
        success=result.get("success") is True and not team_stopped(control),
        final_output=str(result.get("final_output", "")),
        member_results=members,
        formation=TeamFormation.parse(result.get("formation", formation)),
        total_tool_calls=int(result.get("total_tool_calls", 0)),
        total_duration=float(result.get("total_duration", 0.0)),
        communication_log=list(result.get("communication_log", [])),
        shared_context=dict(result.get("shared_context", {})),
        consensus_achieved=result.get("consensus_achieved"),
        consensus_rounds=result.get("consensus_rounds"),
        error=result.get("error"),
        **control,
    )


def team_stopped(metadata: Mapping[str, Any]) -> bool:
    """Explicit non-completion takes precedence over partial worker output."""
    return metadata.get("status") not in (None, "completed", "success")


def _pause_fields(pending: List[Mapping[str, Any]], *, concurrent: bool) -> Dict[str, Any]:
    """Keep a parallel wave distinct even if just one member paused."""
    if concurrent:
        return {
            "status": "awaiting_approval",
            "awaiting_approvals": pending,
            "paused_member_ids": [request.get("member_id") for request in pending],
        }
    return {
        "status": "awaiting_approval",
        "paused_member_id": pending[0].get("member_id"),
        "approval_request": pending[0].get("approval_request"),
    }


def team_control_metadata(result: Mapping[str, Any]) -> Dict[str, Any]:
    """Project coordinator lifecycle fields, including non-durable member pauses.

    The durable aggregate is authoritative: paused members need not be in
    member_results. Without a pause hook, only member metadata may be available.
    """
    pause_keys = ("approval_request", "paused_member_id", "awaiting_approvals", "paused_member_ids")
    metadata = {
        key: result[key]
        for key in ("status", "thread_id", *pause_keys)
        if result.get(key) is not None
    }
    if metadata.get("status") not in (None, "completed", "success", "awaiting_approval"):
        return metadata
    if any(key in metadata for key in pause_keys):
        metadata["status"] = "awaiting_approval"
        return metadata

    pending: List[Mapping[str, Any]] = []
    for member_id, member in result.get("member_results", {}).items():
        details = (
            member.get("metadata")
            if isinstance(member, Mapping)
            else getattr(member, "metadata", None)
        )
        if details and details.get("awaiting_approval"):
            pending.append(
                {"member_id": member_id, "approval_request": details.get("approval_request")}
            )
    if pending:
        metadata.update(_pause_fields(pending, concurrent=len(pending) > 1))
    return metadata


def apply_pause_status(
    result_dict: Dict[str, Any],
    shared_state: Mapping[str, Any],
    thread_id: Optional[Any],
) -> None:
    """Mark ``result_dict`` as a durable paused aggregate when members await approval."""
    # ADR-023 pillar 2b: the formation stopped at a member awaiting approval —
    # surface a durable paused aggregate. The run is resumable on the same thread_id
    # (with an ``approval_decision`` in context) via the persisted pause checkpoint.
    awaiting = shared_state.get("__awaiting_approval__")
    awaiting_many = shared_state.get("__awaiting_approvals__")
    if not awaiting and not awaiting_many:
        return
    pending = [awaiting] if awaiting else list(awaiting_many or [])
    result_dict.update(_pause_fields(pending, concurrent=not awaiting))
    result_dict["success"] = False
    if thread_id:
        result_dict["thread_id"] = str(thread_id)
