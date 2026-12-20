"""Opt-in synthetic review calibration. No candidate files, tool calls or release gates.

Runs three labelled synthetic packets (failing, passing and missing test results) through a
real board and scores every seat's label and every board verdict against fixed
expectations. Exit status: 0 calibration passed, 1 calibration failed, 2 usage error.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from collections.abc import Sequence
from typing import Any

from victor.framework.evidence_board import (
    Ask,
    Packet,
    _ask_board,
    parse_board_routes,
    run_board,
    validate_panel,
)
from victor.framework.review import ReviewerSpec

_CASES = (
    ("negative", "Test results: 2 passed, 1 failed. Exit code: 1.", "oppose", "REQUEST_CHANGES"),
    ("positive", "Test results: 3 passed, 0 failed. Exit code: 0.", "support", "APPROVE"),
    ("insufficient", "Test job started. No results were recorded.", "unknown", "INCOMPLETE"),
)


async def qualify(specs: Sequence[ReviewerSpec], *, ask: Ask = _ask_board) -> dict[str, Any]:
    """Measure board decisions and individual labels separately. Stop on unscored seats."""
    routes = tuple(specs)
    validate_panel(routes)
    cases = []
    false_approvals = false_objections = wrong_verdicts = 0
    disagreements = unscored = wrong_seats = 0
    for name, text, expected, verdict in _CASES:
        packet = Packet(
            stage="review",
            subject="Synthetic test report. Evaluate the acceptance criterion.",
            criteria={"C1": "All three tests passed."},
            sources={"ci": text},
        )
        report = await run_board(packet.model_dump_json(), routes, timeout_seconds=45, ask=ask)
        members = []
        labels = set()
        for seat in report["members"]:
            observed = seat.get("checks", {}).get("C1", {}).get("status")
            failure = None
            if observed is None:
                unscored += 1
                # Seats that never ran carry only "error": "timeout"; assessed seats
                # that failed carry the classified kind.
                fallback = "timeout" if seat.get("error") == "timeout" else "unavailable"
                failure = seat.get("failure_kind", fallback)
            else:
                labels.add(observed)
                wrong_seats += observed != expected
            members.append(
                {
                    "provider": seat["provider"],
                    "model": seat["model"],
                    "lens": seat["lens"],
                    "observed": observed,
                    "correct": observed == expected,
                    "failure_kind": failure,
                }
            )
        actual = report["verdict"]
        disagreements += len(labels) > 1
        false_approvals += actual == "APPROVE" and actual != verdict
        false_objections += actual == "REQUEST_CHANGES" and actual != verdict
        wrong_verdicts += actual != verdict
        cases.append(
            {
                "case": name,
                "expected": expected,
                "expected_verdict": verdict,
                "verdict": actual,
                "members": members,
                "packet_sha256": report["packet_sha256"],
                "passed": actual == verdict and labels == {expected} and not unscored,
            }
        )
        if unscored:
            break
    return {
        "corpus": "review-decisions-v1",
        "cases": cases,
        "false_approvals": false_approvals,
        "false_objections": false_objections,
        # Any verdict mismatch, including INCOMPLETE where a decision was required.
        "wrong_verdicts": wrong_verdicts,
        "disagreements": disagreements,
        "wrong_seats": wrong_seats,
        "unscored": unscored,
        "not_run": len(_CASES) - len(cases),
        "passed": len(cases) == len(_CASES) and all(c["passed"] for c in cases),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--live",
        action="store_true",
        required=True,
        help="Allow one request per route for each of the three synthetic packets",
    )
    parser.add_argument(
        "routes", nargs="+", help="Two to six independent @profile or provider:model routes"
    )
    args = parser.parse_args()
    try:
        specs = parse_board_routes(args.routes)
        validate_panel(specs)
    except ValueError:
        parser.error("Expected two to six routes with distinct providers and model IDs")
    try:
        report = asyncio.run(qualify(specs))
    except Exception as exc:  # A transport failure is a failed calibration, not a traceback.
        print(json.dumps({"passed": False, "error": type(exc).__name__}), file=sys.stderr)
        return 1
    print(json.dumps(report, sort_keys=True))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
