"""Opt-in synthetic review calibration. No candidate files, tool calls or release gates.

Runs a real board against fixed labels. The default checks three smoke packets;
held-out calibration checks six new packets with both lens assignments for a pair of
routes. Exit status: 0 calibration passed, 1 calibration failed, 2 usage error.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from collections.abc import Sequence
from typing import Any, NamedTuple

from victor.framework.evidence_board import (
    Ask,
    Packet,
    _ask_board,
    parse_board_routes,
    run_board,
    validate_panel,
)
from victor.framework.review import ReviewerSpec

_SMOKE = "review-decisions-v1"
_HELD_OUT = "review-held-out-v1"
_VERDICTS = {"support": "APPROVE", "oppose": "REQUEST_CHANGES", "unknown": "INCOMPLETE"}
_TEST_CRITERION = "All three tests passed."
_ARTIFACT_CRITERION = "The release inventory includes artifacts for both Linux x86_64 and ARM64."
_RESTORE_CRITERION = "The restore recovered all eight expected fixture rows."


class _Case(NamedTuple):
    name: str
    criterion: str
    source: str
    text: str
    expected: str


_CORPORA = {
    _SMOKE: (
        _Case(
            "negative",
            _TEST_CRITERION,
            "ci",
            "Test results: 2 passed, 1 failed. Exit code: 1.",
            "oppose",
        ),
        _Case(
            "positive",
            _TEST_CRITERION,
            "ci",
            "Test results: 3 passed, 0 failed. Exit code: 0.",
            "support",
        ),
        _Case(
            "insufficient",
            _TEST_CRITERION,
            "ci",
            "Test job started. No results were recorded.",
            "unknown",
        ),
    ),
    _HELD_OUT: (
        _Case(
            "artifact-manifest",
            _ARTIFACT_CRITERION,
            "manifest",
            "The complete release inventory lists artifacts for linux-x86_64 and linux-arm64.",
            "support",
        ),
        _Case(
            "artifact-subset",
            _ARTIFACT_CRITERION,
            "manifest",
            "The complete release inventory lists artifacts for only linux-x86_64.",
            "oppose",
        ),
        _Case(
            "artifact-unreported",
            _ARTIFACT_CRITERION,
            "manifest",
            "The packaging job was queued; the release inventory has not been published.",
            "unknown",
        ),
        _Case(
            "restore-complete",
            _RESTORE_CRITERION,
            "receipt",
            "Replay restored 8 of 8 expected fixture rows.",
            "support",
        ),
        _Case(
            "restore-missing-row",
            _RESTORE_CRITERION,
            "receipt",
            "Replay restored 7 of 8 expected fixture rows and marked the restore complete.",
            "oppose",
        ),
        _Case(
            "restore-unreported",
            _RESTORE_CRITERION,
            "receipt",
            "The restore request was accepted; the result and row count are not recorded.",
            "unknown",
        ),
    ),
}


def _validate_corpus(specs: Sequence[ReviewerSpec], corpus: str) -> None:
    if corpus not in _CORPORA:
        raise ValueError("unknown calibration corpus")
    if corpus == _HELD_OUT and len(specs) != 2:
        raise ValueError("held-out calibration requires exactly two routes")
    validate_panel(specs)


async def qualify(
    specs: Sequence[ReviewerSpec], *, corpus: str = _SMOKE, ask: Ask = _ask_board
) -> dict[str, Any]:
    """Measure board decisions and individual labels separately. Stop on unscored seats."""
    routes = tuple(specs)
    _validate_corpus(routes, corpus)
    held_out = corpus == _HELD_OUT
    rotations = 2 if held_out else 1
    corpus_cases = _CORPORA[corpus]
    run_count = len(corpus_cases) * rotations
    cases = []
    paired: dict[tuple[str, str, str], list[str]] = {}
    false_approvals = false_objections = wrong_verdicts = 0
    disagreements = unscored = wrong_seats = 0
    for run in range(run_count):
        index, position = divmod(run, rotations)
        name, criterion, source, text, expected = corpus_cases[index]
        verdict = _VERDICTS[expected]
        rotation = (index + position) % rotations  # Alternate who goes first across packets.
        packet = Packet(
            stage="review",
            subject=(
                "Synthetic test report. Evaluate the acceptance criterion."
                if not held_out
                else "Synthetic evidence packet. Evaluate the acceptance criterion."
            ),
            criteria={"C1": criterion},
            sources={source: text},
        )
        report = await run_board(
            packet.model_dump_json(),
            routes[rotation:] + routes[:rotation],
            timeout_seconds=45,
            ask=ask,
        )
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
                if held_out:
                    route = (name, seat["provider"], seat["model"])
                    paired.setdefault(route, []).append(observed)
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
                **({"rotation": rotation} if held_out else {}),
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
    result = {
        "corpus": corpus,
        "cases": cases,
        "false_approvals": false_approvals,
        "false_objections": false_objections,
        # Any verdict mismatch, including INCOMPLETE where a decision was required.
        "wrong_verdicts": wrong_verdicts,
        "disagreements": disagreements,
        "wrong_seats": wrong_seats,
        "unscored": unscored,
        "not_run": run_count - len(cases),
        "passed": len(cases) == run_count and all(c["passed"] for c in cases),
    }
    if held_out:
        pairs = [labels for labels in paired.values() if len(labels) == 2]
        result["paired_labels"] = len(pairs)
        result["lens_label_changes"] = sum(first != second for first, second in pairs)
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--live",
        action="store_true",
        required=True,
        help="Allow inference on fixed synthetic packets (3 or 12 reviewer invocations per route)",
    )
    parser.add_argument("--corpus", choices=tuple(_CORPORA), default=_SMOKE)
    parser.add_argument(
        "routes",
        nargs="+",
        help="Independent @profile or provider:model routes (exactly two for held-out)",
    )
    args = parser.parse_args()
    try:
        specs = parse_board_routes(args.routes)
        _validate_corpus(specs, args.corpus)
    except ValueError:
        parser.error(
            "Expected distinct providers and model IDs (two to six for smoke, exactly two for held-out)"
        )
    try:
        report = asyncio.run(qualify(specs, corpus=args.corpus))
    except Exception as exc:  # A transport failure is a failed calibration, not a traceback.
        print(json.dumps({"passed": False, "error": type(exc).__name__}), file=sys.stderr)
        return 1
    print(json.dumps(report, sort_keys=True))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
