"""Run the demo templates.

python -m examples.demos list
python -m examples.demos run                       # every demo, scripted (no key, no model)
python -m examples.demos run team-pipeline single-review-seeded-defects --live --runs 3

Exit code: 0 when every run passed, 1 when a run failed, 3 when no run failed but the provider,
a time limit or the harness left at least one run without a verdict.
"""

from __future__ import annotations

import argparse
import asyncio
from datetime import datetime, timezone
import functools
import json
from pathlib import Path
import sys
from typing import Any
import uuid

from . import DEMOS
from .harness.execution import isolation, sandboxed
from .harness.model import DEFAULT_ENDPOINT, DEFAULT_MODEL, DirectModel, LiveModel, redact
from .harness.runner import (
    ERROR,
    FAIL,
    PASS,
    SCHEMA_VERSION,
    Demo,
    RunResult,
    print_summary,
    run_demo,
    run_record,
    summary,
)


def _positive(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return number


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m examples.demos")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("list", help="print the catalogue")
    run = commands.add_parser("run", help="run demos")
    run.add_argument("ids", nargs="*", help="demo ids (default: all)")
    run.add_argument(
        "--live", action="store_true", help="call the model instead of replaying scripted replies"
    )
    run.add_argument("--runs", type=_positive, help="runs per demo (default 1 scripted, 3 live)")
    run.add_argument("--model", default=DEFAULT_MODEL)
    run.add_argument("--endpoint", choices=sorted(("coding", "standard")), default=DEFAULT_ENDPOINT)
    run.add_argument("--out", type=Path, default=Path("build/demos"))
    run.add_argument(
        "--record",
        action="store_true",
        help="keep every prompt and reply in <out>/runs.jsonl and evidence.json",
    )
    run.add_argument(
        "--limit",
        type=_positive,
        default=1200,
        metavar="SECONDS",
        help="time allowed for one run or control before it ends as ERROR (default 1200)",
    )
    run.add_argument(
        "--transport",
        choices=sorted(("direct", "victor")),
        default="direct",
        help="team members: direct HTTPS with thinking off (default) or Victor's provider",
    )
    run.add_argument(
        "--allow-unsandboxed-code",
        action="store_true",
        help="run model-written code even where bwrap does not work; that code can then read "
        "your files and use the network",
    )
    args = parser.parse_args(argv)

    if args.command == "list":
        for demo in DEMOS.values():
            print(f"{demo.id:34} {demo.domain:22} {demo.title}")
        return 0

    unknown = [identifier for identifier in args.ids if identifier not in DEMOS]
    if unknown:
        parser.error(f"unknown demo id(s): {', '.join(unknown)}")
    demos = [DEMOS[identifier] for identifier in args.ids] or list(DEMOS.values())
    runs = args.runs or (3 if args.live else 1)
    model = None
    if args.live:
        model = (
            LiveModel(model=args.model, endpoint=args.endpoint)
            if args.transport == "victor"
            else DirectModel(model=args.model, endpoint=args.endpoint)
        )
    if model is not None:
        print(f"model: {model.label}")
    else:
        print("model: scripted (no model, no key) — proves harness, contracts and oracles only")

    print(f"model-written code: {isolation()}")
    if model is not None and not sandboxed():
        print(
            "WARNING: model-written code will run without a sandbox, as you asked"
            if args.allow_unsandboxed_code
            else "demos that run model-written code will end as ERROR; see --allow-unsandboxed-code"
        )

    args.out.mkdir(parents=True, exist_ok=True)
    runs_file = args.out / "runs.jsonl"
    evidence_file = args.out / "evidence.json"
    sweep = uuid.uuid4().hex
    started = datetime.now(timezone.utc).isoformat(timespec="milliseconds")
    evidence: list[dict[str, Any]] = []

    def publish(*, finished: bool) -> None:
        """Replace the evidence file as a whole, so it always describes one sweep: this one."""
        content = {
            "schema_version": SCHEMA_VERSION,
            "sweep_id": sweep,
            "started_at": started,
            "finished": finished,
            "requested": {"demos": [demo.id for demo in demos], "runs": runs},
            "demos": evidence,
        }
        partial = evidence_file.with_suffix(".json.part")
        partial.write_text(redact(json.dumps(content, indent=1, default=str)), encoding="utf-8")
        partial.replace(evidence_file)

    def save(demo: Demo, result: RunResult) -> None:
        # Written as each run ends, so that an interrupted sweep keeps every finished run.
        line = json.dumps(
            {"sweep_id": sweep, **run_record(demo, result)}, ensure_ascii=False, default=str
        )
        with runs_file.open("a", encoding="utf-8") as handle:
            handle.write(redact(line) + "\n")

    async def run_all() -> None:
        publish(finished=False)  # an older sweep must not look current while this one runs
        try:
            for demo in demos:
                results = await run_demo(
                    demo,
                    model=model,
                    runs=runs,
                    root=args.out,
                    record=args.record,
                    limit=args.limit,
                    allow_unsandboxed=args.allow_unsandboxed_code,
                    on_result=functools.partial(save, demo),
                )
                print_summary(demo, results)
                evidence.append(summary(demo, results))
                publish(finished=False)
            publish(finished=True)
        finally:
            if model is not None:
                await model.close()

    asyncio.run(run_all())
    ended = {
        outcome: [item["id"] for item in evidence if item["outcome"] == outcome]
        for outcome in (PASS, FAIL, ERROR)
    }
    print(f"\n{len(ended[PASS])}/{len(evidence)} demos passed; evidence: {evidence_file}")
    if ended[FAIL]:
        print(f"failed: {', '.join(ended[FAIL])}")
    if ended[ERROR]:
        print(f"no verdict (provider, time limit or harness): {', '.join(ended[ERROR])}")
    return 1 if ended[FAIL] else 3 if ended[ERROR] else 0


if __name__ == "__main__":
    sys.exit(main())
