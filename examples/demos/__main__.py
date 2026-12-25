"""Run the demo templates.

python -m examples.demos list
python -m examples.demos run                       # every demo, scripted (no key, no model)
python -m examples.demos run team-pipeline single-review-seeded-defects --live --runs 3
"""

from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path
import sys

from . import DEMOS
from .harness.execution import isolation
from .harness.model import DEFAULT_ENDPOINT, DEFAULT_MODEL, DirectModel, LiveModel
from .harness.runner import print_summary, run_demo, summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m examples.demos")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("list", help="print the catalogue")
    run = commands.add_parser("run", help="run demos")
    run.add_argument("ids", nargs="*", help="demo ids (default: all)")
    run.add_argument(
        "--live", action="store_true", help="call the model instead of replaying scripted replies"
    )
    run.add_argument(
        "--runs", type=int, default=0, help="runs per demo (default 1 scripted, 3 live)"
    )
    run.add_argument("--model", default=DEFAULT_MODEL)
    run.add_argument("--endpoint", choices=sorted(("coding", "standard")), default=DEFAULT_ENDPOINT)
    run.add_argument("--out", type=Path, default=Path("build/demos"))
    run.add_argument(
        "--record",
        action="store_true",
        help="also write <out>/runs.jsonl: one line per run with every prompt, reply and check",
    )
    run.add_argument(
        "--transport",
        choices=sorted(("direct", "victor")),
        default="direct",
        help="team members: direct HTTPS with thinking off (default) or Victor's provider",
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

    async def run_all() -> list:
        evidence = []
        try:
            for demo in demos:
                results = await run_demo(
                    demo, model=model, runs=runs, root=args.out, record=args.record
                )
                print_summary(demo, results)
                evidence.append(summary(demo, results))
        finally:
            if model is not None:
                await model.close()
        return evidence

    evidence = asyncio.run(run_all())
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "evidence.json").write_text(json.dumps(evidence, indent=1), encoding="utf-8")
    if args.record:
        # One line per run: the trajectory (prompts, replies, tool calls) with its score.
        with (args.out / "runs.jsonl").open("w", encoding="utf-8") as handle:
            for item in evidence:
                for run in item["runs"]:
                    handle.write(
                        json.dumps(
                            {
                                "demo": item["id"],
                                "model": run["traces"][0]["label"] if run["traces"] else None,
                                **run,
                            },
                            ensure_ascii=False,
                            default=str,
                        )
                        + "\n"
                    )
    failed = [item["id"] for item in evidence if not item["passed"]]
    print(
        f"\n{len(evidence) - len(failed)}/{len(evidence)} demos passed; evidence: {args.out / 'evidence.json'}"
    )
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
