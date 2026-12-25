"""Build an advisory packet and independent policy from a protected CI record.

Run as ``python -m scripts.collect_board_evidence`` in a trusted installation.
No subprocesses, source locations, or credentials are resolved here.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
from typing import Any

from victor.framework.board_policy import BoardPolicy
from victor.framework.evidence_board import MAX_BYTES, Packet, validate_panel
from victor.framework.review import ReviewerSpec, _unique_object


def _encode(value: Any) -> bytes:
    encoded = json.dumps(value, ensure_ascii=False, separators=(",", ":"), sort_keys=True).encode()
    if len(encoded) > MAX_BYTES:
        raise ValueError("output exceeds board limits")
    return encoded


def collect(raw: str, repository: str, revision: str) -> tuple[bytes, bytes]:
    """Validate and split a trusted inline record. Never derive identity from a packet."""
    if len(raw.encode()) > MAX_BYTES * 2:
        raise ValueError("oversized record")
    record = json.loads(raw, object_pairs_hook=_unique_object)
    if not isinstance(record, dict) or set(record) != {
        "repository",
        "revision",
        "subject",
        "criteria",
        "sources",
        "bindings",
        "routes",
    }:
        raise ValueError("invalid record fields")
    if record["repository"] != repository or record["revision"] != revision:
        raise ValueError("record identity mismatch")
    sources = record["sources"]
    if not isinstance(sources, dict):
        raise ValueError("expected sources")
    texts = {}
    for key, source in sources.items():
        if (
            not isinstance(source, dict)
            or "sha256" in source
            or not isinstance(source.get("text"), str)
        ):
            raise ValueError("expected inline source without digest")
        text = source.pop("text")
        texts[key] = text
        source["sha256"] = hashlib.sha256(text.encode()).hexdigest()
    packet = Packet(
        stage="review",
        subject=record.pop("subject"),
        criteria=record.pop("criteria"),
        sources=texts,
    )
    payload = _encode(packet.model_dump())
    record["packet_sha256"] = hashlib.sha256(payload).hexdigest()
    policy = BoardPolicy.model_validate(record)
    from victor.framework.board_policy import ProfileReviewer

    reviewers = [
        (
            ProfileReviewer(route.provider, route.model, profile_name=route.profile)
            if route.profile
            else ReviewerSpec(route.provider, route.model)
        )
        for route in policy.routes
    ]
    validate_panel(reviewers)
    manifest = _encode(policy.model_dump(exclude_none=True))
    BoardPolicy.verify(
        manifest.decode(),
        revision=revision,
        packet_sha256=policy.packet_sha256,
        sources=texts,
        criteria=packet.criteria,
        reviewers=reviewers,
    )
    return payload, manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("record", type=Path)
    parser.add_argument("output", type=Path, help="New directory under a trusted, private parent")
    parser.add_argument("--repository", required=True)
    parser.add_argument("--revision", required=True)
    args = parser.parse_args(argv)
    try:
        if not args.record.is_file():
            raise ValueError("regular CI record required")
        with args.record.open("rb") as stream:
            raw = stream.read(MAX_BYTES * 2 + 1).decode("utf-8")
        packet, policy = collect(raw, args.repository, args.revision)
        args.output.mkdir(mode=0o700)
        for name, data in [("packet.json", packet), ("policy.json", policy)]:
            with (args.output / name).open("xb") as out:
                out.write(data)
    except (ValueError, RecursionError, OSError) as exc:
        print(f"collection incomplete: {type(exc).__name__}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
