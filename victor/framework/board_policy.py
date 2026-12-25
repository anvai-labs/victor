"""Validate a trusted operator manifest without following paths or running commands."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
import json
from collections.abc import Sequence
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints

from victor.framework.review import ReviewerSpec, _unique_object

Digest = Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{64}$")]
Label = Annotated[str, StringConstraints(pattern=r"^[a-z0-9][a-z0-9._-]{0,63}$")]
Description = Annotated[str, StringConstraints(pattern=r"\S", max_length=1024)]


class _Record(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class Artifact(_Record):
    kind: Literal["artifact"]
    sha256: Digest
    location: Description


class RequiredCheck(_Record):
    kind: Literal["check"]
    sha256: Digest
    command: Description
    exit_code: int


@dataclass(frozen=True, kw_only=True)
class ProfileReviewer(ReviewerSpec):
    """Only operator input can bind a named route to local configuration."""

    profile_name: str
    profile: object | None = field(default=None, repr=False, compare=False)


class Route(_Record):
    profile: Label | None = None
    provider: str
    model: str
    family: Label
    upstream: Label


class BoardPolicy(_Record):
    repository: Description
    revision: Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{40}([0-9a-f]{24})?$")]
    packet_sha256: Digest
    sources: dict[str, Annotated[Artifact | RequiredCheck, Field(discriminator="kind")]]
    bindings: dict[str, str]
    routes: list[Route]

    @classmethod
    def verify(
        cls,
        raw: str,
        *,
        revision: str,
        packet_sha256: str,
        sources: dict[str, str],
        criteria: dict[str, str],
        reviewers: Sequence[ReviewerSpec],
    ) -> BoardPolicy:
        if len(raw.encode()) > 65536:
            raise ValueError("oversized policy")
        policy = cls.model_validate(json.loads(raw, object_pairs_hook=_unique_object))
        if policy.revision != revision or policy.packet_sha256 != packet_sha256:
            raise ValueError("unexpected revision or packet")
        if policy.sources.keys() != sources.keys() or any(
            hashlib.sha256(sources[key].encode()).hexdigest() != entry.sha256
            for key, entry in policy.sources.items()
        ):
            raise ValueError("unverified source")
        if (
            policy.bindings.keys() != criteria.keys()
            or not set(policy.bindings.values()) <= sources.keys()
        ):
            raise ValueError("invalid criterion binding")
        if not any(
            isinstance(policy.sources[key], RequiredCheck) for key in policy.bindings.values()
        ):
            raise ValueError("pinned review requires at least one bound check")
        if (
            [(r.provider, r.model, r.profile) for r in policy.routes]
            != [
                (s.provider, s.model, s.profile_name if isinstance(s, ProfileReviewer) else None)
                for s in reviewers
            ]
            or len({r.family for r in policy.routes}) != len(reviewers)
            or len({r.upstream for r in policy.routes}) != len(reviewers)
        ):
            raise ValueError("route order, identity or diversity mismatch")
        return policy

    def provenance(self, raw: str) -> dict[str, Any]:
        return {
            "policy_sha256": hashlib.sha256(raw.encode()).hexdigest(),
            "repository": self.repository,
            "revision": self.revision,
            "identity_basis": "operator_declared",
            "routes": [r.model_dump(exclude_none=True) for r in self.routes],
            "failed_checks": [
                key
                for key, entry in self.sources.items()
                if isinstance(entry, RequiredCheck) and entry.exit_code != 0
            ],
        }
