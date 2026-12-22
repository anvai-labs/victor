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

"""Serial prerequisite plans for ``all_predecessors`` graphs (FEP-0051).

A plan lists each node once, after all of its parents. It performs no I/O and
runs no callbacks.
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping, Sequence
from functools import cached_property
from typing import Any, Optional

MAX_STATIC_NODES = 65_536
MAX_STATIC_EDGES = 1_048_576
STATIC_PLAN_VERSION = 1


def static_order(names: Sequence[str], parents: Sequence[Sequence[int]]) -> list[str]:
    """Order nodes so that every parent precedes its dependents.

    Nodes released by the same parent keep declaration order.

    Args:
        names: Unique node names in declaration order.
        parents: For each node, the indices of its prerequisites.

    Raises:
        ValueError: If a dependency is repeated, or there is a cycle or more
            than one entry node.
    """
    children: list[list[int]] = [[] for _ in names]
    remaining = [len(row) for row in parents]
    for node, row in enumerate(parents):
        if len(set(row)) != len(row):
            raise ValueError(f"Static workflow has a duplicate dependency for node {names[node]!r}")
        for parent in row:
            children[parent].append(node)

    order = [node for node, count in enumerate(remaining) if not count]
    if len(order) > 1:
        entries = ", ".join(repr(names[node]) for node in order[:10])
        raise ValueError(f"Static workflow requires one entry node, found {entries}")
    # Appending newly released nodes to this same list implements a FIFO.
    for node in order:
        for child in children[node]:
            remaining[child] -= 1
            if not remaining[child]:
                order.append(child)
    if len(order) != len(names):
        raise ValueError("Static workflow has a dependency cycle")
    return [names[node] for node in order]


class StaticPlan:
    """The serial order of one compiled graph and its checkpoint positions."""

    def __init__(self, order: Sequence[str], end: str):
        self.order = tuple(order)
        self.end = end
        self._index = {name: position for position, name in enumerate(self.order)}

    def successor(self, node: str) -> str:
        """Return the node that runs after ``node``, or the end marker."""
        return self.at(self._index[node] + 1)

    def at(self, position: int) -> str:
        """Return the node at ``position``, or the end marker after the last one."""
        return self.order[position] if position < len(self.order) else self.end

    def remaining(self, node: str) -> int:
        """Count the nodes still to run, starting with ``node``."""
        return 0 if node == self.end else len(self.order) - self._index[node]

    @cached_property
    def _prefix_digests(self) -> list[str]:
        # The encoding is part of the checkpoint format and is not specific to
        # Python: a fixed tag, then each completed name as an 8-byte big-endian
        # length followed by its UTF-8 bytes.
        hasher = hashlib.sha256(b"victor-static-plan-v1")
        digests = [hasher.hexdigest()]
        for name in self.order:
            encoded = name.encode("utf-8")
            hasher.update(len(encoded).to_bytes(8, "big") + encoded)
            digests.append(hasher.hexdigest())
        return digests

    def checkpoint(self, node: str, *, before: bool) -> dict[str, Any]:
        """Describe the position at ``node``, taken before or after it ran."""
        position = self._index[node] + (0 if before else 1)
        return {
            "version": STATIC_PLAN_VERSION,
            "position": position,
            "completed_digest": self._prefix_digests[position],
        }

    def resume(self, saved: Any, node: str, *, before: bool) -> tuple[str, Optional[str]]:
        """Find where a saved thread continues in this plan.

        The completed nodes must be the same, in the same order. Later nodes
        may differ, because none of them has run yet.

        Returns:
            The next node, and the node whose interrupt was already honored.
        """
        if not isinstance(saved, Mapping):
            raise ValueError("Checkpoint was not saved by a static workflow")
        if saved.get("version") != STATIC_PLAN_VERSION:
            raise ValueError(f"Unsupported static checkpoint version {saved.get('version')!r}")
        position = saved.get("position")
        if type(position) is not int or position < 0:
            raise ValueError("Invalid static workflow checkpoint position")
        if (
            position > len(self.order)
            or saved.get("completed_digest") != self._prefix_digests[position]
        ):
            raise ValueError(
                "Checkpoint belongs to a different workflow order: the steps already "
                "completed do not match the start of this workflow. Restore the earlier "
                "steps, or start a new thread."
            )
        if not before and (position == 0 or self.order[position - 1] != node):
            raise ValueError("Invalid static workflow checkpoint position")
        target = self.at(position)
        # A step inserted ahead of the paused node must not consume its approval.
        return target, node if before and target == node else None
