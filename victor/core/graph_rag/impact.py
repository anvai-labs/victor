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

"""What a change to a symbol can affect: the one rule for the CLI and the agent tool."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Any, Literal

from victor.storage.graph.edge_types import EdgeType
from victor.storage.graph.protocol import GraphEdge


def _dependents(edges: list[GraphEdge], target_node_id: str, max_depth: int) -> list[GraphEdge]:
    """Keep the links that reach the target without passing through a container.

    A class or module holds its members; it does not depend on them. Following that link would
    report every importer of a module as a dependent of each function in it. Containment is the
    one type left out, so a link type this code does not know still counts.
    """
    into: dict[str, list[GraphEdge]] = defaultdict(list)
    for edge in edges:
        if edge.type != EdgeType.CONTAINS.value:
            into[edge.dst].append(edge)
    kept: list[GraphEdge] = []
    seen = {target_node_id}
    frontier = [target_node_id]
    for _ in range(max_depth):
        links = [edge for node_id in frontier for edge in into[node_id]]
        kept.extend(links)
        frontier = list(dict.fromkeys(edge.src for edge in links if edge.src not in seen))
        seen.update(frontier)
    return kept


@dataclass(frozen=True)
class Impact:
    """The symbols on one side of a target, and the links that lead to them."""

    node_ids: set[str]
    edges: list[GraphEdge]
    direction: Literal["in", "out"]


async def find_impact(
    graph_store: Any, target_node_id: str, analysis_type: str, max_depth: int
) -> Impact:
    """Find what a change to the target can affect, or what the target relies on.

    Args:
        graph_store: The graph to read
        target_node_id: The symbol that would change
        analysis_type: ``forward`` for what depends on the target, anything else for what the
            target depends on
        max_depth: How many links to follow

    Returns:
        The symbols found, without the target itself, and the links between them
    """
    if analysis_type == "forward":
        reached = await graph_store.get_neighbors(
            target_node_id, direction="in", max_depth=max_depth
        )
        edges = _dependents(reached, target_node_id, max_depth)
        found = {edge.src for edge in edges}
        return Impact(found - {target_node_id}, edges, "in")
    edges = await graph_store.get_neighbors(target_node_id, direction="out", max_depth=max_depth)
    found = {edge.dst for edge in edges}
    return Impact(found - {target_node_id}, edges, "out")
