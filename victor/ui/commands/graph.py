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

"""Graph operations commands for Victor CLI."""

from __future__ import annotations

import asyncio
from dataclasses import asdict, dataclass
from datetime import datetime
import json
import os
import signal
import sqlite3
import subprocess
import sys
import time
from contextlib import contextmanager, suppress
from enum import Enum
from pathlib import Path
from typing import Any, Iterator, Optional

import typer
from rich.console import Console
from rich.markup import escape
from rich.table import Table
from victor.ui.console import get_console

from victor.config.settings import Settings, get_project_paths, graph_flag, graph_setting
from victor.core.async_utils import run_sync
from victor.storage.graph import create_graph_store

graph_app = typer.Typer(name="graph", help="Graph-based code intelligence operations.")
watch_app = typer.Typer(help="Keep the persisted graph incrementally updated.")
console = get_console()
graph_app.add_typer(watch_app, name="watch")


@graph_app.command("dedup")
def dedup_command(
    path: Path = typer.Option(Path("."), "--path", "-p", help="Project root"),
    dry_run: bool = typer.Option(False, "--dry-run", help="Show candidates without writing"),
    apply_changes: bool = typer.Option(
        False, "--apply", help="Back up, merge and refresh embeddings"
    ),
) -> None:
    """Repair duplicate SQLite definitions (defaults to a read-only preview)."""
    if dry_run and apply_changes:
        raise typer.BadParameter("Choose --dry-run or --apply")
    try:
        run_sync(_dedup_async(path.resolve(), apply_changes))
    except (OSError, ValueError, RuntimeError, sqlite3.Error) as exc:
        console.print(f"Deduplication failed: {exc}", markup=False)
        raise typer.Exit(1) from exc


async def _dedup_async(root: Path, apply_changes: bool) -> None:
    import uuid
    from contextlib import closing

    from victor.core.graph_rag.dedup import (
        SymbolDeduplicator,
        pending_embeddings,
        update_embeddings,
        settled_thread,
    )
    from victor.core.graph_rag.indexing import run_indexing_with_lock
    from victor.storage.graph.registry import resolve_graph_backend

    if resolve_graph_backend(root) != "sqlite":
        raise ValueError("Deduplication currently supports the SQLite graph backend only")
    db_path = root / ".victor" / "project.db"
    if not db_path.is_file():
        raise ValueError(f"Project database does not exist: {db_path}")

    def discover() -> tuple[Any, int]:
        with closing(sqlite3.connect(db_path.as_uri() + "?mode=ro", uri=True)) as db:
            db.execute("BEGIN")
            return SymbolDeduplicator(db).find_duplicates(), len(pending_embeddings(db))

    async def operation() -> None:
        groups, pending = await asyncio.to_thread(discover)
        console.print(
            f"Duplicate groups: {len(groups)}; removable nodes: {sum(len(g.node_ids)-1 for g in groups)}; pending embeddings: {pending}"
        )
        for group in groups:
            console.print(
                f"  {group.file}:{group.line} {group.name}: {', '.join(group.node_ids)}",
                markup=False,
            )
        if not apply_changes or not (groups or pending):
            return
        backup = db_path.with_name(
            f"project.db.dedup-{datetime.now():%Y%m%dT%H%M%S}-{uuid.uuid4().hex[:8]}.bak"
        )

        def apply() -> int:
            # SQLite's backup API includes WAL state; copying only project.db
            # can silently produce an incomplete recovery artifact.
            fd = os.open(backup, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
            os.close(fd)
            with closing(sqlite3.connect(db_path.as_uri() + "?mode=ro", uri=True)) as source:
                with closing(sqlite3.connect(backup)) as target:
                    source.backup(target)
            console.print(f"Backup: {backup}", markup=False)
            with closing(sqlite3.connect(db_path.as_uri() + "?mode=rw", uri=True)) as db:
                db.execute("PRAGMA foreign_keys=ON")
                return len(SymbolDeduplicator(db).apply(groups))

        merged = await settled_thread(apply)
        console.print(f"Committed {merged} merge(s). Refreshing pending embeddings…")
        try:
            refreshed = await update_embeddings(root)
        except Exception as exc:
            raise RuntimeError(
                f"Graph merges committed; embedding repair remains pending. "
                f"Retry 'victor index graph dedup --path {root} --apply'. "
                f"Backup: {backup}. {exc}"
            ) from exc
        console.print(f"Refreshed {refreshed} canonical embedding(s).")

    if apply_changes:
        await run_indexing_with_lock(root, operation)
    else:
        await operation()


@dataclass
class GraphWatchDaemonState:
    """Observed or requested state for a graph watcher daemon."""

    pid_file: Path
    running: bool = False
    pid: Optional[int] = None
    started: bool = False
    stopped: bool = False
    stale_pid_file: bool = False
    stale_pid_removed: bool = False


def _default_graph_watch_manifest_file(project_root: Path) -> Path:
    """Return the manifest file for a project-scoped graph watcher."""
    paths = get_project_paths(project_root)
    return paths.project_victor_dir / "graph-watch.json"


def _index_summary_file(project_root: Path) -> Path:
    """Return the last-index-run summary sidecar path for a project."""
    paths = get_project_paths(project_root)
    return paths.project_victor_dir / "graph-index-summary.json"


def _write_index_summary(project_root: Path, stats: Any, *, enable_precise: bool) -> None:
    """Persist the last index-run outcome so ``victor graph stats`` can show it.

    The store's own ``stats()`` counts nodes/edges and knows nothing about
    tier-3 harvest outcomes; this sidecar is derived, rebuildable state
    (same class as graph-watch.json). Best-effort: never fails the index run.
    """
    payload = {
        "generated_at": datetime.now().isoformat(sep=" ", timespec="seconds"),
        "root": str(project_root),
        "files_processed": getattr(stats, "files_processed", 0),
        "files_partial": getattr(stats, "files_partial", 0),
        "seconds": {
            "parse": round(getattr(stats, "parse_seconds", 0.0), 3),
            "persist": round(getattr(stats, "persist_seconds", 0.0), 3),
            "harvest": round(getattr(stats, "harvest_seconds", 0.0), 3),
            "total": getattr(stats, "processing_time_seconds", 0.0),
        },
        "precise_index": {
            "enabled": enable_precise,
            "skipped": getattr(stats, "precise_index_skipped", ""),
            "outcomes": dict(getattr(stats, "precise_index_outcomes", None) or {}),
            "references_resolved": getattr(stats, "precise_references_resolved", 0),
            "unjoined": getattr(stats, "precise_index_unjoined", 0),
            "unjoined_docs": getattr(stats, "precise_index_unjoined_docs", 0),
        },
    }
    try:
        summary_file = _index_summary_file(project_root)
        summary_file.parent.mkdir(parents=True, exist_ok=True)
        summary_file.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    except OSError as exc:
        console.print(f"[dim]Warning: could not write index summary: {exc}[/]")


def _read_index_summary(project_root: Path) -> Optional[dict[str, Any]]:
    """Load the last index-run summary for a project if it exists."""
    summary_file = _index_summary_file(project_root)
    if not summary_file.exists():
        return None
    try:
        payload = json.loads(summary_file.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return payload if isinstance(payload, dict) else None


def _print_precise_index_summary(stats: Any) -> None:
    """Print the tier-3 harvest health section of an index-run summary."""
    outcomes: dict[str, str] = dict(getattr(stats, "precise_index_outcomes", None) or {})
    skipped = getattr(stats, "precise_index_skipped", "")
    if not outcomes and not skipped:
        return
    console.print("  Precise index (tier 3):")
    for provider in sorted(outcomes):
        console.print(f"    {provider}: {outcomes[provider]}", markup=False)
    if skipped:
        console.print(f"    skipped: {skipped}", markup=False)
    console.print(
        "    Join: "
        f"resolved={getattr(stats, 'precise_references_resolved', 0)}, "
        f"unjoined={getattr(stats, 'precise_index_unjoined', 0)} "
        f"(out-of-corpus docs={getattr(stats, 'precise_index_unjoined_docs', 0)})"
    )


def _print_index_summary(stats: Any, *, list_partial: bool = False) -> None:
    """Print the human-facing index-run result summary."""
    if stats.error_count:
        console.print("\n[red]Indexing incomplete[/red]")
    elif stats.files_partial or stats.repository_relations_dropped_unmaterialized:
        console.print("\n[yellow]Indexing finished with coverage gaps[/yellow]")
    else:
        console.print("\n[green]✓ Indexing pass complete[/green]")
    console.print(f"  Files processed: {stats.files_processed}")
    console.print(f"  Partial parses this pass: {stats.files_partial}")
    if stats.files_unchanged:
        console.print(f"  Unchanged files: {stats.files_unchanged}")
        console.print("  Existing file diagnostics are retained; this pass does not clear them.")
    console.print(f"  Node upserts attempted: {stats.nodes_created}")
    console.print(f"  Edge upserts attempted: {stats.edges_created}")
    console.print(f"  Persisted nodes: {stats.persisted_nodes}")
    console.print(f"  Persisted edges: {stats.persisted_edges}")
    if stats.ccg_nodes_created > 0:
        console.print(f"  CCG nodes: {stats.ccg_nodes_created}")
        console.print(f"  CCG edges: {stats.ccg_edges_created}")
    if stats.embeddings_generated > 0:
        console.print(f"  Embeddings generated: {stats.embeddings_generated}")
    _print_precise_index_summary(stats)
    # Amdahl split: busy-time sums (parse runs on executor threads, persist
    # and harvest on the event loop; parse/persist overlap by design).
    console.print(
        f"  Time: parse {stats.parse_seconds:.1f}s busy · persist "
        f"{stats.persist_seconds:.1f}s busy · harvest {stats.harvest_seconds:.1f}s"
    )
    if stats.repository_relations_dropped_unmaterialized:
        console.print(
            "  Relations omitted (unmaterialized endpoints): "
            f"{stats.repository_relations_dropped_unmaterialized}"
        )
    if list_partial:
        partial_files: list[str] = list(getattr(stats, "partial_files", None) or [])
        if partial_files:
            console.print(f"  Partial-parse files ({len(partial_files)}):")
            for file_path in partial_files:
                console.print(f"    {file_path}", markup=False)
        else:
            console.print("  Partial-parse files: none recorded this pass")
    if stats.error_count > 0:
        console.print(f"[red]  Errors: {stats.error_count}[/red]")
        for error in stats.errors[:10]:
            console.print(f"    {error}", markup=False)
        if stats.error_count > 10:
            console.print(f"    ... {stats.error_count - 10} additional errors")


def _claim_index_store(root_path: Path) -> Optional[Path]:
    """An explicit index root owns its project store.

    Node paths are relative to the indexed root, so adopting an ancestor's
    store mixes them into another project's graph (observed: a nested source
    tree indexed into the enclosing repository's database, its embeddings
    beside it). Every store resolver — graph, embeddings, precise artifacts —
    honors an existing ``.victor/project.db`` at the start directory first,
    so claiming it here makes them all agree on ``root_path``.

    Returns the root whose store would otherwise have been adopted, or None.
    """
    from victor.core.database import resolve_project_db_root

    adopted = resolve_project_db_root(root_path)
    if adopted == root_path:
        return None
    store = root_path / ".victor" / "project.db"
    store.parent.mkdir(parents=True, exist_ok=True)
    store.touch(exist_ok=True)
    return adopted


async def _index_async(
    path: str,
    enable_ccg: bool,
    force: bool,
    enable_embeddings: bool = False,
    *,
    intent: Optional[bool] = None,
    precise: Optional[bool] = None,
    precise_timeout: Optional[int] = None,
    parse_workers: Optional[int] = None,
    list_partial: bool = False,
    settings: Optional[Any] = None,
    own_store: bool = False,
    compile_commands: Optional[str] = None,
) -> bool:
    """Index codebase into graph store asynchronously.

    Args:
        path: Path to codebase root
        enable_ccg: Whether to build CCG
        force: Force rebuild
        enable_embeddings: Whether to generate node embeddings for semantic search
        precise: Override for tier-3 precise indexing; None honors the
            ``search.graph.enable_precise_index`` setting
        precise_timeout: Override for the tier-3 dump timeout in seconds;
            None honors ``search.graph.precise_index_timeout_seconds`` (0 =
            per-provider measured default)
        parse_workers: Override for the parser thread pool; None honors
            ``search.graph.parse_workers`` (0 = all cores, 1 = serial)
        list_partial: Print the paths of files whose parse was partial
        compile_commands: scip-clang compilation database; None honors
            ``search.graph.precise_index_compile_commands`` ("" = discover)
        settings: Pre-resolved settings (tests); None resolves through
            ``Settings.from_sources()`` so ``settings.yaml``/``profiles.yaml``
            participate — ``load_settings()`` is env-only and would silently
            drop every yaml-configured graph option

    Returns:
        True if successful
    """
    from victor.core.graph_rag import GraphIndexConfig, GraphIndexingPipeline
    from victor.core.graph_rag.config import precise_toolchain_settings
    from victor.core.graph_rag.indexing import run_indexing_with_lock

    root_path = Path(path).resolve()

    if not root_path.is_dir():
        console.print(f"[red]Error:[/red] Path '{path}' is not a directory")
        return False

    from victor.core.graph_rag.dependencies import require_graph_dependencies

    try:
        require_graph_dependencies()
    except RuntimeError as exc:
        console.print(f"Error: {exc}", style="red", markup=False)
        return False

    console.print(f"[dim]Indexing codebase at: {root_path}[/dim]")
    if own_store:
        adopted = _claim_index_store(root_path)
        if adopted is not None:
            console.print(
                f"[dim]Index store claimed at {root_path / '.victor'} "
                f"(the store at {adopted / '.victor'} belongs to another project)[/dim]"
            )
    else:
        from victor.core.database import resolve_project_db_root

        owner = resolve_project_db_root(root_path)
        if owner != root_path:
            # Never move a subtree's state implicitly: that would strand the
            # enclosing project's conversations and graph for every command run
            # under PATH. Say where the index goes and how to keep it separate.
            console.print(
                f"[yellow]Warning:[/yellow] {root_path} is inside project {owner}; this "
                f"index is stored in {owner / '.victor'} with paths relative to {root_path}. "
                "Index the project root instead, or pass --own-store to keep a separate "
                "store for this tree."
            )

    # Create graph store
    graph_store = create_graph_store("auto", root_path)
    await graph_store.initialize()

    # Clear existing if forced
    if force:
        await graph_store.delete_by_repo()
        console.print("[dim]Cleared existing graph data[/dim]")

    # Configure indexing. Settings come through from_sources() (the
    # documented precedence: CLI > env > .env > settings.yaml > profiles.yaml
    # > defaults); the process-cached load_settings() snapshot reads env only
    # and used to make every yaml-configured graph option a silent no-op.
    if settings is None:
        settings = Settings.from_sources()
    enable_precise = (
        precise if precise is not None else graph_flag(settings, "enable_precise_index", False)
    )
    timeout_seconds = (
        precise_timeout
        if precise_timeout is not None
        else graph_setting(settings, "precise_index_timeout_seconds", 0)
    )
    toolchain = precise_toolchain_settings(settings)
    if compile_commands is not None and compile_commands.strip():
        # Resolve against the invoking shell, not the indexed root.
        toolchain["precise_index_compile_commands"] = str(
            Path(compile_commands).expanduser().resolve()
        )
    config = GraphIndexConfig(
        root_path=root_path,
        enable_ccg=enable_ccg,
        enable_embeddings=enable_embeddings,
        codebase_intent_indexing_enabled=(
            intent
            if intent is not None
            else graph_flag(settings, "codebase_intent_indexing_enabled", False)
        ),
        enable_scope_binding=graph_flag(settings, "enable_scope_binding", True),
        enable_precise_index=enable_precise,
        precise_index_timeout_seconds=timeout_seconds,
        precise_index_tool=graph_setting(settings, "precise_index_tool", "auto"),
        **toolchain,
        parse_workers=(
            parse_workers
            if parse_workers is not None
            else graph_setting(settings, "parse_workers", 0)
        ),
    )

    # Build index
    pipeline = GraphIndexingPipeline(graph_store, config)
    stats = await run_indexing_with_lock(root_path, pipeline.index_repository)

    if force or stats.files_processed or stats.files_deleted:
        try:
            from victor.core.graph_rag.query_cache import get_graph_query_cache

            get_graph_query_cache().invalidate_repo(str(root_path))
        except Exception:  # noqa: BLE001 - cache invalidation is best-effort
            pass

    # Print results and persist the run summary for `victor graph stats`
    _write_index_summary(root_path, stats, enable_precise=enable_precise)
    _print_index_summary(stats, list_partial=list_partial)

    return stats.error_count == 0


async def _query_async(
    query: str,
    path: str,
    mode: str,
    max_hops: int,
    max_results: int,
) -> bool:
    """Query code graph using natural language.

    Args:
        query: Natural language query
        path: Path to search within
        mode: Query mode
        max_hops: Maximum hops
        max_results: Maximum results

    Returns:
        True if successful
    """
    from victor.core.graph_rag import MultiHopRetriever, RetrievalConfig

    root_path = Path(path).resolve()

    # Create graph store
    graph_store = create_graph_store("auto", root_path)
    await graph_store.initialize()

    # Check if graph exists
    stats = await graph_store.stats()
    if stats.get("nodes", 0) == 0:
        console.print(f"[red]Error:[/red] No graph data found at {path}")
        console.print("[dim]Run 'victor graph index' first[/dim]")
        return False

    # Create retriever
    # Both directions, matching the query tool: a `victor graph query` for a
    # symbol should surface its callers, not only what it calls.
    config = RetrievalConfig(
        seed_count=max_results,
        max_hops=max_hops,
        top_k=max_results,
        direction="both",
    )
    retriever = MultiHopRetriever(graph_store, config)

    # Execute query
    result = await retriever.retrieve(query, config)

    # Print results
    console.print(f"\n[green]Query results for:[/green] '{query}'")
    console.print(
        f"[dim]Found {len(result.nodes)} symbols in {result.execution_time_ms:.1f}ms[/dim]\n"
    )

    if not result.nodes:
        console.print("[dim]No matching symbols found[/dim]")
        return True

    # Create results table
    table = Table(show_header=True, header_style="bold magenta")
    table.add_column("Symbol", style="cyan")
    table.add_column("Type", style="green")
    table.add_column("File", style="blue")
    table.add_column("Line", style="yellow")
    table.add_column("Score", style="magenta")

    for node in result.nodes[:20]:
        line_str = str(node.line) if node.line else "-"
        score_str = f"{result.scores.get(node.node_id, 0):.2f}"
        table.add_row(
            node.name,
            node.type,
            node.file,
            line_str,
            score_str,
        )

    console.print(table)

    if len(result.nodes) > 20:
        console.print(f"[dim]... and {len(result.nodes) - 20} more[/dim]")

    return True


class ImpactType(str, Enum):
    """Which way ``graph impact`` follows dependencies."""

    FORWARD = "forward"
    BACKWARD = "backward"


async def _impact_async(
    target: str,
    analysis_type: str,
    max_depth: int,
    path: str,
) -> bool:
    """Analyze impact of code changes.

    Args:
        target: Target symbol or file:line
        analysis_type: forward (what depends on the target) or backward (what it depends on)
        max_depth: Maximum depth
        path: Path to codebase

    Returns:
        True if successful
    """

    root_path = Path(path).resolve()

    # Create graph store
    graph_store = create_graph_store("auto", root_path)
    await graph_store.initialize()

    # Resolve target
    target_node_id = await _resolve_target(target, graph_store)
    if target_node_id is None:
        console.print(f"[red]Error:[/red] Could not resolve target: {target}")
        return False

    # Traverse for impact
    # The same meaning as the impact_analysis tool: dependents have edges into the target.
    direction = "in" if analysis_type == "forward" else "out"
    edges = await graph_store.get_neighbors(
        target_node_id,
        direction=direction,
        max_depth=max_depth,
    )

    # Collect impacted nodes
    impacted_ids: set[str] = set()
    for edge in edges:
        if direction == "out":
            impacted_ids.add(edge.dst)
        else:
            impacted_ids.add(edge.src)

    # Get node details
    impacted_nodes = []
    for node_id in impacted_ids:
        node = await graph_store.get_node_by_id(node_id)
        if node:
            impacted_nodes.append(node)
    impacted_nodes.sort(key=lambda node: (node.file, node.line or 0, node.name))

    # Print results
    direction_str = (
        "forward, what depends on it"
        if analysis_type == "forward"
        else "backward, what it depends on"
    )
    console.print(f"\n[green]Impact Analysis:[/green] {target}")
    console.print(f"[dim]Analysis type: {direction_str} (max depth: {max_depth})[/dim]")
    console.print(f"[dim]Found {len(impacted_nodes)} impacted symbols\n")

    if not impacted_nodes:
        console.print("[dim]No impacted symbols found[/dim]")
        return True

    # Create results table
    table = Table(show_header=True, header_style="bold magenta")
    table.add_column("Symbol", style="cyan")
    table.add_column("Type", style="green")
    table.add_column("File", style="blue")
    table.add_column("Line", style="yellow")

    for node in impacted_nodes[:20]:
        line_str = str(node.line) if node.line else "-"
        table.add_row(node.name, node.type, node.file, line_str)

    console.print(table)

    if len(impacted_nodes) > 20:
        console.print(f"[dim]... and {len(impacted_nodes) - 20} more[/dim]")

    return True


async def _resolve_target(target: str, graph_store) -> Optional[str]:
    """Resolve a target string to a node ID.

    Ambiguity handling: a bare name matching several nodes prefers
    NON-TEST definitions (test doubles routinely share names with the
    production symbols they stand in for — 14 such classes in this repo),
    and when even that leaves multiple candidates, prints them so the user
    can disambiguate with the file:line form instead of a bare refusal.
    """
    from victor.core.graph_rag.target_resolution import resolve_explicit_target

    handled, identifier = await resolve_explicit_target(target, graph_store)
    if handled:
        return identifier

    # Search by name
    nodes = await graph_store.find_nodes(name=target)
    if len(nodes) == 1:
        return nodes[0].node_id

    if len(nodes) > 1:
        non_test = [n for n in nodes if not n.file.startswith("tests/")]
        candidates = non_test if non_test else nodes
        if len(candidates) == 1:
            return candidates[0].node_id
        # Still ambiguous: show the candidates — a bare None erases the
        # information the user needs to proceed.
        console.print(
            f"[yellow]Ambiguous target '{target}' — {len(candidates)} definitions:[/yellow]"
        )
        for node in candidates[:10]:
            console.print(f"  {node.name} ({node.type}) {node.file}:{node.line}")
        if len(candidates) > 10:
            console.print(f"  ... {len(candidates) - 10} more")
        console.print(
            "[dim]Disambiguate with the file:line form (e.g. "
            f"'{candidates[0].file}:{candidates[0].line}')[/dim]"
        )

    return None


async def _stats_async(path: str) -> bool:
    """Show graph statistics.

    Args:
        path: Path to codebase

    Returns:
        True if successful
    """
    root_path = Path(path).resolve()

    # Create graph store
    graph_store = create_graph_store("auto", root_path)
    await graph_store.initialize()

    # Get stats
    stats = await graph_store.stats()

    # Print stats
    console.print(f"\n[green]Graph Statistics:[/green] {path}\n")

    table = Table(show_header=False)
    table.add_column("Metric", style="cyan")
    table.add_column("Value", style="green")

    table.add_row("Nodes", str(stats.get("nodes", 0)))
    table.add_row("Edges", str(stats.get("edges", 0)))
    table.add_row("Indexed files", str(stats.get("indexed_files", 0)))

    # Tier-3 health lives in the last index-run summary sidecar (the store
    # counts nodes/edges and cannot answer provenance questions).
    summary = _read_index_summary(root_path)
    precise = summary.get("precise_index") if summary else None
    if isinstance(precise, dict):
        table.add_row("Precise index (last run)", str(summary.get("generated_at", "unknown time")))
        table.add_row("  enabled", "yes" if precise.get("enabled") else "no")
        for provider, outcome in sorted((precise.get("outcomes") or {}).items()):
            # Outcomes carry rich-markup-shaped suffixes ("[cached dump]");
            # unescaped, rich strips them from the cell.
            table.add_row(f"  {provider}", escape(str(outcome)))
        if precise.get("skipped"):
            table.add_row("  skipped", escape(str(precise["skipped"])))
        table.add_row(
            "  join",
            (
                f"resolved={precise.get('references_resolved', 0)}, "
                f"unjoined={precise.get('unjoined', 0)}, "
                f"out-of-corpus docs={precise.get('unjoined_docs', 0)}"
            ),
        )

    console.print(table)

    return True


async def _export_async(
    path: str,
    output: str,
    format: str,
) -> bool:
    """Export graph to file.

    Args:
        path: Path to codebase
        output: Output file path
        format: Export format (dot, json)

    Returns:
        True if successful
    """
    root_path = Path(path).resolve()
    output_path = Path(output)

    # Create graph store
    graph_store = create_graph_store("auto", root_path)
    await graph_store.initialize()

    # Get all nodes and edges
    nodes = await graph_store.get_all_nodes()
    edges = await graph_store.get_all_edges()

    if format == "json":
        # Export as JSON
        data = {
            "nodes": [
                {
                    "id": n.node_id,
                    "type": n.type,
                    "name": n.name,
                    "file": n.file,
                    "line": n.line,
                    "end_line": n.end_line,
                    "lang": n.lang,
                    "signature": n.signature,
                    "docstring": n.docstring,
                }
                for n in nodes
            ],
            "edges": [
                {
                    "source": e.src,
                    "target": e.dst,
                    "type": e.type,
                    "weight": e.weight,
                }
                for e in edges
            ],
        }

        with output_path.open("w") as f:
            json.dump(data, f, indent=2)

        console.print(
            f"[green]✓ Exported {len(nodes)} nodes and {len(edges)} edges to {output}[/green]"
        )

    elif format == "dot":
        # Export as DOT (GraphViz)
        with output_path.open("w") as f:
            f.write("digraph code_graph {\n")
            f.write("  rankdir=LR;\n\n")

            # Nodes
            for node in nodes:
                label = f"{node.name}\\n{node.type}"
                f.write(f'  "{node.node_id}" [label="{label}"];\n')

            f.write("\n")

            # Edges
            for edge in edges:
                f.write(f'  "{edge.src}" -> "{edge.dst}" [label="{edge.type}"];\n')

            f.write("}\n")

        console.print(
            f"[green]✓ Exported {len(nodes)} nodes and {len(edges)} edges to {output}[/green]"
        )
        console.print("[dim]Render with: dot -Tpng graph.dot -o graph.png[/dim]")

    else:
        console.print(f"[red]Error:[/red] Unsupported format: {format}")
        return False

    return True


# ============================================================================
# CLI Commands
# ============================================================================


@graph_app.command("index")
def graph_index(
    path: str = typer.Option(".", "--path", "-p", help="Path to codebase root"),
    enable_ccg: bool = typer.Option(True, "--ccg/--no-ccg", help="Build Code Context Graph"),
    force: bool = typer.Option(False, "--force", "-f", help="Force rebuild"),
    embeddings: bool = typer.Option(
        False,
        "--embeddings/--no-embeddings",
        help="Generate node embeddings for semantic graph search",
    ),
    intent: Optional[bool] = typer.Option(
        None,
        "--intent/--no-intent",
        help=(
            "Chunk-source intent-tier embeddings with Merkle incremental "
            "sync (FEP-0049; default: "
            "search.graph.codebase_intent_indexing_enabled in settings)"
        ),
    ),
    precise: Optional[bool] = typer.Option(
        None,
        "--precise/--no-precise",
        help=(
            "Harvest compiler-accurate tier-3 edges from SCIP dumps "
            "(default: search.graph.enable_precise_index in settings)"
        ),
    ),
    precise_timeout: Optional[int] = typer.Option(
        None,
        "--precise-timeout",
        min=0,
        help=(
            "Tier-3 dump timeout in seconds (default: "
            "search.graph.precise_index_timeout_seconds; 0 = per-provider default)"
        ),
    ),
    compile_commands: Optional[str] = typer.Option(
        None,
        "--compile-commands",
        help=(
            "scip-clang compilation database for --precise; a relative path resolves "
            "against the invoking directory (the setting's against PATH). It may sit "
            "outside PATH but must name files under it (default: "
            "search.graph.precise_index_compile_commands; unset = discover under PATH)"
        ),
    ),
    parse_workers: Optional[int] = typer.Option(
        None,
        "--parse-workers",
        min=0,
        help=(
            "Parser thread pool size (default: search.graph.parse_workers; "
            "0 = all cores, 1 = serial)"
        ),
    ),
    own_store: bool = typer.Option(
        False,
        "--own-store",
        help=(
            "Keep this index in PATH/.victor even when PATH sits inside another project "
            "whose store would otherwise be used (e.g. a vendored or materialized tree)."
        ),
    ),
    list_partial: bool = typer.Option(
        False,
        "--list-partial",
        help="List the files whose parse was partial this pass",
    ),
):
    """Index codebase into graph store."""
    cwd = os.path.abspath(path)
    # Like chat/serve/dashboard: apply the logging priority chain
    # (VICTOR_LOG_LEVEL / VICTOR_LOG_FILE / VICTOR_LOG_FILE_LEVEL / config).
    # Without it a 15-minute index run left no log beyond its summary.
    from victor.ui.commands.utils import setup_logging

    setup_logging(command="graph-index", repo_path=cwd)

    start_time = time.time()
    success = run_sync(
        _index_async(
            cwd,
            enable_ccg,
            force,
            embeddings,
            precise=precise,
            precise_timeout=precise_timeout,
            parse_workers=parse_workers,
            list_partial=list_partial,
            own_store=own_store,
            compile_commands=compile_commands,
        )
    )
    elapsed = time.time() - start_time

    if success:
        console.print(f"[green]✓ Complete in {elapsed:.1f}s[/green]")
    else:
        raise typer.Exit(1)


@graph_app.command("query")
def graph_query(
    query: str = typer.Argument(..., help="Natural language query"),
    path: str = typer.Option(".", "--path", "-p", help="Path to search within"),
    mode: str = typer.Option("semantic", "--mode", "-m", help="Query mode"),
    max_hops: int = typer.Option(2, "--hops", "-H", help="Maximum hops", min=1, max=3),
    max_results: int = typer.Option(10, "--results", "-r", help="Maximum results", min=1, max=50),
):
    """Query code graph using natural language."""
    cwd = os.path.abspath(path)

    success = run_sync(_query_async(query, cwd, mode, max_hops, max_results))

    if not success:
        raise typer.Exit(1)


@graph_app.command("impact")
def graph_impact(
    target: str = typer.Argument(..., help="Target symbol or file:line"),
    analysis_type: ImpactType = typer.Option(
        ImpactType.FORWARD,
        "--type",
        "-t",
        help="forward: what depends on the target; backward: what the target depends on",
    ),
    max_depth: int = typer.Option(3, "--depth", "-d", help="Maximum depth", min=1, max=5),
    path: str = typer.Option(".", "--path", "-p", help="Path to codebase"),
):
    """Analyze impact of code changes using CCG."""
    cwd = os.path.abspath(path)

    success = run_sync(_impact_async(target, analysis_type.value, max_depth, cwd))

    if not success:
        raise typer.Exit(1)


@graph_app.command("stats")
def graph_stats(
    path: str = typer.Option(".", "--path", "-p", help="Path to codebase"),
):
    """Show graph statistics."""
    cwd = os.path.abspath(path)

    success = run_sync(_stats_async(cwd))

    if not success:
        raise typer.Exit(1)


@graph_app.command("viz")
def graph_viz(
    level: str = typer.Option(
        "package", "--level", help="Visualization level: package, module, or class"
    ),
    path: str = typer.Option(".", "--path", "-p", help="Path to codebase"),
    package: Optional[str] = typer.Option(
        None, "--package", help="module level: the package to look inside (e.g. victor/agent)"
    ),
    module: Optional[str] = typer.Option(
        None, "--module", help="class level: the module file (repo-relative path)"
    ),
    top: int = typer.Option(12, "--top", min=4, max=40, help="How many nodes to include"),
    out: Optional[Path] = typer.Option(
        None, "--out", help="Output .mmd path (default: .victor/graph-viz-<level>.mmd)"
    ),
):
    """Render coupling visualizations from the indexed graph (mermaid)."""
    from victor.core.graph_rag import visualize

    root_path = Path(path).resolve()
    db_path = get_project_paths(root_path).project_victor_dir / "project.db"
    if not db_path.exists():
        console.print(
            f"[red]Error:[/red] No project graph at {db_path} — run 'victor index graph index' first"
        )
        raise typer.Exit(1)

    out_path = out or (root_path / ".victor" / f"graph-viz-{level}.mmd")
    if level == "package":
        result = visualize.render(
            visualize.package_coupling_mermaid(db_path, top_packages=top), out_path
        )
    elif level == "module":
        if not package:
            console.print("[red]Error:[/red] --level module requires --package")
            raise typer.Exit(1)
        result = visualize.render(
            visualize.module_coupling_mermaid(db_path, package, top_modules=top), out_path
        )
    elif level == "class":
        if not module:
            console.print("[red]Error:[/red] --level class requires --module")
            raise typer.Exit(1)
        result = visualize.render(
            visualize.class_graph_mermaid(db_path, module, top_symbols=top), out_path
        )
    else:
        console.print(f"[red]Error:[/red] Unknown level '{level}' (package|module|class)")
        raise typer.Exit(1)

    console.print(f"[green]✓ {level} view:[/green] {result.mmd_path}")
    if result.svg_path:
        console.print(f"[green]✓ rendered:[/green] {result.svg_path}")
    else:
        console.print("[dim]mmdc not found on PATH — .mmd written only[/dim]")


@graph_app.command("export")
def graph_export(
    output: str = typer.Option("graph.json", "--output", "-o", help="Output file"),
    format: str = typer.Option("json", "--format", "-f", help="Export format"),
    path: str = typer.Option(".", "--path", "-p", help="Path to codebase"),
):
    """Export graph to file (DOT or JSON)."""
    cwd = os.path.abspath(path)

    success = run_sync(_export_async(cwd, output, format))

    if not success:
        raise typer.Exit(1)


async def _init_context_async(
    path: str,
    task: Optional[str],
    max_symbols: int,
    force: bool,
) -> bool:
    """Generate graph-enhanced init.md.

    Args:
        path: Path to codebase root
        task: Optional task description for context relevance
        max_symbols: Maximum symbols to include
        force: Force overwrite existing file

    Returns:
        True if successful
    """
    from victor.context.project_context import init_victor_md_with_graph

    root_path = Path(path).resolve()

    if not root_path.is_dir():
        console.print(f"[red]Error:[/red] Path '{path}' is not a directory")
        return False

    console.print(f"[dim]Generating graph-enhanced init.md for: {root_path}[/dim]")

    # Check if graph exists
    graph_store = create_graph_store("auto", root_path)
    await graph_store.initialize()

    stats = await graph_store.stats()
    node_count = stats.get("node_count", stats.get("nodes", 0))

    if node_count == 0:
        console.print("[yellow]Warning:[/yellow] No graph data found")
        console.print("[dim]Run 'victor graph index' first to build the graph[/dim]")
        console.print("[dim]Proceeding with standard init.md generation...[/dim]")

    await graph_store.close()

    # Generate init.md with graph context
    result_path = await init_victor_md_with_graph(
        root_path=root_path,
        force=force,
        task=task,
        max_symbols=max_symbols,
    )

    if result_path:
        console.print(f"[green]✓ Created {result_path}[/green]")
        if node_count > 0:
            console.print(f"[dim]  Included graph context from {node_count} nodes[/dim]")
        return True
    else:
        console.print("[yellow]init.md already exists[/yellow]")
        console.print("[dim]Use --force to overwrite[/dim]")
        return False


def _default_graph_watch_pid_file(project_root: Path) -> Path:
    """Return the default graph-watch PID file for a project root."""
    paths = get_project_paths(project_root)
    return paths.project_victor_dir / "graph-watch.pid"


def _default_graph_watch_lock_file(project_root: Path) -> Path:
    """Return the startup lock file for a project-scoped graph watcher."""
    paths = get_project_paths(project_root)
    return paths.project_victor_dir / "graph-watch.lock"


def _write_graph_watch_manifest(
    project_root: Path,
    state: GraphWatchDaemonState,
    *,
    enable_ccg: Optional[bool] = None,
    build_now: Optional[bool] = None,
    poll_interval: Optional[float] = None,
    debounce_seconds: Optional[float] = None,
    min_refresh_interval: Optional[float] = None,
    owner: Optional[str] = None,
    last_refresh: Optional[dict[str, Any]] = None,
    manifest_file: Optional[Path] = None,
) -> Path:
    """Persist project-scoped graph watcher state for other sessions."""
    root_path = project_root.resolve()
    resolved_manifest_file = manifest_file or _default_graph_watch_manifest_file(root_path)
    resolved_manifest_file.parent.mkdir(parents=True, exist_ok=True)

    payload: dict[str, object] = {}
    if resolved_manifest_file.exists():
        try:
            existing_payload = json.loads(resolved_manifest_file.read_text(encoding="utf-8"))
            if isinstance(existing_payload, dict):
                payload.update(existing_payload)
        except (OSError, json.JSONDecodeError):
            payload = {}

    payload.update(
        {
            "project_root": str(root_path),
            "pid_file": str(state.pid_file),
            "lock_file": str(_default_graph_watch_lock_file(root_path)),
            "running": state.running,
            "pid": state.pid,
            "started": state.started,
            "stopped": state.stopped,
            "stale_pid_file": state.stale_pid_file,
            "stale_pid_removed": state.stale_pid_removed,
            "updated_at": time.time(),
        }
    )
    if enable_ccg is not None:
        payload["enable_ccg"] = enable_ccg
    if build_now is not None:
        payload["build_now"] = build_now
    if poll_interval is not None:
        payload["poll_interval"] = poll_interval
    if debounce_seconds is not None:
        payload["debounce_seconds"] = debounce_seconds
    if min_refresh_interval is not None:
        payload["min_refresh_interval"] = min_refresh_interval
    if owner is not None:
        payload["owner"] = owner
    if last_refresh is not None:
        payload["last_refresh"] = last_refresh

    resolved_manifest_file.write_text(
        json.dumps(payload, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    return resolved_manifest_file


def _read_graph_watch_manifest(project_root: Path) -> Optional[dict[str, Any]]:
    """Load the graph watch manifest for a project if it exists."""
    manifest_file = _default_graph_watch_manifest_file(project_root.resolve())
    if not manifest_file.exists():
        return None
    try:
        payload = json.loads(manifest_file.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return payload if isinstance(payload, dict) else None


def _record_graph_watch_refresh(project_root: Path, stats: Any) -> Path:
    """Persist the latest incremental refresh health for graph watch status."""
    root_path = project_root.resolve()
    state = _inspect_graph_watch_daemon(
        _default_graph_watch_pid_file(root_path), remove_stale=False
    )
    return _write_graph_watch_manifest(
        root_path,
        state,
        last_refresh={
            "changed": getattr(stats, "files_processed", 0),
            "deleted": getattr(stats, "files_deleted", 0),
            "unchanged": getattr(stats, "files_unchanged", 0),
            "errors": getattr(stats, "error_count", 0),
            "duration_seconds": getattr(stats, "processing_time_seconds", 0.0),
            "completed_at": time.time(),
            "precise_index_outcomes": dict(getattr(stats, "precise_index_outcomes", None) or {}),
            "precise_index_skipped": getattr(stats, "precise_index_skipped", ""),
        },
    )


def _record_graph_watch_refresh_failure(project_root: Path, exc: Exception) -> Path:
    """Persist the latest incremental refresh failure for graph watch status."""
    from victor.core.indexing.graph_manager import classify_refresh_error

    root_path = project_root.resolve()
    state = _inspect_graph_watch_daemon(
        _default_graph_watch_pid_file(root_path), remove_stale=False
    )
    failure = classify_refresh_error(exc)
    return _write_graph_watch_manifest(
        root_path,
        state,
        last_refresh={
            "changed": 0,
            "deleted": 0,
            "unchanged": 0,
            "errors": 1,
            "duration_seconds": 0.0,
            "completed_at": time.time(),
            "last_error": str(exc),
            "error_type": type(exc).__name__,
            "error_code": failure.get("error_code"),
            "error_category": failure.get("category"),
            "recoverable": failure.get("recoverable"),
            "severity": failure.get("severity"),
            "retry_delay_seconds": failure.get("retry_delay_seconds"),
            "operator_guidance": failure.get("operator_guidance"),
        },
    )


def summarize_graph_watch_startup(
    project_root: Path,
    state: GraphWatchDaemonState,
    *,
    manifest: Optional[dict[str, Any]] = None,
) -> list[str]:
    """Return concise startup messages describing project graph watch state."""
    root_path = project_root.resolve()
    active_manifest = manifest if manifest is not None else _read_graph_watch_manifest(root_path)
    messages: list[str] = []

    if state.stale_pid_removed:
        messages.append("Recovered stale graph watch state before chat startup.")

    if state.running and state.pid is not None:
        if state.started:
            messages.append(f"Graph watch daemon started for this project (PID {state.pid}).")
        else:
            messages.append(f"Graph watch daemon active for this project (PID {state.pid}).")

    if active_manifest and isinstance(active_manifest.get("last_refresh"), dict):
        last_refresh = active_manifest["last_refresh"]
        refresh_label = "Previous refresh" if state.started else "Last refresh"
        messages.append(
            f"{refresh_label}: "
            f"changed={last_refresh.get('changed', 0)}, "
            f"deleted={last_refresh.get('deleted', 0)}, "
            f"unchanged={last_refresh.get('unchanged', 0)}, "
            f"errors={last_refresh.get('errors', 0)}, "
            f"duration={float(last_refresh.get('duration_seconds', 0.0)):.2f}s."
        )

    return messages


def summarize_graph_watch_health(manifest: Optional[dict[str, Any]]) -> tuple[str, str]:
    """Return a compact status-bar summary for graph watch health."""
    if not isinstance(manifest, dict):
        return "Graph: off", "inactive"

    running = bool(manifest.get("running"))
    stale_pid_file = bool(manifest.get("stale_pid_file"))
    last_refresh = manifest.get("last_refresh")

    if stale_pid_file and not running:
        return "Graph: stale", "warning"
    if not running:
        return "Graph: off", "inactive"
    if not isinstance(last_refresh, dict):
        return "Graph: starting", "active"

    changed = int(last_refresh.get("changed", 0) or 0)
    deleted = int(last_refresh.get("deleted", 0) or 0)
    unchanged = int(last_refresh.get("unchanged", 0) or 0)
    errors = int(last_refresh.get("errors", 0) or 0)

    if errors > 0:
        retry_delay_seconds = last_refresh.get("retry_delay_seconds")
        if isinstance(retry_delay_seconds, (int, float)) and retry_delay_seconds > 0:
            return f"Graph: retry {int(round(float(retry_delay_seconds)))}s", "warning"
        return f"Graph: err {errors} c{changed} d{deleted}", "warning"
    return f"Graph: ok c{changed} d{deleted} u{unchanged}", "active"


def _graph_watch_lock_is_stale(lock_file: Path, stale_after_seconds: float) -> bool:
    """Return True when a graph-watch startup lock is old enough to reap."""
    try:
        return (time.time() - lock_file.stat().st_mtime) > stale_after_seconds
    except OSError:
        return False


@contextmanager
def _acquire_graph_watch_startup_lock(
    project_root: Path,
    *,
    lock_file: Optional[Path] = None,
    timeout_seconds: float = 5.0,
    poll_interval: float = 0.05,
    stale_after_seconds: float = 30.0,
) -> Iterator[Path]:
    """Acquire a project-scoped startup lock for graph watcher daemon changes."""
    resolved_lock_file = lock_file or _default_graph_watch_lock_file(project_root)
    resolved_lock_file.parent.mkdir(parents=True, exist_ok=True)

    deadline = time.monotonic() + timeout_seconds
    payload = json.dumps({"pid": os.getpid(), "acquired_at": time.time()})

    while True:
        try:
            fd = os.open(
                resolved_lock_file,
                os.O_CREAT | os.O_EXCL | os.O_WRONLY,
                0o644,
            )
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                handle.write(payload)
            break
        except FileExistsError:
            if _graph_watch_lock_is_stale(resolved_lock_file, stale_after_seconds):
                with suppress(FileNotFoundError):
                    resolved_lock_file.unlink()
                continue
            if time.monotonic() >= deadline:
                raise TimeoutError(
                    f"Timed out waiting for graph watch startup lock: {resolved_lock_file}"
                )
            time.sleep(poll_interval)

    try:
        yield resolved_lock_file
    finally:
        with suppress(FileNotFoundError):
            resolved_lock_file.unlink()


def _resolve_graph_watch_pid_file(project_root: Path, pid_file: Optional[Path]) -> Path:
    """Resolve an explicit or default PID file for graph watching."""
    return pid_file if pid_file is not None else _default_graph_watch_pid_file(project_root)


def _inspect_graph_watch_daemon(
    pid_file: Path,
    *,
    remove_stale: bool = False,
) -> GraphWatchDaemonState:
    """Inspect the daemon state represented by a PID file."""
    state = GraphWatchDaemonState(pid_file=pid_file)
    if not pid_file.exists():
        return state

    try:
        pid = int(pid_file.read_text(encoding="utf-8").strip())
    except (OSError, ValueError):
        state.stale_pid_file = True
        if remove_stale:
            with suppress(FileNotFoundError):
                pid_file.unlink()
            state.stale_pid_removed = True
        return state

    state.pid = pid
    try:
        os.kill(pid, 0)
        state.running = True
    except PermissionError:
        state.running = True
    except ProcessLookupError:
        state.stale_pid_file = True
        if remove_stale:
            with suppress(FileNotFoundError):
                pid_file.unlink()
            state.stale_pid_removed = True

    return state


async def _watch_async(
    path: str,
    enable_ccg: bool,
    poll_interval: float,
    debounce_seconds: float,
    min_refresh_interval: float,
    build_now: bool,
) -> bool:
    """Run foreground graph watching until interrupted."""
    from victor.core.indexing.graph_manager import GraphManager
    from victor.core.indexing.watcher_initializer import stop_file_watchers

    root_path = Path(path).resolve()
    if not root_path.is_dir():
        console.print(f"[red]Error:[/red] Path '{path}' is not a directory")
        return False

    manager = GraphManager.get_instance()

    def _on_refresh_complete(refreshed_root: Path, stats: Any) -> None:
        _record_graph_watch_refresh(refreshed_root, stats)

    def _on_refresh_error(refreshed_root: Path, exc: Exception) -> None:
        _record_graph_watch_refresh_failure(refreshed_root, exc)

    initial_stats = await manager.ensure_background_refresh(
        root_path,
        enable_ccg=enable_ccg,
        poll_interval_seconds=poll_interval,
        debounce_seconds=debounce_seconds,
        min_refresh_interval_seconds=min_refresh_interval,
        build_now=build_now,
        on_refresh_complete=_on_refresh_complete,
        on_refresh_error=_on_refresh_error,
    )

    if initial_stats is not None:
        console.print(
            "[dim]Initial graph refresh: "
            f"{initial_stats.files_processed} changed, "
            f"{initial_stats.files_deleted} deleted, "
            f"{initial_stats.files_unchanged} unchanged[/dim]"
        )

    console.print(f"[green]Watching graph updates for {root_path}[/green]")
    console.print("[dim]Press Ctrl+C to stop[/dim]")

    stop_event = asyncio.Event()
    loop = asyncio.get_running_loop()

    def _request_stop() -> None:
        stop_event.set()

    for handled_signal in (signal.SIGINT, signal.SIGTERM):
        with suppress(NotImplementedError):
            loop.add_signal_handler(handled_signal, _request_stop)

    try:
        await stop_event.wait()
    except KeyboardInterrupt:
        stop_event.set()
    finally:
        await manager.stop_background_refresh(root_path)
        await stop_file_watchers([root_path])
        for handled_signal in (signal.SIGINT, signal.SIGTERM):
            with suppress(NotImplementedError):
                loop.remove_signal_handler(handled_signal)

    return True


def _spawn_watch_daemon(
    pid_file: Path,
    path: str,
    enable_ccg: bool,
    poll_interval: float,
    debounce_seconds: float,
    min_refresh_interval: float,
    build_now: bool,
) -> int:
    """Spawn the graph watcher in a fresh interpreter.

    The chat process imports optional native vector stores such as LanceDB before
    starting the graph watcher. LanceDB is not fork-safe, so daemon startup must
    use subprocess spawn/exec semantics rather than os.fork().
    """
    log_file = pid_file.with_suffix(".log")
    command = [
        sys.executable,
        "-m",
        "victor.ui.cli",
        "graph",
        "watch",
        "start",
        "--path",
        path,
        "--foreground-daemon",
        "--poll-interval",
        str(poll_interval),
        "--debounce",
        str(debounce_seconds),
        "--min-refresh-interval",
        str(min_refresh_interval),
        "--ccg" if enable_ccg else "--no-ccg",
        "--build-now" if build_now else "--no-build-now",
    ]

    with log_file.open("a", buffering=1, encoding="utf-8") as output:
        process = subprocess.Popen(
            command,
            cwd=path,
            stdin=subprocess.DEVNULL,
            stdout=output,
            stderr=subprocess.STDOUT,
            start_new_session=True,
            close_fds=True,
        )

    pid_file.write_text(str(process.pid), encoding="utf-8")
    return int(process.pid)


def ensure_graph_watch_daemon(
    project_root: Path,
    *,
    enable_ccg: bool,
    build_now: bool = False,
    pid_file: Optional[Path] = None,
    poll_interval: float = 1.0,
    debounce_seconds: float = 0.3,
    min_refresh_interval: float = 30.0,
    owner: str = "explicit",
) -> GraphWatchDaemonState:
    """Ensure a background graph watcher daemon exists for a project."""
    root_path = project_root.resolve()
    resolved_pid_file = _resolve_graph_watch_pid_file(root_path, pid_file)
    resolved_pid_file.parent.mkdir(parents=True, exist_ok=True)
    with _acquire_graph_watch_startup_lock(root_path):
        state = _inspect_graph_watch_daemon(resolved_pid_file, remove_stale=True)
        if state.running:
            _write_graph_watch_manifest(
                root_path,
                state,
                enable_ccg=enable_ccg,
                build_now=build_now,
                poll_interval=poll_interval,
                debounce_seconds=debounce_seconds,
                min_refresh_interval=min_refresh_interval,
                owner=owner,
            )
            return state

        pid = _spawn_watch_daemon(
            resolved_pid_file,
            str(root_path),
            enable_ccg,
            poll_interval,
            debounce_seconds,
            min_refresh_interval,
            build_now,
        )
        state = GraphWatchDaemonState(
            pid_file=resolved_pid_file,
            running=True,
            pid=pid,
            started=True,
            stale_pid_removed=state.stale_pid_removed,
        )
        _write_graph_watch_manifest(
            root_path,
            state,
            enable_ccg=enable_ccg,
            build_now=build_now,
            poll_interval=poll_interval,
            debounce_seconds=debounce_seconds,
            min_refresh_interval=min_refresh_interval,
            owner=owner,
        )
        return state


def stop_graph_watch_daemon(
    project_root: Path,
    *,
    pid_file: Optional[Path] = None,
) -> GraphWatchDaemonState:
    """Stop the background graph watcher daemon for a project."""
    root_path = project_root.resolve()
    resolved_pid_file = _resolve_graph_watch_pid_file(root_path, pid_file)
    with _acquire_graph_watch_startup_lock(root_path):
        state = _inspect_graph_watch_daemon(resolved_pid_file, remove_stale=False)

        if state.running and state.pid is not None:
            os.kill(state.pid, signal.SIGTERM)
            with suppress(FileNotFoundError):
                resolved_pid_file.unlink()
            state.running = False
            state.stopped = True
            _write_graph_watch_manifest(root_path, state)
            return state

        if state.stale_pid_file:
            with suppress(FileNotFoundError):
                resolved_pid_file.unlink()
            state.stale_pid_removed = True

        _write_graph_watch_manifest(root_path, state)
        return state


@watch_app.command("start")
def graph_watch_start(
    path: str = typer.Option(".", "--path", "-p", help="Path to codebase root"),
    enable_ccg: bool = typer.Option(True, "--ccg/--no-ccg", help="Build Code Context Graph"),
    daemon: bool = typer.Option(False, "--daemon", help="Run watcher as background daemon"),
    foreground_daemon: bool = typer.Option(
        False,
        "--foreground-daemon",
        help="Internal: run daemon worker in the current process",
        hidden=True,
    ),
    pid_file: Optional[Path] = typer.Option(None, "--pid-file", help="PID file for daemon mode"),
    poll_interval: float = typer.Option(
        1.0, "--poll-interval", help="File watcher poll interval in seconds", min=0.1
    ),
    debounce_seconds: float = typer.Option(
        0.3, "--debounce", help="Debounce window before incremental refresh", min=0.0
    ),
    min_refresh_interval: float = typer.Option(
        30.0,
        "--min-refresh-interval",
        help="Minimum seconds between successful graph refresh passes",
        min=0.0,
    ),
    build_now: bool = typer.Option(
        True,
        "--build-now/--no-build-now",
        help="Run one incremental refresh immediately on startup",
    ),
):
    """Watch a project and keep its persisted graph updated incrementally."""
    root_path = Path(path).resolve()

    if foreground_daemon is True:
        success = run_sync(
            _watch_async(
                str(root_path),
                enable_ccg,
                poll_interval,
                debounce_seconds,
                min_refresh_interval,
                build_now,
            )
        )
        if not success:
            raise typer.Exit(1)
        return

    if daemon is True:
        try:
            state = ensure_graph_watch_daemon(
                root_path,
                enable_ccg=enable_ccg,
                build_now=build_now,
                pid_file=pid_file,
                poll_interval=poll_interval,
                debounce_seconds=debounce_seconds,
                min_refresh_interval=min_refresh_interval,
                owner="explicit",
            )
        except (OSError, TimeoutError) as exc:
            console.print(f"[red]Failed to start graph watcher: {exc}[/]")
            raise typer.Exit(1)

        if state.stale_pid_removed:
            console.print("[dim]Recovered stale PID file before starting watcher[/]")
        if state.started and state.pid is not None:
            console.print(f"[green]Graph watcher started (PID {state.pid})[/]")
            console.print(f"[dim]PID file: {state.pid_file}[/]")
        elif state.running and state.pid is not None:
            console.print(f"[yellow]Graph watcher already running (PID {state.pid})[/]")
        return

    success = run_sync(
        _watch_async(
            str(root_path),
            enable_ccg,
            poll_interval,
            debounce_seconds,
            min_refresh_interval,
            build_now,
        )
    )
    if not success:
        raise typer.Exit(1)


@watch_app.command("stop")
def graph_watch_stop(
    path: str = typer.Option(".", "--path", "-p", help="Path to codebase root"),
    pid_file: Optional[Path] = typer.Option(None, "--pid-file", help="PID file for daemon mode"),
):
    """Stop the graph watcher daemon for a project."""
    root_path = Path(path).resolve()
    try:
        state = stop_graph_watch_daemon(root_path, pid_file=pid_file)
    except TimeoutError as exc:
        console.print(f"[red]Failed to stop graph watcher: {exc}[/]")
        raise typer.Exit(1)

    if state.stopped and state.pid is not None:
        console.print(f"[green]Graph watcher stopped (PID {state.pid})[/]")
        return
    if state.stale_pid_removed:
        console.print("[yellow]Graph watcher was not running (stale PID file removed)[/]")
        return

    console.print("[yellow]Graph watcher is not running (no PID file)[/]")
    raise typer.Exit(0)


@watch_app.command("status")
def graph_watch_status(
    path: str = typer.Option(".", "--path", "-p", help="Path to codebase root"),
    pid_file: Optional[Path] = typer.Option(None, "--pid-file", help="PID file for daemon mode"),
):
    """Show graph watcher daemon status for a project."""
    root_path = Path(path).resolve()
    resolved_pid_file = _resolve_graph_watch_pid_file(root_path, pid_file)
    state = _inspect_graph_watch_daemon(resolved_pid_file, remove_stale=False)
    manifest = _read_graph_watch_manifest(root_path)

    console.print(f"\n[green]Graph Watcher Status:[/green] {root_path}\n")
    table = Table(show_header=False)
    table.add_column("Field", style="cyan")
    table.add_column("Value", style="green")
    if state.running:
        status_label = "running"
    elif state.stale_pid_file:
        status_label = "stale PID file"
    else:
        status_label = "not running"
    table.add_row("State", status_label)
    table.add_row("Running", "yes" if state.running else "no")
    table.add_row("PID file", str(resolved_pid_file))
    table.add_row("Manifest file", str(_default_graph_watch_manifest_file(root_path)))
    table.add_row("Lock file", str(_default_graph_watch_lock_file(root_path)))
    table.add_row("Log file", str(resolved_pid_file.with_suffix(".log")))
    if manifest and isinstance(manifest.get("owner"), str):
        table.add_row("Owner", str(manifest["owner"]))
    if state.pid is not None:
        table.add_row("PID", str(state.pid))
    if manifest and isinstance(manifest.get("last_refresh"), dict):
        last_refresh = manifest["last_refresh"]
        completed_at = last_refresh.get("completed_at")
        if isinstance(completed_at, (int, float)):
            completed_at_value = datetime.fromtimestamp(completed_at).isoformat(
                sep=" ", timespec="seconds"
            )
        else:
            completed_at_value = "unknown"
        table.add_row("Last refresh", completed_at_value)
        table.add_row(
            "Refresh counts",
            (
                f"changed={last_refresh.get('changed', 0)}, "
                f"deleted={last_refresh.get('deleted', 0)}, "
                f"unchanged={last_refresh.get('unchanged', 0)}"
            ),
        )
        table.add_row("Refresh errors", str(last_refresh.get("errors", 0)))
        precise_outcomes = last_refresh.get("precise_index_outcomes")
        if isinstance(precise_outcomes, dict) and precise_outcomes:
            for provider in sorted(precise_outcomes):
                table.add_row(f"Precise {provider}", escape(str(precise_outcomes[provider])))
        if (
            isinstance(last_refresh.get("precise_index_skipped"), str)
            and last_refresh["precise_index_skipped"].strip()
        ):
            table.add_row("Precise skipped", escape(str(last_refresh["precise_index_skipped"])))
        duration_seconds = last_refresh.get("duration_seconds")
        if isinstance(duration_seconds, (int, float)):
            table.add_row("Refresh duration", f"{duration_seconds:.2f}s")
        last_error = last_refresh.get("last_error")
        if isinstance(last_error, str) and last_error.strip():
            error_type = last_refresh.get("error_type")
            if isinstance(error_type, str) and error_type.strip():
                table.add_row("Last error", f"{error_type}: {last_error}")
            else:
                table.add_row("Last error", last_error)
        error_category = last_refresh.get("error_category")
        if isinstance(error_category, str) and error_category.strip():
            table.add_row("Error category", error_category)
        recoverable = last_refresh.get("recoverable")
        if isinstance(recoverable, bool):
            table.add_row("Recoverable", "yes" if recoverable else "no")
        retry_delay_seconds = last_refresh.get("retry_delay_seconds")
        if isinstance(retry_delay_seconds, (int, float)) and retry_delay_seconds > 0:
            table.add_row("Retry backoff", f"{retry_delay_seconds:.2f}s")
        operator_guidance = last_refresh.get("operator_guidance")
        if isinstance(operator_guidance, str) and operator_guidance.strip():
            table.add_row("Operator guidance", operator_guidance)
    console.print(table)


@graph_app.command("init-context")
def graph_init_context(
    path: str = typer.Option(".", "--path", "-p", help="Path to codebase root"),
    task: Optional[str] = typer.Option(None, "--task", "-t", help="Task description for relevance"),
    max_symbols: int = typer.Option(
        50, "--symbols", "-s", help="Max symbols to include", min=10, max=200
    ),
    force: bool = typer.Option(False, "--force", "-f", help="Overwrite existing file"),
):
    """Generate graph-enhanced init.md with symbol context."""
    cwd = os.path.abspath(path)

    start_time = time.time()
    success = run_sync(_init_context_async(cwd, task, max_symbols, force))
    elapsed = time.time() - start_time

    if success:
        console.print(f"[green]✓ Complete in {elapsed:.1f}s[/green]")
    else:
        raise typer.Exit(1)


@graph_app.command("similar")
def graph_similar(
    path: str = typer.Option(".", "--path", "-p", help="Path to codebase root"),
    threshold: float = typer.Option(
        0.90, "--threshold", "-t", min=0.5, max=1.0, help="Cosine similarity threshold"
    ),
    top_k: Optional[int] = typer.Option(
        None,
        "--neighbors",
        "-k",
        min=1,
        help="Cap neighbours kept per symbol (default: every match above the threshold)",
    ),
    limit: int = typer.Option(20, "--limit", "-l", min=1, max=200, help="Max families to show"),
    same_file: bool = typer.Option(
        False, "--same-file", help="Include same-file near-duplicates (default: cross-file only)"
    ),
    scope: Optional[str] = typer.Option(
        None, "--scope", help="Limit the scan to a file-path prefix (e.g. victor/ or verticals/)"
    ),
    include_tests: bool = typer.Option(
        False, "--include-tests", help="Scan test trees too (default: source files only)"
    ),
    as_json: bool = typer.Option(False, "--json", help="Emit machine-readable JSON"),
    mode: str = typer.Option(
        "semantic",
        "--mode",
        help=(
            "semantic: embedding similarity of names/signatures/docstrings. "
            "structural: function bodies normalised with SCIP symbols when available "
            "(exact / template / near tiers). body: pinned local function-body vectors. "
            "tokens: pinned local jscpd fragments. hybrid: independent source channels. "
            "callee: SCIP resolved-callee-set fingerprints + zero-read dead twins"
        ),
    ),
    scip_index: Optional[Path] = typer.Option(
        None,
        "--scip-index",
        help="Callee mode: explicit SCIP dump path (default: newest .victor/precise/*.scip)",
    ),
    min_nodes: int = typer.Option(
        40, "--min-nodes", min=5, help="Structural mode: skip bodies with fewer AST tokens"
    ),
    near_threshold: float = typer.Option(
        0.8,
        "--near-threshold",
        min=0.3,
        max=1.0,
        help="Structural mode: Jaccard threshold for the selected near metric",
    ),
    ast_metric: str = typer.Option(
        "shingle",
        "--ast-metric",
        help="Structural near metric: shingle or subtree (exact Jaccard join)",
    ),
    language: Optional[list[str]] = typer.Option(
        None, "--language", help="Structural language filter; repeat for multiple languages"
    ),
    cross_language: bool = typer.Option(
        False,
        "--cross-language",
        help="Experimental: compare portable operation shapes across automatically detected languages and show FFI binding evidence",
    ),
    include_docs: bool = typer.Option(
        False, "--include-docs", help="Include typed Markdown code fences in source analysis"
    ),
    body_model: str = typer.Option(
        "BAAI/bge-small-en-v1.5",
        "--body-model",
        help="Pinned local Hub model for body analysis; no downloads",
    ),
    body_revision: str = typer.Option(
        "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a",
        "--body-revision",
        help="Immutable 40-hex model revision",
    ),
    body_dimension: int = typer.Option(384, "--body-dimension", min=1, max=65536),
    body_max_tokens: int = typer.Option(512, "--body-max-tokens", min=8, max=32768),
    body_cache: Optional[Path] = typer.Option(
        None,
        "--body-cache",
        help="Optional derived body-vector SQLite cache; separate from summary vectors",
    ),
    body_scope: str = typer.Option(
        "all", "--body-scope", help="Body candidate language scope: all, same or cross"
    ),
    jscpd_binary: str = typer.Option(
        "jscpd", "--jscpd-binary", help="Locally installed jscpd 5.4.2; never invokes npx"
    ),
    min_tokens: int = typer.Option(
        300, "--min-tokens", min=1, help="Token mode: minimum fragment tokens"
    ),
    token_min_lines: int = typer.Option(3, "--token-min-lines", min=0),
    rename_tokens: bool = typer.Option(
        False,
        "--rename-tokens",
        help="Token mode: normalize identifiers; review as lexical patterns",
    ),
    token_memory_mib: Optional[int] = typer.Option(
        None,
        "--token-memory-mib",
        min=32,
        max=8192,
        help="Token backend RSS budget in MiB (default: 768); applies to every native pass",
    ),
    token_max_file_bytes: Optional[int] = typer.Option(
        None,
        "--token-max-file-bytes",
        min=1,
        max=134217728,
        help="Token source file byte bound (default: 1000000); oversize inputs fail coverage",
    ),
    token_timeout: float = typer.Option(
        60,
        "--token-timeout",
        min=0.1,
        max=300,
        help="Shared token-backend deadline in seconds, including coverage controls",
    ),
    token_exclude: Optional[list[str]] = typer.Option(
        None,
        "--token-exclude",
        help=(
            "Token mode: root-relative POSIX exclusion glob; repeat; * stays in one directory, "
            "** spans directories (dir/** for a subtree); recorded in copy profiles"
        ),
    ),
    baseline: Optional[Path] = typer.Option(
        None, "--baseline", help="Token mode: compare a compatible copy-count baseline"
    ),
    write_baseline: Optional[Path] = typer.Option(
        None,
        "--write-baseline",
        help="Token mode: explicitly create/update a complete-scan baseline",
    ),
    changed_file: Optional[list[str]] = typer.Option(
        None,
        "--changed-file",
        help="Token baseline: attribute count increases to these files; repeat as needed",
    ),
    fail_on_new: bool = typer.Option(
        False,
        "--fail-on-new",
        help="Token baseline: exit 1 for new copy pairs touching the selected files",
    ),
    as_sarif: bool = typer.Option(
        False, "--sarif", help="Emit SARIF 2.1.0 with channel evidence and coverage status"
    ),
):
    """Find similarity candidates for review; no mode proves equivalence.

    ``--mode semantic`` (default) reads the embedding store produced by
    ``victor graph index --embeddings`` and reports families whose
    names/docstrings/signatures are similar ACROSS files. Bodies are not embedded.
    ``--mode structural`` compares function bodies instead: locals renamed,
    constants typed, callees refined through SCIP when available, so it finds
    copies whose variable names, constants or a few statements drifted.
    ``body`` embeds complete function-source windows using local pinned weights;
    ``tokens`` uses a local pinned jscpd executable; ``hybrid`` returns independent
    channels. No score proves behavior. Source and graph data are read-only;
    ``--body-cache`` explicitly enables a separate derived vector cache.
    Token baselines require a complete scan. ``--write-baseline`` explicitly
    publishes a separate count artifact; comparison never updates it.
    """
    if mode not in ("semantic", "structural", "body", "tokens", "hybrid", "callee"):
        console.print(
            f"[red]Unknown --mode {mode!r}; use semantic, structural, body, tokens, hybrid or callee[/red]"
        )
        raise typer.Exit(2)
    if mode == "callee":
        from victor.core.graph_rag.callee_clones import (
            callee_families,
            dead_twin_definitions,
            load_scip_documents,
        )

        source_root = Path(os.path.abspath(path))
        candidates = (
            sorted(
                (source_root / ".victor" / "precise").glob("*.scip"),
                key=lambda p: p.stat().st_size,
                reverse=True,
            )
            if (source_root / ".victor" / "precise").is_dir()
            else []
        )
        if scip_index is not None:
            candidates.insert(0, Path(scip_index))
        if not candidates:
            console.print(
                "[red]--mode callee requires a SCIP dump: none found under "
                ".victor/precise/ (run [cyan]victor index graph index --precise[/cyan] "
                "or pass --scip-index PATH)[/red]",
                markup=False,
            )
            raise typer.Exit(2)
        reader = load_scip_documents(candidates[0])
        if reader is None:
            console.print(f"[red]Cannot read SCIP dump {candidates[0]}[/red]", markup=False)
            raise typer.Exit(2)
        console.print(f"Callee fingerprints over {candidates[0].name}", markup=False)
        families, _sites = callee_families(reader, max_families=limit)
        twins = dead_twin_definitions(reader)
        if not families and not twins:
            console.print(
                "[yellow]This dump is degenerate for callee analysis: it carries "
                "neither symbol roles nor multi-line ranges (scip-python's format). "
                "Definition sites cannot be distinguished from references — use a "
                "role-bearing emitter (rust-analyzer SCIP, scip-typescript) or the "
                "structural mode for this language.[/yellow]",
                markup=False,
            )
            return
        exact = sum(1 for f in families if f.jaccard == 1.0)
        console.print(
            f"families {len(families)} (exact {exact}) · zero-read definitions "
            f"{len(twins)} · review candidates only — no score proves behavior",
            markup=False,
        )
        console.print()
        for family in families:
            console.print(
                f"── callee-family (refs {family.fingerprint_size}; jaccard "
                f"{family.jaccard:.2f}; {len(family.members)} members)",
                markup=False,
            )
            for member in family.members[:8]:
                console.print(
                    f"   {member.document}:{member.start_line} {member.symbol}",
                    markup=False,
                )
            if len(family.members) > 8:
                console.print(f"   … +{len(family.members) - 8} more", markup=False)
        if twins:
            console.print("── zero-read definitions (dead-twin candidates)", markup=False)
            for twin in twins[:20]:
                sites = ", ".join(f"{d}:{ln}" for d, ln in twin.definitions[:3])
                console.print(f"   {twin.symbol}  [{sites}]", markup=False)
        return
    copy_workflow = any(
        (
            baseline is not None,
            write_baseline is not None,
            changed_file is not None,
            fail_on_new,
        )
    ) or (as_sarif and mode == "tokens")
    if as_json and as_sarif:
        console.print("Choose --json or --sarif", markup=False)
        raise typer.Exit(2)
    token_limits = (
        token_memory_mib is not None or token_max_file_bytes is not None or token_timeout != 60
    )
    if (token_limits and mode not in {"tokens", "hybrid"}) or (
        token_exclude is not None and mode != "tokens"
    ):
        console.print(
            "Token limits require tokens/hybrid mode; token exclusions require --mode tokens",
            markup=False,
        )
        raise typer.Exit(2)
    if copy_workflow:
        problem = None
        if mode != "tokens":
            problem = "Copy baselines and changed-file gates require --mode tokens"
        elif (changed_file is not None or fail_on_new) and baseline is None:
            problem = "--changed-file and --fail-on-new require --baseline"
        elif write_baseline is not None and (
            baseline is not None or changed_file is not None or fail_on_new
        ):
            problem = "Use --write-baseline separately from comparison or gating"
        if problem is not None:
            console.print(problem, markup=False)
            raise typer.Exit(2)
    if mode in {"body", "tokens", "hybrid"}:
        from victor.core.graph_rag.similarity_analysis import analyze_source
        from victor.ui.rendering.clone_families import render_vector_cohesion

        source_root = Path(os.path.abspath(path))
        profile = None
        try:
            if mode in {"body", "tokens"} and cross_language:
                raise ValueError(
                    "--cross-language selects portable syntax in structural/hybrid mode; use --body-scope cross for body vectors"
                )
            body_options = None
            token_options = None
            if mode != "tokens":
                from victor.core.graph_rag.body_clones import BodyOptions

                body_options = BodyOptions(
                    model_id=body_model,
                    revision=body_revision,
                    dimension=body_dimension,
                    max_tokens=body_max_tokens,
                    overlap=min(64, body_max_tokens // 8),
                    comparison_scope=body_scope,
                )
            if mode != "body":
                from victor.core.graph_rag.token_clones import TokenOptions

                token_options = TokenOptions(
                    binary=jscpd_binary,
                    min_tokens=min_tokens,
                    min_lines=token_min_lines,
                    normalize_identifiers=rename_tokens,
                    fingerprints=copy_workflow,
                    max_rss_bytes=(
                        token_memory_mib * 1024**2 if token_memory_mib is not None else None
                    ),
                    max_file_bytes=token_max_file_bytes,
                    timeout_seconds=token_timeout,
                    exclude_patterns=tuple(token_exclude or ()),
                )
                if copy_workflow:
                    from victor.core.graph_rag.copy_baseline import copy_profile

                    profile = copy_profile(
                        token_options,
                        scope=scope,
                        include_tests=include_tests,
                        include_docs=include_docs,
                        include_same_file=same_file,
                    )
            payload = analyze_source(
                source_root,
                mode=mode,
                limit=limit,
                scope=scope,
                include_tests=include_tests,
                include_docs=include_docs,
                min_nodes=min_nodes,
                near_threshold=near_threshold,
                near_metric=ast_metric,
                threshold=threshold,
                top_k=top_k,
                include_same_file=same_file,
                cross_language=cross_language,
                languages=set(language) if language else None,
                body_options=body_options,
                token_options=token_options,
                cache_path=body_cache,
            )
        except (ImportError, OSError, RuntimeError, ValueError) as exc:
            payload = {
                "coverage_complete": False,
                "equivalence_verified": False,
                "error": str(exc)[:1500],
            }
        workflow_failed = False
        new_copies = False
        if copy_workflow:
            from victor.core.graph_rag.copy_artifacts import complete_copy_workflow, copy_sarif

            evidence = None
            comparison = None
            try:
                if not payload.get("coverage_complete"):
                    detail = payload.get("error") or json.dumps(payload.get("errors", [])[:3])
                    raise ValueError("Incomplete token scan: " + str(detail)[:1500])
                if profile is None:
                    raise ValueError("Missing copy-count profile")
                evidence, comparison = run_sync(
                    complete_copy_workflow(
                        source_root,
                        payload,
                        profile,
                        baseline_path=baseline,
                        write_path=write_baseline,
                        changed_files=set(changed_file) if changed_file is not None else None,
                    )
                )
                payload["copy_profile"] = profile.to_dict()
                if comparison is not None:
                    payload["copy_comparison"] = comparison
                    new_copies = comparison["changed_new_copy_pairs"] > 0
                if write_baseline is not None:
                    payload["baseline_written"] = str(write_baseline)
                payload["copy_gate_passed"] = not (fail_on_new and new_copies)
            except (ImportError, OSError, RuntimeError, ValueError) as exc:
                workflow_failed = True
                payload["copy_workflow_error"] = str(exc)[:1500]
                payload["copy_gate_passed"] = False
            if as_sarif:
                _emit_sarif_report(
                    copy_sarif(
                        source_root,
                        evidence,
                        comparison=comparison,
                        error=payload.get("copy_workflow_error"),
                    )
                )
                if workflow_failed or (fail_on_new and new_copies):
                    raise typer.Exit(1)
                return
        if as_sarif:
            _emit_similarity_sarif(source_root, payload, mode=mode)
            return
        if as_json:
            console.print_json(json.dumps(payload))
        else:
            if payload.get("copy_workflow_error"):
                console.print(payload["copy_workflow_error"], markup=False)
            if payload.get("copy_comparison"):
                change = payload["copy_comparison"]
                console.print(
                    f"New copy pairs: {change['new_copy_pairs']}; touching selected files: {change['changed_new_copy_pairs']}",
                    markup=False,
                )
            if payload.get("baseline_written"):
                console.print("Copy baseline written: " + payload["baseline_written"], markup=False)
            if payload.get("snapshot_conflicts"):
                console.print(
                    "Sources changed between channels: " + ", ".join(payload["snapshot_conflicts"]),
                    markup=False,
                )
            for name, channel in payload.get("channels", {mode: payload}).items():
                console.print(
                    f"{name}: coverage_complete={channel['coverage_complete']}", markup=False
                )
                if channel.get("error"):
                    console.print(channel["error"], markup=False)
                for error in channel.get("errors", [])[:5]:
                    console.print(json.dumps(error), markup=False)
                for error in channel.get("stats", {}).get("analysis_errors", []):
                    console.print(error, markup=False)
                for relation in channel.get("families", []) + channel.get("fragments", []):
                    console.print(
                        f"  {relation.get('relation', relation.get('tier', 'candidate'))}: "
                        + ", ".join(f"{m['file']}:{m['line']}" for m in relation["members"]),
                        markup=False,
                    )
                    render_vector_cohesion(console, relation.get("cohesion"), relation["members"])
        if not payload["coverage_complete"] or workflow_failed or (fail_on_new and new_copies):
            raise typer.Exit(1)
        return
    if mode == "semantic" and (
        language or ast_metric != "shingle" or cross_language or include_docs
    ):
        console.print(
            "--language, --ast-metric and --cross-language require --mode structural", markup=False
        )
        raise typer.Exit(2)
    if mode == "structural":
        _graph_similar_structural(
            Path(os.path.abspath(path)),
            scope=scope,
            include_tests=include_tests,
            min_nodes=min_nodes,
            near_threshold=near_threshold,
            same_file=same_file,
            limit=limit,
            as_json=as_json,
            as_sarif=as_sarif,
            ast_metric=ast_metric,
            languages=set(language) if language else None,
            cross_language=cross_language,
            include_docs=include_docs,
        )
        return
    from victor.core.graph_rag.semantic_clones import (
        find_clone_families,
        load_embedding_symbols,
    )

    root = Path(os.path.abspath(path))
    try:
        records, mat = load_embedding_symbols(root, scope=scope, include_tests=include_tests)
    except FileNotFoundError:
        if as_sarif:
            _emit_similarity_sarif(
                root,
                {
                    "analysis_complete": False,
                    "error": "Embedding store absent or empty under the selected scope; run victor graph index --embeddings",
                },
                mode=mode,
            )
            return
        if (root / ".victor" / "embeddings").is_dir():
            detail = (
                f"No embedded symbols under scope [cyan]{scope}[/cyan] "
                "(the index may not have reached that tree yet)"
                if scope
                else "The embedding store is present but empty"
            )
        else:
            detail = (
                "No embedding store found at "
                f"{root / '.victor' / 'embeddings'} — generate one first: "
                "[cyan]victor graph index --embeddings[/cyan]"
            )
        console.print(f"[yellow]{detail}[/yellow]")
        raise typer.Exit(1)
    except (ImportError, OSError, RuntimeError, ValueError) as exc:
        if as_sarif:
            _emit_similarity_sarif(
                root, {"analysis_complete": False, "error": str(exc)[:1500]}, mode=mode
            )
            return
        console.print(f"Embedding analysis unavailable: {exc}", markup=False)
        raise typer.Exit(1) from exc

    try:
        with (Console(stderr=True) if as_sarif else console).status(
            "[dim]scanning…[/dim]"
        ) as status:
            families = find_clone_families(
                records,
                mat,
                threshold=threshold,
                top_k=top_k,
                include_same_file=same_file,
                progress=lambda done, total: status.update(
                    status=f"[dim]scanning… {done}/{total} symbols[/dim]"
                ),
            )
    except (ImportError, OSError, RuntimeError, ValueError) as exc:
        if as_sarif:
            _emit_similarity_sarif(
                root, {"analysis_complete": False, "error": str(exc)[:1500]}, mode=mode
            )
            return
        console.print(
            f"[yellow]{exc}[/yellow]\n"
            "Raise [cyan]--threshold[/cyan], or cap with [cyan]--neighbors 3[/cyan]."
        )
        raise typer.Exit(1)

    if as_json or as_sarif:
        import json as _json

        payload = {
            "analysis_complete": True,
            "symbols_indexed": len(records),
            "neighbors": top_k,
            "embedding_profile_ids": sorted(
                {m.embedding_profile_id for m in records if m.embedding_profile_id is not None}
            ),
            "threshold": threshold,
            "evidence": "symbol-summary-v1",
            "equivalence_verified": False,
            "grouping": "connected_components",
            "similarity_basis": "maximum_matching_edge",
            "total_families": len(families),
            "families": [
                {
                    "similarity": round(f.similarity, 4),
                    "min_edge_similarity": f.min_edge_similarity,
                    "matching_pairs": f.matching_pairs,
                    "cohesion": asdict(f.cohesion) if f.cohesion is not None else None,
                    "summary_input_variants": (
                        len({m.input_hash for m in f.members})
                        if all(m.input_hash for m in f.members)
                        else None
                    ),
                    "files": f.files,
                    "members": [
                        {
                            "id": m.id,
                            "file": m.file_path,
                            "symbol": m.symbol_name,
                            "kind": m.kind,
                            "line": m.line_number,
                        }
                        for m in f.members
                    ],
                }
                for f in families[:limit]
            ],
        }
        if as_sarif:
            _emit_similarity_sarif(root, payload, mode=mode)
        else:
            console.print_json(_json.dumps(payload))
        return

    console.print(
        f"[bold]{len(records)}[/bold] symbols · threshold "
        f"[bold]{threshold}[/bold] · [bold]{len(families)}[/bold] cross-file families\n"
    )
    console.print(
        "Summary similarity only; families are transitive components and may contain pairs below the threshold. Review function bodies before refactoring.",
        markup=False,
    )
    if not families:
        console.print("[green]No summary-similarity candidates above threshold.[/green]")
        return

    for fam in families[:limit]:
        console.print(
            f"[bold]── family[/bold] (best matching edge {fam.similarity:.3f}; {fam.matching_pairs} edges)"
        )
        if fam.cohesion is not None:
            from victor.ui.rendering.clone_families import render_vector_cohesion

            render_vector_cohesion(
                console,
                asdict(fam.cohesion),
                [
                    {
                        "id": m.id,
                        "file": m.file_path,
                        "line": m.line_number,
                        "symbol": m.symbol_name,
                    }
                    for m in fam.members
                ],
            )
        for m in fam.members[:6]:
            rel = m.file_path
            console.print(f"   [cyan]{rel}[/cyan]:{m.line_number} [white]{m.symbol_name}[/white]")
        if len(fam.members) > 6:
            console.print(f"   … +{len(fam.members) - 6} more")


def _emit_similarity_sarif(root: Path, payload: dict[str, Any], *, mode: str) -> None:
    from victor.core.graph_rag.similarity_sarif import similarity_sarif

    report = similarity_sarif(root, payload, mode=mode)
    _emit_sarif_report(report)


def _emit_sarif_report(report: dict[str, Any]) -> None:
    from victor.core.graph_rag.similarity_sarif import bounded_sarif_text

    text, successful = bounded_sarif_text(report)
    sys.stdout.write(text)
    sys.stdout.write("\n")
    if not successful:
        raise typer.Exit(1)


def _graph_similar_structural(
    root: Path,
    *,
    scope: Optional[str],
    include_tests: bool,
    min_nodes: int,
    near_threshold: float,
    same_file: bool,
    limit: int,
    as_json: bool,
    as_sarif: bool = False,
    ast_metric: str = "shingle",
    languages: Optional[set[str]] = None,
    cross_language: bool = False,
    include_docs: bool = False,
) -> None:
    from collections import Counter

    from victor.core.graph_rag.semantic_clones import TooManyPairsError
    from victor.core.graph_rag.structural_clones import report_to_dict, scan

    try:
        with (Console(stderr=True) if as_sarif else console).status(
            "[dim]normalising function bodies…[/dim]"
        ) as status:
            report = scan(
                root,
                scope=scope,
                include_tests=include_tests,
                min_nodes=min_nodes,
                near_threshold=near_threshold,
                include_same_file=same_file,
                near_metric=ast_metric,
                languages=languages,
                cross_language=cross_language,
                include_docs=include_docs,
                progress=lambda rel, done, total: status.update(
                    f"[dim]normalising {done}/{total}: {escape(rel)}[/dim]"
                ),
            )
    except (TooManyPairsError, ImportError, OSError, RuntimeError, ValueError) as exc:
        if as_sarif:
            _emit_similarity_sarif(
                root, {"coverage_complete": False, "error": str(exc)[:1500]}, mode="structural"
            )
            return
        console.print(f"[yellow]{exc}[/yellow]")
        raise typer.Exit(1)

    if as_sarif:
        _emit_similarity_sarif(root, report_to_dict(report, limit), mode="structural")
        return
    if as_json:
        console.print_json(json.dumps(report_to_dict(report, limit)))
        if not report.coverage_complete:
            raise typer.Exit(1)
        return

    st = report.stats
    incomplete = not report.coverage_complete
    console.print(
        f"Languages: {st['languages']}; near metric: {st['near_metric']}; SCIP-resolved names: {st['resolved_symbols']}",
        markup=False,
    )
    if incomplete:
        console.print(
            f"Incomplete coverage: supported source files={st.get('source_files', 'unknown')}, selected regions={st.get('selected_regions', 'unknown')}, unavailable grammars={st['unavailable_languages']}, parse errors={st['parse_error_files']}, binding errors={st.get('binding_error_files', 0)}, unreadable files={st['unreadable_files']}, oversized files={st['oversized_files']}",
            markup=False,
        )
        for error in st.get("analysis_errors", []):
            console.print(error, markup=False)
        for error in st.get("source_read_errors", [])[:5]:
            console.print(json.dumps(error), markup=False)
    if cross_language:
        console.print(
            f"Portable operations: {st['portable_units']} eligible bodies; {st['portable_unsupported_units']} unsupported; "
            f"{st['portable_small_units']} below size bound. Cross-language candidates: {st['cross_language_families']}; "
            f"FFI relationships: {len(report.ffi_links)} (separate from duplicates).",
            markup=False,
        )
        console.print(
            f"JNI unresolved/ambiguous: {st.get('ffi_unresolved_bindings', 0)}/{st.get('ffi_ambiguous_bindings', 0)}; "
            "FFI links carry static/index evidence; runtime binding is unverified.",
            markup=False,
        )
        console.print(
            "JNI declared contracts matching/conflicting/unknown: "
            f"{st.get('ffi_jni_matching_declarations', 0)}/"
            f"{st.get('ffi_jni_conflicting_declarations', 0)}/"
            f"{st.get('ffi_jni_unknown_declarations', 0)}; ABI unverified.",
            markup=False,
        )
    console.print(
        "Normalized syntax candidates; review constants, effects and contracts before refactoring.",
        markup=False,
    )
    console.print(
        f"[bold]{st['functions']}[/bold] functions · "
        f"exact [bold]{st['exact_families']}[/bold] · template "
        f"[bold]{st['template_families']}[/bold] · near [bold]{st['near_families']}[/bold] · "
        f"suppressed {st['suppressed_families']} · {st['seconds']}s"
    )
    if not st["scip_dump"]:
        console.print(
            "[yellow]No SCIP dump: callees resolved by name only "
            "(run [cyan]victor graph index[/cyan] with the precise index for SCIP symbols)[/yellow]"
        )
    elif st["stale_files"]:
        console.print(
            f"[dim]{st['stale_files']} file(s) changed since the SCIP dump: "
            "resolved by name only[/dim]"
        )
    console.print()
    for link in report.ffi_links[:limit]:
        source, target = link["source"], link["target"]
        contract = link.get("declared_contract")
        diagnostic = f"; JNI declared contract: {contract['status']}" if contract else ""
        console.print(
            f"FFI {source['file']}:{source['line']} {source['symbol']} -> "
            f"{target['file']}:{target['line']} {target['symbol']} ({link['evidence']}{diagnostic})",
            markup=False,
        )
    if not report.families:
        console.print(
            "No candidates in analyzed files; coverage incomplete."
            if incomplete
            else "[green]No structural near-duplicates found.[/green]"
        )
        if incomplete:
            raise typer.Exit(1)
        return
    for fam in report.families[:limit]:
        label = f"{fam.score:.2f}" if fam.tier in {"near", "cross_language"} else "1.00"
        size = max(m.size for m in fam.members)
        console.print(f"[bold]── {fam.tier}[/bold] ({label}, {size} tokens)")
        for m in fam.members[:6]:
            console.print(f"   [cyan]{m.file_path}[/cyan]:{m.line} [white]{m.name}[/white]")
        if len(fam.members) > 6:
            console.print(f"   … +{len(fam.members) - 6} more")
    if report.suppressed:
        reasons = ", ".join(
            f"{r} {n}" for r, n in Counter(f.suppressed for f in report.suppressed).items()
        )
        console.print(f"\n[dim]suppressed families: {reasons}[/dim]")
    if incomplete:
        raise typer.Exit(1)
