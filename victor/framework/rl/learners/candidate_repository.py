# Copyright 2025 Vijaykumar Singh <vijay@anvaiops.com>
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""SQLite persistence for prompt candidates.

Extracted from ``prompt_optimizer.py`` (whose learner delegates to this) so the
``agent_prompt_candidate`` read/write/delete SQL lives in one place, apart from
the learner's in-memory index and evolution logic. The repository owns only a
database connection; the learner keeps the ``_candidates`` dict and all
lookup/selection behaviour.

Schema creation stays on the learner (``_ensure_tables``) because it runs as a
BaseLearner init hook, before this repository exists.
"""

from __future__ import annotations

import logging
import sqlite3
from typing import Any, Callable, Dict, List

from victor.core.json_utils import json_dumps, json_loads
from victor.framework.rl.learners.candidate import PromptCandidate

logger = logging.getLogger(__name__)


def candidate_key(section_name: str, provider: str = "default") -> str:
    """Build the dict key for a (section, provider) pair."""
    return f"{section_name}::{provider}"


_SAVEPOINT = "victor_prompt_candidate_write"


def _undo(db: Any, joined_transaction: bool) -> None:
    """Undo the unit in progress; its statement's own failure is the one to report.

    A unit that did not end leaves the connection inside an open transaction
    with the savepoint still on the stack. A later unit would then nest inside
    that stale transaction and never commit, so when this unit started the
    transaction, the whole of it is rolled back: nothing of anyone else's is in
    it.

    Args:
        db: The connection the unit used
        joined_transaction: Whether a transaction was already open when the unit began
    """
    undo_error: Any = None
    try:
        db.execute(f"ROLLBACK TO {_SAVEPOINT}")
        db.execute(f"RELEASE {_SAVEPOINT}")
        return
    except sqlite3.OperationalError as error:
        if "no such savepoint" in str(error).lower():
            # The failed commit ended the transaction itself; nothing is left to undo.
            logger.debug("Prompt candidate write unit already ended: %s", error)
            return
        undo_error = error
    except Exception as error:
        undo_error = error
    if not joined_transaction:
        try:
            db.rollback()
            return
        except Exception as error:
            undo_error = error
    logger.warning(
        "Could not undo a failed prompt candidate write. The connection may be left inside "
        "an open transaction holding its write lock, and later writes on it may not commit",
        exc_info=undo_error,
    )


def write_as_one_unit(db: Any, statements: Callable[[], None], what: str) -> None:
    """Run ``statements`` on ``db`` as one unit; a failed unit is logged, not raised.

    The unit runs inside a savepoint. Started outside a transaction, the
    savepoint is that transaction, so releasing it commits. Started inside one
    that is already open, it leaves the transaction and its pending changes as
    they were: nothing of anyone else's is committed here. When a statement
    fails, the unit is undone whole, so a rewrite that deletes and re-inserts
    cannot leave the deletion standing.

    These guarantees hold for one thread. The connection is shared, and a
    commit or rollback from another thread between the savepoint and its
    release is not guarded against. An interrupt, such as ``KeyboardInterrupt``,
    after the savepoint was taken undoes the unit and is raised again.

    Args:
        db: The connection to write with
        statements: The statements to run
        what: What is being written, for the log
    """
    started = False
    joined_transaction = False
    try:
        joined_transaction = db.in_transaction
        # From here the savepoint may exist, even if the next line is interrupted.
        # Undoing one that was never taken is a quiet no-op.
        started = True
        db.execute(f"SAVEPOINT {_SAVEPOINT}")
        try:
            statements()
        except BaseException as error:
            _undo(db, joined_transaction)
            started = False  # undone; only an undo that was itself interrupted is retried below
            if not isinstance(error, Exception):
                raise
            logger.warning("Could not write %s: %s", what, error)
            return
        db.execute(f"RELEASE {_SAVEPOINT}")
    except BaseException as error:
        # Releasing the unit is its commit. If that did not happen, by a failure
        # or an interrupt, the unit is still pending on the savepoint: undo it,
        # so that what is not committed is not left half way either.
        if started:
            _undo(db, joined_transaction)
        if not isinstance(error, Exception):
            raise
        logger.warning("Could not write %s: %s", what, error)


#: Value of the ``benchmark_passed`` column for a candidate approved by the exact paired
#: test (FEP-0025). The rules before it stored 1, and most of what they approved proved
#: nothing, so any other value is read as not approved. A new rule takes the next number.
APPROVED_BY_PAIRED_TEST = 2


class CandidateRepository:
    """Reads, writes, and deletes prompt candidates in the project database.

    Candidates are keyed by ``(section_name, provider)`` for provider-aware
    prompt evolution; the returned dict uses ``"section_name::provider"`` keys
    (see :func:`candidate_key`).
    """

    def __init__(self, db: Any):
        self._db = db

    def load_all(self) -> Dict[str, List[PromptCandidate]]:
        """Load every persisted candidate, grouped by ``(section, provider)``."""
        from victor.core.schema import Tables

        candidates: Dict[str, List[PromptCandidate]] = {}
        try:
            cursor = self._db.execute(
                f"SELECT section_name, provider, text_hash, text, generation, parent_hash, "
                f"completion_score, token_efficiency, tool_effectiveness, "
                f"alpha, beta, sample_count, instance_scores, coverage_count, "
                f"is_on_frontier, char_length, benchmark_score, benchmark_runs, "
                f"benchmark_passed, is_active, strategy_name, strategy_chain, "
                f"requires_benchmark "
                f"FROM {Tables.AGENT_PROMPT_CANDIDATE}"
            )
            for row in cursor.fetchall():
                try:
                    instance_scores = json_loads(row[12] or "{}")
                except Exception:
                    instance_scores = {}
                candidate = PromptCandidate(
                    section_name=row[0],
                    provider=row[1] or "default",
                    text_hash=row[2],
                    text=row[3],
                    generation=row[4],
                    parent_hash=row[5] or "",
                    scores={
                        "completion_score": row[6],
                        "token_efficiency": row[7],
                        "tool_effectiveness": row[8],
                    },
                    alpha=row[9],
                    beta_val=row[10],
                    sample_count=row[11],
                    instance_scores=instance_scores,
                    coverage_count=row[13] or 0,
                    is_on_frontier=bool(row[14]),
                    char_length=row[15] or 0,
                    benchmark_score=row[16] or 0.0,
                    benchmark_runs=row[17] or 0,
                    benchmark_passed=row[18] == APPROVED_BY_PAIRED_TEST,
                    is_active=bool(row[19]),
                    strategy_name=row[20] or "gepa",
                    strategy_chain=row[21] or row[20] or "gepa",
                    requires_benchmark=bool(row[22]),
                )
                key = candidate_key(row[0], row[1] or "default")
                candidates.setdefault(key, []).append(candidate)
            total = sum(len(v) for v in candidates.values())
            if total:
                logger.info("Loaded %d prompt candidates from database", total)
        except Exception as e:
            logger.debug("Failed to load prompt candidates: %s", e)
        return candidates

    #: Columns of a stored candidate that ``save`` writes, in the order of ``_values``.
    _COLUMNS = (
        "text",
        "generation",
        "parent_hash",
        "completion_score",
        "token_efficiency",
        "tool_effectiveness",
        "alpha",
        "beta",
        "sample_count",
        "instance_scores",
        "coverage_count",
        "is_on_frontier",
        "char_length",
        "benchmark_score",
        "benchmark_runs",
        "benchmark_passed",
        "is_active",
        "strategy_name",
        "strategy_chain",
        "requires_benchmark",
    )

    @classmethod
    def _values(cls, candidate: PromptCandidate) -> tuple:
        """The ``_COLUMNS`` values of ``candidate``."""
        return (
            candidate.text,
            candidate.generation,
            candidate.parent_hash,
            candidate.scores.get("completion_score", 0.0),
            candidate.scores.get("token_efficiency", 0.0),
            candidate.scores.get("tool_effectiveness", 0.0),
            candidate.alpha,
            candidate.beta_val,
            candidate.sample_count,
            json_dumps(candidate.instance_scores or {}),
            candidate.coverage_count,
            int(candidate.is_on_frontier),
            candidate.char_length or len(candidate.text),
            candidate.benchmark_score,
            candidate.benchmark_runs,
            APPROVED_BY_PAIRED_TEST if candidate.benchmark_passed else 0,
            int(candidate.is_active),
            candidate.strategy_name,
            candidate.strategy_chain,
            int(candidate.requires_benchmark),
        )

    def save(self, candidate: PromptCandidate) -> None:
        """Persist a candidate: update its stored row in place, or insert it.

        The stored row keeps its id and creation time, which record when a
        candidate first appeared.

        The row is found by its full key rather than through the table's
        constraint. ``CREATE TABLE IF NOT EXISTS`` never alters an existing
        table, so how a database declares that key is not something a write
        should depend on.
        """
        from victor.core.schema import Tables

        def statements() -> None:
            key = (candidate.section_name, candidate.provider, candidate.text_hash)
            values = self._values(candidate)
            assignments = ", ".join(f"{column} = ?" for column in self._COLUMNS)
            updated = self._db.execute(
                f"UPDATE {Tables.AGENT_PROMPT_CANDIDATE} SET {assignments} "
                "WHERE section_name = ? AND provider = ? AND text_hash = ?",
                (*values, *key),
            )
            if updated.rowcount == 0:
                placeholders = ", ".join("?" for _ in range(len(self._COLUMNS) + 3))
                self._db.execute(
                    f"INSERT INTO {Tables.AGENT_PROMPT_CANDIDATE} "
                    f"(section_name, provider, text_hash, {', '.join(self._COLUMNS)}) "
                    f"VALUES ({placeholders})",
                    (*key, *values),
                )

        write_as_one_unit(self._db, statements, f"{candidate.section_name} {candidate.text_hash}")

    def delete_many(self, text_hashes: List[str], *, section_name: str, provider: str) -> None:
        """Delete a section's candidates for one provider by text hash (pruning).

        A candidate is identified by section, provider and hash: the same text
        stored for another provider is not this section's to remove.
        """
        from victor.core.schema import Tables

        if not text_hashes:
            return

        def statements() -> None:
            self._db.executemany(
                f"DELETE FROM {Tables.AGENT_PROMPT_CANDIDATE} "
                "WHERE section_name = ? AND provider = ? AND text_hash = ?",
                [(section_name, provider, text_hash) for text_hash in text_hashes],
            )

        write_as_one_unit(self._db, statements, f"pruned candidates of {section_name} {provider}")
