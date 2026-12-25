# Copyright 2026 Vijaykumar Singh <vijay@anvaiops.com>
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""Characterization tests for the extracted CandidateRepository.

These pin the save -> load round-trip (every persisted field survives) and the
delete path that moved out of PromptOptimizerLearner.
"""

import logging
import sqlite3

import pytest

from victor.core.schema import Schema, Tables
from victor.framework.rl.learners.candidate import PromptCandidate
from victor.framework.rl.learners.candidate_repository import CandidateRepository, candidate_key
from victor.framework.rl.learners.prompt_optimizer import PromptOptimizerLearner


@pytest.fixture
def repo():
    """A repository backed by a learner-initialized DB (schema created via the
    BaseLearner _ensure_tables hook)."""
    db = sqlite3.connect(":memory:")
    learner = PromptOptimizerLearner(name="fixture", db_connection=db)
    return learner._candidate_repo


def _candidate(**kw):
    base = {
        "section_name": "GROUNDING_RULES",
        "provider": "ollama",
        "text": "guidance text",
        "text_hash": "h1",
        "generation": 3,
        "parent_hash": "p0",
    }
    base.update(kw)
    return PromptCandidate(**base)


def test_candidate_key_format():
    assert candidate_key("SECT", "ollama") == "SECT::ollama"
    assert candidate_key("SECT") == "SECT::default"


class TestRoundTrip:
    def test_all_fields_survive_save_load(self, repo):
        c = _candidate(
            alpha=5.0,
            beta_val=2.0,
            sample_count=7,
            scores={"completion_score": 0.8, "token_efficiency": 0.6, "tool_effectiveness": 0.9},
            benchmark_score=0.75,
            benchmark_runs=4,
            benchmark_passed=True,
            is_active=True,
            strategy_name="prefpo",
            strategy_chain="gepa,prefpo",
            requires_benchmark=True,
            instance_scores={"i1": 0.5},
            coverage_count=2,
        )
        repo.save(c)

        loaded = repo.load_all()[candidate_key("GROUNDING_RULES", "ollama")][0]
        assert loaded.text == "guidance text"
        assert loaded.generation == 3
        assert loaded.alpha == 5.0 and loaded.beta_val == 2.0 and loaded.sample_count == 7
        assert loaded.scores["completion_score"] == 0.8
        assert loaded.benchmark_score == 0.75 and loaded.benchmark_runs == 4
        assert loaded.benchmark_passed is True and loaded.is_active is True
        assert loaded.strategy_name == "prefpo" and loaded.strategy_chain == "gepa,prefpo"
        assert loaded.requires_benchmark is True
        assert loaded.instance_scores == {"i1": 0.5}
        assert loaded.coverage_count == 2

    def test_an_approval_of_an_earlier_rule_is_not_trusted(self, repo):
        """Those rules stored 1. Reading changes nothing in the store."""
        repo.save(_candidate(benchmark_passed=True))
        key = candidate_key("GROUNDING_RULES", "ollama")
        assert repo.load_all()[key][0].benchmark_passed is True

        repo._db.execute(f"UPDATE {Tables.AGENT_PROMPT_CANDIDATE} SET benchmark_passed = 1")

        assert repo.load_all()[key][0].benchmark_passed is False
        stored = repo._db.execute(
            f"SELECT benchmark_passed FROM {Tables.AGENT_PROMPT_CANDIDATE}"
        ).fetchone()
        assert stored == (1,)

    def test_resaving_updates_the_stored_row_in_place(self, repo):
        repo.save(_candidate(text="v1", sample_count=1))
        repo.save(_candidate(text="v2", sample_count=9))  # same text_hash -> same row
        pool = repo.load_all()[candidate_key("GROUNDING_RULES", "ollama")]
        assert len(pool) == 1
        assert pool[0].text == "v2" and pool[0].sample_count == 9

    def test_resaving_a_stored_candidate_keeps_its_row_identity(self, repo):
        """A candidate is saved again whenever its state changes; that must not reset provenance."""
        repo.save(_candidate(sample_count=1))
        db = repo._db
        row_id, _ = db.execute(
            f"SELECT id, created_at FROM {Tables.AGENT_PROMPT_CANDIDATE}"
        ).fetchone()
        db.execute(f"UPDATE {Tables.AGENT_PROMPT_CANDIDATE} SET created_at = '2026-01-02 03:04:05'")

        repo.save(_candidate(sample_count=30))  # same text_hash -> upsert, not delete + insert

        row = db.execute(
            f"SELECT id, created_at, sample_count FROM {Tables.AGENT_PROMPT_CANDIDATE}"
        ).fetchone()
        assert row == (row_id, "2026-01-02 03:04:05", 30)

    def test_default_provider_key(self, repo):
        repo.save(_candidate(provider="default", text_hash="hd"))
        assert candidate_key("GROUNDING_RULES", "default") in repo.load_all()


class TestSaveFindsTheRowItself:
    """``save`` locates a stored candidate by its full key, not via the table's constraint.

    ``CREATE TABLE IF NOT EXISTS`` never alters an existing table, so how a database
    declared that key is not something a write should depend on: a lookup that needs
    the declared constraint fails where it differs, and a failed save is only a warning.
    """

    @staticmethod
    def _table_declaring(key: str):
        """A connection whose candidate table has today's columns and the given key."""
        current = Schema.AGENT_PROMPT_CANDIDATE
        ddl = current.replace("UNIQUE(section_name, provider, text_hash)", key, 1)
        assert ddl != current  # the key is still spelled this way
        db = sqlite3.connect(":memory:")
        db.executescript(ddl)
        return db

    def test_save_does_not_depend_on_the_table_s_declared_unique_key(self):
        db = self._table_declaring("UNIQUE(section_name, text_hash)")
        repo = CandidateRepository(db)

        repo.save(_candidate(text="v1", sample_count=1))
        db.execute(f"UPDATE {Tables.AGENT_PROMPT_CANDIDATE} SET created_at = '2026-01-02 03:04:05'")
        repo.save(_candidate(text="v2", sample_count=9))  # same key: update the stored row

        row = db.execute(
            f"SELECT id, created_at, text, sample_count FROM {Tables.AGENT_PROMPT_CANDIDATE}"
        ).fetchone()
        assert row == (1, "2026-01-02 03:04:05", "v2", 9)

    def test_a_same_hash_candidate_for_another_provider_is_its_own_row(self, repo):
        repo.save(_candidate(text="v1", sample_count=1))

        repo.save(_candidate(provider="zai", text="v1", sample_count=7))

        rows = repo._db.execute(
            f"SELECT provider, sample_count FROM {Tables.AGENT_PROMPT_CANDIDATE} ORDER BY provider"
        ).fetchall()
        assert rows == [("ollama", 1), ("zai", 7)]

    def test_a_refused_save_ends_the_transaction_it_started(self):
        """Under the narrower key the insert runs into the other provider's row.

        Left open, that transaction keeps the connection's write lock from every
        other writer until some unrelated later commit.
        """
        db = self._table_declaring("UNIQUE(section_name, text_hash)")
        repo = CandidateRepository(db)
        repo.save(_candidate(text="v1", sample_count=1))

        repo.save(_candidate(provider="zai", text="v1", sample_count=7))  # refused: same hash

        rows = db.execute(f"SELECT provider FROM {Tables.AGENT_PROMPT_CANDIDATE}").fetchall()
        assert rows == [("ollama",)]
        assert not db.in_transaction

    def test_a_refused_save_leaves_a_transaction_that_was_already_open_alone(self):
        """The connection is shared; a pending write that is not ours is not ours to drop."""
        db = self._table_declaring("UNIQUE(section_name, text_hash)")
        repo = CandidateRepository(db)
        repo.save(_candidate(text="v1", sample_count=1))
        db.execute(  # another component's write, not committed yet
            f"INSERT INTO {Tables.AGENT_PROMPT_CANDIDATE} "
            "(section_name, provider, text_hash, text) VALUES ('OTHER', 'ollama', 'h9', 'pending')"
        )

        repo.save(_candidate(provider="zai", text="v1", sample_count=7))  # refused: same hash

        assert db.in_transaction
        pending = db.execute(
            f"SELECT COUNT(*) FROM {Tables.AGENT_PROMPT_CANDIDATE} WHERE section_name = 'OTHER'"
        ).fetchone()[0]
        assert pending == 1

    def test_a_save_does_not_commit_a_transaction_it_joined(self, tmp_path):
        """A save inside someone else's transaction is part of it, not the end of it."""
        db_path = tmp_path / "shared.db"
        writer = sqlite3.connect(db_path)
        writer.executescript(Schema.AGENT_PROMPT_CANDIDATE)
        reader = sqlite3.connect(db_path)
        repo = CandidateRepository(writer)
        writer.execute(  # another component's write, not committed yet
            f"INSERT INTO {Tables.AGENT_PROMPT_CANDIDATE} "
            "(section_name, provider, text_hash, text) VALUES ('OTHER', 'ollama', 'h9', 'pending')"
        )

        repo.save(_candidate(text="v1", sample_count=1))

        assert writer.in_transaction  # still theirs to commit or roll back
        stored = f"SELECT COUNT(*) FROM {Tables.AGENT_PROMPT_CANDIDATE}"
        assert reader.execute(stored).fetchone()[0] == 0  # nothing of ours became durable
        writer.commit()
        assert reader.execute(stored).fetchone()[0] == 2

    def test_an_undo_that_fails_does_not_hide_the_write_error(self, caplog):
        db = self._table_declaring("UNIQUE(section_name, text_hash)")
        repo = CandidateRepository(db)
        repo.save(_candidate(text="v1", sample_count=1))

        class _FailingUndo:
            def __getattr__(self, name):
                return getattr(db, name)

            def execute(self, sql, *args):
                if sql.startswith("ROLLBACK TO"):
                    raise sqlite3.ProgrammingError("Cannot operate on a closed database.")
                return db.execute(sql, *args)

        repo._db = _FailingUndo()

        repo.save(_candidate(provider="zai", text="v1", sample_count=7))  # refused: same hash

        # The write's own failure is the one reported, not the undo's.
        assert any("UNIQUE constraint failed" in record.getMessage() for record in caplog.records)

    def test_a_plain_save_is_committed(self, tmp_path):
        """Outside any transaction the unit is the transaction: releasing it commits."""
        db_path = tmp_path / "shared.db"
        db = sqlite3.connect(db_path)
        db.executescript(Schema.AGENT_PROMPT_CANDIDATE)
        reader = sqlite3.connect(db_path)
        repo = CandidateRepository(db)

        repo.save(_candidate(text="v1", sample_count=1))

        assert not db.in_transaction
        rows = reader.execute(f"SELECT text FROM {Tables.AGENT_PROMPT_CANDIDATE}").fetchall()
        assert rows == [("v1",)]  # durable, not waiting on a later commit

    def test_a_failed_release_undoes_the_unit_and_ends_the_transaction(self, caplog):
        """Releasing the unit is its commit; if that fails, "not saved" must be true."""
        db = sqlite3.connect(":memory:")
        db.executescript(Schema.AGENT_PROMPT_CANDIDATE)
        repo = CandidateRepository(db)
        repo.save(_candidate(text="v1", sample_count=1))

        class _ReleaseFailsOnce:
            def __init__(self):
                self.failed = False

            def __getattr__(self, name):
                return getattr(db, name)

            def execute(self, sql, *args):
                if sql.startswith("RELEASE") and not self.failed:
                    self.failed = True
                    raise sqlite3.OperationalError("database is locked")
                return db.execute(sql, *args)

        repo._db = _ReleaseFailsOnce()

        repo.save(_candidate(text="v2", sample_count=9))

        stored = f"SELECT text FROM {Tables.AGENT_PROMPT_CANDIDATE}"
        assert db.execute(stored).fetchall() == [("v1",)]  # the unit is not left pending
        assert not db.in_transaction
        assert any("Could not write" in r.getMessage() for r in caplog.records)

    def test_a_stuck_release_does_not_strand_later_writes(self, tmp_path):
        """A release that fails twice leaves the unit on the stack; a later unit started
        inside that stale transaction would never commit, silently."""
        db_path = tmp_path / "shared.db"
        db = sqlite3.connect(db_path)
        db.executescript(Schema.AGENT_PROMPT_CANDIDATE)
        reader = sqlite3.connect(db_path)
        repo = CandidateRepository(db)

        class _ReleaseNeverWorks:
            def __getattr__(self, name):
                return getattr(db, name)

            def execute(self, sql, *args):
                if sql.startswith("RELEASE"):
                    raise sqlite3.OperationalError("database is locked")
                return db.execute(sql, *args)

        repo._db = _ReleaseNeverWorks()
        repo.save(_candidate(text="v1", sample_count=1))  # fails to commit
        repo._db = db

        repo.save(_candidate(text="v2", sample_count=2))

        assert not db.in_transaction
        texts = reader.execute(f"SELECT text FROM {Tables.AGENT_PROMPT_CANDIDATE}").fetchall()
        assert texts == [("v2",)]  # the later write is durable on its own

    def test_an_interrupt_inside_the_unit_undoes_it_and_is_raised(self, caplog):
        db = sqlite3.connect(":memory:")
        db.executescript(Schema.AGENT_PROMPT_CANDIDATE)
        repo = CandidateRepository(db)
        repo.save(_candidate(text="v1", sample_count=1))
        caplog.set_level(logging.DEBUG, logger="victor.framework.rl.learners.candidate_repository")

        class _Interrupted:
            """Lets every statement reach SQLite, then interrupts after the update."""

            def __getattr__(self, name):
                return getattr(db, name)

            def execute(self, sql, *args):
                result = db.execute(sql, *args)
                if sql.startswith("UPDATE"):
                    raise KeyboardInterrupt
                return result

        repo._db = _Interrupted()

        with pytest.raises(KeyboardInterrupt):
            repo.save(_candidate(text="v1", sample_count=9))

        stored = f"SELECT sample_count FROM {Tables.AGENT_PROMPT_CANDIDATE}"
        assert db.execute(stored).fetchall() == [(1,)]  # the update was undone, not committed
        assert not db.in_transaction
        # Undone once: a second attempt would only find the savepoint gone.
        assert not [r for r in caplog.records if "already ended" in r.getMessage()]

    def test_an_interrupt_during_the_first_undo_is_retried(self):
        db = sqlite3.connect(":memory:")
        db.executescript(Schema.AGENT_PROMPT_CANDIDATE)
        repo = CandidateRepository(db)
        repo.save(_candidate(text="v1", sample_count=1))

        class _InterruptedTwice:
            """Interrupts the update, then the first attempt to undo it."""

            undos = 0

            def __getattr__(self, name):
                return getattr(db, name)

            def execute(self, sql, *args):
                if sql.startswith("ROLLBACK TO"):
                    _InterruptedTwice.undos += 1
                    if _InterruptedTwice.undos == 1:
                        raise KeyboardInterrupt
                result = db.execute(sql, *args)
                if sql.startswith("UPDATE"):
                    raise KeyboardInterrupt
                return result

        repo._db = _InterruptedTwice()

        with pytest.raises(KeyboardInterrupt):
            repo.save(_candidate(text="v1", sample_count=9))

        assert _InterruptedTwice.undos == 2
        stored = f"SELECT sample_count FROM {Tables.AGENT_PROMPT_CANDIDATE}"
        assert db.execute(stored).fetchall() == [(1,)]
        assert not db.in_transaction

    def test_an_interrupt_right_after_the_savepoint_leaves_no_transaction(self):
        db = sqlite3.connect(":memory:")
        db.executescript(Schema.AGENT_PROMPT_CANDIDATE)
        repo = CandidateRepository(db)
        repo.save(_candidate(text="v1", sample_count=1))

        class _InterruptedAtSavepoint:
            def __getattr__(self, name):
                return getattr(db, name)

            def execute(self, sql, *args):
                result = db.execute(sql, *args)
                if sql.startswith("SAVEPOINT"):
                    raise KeyboardInterrupt
                return result

        repo._db = _InterruptedAtSavepoint()

        with pytest.raises(KeyboardInterrupt):
            repo.save(_candidate(text="v2", sample_count=2))

        assert not db.in_transaction  # no stale transaction for a later unit to join

    def test_an_interrupt_at_release_undoes_the_unit_and_is_raised(self):
        db = sqlite3.connect(":memory:")
        db.executescript(Schema.AGENT_PROMPT_CANDIDATE)
        repo = CandidateRepository(db)
        repo.save(_candidate(text="v1", sample_count=1))

        class _InterruptedAtRelease:
            """One interrupt, at the commit; the undo's own release goes through."""

            interrupted = False

            def __getattr__(self, name):
                return getattr(db, name)

            def execute(self, sql, *args):
                if sql.startswith("RELEASE") and not _InterruptedAtRelease.interrupted:
                    _InterruptedAtRelease.interrupted = True
                    raise KeyboardInterrupt
                return db.execute(sql, *args)

        repo._db = _InterruptedAtRelease()

        with pytest.raises(KeyboardInterrupt):
            repo.save(_candidate(text="v1", sample_count=9))

        stored = f"SELECT sample_count FROM {Tables.AGENT_PROMPT_CANDIDATE}"
        assert db.execute(stored).fetchall() == [(1,)]
        assert not db.in_transaction  # no stale transaction for a later unit to join

    def test_an_interrupt_at_release_inside_a_joined_transaction(self):
        """Undone, raised again, and the transaction left as its owner had it."""
        db = sqlite3.connect(":memory:")
        db.executescript(Schema.AGENT_PROMPT_CANDIDATE)
        repo = CandidateRepository(db)
        repo.save(_candidate(text="v1", sample_count=1))
        db.execute(  # another component's write, not committed yet
            f"INSERT INTO {Tables.AGENT_PROMPT_CANDIDATE} "
            "(section_name, provider, text_hash, text) VALUES ('OTHER', 'ollama', 'h9', 'pending')"
        )

        class _InterruptedAtRelease:
            interrupted = False

            def __getattr__(self, name):
                return getattr(db, name)

            def execute(self, sql, *args):
                if sql.startswith("RELEASE") and not _InterruptedAtRelease.interrupted:
                    _InterruptedAtRelease.interrupted = True
                    raise KeyboardInterrupt
                return db.execute(sql, *args)

        repo._db = _InterruptedAtRelease()

        with pytest.raises(KeyboardInterrupt):
            repo.save(_candidate(text="v1", sample_count=9))

        table = Tables.AGENT_PROMPT_CANDIDATE
        stored = db.execute(
            f"SELECT sample_count FROM {table} WHERE section_name = 'GROUNDING_RULES'"
        )
        assert stored.fetchall() == [(1,)]
        assert db.in_transaction
        pending = db.execute(
            f"SELECT COUNT(*) FROM {table} WHERE section_name = 'OTHER'"
        ).fetchone()[0]
        assert pending == 1

    def test_an_undo_that_fails_inside_a_joined_transaction_leaves_it_alone(self, caplog):
        """A rollback of the whole transaction would drop whatever else is pending in it."""
        db = self._table_declaring("UNIQUE(section_name, text_hash)")
        repo = CandidateRepository(db)
        repo.save(_candidate(text="v1", sample_count=1))
        db.execute(  # another component's write, not committed yet
            f"INSERT INTO {Tables.AGENT_PROMPT_CANDIDATE} "
            "(section_name, provider, text_hash, text) VALUES ('OTHER', 'ollama', 'h9', 'pending')"
        )

        class _StuckUndo:
            rolled_back = False

            def __getattr__(self, name):
                return getattr(db, name)

            def execute(self, sql, *args):
                if sql.startswith("ROLLBACK TO"):
                    raise sqlite3.OperationalError("database is locked")
                return db.execute(sql, *args)

            def rollback(self):
                _StuckUndo.rolled_back = True
                return db.rollback()

        repo._db = _StuckUndo()

        repo.save(_candidate(provider="zai", text="v1", sample_count=7))  # refused: same hash

        assert not _StuckUndo.rolled_back
        assert db.in_transaction
        pending = db.execute(
            f"SELECT COUNT(*) FROM {Tables.AGENT_PROMPT_CANDIDATE} WHERE section_name = 'OTHER'"
        ).fetchone()[0]
        assert pending == 1
        record = next(r for r in caplog.records if "Could not undo" in r.getMessage())
        assert "database is locked" in str(
            record.exc_info[1]
        )  # the undo's failure, not the write's

    def test_an_undo_with_nothing_left_to_undo_is_quiet(self, caplog):
        """A failed commit can end the transaction itself; that is not a stuck connection."""
        db = sqlite3.connect(":memory:")
        db.executescript(Schema.AGENT_PROMPT_CANDIDATE)
        repo = CandidateRepository(db)
        repo.save(_candidate(text="v1", sample_count=1))

        class _CommitEndedTheTransaction:
            def __getattr__(self, name):
                return getattr(db, name)

            def execute(self, sql, *args):
                if sql.startswith("RELEASE"):
                    raise sqlite3.OperationalError("database or disk is full")
                if sql.startswith("ROLLBACK TO"):
                    raise sqlite3.OperationalError(
                        "no such savepoint: victor_prompt_candidate_write"
                    )
                return db.execute(sql, *args)

        repo._db = _CommitEndedTheTransaction()
        # The module's own logger: an earlier test may have raised the level of a parent.
        caplog.set_level(logging.DEBUG, logger="victor.framework.rl.learners.candidate_repository")

        repo.save(_candidate(text="v2", sample_count=2))

        undo_logs = [
            r
            for r in caplog.records
            if "undo" in r.getMessage() or "already ended" in r.getMessage()
        ]
        assert [r.levelname for r in undo_logs] == ["DEBUG"]
        assert any("Could not write" in r.getMessage() for r in caplog.records)


class TestDelete:
    def test_delete_many_removes_rows(self, repo):
        repo.save(_candidate(text_hash="keep"))
        repo.save(_candidate(text_hash="drop", provider="xai"))
        repo.delete_many(["drop"], section_name="GROUNDING_RULES", provider="xai")
        loaded = repo.load_all()
        assert candidate_key("GROUNDING_RULES", "ollama") in loaded
        assert candidate_key("GROUNDING_RULES", "xai") not in loaded

    def test_delete_many_empty_is_noop(self, repo):
        repo.save(_candidate(text_hash="keep"))
        repo.delete_many([], section_name="GROUNDING_RULES", provider="ollama")
        assert repo.load_all()[candidate_key("GROUNDING_RULES", "ollama")]

    def test_pruning_does_not_commit_a_transaction_it_joined(self, tmp_path):
        db_path = tmp_path / "shared.db"
        db = sqlite3.connect(db_path)
        db.executescript(Schema.AGENT_PROMPT_CANDIDATE)
        reader = sqlite3.connect(db_path)
        repo = CandidateRepository(db)
        repo.save(_candidate(text_hash="drop"))
        db.execute(  # another component's write, not committed yet
            f"INSERT INTO {Tables.AGENT_PROMPT_CANDIDATE} "
            "(section_name, provider, text_hash, text) VALUES ('OTHER', 'ollama', 'h9', 'pending')"
        )

        repo.delete_many(["drop"], section_name="GROUNDING_RULES", provider="ollama")

        assert db.in_transaction  # still theirs to commit or roll back
        visible = f"SELECT text_hash FROM {Tables.AGENT_PROMPT_CANDIDATE} ORDER BY text_hash"
        assert reader.execute(visible).fetchall() == [("drop",)]  # nothing of this is durable yet
        db.commit()
        assert reader.execute(visible).fetchall() == [("h9",)]  # pruned; the pending row remains

    def test_pruning_on_a_closed_connection_is_logged_not_raised(self, repo, caplog):
        repo.save(_candidate(text_hash="drop"))
        db = repo._db
        db.close()

        repo.delete_many(["drop"], section_name="GROUNDING_RULES", provider="ollama")

        assert any("Could not write" in r.getMessage() for r in caplog.records)

    def test_pruning_one_provider_leaves_another_providers_row(self, repo):
        """A candidate is identified by section, provider and hash, pruning included."""
        repo.save(_candidate(text_hash="same"))
        repo.save(_candidate(text_hash="same", provider="zai"))

        repo.delete_many(["same"], section_name="GROUNDING_RULES", provider="ollama")

        loaded = repo.load_all()
        assert candidate_key("GROUNDING_RULES", "ollama") not in loaded
        assert candidate_key("GROUNDING_RULES", "zai") in loaded
