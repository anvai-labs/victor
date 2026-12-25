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

"""Promoting a candidate must not quietly hardcode the completion markers.

``COMPLETION_GUIDANCE`` is the only f-string in the section module and the
section evolution targets most. A candidate's stored text is the *rendered*
output, so writing it back verbatim would bake ``VICTOR_FILE_DONE::`` into the
source and end ``completion_markers.py``'s role as the single definition of
those tokens — after which renaming a marker would change the detector and leave
the prompt still telling the model to emit the old one.
"""

import argparse
import importlib.util
import sqlite3
import sys
from pathlib import Path

import pytest

from victor.framework.rl.learners.candidate_repository import APPROVED_BY_PAIRED_TEST
from victor.core.completion_markers import (
    BLOCKED_MARKER,
    FILE_DONE_MARKER,
    SUMMARY_MARKER,
    TASK_DONE_MARKER,
)

_MODULE_PATH = Path(__file__).resolve().parents[3] / "scripts" / "prompt_candidates.py"
_spec = importlib.util.spec_from_file_location("prompt_candidates", _MODULE_PATH)
pc = importlib.util.module_from_spec(_spec)
# Register before executing: the module defines a dataclass, and dataclasses
# resolves annotations through sys.modules[cls.__module__].
sys.modules["prompt_candidates"] = pc
_spec.loader.exec_module(pc)


RENDERED = f"""TASK COMPLETION (MANDATORY):
1. {FILE_DONE_MARKER} Created/Modified <filename>
2. {TASK_DONE_MARKER} <what was fixed>
3. {SUMMARY_MARKER} <key findings>
4. {BLOCKED_MARKER} <reason>
- Signal completion ONCE."""


@pytest.mark.parametrize(
    "stamp",
    [
        '20260912_120000"; DROP TABLE agent_prompt_candidate; --',
        "20260912_120000\n",
        "２０２６０９１２_１２００００",
        "20260912_120000.extra",
    ],
)
def test_backup_rejects_identifier_injection_without_changes(stamp):
    with sqlite3.connect(":memory:") as con:
        con.execute("CREATE TABLE agent_prompt_candidate (text TEXT)")
        con.execute("INSERT INTO agent_prompt_candidate VALUES ('keep')")
        with pytest.raises(ValueError, match="Backup stamp"):
            pc._backup_candidates(con, stamp)
        assert con.execute("SELECT text FROM agent_prompt_candidate").fetchall() == [("keep",)]
        assert con.execute("SELECT count(*) FROM sqlite_master WHERE type='table'").fetchone() == (
            1,
        )


def test_backup_preserves_sql_shaped_values_as_data():
    hostile = "'); DROP TABLE agent_prompt_candidate; --"
    with sqlite3.connect(":memory:") as con:
        con.execute("CREATE TABLE agent_prompt_candidate (text TEXT)")
        con.execute("INSERT INTO agent_prompt_candidate VALUES (?)", (hostile,))
        assert pc._backup_candidates(con, "20260912_120000") == (
            "agent_prompt_candidate_backup_20260912_120000"
        )
        assert con.execute(
            "SELECT text FROM agent_prompt_candidate_backup_20260912_120000"
        ).fetchall() == [(hostile,)]
        assert con.execute("SELECT text FROM agent_prompt_candidate").fetchall() == [(hostile,)]


class TestRetemplatizing:
    def test_rendered_markers_become_interpolations_again(self):
        templatized, error = pc._retemplatize(RENDERED)

        assert error is None
        assert "{FILE_DONE_MARKER}" in templatized
        assert "{BLOCKED_MARKER}" in templatized
        assert FILE_DONE_MARKER not in templatized, "the literal value must not survive"

    def test_it_round_trips_exactly(self):
        """A lossy substitution would only surface at runtime, as a prompt the
        detector no longer matches."""
        templatized, error = pc._retemplatize(RENDERED)
        assert error is None

        rendered_again = templatized.format(
            FILE_DONE_MARKER=FILE_DONE_MARKER,
            TASK_DONE_MARKER=TASK_DONE_MARKER,
            SUMMARY_MARKER=SUMMARY_MARKER,
            BLOCKED_MARKER=BLOCKED_MARKER,
        )
        assert rendered_again == RENDERED

    def test_a_literal_brace_is_refused_rather_than_mangled(self):
        """An f-string would read it as an interpolation site."""
        _, error = pc._retemplatize(RENDERED + '\n- Emit {"status": "done"}.')
        assert error is not None
        assert "literal" in error

    def test_text_without_markers_is_refused(self):
        """If no marker survived the rewrite, the section lost its whole point."""
        _, error = pc._retemplatize("Some guidance with no markers at all.")
        assert error is not None
        assert "none of the completion markers" in error

    def test_longer_markers_are_substituted_first(self):
        """A marker that prefixes another must not corrupt it."""
        placeholders = list(pc._marker_placeholders())
        assert placeholders == sorted(placeholders, key=len, reverse=True)


class TestSectionRewriting:
    SOURCE = (
        'OTHER = """\nkeep me\n""".strip()\n\n'
        'COMPLETION_GUIDANCE = f"""\nold body\n""".strip()\n\n'
        "TRAILING = 1\n"
    )

    def test_it_replaces_only_the_named_section(self):
        out = pc._replace_section(self.SOURCE, "COMPLETION_GUIDANCE", "new body", True)

        assert "new body" in out
        assert "old body" not in out
        assert 'OTHER = """\nkeep me\n""".strip()' in out
        assert "TRAILING = 1" in out

    def test_the_f_prefix_is_preserved(self):
        out = pc._replace_section(self.SOURCE, "COMPLETION_GUIDANCE", "{FILE_DONE_MARKER}", True)
        assert 'COMPLETION_GUIDANCE = f"""' in out

    def test_a_plain_section_stays_plain(self):
        """Adding an f prefix to a section with braces would break the import."""
        out = pc._replace_section(self.SOURCE, "OTHER", "new", False)
        assert 'OTHER = """' in out
        assert 'OTHER = f"""' not in out

    def test_an_unknown_section_returns_none_rather_than_guessing(self):
        assert pc._replace_section(self.SOURCE, "NOT_A_SECTION", "x", False) is None

    def test_detects_which_sections_interpolate(self):
        assert pc._is_fstring_section(self.SOURCE, "COMPLETION_GUIDANCE") is True
        assert pc._is_fstring_section(self.SOURCE, "OTHER") is False


class TestTheShippedModuleSurvivesARoundTrip:
    """Rewriting the real section with its own text must be a no-op."""

    def test_promoting_the_shipped_text_reproduces_the_file(self):
        source = pc.SECTION_TEXTS_PATH.read_text()
        from victor.agent.prompt_section_texts import COMPLETION_GUIDANCE as shipped

        templatized, error = pc._retemplatize(shipped)
        assert error is None

        rewritten = pc._replace_section(source, "COMPLETION_GUIDANCE", templatized, True)
        assert rewritten is not None

        namespace: dict = {}
        exec(compile(rewritten, "rewritten", "exec"), namespace)
        assert namespace["COMPLETION_GUIDANCE"] == shipped

    def test_the_rewritten_module_still_imports(self):
        """A broken f-string here would take the whole agent down at import."""
        source = pc.SECTION_TEXTS_PATH.read_text()
        from victor.agent.prompt_section_texts import COMPLETION_GUIDANCE as shipped

        templatized, _ = pc._retemplatize(shipped)
        rewritten = pc._replace_section(source, "COMPLETION_GUIDANCE", templatized, True)

        compile(rewritten, "rewritten", "exec")  # raises SyntaxError if malformed


class TestPromotionRefusesUnprovenCandidates:
    def test_a_hold_candidate_is_refused_without_force(self, capsys, monkeypatch):
        cand = pc.Candidate(
            section_name="COMPLETION_GUIDANCE",
            provider="zai",
            text_hash="abc123def456",
            parent_hash="",
            text=RENDERED,
            generation=9,
            sample_count=51,
            is_active=0,
            requires_benchmark=1,
            benchmark_passed=0,
            benchmark_runs=0,
            benchmark_score=0.0,
            strategy_chain="gepa",
            created_at="2026-07-26",
        )
        monkeypatch.setattr(pc, "_load", lambda db: [cand])
        args = argparse.Namespace(db=Path("unused.db"), hash="abc123", apply=False, force=False)

        assert pc.cmd_promote(args) == 1
        assert "Refusing to promote a HOLD candidate" in capsys.readouterr().err


SCHEMA = """
CREATE TABLE agent_prompt_candidate (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    section_name TEXT NOT NULL, provider TEXT NOT NULL DEFAULT 'default',
    text_hash TEXT NOT NULL, text TEXT NOT NULL, generation INTEGER DEFAULT 0,
    parent_hash TEXT, created_at TEXT DEFAULT (datetime('now')),
    char_length INTEGER DEFAULT 0, benchmark_score REAL DEFAULT 0.0,
    benchmark_runs INTEGER DEFAULT 0, benchmark_passed INTEGER DEFAULT 0,
    sample_count INTEGER DEFAULT 0, is_active INTEGER DEFAULT 0,
    strategy_name TEXT DEFAULT 'gepa', strategy_chain TEXT DEFAULT 'gepa',
    requires_benchmark INTEGER DEFAULT 0,
    UNIQUE(section_name, provider, text_hash)
);
"""


class TestProposingAHandWrittenCandidate:
    """A human reading failure traces often sees the fix before reflection does.

    In one mbpp run the largest failure class was the agent renaming functions
    away from the identifiers the tests call — 16 of 48 tasks — and evolution
    did not surface it at all. Without a way to register a hand-written
    candidate, that fix could only be applied on faith. Registering it puts it
    through the same paired benchmark and McNemar gate an evolved one faces.
    """

    @staticmethod
    def _db(tmp_path):
        import sqlite3

        path = tmp_path / "victor.db"
        con = sqlite3.connect(path)
        con.executescript(SCHEMA)
        con.commit()
        con.close()
        return path

    @staticmethod
    def _args(db, tmp_path, text, section="GROUNDING_RULES", force=False):
        f = tmp_path / "cand.txt"
        f.write_text(text)
        return argparse.Namespace(
            db=db, section=section, file=str(f), provider="moonshot", force=force
        )

    def _seed(self):
        from victor.agent.prompt_section_texts import GROUNDING_RULES

        return GROUNDING_RULES

    def test_a_registered_candidate_is_inert_until_measured(self, tmp_path):
        import sqlite3

        db = self._db(tmp_path)
        text = self._seed().rstrip() + " Always match the identifiers the tests call."
        assert pc.cmd_propose(self._args(db, tmp_path, text)) == 0

        con = sqlite3.connect(db)
        row = con.execute(
            "SELECT requires_benchmark, is_active, strategy_name, generation "
            "FROM agent_prompt_candidate"
        ).fetchone()
        con.close()
        assert row == (1, 0, "human", 0), "must not serve before it is measured"

    def test_the_parent_is_the_shipped_seed(self, tmp_path):
        """Otherwise the audit reads the diff against the wrong text."""
        import sqlite3

        db = self._db(tmp_path)
        text = self._seed().rstrip() + " Always match the identifiers the tests call."
        pc.cmd_propose(self._args(db, tmp_path, text))

        con = sqlite3.connect(db)
        parent = con.execute("SELECT parent_hash FROM agent_prompt_candidate").fetchone()[0]
        con.close()
        assert parent == pc._md5(self._seed())

    def test_an_unknown_section_is_refused(self, tmp_path, capsys):
        db = self._db(tmp_path)
        args = self._args(db, tmp_path, "text", section="NOT_A_SECTION")
        assert pc.cmd_propose(args) == 1
        assert "Unknown section" in capsys.readouterr().err

    def test_text_identical_to_the_seed_is_refused(self, tmp_path, capsys):
        db = self._db(tmp_path)
        assert pc.cmd_propose(self._args(db, tmp_path, self._seed())) == 1
        assert "nothing to measure" in capsys.readouterr().out

    def test_an_empty_candidate_is_refused(self, tmp_path, capsys):
        db = self._db(tmp_path)
        assert pc.cmd_propose(self._args(db, tmp_path, "   \n")) == 1
        assert "empty" in capsys.readouterr().err

    def test_hand_written_text_is_not_exempt_from_hygiene(self, tmp_path, capsys):
        """A truncated tail is the same defect whoever wrote it."""
        db = self._db(tmp_path)
        text = self._seed().rstrip() + "\n- Read the error messages carefully and"
        assert pc.cmd_propose(self._args(db, tmp_path, text)) == 1
        assert "mid-sentence" in capsys.readouterr().err

    def test_force_overrides_hygiene(self, tmp_path):
        db = self._db(tmp_path)
        text = self._seed().rstrip() + "\n- Read the error messages carefully and"
        assert pc.cmd_propose(self._args(db, tmp_path, text, force=True)) == 0


class TestSeverityCountsDefectsNotAdvisories:
    """An advisory must not push a candidate into the bucket purge deletes.

    Every REJECT carried the same two lines: "unproven: N benchmark runs" and
    "SERVABLE despite the above". The second is a note that the candidate can
    already be injected — a reason to look sooner, not evidence against the
    text. Counted toward severity it turned every servable-but-unproven
    candidate into a REJECT, and purge deletes REJECTs. One --apply would have
    destroyed the best evolved candidate available, whose only fault was having
    1 benchmark run instead of 3.
    """

    @staticmethod
    def candidate(**overrides):
        from victor.agent.prompt_section_texts import GROUNDING_RULES

        defaults = {
            "section_name": "GROUNDING_RULES",
            "provider": "moonshot",
            "text_hash": "785071738065",
            "parent_hash": pc._md5(GROUNDING_RULES),
            "text": GROUNDING_RULES + " One extra grounded instruction, cleanly ended.",
            "generation": 1,
            "sample_count": 52,
            "is_active": 0,
            "requires_benchmark": 0,
            # The real candidate was gate-approved on 1 run, which is why it
            # read as "unproven" rather than "failed benchmark".
            "benchmark_passed": APPROVED_BY_PAIRED_TEST,
            "benchmark_runs": 1,
            "benchmark_score": 0.67,
            "strategy_chain": "gepa",
            "created_at": "2026-07-27",
        }
        defaults.update(overrides)
        return pc.Candidate(**defaults)

    def test_an_under_tested_servable_candidate_is_held_not_rejected(self):
        verdict, reasons = pc._verdict(self.candidate(), pc._baselines())

        assert verdict == "HOLD", "only defects decide severity"
        assert any("unproven" in r for r in reasons)
        assert any("SERVABLE" in r for r in reasons), "the advisory is still shown"

    def test_an_approval_of_an_earlier_rule_is_not_called_servable(self):
        """The runtime does not serve it, and it is one defect, not grounds to purge."""
        verdict, reasons = pc._verdict(self.candidate(benchmark_passed=1), pc._baselines())
        assert verdict == "HOLD"
        assert not any("SERVABLE" in r for r in reasons)
        assert any("not approved" in r for r in reasons)

    def test_the_advisory_is_reported_but_never_counted(self):
        """Shown to the operator, absent from the severity arithmetic."""
        held = self.candidate()
        verdict, reasons = pc._verdict(held, pc._baselines())
        defect_like = [r for r in reasons if "SERVABLE" not in r]
        assert len(defect_like) == 1 and verdict == "HOLD"

    def test_two_real_defects_still_reject(self):
        """The fix must not make REJECT unreachable."""
        verdict, _ = pc._verdict(
            self.candidate(parent_hash="staleparent1", text="Rules: do the thing and"),
            pc._baselines(),
        )
        assert verdict == "REJECT"

    def test_a_truncated_tail_alone_still_rejects(self):
        verdict, _ = pc._verdict(
            self.candidate(text="Base responses on tool output only and"), pc._baselines()
        )
        assert verdict == "REJECT"
