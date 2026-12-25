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

"""A derived index beside a feedback directory, so that a load reads only what changed.

:func:`victor.evaluation.runtime_feedback.load_runtime_evaluation_feedback` turns the
validated evaluation results saved in a directory into one calibrated overlay. Reading and
aggregating every result on every load takes time that grows with the evaluation history:
about 750 results and 27 MB after ten months on one machine, 165 ms on every chat-loop
start, and a chat loop is built on the way to the first prompt.

The index is two files beside the results:

- ``.runtime_feedback_answers.json`` is small. It holds the answers given so far, each
  with a digest of the directory it was computed from. A load reads it first.
- ``.runtime_feedback_payloads.json`` holds what reading each result produced, stamped
  with what the kernel reports about the file. It is read only when an answer has to be
  computed, and then only results that are new or changed are read again.

A load lists the directory, which costs one call per entry, so a process that starts with
its answer already kept spends a few milliseconds on the whole load.

Three rules keep a remembered read from hiding a change:

- A file is identified by its size, its times and its inode. An editor that replaces a
  file cannot keep all of them.
- A result that changed shortly before a load is read again and not remembered until it
  has been quiet for :data:`QUIET_AFTER_SECONDS`. The kernel stamps a change with a coarse
  clock, so a rewrite of the same size in the same tick as an earlier read is invisible to
  the stamp. This relies on the time of the last inode change, which on Linux and macOS
  no tool can set back. On Windows Python reports the creation time in its place, so
  there a same-size rewrite that keeps its modification time is not seen.
- An answer is remembered only when every result is quiet, with a digest of the whole
  directory. One result changing makes the next load compute again, and while results
  are arriving nothing is written: an evaluation run that saves a result before each
  agent is built reads the index, and rewrites it once it is over.

The index is derived state and never a source of truth. Both files are rebuilt when they
are missing, unreadable or were written by other code, an entry that is not what reading a
result produces is dropped, and nothing is taken from them that a full read of the
directory would not have produced. A directory that cannot be listed in full is not
answered from: only the file a caller named is read, as a load without the index reads
it, and nothing is remembered of that load. A result that cannot be examined is left out
as one that cannot be read is. Neither costs the directory its index.
"""

from __future__ import annotations

import copy
import errno
import fnmatch
import hashlib
import inspect
import json
import logging
import os
import tempfile
import threading
import time
from collections import OrderedDict
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterator, Optional, Protocol, Sequence

logger = logging.getLogger(__name__)

ANSWERS_FILENAME = ".runtime_feedback_answers.json"
PAYLOADS_FILENAME = ".runtime_feedback_payloads.json"
SCHEMA = "victor.runtime_feedback_index.v1"
# How long a result must have been unchanged before a read of it is remembered. It has
# to exceed the coarsest clock the kernel stamps a change with, with room to spare.
QUIET_AFTER_SECONDS = 5.0
# A question that is never asked twice must not grow the answers file without bound.
ANSWERS_PER_DIRECTORY = 16
# Answers kept per process. A long-lived server asks about a handful of directories.
ANSWERS_PER_PROCESS = 64
_PARTS = ("answers", "payloads")
_FILENAME = {"answers": ANSWERS_FILENAME, "payloads": PAYLOADS_FILENAME}
_STAMP_FIELDS = 4


@dataclass(frozen=True, order=True)
class Stamp:
    """What the kernel reports about a file, and so about its content, without reading it."""

    size: int
    modified_ns: int
    changed_ns: int
    inode: int

    def as_list(self) -> list[int]:
        return [self.size, self.modified_ns, self.changed_ns, self.inode]

    def last_change_ns(self, moment_ns: int) -> int:
        """When the file last changed, as far as the stamp can tell.

        A modification time ahead of the clock was set by hand, with ``os.utime`` or by a
        copy that keeps the times of a machine whose clock runs ahead. No later write
        reproduces it, so it does not keep the file fresh: such a file is as old as its
        last inode change. A time of last inode change ahead of the clock means the clock
        was stepped back, and that does keep the file fresh.
        """
        if self.modified_ns > moment_ns:
            return self.changed_ns
        return max(self.changed_ns, self.modified_ns)


@dataclass(frozen=True)
class Listing:
    """The files a load reads, as the kernel reports them at one moment."""

    # Entries of the feedback directory, by name.
    inside: dict[str, Stamp]
    # Files a caller named besides those, by full path.
    others: dict[str, Stamp]
    # Of all those, the ones that changed shortly before the listing.
    fresh: frozenset[str]
    # Whether the directory was listed in full. When it was not, nothing can be said
    # about it: not what it holds, and not that it holds nothing.
    listed: bool = True
    # Entries that matched, were there, and could not be examined: an I/O error and not a
    # file that went away between the listing and the examination. Such an entry is left
    # out like one that cannot be read, but while one is left out the directory is not
    # known to be empty.
    unexamined: int = 0

    @property
    def quiet(self) -> bool:
        """Whether the directory was listed and every file has been unchanged for longer
        than the quiet period."""
        return self.listed and not self.fresh

    def digest(self, logic: str) -> str:
        """Identify this state of these files, as seen by one version of the code.

        A name that is not valid text (it can happen on Linux) still has to give the
        same digest in every process, so it is encoded byte for byte.
        """
        lines = [
            f"{name}\0{stamp.size}\0{stamp.modified_ns}\0{stamp.changed_ns}\0{stamp.inode}"
            for name, stamp in sorted(self.inside.items())
        ]
        lines += [f"={path} {stamp.as_list()}" for path, stamp in sorted(self.others.items())]
        listing = "\n".join(lines)
        return hashlib.sha256(
            f"{logic}\0\0".encode("utf-8") + listing.encode("utf-8", "surrogateescape")
        ).hexdigest()


class FeedbackFiles(Protocol):
    """The two questions a load asks about the files of a feedback directory."""

    def names(self, pattern: str) -> list[str]: ...

    def payload(self, name: str) -> Optional[dict[str, Any]]: ...


def logic_digest(*modules: Any, note: str = "") -> str:
    """A digest of the source of the modules that derive what the index remembers.

    It is derived from the code itself, because a version that has to be raised by hand
    is forgotten: any change to how a result is read or aggregated invalidates every
    remembered file and answer. ``note`` names anything else the derivation depends on.
    Empty when the source is not available, in which case nothing is remembered in a file.
    """
    digest = hashlib.sha256()
    try:
        for module in modules:
            digest.update(inspect.getsource(module).encode("utf-8"))
    except (OSError, TypeError):
        return ""
    digest.update(b"\0")
    digest.update(note.encode("utf-8"))
    return digest.hexdigest()


def _now() -> float:
    return time.time()


def _stamp_of(path: Path) -> Optional[Stamp]:
    try:
        if not path.is_file():
            return None
        status = path.stat()
    except OSError:
        return None
    return Stamp(status.st_size, status.st_mtime_ns, status.st_ctime_ns, status.st_ino)


def list_files(directory: Path, patterns: Sequence[str], others: Sequence[Path] = ()) -> Listing:
    """List the files a load reads.

    Those are the entries of ``directory`` whose name matches one of ``patterns``, plus
    each existing regular file in ``others``. A directory that cannot be listed in full
    is reported as not listed; what was seen of it is not used. An entry that is there
    and cannot be examined is left out, as one that cannot be read is, and counted. An
    answer computed without one is remembered for the listing it was computed from, so
    a load that sees the whole directory computes once more and reads nothing again.
    """
    inside: dict[str, Stamp] = {}
    unexamined = 0
    listed = False
    try:
        with os.scandir(directory) as entries:
            for entry in entries:
                if entry.name in _FILENAME.values() or not any(
                    fnmatch.fnmatch(entry.name, pattern) for pattern in patterns
                ):
                    continue
                try:
                    if entry.is_file():
                        status = entry.stat()
                        inside[entry.name] = Stamp(
                            status.st_size,
                            status.st_mtime_ns,
                            status.st_ctime_ns,
                            status.st_ino,
                        )
                except OSError as error:
                    if error.errno not in (errno.ENOENT, errno.ENOTDIR):
                        unexamined += 1
        listed = True
    except OSError:
        pass
    if not listed:
        inside = {}
    named = {
        os.path.abspath(other): stamp for other in others if (stamp := _stamp_of(other)) is not None
    }
    moment_ns = int(_now() * 1e9)
    fresh = frozenset(
        path
        for path, stamp in {**inside, **named}.items()
        if stamp.last_change_ns(moment_ns) > moment_ns - int(QUIET_AFTER_SECONDS * 1e9)
    )
    return Listing(inside, named, fresh, listed, unexamined)


class Memory:
    """Answers remembered in one process, each with the state it was computed from."""

    def __init__(self, capacity: int = ANSWERS_PER_PROCESS) -> None:
        self._capacity = capacity
        self._answers: OrderedDict[tuple[str, str, str], Any] = OrderedDict()
        self._lock = threading.RLock()

    def answer(self, key: tuple[str, str, str]) -> tuple[bool, Any]:
        """Whether the key was remembered, and a copy of its answer.

        A copy, because a caller that changes what it was given must not change what the
        next caller is given.
        """
        with self._lock:
            if key not in self._answers:
                return False, None
            self._answers.move_to_end(key)
            return True, copy.deepcopy(self._answers[key])

    def remember(self, key: tuple[str, str, str], answer: Any) -> None:
        with self._lock:
            self._answers[key] = copy.deepcopy(answer)
            self._answers.move_to_end(key)
            while len(self._answers) > self._capacity:
                self._answers.popitem(last=False)

    def clear(self) -> None:
        with self._lock:
            self._answers.clear()


_MEMORY = Memory()


def clear_remembered_answers() -> None:
    """Forget every answer remembered in this process."""
    _MEMORY.clear()


def _accept_any(payload: Any) -> bool:
    return True


def _empty_document(logic: str, part: str) -> dict[str, Any]:
    return {"schema": SCHEMA, "logic": logic, part: {}}


def _is_well_formed(value: Any, logic: str, part: str) -> bool:
    """Whether ``value`` is an index file this code can take entries of ``part`` from.

    One malformed entry is enough to doubt the rest, so a file is taken or discarded as
    a whole. What a payload must look like is the caller's to say, and is not decided here.
    """
    if (
        not isinstance(value, dict)
        or set(value) != {"schema", "logic", part}
        or value["schema"] != SCHEMA
        or value["logic"] != logic
        or not isinstance(value[part], dict)
    ):
        return False
    if part == "payloads":
        for entry in value[part].values():
            stamp = entry.get("stamp") if isinstance(entry, dict) else None
            if (
                not isinstance(stamp, list)
                or len(stamp) != _STAMP_FIELDS
                or not all(
                    isinstance(number, int) and not isinstance(number, bool) for number in stamp
                )
                or "payload" not in entry
            ):
                return False
    else:
        for record in value[part].values():
            state = record.get("state") if isinstance(record, dict) else None
            if (
                not isinstance(record, dict)
                or set(record) != {"state", "answer"}
                or not isinstance(state, str)
                or len(state) != 64
                or not set(state) <= set("0123456789abcdef")
            ):
                return False
    return True


def _read_document(
    path: Path, logic: str, part: str, accept: Callable[[Any], bool]
) -> tuple[dict[str, Any], bool]:
    """One index file as a document, and whether anything in it had to be started over.

    An entry whose payload is not what the caller accepts is dropped, so that the result
    is read again, and the file is written again without it.
    """
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return _empty_document(logic, part), True
    if not _is_well_formed(document, logic, part):
        return _empty_document(logic, part), True
    if part == "payloads":
        kept = {
            name: entry for name, entry in document["payloads"].items() if accept(entry["payload"])
        }
        if len(kept) != len(document["payloads"]):
            document["payloads"] = kept
            return document, True
    return document, False


# Files this process already complained about, so that it complains once.
_UNWRITABLE: set[Path] = set()


def _write_document(path: Path, document: dict[str, Any]) -> bool:
    """Replace one index file in a step, so a reader never sees it half written."""
    temporary: Optional[str] = None
    try:
        with tempfile.NamedTemporaryFile(
            "w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            temporary = handle.name
            handle.write(json.dumps(document, separators=(",", ":"), allow_nan=False))
        os.replace(temporary, path)
        temporary = None
        return True
    except OSError as error:
        # A directory that cannot be written to is an ordinary situation, such as a
        # read-only profile, and costs only the next load reading the results again.
        logger.debug("Runtime feedback index was not written: %s", error)
        return False
    except (TypeError, ValueError) as error:
        # A directory cannot be indexed while it holds such a result. That is worth
        # knowing, and worth saying once.
        if path not in _UNWRITABLE:
            _UNWRITABLE.add(path)
            logger.warning(
                "The runtime feedback index %s could not be written (%s), so its answers "
                "are computed again at every start.",
                path.name,
                error,
            )
        return False
    finally:
        if temporary is not None:
            try:
                os.unlink(temporary)
            except OSError:
                pass


class FeedbackIndex:
    """One feedback directory as one load sees it.

    It answers the two questions a load asks about files, ``names`` and ``payload``, and
    remembers answers with ``remember``. A payload handed out belongs to the index:
    callers read it and never change it.

    ``accept`` says what a payload must look like to be used in place of reading its file.
    """

    def __init__(
        self,
        directory: Path,
        *,
        patterns: Sequence[str],
        read: Callable[[Path], Optional[dict[str, Any]]],
        others: Sequence[Path] = (),
        logic: str = "",
        memory: Optional[Memory] = None,
        accept: Callable[[Any], bool] = _accept_any,
    ) -> None:
        # Absolute, so that a result is read the same way whichever spelling of the
        # directory a caller used, and what is remembered of it fits them all.
        self.directory = Path(os.path.abspath(directory))
        self._listing = list_files(self.directory, patterns, others)
        self.version = self._listing.digest(logic)
        self._read = read
        self._logic = logic
        self._memory = memory if memory is not None else _MEMORY
        self._accept = accept
        self._place = os.path.normcase(os.path.abspath(directory))
        # Each file is read when a load first needs what it holds.
        self._documents: dict[str, Optional[dict[str, Any]]] = {
            "answers": None,
            "payloads": None,
        }
        self._changed: set[str] = set()
        self._read_count = 0

    @property
    def read_count(self) -> int:
        """How many files this load had to read because they were new or changed."""
        return self._read_count

    @property
    def listed(self) -> bool:
        """Whether the directory was listed in full, and so can be answered from."""
        return self._listing.listed

    @property
    def _any(self) -> bool:
        """Whether the load has any file to read."""
        return bool(self._listing.inside or self._listing.others)

    def __contains__(self, name: str) -> bool:
        return self._listing.listed and name in self._listing.inside

    def names(self, pattern: str) -> list[str]:
        if not self._listing.listed:
            return []
        return sorted(name for name in self._listing.inside if fnmatch.fnmatch(name, pattern))

    def payload(self, name: str) -> Optional[dict[str, Any]]:
        """What reading ``name`` produced.

        Remembered while the file is unchanged and had been quiet when it was read. A
        result that changed shortly before this load is read now and not remembered: it
        is read again at every load until it is quiet. A file that is not there reads as
        nothing, as it does for a caller that opens it.
        """
        stamp = self._listing.inside.get(name)
        if stamp is None:
            return None
        if name in self._listing.fresh:
            self._read_count += 1
            return self._read(self.directory / name)
        remembered = self._part("payloads").get(name)
        if (
            isinstance(remembered, dict)
            and remembered["stamp"] == stamp.as_list()
            and self._accept(remembered["payload"])
        ):
            return remembered["payload"]
        payload = self._read(self.directory / name)
        self._read_count += 1
        self._part("payloads")[name] = {"stamp": stamp.as_list(), "payload": payload}
        self._changed.add("payloads")
        return payload

    def answer_remembered(self, question: str) -> tuple[bool, Any]:
        """Whether this process answered ``question`` for this state of the directory."""
        if not self._listing.quiet:
            return False, None
        return self._memory.answer((self._place, self.version, question))

    def answer_kept(self, question: str) -> tuple[bool, Any]:
        """Whether a file holds an answer to ``question`` for this state of the directory.

        The caller checks that what it reads back is the answer that was kept.
        """
        if not self._listing.quiet:
            return False, None
        record = self._part("answers").get(question)
        if not isinstance(record, dict) or record["state"] != self.version:
            return False, None
        return True, record["answer"]

    def remember(self, question: str, answer: Any, kept: Optional[dict[str, Any]] = None) -> None:
        """Remember ``answer`` for this state of the directory, and in a file when ``kept``.

        ``kept`` is the answer as data that reads back equal to it. Nothing is remembered
        while a result changed shortly before this load, or when the directory was not
        listed in full: such an answer may not hold a moment later.
        """
        if not self._listing.quiet or not self._any:
            # Nor is there anything to remember about a directory without files.
            return
        self._memory.remember((self._place, self.version, question), answer)
        if kept is None:
            return
        answers = self._part("answers")
        answers.pop(question, None)
        answers[question] = {"state": self.version, "answer": kept}
        while len(answers) > ANSWERS_PER_DIRECTORY:
            answers.pop(next(iter(answers)))
        self._changed.add("answers")

    def flush(self) -> None:
        """Write each file of the index that this load changed, once the results are quiet.

        While results are still arriving the index is read for the older ones and
        written when they have settled.
        """
        if not self._logic or not self._listing.listed:
            # Without a digest of the deriving code nothing in a file can be dated, and
            # about a directory that was not listed nothing was learned.
            return
        if not self._any:
            if self._listing.unexamined:
                # An entry that could not be examined may be a result. The directory looks
                # empty only because of it, and its index is left for a load that can see.
                return
            # A directory without files has nothing to remember.
            for name in _FILENAME.values():
                try:
                    (self.directory / name).unlink(missing_ok=True)
                except OSError:
                    pass
            return
        payloads = self._documents["payloads"]
        if payloads is not None:
            for name in [name for name in payloads["payloads"] if name not in self._listing.inside]:
                del payloads["payloads"][name]
                self._changed.add("payloads")
        for part in _PARTS:
            document = self._documents[part]
            if document is None or part not in self._changed:
                continue
            if part == "payloads" and not self._listing.quiet:
                # Results are still arriving. What was learned about them is written
                # when they have settled, not once per result.
                continue
            path = self.directory / _FILENAME[part]
            if document[part]:
                if _write_document(path, document) and part == "payloads" and self._read_count:
                    logger.debug(
                        "Runtime feedback index updated for %s: %d of %d results read",
                        self.directory,
                        self._read_count,
                        len(document[part]),
                    )
            else:
                try:
                    path.unlink(missing_ok=True)
                except OSError:
                    pass
            self._changed.discard(part)

    def _part(self, part: str) -> dict[str, Any]:
        document = self._load(part)
        return document[part]  # type: ignore[no-any-return]

    def _load(self, part: str) -> dict[str, Any]:
        if self._documents[part] is not None:
            return self._documents[part]  # type: ignore[return-value]
        if not self._logic:
            self._documents[part] = _empty_document(self._logic, part)
            return self._documents[part]  # type: ignore[return-value]
        document, restarted = _read_document(
            self.directory / _FILENAME[part], self._logic, part, self._accept
        )
        self._documents[part] = document
        if restarted:
            self._changed.add(part)
        return document


@contextmanager
def feedback_index(
    directory: Path,
    *,
    patterns: Sequence[str],
    read: Callable[[Path], Optional[dict[str, Any]]],
    others: Sequence[Path] = (),
    logic: str = "",
    memory: Optional[Memory] = None,
    accept: Callable[[Any], bool] = _accept_any,
) -> Iterator[FeedbackIndex]:
    """Open one feedback directory for a load and keep what the load learned afterwards."""
    index = FeedbackIndex(
        directory,
        patterns=patterns,
        read=read,
        others=others,
        logic=logic,
        memory=memory,
        accept=accept,
    )
    try:
        yield index
    finally:
        index.flush()


__all__ = [
    "ANSWERS_FILENAME",
    "ANSWERS_PER_DIRECTORY",
    "ANSWERS_PER_PROCESS",
    "PAYLOADS_FILENAME",
    "FeedbackFiles",
    "FeedbackIndex",
    "Listing",
    "Memory",
    "QUIET_AFTER_SECONDS",
    "SCHEMA",
    "Stamp",
    "clear_remembered_answers",
    "feedback_index",
    "list_files",
    "logic_digest",
]
