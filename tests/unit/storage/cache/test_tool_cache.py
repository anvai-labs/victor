"""Owned connection cleanup preserves persisted tool-cache data."""

import sqlite3
from unittest.mock import MagicMock

import pytest

from victor.storage.cache.config import CacheConfig
from victor.storage.cache.tool_cache import ToolCache


def test_close_releases_handle_and_preserves_persisted_entries(tmp_path):
    config = CacheConfig(disk_path=tmp_path, enable_memory=False)
    cache = ToolCache(60, ["read"], config, MagicMock())
    cache.set("read", {"path": "a.py"}, "persisted")
    db = cache.cache._disk_cache._db
    cache.close()
    cache.close()
    with pytest.raises(sqlite3.ProgrammingError, match="closed"):
        db.execute("SELECT 1")
    reopened = ToolCache(60, ["read"], config, MagicMock())
    try:
        assert reopened.get("read", {"path": "a.py"}) == "persisted"
    finally:
        reopened.close()


def test_owned_cache_close_failure_is_not_hidden(tmp_path):
    cache = ToolCache(60, [], CacheConfig(disk_path=tmp_path), MagicMock())
    disk = cache.cache._disk_cache
    real_close = disk.close
    disk.close = MagicMock(side_effect=OSError("disk close failed"))
    try:
        with pytest.raises(OSError, match="disk close failed"):
            cache.close()
    finally:
        real_close()


def _cache(tmp_path):
    return ToolCache(
        ttl=600, allowlist=["read"], cache_config=CacheConfig(disk_path=tmp_path / "cache")
    )


def test_relative_paths_do_not_share_entries_across_directories(tmp_path, monkeypatch):
    """``read {"path": "notes.md"}`` in two working directories is two different files."""
    first, second = tmp_path / "first", tmp_path / "second"
    first.mkdir()
    second.mkdir()
    cache = _cache(tmp_path)
    try:
        monkeypatch.chdir(first)
        cache.set("read", {"path": "notes.md"}, "from first")
        monkeypatch.chdir(second)
        assert cache.get("read", {"path": "notes.md"}) is None
        cache.set("read", {"path": "notes.md"}, "from second")
        monkeypatch.chdir(first)
        assert cache.get("read", {"path": "notes.md"}) == "from first"
        monkeypatch.chdir(second)
        assert cache.get("read", {"path": "notes.md"}) == "from second"
    finally:
        cache.close()


def test_relative_and_absolute_paths_to_the_same_file_share_one_entry(tmp_path, monkeypatch):
    first = tmp_path / "first"
    first.mkdir()
    monkeypatch.chdir(first)
    cache = _cache(tmp_path)
    try:
        cache.set("read", {"path": "notes.md"}, "content")
        assert cache.get("read", {"path": str(first / "notes.md")}) == "content"
    finally:
        cache.close()


def test_invalidation_by_relative_path_only_touches_the_current_directory(tmp_path, monkeypatch):
    first, second = tmp_path / "first", tmp_path / "second"
    first.mkdir()
    second.mkdir()
    cache = _cache(tmp_path)
    try:
        monkeypatch.chdir(first)
        cache.set("read", {"path": "notes.md"}, "from first")
        monkeypatch.chdir(second)
        cache.set("read", {"path": "notes.md"}, "from second")
        cache.invalidate_paths(["notes.md"])
        assert cache.get("read", {"path": "notes.md"}) is None
        monkeypatch.chdir(first)
        assert cache.get("read", {"path": "notes.md"}) == "from first"
    finally:
        cache.close()
