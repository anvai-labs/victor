"""A missing embedding package is explained once; other failures stay visible."""

from __future__ import annotations

import logging
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from victor.agent.orchestrator import AgentOrchestrator
from victor.agent.task_analyzer import TaskAnalyzer
from victor.storage.embeddings import availability
from victor.tools.semantic_selector import EmbeddingUnavailable

_LOGGERS = (
    "victor.storage.embeddings.availability",
    "victor.agent.task_analyzer",
    "victor.agent.orchestrator_metrics",
)


@pytest.fixture(autouse=True)
def fresh_notice(monkeypatch, caplog):
    monkeypatch.setattr(availability, "_notified", False)
    for name in _LOGGERS:
        caplog.set_level(logging.DEBUG, logger=name)


def _missing() -> ImportError:
    """The error EmbeddingService raises when the package is not installed."""
    error = ImportError("sentence-transformers could not be imported")
    error.__cause__ = ModuleNotFoundError("No module named 'sentence_transformers'")
    return error


def _wrapped(cause: BaseException) -> EmbeddingUnavailable:
    error = EmbeddingUnavailable("Local embedding service unavailable")
    error.__cause__ = cause
    return error


def _warnings(caplog) -> list[str]:
    return [
        r.getMessage()
        for r in caplog.records
        if r.name in _LOGGERS and r.levelno >= logging.WARNING
    ]


def _analyzer(error: Exception) -> TaskAnalyzer:
    analyzer = TaskAnalyzer()
    analyzer._task_classifier = SimpleNamespace(classify_sync=MagicMock(side_effect=error))
    analyzer._intent_classifier = SimpleNamespace(classify_intent_sync=MagicMock(side_effect=error))
    return analyzer


async def _preload(error: Exception) -> None:
    host = SimpleNamespace(
        semantic_selector=object(),
        _presentation=MagicMock(),
        tool_selector=SimpleNamespace(
            _embeddings_initialized=False,
            _ensure_semantic_embeddings_initialized=AsyncMock(side_effect=error),
        ),
    )
    await AgentOrchestrator._preload_embeddings(host)


async def test_a_missing_package_is_explained_once_across_components_and_turns(caplog):
    await _preload(_wrapped(_missing()))
    analyzer = _analyzer(_missing())
    for _ in range(3):
        analyzer.analyze("fix the parser", include_task_type=True, include_intent=True)

    (message,) = _warnings(caplog)
    assert "No module named 'sentence_transformers'" in message
    assert "keywords instead" in message
    assert "victor-ai[embeddings]" in message


async def test_other_failures_are_still_reported_every_time(caplog):
    await _preload(_wrapped(RuntimeError("bad index")))
    analyzer = _analyzer(RuntimeError("model crashed"))
    analyzer.analyze("fix the parser", include_task_type=True, include_intent=True)
    analyzer.analyze("fix the parser", include_task_type=True, include_intent=True)

    messages = _warnings(caplog)
    assert len([m for m in messages if "Failed to preload embeddings" in m]) == 1
    assert len([m for m in messages if "Task type classification failed" in m]) == 2
    assert len([m for m in messages if "Intent classification failed" in m]) == 2


def test_a_cause_chain_that_loops_ends():
    first, second = RuntimeError("a"), RuntimeError("b")
    first.__cause__, second.__cause__ = second, first
    assert availability.explain_missing_embeddings(first) is False
