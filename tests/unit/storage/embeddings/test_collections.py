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

"""Starting a collection loads no embedding model.

Loading the model imports torch and reads its weights: five seconds and close to
a gigabyte on one machine, on the event loop of every chat. A chat start builds
the skill matcher's collection unconditionally, and that asked the model for a
number it did not need: the width of an empty collection, or the width to check
a cache against. Both are now answered without the model. It is loaded with the
first text that is embedded or, where there are skills to match, ahead of the
first message in a worker thread.
"""

from __future__ import annotations

import asyncio
import sys
import threading
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from victor.storage.embeddings.collections import CollectionItem, StaticEmbeddingCollection
from victor.storage.embeddings.service import EmbeddingService

WIDTH = 3
LETTERS = "abcdefghijklmnopqrstuvwxyz"


def _vector(text: str, width: int = WIDTH) -> np.ndarray:
    """A vector a search can tell apart: how often each of the first letters occurs."""
    return np.array([text.count(letter) for letter in LETTERS[:width]], dtype=np.float32)


def _items() -> list[CollectionItem]:
    return [CollectionItem(id="a", text="aaa"), CollectionItem(id="b", text="bbb")]


class _Service:
    """An embedding service that counts how often it had to load its model.

    Embedding a text loads the model. So does asking for ``dimension``, the
    property that loads it to learn its width; ``known_dimension`` does not.
    """

    model_name = "test-model"

    def __init__(self, width: int = WIDTH, *, loaded: bool = False) -> None:
        self.width = width
        self.loaded = loaded
        self.loads = 0
        self.embedded: list[str] = []

    @property
    def known_dimension(self) -> int | None:
        return self.width if self.loaded else None

    @property
    def is_loaded(self) -> bool:
        return self.loaded

    @property
    def dimension(self) -> int:
        self._load()
        return self.width

    def _load(self) -> None:
        if not self.loaded:
            self.loads += 1
            self.loaded = True

    def embed_batch_sync(self, texts: list[str]) -> np.ndarray:
        self._load()
        self.embedded.extend(texts)
        return np.array([_vector(text, self.width) for text in texts], dtype=np.float32)

    async def embed_batch(self, texts: list[str]) -> np.ndarray:
        return self.embed_batch_sync(texts)

    def embed_text_sync(self, text: str) -> np.ndarray:
        return self.embed_batch_sync([text])[0]

    async def embed_text(self, text: str) -> np.ndarray:
        return self.embed_text_sync(text)


class _WithoutAModel(_Service):
    """The service as it is where the model cannot be loaded: every text becomes a
    stand-in vector of the default width, and nothing is ever loaded."""

    def __init__(self) -> None:
        super().__init__(width=4)

    def embed_batch_sync(self, texts: list[str]) -> np.ndarray:
        self.embedded.extend(texts)
        return np.zeros((len(texts), 384), dtype=np.float32)


def _collection(tmp_path: Path, service: Any) -> StaticEmbeddingCollection:
    return StaticEmbeddingCollection("under-test", cache_dir=tmp_path, embedding_service=service)


def _written(tmp_path: Path, service: Any) -> StaticEmbeddingCollection:
    """A collection with its cache on disk, written by a process that had the model."""
    writer = _collection(tmp_path, service)
    writer.initialize_sync(_items())
    assert writer.cache_file.exists()
    return writer


# --- an empty collection -------------------------------------------------------------------------


def test_an_empty_collection_asks_nothing_of_the_model(tmp_path):
    service = _Service()
    collection = _collection(tmp_path, service)

    collection.initialize_sync([])

    assert service.loads == 0, "an empty collection loaded the model to learn a width"
    assert collection.size == 0
    assert collection.is_initialized is False
    assert collection._embeddings is None
    assert collection.search_sync("anything") == []
    assert service.loads == 0, "searching an empty collection loaded the model"


async def test_an_empty_collection_asks_nothing_of_the_model_when_made_asynchronously(tmp_path):
    service = _Service()
    collection = _collection(tmp_path, service)

    await collection.initialize([])

    assert service.loads == 0, "an empty collection loaded the model to learn a width"
    assert collection.size == 0
    assert collection.is_initialized is False
    assert await collection.search("anything") == []
    assert service.loads == 0


# --- a collection that is remembered ------------------------------------------------------------


def test_a_valid_cache_is_used_without_loading_the_model(tmp_path):
    writer = _written(tmp_path, _Service(loaded=True))

    # A process that has just started: the model is not loaded.
    service = _Service()
    reader = _collection(tmp_path, service)
    reader.initialize_sync(_items())

    assert service.loads == 0, "checking the cache against the model loaded the model"
    assert service.embedded == []
    assert reader._item_ids == ["a", "b"]
    np.testing.assert_array_equal(reader._embeddings, writer._embeddings)
    assert reader.cache_file.exists()


async def test_a_valid_cache_is_used_without_loading_the_model_when_made_asynchronously(tmp_path):
    _written(tmp_path, _Service(loaded=True))
    service = _Service()
    reader = _collection(tmp_path, service)

    await reader.initialize(_items())

    assert service.loads == 0, "checking the cache against the model loaded the model"
    assert reader._item_ids == ["a", "b"]
    assert reader.cache_file.exists()


async def test_the_first_search_loads_the_model(tmp_path):
    _written(tmp_path, _Service(loaded=True))
    service = _Service()
    reader = _collection(tmp_path, service)
    await reader.initialize(_items())

    results = await reader.search("aa", threshold=0.5)

    assert service.loads == 1, "searching did not load the model"
    assert [item.id for item, _ in results] == ["a"]


def test_a_cache_of_another_width_than_the_loaded_model_is_computed_again(tmp_path):
    _written(tmp_path, _Service(loaded=True))

    # The same model name, and a model of another width already loaded in this process.
    service = _Service(width=4, loaded=True)
    reader = _collection(tmp_path, service)
    reader.initialize_sync(_items())

    assert reader._embeddings.shape == (2, 4)
    assert service.embedded == ["aaa", "bbb"]


def test_a_search_with_a_model_of_another_width_embeds_the_items_again(tmp_path):
    """The classifiers initialise a collection once, so a search that finds that the
    remembered vectors do not fit must put them right itself."""
    _written(tmp_path, _Service(loaded=True))
    service = _Service(width=4)
    reader = _collection(tmp_path, service)
    reader.initialize_sync(_items())
    assert reader._embeddings.shape == (2, 3)

    assert [item.id for item, _ in reader.search_sync("aa", threshold=0.5)] == ["a"]

    assert service.loads == 1
    assert reader._embeddings.shape == (2, 4)
    assert service.embedded == ["aa", "aaa", "bbb"]
    # The new vectors are the ones remembered.
    later = _Service(width=4, loaded=True)
    _collection(tmp_path, later).initialize_sync(_items())
    assert later.embedded == []


async def test_async_searches_of_another_width_embed_the_items_again_once(tmp_path):
    _written(tmp_path, _Service(loaded=True))

    class _Yielding(_Service):
        async def embed_batch(self, texts: list[str]) -> np.ndarray:
            await asyncio.sleep(0)
            return self.embed_batch_sync(texts)

    service = _Yielding(width=4)
    reader = _collection(tmp_path, service)
    await reader.initialize(_items())

    found = await asyncio.gather(*(reader.search("aa", threshold=0.5) for _ in range(3)))

    assert [[item.id for item, _ in results] for results in found] == [["a"]] * 3
    assert service.embedded.count("aaa") == 1, "each search embedded the items again"


async def test_a_collection_emptied_during_a_search_gives_no_results(tmp_path):
    class _Emptying(_Service):
        async def embed_text(self, text: str) -> np.ndarray:
            await collection.initialize([])
            return self.embed_text_sync(text)

    collection = _collection(tmp_path, _Emptying())
    collection.initialize_sync(_items())

    assert await collection.search("aa") == []


def test_a_search_without_a_model_keeps_what_was_remembered(tmp_path):
    """Where the model cannot be loaded a query is a stand-in vector of the default
    width. That is no reason to throw away a cache that was good."""
    _written(tmp_path, _Service(width=4, loaded=True))
    service = _WithoutAModel()
    reader = _collection(tmp_path, service)
    reader.initialize_sync(_items())

    assert reader.search_sync("aa") == []

    assert reader.cache_file.exists()
    assert reader.is_initialized


async def test_a_stand_in_query_does_not_embed_a_good_collection_again(tmp_path):
    """The query was a stand-in and the model got loaded meanwhile: the vectors held
    are of the model's width, whatever the query's."""
    _written(tmp_path, _Service(loaded=True))

    class _LateLoad(_Service):
        async def embed_text(self, text: str) -> np.ndarray:
            self.loaded = True
            return np.zeros(384, dtype=np.float32)

    service = _LateLoad()
    reader = _collection(tmp_path, service)
    await reader.initialize(_items())

    assert await reader.search("aa") == []
    assert service.embedded == []


@pytest.mark.parametrize("asynchronous", [True, False])
async def test_vectors_of_a_failed_embedding_are_not_remembered(tmp_path, asynchronous):
    collection = _collection(tmp_path, _WithoutAModel())

    if asynchronous:
        await collection.initialize(_items())
    else:
        collection.initialize_sync(_items())

    assert not collection.cache_file.exists(), "zeros were saved as the items' embeddings"


def test_remembered_zeros_are_computed_again(tmp_path):
    """An earlier version saved the zeros of a failed embedding as if they were real."""
    writer = _written(tmp_path, _Service(loaded=True))
    writer._embeddings = np.zeros_like(writer._embeddings)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(np, "any", lambda _: True)
        writer._save_to_cache(writer._items_hash)

    service = _Service()
    reader = _collection(tmp_path, service)
    reader.initialize_sync(_items())

    assert service.embedded == ["aaa", "bbb"]


# --- what a chat start builds ---------------------------------------------------------------------


async def test_a_skill_matcher_without_skills_loads_no_model(tmp_path, monkeypatch):
    """Every chat start builds the skill matcher. With no skill to embed, it asked
    the model for a width, for nothing."""
    from victor.framework.skill_matcher import SkillMatcher

    loads: list[int] = []
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setattr(EmbeddingService, "_ensure_model_loaded", lambda self: loads.append(1))
    registry = SimpleNamespace(list_all=lambda: [])
    matcher = SkillMatcher()

    await matcher.initialize(registry)

    assert matcher.initialized
    assert matcher.skills == {}
    assert matcher._warming is None, "a skill matcher without skills loads the embedding model"
    assert loads == [], "a skill matcher without skills loaded the embedding model"


def _registry() -> SimpleNamespace:
    skill = SimpleNamespace(name="a", description="aaa", tags=[], category="test")
    return SimpleNamespace(list_all=lambda: [skill])


async def test_a_skill_matcher_with_skills_loads_the_model_in_a_worker_thread(
    tmp_path, monkeypatch
):
    """Skills are matched synchronously on the event loop when a message arrives, so
    the load that needs must not be left to that moment."""
    from victor.framework.skill_matcher import SkillMatcher

    threads: list[threading.Thread] = []

    class _Warming(_Service):
        def warm_up(self) -> None:
            threads.append(threading.current_thread())
            self._load()

    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    matcher = SkillMatcher()
    matcher._collection = _collection(tmp_path, _Service(loaded=True))
    await matcher.initialize(_registry())
    assert matcher._warming is None, "a loaded model was loaded again"

    failing = _WithoutAModel()
    matcher._collection = StaticEmbeddingCollection(
        "never-embedded", cache_dir=tmp_path, embedding_service=failing
    )
    await matcher.initialize(_registry())
    assert failing.embedded and matcher._warming is None, "a load that just failed was repeated"

    service = _Warming()
    matcher._collection = _collection(tmp_path, service)
    await matcher.initialize(_registry())
    await matcher._warming

    assert service.loads == 1
    assert threads and threads[0] is not threading.main_thread()


def test_a_warm_up_loads_the_model(monkeypatch):
    loads: list[int] = []
    monkeypatch.setattr(EmbeddingService, "_ensure_model_loaded", lambda self: loads.append(1))

    EmbeddingService().warm_up()

    assert loads == [1]


def test_a_load_leaves_stderr_alone(monkeypatch):
    """A load in a worker thread runs beside a UI that swaps ``sys.stderr`` too."""
    bars = [True]
    seen: list[tuple[Any, bool]] = []

    class _Model:
        device = "cpu"

        def __init__(self, *args: Any, **kwargs: Any) -> None:
            seen.append((sys.stderr, bars[0]))

        def get_sentence_embedding_dimension(self) -> int:
            return WIDTH

    monkeypatch.setitem(
        sys.modules, "sentence_transformers", SimpleNamespace(SentenceTransformer=_Model)
    )
    monkeypatch.setitem(
        sys.modules,
        "transformers.utils.logging",
        SimpleNamespace(
            is_progress_bar_enabled=lambda: bars[0],
            disable_progress_bar=lambda: bars.__setitem__(0, False),
            enable_progress_bar=lambda: bars.__setitem__(0, True),
        ),
    )
    stderr = sys.stderr
    service = EmbeddingService(model_name="a-model")

    service.warm_up()

    assert service.known_dimension == WIDTH
    assert seen == [(stderr, False)], "the load replaced stderr or drew a progress bar"
    assert bars == [True], "progress bars stayed off for the rest of the process"


def test_a_failed_warm_up_is_left_to_the_first_search(monkeypatch):
    def fail(self: EmbeddingService) -> None:
        raise ImportError("no sentence-transformers")

    monkeypatch.setattr(EmbeddingService, "_ensure_model_loaded", fail)

    EmbeddingService().warm_up()
