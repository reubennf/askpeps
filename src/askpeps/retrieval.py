"""Hybrid retrieval: BM25 and dense search, fused with Reciprocal Rank Fusion, then reranked."""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import Protocol

from askpeps.bm25 import BM25Index
from askpeps.chunking import Chunk
from askpeps.models import Embedder, Reranker
from askpeps.store import VectorStore


class Mode(StrEnum):
    BM25 = "bm25"
    DENSE = "dense"
    HYBRID = "hybrid"
    HYBRID_RERANK = "hybrid+rerank"


@dataclass(frozen=True)
class Hit:
    chunk: Chunk
    score: float


def reciprocal_rank_fusion(rankings: Sequence[Sequence[int]], k: int = 60) -> list[tuple[int, float]]:
    """Merge ranked lists by summing 1 / (k + rank). Uses ranks only, so the scales of
    BM25 and cosine scores never need to be compared."""
    fused: dict[int, float] = {}
    for ranking in rankings:
        for rank, doc_id in enumerate(ranking, start=1):
            fused[doc_id] = fused.get(doc_id, 0.0) + 1.0 / (k + rank)
    return sorted(fused.items(), key=lambda item: item[1], reverse=True)


class Searcher(Protocol):
    def search(self, query: str, k: int = 6, mode: Mode | str | None = None) -> list[Hit]: ...


class CachedSearcher:
    """Replays saved search results, so an answer eval can run without the embedding models."""

    def __init__(self, results: dict[str, list[Hit]]) -> None:
        self.results = results

    def search(self, query: str, k: int = 6, mode: Mode | str | None = None) -> list[Hit]:
        if query not in self.results:
            raise KeyError(f"no saved search results for {query!r}; rerun `askpeps retrieve`")
        return self.results[query][:k]


class Retriever:
    def __init__(
        self,
        chunks: Sequence[Chunk],
        bm25: BM25Index,
        store: VectorStore | None = None,
        embedder: Embedder | None = None,
        reranker: Reranker | None = None,
        candidates: int = 50,
        rerank_top: int = 30,
    ) -> None:
        self.chunks = list(chunks)
        self.bm25 = bm25
        self.store = store
        self.embedder = embedder
        self.reranker = reranker
        self.candidates = candidates
        self.rerank_top = rerank_top
        self.last_timings: dict[str, float] = {}

    @property
    def default_mode(self) -> Mode:
        if self.store is None or self.embedder is None:
            return Mode.BM25
        return Mode.HYBRID_RERANK if self.reranker is not None else Mode.HYBRID

    def search(self, query: str, k: int = 6, mode: Mode | str | None = None) -> list[Hit]:
        mode = Mode(mode) if mode is not None else self.default_mode
        timings: dict[str, float] = {}

        ranked: list[tuple[int, float]]
        if mode is Mode.BM25:
            ranked = self._timed(timings, "bm25", lambda: self.bm25.search(query, self.candidates))
        elif mode is Mode.DENSE:
            ranked = self._timed(timings, "dense", lambda: self._dense(query))
        else:
            sparse = self._timed(timings, "bm25", lambda: self.bm25.search(query, self.candidates))
            dense = self._timed(timings, "dense", lambda: self._dense(query))
            ranked = reciprocal_rank_fusion([[i for i, _ in sparse], [i for i, _ in dense]])
            if mode is Mode.HYBRID_RERANK:
                ranked = self._timed(timings, "rerank", lambda: self._rerank(query, ranked))

        self.last_timings = timings
        return [Hit(self.chunks[i], score) for i, score in ranked[:k]]

    def __enter__(self) -> Retriever:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def close(self) -> None:
        if self.store is not None:
            self.store.close()

    def _dense(self, query: str) -> list[tuple[int, float]]:
        if self.store is None or self.embedder is None:
            raise RuntimeError("dense search needs a vector store and an embedder")
        return self.store.search(self.embedder.embed_query(query), self.candidates)

    def _rerank(self, query: str, ranked: list[tuple[int, float]]) -> list[tuple[int, float]]:
        if self.reranker is None:
            raise RuntimeError("hybrid+rerank needs a reranker")
        head = ranked[: self.rerank_top]
        scores = self.reranker.score(query, [self.chunks[i].embed_text for i, _ in head])
        reranked = sorted(zip((i for i, _ in head), scores, strict=True), key=lambda x: x[1], reverse=True)
        return reranked + ranked[self.rerank_top :]

    @staticmethod
    def _timed[T](timings: dict[str, float], name: str, fn: Callable[[], T]) -> T:
        start = time.perf_counter()
        result = fn()
        timings[name] = (time.perf_counter() - start) * 1000
        return result
