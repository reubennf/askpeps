"""Embedding and reranking models behind small protocols, so tests can swap in fakes."""

from __future__ import annotations

import hashlib
import re
from collections.abc import Sequence
from typing import Protocol

import numpy as np


class Embedder(Protocol):
    name: str
    dim: int

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray: ...

    def embed_query(self, text: str) -> np.ndarray: ...


class Reranker(Protocol):
    name: str

    def score(self, query: str, texts: Sequence[str]) -> list[float]: ...


class FastEmbedEmbedder:  # pragma: no cover - downloads a model; exercised by the eval workflow
    """Local ONNX embeddings through fastembed. Runs on CPU, no API key needed."""

    def __init__(self, model: str = "BAAI/bge-small-en-v1.5", batch_size: int = 64) -> None:
        from fastembed import TextEmbedding

        self.name = model
        self._model = TextEmbedding(model_name=model)
        self._batch_size = batch_size
        self.dim = int(self.embed_query("probe").shape[0])

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray:
        vectors = self._model.embed(list(texts), batch_size=self._batch_size)
        return np.asarray(list(vectors), dtype=np.float32)

    def embed_query(self, text: str) -> np.ndarray:
        # bge models are trained with this instruction prefix on the query side only.
        return np.asarray(next(iter(self._model.query_embed(text))), dtype=np.float32)


class FastEmbedReranker:  # pragma: no cover - downloads a model; exercised by the eval workflow
    """A cross-encoder that reads the query and a passage together and scores the pair."""

    def __init__(self, model: str = "Xenova/ms-marco-MiniLM-L-6-v2") -> None:
        from fastembed.rerank.cross_encoder import TextCrossEncoder

        self.name = model
        self._model = TextCrossEncoder(model_name=model)

    def score(self, query: str, texts: Sequence[str]) -> list[float]:
        return [float(s) for s in self._model.rerank(query, list(texts))]


class HashingEmbedder:
    """Deterministic bag-of-words vectors. For tests and offline demos only."""

    def __init__(self, dim: int = 256) -> None:
        self.name = f"hashing-{dim}"
        self.dim = dim

    def _vector(self, text: str) -> np.ndarray:
        vec = np.zeros(self.dim, dtype=np.float32)
        for token in re.findall(r"[a-z0-9]+", text.lower()):
            bucket = int(hashlib.md5(token.encode(), usedforsecurity=False).hexdigest(), 16) % self.dim
            vec[bucket] += 1.0
        norm = np.linalg.norm(vec)
        return vec / norm if norm else vec

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray:
        return np.stack([self._vector(t) for t in texts]) if texts else np.zeros((0, self.dim), np.float32)

    def embed_query(self, text: str) -> np.ndarray:
        return self._vector(text)


class OverlapReranker:
    """Scores by query word overlap. For tests only."""

    name = "overlap"

    def score(self, query: str, texts: Sequence[str]) -> list[float]:
        q = set(re.findall(r"[a-z0-9]+", query.lower()))
        return [float(len(q & set(re.findall(r"[a-z0-9]+", t.lower())))) for t in texts]
