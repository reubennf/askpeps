"""Dense vector storage in Qdrant: embedded on disk by default, or a Qdrant server via URL."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np
from qdrant_client import QdrantClient, models

COLLECTION = "pep_chunks"


class VectorStore:
    def __init__(self, client: QdrantClient, collection: str = COLLECTION) -> None:
        self.client = client
        self.collection = collection

    @classmethod
    def open(cls, path: Path | None = None, url: str | None = None) -> VectorStore:
        if url:
            return cls(QdrantClient(url=url))
        if path is None:
            return cls(QdrantClient(location=":memory:"))
        path.mkdir(parents=True, exist_ok=True)
        return cls(QdrantClient(path=str(path)))

    def recreate(self, dim: int) -> None:
        if self.client.collection_exists(self.collection):
            self.client.delete_collection(self.collection)
        self.client.create_collection(
            self.collection,
            vectors_config=models.VectorParams(size=dim, distance=models.Distance.COSINE),
        )

    def add(self, ids: Sequence[int], vectors: np.ndarray, batch_size: int = 512) -> None:
        for start in range(0, len(ids), batch_size):
            self.client.upsert(
                self.collection,
                points=[
                    models.PointStruct(id=int(i), vector=v.tolist())
                    for i, v in zip(
                        ids[start : start + batch_size], vectors[start : start + batch_size], strict=True
                    )
                ],
            )

    def search(self, vector: np.ndarray, k: int) -> list[tuple[int, float]]:
        result = self.client.query_points(self.collection, query=vector.tolist(), limit=k)
        return [(int(p.id), float(p.score)) for p in result.points]

    def count(self) -> int:
        return int(self.client.count(self.collection).count)

    def close(self) -> None:
        self.client.close()
