"""Build the search index from PEP files, and load it back as a Retriever."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path

from askpeps.bm25 import BM25Index
from askpeps.chunking import Chunk, chunk_peps, load_chunks, save_chunks
from askpeps.config import Settings
from askpeps.corpus import load_peps
from askpeps.models import Embedder, FastEmbedEmbedder, FastEmbedReranker, Reranker
from askpeps.retrieval import Retriever
from askpeps.store import VectorStore

CHUNKS_FILE = "chunks.jsonl"
META_FILE = "meta.json"


@dataclass(frozen=True)
class BuildStats:
    peps: int
    chunks: int
    seconds: float


def build_index(
    peps_dir: Path,
    index_dir: Path,
    embedder: Embedder,
    qdrant_url: str | None = None,
    chunk_words: int = 220,
    chunk_overlap: int = 40,
) -> BuildStats:
    start = time.perf_counter()
    peps = load_peps(peps_dir)
    if not peps:
        raise FileNotFoundError(f"no pep-*.rst files under {peps_dir}; run `askpeps download` first")
    chunks = chunk_peps(peps, chunk_words, chunk_overlap)
    index_dir.mkdir(parents=True, exist_ok=True)
    save_chunks(chunks, index_dir / CHUNKS_FILE)

    store = VectorStore.open(path=index_dir / "qdrant", url=qdrant_url)
    try:
        store.recreate(embedder.dim)
        # Embed in order of length: each batch is padded to its longest text, so grouping
        # similar lengths roughly halves the compute on a CPU.
        order = sorted(range(len(chunks)), key=lambda i: len(chunks[i].embed_text))
        batch = 1024
        for begin in range(0, len(order), batch):
            ids = order[begin : begin + batch]
            vectors = embedder.embed_documents([chunks[i].embed_text for i in ids])
            store.add(ids, vectors)
    finally:
        store.close()

    meta = {
        "embed_model": embedder.name,
        "dim": embedder.dim,
        "peps": len(peps),
        "chunks": len(chunks),
        "chunk_words": chunk_words,
        "chunk_overlap": chunk_overlap,
        "built_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    (index_dir / META_FILE).write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return BuildStats(peps=len(peps), chunks=len(chunks), seconds=time.perf_counter() - start)


def open_retriever(
    index_dir: Path,
    embedder: Embedder | None,
    reranker: Reranker | None = None,
    qdrant_url: str | None = None,
) -> Retriever:
    chunks: list[Chunk] = load_chunks(index_dir / CHUNKS_FILE)
    bm25 = BM25Index([c.embed_text for c in chunks])
    if embedder is not None:
        meta = json.loads((index_dir / META_FILE).read_text(encoding="utf-8"))
        if meta["embed_model"] != embedder.name:
            raise ValueError(
                f"index was built with {meta['embed_model']}, not {embedder.name}; "
                "rebuild it with `askpeps index`"
            )
    store = VectorStore.open(path=index_dir / "qdrant", url=qdrant_url) if embedder is not None else None
    return Retriever(chunks, bm25, store=store, embedder=embedder, reranker=reranker)


def retriever_from_settings(settings: Settings, dense: bool = True, rerank: bool | None = None) -> Retriever:
    embedder = FastEmbedEmbedder(settings.embed_model) if dense else None
    use_rerank = settings.use_reranker if rerank is None else rerank
    reranker = FastEmbedReranker(settings.rerank_model) if dense and use_rerank else None
    return open_retriever(settings.index_dir, embedder, reranker, settings.qdrant_url)
