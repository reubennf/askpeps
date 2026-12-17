from pathlib import Path

import numpy as np
import pytest

from askpeps.bm25 import BM25Index, tokenize
from askpeps.index import open_retriever
from askpeps.models import HashingEmbedder
from askpeps.retrieval import Mode, Retriever, reciprocal_rank_fusion
from askpeps.store import VectorStore


def test_tokenize_drops_stopwords() -> None:
    assert tokenize("What is the Walrus operator?") == ["walrus", "operator"]


def test_bm25_ranks_rare_terms_higher() -> None:
    index = BM25Index(["the cat sat", "the dog sat", "a cat and a cat"])
    ranked = [doc for doc, _ in index.search("cat", k=3)]
    assert ranked[0] == 2
    assert set(ranked) == {0, 2}
    assert index.search("unknown", k=3) == []
    assert index.search("cat", k=0) == []
    assert index.idf("cat") < index.idf("dog")


def test_bm25_empty_corpus() -> None:
    assert BM25Index([]).search("x", k=3) == []


def test_rrf_rewards_agreement() -> None:
    fused = reciprocal_rank_fusion([[1, 2, 3], [3, 1, 4]])
    assert [doc for doc, _ in fused][:2] == [1, 3]


@pytest.mark.parametrize("mode", list(Mode))
def test_all_modes_find_the_right_pep(retriever: Retriever, mode: Mode) -> None:
    hits = retriever.search("walrus operator assignment expression", k=3, mode=mode)
    assert hits[0].chunk.pep == 9001
    assert set(retriever.last_timings) >= {"bm25"} or mode is Mode.DENSE


def test_default_mode(retriever: Retriever, index_dir: Path) -> None:
    assert retriever.default_mode is Mode.HYBRID_RERANK
    retriever.close()  # embedded Qdrant allows one open client per folder
    no_rerank = open_retriever(index_dir, HashingEmbedder())
    assert no_rerank.default_mode is Mode.HYBRID
    sparse_only = open_retriever(index_dir, None)
    assert sparse_only.default_mode is Mode.BM25
    with pytest.raises(RuntimeError):
        sparse_only.search("x", mode=Mode.DENSE)
    with pytest.raises(RuntimeError):
        no_rerank.search("x", mode=Mode.HYBRID_RERANK)
    no_rerank.close()


def test_rejects_index_built_with_other_model(index_dir: Path) -> None:
    # Fails before the vector store is opened.
    with pytest.raises(ValueError, match="rebuild"):
        open_retriever(index_dir, HashingEmbedder(dim=32))


def test_vector_store_in_memory() -> None:
    store = VectorStore.open()
    store.recreate(2)
    store.add([0, 1], np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32))
    assert store.count() == 2
    assert store.search(np.array([0.9, 0.1], dtype=np.float32), k=1)[0][0] == 0
    store.recreate(2)
    assert store.count() == 0
    store.close()


def test_build_index_needs_files(tmp_path: Path) -> None:
    from askpeps.index import build_index

    with pytest.raises(FileNotFoundError):
        build_index(tmp_path, tmp_path / "i", HashingEmbedder())


def test_hashing_embedder_shapes() -> None:
    emb = HashingEmbedder(dim=8)
    assert emb.embed_documents([]).shape == (0, 8)
    assert emb.embed_documents(["a b"]).shape == (1, 8)
    assert np.allclose(emb.embed_query(""), 0)


def test_cached_searcher(retriever: Retriever) -> None:
    from askpeps.retrieval import CachedSearcher

    hits = retriever.search("walrus", k=3)
    cached = CachedSearcher({"walrus": hits})
    assert cached.search("walrus", k=2) == hits[:2]
    with pytest.raises(KeyError, match="askpeps retrieve"):
        cached.search("other")
