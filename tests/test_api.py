from fastapi.testclient import TestClient

from askpeps.api import create_app
from askpeps.generation import Answerer
from askpeps.index import open_retriever
from askpeps.retrieval import Retriever
from tests.conftest import FakeLLM, answer_reply


def test_health_and_page(retriever: Retriever) -> None:
    client = TestClient(create_app(retriever, None))
    health = client.get("/health").json()
    assert health["status"] == "ok"
    assert health["answers_enabled"] is False
    assert "askpeps" in client.get("/").text


def test_search(retriever: Retriever) -> None:
    client = TestClient(create_app(retriever, None))
    response = client.post("/search", json={"query": "walrus operator", "k": 2, "mode": "bm25"})
    assert response.status_code == 200
    hits = response.json()["hits"]
    assert 1 <= len(hits) <= 2
    assert hits[0]["pep"] == 9001


def test_ask_without_key_is_503(retriever: Retriever) -> None:
    client = TestClient(create_app(retriever, None))
    assert client.post("/ask", json={"question": "walrus?"}).status_code == 503


def test_ask(retriever: Retriever) -> None:
    fake = FakeLLM(answer_reply("It assigns [1]."))
    client = TestClient(create_app(retriever, Answerer(fake, retriever)))
    data = client.post("/ask", json={"question": "What is the walrus operator?"}).json()
    assert data["answer"] == "It assigns [1]."
    assert data["sources"][0]["number"] == 1
    assert data["abstained"] is False
    assert data["invalid_citations"] == 0
    assert data["sources"][0]["excerpt"]


def test_mode_needs_loaded_models(index_dir: object) -> None:
    sparse_only = open_retriever(index_dir, None)  # type: ignore[arg-type]
    client = TestClient(create_app(sparse_only, None))
    assert client.post("/search", json={"query": "x", "mode": "dense"}).status_code == 400
    assert client.post("/search", json={"query": "x", "mode": "bm25"}).status_code == 200


def test_rerank_mode_needs_reranker(index_dir: object) -> None:
    from askpeps.models import HashingEmbedder

    retriever = open_retriever(index_dir, HashingEmbedder())  # type: ignore[arg-type]
    client = TestClient(create_app(retriever, None))
    assert client.post("/search", json={"query": "x", "mode": "hybrid+rerank"}).status_code == 400
    retriever.close()


def test_validation(retriever: Retriever) -> None:
    client = TestClient(create_app(retriever, None))
    assert client.post("/search", json={"query": "", "k": 2}).status_code == 422
