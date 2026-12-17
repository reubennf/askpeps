from pathlib import Path

from fastapi.testclient import TestClient

from askpeps.api import create_app, parse_markdown_table
from askpeps.generation import Answerer
from askpeps.index import open_retriever
from askpeps.ratelimit import RateLimiter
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


def test_results_endpoint(retriever: Retriever, tmp_path: Path) -> None:
    (tmp_path / "retrieval.md").write_text("| Mode | Hit@5 |\n| --- | --- |\n| `bm25` | 83.6% |\n")
    client = TestClient(create_app(retriever, None, results_dir=tmp_path))
    data = client.get("/results").json()
    assert data == {"retrieval": {"header": ["Mode", "Hit@5"], "rows": [["bm25", "83.6%"]]}}
    assert TestClient(create_app(retriever, None)).get("/results").json() == {}
    assert parse_markdown_table("no table") == {"header": [], "rows": []}


def test_ask_is_rate_limited_per_visitor(retriever: Retriever) -> None:
    fake = FakeLLM(answer_reply("It assigns [1]."))
    limiter = RateLimiter(per_client=1, daily=None)
    client = TestClient(create_app(retriever, Answerer(fake, retriever), limiter=limiter))
    proxy = {"X-Forwarded-For": "203.0.113.7, 10.0.0.1"}
    assert client.post("/ask", json={"question": "walrus?"}, headers=proxy).status_code == 200
    blocked = client.post("/ask", json={"question": "walrus?"}, headers=proxy)
    assert blocked.status_code == 429
    assert "wait" in blocked.json()["detail"]
    assert client.post("/ask", json={"question": "walrus?"}).status_code == 200  # a different visitor
    assert len(fake.calls) == 2
