"""HTTP API and a small web page for asking questions."""

from __future__ import annotations

from dataclasses import asdict
from importlib.resources import files
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from askpeps import __version__
from askpeps.generation import Answerer
from askpeps.ratelimit import RateLimiter
from askpeps.retrieval import Mode, Retriever


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=1000)
    mode: Mode | None = None


class SearchRequest(BaseModel):
    query: str = Field(min_length=1, max_length=1000)
    k: int = Field(default=6, ge=1, le=50)
    mode: Mode | None = None


def create_app(
    retriever: Retriever,
    answerer: Answerer | None,
    limiter: RateLimiter | None = None,
    results_dir: Path | None = None,
) -> FastAPI:
    app = FastAPI(title="askpeps", version=__version__, summary="Answers about Python, cited from the PEPs")

    @app.get("/", response_class=HTMLResponse, include_in_schema=False)
    def index() -> str:
        return files("askpeps").joinpath("static/index.html").read_text(encoding="utf-8")

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "chunks": len(retriever.chunks),
            "default_mode": str(retriever.default_mode),
            "answers_enabled": answerer is not None,
        }

    @app.post("/search")
    def search(request: SearchRequest) -> dict[str, Any]:
        hits = _search(retriever, request.query, request.k, request.mode)
        return {
            "query": request.query,
            "timings_ms": retriever.last_timings,
            "hits": [{"score": h.score, **asdict(h.chunk)} for h in hits],
        }

    @app.get("/results")
    def results() -> dict[str, Any]:
        """The eval tables from evals/results, for the web page."""
        tables: dict[str, Any] = {}
        if results_dir is not None:
            for name in ("retrieval", "answers"):
                path = results_dir / f"{name}.md"
                if path.exists():
                    tables[name] = parse_markdown_table(path.read_text(encoding="utf-8"))
        return tables

    @app.post("/ask")
    def ask(request: AskRequest, http: Request) -> dict[str, Any]:
        if answerer is None:
            raise HTTPException(503, "Answers need an LLM: set GEMINI_API_KEY, or ASKPEPS_PROVIDER=ollama.")
        _check_mode(retriever, request.mode)
        if limiter is not None and (reason := limiter.check(_client_id(http))):
            raise HTTPException(429, reason)
        answer = answerer.ask(request.question, mode=request.mode)
        return {
            "question": answer.question,
            "answer": answer.text,
            "abstained": answer.abstained,
            "invalid_citations": answer.invalid_citations,
            "sources": [asdict(s) for s in answer.sources],
            "model": answer.model,
            "usage": {"input_tokens": answer.input_tokens, "output_tokens": answer.output_tokens},
            "cost_usd": answer.cost_usd,
            "timings_ms": {"retrieval": answer.retrieval_ms, "generation": answer.generation_ms},
        }

    return app


def _client_id(request: Request) -> str:
    # Hosts such as Hugging Face Spaces sit behind a proxy that sets X-Forwarded-For.
    forwarded = request.headers.get("x-forwarded-for", "")
    if forwarded:
        return forwarded.split(",")[0].strip()
    return request.client.host if request.client else "unknown"


def parse_markdown_table(text: str) -> dict[str, list[Any]]:
    lines = [line.strip() for line in text.splitlines() if line.strip().startswith("|")]
    if len(lines) < 2:
        return {"header": [], "rows": []}

    def cells(line: str) -> list[str]:
        return [c.strip().strip("`") for c in line.strip("|").split("|")]

    return {"header": cells(lines[0]), "rows": [cells(line) for line in lines[2:]]}


def _check_mode(retriever: Retriever, mode: Mode | None) -> None:
    if mode is None:
        return
    needs_dense = mode is not Mode.BM25
    if needs_dense and (retriever.store is None or retriever.embedder is None):
        raise HTTPException(400, f"mode {mode} needs the dense index, which is not loaded")
    if mode is Mode.HYBRID_RERANK and retriever.reranker is None:
        raise HTTPException(400, "the reranker is not loaded")


def _search(retriever: Retriever, query: str, k: int, mode: Mode | None) -> list[Any]:
    _check_mode(retriever, mode)
    return retriever.search(query, k=k, mode=mode)
