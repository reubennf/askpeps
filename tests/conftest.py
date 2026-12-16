from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from askpeps.index import build_index, open_retriever
from askpeps.models import HashingEmbedder, OverlapReranker
from askpeps.retrieval import Retriever

FIXTURES = Path(__file__).parent / "fixtures"


@pytest.fixture
def peps_dir() -> Path:
    return FIXTURES


@pytest.fixture
def index_dir(tmp_path: Path, peps_dir: Path) -> Path:
    out = tmp_path / "index"
    build_index(peps_dir, out, HashingEmbedder(), chunk_words=60, chunk_overlap=10)
    return out


@pytest.fixture
def retriever(index_dir: Path) -> Iterator[Retriever]:
    r = open_retriever(index_dir, HashingEmbedder(), OverlapReranker())
    yield r
    r.close()


def text_block(text: str, citations: list[tuple[int, str]] | None = None) -> SimpleNamespace:
    return SimpleNamespace(
        type="text",
        text=text,
        citations=[
            SimpleNamespace(type="search_result_location", search_result_index=i, cited_text=t)
            for i, t in (citations or [])
        ],
    )


def fake_response(blocks: list[Any], model: str = "claude-opus-5-5", stop_reason: str = "end_turn") -> Any:
    return SimpleNamespace(
        model=model,
        content=blocks,
        stop_reason=stop_reason,
        usage=SimpleNamespace(input_tokens=1000, output_tokens=200),
    )


class FakeClient:
    """Stands in for anthropic.Anthropic: records requests, returns a canned response."""

    def __init__(self, response: Any) -> None:
        self.requests: list[dict[str, Any]] = []
        self.response = response
        self.beta = SimpleNamespace(messages=SimpleNamespace(create=self._create))

    def _create(self, **kwargs: Any) -> Any:
        self.requests.append(kwargs)
        return self.response
