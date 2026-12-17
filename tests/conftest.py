from __future__ import annotations

from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest
from pydantic import BaseModel

from askpeps.index import build_index, open_retriever
from askpeps.llm import Completion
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


class FakeLLM:
    """Stands in for a real model: records prompts and returns scripted JSON."""

    def __init__(
        self, reply: Callable[[str, str], dict[str, Any]] | dict[str, Any], name: str = "fake-model"
    ):
        self.name = name
        self.reply = reply
        self.calls: list[tuple[str, str]] = []

    def generate[T: BaseModel](self, system: str, prompt: str, schema: type[T]) -> Completion[T]:
        self.calls.append((system, prompt))
        data = self.reply(system, prompt) if callable(self.reply) else self.reply
        return Completion(
            parsed=schema.model_validate(data), model=self.name, input_tokens=1000, output_tokens=200
        )


def answer_reply(text: str, found: bool = True) -> dict[str, Any]:
    return {"found": found, "answer": text}
