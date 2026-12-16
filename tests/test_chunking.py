from pathlib import Path

import pytest

from askpeps.chunking import chunk_peps, load_chunks, save_chunks, split_text
from askpeps.corpus import load_peps


def test_split_packs_paragraphs() -> None:
    text = "one two three\n\nfour five\n\nsix seven eight nine"
    assert list(split_text(text, max_words=5, overlap_words=1)) == [
        "one two three\n\nfour five",
        "six seven eight nine",
    ]


def test_split_long_paragraph_overlaps() -> None:
    words = " ".join(str(i) for i in range(10))
    windows = list(split_text(words, max_words=4, overlap_words=1))
    assert windows == ["0 1 2 3", "3 4 5 6", "6 7 8 9"]


def test_split_rejects_bad_overlap() -> None:
    with pytest.raises(ValueError):
        list(split_text("a b", max_words=2, overlap_words=2))


def test_chunks_carry_context(peps_dir: Path) -> None:
    chunks = chunk_peps(load_peps(peps_dir))
    first = chunks[0]
    assert first.id == "pep9001-s00-c00"
    assert first.url == "https://peps.python.org/pep-9001/#abstract"
    assert first.embed_text.startswith("PEP 9001: Assignment Expressions for **Testing** > Abstract")


def test_roundtrip(tmp_path: Path, peps_dir: Path) -> None:
    chunks = chunk_peps(load_peps(peps_dir))
    save_chunks(chunks, tmp_path / "c.jsonl")
    assert load_chunks(tmp_path / "c.jsonl") == chunks
