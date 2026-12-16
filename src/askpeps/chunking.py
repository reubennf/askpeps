"""Split PEP sections into overlapping, self-describing chunks."""

from __future__ import annotations

import json
from collections.abc import Iterable, Iterator
from dataclasses import asdict, dataclass
from pathlib import Path

from askpeps.corpus import Pep


@dataclass(frozen=True)
class Chunk:
    id: str
    pep: int
    title: str
    section: str
    url: str
    status: str
    text: str

    @property
    def header(self) -> str:
        return f"PEP {self.pep}: {self.title} > {self.section}"

    @property
    def embed_text(self) -> str:
        """The text we index. The header gives each chunk context it would lose on its own."""
        return f"{self.header}\n\n{self.text}"


def chunk_peps(peps: Iterable[Pep], max_words: int = 220, overlap_words: int = 40) -> list[Chunk]:
    chunks: list[Chunk] = []
    for pep in peps:
        for s_index, section in enumerate(pep.sections):
            url = f"{pep.url}#{section.anchor}" if section.anchor else pep.url
            for c_index, text in enumerate(split_text(section.text, max_words, overlap_words)):
                chunks.append(
                    Chunk(
                        id=f"pep{pep.number:04d}-s{s_index:02d}-c{c_index:02d}",
                        pep=pep.number,
                        title=pep.title,
                        section=section.heading,
                        url=url,
                        status=pep.status,
                        text=text,
                    )
                )
    return chunks


def split_text(text: str, max_words: int, overlap_words: int) -> Iterator[str]:
    """Pack whole paragraphs into chunks of up to ``max_words``.

    A paragraph longer than the limit is cut into word windows that overlap by
    ``overlap_words``, so a sentence that spans a cut is still whole in one chunk.
    """
    if overlap_words >= max_words:
        raise ValueError("overlap_words must be smaller than max_words")
    current: list[str] = []
    size = 0
    for paragraph in (p.strip() for p in text.split("\n\n")):
        if not paragraph:
            continue
        words = len(paragraph.split())
        if words > max_words:
            if current:
                yield "\n\n".join(current)
                current, size = [], 0
            yield from _windows(paragraph.split(), max_words, overlap_words)
            continue
        if size + words > max_words and current:
            yield "\n\n".join(current)
            current, size = [], 0
        current.append(paragraph)
        size += words
    if current:
        yield "\n\n".join(current)


def _windows(words: list[str], size: int, overlap: int) -> Iterator[str]:
    step = size - overlap
    for start in range(0, len(words), step):
        yield " ".join(words[start : start + size])
        if start + size >= len(words):
            break


def save_chunks(chunks: Iterable[Chunk], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for chunk in chunks:
            f.write(json.dumps(asdict(chunk), ensure_ascii=False) + "\n")


def load_chunks(path: Path) -> list[Chunk]:
    with path.open(encoding="utf-8") as f:
        return [Chunk(**json.loads(line)) for line in f if line.strip()]
