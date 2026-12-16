"""Answer a question with Claude, grounded in retrieved PEP chunks, with real citations.

Retrieved chunks are sent as ``search_result`` content blocks with citations turned on.
Claude then returns text blocks whose citations point back at the exact search result
and passage they came from, so citations are produced by the API rather than parsed
out of free text.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Protocol

from llmbudget import Budget

from askpeps.retrieval import Hit, Mode, Retriever

NOT_FOUND = "I couldn't find this in the PEPs."

SYSTEM_PROMPT = f"""You answer questions about the Python language and its ecosystem using \
only the search results you are given. They are excerpts from PEPs (Python Enhancement Proposals).

- Base every statement on the search results, and cite them.
- If the search results do not answer the question, reply with exactly "{NOT_FOUND}" and \
nothing else. Do not answer from your own memory.
- Name the PEP when you refer to a proposal. If its status is Rejected, Withdrawn, Deferred, \
Superseded or Draft, say so, because its ideas are not (or not yet) part of Python.
- Be brief: a few sentences or a short list. Add a small code example only when it helps."""

FALLBACK_BETA = "server-side-fallback-2026-07-01"


class MessagesClient(Protocol):
    """The part of ``anthropic.Anthropic`` this module uses (lets tests pass a fake)."""

    @property
    def beta(self) -> Any: ...


@dataclass(frozen=True)
class Source:
    number: int
    pep: int
    title: str
    section: str
    url: str
    quotes: list[str] = field(default_factory=list)


@dataclass
class Answer:
    question: str
    text: str
    sources: list[Source]
    hits: list[Hit]
    model: str
    abstained: bool
    refused: bool = False
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float | None = None
    retrieval_ms: float = 0.0
    generation_ms: float = 0.0

    @property
    def cited_peps(self) -> list[int]:
        return list(dict.fromkeys(s.pep for s in self.sources))


def search_result_blocks(hits: list[Hit]) -> list[dict[str, Any]]:
    blocks: list[dict[str, Any]] = []
    for hit in hits:
        c = hit.chunk
        paragraphs = [p for p in c.text.split("\n\n") if p.strip()] or [c.text]
        blocks.append(
            {
                "type": "search_result",
                "source": c.url,
                "title": f"PEP {c.pep}: {c.title} ({c.status}) > {c.section}",
                # One text block per paragraph, so a citation can point at a paragraph.
                "content": [{"type": "text", "text": p} for p in paragraphs],
                "citations": {"enabled": True},
            }
        )
    return blocks


class Answerer:
    def __init__(
        self,
        client: MessagesClient,
        retriever: Retriever,
        model: str = "claude-opus-5-5",
        effort: str = "low",
        top_k: int = 6,
        max_tokens: int = 16000,
        budget: Budget | None = None,
    ) -> None:
        self.client = client
        self.retriever = retriever
        self.model = model
        self.effort = effort
        self.top_k = top_k
        self.max_tokens = max_tokens
        self.budget = budget

    def ask(self, question: str, mode: Mode | str | None = None) -> Answer:
        start = time.perf_counter()
        hits = self.retriever.search(question, k=self.top_k, mode=mode)
        retrieval_ms = (time.perf_counter() - start) * 1000

        start = time.perf_counter()
        response = self.client.beta.messages.create(
            model=self.model,
            max_tokens=self.max_tokens,
            system=SYSTEM_PROMPT,
            messages=[
                {
                    "role": "user",
                    "content": [*search_result_blocks(hits), {"type": "text", "text": question}],
                }
            ],
            output_config={"effort": self.effort},
            # If the model declines for policy reasons, the API retries on a fallback model.
            betas=[FALLBACK_BETA],
            fallbacks="default",
        )
        generation_ms = (time.perf_counter() - start) * 1000

        answer = parse_response(question, response, hits)
        answer.retrieval_ms, answer.generation_ms = retrieval_ms, generation_ms
        if self.budget is not None:
            record = self.budget.record_response(answer.model, response, tag="answer")
            answer.cost_usd = record.cost
        return answer


def parse_response(question: str, response: Any, hits: list[Hit]) -> Answer:
    """Turn a Messages API response into answer text with [n] markers and a source list."""
    model = str(getattr(response, "model", "") or "")
    usage = getattr(response, "usage", None)
    numbers: dict[int, int] = {}
    quotes: dict[int, list[str]] = {}
    parts: list[str] = []

    for block in getattr(response, "content", None) or []:
        if getattr(block, "type", None) != "text":
            continue  # thinking and fallback blocks are not part of the answer
        markers: list[int] = []
        for citation in getattr(block, "citations", None) or []:
            index = getattr(citation, "search_result_index", None)
            if index is None or not 0 <= index < len(hits):
                continue
            n = numbers.setdefault(index, len(numbers) + 1)
            quotes.setdefault(index, []).append(str(getattr(citation, "cited_text", "")).strip())
            if n not in markers:
                markers.append(n)
        parts.append(block.text + "".join(f" [{n}]" for n in markers))

    text = "".join(parts).strip()
    sources = [
        Source(
            number=n,
            pep=hits[i].chunk.pep,
            title=hits[i].chunk.title,
            section=hits[i].chunk.section,
            url=hits[i].chunk.url,
            quotes=quotes[i],
        )
        for i, n in sorted(numbers.items(), key=lambda item: item[1])
    ]
    refused = getattr(response, "stop_reason", None) == "refusal"
    return Answer(
        question=question,
        text=text,
        sources=sources,
        hits=hits,
        model=model,
        abstained=refused or not sources or NOT_FOUND.lower() in text.lower(),
        refused=refused,
        input_tokens=int(getattr(usage, "input_tokens", 0) or 0),
        output_tokens=int(getattr(usage, "output_tokens", 0) or 0),
    )
