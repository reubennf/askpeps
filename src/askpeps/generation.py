"""Answer a question from retrieved PEP passages, with checked citations.

The passages are numbered [1] to [n] in the prompt. The model returns JSON with an answer
that cites passages by number. Every citation is then checked against the passages that
were actually sent: numbers that point nowhere are dropped and counted, and the rest are
renumbered in order of first use, so the source list always matches the text.
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field

from llmbudget import Budget, Price, Usage
from pydantic import BaseModel, Field

from askpeps.llm import LLM
from askpeps.retrieval import Hit, Mode, Searcher

NOT_FOUND = "I couldn't find this in the PEPs."

SYSTEM_PROMPT = f"""You answer questions about the Python language and its ecosystem using \
only the numbered passages you are given. They are excerpts from PEPs (Python Enhancement Proposals).

- Base every statement on the passages. After each sentence, cite the passages it uses, \
like [2] or [1][3]. Only cite numbers that exist.
- If the passages do not answer the question, set found to false and answer with exactly \
"{NOT_FOUND}". Do not answer from your own memory.
- Name the PEP when you refer to a proposal. If its status is Rejected, Withdrawn, Deferred, \
Superseded or Draft, say so, because its ideas are not (or not yet) part of Python.
- Be brief: a few sentences or a short list. Add a small code example only when it helps."""

_CITATION = re.compile(r"\[(\d+(?:\s*[,;]\s*\d+)*)\]")


class ModelAnswer(BaseModel):
    """The JSON the model must return."""

    found: bool = Field(description="false if the passages do not answer the question")
    answer: str = Field(description="the answer, with [n] citations after each sentence")


@dataclass(frozen=True)
class Source:
    number: int
    pep: int
    title: str
    section: str
    url: str
    status: str
    excerpt: str


@dataclass
class Answer:
    question: str
    text: str
    sources: list[Source]
    hits: list[Hit]
    model: str
    abstained: bool
    invalid_citations: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float | None = None
    retrieval_ms: float = 0.0
    generation_ms: float = 0.0
    cited_hits: list[int] = field(default_factory=list)

    @property
    def cited_peps(self) -> list[int]:
        return list(dict.fromkeys(s.pep for s in self.sources))


def format_passages(hits: list[Hit]) -> str:
    return "\n\n".join(
        f"[{i}] PEP {h.chunk.pep}: {h.chunk.title} (status: {h.chunk.status}) > {h.chunk.section}\n"
        f"{h.chunk.text}"
        for i, h in enumerate(hits, start=1)
    )


def build_prompt(question: str, hits: list[Hit]) -> str:
    return f"<passages>\n{format_passages(hits)}\n</passages>\n\nQuestion: {question}"


class Answerer:
    def __init__(self, llm: LLM, retriever: Searcher, top_k: int = 6, budget: Budget | None = None) -> None:
        self.llm = llm
        self.retriever = retriever
        self.top_k = top_k
        self.budget = budget

    @property
    def model(self) -> str:
        return self.llm.name

    def ask(self, question: str, mode: Mode | str | None = None) -> Answer:
        start = time.perf_counter()
        hits = self.retriever.search(question, k=self.top_k, mode=mode)
        retrieval_ms = (time.perf_counter() - start) * 1000

        start = time.perf_counter()
        completion = self.llm.generate(SYSTEM_PROMPT, build_prompt(question, hits), ModelAnswer)
        generation_ms = (time.perf_counter() - start) * 1000

        answer = resolve_citations(question, completion.parsed, hits, completion.model)
        answer.input_tokens, answer.output_tokens = completion.input_tokens, completion.output_tokens
        answer.retrieval_ms, answer.generation_ms = retrieval_ms, generation_ms
        if self.budget is not None:
            answer.cost_usd = record_usage(
                self.budget, self.llm.name, completion.input_tokens, completion.output_tokens, tag="answer"
            )
        return answer


def record_usage(budget: Budget, model: str, input_tokens: int, output_tokens: int, tag: str) -> float:
    """Count tokens with llmbudget. Models missing from the price table are free (local)."""
    if model not in budget.prices:
        budget.prices.set(model, Price(input_per_mtok=0.0, output_per_mtok=0.0))
    usage = Usage(input_tokens=input_tokens, output_tokens=output_tokens)
    return budget.record(model, usage, tag=tag).cost


def resolve_citations(question: str, output: ModelAnswer, hits: list[Hit], model: str) -> Answer:
    """Check the model's [n] citations against the passages and renumber them 1, 2, 3..."""
    renumber: dict[int, int] = {}  # passage index -> source number
    invalid = 0

    def replace(match: re.Match[str]) -> str:
        nonlocal invalid
        numbers = []
        for raw in re.split(r"\s*[,;]\s*", match.group(1)):
            index = int(raw) - 1
            if not 0 <= index < len(hits):
                invalid += 1
                continue
            n = renumber.setdefault(index, len(renumber) + 1)
            if n not in numbers:
                numbers.append(n)
        return "".join(f"[{n}]" for n in numbers)

    text = _CITATION.sub(replace, output.answer.strip())
    text = re.sub(r"[ \t]+([.,;:])", r"\1", re.sub(r"[ \t]{2,}", " ", text)).strip()
    sources = [
        Source(
            number=n,
            pep=hits[i].chunk.pep,
            title=hits[i].chunk.title,
            section=hits[i].chunk.section,
            url=hits[i].chunk.url,
            status=hits[i].chunk.status,
            excerpt=hits[i].chunk.text[:300],
        )
        for i, n in sorted(renumber.items(), key=lambda item: item[1])
    ]
    abstained = not output.found or not sources or NOT_FOUND.lower() in text.lower()
    return Answer(
        question=question,
        text=text,
        sources=sources,
        hits=hits,
        model=model,
        abstained=abstained,
        invalid_citations=invalid,
        cited_hits=sorted(renumber),
    )
