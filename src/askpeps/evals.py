"""Evaluation: retrieval metrics (no API key needed) and answer quality (an LLM as judge)."""

from __future__ import annotations

import json
import statistics
import threading
import time
from collections.abc import Callable, Iterable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Literal

from llmbudget import Budget
from pydantic import BaseModel

from askpeps.chunking import Chunk
from askpeps.generation import Answer, Answerer, format_passages, record_usage
from askpeps.llm import LLM
from askpeps.retrieval import CachedSearcher, Hit, Mode, Retriever

Kind = Literal["keyword", "paraphrase", "unanswerable"]


@dataclass(frozen=True)
class EvalItem:
    id: str
    question: str
    kind: Kind
    gold_peps: list[int] = field(default_factory=list)
    reference: str = ""

    @property
    def answerable(self) -> bool:
        return self.kind != "unanswerable"


def load_dataset(path: Path) -> list[EvalItem]:
    items = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                data = json.loads(line)
                items.append(EvalItem(**data))
    ids = [i.id for i in items]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate ids in eval dataset")
    for item in items:
        if item.answerable and not item.gold_peps:
            raise ValueError(f"{item.id}: answerable questions need gold_peps")
    return items


# --- retrieval -------------------------------------------------------------------------


def ranked_peps(peps: Iterable[int]) -> list[int]:
    """PEP numbers in order of first appearance (chunks of one PEP count once)."""
    return list(dict.fromkeys(peps))


def hit_at(ranked: Sequence[int], gold: Iterable[int], k: int) -> float:
    return 1.0 if set(ranked[:k]) & set(gold) else 0.0


def reciprocal_rank(ranked: Sequence[int], gold: Iterable[int], k: int = 10) -> float:
    gold_set = set(gold)
    for rank, pep in enumerate(ranked[:k], start=1):
        if pep in gold_set:
            return 1.0 / rank
    return 0.0


@dataclass
class RetrievalReport:
    mode: str
    questions: int
    hit_at_1: float
    hit_at_5: float
    mrr_at_10: float
    hit_at_5_by_kind: dict[str, float]
    latency_ms_p50: float
    misses: list[str]


def evaluate_retrieval(
    retriever: Retriever, items: Sequence[EvalItem], mode: Mode | str, depth: int = 30
) -> RetrievalReport:
    answerable = [i for i in items if i.answerable]
    h1: list[float] = []
    h5: list[float] = []
    rr: list[float] = []
    by_kind: dict[str, list[float]] = {}
    latencies: list[float] = []
    misses: list[str] = []
    for item in answerable:
        start = time.perf_counter()
        hits = retriever.search(item.question, k=depth, mode=mode)
        latencies.append((time.perf_counter() - start) * 1000)
        ranked = ranked_peps(h.chunk.pep for h in hits)
        h1.append(hit_at(ranked, item.gold_peps, 1))
        h5.append(hit_at(ranked, item.gold_peps, 5))
        rr.append(reciprocal_rank(ranked, item.gold_peps, 10))
        by_kind.setdefault(item.kind, []).append(h5[-1])
        if not h5[-1]:
            misses.append(item.id)
    return RetrievalReport(
        mode=str(Mode(mode)),
        questions=len(answerable),
        hit_at_1=_mean(h1),
        hit_at_5=_mean(h5),
        mrr_at_10=_mean(rr),
        hit_at_5_by_kind={k: _mean(v) for k, v in sorted(by_kind.items())},
        latency_ms_p50=statistics.median(latencies) if latencies else 0.0,
        misses=misses,
    )


def retrieval_table(reports: Sequence[RetrievalReport]) -> str:
    kinds = sorted({k for r in reports for k in r.hit_at_5_by_kind})
    header = ["Mode", "Hit@1", "Hit@5", "MRR@10", *(f"Hit@5 ({k})" for k in kinds), "p50 latency"]
    rows = [
        [
            f"`{r.mode}`",
            _pct(r.hit_at_1),
            _pct(r.hit_at_5),
            f"{r.mrr_at_10:.3f}",
            *(_pct(r.hit_at_5_by_kind.get(k, 0.0)) for k in kinds),
            f"{r.latency_ms_p50:.1f} ms",
        ]
        for r in reports
    ]
    return _markdown_table(header, rows)


def save_search_results(
    retriever: Retriever, items: Sequence[EvalItem], path: Path, k: int = 6, mode: Mode | str | None = None
) -> None:
    """Save the top-k chunk ids per question (small, so CI can print them to its log)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for item in items:
            hits = retriever.search(item.question, k=k, mode=mode)
            row = {"question": item.question, "hits": [[h.chunk.id, round(h.score, 6)] for h in hits]}
            f.write(json.dumps(row) + "\n")


def load_search_results(path: Path, chunks: Sequence[Chunk]) -> CachedSearcher:
    by_id = {c.id: c for c in chunks}
    results: dict[str, list[Hit]] = {}
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                row = json.loads(line)
                results[row["question"]] = [Hit(by_id[cid], score) for cid, score in row["hits"]]
    return CachedSearcher(results)


# --- answers ---------------------------------------------------------------------------

JUDGE_PROMPT = """You grade answers from a question answering system over the Python PEPs.

<question>{question}</question>
<reference_answer>{reference}</reference_answer>
<retrieved_passages>
{passages}
</retrieved_passages>
<system_answer>{answer}</system_answer>

Grade two things.
1. correctness: does the system answer agree with the reference answer on the key facts?
   "yes" if it states them, "partial" if it states some or is vague, "no" if it misses or
   contradicts them. Extra correct detail is fine.
2. faithful: is every factual claim in the system answer supported by the retrieved passages?
   Judge only against the passages, not your own knowledge.
Give a one sentence reason."""


class Grade(BaseModel):
    correctness: Literal["yes", "partial", "no"]
    faithful: bool
    reason: str


Judge = Callable[[EvalItem, Answer], Grade]

JUDGE_SYSTEM = "You are a strict, fair grader. Reply only with the requested JSON."


def llm_judge(llm: LLM, budget: Budget | None = None) -> Judge:
    """Grade answers with an LLM. Use a different (ideally stronger) model than the one graded."""

    def judge(item: EvalItem, answer: Answer) -> Grade:
        prompt = JUDGE_PROMPT.format(
            question=item.question,
            reference=item.reference,
            passages=format_passages(answer.hits),
            answer=answer.text,
        )
        completion = llm.generate(JUDGE_SYSTEM, prompt, Grade)
        if budget is not None:
            record_usage(budget, llm.name, completion.input_tokens, completion.output_tokens, tag="judge")
        return completion.parsed

    return judge


@dataclass
class AnswerResult:
    id: str
    kind: str
    question: str
    answer: str
    cited_peps: list[int]
    gold_peps: list[int]
    abstained: bool
    correctness: str | None
    faithful: bool | None
    reason: str
    invalid_citations: int
    tokens: int
    latency_ms: float


@dataclass
class AnswerReport:
    model: str
    questions: int
    correct: float
    correct_or_partial: float
    faithful: float
    cites_gold_pep: float
    false_abstention: float
    correct_abstention: float
    invalid_citations: int
    tokens_per_query: float
    latency_ms_p50: float
    latency_ms_p95: float
    results: list[AnswerResult]

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=2)


def evaluate_answers(
    answerer: Answerer,
    items: Sequence[EvalItem],
    judge: Judge,
    mode: Mode | str | None = None,
    checkpoint: Path | None = None,
    workers: int = 1,
) -> AnswerReport:
    """Answer and grade every item.

    With ``checkpoint``, each graded result is appended to that file as soon as it is done,
    and items already in it are skipped. A run stopped by a free-tier daily limit can then
    be resumed the next day without repeating (or paying again for) finished questions.
    """
    done: dict[str, AnswerResult] = {}
    if checkpoint is not None and checkpoint.exists():
        with checkpoint.open(encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    result = AnswerResult(**json.loads(line))
                    done[result.id] = result
    lock = threading.Lock()

    def run(item: EvalItem) -> AnswerResult:
        if item.id in done:
            return done[item.id]
        answer = answerer.ask(item.question, mode=mode)
        grade = judge(item, answer) if item.answerable and not answer.abstained else None
        result = AnswerResult(
            id=item.id,
            kind=item.kind,
            question=item.question,
            answer=answer.text,
            cited_peps=answer.cited_peps,
            gold_peps=item.gold_peps,
            abstained=answer.abstained,
            correctness=grade.correctness if grade else ("no" if item.answerable else None),
            faithful=grade.faithful if grade else None,
            reason=grade.reason if grade else "",
            invalid_citations=answer.invalid_citations,
            tokens=answer.input_tokens + answer.output_tokens,
            latency_ms=answer.retrieval_ms + answer.generation_ms,
        )
        if checkpoint is not None:
            with lock:
                checkpoint.parent.mkdir(parents=True, exist_ok=True)
                with checkpoint.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(asdict(result)) + "\n")
        return result

    # Model calls are slow and wait on the network, so a few threads speed up a run a lot.
    # Keep it small: free tiers also limit requests per minute.
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        results = list(pool.map(run, items))
    return summarize_answers(answerer.model, results)


def summarize_answers(model: str, results: list[AnswerResult]) -> AnswerReport:
    answerable = [r for r in results if r.kind != "unanswerable"]
    unanswerable = [r for r in results if r.kind == "unanswerable"]
    answered = [r for r in answerable if not r.abstained]
    latencies = sorted(r.latency_ms for r in results)
    return AnswerReport(
        model=model,
        questions=len(results),
        correct=_mean([r.correctness == "yes" for r in answerable]),
        correct_or_partial=_mean([r.correctness in ("yes", "partial") for r in answerable]),
        faithful=_mean([bool(r.faithful) for r in answered]),
        cites_gold_pep=_mean([bool(set(r.cited_peps) & set(r.gold_peps)) for r in answered]),
        false_abstention=_mean([r.abstained for r in answerable]),
        correct_abstention=_mean([r.abstained for r in unanswerable]),
        invalid_citations=sum(r.invalid_citations for r in results),
        tokens_per_query=_mean([r.tokens for r in results]),
        latency_ms_p50=statistics.median(latencies) if latencies else 0.0,
        latency_ms_p95=latencies[min(len(latencies) - 1, int(0.95 * len(latencies)))] if latencies else 0.0,
        results=results,
    )


def answer_table(reports: Sequence[AnswerReport]) -> str:
    header = [
        "Model",
        "Correct",
        "Correct or partial",
        "Faithful",
        "Cites a gold PEP",
        "Declines unanswerable",
        "Wrongly declines",
        "Invalid citations",
        "Tokens / query",
        "p50 latency",
    ]
    rows = [
        [
            f"`{r.model}`",
            _pct(r.correct),
            _pct(r.correct_or_partial),
            _pct(r.faithful),
            _pct(r.cites_gold_pep),
            _pct(r.correct_abstention),
            _pct(r.false_abstention),
            str(r.invalid_citations),
            f"{r.tokens_per_query:,.0f}",
            f"{r.latency_ms_p50 / 1000:.1f} s",
        ]
        for r in reports
    ]
    return _markdown_table(header, rows)


# --- helpers ---------------------------------------------------------------------------


def _mean(values: Sequence[float | bool]) -> float:
    return sum(float(v) for v in values) / len(values) if values else 0.0


def _pct(value: float) -> str:
    return f"{value * 100:.1f}%"


def _markdown_table(header: list[str], rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join(" --- " for _ in header) + "|"]
    lines += ["| " + " | ".join(row) + " |" for row in rows]
    return "\n".join(lines)
