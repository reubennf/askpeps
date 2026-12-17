"""Command line interface: askpeps download | index | search | ask | serve | eval."""

from __future__ import annotations

import argparse
import json
import os
import sys
import textwrap
from dataclasses import asdict
from pathlib import Path
from typing import TYPE_CHECKING

from askpeps.config import Settings
from askpeps.retrieval import Mode

if TYPE_CHECKING:
    from askpeps.evals import AnswerReport, EvalItem
    from askpeps.generation import Answerer
    from askpeps.retrieval import Searcher


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="askpeps", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("download", help="download the PEP source files")
    sub.add_parser("index", help="chunk, embed and index the PEPs")

    p = sub.add_parser("search", help="show the passages retrieval returns (no LLM)")
    p.add_argument("query")
    p.add_argument("-k", type=int, default=5)
    p.add_argument("--mode", choices=[m.value for m in Mode])

    p = sub.add_parser("ask", help="answer a question with citations")
    p.add_argument("question")
    p.add_argument("--mode", choices=[m.value for m in Mode])

    p = sub.add_parser("serve", help="run the HTTP API and web page")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=int(os.environ.get("PORT", "8000")))

    p = sub.add_parser("eval-retrieval", help="score retrieval modes on the eval set (no API key)")
    p.add_argument("--dataset", type=Path, default=Path("evals/questions.jsonl"))
    p.add_argument("--modes", nargs="+", default=[m.value for m in Mode], choices=[m.value for m in Mode])
    p.add_argument("--out", type=Path, default=Path("evals/results"))

    p = sub.add_parser("retrieve", help="save top-k search results per eval question (no API key)")
    p.add_argument("--dataset", type=Path, default=Path("evals/questions.jsonl"))
    p.add_argument("--out", type=Path, default=Path("evals/results/search-results.jsonl"))
    p.add_argument("--mode", choices=[m.value for m in Mode])

    p = sub.add_parser("eval-answers", help="score answers with an LLM judge (free tier Gemini by default)")
    p.add_argument("--dataset", type=Path, default=Path("evals/questions.jsonl"))
    p.add_argument("--model", action="append", help="model(s) to compare; default from settings")
    p.add_argument("--judge-provider", default="gemini", choices=["gemini", "ollama"])
    p.add_argument("--judge-model", default="gemma-4-31b-it", help="ideally stronger than the graded model")
    p.add_argument("--workers", type=int, default=4, help="questions run in parallel")
    p.add_argument("--judge-thinking", help="thinking level for a Gemini thinking model, e.g. low")
    p.add_argument("--limit", type=int, help="only the first N questions")
    p.add_argument("--mode", choices=[m.value for m in Mode], help="retrieval mode (default: best loaded)")
    p.add_argument(
        "--search-results", type=Path, help="use saved `askpeps retrieve` output instead of searching"
    )
    p.add_argument("--out", type=Path, default=Path("evals/results"))

    args = parser.parse_args(argv)
    settings = Settings()
    handler = {
        "download": _download,
        "index": _index,
        "search": _search,
        "ask": _ask,
        "serve": _serve,
        "eval-retrieval": _eval_retrieval,
        "retrieve": _retrieve,
        "eval-answers": _eval_answers,
    }[args.command]
    return handler(args, settings)


def _download(args: argparse.Namespace, settings: Settings) -> int:
    from askpeps.corpus import download_peps, iter_pep_files

    dest = download_peps(settings.peps_dir, settings.peps_ref)
    print(f"Downloaded {sum(1 for _ in iter_pep_files(dest))} PEPs to {dest}")
    return 0


def _index(args: argparse.Namespace, settings: Settings) -> int:
    from askpeps.index import build_index
    from askpeps.models import FastEmbedEmbedder

    print(f"Embedding with {settings.embed_model} (first run downloads the model)...")
    stats = build_index(
        settings.peps_dir,
        settings.index_dir,
        FastEmbedEmbedder(settings.embed_model),
        qdrant_url=settings.qdrant_url,
        chunk_words=settings.chunk_words,
        chunk_overlap=settings.chunk_overlap,
    )
    print(f"Indexed {stats.peps} PEPs as {stats.chunks} chunks in {stats.seconds:.0f}s")
    return 0


def _search(args: argparse.Namespace, settings: Settings) -> int:
    from askpeps.index import retriever_from_settings

    with retriever_from_settings(settings, dense=args.mode != Mode.BM25.value) as retriever:
        hits = retriever.search(args.query, k=args.k, mode=args.mode)
    for rank, hit in enumerate(hits, start=1):
        print(f"{rank}. [{hit.score:.3f}] {hit.chunk.header}\n   {hit.chunk.url}")
        print(textwrap.indent(textwrap.shorten(hit.chunk.text, 300), "   "))
    print(f"\ntimings (ms): { {k: round(v, 1) for k, v in retriever.last_timings.items()} }")
    return 0


def _answerer(settings: Settings, retriever: Searcher, model: str | None = None) -> Answerer:
    from llmbudget import Budget, PriceTable

    from askpeps.generation import Answerer
    from askpeps.llm import make_llm

    budget = Budget(PriceTable.from_json(settings.prices_file), limit=settings.budget_usd)
    llm = make_llm(settings.provider, model or settings.model, settings.thinking_level)
    return Answerer(llm, retriever, top_k=settings.top_k, budget=budget)


def _ask(args: argparse.Namespace, settings: Settings) -> int:
    from askpeps.index import retriever_from_settings

    with retriever_from_settings(settings, dense=args.mode != Mode.BM25.value) as retriever:
        answer = _answerer(settings, retriever).ask(args.question, mode=args.mode)
    print(answer.text, "\n")
    for s in answer.sources:
        print(f"[{s.number}] PEP {s.pep}: {s.title} > {s.section}\n    {s.url}")
    cost = f", ${answer.cost_usd:.4f}" if answer.cost_usd else ""
    print(f"\n{answer.model}, {answer.input_tokens} in / {answer.output_tokens} out tokens{cost}")
    return 0


def _serve(args: argparse.Namespace, settings: Settings) -> int:
    import uvicorn

    from askpeps.api import create_app
    from askpeps.index import retriever_from_settings
    from askpeps.llm import LLMError

    retriever = retriever_from_settings(settings)
    answerer = None
    try:
        answerer = _answerer(settings, retriever)
    except LLMError as exc:
        print(f"{exc}. /ask is disabled, /search still works.", file=sys.stderr)
    try:
        limiter = None
        if settings.ask_per_minute or settings.ask_per_day:
            from askpeps.ratelimit import RateLimiter

            limiter = RateLimiter(
                per_client=settings.ask_per_minute or 10**9, daily=settings.ask_per_day or None
            )
        app = create_app(retriever, answerer, limiter=limiter, results_dir=settings.results_dir)
        uvicorn.run(app, host=args.host, port=args.port)
    finally:
        retriever.close()
    return 0


def _eval_retrieval(args: argparse.Namespace, settings: Settings) -> int:
    from askpeps.evals import evaluate_retrieval, load_dataset, retrieval_table
    from askpeps.index import retriever_from_settings

    items = load_dataset(args.dataset)
    needs_dense = any(m != Mode.BM25.value for m in args.modes)
    needs_rerank = Mode.HYBRID_RERANK.value in args.modes
    reports = []
    with retriever_from_settings(settings, dense=needs_dense, rerank=needs_rerank) as retriever:
        for mode in args.modes:
            report = evaluate_retrieval(retriever, items, mode)
            reports.append(report)
            print(
                f"{mode}: hit@5 {report.hit_at_5:.3f}, MRR@10 {report.mrr_at_10:.3f}, "
                f"missed {', '.join(report.misses) or 'none'}",
                file=sys.stderr,
            )
    table = retrieval_table(reports)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "retrieval.md").write_text(table + "\n", encoding="utf-8")
    (args.out / "retrieval.json").write_text(
        json.dumps([asdict(r) for r in reports], indent=2) + "\n", encoding="utf-8"
    )
    print(table)
    return 0


def _retrieve(args: argparse.Namespace, settings: Settings) -> int:
    from askpeps.evals import load_dataset, save_search_results
    from askpeps.index import retriever_from_settings

    items = load_dataset(args.dataset)
    with retriever_from_settings(settings, dense=args.mode != Mode.BM25.value) as retriever:
        save_search_results(retriever, items, args.out, k=settings.top_k, mode=args.mode)
    print(f"Saved top {settings.top_k} results for {len(items)} questions to {args.out}")
    return 0


def _eval_answers(args: argparse.Namespace, settings: Settings) -> int:
    from askpeps.evals import answer_table, load_dataset
    from askpeps.index import retriever_from_settings

    items = load_dataset(args.dataset)[: args.limit]
    if args.search_results:
        from askpeps.chunking import load_chunks
        from askpeps.evals import load_search_results
        from askpeps.index import CHUNKS_FILE

        searcher = load_search_results(args.search_results, load_chunks(settings.index_dir / CHUNKS_FILE))
        reports = _grade(args, settings, items, searcher)
    else:
        with retriever_from_settings(settings, dense=args.mode != Mode.BM25.value) as retriever:
            reports = _grade(args, settings, items, retriever)
    table = answer_table(reports)
    (args.out / "answers.md").write_text(table + "\n", encoding="utf-8")
    print(table)
    return 0


def _grade(
    args: argparse.Namespace, settings: Settings, items: list[EvalItem], searcher: Searcher
) -> list[AnswerReport]:
    from askpeps.evals import evaluate_answers, llm_judge
    from askpeps.llm import make_llm

    reports = []
    for model in args.model or [settings.model]:
        answerer = _answerer(settings, searcher, model)
        judge = llm_judge(
            make_llm(args.judge_provider, args.judge_model, args.judge_thinking), answerer.budget
        )
        name = answerer.model.replace(":", "-")
        args.out.mkdir(parents=True, exist_ok=True)
        checkpoint = args.out / f"answers-{name}.partial.jsonl"
        report = evaluate_answers(
            answerer, items, judge, mode=args.mode, checkpoint=checkpoint, workers=args.workers
        )
        reports.append(report)
        (args.out / f"answers-{name}.json").write_text(report.to_json() + "\n", encoding="utf-8")
        checkpoint.unlink(missing_ok=True)
        if answerer.budget is not None:
            print(answerer.budget.report(), file=sys.stderr)  # tokens per model, answer and judge
    return reports


if __name__ == "__main__":
    raise SystemExit(main())
