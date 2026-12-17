import json
from pathlib import Path

import pytest
from llmbudget import Budget, PriceTable

from askpeps.evals import (
    AnswerResult,
    EvalItem,
    Grade,
    answer_table,
    evaluate_answers,
    evaluate_retrieval,
    hit_at,
    llm_judge,
    load_dataset,
    ranked_peps,
    reciprocal_rank,
    retrieval_table,
    summarize_answers,
)
from askpeps.generation import NOT_FOUND, Answer, Answerer
from askpeps.retrieval import Retriever
from tests.conftest import FakeLLM, answer_reply

DATASET = Path(__file__).parent.parent / "evals" / "questions.jsonl"


def test_metrics() -> None:
    assert ranked_peps([5, 5, 3, 5, 1]) == [5, 3, 1]
    assert hit_at([5, 3, 1], [1], 2) == 0.0
    assert hit_at([5, 3, 1], [1], 3) == 1.0
    assert reciprocal_rank([5, 3, 1], [3]) == 0.5
    assert reciprocal_rank([5, 3, 1], [9]) == 0.0


def test_shipped_dataset_is_valid() -> None:
    items = load_dataset(DATASET)
    assert len(items) >= 60
    assert {i.kind for i in items} == {"keyword", "paraphrase", "unanswerable"}
    assert all(i.reference for i in items if i.answerable)


def test_dataset_validation(tmp_path: Path) -> None:
    bad = tmp_path / "bad.jsonl"
    bad.write_text(json.dumps({"id": "a", "question": "q", "kind": "keyword"}) + "\n")
    with pytest.raises(ValueError, match="gold_peps"):
        load_dataset(bad)
    row = json.dumps({"id": "a", "question": "q", "kind": "unanswerable"})
    bad.write_text(row + "\n" + row + "\n")
    with pytest.raises(ValueError, match="duplicate"):
        load_dataset(bad)


ITEMS = [
    EvalItem("k1", "What is the walrus operator?", "keyword", [9001], "It assigns in an expression."),
    EvalItem(
        "p1", "How does a guard work in case clauses?", "paraphrase", [9002], "An if after the pattern."
    ),
    EvalItem("u1", "What is the capital of Australia?", "unanswerable"),
]


def test_evaluate_retrieval(retriever: Retriever) -> None:
    report = evaluate_retrieval(retriever, ITEMS, "bm25")
    assert report.questions == 2
    assert report.hit_at_5 == 1.0
    assert set(report.hit_at_5_by_kind) == {"keyword", "paraphrase"}
    table = retrieval_table([report])
    assert table.splitlines()[0].startswith("| Mode | Hit@1")
    assert "`bm25`" in table


def scripted(system: str, prompt: str) -> dict[str, object]:
    """Declines the capital question, answers everything else with a citation."""
    if "Australia" in prompt:
        return answer_reply(NOT_FOUND, found=False)
    return answer_reply("Answer [1].")


def test_evaluate_answers(retriever: Retriever) -> None:
    def judge(item: EvalItem, answer: Answer) -> Grade:
        return Grade(correctness="yes" if item.kind == "keyword" else "partial", faithful=True, reason="ok")

    answerer = Answerer(FakeLLM(scripted), retriever)
    report = evaluate_answers(answerer, ITEMS, judge)
    assert report.questions == 3
    assert report.correct == 0.5
    assert report.correct_or_partial == 1.0
    assert report.faithful == 1.0
    assert report.correct_abstention == 1.0
    assert report.false_abstention == 0.0
    assert report.tokens_per_query == 1200
    assert report.invalid_citations == 0
    assert json.loads(report.to_json())["model"] == "fake-model"
    assert "`fake-model`" in answer_table([report])


def test_summarize_counts_abstention_on_answerable_as_wrong() -> None:
    results = [
        AnswerResult("k1", "keyword", "q", NOT_FOUND, [], [1], True, "no", None, "", 0, 1000, 100.0),
        AnswerResult("k2", "keyword", "q", "a", [1], [1], False, "yes", True, "", 2, 3000, 300.0),
    ]
    report = summarize_answers("m", results)
    assert report.false_abstention == 0.5
    assert report.correct == 0.5
    assert report.cites_gold_pep == 1.0
    assert report.tokens_per_query == 2000
    assert report.invalid_citations == 2
    assert "2,000" in answer_table([report])


def test_llm_judge_builds_request(retriever: Retriever) -> None:
    judge_llm = FakeLLM({"correctness": "yes", "faithful": True, "reason": "r"}, name="judge-model")
    answer = Answerer(FakeLLM(answer_reply("Walrus [1].")), retriever).ask(ITEMS[0].question)
    budget = Budget(PriceTable())
    grade = llm_judge(judge_llm, budget)(ITEMS[0], answer)
    assert grade.correctness == "yes"
    _, prompt = judge_llm.calls[0]
    assert "It assigns in an expression." in prompt
    assert "Walrus [1]." in prompt
    assert "[1] PEP " in prompt
    assert budget.summary()["judge-model"].calls == 1
    assert llm_judge(judge_llm)(ITEMS[0], answer).faithful


def test_checkpoint_resumes_without_repeating_work(retriever: Retriever, tmp_path: Path) -> None:
    def judge(item: EvalItem, answer: Answer) -> Grade:
        return Grade(correctness="yes", faithful=True, reason="ok")

    checkpoint = tmp_path / "partial.jsonl"
    first = FakeLLM(scripted)
    evaluate_answers(Answerer(first, retriever), ITEMS[:2], judge, checkpoint=checkpoint)
    assert len(checkpoint.read_text().splitlines()) == 2

    second = FakeLLM(scripted)
    report = evaluate_answers(Answerer(second, retriever), ITEMS, judge, checkpoint=checkpoint, workers=3)
    assert len(second.calls) == 1  # only the question that was not done yet
    assert report.questions == 3
    assert [r.id for r in report.results] == ["k1", "p1", "u1"]
