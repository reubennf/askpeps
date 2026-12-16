import json
from pathlib import Path

import pytest

from askpeps.evals import (
    AnswerResult,
    EvalItem,
    Grade,
    answer_table,
    claude_judge,
    evaluate_answers,
    evaluate_retrieval,
    hit_at,
    load_dataset,
    ranked_peps,
    reciprocal_rank,
    retrieval_table,
    summarize_answers,
)
from askpeps.generation import NOT_FOUND, Answer, Answerer
from askpeps.retrieval import Retriever
from tests.conftest import FakeClient, fake_response, text_block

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


class ScriptedClient(FakeClient):
    """Answers the capital question with NOT_FOUND and everything else with a citation."""

    def _create(self, **kwargs: object) -> object:
        self.requests.append(kwargs)
        question = kwargs["messages"][0]["content"][-1]["text"]  # type: ignore[index]
        if "Australia" in question:
            return fake_response([text_block(NOT_FOUND)])
        return fake_response([text_block("Answer.", [(0, "quote")])])


def test_evaluate_answers(retriever: Retriever) -> None:
    def judge(item: EvalItem, answer: Answer) -> Grade:
        return Grade(correctness="yes" if item.kind == "keyword" else "partial", faithful=True, reason="ok")

    answerer = Answerer(ScriptedClient(None), retriever)
    report = evaluate_answers(answerer, ITEMS, judge)
    assert report.questions == 3
    assert report.correct == 0.5
    assert report.correct_or_partial == 1.0
    assert report.faithful == 1.0
    assert report.correct_abstention == 1.0
    assert report.false_abstention == 0.0
    assert report.cost_per_query_usd is None
    assert json.loads(report.to_json())["model"] == "claude-opus-5-5"
    assert "`claude-opus-5-5`" in answer_table([report])


def test_summarize_counts_abstention_on_answerable_as_wrong() -> None:
    results = [
        AnswerResult("k1", "keyword", "q", NOT_FOUND, [], [1], True, "no", None, "", 0.01, 100.0),
        AnswerResult("k2", "keyword", "q", "a", [1], [1], False, "yes", True, "", 0.03, 300.0),
    ]
    report = summarize_answers("m", results)
    assert report.false_abstention == 0.5
    assert report.correct == 0.5
    assert report.cites_gold_pep == 1.0
    assert report.cost_per_query_usd == pytest.approx(0.02)
    assert "$0.0200" in answer_table([report])


def test_claude_judge_builds_request(retriever: Retriever) -> None:
    class ParseClient:
        def __init__(self) -> None:
            self.kwargs: dict[str, object] = {}

        @property
        def messages(self) -> "ParseClient":
            return self

        def parse(self, **kwargs: object) -> object:
            self.kwargs = kwargs
            return type("R", (), {"parsed_output": Grade(correctness="yes", faithful=True, reason="r")})()

    client = ParseClient()
    answerer = Answerer(FakeClient(fake_response([text_block("Walrus.", [(0, "q")])])), retriever)
    answer = answerer.ask(ITEMS[0].question)
    grade = claude_judge(client, "claude-sonnet-5-5")(ITEMS[0], answer)
    assert grade.correctness == "yes"
    assert client.kwargs["model"] == "claude-sonnet-5-5"
    assert client.kwargs["output_format"] is Grade
    prompt = client.kwargs["messages"][0]["content"]  # type: ignore[index]
    assert "It assigns in an expression." in prompt
    assert "Walrus." in prompt
