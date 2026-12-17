from llmbudget import Budget, Price, PriceTable

from askpeps.generation import NOT_FOUND, Answerer, ModelAnswer, build_prompt, resolve_citations
from askpeps.retrieval import Retriever
from tests.conftest import FakeLLM, answer_reply


def test_prompt_numbers_passages_with_status(retriever: Retriever) -> None:
    hits = retriever.search("walrus pattern matching", k=2)
    prompt = build_prompt("What is it?", hits)
    assert prompt.count("[1] PEP ") == 1 and "[2] PEP " in prompt
    assert "(status: " in prompt
    assert prompt.endswith("Question: What is it?")


def test_citations_are_renumbered_in_order_of_use(retriever: Retriever) -> None:
    hits = retriever.search("walrus pattern matching", k=3)
    output = ModelAnswer(found=True, answer="It assigns [2]. Also loops [2, 1]. And [3][2].")
    answer = resolve_citations("q", output, hits, "m")
    assert answer.text == "It assigns [1]. Also loops [1][2]. And [3][1]."
    assert [s.number for s in answer.sources] == [1, 2, 3]
    assert answer.sources[0].pep == hits[1].chunk.pep
    assert answer.cited_hits == [0, 1, 2]
    assert answer.invalid_citations == 0
    assert not answer.abstained


def test_invalid_citations_are_dropped_and_counted(retriever: Retriever) -> None:
    hits = retriever.search("walrus", k=1)
    output = ModelAnswer(found=True, answer="Made up [7]. Real [1]. Zero [0].")
    answer = resolve_citations("q", output, hits, "m")
    assert answer.text == "Made up. Real [1]. Zero."
    assert answer.invalid_citations == 2
    assert len(answer.sources) == 1


def test_uncited_or_not_found_answers_abstain(retriever: Retriever) -> None:
    hits = retriever.search("walrus", k=1)
    assert resolve_citations("q", ModelAnswer(found=True, answer="No citation."), hits, "m").abstained
    assert resolve_citations("q", ModelAnswer(found=False, answer=NOT_FOUND), hits, "m").abstained


def test_answerer_end_to_end_with_token_counting(retriever: Retriever) -> None:
    llm = FakeLLM(answer_reply("Walrus assigns [1]."), name="gemini-3.5-flash-lite")
    budget = Budget(PriceTable({"gemini": Price(input_per_mtok=0.0, output_per_mtok=0.0)}))
    answer = Answerer(llm, retriever, top_k=2, budget=budget).ask("What is the walrus operator?")
    system, prompt = llm.calls[0]
    assert "only the numbered passages" in system
    assert "Question: What is the walrus operator?" in prompt
    assert answer.text == "Walrus assigns [1]."
    assert answer.cited_peps == [answer.hits[0].chunk.pep]
    assert answer.cost_usd == 0.0
    assert budget.summary()["gemini-3.5-flash-lite"].input_tokens == 1000


def test_unknown_models_are_counted_as_free(retriever: Retriever) -> None:
    budget = Budget(PriceTable())
    answer = Answerer(FakeLLM(answer_reply("x [1]"), name="mistral:7b"), retriever, budget=budget).ask(
        "walrus?"
    )
    assert answer.cost_usd == 0.0
    assert Answerer(FakeLLM(answer_reply("x [1]")), retriever).ask("walrus?").cost_usd is None
