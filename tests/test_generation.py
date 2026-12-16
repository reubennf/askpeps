from llmbudget import Budget, Price, PriceTable

from askpeps.generation import FALLBACK_BETA, NOT_FOUND, Answerer, parse_response, search_result_blocks
from askpeps.retrieval import Retriever
from tests.conftest import FakeClient, fake_response, text_block


def test_search_result_blocks(retriever: Retriever) -> None:
    hits = retriever.search("walrus", k=2)
    blocks = search_result_blocks(hits)
    assert blocks[0]["type"] == "search_result"
    assert blocks[0]["source"].startswith("https://peps.python.org/pep-")
    assert "(Final)" in blocks[0]["title"] or "(Rejected)" in blocks[0]["title"]
    assert blocks[0]["citations"] == {"enabled": True}
    assert all(b["type"] == "text" for b in blocks[0]["content"])


def test_parse_response_numbers_sources_in_order(retriever: Retriever) -> None:
    hits = retriever.search("walrus pattern matching", k=4)
    response = fake_response(
        [
            text_block("The walrus operator assigns.", [(1, "q1")]),
            text_block(" It is also used in loops.", [(1, "q2"), (0, "q3")]),
            text_block(" Done."),
        ]
    )
    answer = parse_response("q?", response, hits)
    assert answer.text == "The walrus operator assigns. [1] It is also used in loops. [1] [2] Done."
    assert [s.number for s in answer.sources] == [1, 2]
    assert answer.sources[0].pep == hits[1].chunk.pep
    assert answer.sources[0].quotes == ["q1", "q2"]
    assert not answer.abstained
    assert answer.input_tokens == 1000


def test_parse_response_ignores_bad_citations_and_other_blocks(retriever: Retriever) -> None:
    hits = retriever.search("walrus", k=1)
    response = fake_response(
        [
            type("Thinking", (), {"type": "thinking", "thinking": ""})(),
            text_block("Answer.", [(7, "out of range")]),
        ]
    )
    answer = parse_response("q?", response, hits)
    assert answer.text == "Answer."
    assert answer.sources == []
    assert answer.abstained  # no citations means nothing was grounded


def test_not_found_and_refusal(retriever: Retriever) -> None:
    hits = retriever.search("walrus", k=1)
    assert parse_response("q", fake_response([text_block(NOT_FOUND)]), hits).abstained
    refused = parse_response("q", fake_response([], stop_reason="refusal"), hits)
    assert refused.refused and refused.abstained


def test_answerer_sends_search_results_and_tracks_cost(retriever: Retriever) -> None:
    client = FakeClient(fake_response([text_block("Walrus.", [(0, "quote")])]))
    budget = Budget(PriceTable({"claude-opus-5-5": Price(input_per_mtok=4.0, output_per_mtok=20.0)}))
    answerer = Answerer(client, retriever, top_k=2, budget=budget)
    answer = answerer.ask("What is the walrus operator?")

    request = client.requests[0]
    assert request["model"] == "claude-opus-5-5"
    assert request["betas"] == [FALLBACK_BETA]
    assert request["fallbacks"] == "default"
    assert request["output_config"] == {"effort": "low"}
    content = request["messages"][0]["content"]
    assert [b["type"] for b in content] == ["search_result", "search_result", "text"]
    assert content[-1]["text"] == "What is the walrus operator?"

    assert answer.cited_peps == [answer.hits[0].chunk.pep]
    assert answer.cost_usd == 1000 * 4 / 1e6 + 200 * 20 / 1e6
    assert answer.generation_ms >= 0


def test_answerer_without_budget(retriever: Retriever) -> None:
    client = FakeClient(fake_response([text_block("x", [(0, "q")])]))
    assert Answerer(client, retriever).ask("walrus?").cost_usd is None
