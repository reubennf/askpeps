import json
from types import SimpleNamespace
from typing import Any

import httpx
import pytest
from pydantic import BaseModel

from askpeps.llm import GeminiLLM, LLMError, OllamaLLM, make_llm


class Out(BaseModel):
    answer: str


class FakeGenai:
    def __init__(self, response: Any) -> None:
        self.response = response
        self.kwargs: dict[str, Any] = {}
        self.models = self

    def generate_content(self, **kwargs: Any) -> Any:
        self.kwargs = kwargs
        return self.response


def gemini_response(parsed: Any = None, text: str | None = None, thoughts: int | None = 5) -> Any:
    usage = SimpleNamespace(prompt_token_count=100, candidates_token_count=20, thoughts_token_count=thoughts)
    return SimpleNamespace(parsed=parsed, text=text, usage_metadata=usage, model_version="gemini-x-001")


def test_gemini_structured_output() -> None:
    fake = FakeGenai(gemini_response(parsed=Out(answer="hi")))
    completion = GeminiLLM("gemini-x", client=fake, thinking_level="low").generate("sys", "prompt", Out)
    assert completion.parsed == Out(answer="hi")
    assert (completion.model, completion.input_tokens, completion.output_tokens) == ("gemini-x-001", 100, 25)
    config = fake.kwargs["config"]
    assert config["response_schema"] is Out
    assert config["system_instruction"] == "sys"
    assert config["thinking_config"] == {"thinking_level": "low"}


def test_gemini_falls_back_to_text_and_reports_empty() -> None:
    fake = FakeGenai(gemini_response(text='{"answer": "from text"}', thoughts=None))
    completion = GeminiLLM("g", client=fake).generate("s", "p", Out)
    assert completion.parsed.answer == "from text"
    assert completion.output_tokens == 20
    assert "thinking_config" not in fake.kwargs["config"]
    with pytest.raises(LLMError):
        GeminiLLM("g", client=FakeGenai(gemini_response())).generate("s", "p", Out)


def ollama(handler: Any) -> OllamaLLM:
    return OllamaLLM("gemma4:e4b", host="localhost:11434", transport=httpx.MockTransport(handler))


def test_ollama_sends_schema_and_parses() -> None:
    seen: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen.update(json.loads(request.content))
        seen["url"] = str(request.url)
        body = {"model": "gemma4:e4b", "message": {"content": '{"answer": "local"}'}, "prompt_eval_count": 50}
        return httpx.Response(200, json={**body, "eval_count": 7})

    completion = ollama(handler).generate("sys", "prompt", Out)
    assert completion.parsed.answer == "local"
    assert (completion.input_tokens, completion.output_tokens) == (50, 7)
    assert seen["url"] == "http://localhost:11434/api/chat"
    assert seen["format"]["properties"]["answer"]["type"] == "string"
    assert seen["messages"][0] == {"role": "system", "content": "sys"}


@pytest.mark.parametrize(
    ("response", "message"),
    [
        (httpx.Response(404, json={"error": "model not found"}), "ollama pull"),
        (httpx.Response(200, json={"message": {"content": "not json"}}), "valid JSON"),
    ],
)
def test_ollama_errors(response: httpx.Response, message: str) -> None:
    with pytest.raises(LLMError, match=message):
        ollama(lambda request: response).generate("s", "p", Out)


def test_ollama_not_running() -> None:
    def refuse(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused")

    with pytest.raises(LLMError, match="ollama serve"):
        ollama(refuse).generate("s", "p", Out)


def test_make_llm() -> None:
    assert make_llm("ollama").name == "gemma4:e4b"
    with pytest.raises(ValueError):
        make_llm("openai")
