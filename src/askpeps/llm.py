"""Free LLM backends behind one small interface.

- ``gemini``: Google's Gemini API. The free tier needs only an API key from Google AI Studio.
- ``ollama``: a model running on your own machine through Ollama. No key, no network.

Both return JSON that matches a Pydantic schema, so callers never parse free text.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Any, Protocol

import httpx
from pydantic import BaseModel


@dataclass(frozen=True)
class Completion[T: BaseModel]:
    parsed: T
    model: str
    input_tokens: int
    output_tokens: int


class LLM(Protocol):
    name: str

    def generate[T: BaseModel](self, system: str, prompt: str, schema: type[T]) -> Completion[T]: ...


class LLMError(RuntimeError):
    pass


class GeminiLLM:
    """Gemini through the official ``google-genai`` SDK, with retries for free-tier rate limits."""

    def __init__(
        self,
        model: str = "gemini-3.5-flash-lite",
        api_key: str | None = None,
        thinking_level: str | None = None,
        client: Any = None,
    ) -> None:
        self.name = model
        self.thinking_level = thinking_level
        if client is None:  # pragma: no cover - needs a real key; tests pass a fake client
            from google import genai
            from google.genai import types

            key = api_key or os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
            if not key:
                raise LLMError("Set GEMINI_API_KEY (free from https://aistudio.google.com/apikey)")
            retry = types.HttpRetryOptions(attempts=6, initial_delay=5, max_delay=60, exp_base=2)
            client = genai.Client(api_key=key, http_options=types.HttpOptions(retry_options=retry))
        self._client = client

    def generate[T: BaseModel](self, system: str, prompt: str, schema: type[T]) -> Completion[T]:
        config: dict[str, Any] = {
            "system_instruction": system,
            "response_mime_type": "application/json",
            "response_schema": schema,
        }
        if self.thinking_level:
            config["thinking_config"] = {"thinking_level": self.thinking_level}
        response = self._client.models.generate_content(model=self.name, contents=prompt, config=config)
        parsed = response.parsed
        if not isinstance(parsed, schema):
            text = getattr(response, "text", None)
            if not text:
                raise LLMError(f"{self.name} returned no usable output (blocked or empty)")
            parsed = schema.model_validate_json(text)
        usage = response.usage_metadata
        output = (usage.candidates_token_count or 0) + (usage.thoughts_token_count or 0) if usage else 0
        return Completion(
            parsed=parsed,
            model=str(getattr(response, "model_version", None) or self.name),
            input_tokens=int(usage.prompt_token_count or 0) if usage else 0,
            output_tokens=int(output),
        )


class OllamaLLM:
    """A local model served by Ollama (https://ollama.com), using its JSON schema output."""

    def __init__(
        self,
        model: str = "gemma4:e4b",  # Gemma 4 E4B: Apache 2.0, runs on a laptop
        host: str | None = None,
        timeout: float = 300.0,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.name = model
        base = host or os.environ.get("OLLAMA_HOST") or "http://localhost:11434"
        if not base.startswith("http"):
            base = f"http://{base}"
        self._http = httpx.Client(base_url=base, timeout=timeout, transport=transport)

    def generate[T: BaseModel](self, system: str, prompt: str, schema: type[T]) -> Completion[T]:
        try:
            response = self._http.post(
                "/api/chat",
                json={
                    "model": self.name,
                    "messages": [{"role": "system", "content": system}, {"role": "user", "content": prompt}],
                    "format": schema.model_json_schema(),
                    "stream": False,
                    "options": {"temperature": 0},
                },
            )
        except httpx.ConnectError as exc:
            raise LLMError(
                f"Ollama is not running at {self._http.base_url}. Start it with `ollama serve`."
            ) from exc
        if response.status_code == 404:
            raise LLMError(f"Model {self.name} not found. Pull it with `ollama pull {self.name}`.")
        response.raise_for_status()
        data = response.json()
        try:
            parsed = schema.model_validate_json(data["message"]["content"])
        except (KeyError, ValueError) as exc:
            raise LLMError(f"{self.name} did not return valid JSON: {json.dumps(data)[:200]}") from exc
        return Completion(
            parsed=parsed,
            model=str(data.get("model", self.name)),
            input_tokens=int(data.get("prompt_eval_count", 0)),
            output_tokens=int(data.get("eval_count", 0)),
        )


DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"
DEFAULT_OLLAMA_MODEL = "gemma4:e4b"


def make_llm(provider: str, model: str | None = None, thinking_level: str | None = None) -> LLM:
    if provider == "gemini":
        return GeminiLLM(model or DEFAULT_GEMINI_MODEL, thinking_level=thinking_level)
    if provider == "ollama":
        return OllamaLLM(model or DEFAULT_OLLAMA_MODEL)
    raise ValueError(f"unknown provider {provider!r}: use 'gemini' or 'ollama'")
