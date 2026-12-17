"""Settings, read from environment variables prefixed ASKPEPS_ (or a .env file)."""

from __future__ import annotations

from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

from askpeps.corpus import DEFAULT_PEPS_REF


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="ASKPEPS_", env_file=".env", extra="ignore")

    data_dir: Path = Path("data")
    qdrant_url: str | None = None
    peps_ref: str = DEFAULT_PEPS_REF

    embed_model: str = "BAAI/bge-small-en-v1.5"
    rerank_model: str = "Xenova/ms-marco-MiniLM-L-6-v2"
    use_reranker: bool = True
    chunk_words: int = 220
    chunk_overlap: int = 40

    # "gemini" (free tier API key) or "ollama" (local, no key). Empty model = provider default.
    provider: str = "gemini"
    model: str | None = None
    thinking_level: str | None = None  # e.g. "low" for thinking models such as gemini-3.8-flash
    top_k: int = 6
    prices_file: Path = Path("prices.json")
    results_dir: Path = Path("evals/results")
    # Public demo protection: questions per visitor per minute, and per day in total (0 = off).
    ask_per_minute: int = 0
    ask_per_day: int = 0
    budget_usd: float | None = None

    @property
    def peps_dir(self) -> Path:
        return self.data_dir / "peps"

    @property
    def index_dir(self) -> Path:
        return self.data_dir / "index"
