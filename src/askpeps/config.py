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

    model: str = "claude-opus-5-5"
    effort: str = "low"
    top_k: int = 6
    max_tokens: int = 16000
    prices_file: Path = Path("prices.json")
    budget_usd: float | None = 5.0

    @property
    def peps_dir(self) -> Path:
        return self.data_dir / "peps"

    @property
    def index_dir(self) -> Path:
        return self.data_dir / "index"
