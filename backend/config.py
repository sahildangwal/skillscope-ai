"""Environment-based configuration.

All settings come from environment variables (or a local, git-ignored ``.env``).
Secrets are held as ``SecretStr`` so they never appear in logs or reprs.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import AliasChoices, Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="SKILLSCOPE_",
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    environment: Literal["development", "test", "production"] = "development"
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"

    # Required: no credentials are hardcoded anywhere in the code base.
    database_url: SecretStr
    readonly_database_url: SecretStr

    data_dir: Path = PROJECT_ROOT / "data"

    # LLM provider. "none" = local mode: retrieval, SQL facts and template answers.
    # "groq" and "openai_compatible" speak the OpenAI chat-completions API
    # (Groq, OpenAI, Ollama, vLLM, ...); "anthropic" uses the Anthropic SDK.
    llm_provider: Literal["none", "groq", "openai_compatible", "anthropic"] = "none"
    llm_api_key: SecretStr | None = Field(
        default=None,
        validation_alias=AliasChoices("SKILLSCOPE_LLM_API_KEY", "GROQ_API_KEY"),
    )
    anthropic_api_key: SecretStr | None = Field(
        default=None,
        validation_alias=AliasChoices("ANTHROPIC_API_KEY", "SKILLSCOPE_ANTHROPIC_API_KEY"),
    )
    llm_base_url: str | None = None  # default for groq: https://api.groq.com/openai/v1
    llm_model: str | None = None  # anthropic default: claude-opus-5-5
    llm_effort: Literal["low", "medium", "high"] = "low"  # anthropic only
    # OpenAI-compatible reasoning models (e.g. gpt-oss on Groq): "low" saves tokens and
    # avoids answers cut off by hidden reasoning. Sent only when set.
    llm_reasoning_effort: Literal["low", "medium", "high"] | None = None
    llm_timeout_s: float = Field(default=45.0, gt=0)

    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    rag_reranker: bool = True
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    # CPU threads for the embedding / reranker models. None = half the visible cores (at least 1): using all of
    # them oversubscribes containers with a CPU quota, which made one short encode ~50x slower in testing.
    torch_threads: int | None = Field(default=None, ge=1, le=64)

    max_upload_mb: int = Field(default=10, ge=1, le=50)  # resumes
    ingestion_max_upload_mb: int = Field(default=2048, ge=1)  # dataset CSVs

    @model_validator(mode="after")
    def _check_llm(self) -> "Settings":
        def has(secret: SecretStr | None) -> bool:
            return bool(secret and secret.get_secret_value())

        if self.llm_provider == "anthropic" and not has(self.anthropic_api_key):
            raise ValueError("SKILLSCOPE_LLM_PROVIDER=anthropic requires ANTHROPIC_API_KEY")
        if self.llm_provider in ("groq", "openai_compatible"):
            if not has(self.llm_api_key):
                raise ValueError(f"SKILLSCOPE_LLM_PROVIDER={self.llm_provider} requires GROQ_API_KEY "
                                 "or SKILLSCOPE_LLM_API_KEY")
            if not self.llm_model:
                raise ValueError(f"SKILLSCOPE_LLM_PROVIDER={self.llm_provider} requires SKILLSCOPE_LLM_MODEL")
            if self.llm_provider == "openai_compatible" and not self.llm_base_url:
                raise ValueError("SKILLSCOPE_LLM_PROVIDER=openai_compatible requires SKILLSCOPE_LLM_BASE_URL")
        return self

    @property
    def raw_dir(self) -> Path:
        return self.data_dir / "raw"

    @property
    def processed_dir(self) -> Path:
        return self.data_dir / "processed"

    @property
    def embeddings_dir(self) -> Path:
        return self.data_dir / "embeddings"


@lru_cache
def get_settings() -> Settings:
    return Settings()  # type: ignore[call-arg]
