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

    llm_provider: Literal["none", "anthropic"] = "none"
    anthropic_api_key: SecretStr | None = Field(
        default=None,
        validation_alias=AliasChoices("ANTHROPIC_API_KEY", "SKILLSCOPE_ANTHROPIC_API_KEY"),
    )
    llm_model: str | None = None

    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"

    max_upload_mb: int = Field(default=10, ge=1, le=50)  # resumes
    ingestion_max_upload_mb: int = Field(default=2048, ge=1)  # dataset CSVs

    @model_validator(mode="after")
    def _check_llm(self) -> "Settings":
        if self.llm_provider == "anthropic" and not (
            self.anthropic_api_key and self.anthropic_api_key.get_secret_value()
        ):
            raise ValueError("SKILLSCOPE_LLM_PROVIDER=anthropic requires ANTHROPIC_API_KEY")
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
