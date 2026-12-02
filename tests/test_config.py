import pytest
from pydantic import ValidationError

from backend.config import Settings


def _base(**kw):
    return Settings(
        database_url="postgresql+psycopg://u:secret-pw@h/db",
        readonly_database_url="postgresql+psycopg://r:ro-pw@h/db",
        **kw,
    )


def test_secrets_are_not_exposed_in_repr():
    s = _base(anthropic_api_key="sk-ant-should-not-leak")
    dumped = repr(s) + str(s.model_dump())
    assert "secret-pw" not in dumped
    assert "ro-pw" not in dumped
    assert "sk-ant-should-not-leak" not in dumped


def test_anthropic_provider_requires_key(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    with pytest.raises(ValidationError, match="ANTHROPIC_API_KEY"):
        Settings(
            database_url="postgresql+psycopg://u@h/db",
            readonly_database_url="postgresql+psycopg://u@h/db",
            llm_provider="anthropic",
            _env_file=None,
        )


def test_local_mode_needs_no_key():
    assert _base(llm_provider="none").llm_provider == "none"


def test_database_url_is_required(monkeypatch):
    monkeypatch.delenv("SKILLSCOPE_DATABASE_URL", raising=False)
    monkeypatch.delenv("SKILLSCOPE_READONLY_DATABASE_URL", raising=False)
    with pytest.raises(ValidationError):
        Settings(_env_file=None)
