"""Database engines and sessions.

Two engines are exposed:

* ``get_engine()``          read/write, used by the pipeline and API services.
* ``get_readonly_engine()`` used only to execute NL2SQL queries. It connects as a
  SELECT-only role *and* forces read-only transactions with a statement timeout,
  so a bad query can neither modify data nor run unbounded.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from functools import lru_cache

from sqlalchemy import Engine, create_engine
from sqlalchemy.orm import Session, sessionmaker

from backend.config import get_settings

READONLY_STATEMENT_TIMEOUT_MS = 10_000


def psycopg_dsn() -> str:
    """libpq connection string for code that uses psycopg directly (bulk COPY)."""
    url = get_settings().database_url.get_secret_value()
    return url.replace("postgresql+psycopg://", "postgresql://", 1)


@lru_cache
def get_engine() -> Engine:
    settings = get_settings()
    return create_engine(
        settings.database_url.get_secret_value(),
        pool_pre_ping=True,
        pool_size=5,
        max_overflow=10,
    )


@lru_cache
def get_readonly_engine() -> Engine:
    settings = get_settings()
    return create_engine(
        settings.readonly_database_url.get_secret_value(),
        pool_pre_ping=True,
        pool_size=2,
        max_overflow=2,
        connect_args={
            "options": (
                "-c default_transaction_read_only=on "
                f"-c statement_timeout={READONLY_STATEMENT_TIMEOUT_MS}"
            )
        },
    )


@lru_cache
def _session_factory() -> sessionmaker[Session]:
    return sessionmaker(bind=get_engine(), expire_on_commit=False)


@contextmanager
def session_scope() -> Iterator[Session]:
    """Transactional scope for scripts and pipeline code."""
    session = _session_factory()()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


def get_session() -> Iterator[Session]:
    """FastAPI dependency."""
    session = _session_factory()()
    try:
        yield session
    finally:
        session.close()
