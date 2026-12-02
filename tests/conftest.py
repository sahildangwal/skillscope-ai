"""Test configuration.

Database tests run against a *separate* test database given by
``SKILLSCOPE_TEST_DATABASE_URL`` (and ``SKILLSCOPE_TEST_READONLY_DATABASE_URL``),
read from the environment or the local .env. They are skipped when unset, so the
pure unit tests still run anywhere.
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

import pytest
from dotenv import dotenv_values

ROOT = Path(__file__).resolve().parent.parent
_env = {**dotenv_values(ROOT / ".env"), **os.environ}

TEST_DB_URL = _env.get("SKILLSCOPE_TEST_DATABASE_URL")
TEST_RO_DB_URL = _env.get("SKILLSCOPE_TEST_READONLY_DATABASE_URL")

# Point the application at the test database before any backend module reads settings.
if TEST_DB_URL:
    os.environ["SKILLSCOPE_DATABASE_URL"] = TEST_DB_URL
    os.environ["SKILLSCOPE_READONLY_DATABASE_URL"] = TEST_RO_DB_URL or TEST_DB_URL
else:  # dummy values so Settings() can be constructed in pure unit tests
    os.environ.setdefault("SKILLSCOPE_DATABASE_URL", "postgresql+psycopg://unused@localhost/unused")
    os.environ.setdefault(
        "SKILLSCOPE_READONLY_DATABASE_URL", "postgresql+psycopg://unused@localhost/unused"
    )
os.environ["SKILLSCOPE_ENVIRONMENT"] = "test"
# Tests never write into the real data/ directory (uploads, embeddings, indexes).
os.environ["SKILLSCOPE_DATA_DIR"] = tempfile.mkdtemp(prefix="skillscope-test-data-")
os.environ["SKILLSCOPE_LLM_PROVIDER"] = "none"

requires_db = pytest.mark.skipif(not TEST_DB_URL, reason="SKILLSCOPE_TEST_DATABASE_URL not set")


@pytest.fixture(scope="session")
def migrated_db() -> str:
    """Migrate the test database from scratch (down to base, then up to head),
    which also proves the migrations are reversible."""
    if not TEST_DB_URL:
        pytest.skip("SKILLSCOPE_TEST_DATABASE_URL not set")
    from alembic import command
    from alembic.config import Config

    cfg = Config(str(ROOT / "alembic.ini"))
    cfg.attributes["configure_logger"] = False
    cfg.set_main_option("sqlalchemy.url", TEST_DB_URL.replace("%", "%%"))
    command.downgrade(cfg, "base")
    command.upgrade(cfg, "head")
    return TEST_DB_URL
