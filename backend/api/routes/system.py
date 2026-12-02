"""System endpoints: health and readiness."""

from __future__ import annotations

import logging
from typing import Literal

from fastapi import APIRouter, Depends
from pydantic import BaseModel
from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from backend import __version__
from backend.config import get_settings
from backend.database.connection import get_session

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api", tags=["system"])


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    version: str
    environment: str
    database: Literal["ok", "unavailable"]
    schema_revision: str | None
    llm_provider: str


@router.get("/health", response_model=HealthResponse)
def health(session: Session = Depends(get_session)) -> HealthResponse:
    settings = get_settings()
    revision: str | None = None
    try:
        revision = session.execute(text("SELECT version_num FROM alembic_version")).scalar()
        db_status: Literal["ok", "unavailable"] = "ok"
    except SQLAlchemyError:
        logger.exception("Database health check failed")
        db_status = "unavailable"
    return HealthResponse(
        status="ok" if db_status == "ok" else "degraded",
        version=__version__,
        environment=settings.environment,
        database=db_status,
        schema_revision=revision,
        llm_provider=settings.llm_provider,
    )
