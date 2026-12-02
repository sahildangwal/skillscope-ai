"""FastAPI application entry point.

Run locally with:  uvicorn backend.main:app --reload
OpenAPI docs:      http://localhost:8000/docs
"""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from backend import __version__
from backend.api.routes import (
    analytics, assistant, evaluation, forecasting, ingestion, knowledge_graph, nl2sql, recommendations, resume,
    search, system,
)
from backend.config import get_settings
from backend.logging_config import configure_logging

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(_: FastAPI) -> AsyncIterator[None]:
    settings = get_settings()
    configure_logging(settings.log_level)
    logger.info(
        "SkillScope AI %s starting (env=%s, llm=%s)",
        __version__,
        settings.environment,
        settings.llm_provider,
    )
    yield


app = FastAPI(
    title="SkillScope AI",
    description="Technology job market and career intelligence API.",
    version=__version__,
    lifespan=lifespan,
)


@app.exception_handler(Exception)
async def unhandled_exception(request: Request, exc: Exception) -> JSONResponse:
    # Log the full error server-side; never leak internals (or request bodies,
    # which may contain resume text) to the client or the logs.
    logger.exception("Unhandled error on %s %s", request.method, request.url.path)
    return JSONResponse(status_code=500, content={"detail": "Internal server error"})


app.include_router(system.router)
app.include_router(ingestion.router)
app.include_router(analytics.router)
app.include_router(search.router)
app.include_router(evaluation.router)
app.include_router(assistant.router)
app.include_router(nl2sql.router)
app.include_router(knowledge_graph.router)
app.include_router(recommendations.router)
app.include_router(resume.router)
app.include_router(forecasting.router)
