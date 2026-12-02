"""Ingestion API: upload an additional CSV for a known source and track runs.

The upload is validated synchronously (file type, size, required columns), so a
bad file is rejected before anything is written. Loading, NLP extraction and
aggregation then run as a background task; poll ``GET /api/ingestion/runs/{id}``.
"""

from __future__ import annotations

import logging
import re
import uuid
from datetime import datetime
from typing import Any

import pandas as pd
from fastapi import APIRouter, BackgroundTasks, Depends, File, Form, HTTPException, UploadFile
from pydantic import BaseModel
from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.config import get_settings
from backend.database.connection import get_session
from backend.database.models import IngestionRun
from backend.ingestion.sources import ADAPTERS, SchemaError, get_adapter

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/ingestion", tags=["ingestion"])

_SAFE_NAME = re.compile(r"[^A-Za-z0-9._-]+")


class SourceInfo(BaseModel):
    key: str
    name: str
    is_synthetic: bool
    required_columns: list[str]


class RunInfo(BaseModel):
    id: int
    source: str
    file_name: str
    status: str
    started_at: datetime
    finished_at: datetime | None
    rows_read: int
    rows_inserted: int
    rows_duplicate: int
    rows_rejected: int
    error_message: str | None
    stats: dict[str, Any] | None


class UploadResponse(BaseModel):
    run_id: int
    status: str
    message: str


def _run_info(run: IngestionRun) -> RunInfo:
    return RunInfo(
        id=run.id, source=run.source.key, file_name=run.file_name, status=run.status,
        started_at=run.started_at, finished_at=run.finished_at, rows_read=run.rows_read,
        rows_inserted=run.rows_inserted, rows_duplicate=run.rows_duplicate,
        rows_rejected=run.rows_rejected, error_message=run.error_message, stats=run.stats,
    )


def _process(source: str, path, run_id: int) -> None:
    from backend.analytics.aggregations import compute_all
    from backend.ingestion.extraction import extract_pending
    from backend.ingestion.pipeline import ingest_file
    from backend.ingestion.taxonomy_sync import sync_taxonomy

    try:
        ingest_file(source, path, run_id=run_id)
        sync_taxonomy()
        extract_pending()
        compute_all()
        from backend.api.cache import clear_all

        clear_all()  # analytics results are stale after new data
        from backend.knowledge_graph import analysis, builder
        from backend.recommendations import engine

        builder.clear_cache()
        analysis.metrics.cache_clear()
        engine._role_momentum.cache_clear()
        engine._role_trends.cache_clear()
    except Exception:  # recorded on the run by ingest_file; log the rest
        logger.exception("Background ingestion for run %s failed", run_id)


@router.get("/sources", response_model=list[SourceInfo])
def list_sources() -> list[SourceInfo]:
    return [SourceInfo(key=a.key, name=a.name, is_synthetic=a.is_synthetic,
                       required_columns=list(a.required_columns)) for a in ADAPTERS.values()]


@router.post("/upload", response_model=UploadResponse, status_code=202)
async def upload(
    background: BackgroundTasks,
    source: str = Form(..., description="Source adapter key, see /api/ingestion/sources"),
    file: UploadFile = File(...),
) -> UploadResponse:
    from backend.ingestion.pipeline import start_run

    try:
        adapter = get_adapter(source)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from None
    if not (file.filename or "").lower().endswith(".csv"):
        raise HTTPException(415, "Only .csv files are accepted")

    settings = get_settings()
    limit = settings.ingestion_max_upload_mb * 1024 * 1024
    dest_dir = settings.raw_dir / "uploads"
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest = dest_dir / f"{uuid.uuid4().hex[:12]}_{_SAFE_NAME.sub('_', file.filename)[:80]}"
    size = 0
    with dest.open("wb") as out:
        while chunk := await file.read(1 << 20):
            size += len(chunk)
            if size > limit:
                out.close()
                dest.unlink(missing_ok=True)
                raise HTTPException(413, f"File exceeds {settings.ingestion_max_upload_mb} MB")
            out.write(chunk)
    try:
        adapter.check_columns(pd.read_csv(dest, nrows=0).columns.tolist())
        run_id, _, done = start_run(source, dest)
    except (SchemaError, pd.errors.ParserError, pd.errors.EmptyDataError, UnicodeDecodeError) as exc:
        dest.unlink(missing_ok=True)
        raise HTTPException(422, f"Invalid file: {exc}") from None
    if done:
        dest.unlink(missing_ok=True)
        return UploadResponse(run_id=run_id, status="completed",
                              message="This exact file was already ingested; nothing to do.")
    background.add_task(_process, source, dest, run_id)
    return UploadResponse(run_id=run_id, status="running",
                          message="Accepted. Poll /api/ingestion/runs/{run_id} for progress.")


@router.get("/runs", response_model=list[RunInfo])
def list_runs(limit: int = 20, session: Session = Depends(get_session)) -> list[RunInfo]:
    runs = session.scalars(select(IngestionRun).order_by(IngestionRun.id.desc()).limit(min(limit, 100)))
    return [_run_info(r) for r in runs]


@router.get("/runs/{run_id}", response_model=RunInfo)
def get_run(run_id: int, session: Session = Depends(get_session)) -> RunInfo:
    run = session.get(IngestionRun, run_id)
    if run is None:
        raise HTTPException(404, "Run not found")
    return _run_info(run)

