"""Resume analysis API.

The upload is read into memory, analysed and discarded: it is never written to disk
or logged. Optional ``save_results`` stores derived skills and scores only.
"""

from __future__ import annotations

import logging
from typing import Any, Literal

from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool

from backend.config import get_settings
from backend.knowledge_graph.builder import get_graph
from backend.resume_analyzer.analyzer import analyse, save_session, target_roles
from backend.resume_analyzer.parser import ResumeError, parse_resume

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/resume", tags=["resume"])
ALLOWED_TYPES = {"application/pdf", "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                 "application/octet-stream", ""}


@router.get("/roles")
async def roles() -> list[dict[str, Any]]:
    return await run_in_threadpool(target_roles)


@router.post("/analyze")
async def analyze(
    file: UploadFile = File(..., description="PDF or DOCX resume"),
    target_role: str = Form(..., max_length=300),
    dataset: Literal["real", "original_synthetic"] = Form("real"),
    save_results: bool = Form(False, description="Store derived skills and scores (never the resume)"),
) -> dict[str, Any]:
    max_bytes = get_settings().max_upload_mb * 1024 * 1024
    if (file.content_type or "") not in ALLOWED_TYPES:
        raise HTTPException(415, "Only PDF and Word (.docx) files are accepted.")
    data = await file.read(max_bytes + 1)  # read at most one byte past the limit
    if f"role:{target_role}" not in get_graph(dataset):
        raise HTTPException(422, f"Unknown target role for this dataset: {target_role}")
    try:
        parsed = await run_in_threadpool(parse_resume, file.filename or "", data, max_bytes)
    except ResumeError as exc:
        raise HTTPException(422, str(exc)) from None
    finally:
        del data  # drop the raw bytes as soon as parsing is done
    result = await run_in_threadpool(analyse, parsed, target_role, dataset)
    logger.info("Resume analysed: %d skills, target %s, score %.1f",  # no resume content in logs
                len(result["skills"]), target_role, result["readiness"]["score"])
    if save_results:
        result["session_id"] = await run_in_threadpool(save_session, result)
    return result
