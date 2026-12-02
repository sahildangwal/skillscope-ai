"""Natural language to SQL.

POST /api/nl2sql/query   question -> validated read-only SQL, results, chart spec and explanation
GET  /api/nl2sql/schema  the queryable views (what the model is allowed to use)
"""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel, Field

from backend.nl2sql.engine import answer
from backend.nl2sql.schema import FEW_SHOT, SCHEMA_DOC
from backend.nl2sql.validator import ALLOWED_TABLES, MAX_ROWS

router = APIRouter(prefix="/api/nl2sql", tags=["nl2sql"])


class NL2SQLRequest(BaseModel):
    question: str = Field(min_length=3, max_length=500)


@router.post("/query")
async def query(req: NL2SQLRequest) -> dict[str, Any]:
    return await run_in_threadpool(answer, req.question)


@router.get("/schema")
def schema() -> dict[str, Any]:
    return {"views": sorted(ALLOWED_TABLES), "max_rows": MAX_ROWS, "description": SCHEMA_DOC,
            "examples": [{"question": q, "sql": s} for q, s in FEW_SHOT]}
