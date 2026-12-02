"""Career recommendations API."""

from __future__ import annotations

from typing import Any, Literal

from fastapi import APIRouter, HTTPException, Query
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel, Field

from backend.recommendations import engine

router = APIRouter(prefix="/api/recommendations", tags=["recommendations"])


class RecommendRequest(BaseModel):
    skills: list[str] = Field(min_length=1, max_length=50)
    dataset: Literal["real", "original_synthetic"] = "real"
    top_k: int = Field(5, ge=1, le=10)
    save: bool = True


@router.post("/generate")
async def generate(req: RecommendRequest) -> dict[str, Any]:
    skills = [s.strip()[:100] for s in req.skills if s.strip()]
    if not skills:
        raise HTTPException(422, "Provide at least one skill")
    result = await run_in_threadpool(engine.recommend, skills, req.dataset, req.top_k)
    if not result["recognised_skills"]:
        raise HTTPException(422, "None of the skills were recognised: " + ", ".join(result["unrecognised"]))
    if req.save:
        result["result_id"] = await run_in_threadpool(engine.save, result, skills)
    return result


@router.get("/normalize")
async def normalize(terms: list[str] = Query(..., min_length=1, max_length=50)) -> list[dict[str, Any]]:
    out = await run_in_threadpool(engine.normalise_skills, [t[:100] for t in terms])
    return [n.__dict__ for n in out]
