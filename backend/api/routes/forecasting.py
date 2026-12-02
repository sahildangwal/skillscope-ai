"""Skill demand forecasting API."""

from __future__ import annotations

import json
from typing import Any, Literal

from fastapi import APIRouter, HTTPException, Query
from fastapi.concurrency import run_in_threadpool

from backend.config import PROJECT_ROOT
from backend.forecasting import service
from backend.forecasting.series import UnknownSkill

router = APIRouter(prefix="/api/forecast", tags=["forecasting"])


@router.get("/skill/{skill}")
async def forecast_skill(skill: str, dataset: Literal["real", "original_synthetic"] = "real",
                         role: str | None = Query(None, max_length=300),
                         horizon: int | None = Query(None, ge=1, le=12)) -> dict[str, Any]:
    try:
        return await run_in_threadpool(service.forecast, skill, dataset, role, horizon)
    except UnknownSkill:
        raise HTTPException(404, f"Unknown skill: {skill}") from None
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from None


@router.get("/skill/{skill}/runs")
def stored(skill: str, dataset: Literal["real", "original_synthetic"] = "real") -> list[dict[str, Any]]:
    return service.stored_runs(skill, dataset)


@router.get("/evaluation")
def evaluation() -> list[dict[str, Any]]:
    path = PROJECT_ROOT / "backend" / "evaluation" / "results" / "forecasting.json"
    if not path.exists():
        raise HTTPException(404, "Forecast evaluation not run yet: python -m backend.forecasting.evaluation")
    return json.loads(path.read_text(encoding="utf-8"))
