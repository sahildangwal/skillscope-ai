"""Model evaluation results. Only measured results are returned; components that
have not been evaluated yet are listed with status 'not_evaluated'."""

from __future__ import annotations

import json
from typing import Any

from fastapi import APIRouter

from backend.config import PROJECT_ROOT

router = APIRouter(prefix="/api/evaluation", tags=["evaluation"])
RESULTS = PROJECT_ROOT / "backend" / "evaluation" / "results"

PLANNED = {
    "rag_retrieval": "Precision@K, Recall@K, MRR on hand-checked questions (Phase 6/13)",
    "rag_generation": "Groundedness, citation correctness, answer relevance (Phase 6/13)",
    "recommendations": "Skill coverage and ranking quality (Phase 11/13)",
}


@router.get("/metrics")
def metrics() -> dict[str, Any]:
    out: dict[str, Any] = {}
    path = RESULTS / "skill_extraction.json"
    if path.exists():
        out["skill_extraction"] = {"status": "measured", **json.loads(path.read_text(encoding="utf-8"))}
        run1 = RESULTS / "skill_extraction_run1.json"
        if run1.exists():
            r1 = json.loads(run1.read_text(encoding="utf-8"))
            out["skill_extraction"]["run1"] = {"skills_field_only": r1["skills_field_only"],
                                               "full_text": r1["full_text"]}
    else:
        out["skill_extraction"] = {"status": "not_evaluated"}
    fc = RESULTS / "forecasting.json"
    if fc.exists():
        runs = json.loads(fc.read_text(encoding="utf-8"))
        out["forecasting"] = {"status": "measured", "runs": [{k: r[k] for k in ("generated_at", "dataset", "skills",
                                                                                "horizon", "frequency", "summary")}
                                                             for r in runs]}
    else:
        out["forecasting"] = {"status": "not_evaluated", "planned": "Rolling-origin backtest (Phase 9)"}
    for key, what in PLANNED.items():
        out[key] = {"status": "not_evaluated", "planned": what}
    return out
