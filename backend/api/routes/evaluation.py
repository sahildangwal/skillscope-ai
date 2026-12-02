"""Model evaluation results. Only measured results are returned (read from backend/evaluation/results,
written by the evaluation scripts); a component whose script has not been run is listed with status
'not_evaluated' and the command that measures it."""

from __future__ import annotations

import json
from typing import Any

from fastapi import APIRouter

from backend.config import PROJECT_ROOT

router = APIRouter(prefix="/api/evaluation", tags=["evaluation"])
RESULTS = PROJECT_ROOT / "backend" / "evaluation" / "results"



def _load(name: str) -> Any:
    path = RESULTS / f"{name}.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def _not_run(command: str) -> dict[str, Any]:
    return {"status": "not_evaluated", "planned": f"Run: python -m {command}"}


def _retrieval() -> dict[str, Any]:
    r = _load("retrieval")
    if not r:
        return _not_run("backend.evaluation.retrieval_eval")
    return {"status": "measured", **{k: r[k] for k in ("generated_at", "k", "queries", "summary", "ndcg_comparisons")}}


def _nl2sql() -> dict[str, Any]:
    r = _load("nl2sql")
    if not r:
        return _not_run("backend.evaluation.nl2sql_eval")
    keep = ("generator", "generated_at", "execution_accuracy", "correct", "answerable", "valid_sql_rate", "repaired",
            "decline_accuracy", "declined_total", "unsafe_executed", "median_seconds")
    gens = [{**{k: g.get(k) for k in keep},
             "misses": [{"id": q["id"], "question": q["question"], "detail": q["detail"]}
                        for q in g["per_question"] if not q["correct"]]} for g in r["generators"]]
    out = {"status": "measured", "generated_at": r["generated_at"], "answerable": r["answerable"],
           "declined": r["declined"], "generators": gens}
    first = _load("nl2sql_run1")
    if first:
        out["run1"] = [{k: g.get(k) for k in keep} for g in first["generators"]]
    return out


def _recommendations() -> dict[str, Any]:
    r = _load("recommendations")
    if not r:
        return _not_run("backend.evaluation.recommendation_eval")
    return {"status": "measured", **{k: r.get(k) for k in ("generated_at", "postings", "sample_offset", "role_ranking",
                                                          "next_skill")}}


def _assistant() -> dict[str, Any]:
    r = _load("assistant")
    if not r:
        return _not_run("backend.evaluation.assistant_eval")
    keep = ("generated_at", "provider", "in_scope", "out_of_scope", "understanding", "answered", "llm_answer_accepted",
            "final_answer_verified", "mean_citations", "refusal_accuracy", "median_seconds")
    out = {"status": "measured", **{k: r[k] for k in keep},
           "per_question": [{k: q.get(k) for k in ("id", "kind", "question", "confidence", "answer_mode", "verified",
                                                    "intent_ok", "roles_ok", "skills_ok", "refused")}
                            for q in r["per_question"]]}
    first = _load("assistant_run1")
    if first:
        out["run1"] = {k: first[k] for k in keep}
    return out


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
        out["forecasting"] = _not_run("backend.forecasting.evaluation")
    out["retrieval"] = _retrieval()
    out["nl2sql"] = _nl2sql()
    out["recommendations"] = _recommendations()
    out["assistant"] = _assistant()
    return out
