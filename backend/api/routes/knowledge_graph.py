"""Technology knowledge graph API (NetworkX graph built from observed co-occurrence)."""

from __future__ import annotations

from typing import Any, Literal

from fastapi import APIRouter, HTTPException, Query
from fastapi.concurrency import run_in_threadpool

from backend.knowledge_graph import analysis as ka

router = APIRouter(prefix="/api/knowledge-graph", tags=["knowledge graph"])
Dataset = Literal["real", "original_synthetic"]


def _nf(name: str) -> HTTPException:
    return HTTPException(404, f"'{name}' is not in the knowledge graph (it may have too few postings)")


@router.get("/overview")
async def overview(dataset: Dataset = "real", top: int = Query(15, ge=1, le=100)) -> dict[str, Any]:
    m = await run_in_threadpool(ka.metrics, dataset)
    nodes = m["nodes"]

    def rank(key: str) -> list[dict[str, Any]]:
        return [{"skill": k, **v} for k, v in sorted(nodes.items(), key=lambda kv: -kv[1][key])[:top]]

    return {k: v for k, v in m.items() if k != "nodes"} | {
        "top_degree": rank("degree_centrality"), "top_betweenness": rank("betweenness"),
        "top_weighted_degree": rank("weighted_degree")}


@router.get("/skill/{skill}")
async def skill(skill: str, dataset: Dataset = "real", k: int = Query(12, ge=1, le=50)) -> dict[str, Any]:
    try:
        return await run_in_threadpool(ka.skill_profile, skill, dataset, k)
    except ka.UnknownNode:
        raise _nf(skill) from None


@router.get("/subgraph")
async def subgraph(center: str, dataset: Dataset = "real", k: int = Query(12, ge=1, le=40),
                   with_roles: bool = True) -> dict[str, Any]:
    try:
        return await run_in_threadpool(ka.subgraph, center, dataset, k, with_roles)
    except ka.UnknownNode:
        raise _nf(center) from None


@router.get("/path")
async def path(from_skill: str = Query(..., alias="from"), to_skill: str = Query(..., alias="to"),
               dataset: Dataset = "real") -> dict[str, Any]:
    try:
        return await run_in_threadpool(ka.learning_path, from_skill, to_skill, dataset)
    except ka.UnknownNode as exc:
        raise _nf(str(exc).strip("'").split(":", 1)[-1]) from None


@router.get("/search")
def search(q: str = Query(..., min_length=1, max_length=100), dataset: Dataset = "real") -> list[dict[str, Any]]:
    return ka.search_skills(q, dataset)
