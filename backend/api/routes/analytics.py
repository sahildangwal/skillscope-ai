"""Analytics API: overview, skills, categories, trends, roles, combinations.

Every endpoint takes the same filter parameters (source, role, IT subset, dates,
country, denominator) and returns figures computed in SQL. Responses state the
filter used and the number of postings it covers.
"""

from __future__ import annotations

import datetime as dt
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Query

from backend.analytics import queries as q
from backend.api.cache import ttl_cache

router = APIRouter(prefix="/api/analytics", tags=["analytics"])


def filters(
    source: str = Query(..., description="Data source key, see /api/analytics/sources"),
    role: str | None = Query(None, max_length=300),
    it_only: bool = Query(False, description="Original project's 32-title IT subset (Kaggle source)"),
    date_from: dt.date | None = None,
    date_to: dt.date | None = None,
    country: str | None = Query(None, max_length=100),
    skills_listed_only: bool = Query(
        False, description="Denominator = postings listing at least one recognised skill"),
) -> q.Filters:
    f = q.Filters(source=source, role=role, it_only=it_only, date_from=date_from, date_to=date_to,
                  country=country, skills_listed_only=skills_listed_only)
    try:
        q.source_id(source)
    except q.UnknownSource:
        raise HTTPException(404, f"Unknown source {source!r}") from None
    if date_from and date_to and date_from > date_to:
        raise HTTPException(422, "date_from must not be after date_to")
    return f


def _describe(f: q.Filters) -> dict[str, Any]:
    return {k: v for k, v in f.__dict__.items() if v not in (None, False)}


# Cached wrappers (results change only when data is ingested).
_overview = ttl_cache()(q.overview)
_top_skills = ttl_cache()(q.top_skills)
_categories = ttl_cache()(q.category_breakdown)
_monthly = ttl_cache()(lambda f, skills: q.monthly_counts(f, list(skills) if skills else None))
_trend_tests = ttl_cache()(q.trend_tests)
_roles = ttl_cache()(q.roles)
_combinations = ttl_cache()(q.skill_combinations)
_associated = ttl_cache()(q.associated_skills)
_compare = ttl_cache()(lambda source, roles, limit, kw: q.compare_roles(source, list(roles), limit, **dict(kw)))
_sources = ttl_cache()(q.list_sources)
_quality = ttl_cache()(q.data_quality)
_countries = ttl_cache()(q.countries)


@router.get("/sources")
def sources() -> list[dict[str, Any]]:
    return _sources()


@router.get("/overview")
def overview(f: q.Filters = Depends(filters)) -> dict[str, Any]:
    return {"filters": _describe(f), **_overview(f), "data_quality": _quality(f.source)}


@router.get("/skills")
def skills(f: q.Filters = Depends(filters), limit: int = Query(20, ge=1, le=200),
           category: str | None = None) -> dict[str, Any]:
    return {"filters": _describe(f), **_top_skills(f, limit, category)}


@router.get("/categories")
def categories(f: q.Filters = Depends(filters)) -> dict[str, Any]:
    return {"filters": _describe(f), **_categories(f)}


@router.get("/trends")
def trends(f: q.Filters = Depends(filters),
           skills: list[str] = Query(..., min_length=1, max_length=8)) -> dict[str, Any]:
    return {"filters": _describe(f), **_monthly(f, tuple(skills))}


@router.get("/trend-tests")
def trend_tests(f: q.Filters = Depends(filters), min_postings: int = Query(200, ge=10)) -> dict[str, Any]:
    return {"filters": _describe(f), **_trend_tests(f, min_postings)}


@router.get("/roles")
def roles(f: q.Filters = Depends(filters)) -> dict[str, Any]:
    return {"filters": _describe(f), "roles": _roles(f)}


@router.get("/countries")
def countries(source: str) -> list[str]:
    try:
        return _countries(source)
    except q.UnknownSource:
        raise HTTPException(404, f"Unknown source {source!r}") from None


@router.get("/combinations")
def combinations(f: q.Filters = Depends(filters), limit: int = Query(20, ge=1, le=100),
                 min_postings: int = Query(20, ge=1)) -> dict[str, Any]:
    return {"filters": _describe(f), **_combinations(f, limit, min_postings)}


@router.get("/associated")
def associated(skill: str, f: q.Filters = Depends(filters),
               limit: int = Query(15, ge=1, le=100)) -> dict[str, Any]:
    return {"filters": _describe(f), **_associated(f, skill, limit)}


@router.get("/compare-roles")
def compare_roles(f: q.Filters = Depends(filters),
                  roles: list[str] = Query(..., min_length=2, max_length=4),
                  limit: int = Query(12, ge=1, le=50)) -> dict[str, Any]:
    kw = (("it_only", f.it_only), ("skills_listed_only", f.skills_listed_only))
    return {"filters": _describe(f), **_compare(f.source, tuple(roles), limit, kw)}
