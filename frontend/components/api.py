"""HTTP client for the SkillScope API. The frontend never touches the database
or any credentials; it only calls the FastAPI backend."""

from __future__ import annotations

import os
from typing import Any

import httpx
import streamlit as st

API_URL = os.environ.get("SKILLSCOPE_API_URL", "http://localhost:8000").rstrip("/")


class ApiError(RuntimeError):
    pass


def _clean(params: dict[str, Any] | None) -> dict[str, Any]:
    return {k: v for k, v in (params or {}).items() if v not in (None, False, "", [])}


@st.cache_data(ttl=600, show_spinner=False)
def get(path: str, params: dict[str, Any] | None = None) -> Any:
    try:
        r = httpx.get(f"{API_URL}{path}", params=_clean(params), timeout=60)
    except httpx.HTTPError as exc:
        raise ApiError(f"Cannot reach the API at {API_URL} ({exc.__class__.__name__}). "
                       "Start it with: uvicorn backend.main:app") from None
    if r.status_code >= 400:
        try:
            detail = r.json().get("detail")
        except ValueError:
            detail = r.text[:200]
        raise ApiError(f"API error {r.status_code}: {detail}")
    return r.json()


def safe_get(path: str, params: dict[str, Any] | None = None) -> Any | None:
    """Like ``get`` but shows the error in the page and returns None."""
    try:
        return get(path, params)
    except ApiError as exc:
        st.error(str(exc))
        return None


def post(path: str, payload: dict[str, Any], timeout: float = 180) -> Any:
    """Uncached POST (assistant answers depend on conversation state)."""
    try:
        r = httpx.post(f"{API_URL}{path}", json=payload, timeout=timeout)
    except httpx.HTTPError as exc:
        raise ApiError(f"Cannot reach the API at {API_URL} ({exc.__class__.__name__}).") from None
    if r.status_code >= 400:
        try:
            detail = r.json().get("detail")
        except ValueError:
            detail = r.text[:200]
        raise ApiError(f"API error {r.status_code}: {detail}")
    return r.json()


def post_file(path: str, filename: str, content: bytes, content_type: str, data: dict[str, Any],
              timeout: float = 180) -> Any:
    """Multipart upload. The file goes straight to the API; the frontend does not keep it."""
    try:
        r = httpx.post(f"{API_URL}{path}", files={"file": (filename, content, content_type)},
                       data={k: str(v).lower() if isinstance(v, bool) else str(v) for k, v in data.items()},
                       timeout=timeout)
    except httpx.HTTPError as exc:
        raise ApiError(f"Cannot reach the API at {API_URL} ({exc.__class__.__name__}).") from None
    if r.status_code >= 400:
        try:
            detail = r.json().get("detail")
        except ValueError:
            detail = r.text[:200]
        raise ApiError(f"{detail}")
    return r.json()
