"""Small thread-safe TTL cache for expensive analytical queries.

Results only change when data is ingested, so ingestion calls ``clear_all()``.
"""

from __future__ import annotations

import functools
import threading
import time
from collections.abc import Callable
from typing import Any, TypeVar

F = TypeVar("F", bound=Callable[..., Any])
_registry: list[Callable[[], None]] = []


def ttl_cache(seconds: int = 600, maxsize: int = 256) -> Callable[[F], F]:
    def decorator(fn: F) -> F:
        store: dict[Any, tuple[float, Any]] = {}
        lock = threading.Lock()

        @functools.wraps(fn)
        def wrapper(*args, **kwargs):
            key = (args, tuple(sorted(kwargs.items())))
            now = time.monotonic()
            with lock:
                hit = store.get(key)
                if hit and now - hit[0] < seconds:
                    return hit[1]
            value = fn(*args, **kwargs)
            with lock:
                if len(store) >= maxsize:
                    store.pop(next(iter(store)))
                store[key] = (now, value)
            return value

        wrapper.cache_clear = store.clear  # type: ignore[attr-defined]
        _registry.append(store.clear)
        return wrapper  # type: ignore[return-value]

    return decorator


def clear_all() -> None:
    for clear in _registry:
        clear()
