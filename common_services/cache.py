"""
Cache & Queue service for Scubertech AI Platform.

Uses Redis when REDIS_URL is configured and `redis` package is available;
otherwise falls back cleanly to a thread-safe in-memory TTL cache.
"""

import json
import threading
import time
from typing import Any

from common_services.config import resolve_secret

_MEM_LOCK = threading.Lock()
_MEM_CACHE: dict[str, tuple[float, str]] = {}
_REDIS_CLIENT = None
_REDIS_CHECKED = False


def _get_redis():
    global _REDIS_CLIENT, _REDIS_CHECKED
    if _REDIS_CHECKED:
        return _REDIS_CLIENT
    _REDIS_CHECKED = True
    url = resolve_secret("REDIS_URL")
    if not url:
        return None
    try:
        import redis  # type: ignore

        client = redis.from_url(url, decode_responses=True, socket_timeout=2)
        client.ping()
        _REDIS_CLIENT = client
    except Exception:
        _REDIS_CLIENT = None
    return _REDIS_CLIENT


def cache_backend_name() -> str:
    return "Redis (External)" if _get_redis() is not None else "In-Memory TTL Cache (Fallback)"


def cache_get(key: str) -> Any | None:
    r = _get_redis()
    if r is not None:
        try:
            raw = r.get(key)
            return json.loads(raw) if raw is not None else None
        except Exception:
            pass
    with _MEM_LOCK:
        item = _MEM_CACHE.get(key)
        if item is None:
            return None
        exp, raw = item
        if time.time() > exp:
            _MEM_CACHE.pop(key, None)
            return None
        return json.loads(raw)


def cache_set(key: str, value: Any, ttl_seconds: int = 300) -> None:
    raw = json.dumps(value, default=str)
    r = _get_redis()
    if r is not None:
        try:
            r.setex(key, ttl_seconds, raw)
            return
        except Exception:
            pass
    with _MEM_LOCK:
        _MEM_CACHE[key] = (time.time() + ttl_seconds, raw)
