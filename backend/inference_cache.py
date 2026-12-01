"""
Bounded thread-safe LRU cache for pure SAR inference outputs (~1-2 MB RAM max).

Automatically disabled when TESTING=1 (pytest) so mocked tests remain isolated
and real SQLite prediction_id logging still runs outside the cache.
"""

from collections import OrderedDict
import copy
import hashlib
import json
import os
import threading
from typing import Any, Dict, Optional, Sequence

import numpy as np

DEFAULT_INFERENCE_CACHE_MAXSIZE = 32


def is_inference_cache_enabled() -> bool:
    """Disable response caching under TESTING=1 so unit tests observe every call."""
    return os.environ.get("TESTING", "").strip().lower() not in ("1", "true", "yes", "on")


def compute_inference_cache_key(
    endpoint: str,
    model: str,
    inc_angle: Optional[float],
    band_1: Sequence[float],
    band_2: Sequence[float],
    extra: Any = None,
) -> str:
    """Build SHA-256 cache key from (endpoint, model, round(inc_angle, 4), band_1 bytes, band_2 bytes)."""
    hasher = hashlib.sha256()
    angle_token = "none" if inc_angle is None else f"{round(float(inc_angle), 4):.4f}"
    hasher.update(endpoint.encode("utf-8"))
    hasher.update(b"\x00")
    hasher.update(str(model or "").encode("utf-8"))
    hasher.update(b"\x00")
    hasher.update(angle_token.encode("utf-8"))
    hasher.update(b"\x00")
    if extra is not None:
        hasher.update(json.dumps(extra, sort_keys=True, separators=(",", ":")).encode("utf-8"))
        hasher.update(b"\x00")
    hasher.update(np.asarray(band_1, dtype=np.float64).tobytes())
    hasher.update(b"\x00")
    hasher.update(np.asarray(band_2, dtype=np.float64).tobytes())
    return hasher.hexdigest()


class BoundedInferenceCache:
    """Thread-safe bounded OrderedDict LRU cache for compact JSON-serializable inference dicts."""

    def __init__(self, maxsize: int = DEFAULT_INFERENCE_CACHE_MAXSIZE) -> None:
        self._maxsize = max(1, int(maxsize))
        self._store: OrderedDict[str, Dict[str, Any]] = OrderedDict()
        self._lock = threading.Lock()
        self._hits = 0
        self._misses = 0

    def get(self, key: str) -> Optional[Dict[str, Any]]:
        if not is_inference_cache_enabled():
            return None
        with self._lock:
            val = self._store.get(key)
            if val is None:
                self._misses += 1
                return None
            self._store.move_to_end(key)
            self._hits += 1
            return copy.deepcopy(val)

    def set(self, key: str, value: Dict[str, Any]) -> None:
        if not is_inference_cache_enabled():
            return
        cloned = copy.deepcopy(value)
        with self._lock:
            if key in self._store:
                self._store.move_to_end(key)
            self._store[key] = cloned
            while len(self._store) > self._maxsize:
                self._store.popitem(last=False)

    def clear(self) -> None:
        with self._lock:
            self._store.clear()
            self._hits = 0
            self._misses = 0

    def stats(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "enabled": is_inference_cache_enabled(),
                "size": len(self._store),
                "maxsize": self._maxsize,
                "hits": self._hits,
                "misses": self._misses,
            }


_INFERENCE_CACHE = BoundedInferenceCache(maxsize=DEFAULT_INFERENCE_CACHE_MAXSIZE)


def get_cached_inference(key: str) -> Optional[Dict[str, Any]]:
    """Retrieve a defensive copy of a cached inference result dict, or None."""
    return _INFERENCE_CACHE.get(key)


def set_cached_inference(key: str, value: Dict[str, Any]) -> None:
    """Insert or update a compact inference result dict in the bounded LRU cache."""
    _INFERENCE_CACHE.set(key, value)


def clear_inference_cache() -> None:
    """Clear cached inference entries and counters."""
    _INFERENCE_CACHE.clear()


def get_inference_cache_stats() -> Dict[str, Any]:
    """Return current cache utilization and hit/miss counters."""
    return _INFERENCE_CACHE.stats()
