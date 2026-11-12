"""Disk cache keyed by sha256 of the call's input JSON.

Every model generation, NLI call and judge call goes through here, so re-running
anything never repeats a call that already succeeded. Errors are never cached.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
from pathlib import Path

from .config import resolve_path


def make_key(namespace: str, payload: dict) -> str:
    blob = json.dumps(payload, sort_keys=True, ensure_ascii=False)
    return f"{namespace}:{hashlib.sha256(blob.encode('utf-8')).hexdigest()}"


class DiskCache:
    def __init__(self, path: str | Path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(path), check_same_thread=False, timeout=30)
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("CREATE TABLE IF NOT EXISTS cache (key TEXT PRIMARY KEY, value TEXT NOT NULL)")
        self._conn.commit()
        self._lock = threading.Lock()
        self.hits = 0
        self.misses = 0

    def get(self, namespace: str, payload: dict):
        key = make_key(namespace, payload)
        with self._lock:
            row = self._conn.execute("SELECT value FROM cache WHERE key = ?", (key,)).fetchone()
        if row is None:
            self.misses += 1
            return None
        self.hits += 1
        return json.loads(row[0])

    def set(self, namespace: str, payload: dict, value) -> None:
        key = make_key(namespace, payload)
        with self._lock:
            self._conn.execute(
                "INSERT OR REPLACE INTO cache (key, value) VALUES (?, ?)",
                (key, json.dumps(value, ensure_ascii=False)),
            )
            self._conn.commit()


_CACHES: dict[str, DiskCache] = {}


def get_cache(cfg: dict) -> DiskCache:
    path = str(resolve_path(cfg["paths"]["cache"]))
    if path not in _CACHES:
        _CACHES[path] = DiskCache(path)
    return _CACHES[path]
