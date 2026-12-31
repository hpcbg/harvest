"""``/api/analytics/*`` -- GET only, read only, same origin.

``server.py`` hands every request below that prefix to :func:`answer` and sends
what it returns.  Nothing here can start an engine, enable ROS or issue a
command: the module's only input is the history file, opened read-only.

=============  ===============================================================
``runs``       stored runs, newest first (``limit``, ``cursor``, ``source``,
               ``profile``, ``engine``, ``state``)
``summary``    one run's KPIs (``run_id``; without it the live or newest run)
``series``     time series (``run_id``, ``metric``, ``asset_id``, ``start``,
               ``end``, ``clock``, ``max_points``)
``events``     task and run transitions (``run_id``, ``kind``, ``subject``,
               ``asset_id``, ``limit``, ``cursor``)
``alerts``     rule findings (``run_id``, ``destination``: analytics,
               communication, data_quality; ``state``, ``severity``,
               ``category``, ``asset_id``, ``tractor``, ``alert_id``,
               ``order``, ``limit``, ``cursor``)
``compare``    two runs side by side (``run_id``, ``with``)
``catalog``    metrics (units, meaning, FIWARE origin) and rules
``health``     collector, broker, gaps, storage, retention
``export``     ``what``: samples, events, alerts, summary; ``format``: csv, json
=============  ===============================================================
"""
from __future__ import annotations

import sqlite3
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Callable, Dict, IO, Optional, Tuple

from . import catalog, queries, rules
from .queries import SCHEMA, BadQuery, History, NotFound
from .store import NewerSchema, NotHistory, OlderSchema, path_from_env

PREFIX = "/api/analytics/"

#: Several pages looking at the same live run cost one computation.
_CACHE_S = 1.0

_PARAMETERS = {
    "runs": ("limit", "cursor", "source", "profile", "engine", "state"),
    "summary": ("run_id",),
    "series": ("run_id", "metric", "asset_id", "start", "end", "clock", "max_points"),
    "events": ("run_id", "kind", "subject", "asset_id", "limit", "cursor"),
    "alerts": ("run_id", "destination", "state", "severity", "category", "asset_id", "tractor",
               "alert_id", "order", "limit", "cursor"),
    "compare": ("run_id", "with"),
    "catalog": (), "health": (),
    "export": ("run_id", "what", "format", "metric", "asset_id", "start", "end", "clock"),
}

#: Why there is nothing to show, in words for the page.
REASONS = {
    "not_configured": "This launch has no history service. ./run_harvest_dashboard.sh starts one.",
    "no_history": "Nothing has been recorded yet. The history service records it; the normal "
                  "launch (./run_harvest_dashboard.sh) starts one, the core and devices modes do "
                  "not.",
    "newer_schema": "The history was written by a newer version of HARVEST.",
    "older_schema": "The history is being upgraded. If this stays, its service still runs the "
                    "previous version: start HARVEST again.",
    "busy": "The history is busy. Try again in a moment.",
    "too_large": "That is more data than one request may read. Narrow the time range or the "
                 "selection.",
    "unreadable": "The history file cannot be read.",
}


class Download:
    """A finished export: complete before the first byte is sent."""

    def __init__(self, filename: str, media_type: str, body: IO[bytes], size: int):
        self.filename, self.media_type, self.body, self.size = filename, media_type, body, size


class _Cache:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._items: Dict[Any, Tuple[float, Any]] = {}

    def get(self, key: Any, make: Callable[[], Any]) -> Any:
        now = time.monotonic()
        with self._lock:
            hit = self._items.get(key)
            if hit and now - hit[0] < _CACHE_S:
                return hit[1]
        value = make()
        with self._lock:
            if len(self._items) > 64:
                self._items.clear()
            self._items[key] = (now, value)
        return value


_cache = _Cache()


def failure(status: int, reason: str, detail: Optional[str] = None) -> Tuple[int, Dict[str, Any]]:
    return status, {"schema": SCHEMA, "available": False, "reason": reason,
                    "error": detail or REASONS.get(reason, reason)}


def answer(path: str, query: Dict[str, str], db_path: Optional[Path] = None
           ) -> Tuple[int, Any]:
    """``(HTTP status, JSON document or Download)``."""
    name = path[len(PREFIX):].strip("/")
    allowed = _PARAMETERS.get(name)
    if allowed is None:
        return failure(404, "not_found", "No such analytics resource.")
    unknown = [key for key in query if key not in allowed]
    if unknown:
        return failure(400, "bad_query", f"unknown parameter: {unknown[0][:40]}")
    if name == "catalog":
        return 200, {"schema": SCHEMA, "available": True,
                     "metrics": [m.describe() for m in catalog.METRICS],
                     "rules": [r.describe() for r in rules.RULES]}
    source = db_path or path_from_env()
    if source is None:
        return failure(503, "not_configured")
    try:
        if name in ("summary", "health", "runs", "compare"):
            key = (str(source), name, tuple(sorted(query.items())))
            return 200, _cache.get(key, lambda: _read(source, name, query))
        return 200, _read(source, name, query)
    except BadQuery as exc:
        return failure(400, "bad_query", str(exc))
    except NotFound:
        return failure(404, "no_such_run", "That run is not in the history.")
    except (FileNotFoundError, NotHistory):
        return failure(503, "no_history")
    except NewerSchema:
        return failure(503, "newer_schema")
    except OlderSchema:
        return failure(503, "older_schema")
    except sqlite3.OperationalError as exc:
        text = str(exc)
        return failure(413, "too_large") if "interrupted" in text else \
            failure(503, "busy" if "locked" in text or "busy" in text else "unreadable")
    except sqlite3.Error:
        return failure(503, "unreadable")


def _read(source: Path, name: str, query: Dict[str, str]) -> Any:
    with History(source) as history:
        if name == "export":
            return _download(*history.export(
                query.get("run_id"), what=query.get("what"), fmt=query.get("format"),
                **{k: query.get(k) for k in ("metric", "asset_id", "start", "end", "clock")}))
        if name == "compare":
            document = history.compare(query.get("run_id"), query.get("with"))
        elif name == "health":
            document = history.health()
        elif name == "runs":
            document = history.runs(**query)
        else:
            rest = {k: v for k, v in query.items() if k != "run_id"}
            document = getattr(history, name)(query.get("run_id"), **rest)
    return {"schema": SCHEMA, "available": True, **document}


def _download(filename: str, media_type: str, chunks: Any) -> Download:
    body = tempfile.SpooledTemporaryFile(max_size=8 * 1024 * 1024)
    try:
        for chunk in chunks:
            body.write(chunk.encode("utf-8"))
        size = body.tell()
        body.seek(0)
    except BaseException:
        body.close()
        raise
    return Download(filename, media_type, body, size)


__all__ = ["Download", "PREFIX", "REASONS", "answer", "failure", "queries"]
