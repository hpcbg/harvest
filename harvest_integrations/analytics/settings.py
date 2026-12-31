"""The ``analytics:`` section of config.yaml, with defaults and overrides.

Precedence: environment, then config.local.yaml, then config.yaml, then the
defaults here.  A value that makes no sense is ignored with a message, never a
reason for the collector not to start.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Optional

_REPO = Path(__file__).resolve().parents[2]


@dataclass
class Settings:
    #: How long every single sample is kept, and the 15-minute summaries after it.
    raw_days: float = 14.0
    rollup_days: float = 365.0
    #: Above this the oldest runs give up their samples early (0 = no limit).
    max_size_mb: float = 2048.0
    #: How often the broker's state is read back to catch missed notifications.
    reconcile_s: float = 30.0
    #: rule id -> its overrides (enabled, severity, limits); see rules.py
    rules: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    problems: list = field(default_factory=list)

    @property
    def max_bytes(self) -> int:
        return int(self.max_size_mb * 1024 * 1024)

    def describe(self) -> Dict[str, Any]:
        return {"raw_days": self.raw_days, "rollup_days": self.rollup_days,
                "max_size_mb": self.max_size_mb, "reconcile_s": self.reconcile_s}


_LIMITS = {"raw_days": (0.01, 3650.0), "rollup_days": (0.01, 36500.0),
           "max_size_mb": (0.0, 1e7), "reconcile_s": (2.0, 3600.0)}
_ENV = {"raw_days": "HARVEST_HISTORY_RAW_DAYS", "rollup_days": "HARVEST_HISTORY_ROLLUP_DAYS",
        "max_size_mb": "HARVEST_HISTORY_MAX_MB", "reconcile_s": "HARVEST_HISTORY_RECONCILE_S"}


def section(repo: Path = _REPO) -> Dict[str, Any]:
    """``analytics:`` of config.yaml with config.local.yaml's merged over it."""
    import yaml                                                # noqa: PLC0415
    merged: Dict[str, Any] = {}
    for name in ("config.yaml", "config.local.yaml"):
        path = repo / name
        if path.exists():
            document = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
            _merge(merged, (document or {}).get("analytics") or {})
    return merged


def _merge(base: Dict[str, Any], over: Dict[str, Any]) -> None:
    for key, value in over.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            _merge(base[key], value)
        else:
            base[key] = value


def load(raw: Optional[Dict[str, Any]] = None) -> Settings:
    if raw is None:
        try:
            raw = section()
        except Exception as exc:                               # noqa: BLE001
            raw = {}
            out = Settings(problems=[f"config.yaml could not be read: {type(exc).__name__}"])
        else:
            out = Settings()
    else:
        out = Settings()
    retention = raw.get("retention") if isinstance(raw.get("retention"), dict) else {}
    given = {**{k: retention.get(k) for k in ("raw_days", "rollup_days", "max_size_mb")},
             "reconcile_s": raw.get("reconcile_s")}
    for key, variable in _ENV.items():
        if os.environ.get(variable, "").strip():
            given[key] = os.environ[variable]
    for key, value in given.items():
        if value is None:
            continue
        low, high = _LIMITS[key]
        try:
            number = float(value)
        except (TypeError, ValueError):
            number = float("nan")
        if low <= number <= high:
            setattr(out, key, number)
        else:
            out.problems.append(f"analytics.{key}: {value!r} ignored (allowed {low:g} to {high:g})")
    if out.rollup_days < out.raw_days:
        out.rollup_days = out.raw_days
    rules = raw.get("rules")
    if isinstance(rules, dict):
        out.rules = {str(k): v for k, v in rules.items() if isinstance(v, dict)}
    return out


__all__ = ["Settings", "load", "section"]
