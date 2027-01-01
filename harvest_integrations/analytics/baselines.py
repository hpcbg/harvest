"""What is usual on this farm: figures of earlier, comparable farm days.

EXPERIMENTAL.  A statistical rule (``Rule.method = "statistical"``) compares
what happens now with what happened before under the same conditions.  This
module finds the "before": it reads completed farm days from the history and
takes, per kind of figure, the episodes they hold -- one charge, one trip to a
task, one device's delay over a day.

What is compared with what
    Only farm days of the same farm, profile, engine and source, at the same
    speed of the farm clock, and never the day that is being judged.

What is left out, and said so
    * days that did not end, or whose raw readings have been expired;
    * days observed for less than 90 % of their time, or without a summary that
      says how much was observed;
    * days with an alert that casts doubt on their readings (silence, frozen
      values, an interrupted broker ...);
    * days with a fault of the very kind that is judged (a charger that
      delivered nothing is no example of a usual charge).

When there is a baseline
    At least 20 episodes from at least 5 farm days.  With less, nothing is
    judged, and the reason is given with the numbers that are missing.

How far is far
    The median and the median absolute deviation (MAD): neither moves when a
    few episodes are odd.  The spread is 1.4826 x MAD -- what a standard
    deviation would be for bell-shaped figures -- and never less than an
    engineering tolerance, because figures that were all equal have a MAD of
    zero and would make every later difference "infinitely" unusual.

Nothing here is fitted, tuned on outcomes or validated against faults that
really happened: it describes what was usual, and how many days that rests on.

Standard library only; reads the history, writes nothing.
"""
from __future__ import annotations

import json
import sqlite3
import statistics
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from .store import labels_of

MIN_RUNS, MIN_EPISODES = 5, 20
MIN_COVERAGE_PCT = 90.0
#: The newest comparable days looked at.
MAX_RUNS = 20
MAD_TO_SIGMA = 1.4826
#: A baseline is kept this long before the history is read again.
REFRESH_S = 600.0
#: Power below this is meter noise, not delivery.
FLOOR_KW = 0.05
#: A charge shorter than this (farm minutes) is mostly its ramp.
MIN_CHARGE_MIN = 5.0
#: A trip shorter than this is an arrival, not a drive.
MIN_TRIP_M = 20.0
#: Fewer readings than this say nothing about a device's usual delay.
MIN_DELAY_SAMPLES = 30


@dataclass(frozen=True)
class Kind:
    name: str
    unit: str
    label: str
    #: The spread is never taken smaller than this, nor than this share of the median.
    tolerance: float
    tolerance_share: float
    #: An alert of one of these rules in a farm day leaves that day out.
    faults: Tuple[str, ...] = ()


KINDS: Dict[str, Kind] = {kind.name: kind for kind in (
    Kind("charger_power", "kW", "delivered power of a charge", 0.2, 0.05,
         ("charging.no_delivery",)),
    Kind("travel_pace", "farm min per 100 m", "time per distance on the way to a task",
         0.05, 0.10, ("tractor.stalled",)),
    Kind("reading_delay", "ms", "delay of a device's readings", 250.0, 0.20),
)}


@dataclass(frozen=True)
class Baseline:
    kind: str
    key: str
    usable: bool
    #: Why there is none, in words for a person.
    reason: Optional[str] = None
    median: Optional[float] = None
    mad: Optional[float] = None
    spread: Optional[float] = None
    episodes: int = 0
    runs: int = 0
    first_ms: Optional[int] = None
    last_ms: Optional[int] = None
    #: reason -> number of farm days left out.
    excluded: Dict[str, int] = field(default_factory=dict)

    def deviation(self, value: float) -> Optional[float]:
        """How many spreads ``value`` lies above (+) or below (-) the median."""
        if not self.usable or not self.spread:
            return None
        return (value - self.median) / self.spread

    def band(self, spreads: float) -> Optional[Tuple[float, float]]:
        if not self.usable:
            return None
        return (self.median - spreads * self.spread, self.median + spreads * self.spread)

    def describe(self, spreads: float) -> Dict[str, Any]:
        """Everything an alert must show: the range, how many episodes of how
        many days it rests on, from when to when, and what was left out."""
        kind, band = KINDS[self.kind], self.band(spreads)
        return {
            "kind": self.kind, "of": kind.label, "key": self.key, "unit": kind.unit,
            "usable": self.usable, "reason": self.reason,
            "median": _rounded(self.median), "mad": _rounded(self.mad),
            "spread": _rounded(self.spread),
            "expected_range": None if band is None else [_rounded(band[0]), _rounded(band[1])],
            "episodes": self.episodes, "farm_days": self.runs,
            "period": {"from_ms": self.first_ms, "to_ms": self.last_ms},
            "left_out": dict(self.excluded),
            "needs": {"episodes": MIN_EPISODES, "farm_days": MIN_RUNS,
                      "coverage_pct": MIN_COVERAGE_PCT},
            "method": "median and median absolute deviation; spread = max(1.4826 x MAD, "
                      f"{kind.tolerance:g} {kind.unit}, {100 * kind.tolerance_share:g} % of "
                      "the median)",
            "experimental": True}


def _rounded(value: Optional[float]) -> Optional[float]:
    return None if value is None else round(float(value), 4)


def robust(values: Sequence[float], kind: Kind) -> Tuple[float, float, float]:
    """(median, MAD, spread) of the episodes."""
    median = statistics.median(values)
    mad = statistics.median(abs(v - median) for v in values)
    return median, mad, max(MAD_TO_SIGMA * mad, kind.tolerance, kind.tolerance_share * abs(median))


# --------------------------------------------------------------------------- #
#  Episodes of one completed farm day
# --------------------------------------------------------------------------- #
def _series(db: sqlite3.Connection, run_pk: int, metric: str, asset: Optional[str] = None
            ) -> Dict[str, int]:
    rows = db.execute(
        "SELECT asset_id, series_id FROM series WHERE run_pk = ? AND metric = ? "
        "AND (? IS NULL OR asset_id = ?)", (run_pk, metric, asset, asset)).fetchall()
    return {str(r[0]): int(r[1]) for r in rows}


def _samples(db: sqlite3.Connection, series_id: Optional[int]) -> List[Tuple[int, float, float]]:
    if series_id is None:
        return []
    return [(int(r[0]), r[1], float(r[2])) for r in db.execute(
        "SELECT ms, farm, value FROM samples WHERE series_id = ? ORDER BY ms", (series_id,))]


def _at(rows: Sequence[Tuple[int, Any, float]], ms: int) -> Optional[float]:
    """The newest value at or before ``ms`` (rows are in time order)."""
    low, high = 0, len(rows)
    while low < high:
        middle = (low + high) // 2
        if rows[middle][0] <= ms:
            low = middle + 1
        else:
            high = middle
    return rows[low - 1][2] if low else None


def charges(power: Sequence[Tuple[int, Any, float]], period_ms: float
            ) -> List[Tuple[int, int, float, float]]:
    """The charges in one charger's power readings: (first ms, last ms, farm
    minutes, mean kW).  The first and the last reading of a charge are its ramp
    and are left out of the mean; a silence ends a charge."""
    out: List[Tuple[int, int, float, float]] = []
    run: List[Tuple[int, Any, float]] = []

    def close() -> None:
        if len(run) >= 5 and run[0][1] is not None and run[-1][1] is not None:
            lasted = run[-1][1] - run[0][1]
            inner = [row[2] for row in run[1:-1]]
            if lasted >= MIN_CHARGE_MIN:
                out.append((run[0][0], run[-1][0], lasted, sum(inner) / len(inner)))
        run.clear()

    for row in power:
        if run and row[0] - run[-1][0] > 5.0 * period_ms:
            close()
        if row[2] > FLOOR_KW:
            run.append(row)
        else:
            close()
    close()
    return out


def _charger_power(db: sqlite3.Connection, run: Dict[str, Any], key: str) -> List[float]:
    """Mean power of every charge at one charger and one level, where the supply
    held nothing back."""
    charger, _, level = key.partition("|")
    pk, period = run["run_pk"], 1000.0 * float(run.get("mirror_period_s") or 2.0)
    power = _samples(db, _series(db, pk, "charger.power_kw", charger).get(charger))
    levels = _samples(db, _series(db, pk, "charger.level", charger).get(charger))
    held = _samples(db, _series(db, pk, "grid.unmet_charging_kw", "grid").get("grid"))
    names = labels_of(db, {int(row[2]) for row in levels})
    out = []
    for first, last, _lasted, mean in charges(power, period):
        set_to = _at(levels, first)
        if set_to is None or names.get(int(set_to), "").lower() != level:
            continue
        if not held or any(row[2] > FLOOR_KW for row in held if first <= row[0] <= last):
            continue                    # held back by the supply, or nobody can say
        out.append(mean)
    return out


def trips(task: Sequence[Tuple[int, Any, float]], at_task: Dict[int, float],
          driven: Dict[int, float], none_label: Optional[int]
          ) -> List[Tuple[int, float, float]]:
    """The trips to a task in one tractor's motion reports: (ms of arrival, farm
    minutes, metres).  A trip begins with the first report that names the task
    away from its work area, and ends with the first one at it."""
    out: List[Tuple[int, float, float]] = []
    began: Optional[Tuple[float, float, float]] = None      # (task label, farm, metres)
    for ms, farm, label in task:
        metres, there = driven.get(ms), at_task.get(ms)
        if farm is None or metres is None or there is None or label == none_label:
            began = None
            continue
        if began is not None and began[0] != label:
            began = None
        if there:
            if began is not None and metres - began[2] >= MIN_TRIP_M and farm > began[1]:
                out.append((ms, farm - began[1], metres - began[2]))
            began = None
        elif began is None:
            began = (label, farm, metres)
    return out


def _travel_pace(db: sqlite3.Connection, run: Dict[str, Any], key: str) -> List[float]:
    """Farm minutes per 100 m of every trip to a task, all tractors together."""
    pk = run["run_pk"]
    none = db.execute("SELECT label_id FROM labels WHERE text = 'none'").fetchone()
    out = []
    for tractor, series in sorted(_series(db, pk, "motion.task").items()):
        at_task = {row[0]: row[2] for row in _samples(
            db, _series(db, pk, "motion.at_task", tractor).get(tractor))}
        driven = {row[0]: row[2] for row in _samples(
            db, _series(db, pk, "motion.distance_m", tractor).get(tractor))}
        for _ms, minutes, metres in trips(_samples(db, series), at_task, driven,
                                          int(none[0]) if none else None):
            out.append(100.0 * minutes / metres)
    return out


#: group -> the reading that stands for it (rules.TelemetryStale.GROUPS).
DELAY_METRICS = {"devices": ("grid.draw_kw", "tractor.soc_pct", "charger.power_kw"),
                 "engine": ("motion.distance_m",)}


def _reading_delay(db: sqlite3.Connection, run: Dict[str, Any], key: str) -> List[float]:
    """The median delay of each device of a group over the day, in ms.  Readings
    that were caught up after an outage are no example of the usual way."""
    out = []
    for metric in DELAY_METRICS.get(key, ()):
        for _asset, series in sorted(_series(db, run["run_pk"], metric).items()):
            delays = [int(r[0]) for r in db.execute(
                "SELECT delay_ms FROM samples WHERE series_id = ? AND delay_ms IS NOT NULL "
                "AND quality = 0", (series,))]
            if len(delays) >= MIN_DELAY_SAMPLES:
                out.append(float(statistics.median(delays)))
    return out


EXTRACT: Dict[str, Callable[[sqlite3.Connection, Dict[str, Any], str], List[float]]] = {
    "charger_power": _charger_power, "travel_pace": _travel_pace,
    "reading_delay": _reading_delay}


# --------------------------------------------------------------------------- #
#  The baselines
# --------------------------------------------------------------------------- #
class Baselines:
    """Reads baselines from the history and keeps them for a while."""

    def __init__(self, db: sqlite3.Connection,
                 doubt: Callable[[str, str], bool] = lambda rule, category: False,
                 now: Callable[[], float] = time.time):
        self.db, self._doubt, self._now = db, doubt, now
        self._kept: Dict[Tuple[str, str, str], Tuple[float, Baseline]] = {}

    def of(self, kind: str, run: Dict[str, Any], key: str) -> Baseline:
        """The baseline of one kind of figure for the farm day ``run``."""
        name = (kind, key, str(run.get("run_id")))
        kept = self._kept.get(name)
        if kept is not None and 0.0 <= self._now() - kept[0] < REFRESH_S:
            return kept[1]
        made = self._build(KINDS[kind], run, key)
        if len(self._kept) > 500:
            self._kept.clear()
        self._kept[name] = (self._now(), made)
        return made

    def comparable(self, run: Dict[str, Any], kind: Kind
                   ) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
        """Completed farm days that may be compared with ``run``, newest first,
        and how many were left out for which reason."""
        rows = [dict(r) for r in self.db.execute(
            "SELECT * FROM runs WHERE state = 'closed' AND run_id != ? AND farm_id IS ? "
            "AND profile IS ? AND engine IS ? AND source_kind = ? AND time_base = ? "
            "ORDER BY started_ms DESC LIMIT ?",
            (run.get("run_id"), run.get("farm_id"), run.get("profile"), run.get("engine"),
             run.get("source_kind"), run.get("time_base"), 3 * MAX_RUNS))]
        speed = _config(run).get("farm_minutes_per_s")
        kept: List[Dict[str, Any]] = []
        left: Dict[str, int] = {}
        for row in rows:
            why = self._left_out(row, kind, speed)
            if why is not None:
                left[why] = left.get(why, 0) + 1
            elif len(kept) < MAX_RUNS:
                kept.append(row)
        return kept, left

    def _left_out(self, row: Dict[str, Any], kind: Kind, speed: Any) -> Optional[str]:
        if row.get("raw_expired_ms") is not None:
            return "readings_expired"
        if _config(row).get("farm_minutes_per_s") != speed:
            return "other_clock_speed"
        summary = self.db.execute(
            "SELECT body FROM summaries WHERE run_pk = ?", (row["run_pk"],)).fetchone()
        try:
            covered = json.loads(summary[0])["coverage"]["pct"] if summary else None
        except (KeyError, TypeError, ValueError):
            covered = None
        if covered is None:
            return "coverage_unknown"
        if covered < MIN_COVERAGE_PCT:
            return "coverage_below_90_pct"
        start, end = row.get("started_ms") or 0, row.get("ended_ms") or row.get("last_ms") or 0
        # A service's alert belongs to no farm day: it counts where it overlaps.
        alerts = self.db.execute(
            "SELECT rule, category FROM alerts WHERE run_id = ? OR (run_id IS NULL "
            "AND first_ms <= ? AND COALESCE(resolved_ms, ?) >= ?)",
            (row["run_id"], end, end, start)).fetchall()
        if any(a[0] in kind.faults for a in alerts):
            return "fault_of_this_kind"
        if any(self._doubt(str(a[0]), str(a[1])) for a in alerts):
            return "doubtful_readings"
        return None

    def _build(self, kind: Kind, run: Dict[str, Any], key: str) -> Baseline:
        runs, left = self.comparable(run, kind)
        values: List[float] = []
        used: List[Dict[str, Any]] = []
        for row in runs:
            got = EXTRACT[kind.name](self.db, row, key)
            if got:
                values.extend(got)
                used.append(row)
        stamps = [r["started_ms"] for r in used if r.get("started_ms")]
        facts = dict(episodes=len(values), runs=len(used), excluded=left,
                     first_ms=min(stamps) if stamps else None,
                     last_ms=max(stamps) if stamps else None)
        if len(used) < MIN_RUNS or len(values) < MIN_EPISODES:
            return Baseline(kind.name, key, False, (
                f"A baseline needs {MIN_EPISODES} comparable episodes from {MIN_RUNS} completed "
                f"farm days; there are {len(values)} from {len(used)}."), **facts)
        median, mad, spread = robust(values, kind)
        return Baseline(kind.name, key, True, None, median, mad, spread, **facts)


def _config(run: Dict[str, Any]) -> Dict[str, Any]:
    given = run.get("config")
    if isinstance(given, dict):
        return given
    try:
        return json.loads(given) if given else {}
    except ValueError:
        return {}


__all__ = ["Baseline", "Baselines", "DELAY_METRICS", "FLOOR_KW", "KINDS", "Kind",
           "MIN_CHARGE_MIN", "MIN_COVERAGE_PCT", "MIN_EPISODES", "MIN_RUNS", "MIN_TRIP_M",
           "charges", "robust", "trips"]
