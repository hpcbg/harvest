"""One run in numbers: every KPI with its unit, its formula's name and the share
of the run it was observed over.

Three steps, so that a run of any length costs the same to look at:

* :func:`measure` turns one stretch of samples into sums, extremes and end
  points -- quantities that can be ADDED to those of the next stretch.  Every
  interval belongs to the stretch its first sample lies in, so nothing is
  counted twice and nothing falls between two stretches;
* :func:`merge` adds stretches up;
* :func:`present` turns the total into figures, each with its coverage.

The collector stores the finished stretches of a long run and, when the run
closes, its whole summary, which then outlives the samples.  The read API
measures only the stretch that is still growing.
"""
from __future__ import annotations

import bisect
import json
import sqlite3
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from . import catalog, kpis, rules
from .energy import Flows, Model, model_of
from .kpis import COVERAGE_GOOD, COVERAGE_MINIMUM, Sample, Timeline
from .store import labels_of, load_samples

#: 2: charger time reported while the tractor was elsewhere.
#: 3: what a closed run left undone; recordings of plain ROS 2 values.
#: 4: a stop shorter than half a farm hour is not named as the reason for work left undone;
#:    gaps of single assets.
#: 6: batteries that react to driving and work: what a level that stands still means, and
#:    what each tractor received from the chargers.
#: 7: events of which only the outline arrived are counted and named.
SUMMARY_VERSION = 7

#: Length of a stretch.  A simulated farm day (24 minutes) is one of them; a
#: real day is 24.
SEGMENT_MS = 3_600_000

#: Power below this is meter noise, not delivery (register resolution 0.1 kW).
POWER_FLOOR_KW = 0.05
#: Import above the cap by less than this is rounding (same resolution).
CAP_TOLERANCE_KW = 0.1
#: Slower than this is standing still.
MOVING_MPS = 0.05

#: What a tractor was doing, from the engine's reports and its charger's.
ACTIVITIES = ("working", "travelling", "charging", "waiting", "blocked", "idle")

#: The engines' words for a tractor that stands in a charger's bay.
AT_CHARGER = ("docked", "charging")

_MAX_GAPS = 200


class RunData:
    """The samples and events of one run, or of one stretch of it."""

    def __init__(self, db: sqlite3.Connection, run: Dict[str, Any],
                 start_ms: Optional[int] = None, end_ms: Optional[int] = None):
        self.db, self.run, self.from_ms, self.to_ms = db, run, start_ms, end_ms
        self.config: Dict[str, Any] = {}
        if run.get("config"):
            try:
                self.config = json.loads(run["config"])
            except ValueError:
                pass
        self.series: Dict[Tuple[str, str], int] = {
            (row["metric"], row["asset_id"]): row["series_id"] for row in db.execute(
                "SELECT series_id, metric, asset_id FROM series WHERE run_pk = ?",
                (run["run_pk"],))}
        self._samples: Dict[Tuple[str, str], List[Sample]] = {}
        self._labels: Dict[int, str] = {}
        self.held: List[Dict[str, Any]] = [dict(r) for r in db.execute(
            "SELECT * FROM gaps WHERE run_id = ? AND reason = 'held' ORDER BY start_ms",
            (run["run_id"],))]

    def events(self) -> List[Dict[str, Any]]:
        return [{**dict(r), "data": json.loads(r["data"]) if r["data"] else {}}
                for r in self.db.execute("SELECT * FROM events WHERE run_id = ? ORDER BY ms, seq",
                                         (self.run["run_id"],))]

    # -- access -------------------------------------------------------------------
    def assets(self, metric: str) -> List[str]:
        return sorted(asset for name, asset in self.series if name == metric)

    def samples(self, metric: str, asset: str) -> List[Sample]:
        """The stretch's samples, and the first one after it: the interval that
        crosses the boundary belongs to this side."""
        key = (metric, asset)
        if key not in self._samples:
            series, rows = self.series.get(key), []
            if series:
                if self.to_ms is None:
                    rows = load_samples(self.db, series, self.from_ms)
                else:
                    rows = load_samples(self.db, series, self.from_ms, self.to_ms - 1)
                    rows += load_samples(self.db, series, self.to_ms, limit=1)
            self._samples[key] = rows
        return self._samples[key]

    def own(self, metric: str, asset: str) -> List[Sample]:
        """The stretch's samples alone (for counting and for end points)."""
        rows = self.samples(metric, asset)
        if rows and self.to_ms is not None and rows[-1][0] >= self.to_ms:
            return rows[:-1]
        return rows

    def label(self, value: float) -> str:
        number = int(value)
        if number not in self._labels:
            self._labels.update(labels_of(self.db, [number]))
        return self._labels.get(number, "?")

    # -- time ---------------------------------------------------------------------
    @property
    def farm_clock(self) -> bool:
        return self.run["time_base"] == "farm"

    def timeline(self, samples: Sequence[Sample] = ()) -> Timeline:
        rate = self.config.get("farm_minutes_per_s")
        return Timeline(
            farm_clock=self.farm_clock,
            max_gap_ms=kpis.gap_limit_ms(self.run["time_base"], self.run.get("mirror_period_s"),
                                         samples),
            held=[(g["start_ms"], g["end_ms"] or 2 ** 62) for g in self.held],
            rate=float(rate) if rate else None)


# --------------------------------------------------------------------------- #
#  How long the run lasted
# --------------------------------------------------------------------------- #
def run_bounds(run: Dict[str, Any]) -> Tuple[Optional[int], Optional[int]]:
    """First and last moment the run is known to have covered."""
    if run["time_base"] == "recorded":
        # A recording is as long as its data; when it was replayed is no matter.
        return run.get("first_ms"), run.get("last_ms")
    start = run.get("started_ms") or run.get("first_ms")
    if run["state"] == "closed" and run.get("ended_ms"):
        return start, run["ended_ms"]
    return start, run.get("last_ms")


def held_ms(run: Dict[str, Any], held: Iterable[Dict[str, Any]]) -> int:
    end = run_bounds(run)[1] or 0
    return sum(max(0, min(g["end_ms"] or end, end) - g["start_ms"]) for g in held)


# --------------------------------------------------------------------------- #
#  Step 1: one stretch, as things that can be added
# --------------------------------------------------------------------------- #
def measure(data: RunData) -> Dict[str, Any]:
    out: Dict[str, Any] = {"version": SUMMARY_VERSION, "from_ms": data.from_ms,
                           "to_ms": data.to_ms, "tractors": {}, "chargers": {}, "loads": {}}
    metric, asset = _reference(data)
    out["reference"] = _measure_reference(data, metric, asset)
    if data.farm_clock:
        if data.assets("grid.draw_kw"):
            out["grid"] = _measure_grid(data)
        names = set(data.assets("tractor.soc_pct")) | set(data.assets("motion.distance_m"))
        for name in sorted(names):
            out["tractors"][name] = _measure_tractor(data, name)
        for name in data.assets("charger.power_kw"):
            out["chargers"][name] = _measure_charger(data, name)
        for name in data.assets("load.power_kw"):
            power = data.samples("load.power_kw", name)
            used = kpis.integrate(power, data.timeline(power))
            out["loads"][name] = {"kwh": used.value_hours, "covered_ms": used.covered_ms}
    elif data.run["source_kind"] == "ros":
        out["values"] = {f"{metric} {asset}": _level(data.own(metric, asset))
                         for metric, asset in sorted(data.series)
                         if catalog.BY_NAME[metric].kind in ("gauge", "step", "counter")}
    else:
        for name in sorted({a for m, a in data.series if m.startswith("telemetry.")}):
            out["tractors"][name] = _measure_recorded(data, name)
    return out


def _reference(data: RunData) -> Tuple[Optional[str], Optional[str]]:
    """The series coverage is judged by: the meter's, which is read in every
    mirror cycle; for a recording, a signal that is always there."""
    if data.farm_clock:
        names = data.assets("grid.draw_kw")
        return ("grid.draw_kw", names[0]) if names else (None, None)
    for metric in ("telemetry.battery_current_a", "telemetry.battery_power_kw",
                   "telemetry.battery_voltage_v", "telemetry.soc_pct"):
        names = data.assets(metric)
        if names:
            return metric, names[0]
    # Plain values from ROS 2: the first there is, the meter's if possible.
    names = sorted(data.series, key=lambda key: (key[0] != "grid.draw_kw", key))
    return names[0] if names and data.run["source_kind"] == "ros" else (None, None)


def _measure_reference(data: RunData, metric: Optional[str], asset: Optional[str]
                       ) -> Dict[str, Any]:
    samples = data.samples(metric, asset) if metric else []
    own = data.own(metric, asset) if metric else []
    timeline = data.timeline(samples)
    seen = kpis.integrate(samples, timeline)
    gaps = [[g["start_ms"], g["end_ms"], g["farm_start"], g["farm_end"]]
            for g in kpis.find_gaps(samples, timeline.max_gap_ms)]
    return {"metric": metric, "asset_id": asset, "samples": len(own),
            "covered_ms": seen.covered_ms, "covered_min": seen.covered_min,
            "gap_limit_ms": timeline.max_gap_ms, "gaps": gaps[:_MAX_GAPS], "gap_count": len(gaps),
            "first": list(own[0][:2]) if own else None, "last": list(own[-1][:2]) if own else None}


def _measure_grid(data: RunData) -> Dict[str, Any]:
    draw = data.samples("grid.draw_kw", "grid")
    timeline = data.timeline(draw)
    imported = kpis.integrate(draw, timeline, kpis.mean_positive)
    cost, bought = kpis.energy_cost(draw, data.samples("grid.price_eur_per_kwh", "grid"), timeline)
    cap = data.samples("grid.cap_kw", "grid")
    cap_times, flags = [s[0] for s in cap], data.own("grid.off_grid", "grid")

    def above(sample: Sample) -> bool:
        index = bisect.bisect_right(cap_times, sample[0])
        limit = cap[index - 1][2] if index else 0.0
        return limit > 0.0 and sample[2] > limit + CAP_TOLERANCE_KW

    peak = kpis.extreme(data.own("grid.draw_kw", "grid"))
    pv = kpis.integrate(data.samples("grid.pv_kw", "grid"), timeline, kpis.mean_positive)
    out: Dict[str, Any] = {
        "covered_ms": imported.covered_ms, "covered_min": imported.covered_min,
        "import_kwh": imported.value_hours,
        "export_kwh": kpis.integrate(draw, timeline, kpis.mean_negative).value_hours,
        "cost_eur": cost, "bought": {f"{p:g}": k for p, k in bought.items()},
        "above_cap_min": kpis.minutes_where(draw, timeline, above),
        "peak": [peak[2], peak[0], peak[1]] if peak else None,
        "pv_kwh": pv.value_hours, "pv_covered_ms": pv.covered_ms,
        "cap_kw": cap[-1][2] if cap else None, "storage": _level(data.own("storage.soc_pct", "grid")),
        "off_grid": bool(flags[-1][2]) if flags else None}
    for key, metric in (("metered", "grid.import_kwh"), ("pv_used", "grid.pv_used_kwh"),
                        ("unmet", "grid.unmet_kwh")):
        samples = data.samples(metric, "grid")
        total, resets = kpis.counter_delta(samples, timeline)
        out[key] = {"kwh": total, "resets": resets, "samples": len(data.own(metric, "grid"))}
    return out


def activity_of(data: RunData, tractor: str) -> List[Sample]:
    """What a tractor was doing at each of its motion reports, as an index into
    :data:`ACTIVITIES`."""
    speed, blocked, at_task, task = (
        {s[0]: s[2] for s in data.samples(metric, tractor)} for metric in (
            "motion.speed_mps", "motion.blocked", "motion.at_task", "motion.task"))
    charging = data.samples("tractor.charging", tractor)
    out: List[Sample] = []
    position = 0
    for ms, farm, _state, quality in data.samples("motion.physical_state", tractor):
        while position + 1 < len(charging) and charging[position + 1][0] <= ms:
            position += 1
        plugged = bool(charging) and charging[position][0] <= ms + 3000 \
            and charging[position][2] > 0
        has_task = ms in task and data.label(task[ms]) != "none"
        if blocked.get(ms):
            kind = "blocked"
        elif has_task and at_task.get(ms):
            kind = "working"
        elif speed.get(ms, 0.0) > MOVING_MPS:
            kind = "travelling"
        elif plugged:
            kind = "charging"
        elif has_task:
            kind = "waiting"
        else:
            kind = "idle"
        out.append((ms, farm, float(ACTIVITIES.index(kind)), quality))
    return out


def _level(own: Sequence[Sample]) -> Optional[Dict[str, float]]:
    if not own:
        return None
    values = [s[2] for s in own]
    return {"first": values[0], "last": values[-1], "min": min(values), "max": max(values),
            "samples": len(values)}


def _measure_tractor(data: RunData, name: str) -> Dict[str, Any]:
    soc = data.samples("tractor.soc_pct", name)
    activity = activity_of(data, name)
    lane = data.timeline(activity)
    minutes = {ACTIVITIES[int(k)]: v for k, v in kpis.state_minutes(activity, lane).items()}
    odometer, clock = (data.samples(m, name) for m in ("motion.distance_m", "motion.moving_s"))
    energy = data.samples("tractor.energy_kwh", name)
    model, flows = model_of(data.config), Flows()
    if model is not None:
        task = {s[0]: data.label(s[2]) for s in data.samples("motion.task", name)}
        working = float(ACTIVITIES.index("working"))
        for one in model.pto_kw:
            flows.work(model, one, kpis.minutes_where(
                activity, lane, lambda s: s[2] == working and task.get(s[0]) == one))
    change: Dict[str, float] = {}
    position = 0
    for a, b, _ in data.timeline(energy).intervals(energy) if activity else ():
        while position + 1 < len(activity) and activity[position + 1][0] <= b[0]:
            position += 1
        kind = ACTIVITIES[int(activity[position][2])]
        change[kind] = change.get(kind, 0.0) + b[2] - a[2]
    return {
        "soc": _level(data.own("tractor.soc_pct", name)),
        "energy": _level(data.own("tractor.energy_kwh", name)),
        "covered_ms": kpis.integrate(soc, data.timeline(soc)).covered_ms,
        "activity_min": minutes, "activity_ms": kpis.integrate(activity, lane).covered_ms,
        "distance_m": kpis.counter_delta(odometer)[0], "moving_s": kpis.counter_delta(clock)[0],
        "motion_samples": len(data.own("motion.distance_m", name)), "change_kwh": change,
        "pto_min": flows.pto_min, "pto_kwh": flows.pto_kwh}


def _measure_recorded(data: RunData, name: str) -> Dict[str, Any]:
    power = data.samples("telemetry.battery_power_kw", name)
    used = kpis.integrate(power, data.timeline(power))
    counter = data.samples("telemetry.discharged_energy_kwh", name)
    discharged, resets = kpis.counter_delta(counter)
    odometer = data.samples("telemetry.lifetime_km", name)
    out = {"soc": _level(data.own("telemetry.soc_pct", name)),
           "net_kwh": used.value_hours, "covered_ms": used.covered_ms, "power_samples": len(power),
           "discharged_kwh": discharged, "discharge_resets": resets,
           "discharge_samples": len(counter),
           "distance_m": 1000.0 * kpis.counter_delta(odometer)[0],
           "odometer_samples": len(odometer), "flags": {}}
    for metric in ("telemetry.drive_active", "telemetry.pto_active"):
        samples = data.samples(metric, name)
        flags = data.timeline(samples)
        out["flags"][metric] = {
            "minutes": kpis.minutes_where(samples, flags, lambda s: s[2] > 0),
            "covered_ms": kpis.integrate(samples, flags).covered_ms, "samples": len(samples)}
    return out


def _measure_charger(data: RunData, name: str) -> Dict[str, Any]:
    power = data.samples("charger.power_kw", name)
    timeline = data.timeline(power)
    delivered = kpis.integrate(power, timeline, kpis.mean_positive)
    occupant = data.samples("charger.occupied_by", name)
    # Whose battery the energy went into, or came from.
    by, received = {s[0]: data.label(s[2]) for s in occupant}, {}
    for a, b, minutes in timeline.intervals(power):
        tractor = by.get(a[0], by.get(b[0], "none"))
        if tractor != "none" and (a[2] or b[2]):
            received[tractor] = received.get(tractor, 0.0) + (a[2] + b[2]) / 2.0 * minutes / 60.0
    peak = kpis.extreme(data.own("charger.power_kw", name))
    early = away = 0.0
    if data.farm_clock:
        # What the charger says against where the engine sees its tractor.
        metric = "motion.physical_state"
        place = {t: {s[0] // 1000: data.label(s[2]) for s in data.samples(metric, t)}
                 for t in data.assets(metric)}
        at = {s[0]: data.label(s[2]) for s in occupant}

        def elsewhere(sample: Sample) -> bool:
            seen = place.get(at.get(sample[0], "none"), {})
            near = [seen[second] for second in range(sample[0] // 1000 - 1, sample[0] // 1000 + 2)
                    if second in seen]
            return bool(near) and not any(state in AT_CHARGER for state in near)
        early = kpis.minutes_where(power, timeline,
                                   lambda s: s[2] > POWER_FLOOR_KW and elsewhere(s))
        away = kpis.minutes_where(power, timeline,
                                  lambda s: s[2] <= POWER_FLOOR_KW and elsewhere(s))
    return {
        "covered_ms": delivered.covered_ms, "covered_min": delivered.covered_min,
        "early_min": early, "away_min": away, "delivered_kwh": delivered.value_hours,
        "received_kwh": received,
        "returned_kwh": kpis.integrate(power, timeline, kpis.mean_negative).value_hours,
        "occupied_min": kpis.minutes_where(occupant, data.timeline(occupant),
                                           lambda s: data.label(s[2]) != "none"),
        "active_min": kpis.minutes_where(power, timeline, lambda s: s[2] > POWER_FLOOR_KW),
        "peak": [peak[2], peak[0], peak[1]] if peak else None}


# --------------------------------------------------------------------------- #
#  Step 2: adding stretches up
# --------------------------------------------------------------------------- #
#: Keys whose values are the latest known, not a sum.
_LATEST = {"cap_kw", "off_grid", "last", "metric", "asset_id", "gap_limit_ms", "to_ms", "version"}
_EARLIEST = {"first", "from_ms"}


def merge(parts: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Stretches in time order -> the whole."""
    total: Dict[str, Any] = {}
    for part in parts:
        total = _merge(total, part)
    return total


def _merge(a: Any, b: Any, key: str = "") -> Any:
    if a is None:
        return b
    if b is None:
        return a
    if key == "peak":
        return a if a[0] >= b[0] else b
    if key in _EARLIEST:
        return a
    if key in _LATEST:
        return b
    if key == "min":
        return min(a, b)
    if key == "max":
        return max(a, b)
    if key == "gaps":
        return (a + b)[:_MAX_GAPS]
    if isinstance(a, dict):
        return {k: _merge(a.get(k), b.get(k), k) for k in {**a, **b}}
    return a + b


# --------------------------------------------------------------------------- #
#  Step 3: figures
# --------------------------------------------------------------------------- #
def figure(value: Optional[float], unit: Optional[str], method: str, coverage: Optional[float],
           digits: int = 2, **extra: Any) -> Dict[str, Any]:
    """A KPI and how far to trust it.

    ``status``: ``ok`` (at least 90 % of the run observed), ``partial`` (50 to
    90 %: the value covers only that part), ``insufficient`` (less: no value is
    claimed; ``observed`` holds what was seen) or ``unavailable``.
    """
    if value is None:
        return {"value": None, "unit": unit, "method": method, "status": "unavailable", **extra}
    rounded = round(value, digits)
    share = None if coverage is None else round(100.0 * min(1.0, coverage), 1)
    if coverage is not None and coverage < COVERAGE_MINIMUM:
        return {"value": None, "observed": rounded, "unit": unit, "method": method,
                "coverage_pct": share, "status": "insufficient", **extra}
    status = "ok" if coverage is None or coverage >= COVERAGE_GOOD else "partial"
    return {"value": rounded, "unit": unit, "method": method, "coverage_pct": share,
            "status": status, **extra}


def unavailable(unit: Optional[str], reason: str) -> Dict[str, Any]:
    return {"value": None, "unit": unit, "status": "unavailable", "reason": reason}


def present(data: RunData, total: Dict[str, Any]) -> Dict[str, Any]:
    run = data.run
    start, end = run_bounds(run)
    paused = held_ms(run, data.held)
    span = max(0, end - start - paused) if start is not None and end is not None else 0

    def share(covered_ms: float) -> Optional[float]:
        return covered_ms / span if span > 0 else None

    events = data.events() if data.farm_clock else []
    history = kpis.task_history(events)
    tasks = _tasks(data, events, history) if data.farm_clock else None
    model, received = model_of(data.config), {}
    for row in (total.get("chargers") or {}).values():
        for name, kwh in row["received_kwh"].items():
            received[name] = received.get(name, 0.0) + kwh
    body: Dict[str, Any] = {
        "version": SUMMARY_VERSION, "clock": run["time_base"],
        "coverage": _coverage(data, total.get("reference") or {}, start, end, span, paused),
        "grid": _grid(data, total["grid"], share) if total.get("grid") else None,
        "tractors": [_tractor(name, row, share, history, model, received.get(name, 0.0))
                     if data.farm_clock else _recorded(name, row, share)
                     for name, row in sorted((total.get("tractors") or {}).items())],
        "chargers": [_charger(name, row, share, (data.config.get("chargers") or {}).get(name))
                     for name, row in sorted((total.get("chargers") or {}).items())],
        "loads": sorted(
            ({"asset_id": name, "consumed_kwh": figure(
                row["kwh"], "kWh", "integral of measured consumption", share(row["covered_ms"]), 2)}
             for name, row in (total.get("loads") or {}).items() if row["kwh"] > 0.0005),
            key=lambda r: -(r["consumed_kwh"].get("value")
                            or r["consumed_kwh"].get("observed") or 0.0)),
        "tasks": tasks, "task_items": history,
        "values": [_received(name, row) for name, row in sorted((total.get("values") or {}).items())
                   if row]}
    body["headline"] = _headline(body)
    body["data_quality"] = _quality(body, run, model)
    return body


def build(data: RunData, parts: Sequence[Dict[str, Any]] = ()) -> Dict[str, Any]:
    """The summary of a run: stored stretches, plus what ``data`` holds."""
    return present(data, merge([*parts, measure(data)]))


def summarise(db: sqlite3.Connection, run: Dict[str, Any]) -> Dict[str, Any]:
    """The summary of a run as it stands, whatever its length."""
    parts, start = [], None
    for row in db.execute("SELECT to_ms, body FROM segments WHERE run_pk = ? ORDER BY from_ms",
                          (run["run_pk"],)):
        parts.append(json.loads(row["body"]))
        start = row["to_ms"]
    return build(RunData(db, run, start_ms=start), parts)


def _coverage(data: RunData, seen: Dict[str, Any], start: Optional[int], end: Optional[int],
              span: int, paused: int) -> Dict[str, Any]:
    samples, limit = seen.get("samples") or 0, seen.get("gap_limit_ms") or kpis.GAP_FLOOR_MS
    share = min(1.0, (seen.get("covered_ms") or 0) / span) if span > 0 else None
    gaps = [{"start_ms": g[0], "end_ms": g[1], "farm_start": g[2], "farm_end": g[3],
             "reason": gap_reason(data.db, data.run["run_id"], g[0], g[1], seen.get("asset_id"))}
            for g in seen.get("gaps") or []]
    first, last = seen.get("first"), seen.get("last")
    if data.farm_clock and first and start is not None and first[0] - start > limit:
        gaps.insert(0, {"start_ms": start, "end_ms": first[0], "farm_end": first[1],
                        "farm_start": data.run.get("farm_start"), "reason": "before_first_sample"})
    if data.farm_clock and last and end is not None and end - last[0] > limit:
        gaps.append({"start_ms": last[0], "end_ms": end, "farm_start": last[1],
                     "farm_end": data.run.get("farm_end"), "reason": "after_last_sample"})
    return {
        "reference_metric": seen.get("metric"),
        "pct": None if share is None else round(100.0 * share, 1),
        "status": ("no_data" if not samples else "ok" if share is None or share >= COVERAGE_GOOD
                   else "partial" if share >= COVERAGE_MINIMUM else "insufficient"),
        "samples": samples, "observed_ms": seen.get("covered_ms") or 0, "span_ms": span,
        "observed_farm_min": round(seen.get("covered_min") or 0.0, 1) if data.farm_clock else None,
        "held_ms": paused, "gap_limit_ms": limit, "gaps": gaps,
        "gap_count": max(len(gaps), seen.get("gap_count") or 0)}


def gap_reason(db: sqlite3.Connection, run_id: str, start_ms: int, end_ms: int,
               asset: Optional[str] = None) -> str:
    """Why nothing was observed (of this device), if anybody knows."""
    reasons = {r[0] for r in db.execute(
        "SELECT reason FROM gaps WHERE start_ms < ? AND COALESCE(end_ms, ?) > ? "
        "AND (run_id IS NULL OR run_id = ?) AND (asset_id IS NULL OR asset_id = ?)",
        (end_ms, end_ms, start_ms, run_id, asset))}
    for known in ("held", "collector_stopped", "broker_unreachable"):
        if known in reasons:
            return known
    return next(iter(sorted(reasons)), "not_observed")


def _grid(data: RunData, row: Dict[str, Any], share) -> Dict[str, Any]:
    seen = share(row["covered_ms"])
    off_grid = row["off_grid"] if row["off_grid"] is not None else bool(data.config.get("off_grid"))
    cap_kw = row["cap_kw"] if row["cap_kw"] is not None else data.config.get("grid_cap_kw")

    def counter(key: str) -> Optional[float]:
        return row[key]["kwh"] if row[key]["samples"] > 1 else None

    # The meter's own total decides; the integral of the power stands beside it
    # as a check, and in for it where a meter has no total.
    metered = counter("metered")
    value, method = (metered, "meter counter") if metered is not None \
        else (row["import_kwh"], "integral of measured import")
    peak = row["peak"]
    out = {
        "imported_kwh": figure(value, "kWh", method, seen, 2,
                               counter_resets=row["metered"]["resets"],
                               integral_kwh=round(row["import_kwh"], 3)),
        "exported_kwh": figure(row["export_kwh"], "kWh", "integral of measured export", seen, 2),
        "cost_eur": figure(row["cost_eur"], "EUR", "imported energy x price in force", seen, 3,
                           kwh_by_price={p: round(k, 3) for p, k in sorted(row["bought"].items())}),
        "peak_kw": figure(peak[0] if peak else None, "kW", "highest measured import", seen, 2,
                          at_ms=peak[1] if peak else None, at_farm=peak[2] if peak else None),
        "pv_kwh": figure(row["pv_kwh"], "kWh", "integral of measured PV output",
                         share(row["pv_covered_ms"]), 2),
        "pv_used_kwh": figure(counter("pv_used"), "kWh", "meter counter", seen, 2),
        "unmet_kwh": figure(counter("unmet"), "kWh", "meter counter", seen, 2),
        "off_grid": off_grid, "cap_kw": None if off_grid else cap_kw,
    }
    level, capacity = row.get("storage"), data.config.get("storage_kwh")
    if level and capacity:
        out["storage_change_kwh"] = figure((level["last"] - level["first"]) / 100.0 * capacity,
                                           "kWh", "(last - first level) x capacity", None, 2)
    if off_grid:
        out["minutes_above_cap"] = unavailable("min", "This farm has no grid connection.")
        out["offgrid_import_kwh"] = figure(row["import_kwh"], "kWh",
                                           "integral of measured import", seen, 2)
    elif cap_kw:
        out["minutes_above_cap"] = figure(
            row["above_cap_min"], "min",
            f"farm minutes above {cap_kw:g} kW + {CAP_TOLERANCE_KW:g} kW", seen, 1)
    else:
        out["minutes_above_cap"] = unavailable("min", "No grid cap was reported.")
    return out


def _soc(row: Dict[str, Any]) -> Optional[Dict[str, float]]:
    level = row["soc"]
    return {f"{'start' if k == 'first' else 'end' if k == 'last' else k}_pct": round(level[k], 2)
            for k in ("first", "last", "min", "max")} if level else None


def _battery_signal(row: Dict[str, Any], busy_min: float, model: Optional[Model],
                    received_kwh: float) -> Optional[str]:
    """``varies``, or what a level that never moved in the whole run means:

    ``constant``              it should have moved: the reading says nothing
    ``constant_while_idle``   nothing happened that would have moved it
    ``constant_unjudged``     too little happened to be sure, or use and charge
                              were about equal
    """
    level = row["soc"]
    if not level:
        return None
    if level["samples"] < 10 or level["max"] - level["min"] > 1e-6:
        return "varies"
    if model is None:
        # A device model without consumption, as in every run recorded before that
        # was modelled, or a placeholder; not a healthy battery.
        return "constant" if busy_min > 5.0 else "constant_while_idle"
    flows = Flows(pto_kwh=row["pto_kwh"], charged_kwh=model.at_battery(received_kwh))
    flows.drive(model, row["distance_m"])
    flows.stand(model, sum(row["activity_min"].values()) - busy_min)
    due = flows.certain_pct(model)
    limit = level["last"] <= model.soc_step_pct if due < 0 \
        else level["last"] >= 100.0 - model.soc_step_pct
    if abs(due) >= model.visible_pct() and not limit:
        return "constant"
    return "constant_unjudged" if flows.metres or flows.pto_kwh or flows.charged_kwh \
        else "constant_while_idle"


def _tractor(name: str, row: Dict[str, Any], share, history: Sequence[Dict[str, Any]],
             model: Optional[Model], received_kwh: float) -> Dict[str, Any]:
    minutes, observed = row["activity_min"], sum(row["activity_min"].values())
    busy = minutes.get("working", 0.0) + minutes.get("travelling", 0.0)
    seen, driven, energy = share(row["covered_ms"]), row["motion_samples"] > 1, row["energy"]
    level = row["soc"]
    return {
        "asset_id": name, "samples": level["samples"] if level else 0, "soc": _soc(row),
        "coverage_pct": None if seen is None else round(100.0 * min(1.0, seen), 1),
        "activity_min": {k: round(minutes.get(k, 0.0), 1) for k in ACTIVITIES} if minutes else None,
        "utilization_pct": figure(100.0 * busy / observed if observed else None, "%",
                                  "(working + travelling) / observed farm time",
                                  share(row["activity_ms"]), 1),
        "distance_m": figure(row["distance_m"] if driven else None, "m",
                             "odometer over reported poses", None, 1),
        "mean_moving_speed_mps": figure(
            row["distance_m"] / row["moving_s"] if driven and row["moving_s"] > 0 else None, "m/s",
            "distance / time in motion", None, 2),
        "battery_change_kwh": figure(
            energy["last"] - energy["first"] if energy and energy["samples"] > 1 else None, "kWh",
            "last - first battery energy", None, 3),
        "battery_change_by_activity_kwh": {k: round(v, 3) for k, v in row["change_kwh"].items()
                                           if abs(v) >= 0.0005},
        "battery_signal": _battery_signal(row, busy, model, received_kwh),
        "charge_received_kwh": figure(received_kwh, "kWh", "delivered power of the chargers that "
                                      "reported this tractor", seen, 2),
        "pto_work_min": None if model is None else figure(
            row["pto_min"], "min", "observed work on tasks that use the PTO",
            share(row["activity_ms"]), 1),
        "tasks_completed": sum(1 for t in history if t["tractor"] == name
                               and t["completed_min"] is not None)}


def _recorded(name: str, row: Dict[str, Any], share) -> Dict[str, Any]:
    seen = share(row["covered_ms"])
    flags = row["flags"]
    return {
        "asset_id": name, "soc": _soc(row), "samples": (row["soc"] or {}).get("samples", 0),
        "coverage_pct": None if seen is None else round(100.0 * min(1.0, seen), 1),
        "energy_discharged_kwh": figure(
            row["discharged_kwh"] if row["discharge_samples"] > 1 else None, "kWh",
            "tractor's discharge counter (estimated semantics)", None, 2,
            counter_resets=row["discharge_resets"]),
        "net_battery_energy_kwh": figure(row["net_kwh"] if row["power_samples"] > 1 else None,
                                         "kWh", "integral of voltage x current", seen, 2),
        "distance_m": figure(row["distance_m"] if row["odometer_samples"] > 1 else None, "m",
                             "tractor's odometer", None, 0),
        **{key: figure(flags[metric]["minutes"] if flags[metric]["samples"] > 1 else None, "min",
                       "time the flag was set", share(flags[metric]["covered_ms"]), 1)
           for metric, key in (("telemetry.drive_active", "driving_min"),
                               ("telemetry.pto_active", "pto_min"))}}


def _received(name: str, row: Dict[str, float]) -> Dict[str, Any]:
    """One plain ROS 2 value over a recording: its range, and no conclusion."""
    metric, _, asset = name.partition(" ")
    known = catalog.BY_NAME[metric]
    return {"metric": metric, "label": known.label, "asset_id": asset, "unit": known.unit,
            **{k: round(row[k], 3) for k in ("first", "last", "min", "max")},
            "samples": row["samples"]}


def _charger(name: str, row: Dict[str, Any], share, rated: Optional[float]) -> Dict[str, Any]:
    seen, minutes, peak = share(row["covered_ms"]), row["covered_min"], row["peak"]
    return {
        "asset_id": name, "rated_kw": rated,
        "delivered_kwh": figure(row["delivered_kwh"], "kWh", "integral of measured delivery",
                                seen, 2),
        "returned_kwh": figure(row["returned_kwh"], "kWh", "integral of measured feed-back",
                               seen, 2),
        "occupied_min": figure(row["occupied_min"], "min",
                               "farm minutes the charger reported a tractor", seen, 1),
        "occupied_while_away_min": round(row.get("away_min", 0.0), 1),
        "delivering_min": figure(row["active_min"], "min",
                                 f"farm minutes above {POWER_FLOOR_KW:g} kW", seen, 1),
        "utilization_pct": figure(100.0 * row["active_min"] / minutes if minutes > 0 else None,
                                  "%", "delivering / observed farm time", seen, 1),
        "peak_kw": figure(peak[0] if peak else None, "kW", "highest measured delivery", seen, 2),
        "delivering_before_arrival_min": round(row["early_min"], 1),
        "load_factor_pct": figure(
            100.0 * row["delivered_kwh"] / (rated * minutes / 60.0)
            if rated and minutes > 0 else None, "%",
            "delivered energy / (configured rating x observed time)", seen, 1)}


def _tasks(data: RunData, events: Sequence[Dict[str, Any]], history: Sequence[Dict[str, Any]]
           ) -> Dict[str, Any]:
    out = kpis.task_statistics(history, data.config.get("tasks_total"), data.run["farm_start"])
    seqs, streams = [e["seq"] for e in events], {e["stream_id"] for e in events}
    out["events"] = len(seqs)
    # A run's events are numbered consecutively; a hole in the numbers is an
    # event that happened and was lost.
    out["events_lost"] = (max(seqs) - min(seqs) + 1 - len(seqs)
                          if seqs and len(streams) == 1 else None)
    # Too large for one ROS 2 message, and the whole record never followed.
    out["events_incomplete"] = sum(1 for e in events if e.get("incomplete"))
    out["method"] = "transition events, each counted once"
    out.update(_before_start(data, history, out["to_start_min"]))
    series = data.series.get(("tasks.completed", "farm"))
    last = data.db.execute("SELECT value FROM samples WHERE series_id = ? ORDER BY ms DESC LIMIT 1",
                           (series,)).fetchone() if series else None
    # The board as last mirrored: a check, not a source.
    out["board_completed"] = int(last[0]) if last else None
    out.update(_left(data.run, history, out))
    return out


def _left(run: Dict[str, Any], history: Sequence[Dict[str, Any]], counted: Dict[str, Any]
          ) -> Dict[str, Any]:
    """What a run that is over left undone.  Nothing is "in progress" in it any
    more, and nothing unfinished becomes done or missed by the run's end."""
    if run["state"] != "closed":
        return {"unfinished": None, "unfinished_tasks": []}
    known = json.loads(run["unfinished"]) if run.get("unfinished") else None
    if known is None or run.get("closed_reason") == "interrupted":
        # Nobody was there to list it: what the events and the plan leave open.
        rows = known["tasks"] if known else [
            {"task_id": t["task_id"], "name": t["name"], "state": t["state"],
             "tractor": t["tractor"] if t["state"] in ("assigned", "active") else None}
            for t in history if t["state"] not in ("completed", "missed")]
        total = counted["total"]
        known = {"tasks": rows, "total": len(rows) if total is None else max(
            len(rows), total - counted["completed"] - counted["missed"])}
    reasons = {row.get("task_id"): row for row in known["tasks"]}
    for task in history:
        if task["task_id"] in reasons:
            task["unfinished"] = True
            for key in ("blocked_reason", "without_progress_min"):
                if reasons[task["task_id"]].get(key) is not None:
                    task[key] = reasons[task["task_id"]][key]
    return {"in_progress": 0, "unfinished": known["total"], "unfinished_tasks": known["tasks"]}


def _before_start(data: RunData, history: Sequence[Dict[str, Any]], total: Optional[float]
                  ) -> Dict[str, Any]:
    """What the tractors were seen doing between assignment and start."""
    seen: Dict[str, float] = {}
    for task in history:
        series = data.series.get(("motion.activity", task["tractor"] or ""))
        if not series or task["completed_min"] is None or not (
                task["assigned_ms"] and task["started_ms"]):
            continue
        samples = load_samples(data.db, series, task["assigned_ms"], task["started_ms"])
        for value, minutes in kpis.state_minutes(samples, data.timeline(samples)).items():
            name = data.label(value)
            seen[name] = seen.get(name, 0.0) + minutes
    share = min(1.0, sum(seen.values()) / total) if total else None
    method = "motion reports between a task's assignment and its start"
    return {
        "travel_min": figure(seen.get("travelling", 0.0) if seen else None, "min", method, share, 1),
        "charging_before_start_min": figure(seen.get("charging", 0.0) if seen else None, "min",
                                            method, share, 1)}


def _headline(body: Dict[str, Any]) -> Dict[str, Any]:
    """The few figures a run is introduced with."""
    out: Dict[str, Any] = {}
    tasks, grid, chargers = body["tasks"], body["grid"], body["chargers"]
    if tasks:
        out["tasks_done"] = {"value": tasks["completed"], "of": tasks["total"], "unit": "tasks",
                             "method": tasks["method"],
                             "status": "partial" if tasks["events_lost"] else "ok"}
    if grid:
        out["energy_imported"] = grid["imported_kwh"]
        out["peak_demand"] = {**grid["peak_kw"], "cap_kw": grid["cap_kw"]}
        imported, done = grid["imported_kwh"].get("value"), (tasks or {}).get("completed")
        out["energy_per_task"] = figure(
            imported / done if done and imported is not None else None, "kWh/task",
            "imported energy / completed tasks", None, 2)
    if chargers:
        known = [c["delivering_min"]["value"] for c in chargers
                 if c["delivering_min"].get("value") is not None]
        out["charging_time"] = figure(
            sum(known) if len(known) == len(chargers) else None, "min",
            "farm minutes of delivery, all chargers",
            min((c["delivering_min"].get("coverage_pct") or 0.0) for c in chargers) / 100.0, 1)
    received = {(v["metric"], v["asset_id"]): v for v in body["values"]}
    if received:
        out["values_received"] = {"value": sum(v["samples"] for v in body["values"]),
                                  "unit": "values", "method": "values that came over DDS",
                                  "status": "ok"}
        draw = received.get(("grid.draw_kw", "grid"))
        if draw:
            out["peak_demand"] = figure(draw["max"], "kW", "highest value received", None, 2,
                                        cap_kw=None)
    if body["clock"] != "farm" and body["tractors"]:
        first = body["tractors"][0]
        out["energy_discharged"] = first["energy_discharged_kwh"]
        out["distance"], out["driving_time"] = first["distance_m"], first["driving_min"]
        out["soc"] = first["soc"]
    return out


def _quality(body: Dict[str, Any], run: Dict[str, Any], model: Optional[Model]
             ) -> List[Dict[str, Any]]:
    """What a reader must know before trusting the figures."""
    out: List[Dict[str, Any]] = []

    def add(code: str, level: str, text: str, **extra: Any) -> None:
        out.append({"code": code, "level": level, "text": text, **extra})

    coverage = body["coverage"]
    if coverage["status"] == "no_data":
        add("no_data", "warning", "No measurements were stored for this run.")
    elif coverage["pct"] is not None and coverage["pct"] < 100.0 * COVERAGE_GOOD:
        add("coverage", "warning", f"Only {coverage['pct']:g} % of the run was observed. "
                                   "Totals cover that part only.")
    if coverage["held_ms"] > 0:
        add("held", "info", f"The farm day was paused for {coverage['held_ms'] / 1000:.0f} s while "
                            "no simulator was reporting. Paused time is not counted.")
    constant = [t["asset_id"] for t in body["tractors"] if t.get("battery_signal") == "constant"]
    if constant and model is not None:
        add("battery_constant", "warning",
            "Battery level did not change (" + ", ".join(constant) + "), although the distance "
            "driven, the PTO work or the charge received should have changed it. The reading is "
            "stuck, so it says nothing about the battery.", assets=constant)
    elif constant:
        # Every run recorded before the devices modelled consumption, and devices
        # that still do not.
        add("battery_constant", "info",
            "Battery level did not change while driving and working ("
            + ", ".join(constant) + "). " + (
                "The simulated devices model no consumption for either, so this"
                if run["source_kind"] == "simulation" else
                "The reading may be a fixed setting, so it")
            + " says nothing about battery health.", assets=constant)
    early = sum(c["delivering_before_arrival_min"] for c in body["chargers"])
    if early > 2.0:
        add("charge_before_arrival", "info",
            f"Chargers delivered power for {early:.0f} farm minutes while the tractor was still "
            "driving there. The simulated chargers start on request, not on contact.")
    away = sum(c["occupied_while_away_min"] for c in body["chargers"])
    if away > 10.0:
        add("occupied_while_away", "info",
            f"Chargers still reported a tractor for {away:.0f} farm minutes while it was "
            "elsewhere. The simulated chargers release a tractor only when told to stop, so the "
            "time they were occupied is an upper limit.")
    grid = body["grid"]
    if grid and grid["imported_kwh"]["method"] == "meter counter":
        value, integral = grid["imported_kwh"].get("value"), grid["imported_kwh"]["integral_kwh"]
        if value is not None and abs(value - integral) > max(0.3, 0.1 * value):
            add("energy_mismatch", "warning", f"The meter counted {value:g} kWh; the sampled power "
                                              f"adds up to {integral:g} kWh.")
    tasks = body["tasks"]
    if tasks and tasks["events_lost"]:
        add("events_lost", "warning", f"{tasks['events_lost']} task events never arrived. Task "
                                      "figures may be too low.", count=tasks["events_lost"])
    if tasks and tasks.get("events_incomplete"):
        count = tasks["events_incomplete"]
        add("events_incomplete", "warning",
            f"{count} event{'s' if count != 1 else ''} arrived without the details: too large for "
            "one ROS 2 message, and the whole record has not come over HTTP. What happened and "
            "when is known; task figures and the end of the day may lack what the details said.",
            count=count)
    if tasks and tasks["unfinished"]:
        add("work_unfinished", "warning", _unfinished_text(run, tasks),
            count=tasks["unfinished"])
    if run.get("continues"):
        add("continues", "info", "This run goes on with work that the farm day before it left "
                                 "unfinished at midnight.", run_id=run["continues"])
    if run["source_kind"] == "ros":
        add("values_only", "info",
            "These values came over ROS 2 without a farm day, a reading time or a number. They are "
            "shown as they arrived. No energy is calculated, because nothing says how fast that "
            "farm's clock runs, and a lost message cannot be noticed.")
    if run["source_kind"] == "unknown":
        add("run_unknown", "warning", "The description of this run has not arrived.")
    return out


#: Notes about the work that was done, not about the data: Analytics tells them.
_NOTES_ON_WORK = ("work_unfinished", "continues")
#: Notes that say about the whole run what these rules say about one moment.
_NOTE_RULES = {"battery_constant": "battery.constant", "events_lost": "events.lost",
               "events_incomplete": "dds.messages"}


def placed(notes: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """The notes with the place where each is shown (see ``rules.destination``)."""
    return [{**note, "destination": rules.ANALYTICS if note["code"] in _NOTES_ON_WORK
             else rules.DATA_QUALITY, "rule": _NOTE_RULES.get(note["code"])} for note in notes]


#: Farm minutes without progress that are worth a word; less is ordinary.
_STOOD_STILL_MIN = 30.0


def _unfinished_text(run: Dict[str, Any], tasks: Dict[str, Any]) -> str:
    count, total = tasks["unfinished"], tasks["total"]
    text = (f"The run ended with {count} of {total} tasks unfinished."
            if total else f"The run ended with {count} unfinished tasks.")
    if run.get("closed_reason") == "work_unfinished":
        text = (f"The farm day was over and {count} of its tasks still unfinished, so its record "
                "was closed there. The tasks themselves were left as they were.")
    stuck = [t for t in tasks["unfinished_tasks"]
             if (t.get("without_progress_min") or 0) >= _STOOD_STILL_MIN]
    if stuck:
        worst = max(stuck, key=lambda t: t["without_progress_min"])
        text += (f" {worst.get('name') or worst['task_id']} had made no progress for "
                 f"{worst['without_progress_min']:.0f} farm minutes")
        if worst.get("blocked_reason"):
            text += f" ({str(worst['blocked_reason']).replace('_', ' ')})"
        text += "."
    return text


__all__ = ["ACTIVITIES", "CAP_TOLERANCE_KW", "MOVING_MPS", "POWER_FLOOR_KW", "RunData",
           "SEGMENT_MS", "SUMMARY_VERSION", "activity_of", "build", "figure", "gap_reason",
           "held_ms", "measure", "merge", "present", "run_bounds", "summarise"]
