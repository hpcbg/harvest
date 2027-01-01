"""The arithmetic of Analytics: integrals, durations, counters, task statistics.

Pure functions over samples ``(ms, farm, value, quality)``: observation time in
UTC milliseconds, the farm's clock in minutes, the value.  Three rules hold
everywhere:

1. **Energy uses the clock the energy model runs on.**  The simulated farm runs
   at 60 times real time: 6 kW over 30 farm minutes is 3 kWh, though only half
   a minute passed on the wall.  A real tractor's recording uses its own time.
2. **What was not observed is not counted.**  An interval longer than the
   permitted spacing, one inside a held period, or one over which the clock
   jumped contributes nothing -- to the total and to the coverage alike, so a
   total always comes with the share of time it stands for.
3. **Between two samples a level is taken as a straight line** (a trapezoid),
   which is exact for a constant level and unbiased for one that switches at an
   unknown moment.  A state is taken to change half way.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterable, Iterator, List, Optional, Sequence, Tuple

Sample = Tuple[int, Optional[float], float, int]

#: A spacing of more than this many mirror periods is a gap (one lost sample
#: is bridged, two are not) ...
GAP_PERIODS = 2.5
#: ... but never less than this, whatever the period.
GAP_FLOOR_MS = 5000
#: Recorded telemetry has a cadence of its own per signal (a battery level every
#: two minutes, a current several times a second).
RECORDED_GAP_FACTOR, RECORDED_GAP_FLOOR_MS = 5.0, 120_000

#: Share of the time that must have been observed for a total to stand alone,
#: and below which it is not shown as a result at all.
COVERAGE_GOOD, COVERAGE_MINIMUM = 0.90, 0.50

#: Width of a rollup bucket in minutes of the run's own clock.
ROLLUP_MINUTES = {"farm": 15.0, "recorded": 1.0, "utc": 1.0}


# --------------------------------------------------------------------------- #
#  Which intervals count
# --------------------------------------------------------------------------- #
@dataclass
class Timeline:
    """Decides, for two consecutive samples, how much time lies between them."""

    farm_clock: bool = True
    max_gap_ms: int = GAP_FLOOR_MS
    held: Sequence[Tuple[int, int]] = field(default_factory=tuple)
    #: Farm minutes per second, when known: a clock that jumps further than the
    #: elapsed time explains was restarted, not observed.
    rate: Optional[float] = None

    def minutes(self, a: Sample, b: Sample) -> Optional[float]:
        elapsed = b[0] - a[0]
        if elapsed <= 0 or elapsed > self.max_gap_ms:
            return None
        if any(start < b[0] and end > a[0] for start, end in self.held):
            return None
        if not self.farm_clock:
            return elapsed / 60_000.0
        if a[1] is None or b[1] is None:
            return None
        step = b[1] - a[1]
        if step < 0 or (self.rate and step > 3.0 * self.rate * elapsed / 1000.0 + 3.0):
            return None
        return step

    def position(self, sample: Sample) -> Optional[float]:
        """Where a sample lies on the run's clock, in minutes."""
        return sample[1] if self.farm_clock else sample[0] / 60_000.0

    def intervals(self, samples: Sequence[Sample]) -> Iterator[Tuple[Sample, Sample, float]]:
        for a, b in zip(samples, samples[1:]):
            minutes = self.minutes(a, b)
            if minutes is not None:
                yield a, b, minutes


def gap_limit_ms(time_base: str, mirror_period_s: Optional[float],
                 samples: Sequence[Sample] = ()) -> int:
    """The largest spacing between two samples that still counts as observed."""
    if time_base == "recorded":
        steps = sorted(b[0] - a[0] for a, b in zip(samples, samples[1:]))
        median = steps[len(steps) // 2] if steps else 0
        return int(max(RECORDED_GAP_FLOOR_MS, RECORDED_GAP_FACTOR * median))
    return int(max(GAP_FLOOR_MS, GAP_PERIODS * 1000.0 * (mirror_period_s or 2.0)))


def find_gaps(samples: Sequence[Sample], max_gap_ms: int) -> List[Dict[str, Any]]:
    """The stretches between two samples that are too long to call observed."""
    return [{"start_ms": a[0], "end_ms": b[0], "farm_start": a[1], "farm_end": b[1]}
            for a, b in zip(samples, samples[1:]) if b[0] - a[0] > max_gap_ms]


# --------------------------------------------------------------------------- #
#  Levels
# --------------------------------------------------------------------------- #
@dataclass
class Integral:
    value_hours: float = 0.0        # e.g. kW x h = kWh
    covered_min: float = 0.0        # on the run's clock
    covered_ms: int = 0             # on the wall
    intervals: int = 0


def mean_of(v0: float, v1: float) -> float:
    return (v0 + v1) / 2.0


def mean_positive(v0: float, v1: float) -> float:
    """Mean of ``max(0, v)`` along the straight line from v0 to v1."""
    if v0 >= 0.0 and v1 >= 0.0:
        return (v0 + v1) / 2.0
    if v0 <= 0.0 and v1 <= 0.0:
        return 0.0
    high, low = max(v0, v1), -min(v0, v1)
    return high * high / (high + low) / 2.0


def mean_negative(v0: float, v1: float) -> float:
    """Mean of ``max(0, -v)``: an export, or power fed back."""
    return mean_positive(-v0, -v1)


def integrate(samples: Sequence[Sample], timeline: Timeline,
              mean: Callable[[float, float], float] = mean_of) -> Integral:
    out = Integral()
    for a, b, minutes in timeline.intervals(samples):
        out.value_hours += mean(a[2], b[2]) * minutes / 60.0
        out.covered_min += minutes
        out.covered_ms += b[0] - a[0]
        out.intervals += 1
    return out


def energy_cost(power: Sequence[Sample], price: Sequence[Sample], timeline: Timeline
                ) -> Tuple[float, Dict[float, float]]:
    """Cost of the IMPORTED energy, and the energy bought at each price.

    Each interval is charged at the prices in force at its two ends; when the
    tariff changed in between, half of it at each.
    """
    prices = {ms: value for ms, _, value, _ in price}
    known = sorted(prices)
    cost, bought = 0.0, {}
    for a, b, minutes in timeline.intervals(power):
        energy = mean_positive(a[2], b[2]) * minutes / 60.0
        if energy <= 0.0:
            continue
        for end in (a, b):
            at = prices.get(end[0])
            if at is None:
                at = _latest_before(known, prices, end[0])
            if at is None:
                continue
            cost += energy / 2.0 * at
            bought[at] = bought.get(at, 0.0) + energy / 2.0
    return cost, bought


def _latest_before(known: List[int], values: Dict[int, float], ms: int) -> Optional[float]:
    import bisect                                              # noqa: PLC0415
    index = bisect.bisect_right(known, ms)
    return values[known[index - 1]] if index else None


def counter_delta(samples: Sequence[Sample], timeline: Optional[Timeline] = None
                  ) -> Tuple[float, int]:
    """What a running total added, and how often it was reset to zero.

    With a timeline, only over observed intervals; without one, over the whole
    series (an odometer keeps counting while nobody looks).
    """
    pairs = ((a, b) for a, b, _ in timeline.intervals(samples)) if timeline \
        else zip(samples, samples[1:])
    total, resets = 0.0, 0
    for a, b in pairs:
        step = b[2] - a[2]
        if step < -1e-9:
            resets += 1
            step = max(0.0, b[2])
        total += step
    return total, resets


def extreme(samples: Sequence[Sample], highest: bool = True) -> Optional[Sample]:
    if not samples:
        return None
    return (max if highest else min)(samples, key=lambda s: s[2])


def minutes_where(samples: Sequence[Sample], timeline: Timeline,
                  test: Callable[[Sample], bool]) -> float:
    """Minutes during which ``test`` held; a change counts from half way."""
    total = 0.0
    for a, b, minutes in timeline.intervals(samples):
        total += minutes * (int(test(a)) + int(test(b))) / 2.0
    return total


def state_minutes(samples: Sequence[Sample], timeline: Timeline) -> Dict[float, float]:
    """Minutes spent in each value of a state or flag."""
    out: Dict[float, float] = {}
    for a, b, minutes in timeline.intervals(samples):
        for end in (a, b):
            out[end[2]] = out.get(end[2], 0.0) + minutes / 2.0
    return out


def state_spans(samples: Sequence[Sample], max_gap_ms: int) -> List[Dict[str, Any]]:
    """Consecutive samples of one value, joined; broken where nothing was observed."""
    spans: List[Dict[str, Any]] = []
    for ms, farm, value, _ in samples:
        last = spans[-1] if spans else None
        if last and last["value"] == value and ms - last["end_ms"] <= max_gap_ms:
            last["end_ms"], last["farm_end"] = ms, farm
        elif last and ms - last["end_ms"] <= max_gap_ms:
            # The change happened somewhere between the two samples; the span is
            # drawn up to the new one, so a timeline has no slivers in it.
            last["end_ms"], last["farm_end"] = ms, farm
            spans.append(_span(ms, farm, value))
        else:
            spans.append(_span(ms, farm, value))
    return spans


def _span(ms: int, farm: Optional[float], value: float) -> Dict[str, Any]:
    return {"start_ms": ms, "end_ms": ms, "farm_start": farm, "farm_end": farm, "value": value}


def is_static(samples: Sequence[Sample], tolerance: float = 1e-6, minimum: int = 10) -> bool:
    """Whether a level never changed at all over enough samples to notice."""
    if len(samples) < minimum:
        return False
    values = [s[2] for s in samples]
    return max(values) - min(values) <= tolerance


# --------------------------------------------------------------------------- #
#  Fewer points, same picture
# --------------------------------------------------------------------------- #
def downsample(samples: Sequence[Sample], max_points: int,
               position: Optional[Callable[[Sample], Optional[float]]] = None) -> List[Sample]:
    """At most ``max_points`` REAL samples that keep every peak and dip.

    The range is cut into equal stretches; each keeps its first, lowest,
    highest and last sample (M4).  Nothing is averaged, so a chart's extremes
    are observations, at the time they were observed.
    """
    if len(samples) <= max_points or max_points < 4:
        return list(samples)
    where = position or (lambda s: float(s[0]))
    placed = [(p, s) for s in samples if (p := where(s)) is not None]
    if not placed:
        return []
    low, high = placed[0][0], placed[-1][0]
    if high <= low:
        return [samples[0], samples[-1]]
    buckets = max(1, max_points // 4)
    width = (high - low) / buckets
    out: List[Sample] = []
    bucket: List[Sample] = []
    current = 0

    def emit() -> None:
        if not bucket:
            return
        keep = {bucket[0][0]: bucket[0], bucket[-1][0]: bucket[-1]}
        lowest, highest = min(bucket, key=lambda s: s[2]), max(bucket, key=lambda s: s[2])
        keep[lowest[0]], keep[highest[0]] = lowest, highest
        out.extend(keep[ms] for ms in sorted(keep))

    for at, sample in placed:
        index = min(buckets - 1, int((at - low) / width))
        if index != current:
            emit()
            bucket, current = [], index
        bucket.append(sample)
    emit()
    return out


def rollup(samples: Sequence[Sample], timeline: Timeline, width_min: float,
           over_dds: Optional[Sequence[bool]] = None) -> List[Dict[str, Any]]:
    """Summaries of ``width_min`` minutes of the run's clock.

    An interval that crosses a boundary is split there, along the straight line
    between its samples, so the buckets' integrals add up to the whole.

    ``over_dds``: for each sample, whether it came over DDS.  Each summary then
    says of how many of its samples that is true (``n_dds``); without it,
    ``n_dds`` is None, which means "not known".
    """
    buckets: Dict[int, Dict[str, Any]] = {}

    def at(index: int) -> Dict[str, Any]:
        return buckets.setdefault(index, {"bucket": index, "samples": [], "covered_min": 0.0,
                                          "integral": 0.0, "n_dds": 0})

    for number, sample in enumerate(samples):
        where = timeline.position(sample)
        if where is not None:
            row = at(math.floor(where / width_min))
            row["samples"].append(sample)
            row["n_dds"] += bool(over_dds[number]) if over_dds is not None else 0
    for a, b, minutes in timeline.intervals(samples):
        x0, x1 = timeline.position(a), timeline.position(b)
        if minutes <= 0.0 or x0 is None or x1 is None:
            continue
        slope = (b[2] - a[2]) / minutes
        left = x0
        while left < x1 - 1e-12:
            index = math.floor(left / width_min + 1e-12)
            right = min(x1, (index + 1) * width_min)
            v0, v1 = a[2] + slope * (left - x0), a[2] + slope * (right - x0)
            row = at(index)
            row["covered_min"] += right - left
            row["integral"] += (v0 + v1) / 2.0 * (right - left)
            left = right
    out = []
    for index in sorted(buckets):
        row = buckets[index]
        inside = row.pop("samples")
        if not inside:
            continue
        low, high = min(inside, key=lambda s: s[2]), max(inside, key=lambda s: s[2])
        first, last = inside[0], inside[-1]
        row.update(n=len(inside), vmin=low[2], vmax=high[2], vfirst=first[2], vlast=last[2],
                   ms_min=low[0], ms_max=high[0], ms_first=first[0], ms_last=last[0],
                   farm_min=low[1], farm_max=high[1], farm_first=first[1], farm_last=last[1])
        if over_dds is None:
            row["n_dds"] = None
        out.append(row)
    return out


# --------------------------------------------------------------------------- #
#  Tasks: from their transitions, each counted once
# --------------------------------------------------------------------------- #
def task_history(events: Iterable[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """What happened to each task, from its transition events."""
    tasks: Dict[str, Dict[str, Any]] = {}
    for event in sorted(events, key=lambda e: (e["ms"], e["seq"])):
        if not str(event["kind"]).startswith("task.") or not event.get("subject"):
            continue
        data, farm = event.get("data") or {}, event.get("farm")
        task = tasks.setdefault(event["subject"], {
            "task_id": event["subject"], "name": None, "state": None, "tractor": None,
            "earliest_min": None, "deadline_min": None, "planned_work_min": None,
            "assigned_min": None, "started_min": None, "completed_min": None, "missed_min": None,
            "assigned_ms": None, "started_ms": None, "completed_ms": None,
            "assignments": 0, "interruptions": 0, "completed_by": None})
        for key, source in (("name", "name"), ("deadline_min", "deadline_min"),
                            ("earliest_min", "earliest_min"),
                            ("planned_work_min", "duration_min")):
            if data.get(source) is not None:
                task[key] = data[source]
        kind = event["kind"]
        task["state"] = data.get("to") or task["state"]
        if kind in ("task.assigned", "task.reassigned"):
            # A task handed over, or taken back and given again, starts over.
            task.update(tractor=event.get("tractor_id"), assigned_min=farm,
                        assigned_ms=event["ms"], started_min=None, started_ms=None)
            task["assignments"] += 1
        elif kind == "task.started":
            task.update(started_min=farm, started_ms=event["ms"],
                        tractor=event.get("tractor_id") or task["tractor"])
        elif kind == "task.completed":
            task.update(completed_min=farm, completed_ms=event["ms"],
                        completed_by=data.get("completed_by"))
        elif kind == "task.missed":
            task["missed_min"] = farm
        elif kind in ("task.released", "task.deferred"):
            if task["assigned_min"] is not None and task["completed_min"] is None:
                task["interruptions"] += 1
    return sorted(tasks.values(), key=lambda t: (t["assigned_ms"] or 0, t["task_id"]))


def task_statistics(history: Sequence[Dict[str, Any]], total: Optional[int],
                    run_start: Optional[float] = None) -> Dict[str, Any]:
    """Counts and durations over the tasks of one run.  Waiting is counted from
    the moment a task was allowed to start, or from the start of the run when
    that lies later: nobody was there to do it before."""
    def span(task: Dict[str, Any], start: str, end: str) -> Optional[float]:
        if task[start] is None or task[end] is None or task[end] < task[start]:
            return None
        return task[end] - task[start]

    def total_of(values: Iterable[Optional[float]]) -> Optional[float]:
        known = [v for v in values if v is not None]
        return round(sum(known), 2) if known else None

    completed = [t for t in history if t["completed_min"] is not None]
    states = [t["state"] for t in history]
    late = [t for t in completed if t["deadline_min"] is not None
            and t["completed_min"] > t["deadline_min"]]
    count = total if total is not None else (len(history) or None)
    return {
        "total": count, "completed": len(completed),
        "completed_late": len(late),
        "missed": sum(1 for s in states if s == "missed"),
        "deferred": sum(1 for s in states if s == "deferred"),
        "in_progress": sum(1 for s in states if s in ("assigned", "active")),
        "not_started": None if count is None else max(0, count - len(
            [t for t in history if t["assignments"] or t["state"] in (
                "missed", "deferred", "completed")])),
        "completion_pct": round(100.0 * len(completed) / count, 1) if count else None,
        "reassignments": sum(max(0, t["assignments"] - 1) for t in history),
        # Assignment to start holds more than the drive: a tractor may finish
        # charging first.  What it did meanwhile is measured from its motion.
        "to_start_min": total_of(span(t, "assigned_min", "started_min") for t in completed),
        "work_min": total_of(span(t, "started_min", "completed_min") for t in completed),
        "waiting_min": total_of(
            max(0.0, t["assigned_min"] - (t["earliest_min"] if run_start is None
                                          else max(t["earliest_min"], run_start)))
            for t in history
            if t["assigned_min"] is not None and t["earliest_min"] is not None),
    }


__all__ = ["COVERAGE_GOOD", "COVERAGE_MINIMUM", "GAP_FLOOR_MS", "GAP_PERIODS", "Integral",
           "ROLLUP_MINUTES", "Sample", "Timeline", "counter_delta", "downsample", "energy_cost",
           "extreme", "find_gaps", "gap_limit_ms", "integrate", "is_static", "mean_negative",
           "mean_of", "mean_positive", "minutes_where", "rollup", "state_minutes", "state_spans",
           "task_history", "task_statistics"]
