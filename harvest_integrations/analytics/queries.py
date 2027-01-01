"""The read side: bounded queries behind ``/api/analytics/*``.

Every function here reads through a connection that cannot write, takes only
values it has checked against a fixed vocabulary, and has a ceiling on what it
returns.  Every SQL parameter is bound.

Time is asked for on one of two clocks: ``farm`` (minutes since the run's
midnight) or ``utc`` (seconds since 1970, or an ISO 8601 instant).  Answers
carry both.
"""
from __future__ import annotations

import csv
import io
import json
import re
import sqlite3
import time
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Optional, Sequence, Tuple

from . import catalog, kpis, rules, summary
from .ingest import parse_time
from .store import (DDS, FINAL, HTTP, LATE, MIXED, RECONCILED, SCHEMA_VERSION, UNKNOWN_ORIGIN,
                    connect_reader, labels_of, load_samples, read_meta)

SCHEMA = "harvest-analytics/1"

MAX_SERIES, DEFAULT_POINTS, MAX_POINTS = 60, 600, 4000
MAX_PAGE, MAX_EXPORT_ROWS = 200, 500_000
#: Work one request may cause, in thousands of SQLite steps (a full simulated
#: day, every series, is well under a tenth of it).
MAX_STEPS = 400_000
#: An open run whose producer has not been heard of for this long is not live.
REPORTING_S = 15.0
#: A collector that has not written its status for this long is not running.
COLLECTOR_FRESH_S = 12.0

RUN_STATES = ("active", "held", "closed")
SOURCES = ("simulation", "field_devices", "replay", "field_telemetry", "ros", "unknown")
SEVERITIES = ("critical", "warning", "info")
CATEGORIES = ("operational", "quality", "service")
ALERT_STATES = ("open", "resolved")

_RUN_ID = re.compile(r"[A-Za-z0-9\-]{8,64}")
_ASSET = re.compile(r"[A-Za-z0-9_.\-]{1,120}")
_CURSOR = re.compile(r"-?\d{1,16}:[A-Za-z0-9_.\-]{1,160}")
_ALERT_ID = re.compile(r"[A-Za-z0-9_.\-]{1,160}")


class BadQuery(ValueError):
    """The request asks for something that does not exist or is unbounded."""


class NotFound(LookupError):
    """No such run."""


# --------------------------------------------------------------------------- #
#  Reading parameters
# --------------------------------------------------------------------------- #
def one_of(value: Optional[str], allowed: Sequence[str], name: str) -> Optional[str]:
    if value in (None, ""):
        return None
    if value not in allowed:
        raise BadQuery(f"{name} must be one of: {', '.join(allowed)}")
    return value


def many_of(value: Optional[str], allowed: Iterable[str], name: str) -> List[str]:
    items = [v.strip() for v in (value or "").split(",") if v.strip()]
    known = set(allowed)
    unknown = [v for v in items if v not in known]
    if unknown:
        raise BadQuery(f"unknown {name}: {unknown[0][:60]}")
    return list(dict.fromkeys(items))


def assets_of(value: Optional[str]) -> List[str]:
    items = [v.strip() for v in (value or "").split(",") if v.strip()]
    if len(items) > MAX_SERIES or any(not _ASSET.fullmatch(v) for v in items):
        raise BadQuery("asset_id is not valid")
    return list(dict.fromkeys(items))


def whole(value: Optional[str], name: str, default: int, low: int, high: int) -> int:
    if value in (None, ""):
        return default
    try:
        number = int(str(value))
    except ValueError:
        raise BadQuery(f"{name} must be a whole number") from None
    if not low <= number <= high:
        raise BadQuery(f"{name} must be between {low} and {high}")
    return number


def moment(value: Optional[str], clock: str, name: str) -> Optional[float]:
    """A bound on the chosen clock: farm minutes, or UTC milliseconds."""
    if value in (None, ""):
        return None
    text = str(value)
    if clock == "utc":
        stamp = parse_time(text)
        if stamp is not None:
            return float(stamp)
    try:
        number = float(text)
    except ValueError:
        number = float("nan")
    if number != number or abs(number) > 1e11:
        raise BadQuery(f"{name} is not a time on the {clock} clock")
    return number * 1000.0 if clock == "utc" else number


def ids_of(value: Optional[str]) -> List[str]:
    items = [v.strip() for v in (value or "").split(",") if v.strip()]
    if len(items) > MAX_PAGE or any(not _ALERT_ID.fullmatch(v) for v in items):
        raise BadQuery("alert_id is not valid")
    return list(dict.fromkeys(items))


def page_cursor(value: Optional[str], grouped: bool = False) -> Optional[Tuple[Any, ...]]:
    """Where a page ends: a time and an id, after ``0`` or ``1`` if it is grouped."""
    if value in (None, ""):
        return None
    group, text = (str(value)[:1], str(value)[2:]) if grouped else ("", str(value))
    if not _CURSOR.fullmatch(text) or (grouped and str(value)[:2] not in ("0:", "1:")):
        raise BadQuery("cursor is not valid")
    first, _, second = text.partition(":")
    return (int(group), int(first), second) if grouped else (int(first), second)


# --------------------------------------------------------------------------- #
#  The reader
# --------------------------------------------------------------------------- #
class History:
    """One request's view of the history.  Use as a context manager."""

    def __init__(self, path: Path, now=time.time, max_steps: int = MAX_STEPS):
        self._now = now
        self.db = connect_reader(Path(path), max_steps=max_steps)
        # Where an alert is shown is decided in one place, and here inside the
        # query: what is filtered and counted is the whole run, not one page.
        self.db.create_function("shown_in", 2, rules.destination, deterministic=True)
        self.db.create_function("of_a_service", 1, rules.of_a_service, deterministic=True)

    def __enter__(self) -> "History":
        return self

    def __exit__(self, *_exc: Any) -> None:
        self.db.close()

    # ------------------------------------------------------------------- runs --
    def _run_row(self, run_id: Optional[str]) -> Dict[str, Any]:
        if run_id in (None, "", "latest"):
            row = self.db.execute(
                "SELECT * FROM runs ORDER BY (state != 'closed' AND last_seen_ms > ?) DESC, "
                "(time_base = 'farm') DESC, COALESCE(started_ms, first_seen_ms) DESC LIMIT 1",
                (int((self._now() - REPORTING_S) * 1000),)).fetchone()
        else:
            if not _RUN_ID.fullmatch(str(run_id)):
                raise BadQuery("run_id is not valid")
            row = self.db.execute("SELECT * FROM runs WHERE run_id = ?", (run_id,)).fetchone()
        if row is None:
            raise NotFound("no such run")
        return dict(row)

    def describe_run(self, run: Dict[str, Any], config: bool = False) -> Dict[str, Any]:
        start, end = summary.run_bounds(run)
        out = {key: run[key] for key in (
            "run_id", "state", "outcome", "source_kind", "time_base", "farm_id", "farm_name",
            "profile", "engine", "backend", "session_id", "farm_day", "day_serial", "segment",
            "start_reason", "closed_reason", "started_ms", "ended_ms", "first_ms", "last_ms",
            "farm_start", "farm_end", "work_completed", "config_hash", "mirror_period_s",
            "continues")}
        out["unfinished"] = json.loads(run["unfinished"]) if run["unfinished"] else None
        out["data_path"] = self._data_path(run)
        out["duration_ms"] = end - start if start is not None and end is not None else None
        # Open AND still heard of: only then is there anything live to look at.
        out["live"] = run["state"] != "closed" \
            and run["last_seen_ms"] > (self._now() - REPORTING_S) * 1000
        out["last_seen_ms"] = run["last_seen_ms"]
        out["samples_kept"] = run["raw_expired_ms"] is None
        if config:
            out["config"] = json.loads(run["config"]) if run["config"] else {}
        return out

    def _data_path(self, run: Dict[str, Any]) -> str:
        """How this run's readings came into the broker: ``dds``, ``http``, or
        ``mixed`` when that changed.  Of runs older than the distinction: HTTP."""
        ways = {r[0] for r in self.db.execute(
            "SELECT DISTINCT origin FROM origins WHERE run_pk = ? AND family != 'run'",
            (run["run_pk"],))}
        return "mixed" if len(ways) > 1 else next(iter(ways), HTTP)

    def _provenance(self, run: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Every group of readings, each way it came, since when and why."""
        return [dict(r) for r in self.db.execute(
            "SELECT family, origin, reason, MIN(since_ms) AS since_ms, COUNT(*) AS assets, "
            "SUM(superseded) AS superseded FROM origins WHERE run_pk = ? "
            "GROUP BY family, origin, reason ORDER BY since_ms, family LIMIT 100",
            (run["run_pk"],))]

    def runs(self, *, limit: Optional[str] = None, cursor: Optional[str] = None,
             source: Optional[str] = None, profile: Optional[str] = None,
             state: Optional[str] = None, engine: Optional[str] = None) -> Dict[str, Any]:
        count = whole(limit, "limit", 30, 1, MAX_PAGE)
        where, args = ["1 = 1"], []
        for column, value in (("source_kind", one_of(source, SOURCES, "source")),
                              ("state", one_of(state, RUN_STATES, "state"))):
            if value:
                where.append(f"{column} = ?")
                args.append(value)
        for column, value in (("profile", profile), ("engine", engine)):
            if value:
                if not _ASSET.fullmatch(value):
                    raise BadQuery(f"{column} is not valid")
                where.append(f"{column} = ?")
                args.append(value)
        after = page_cursor(cursor)
        if after:
            where.append("(COALESCE(started_ms, first_seen_ms), run_id) < (?, ?)")
            args.extend(after)
        rows = [dict(r) for r in self.db.execute(
            f"SELECT * FROM runs WHERE {' AND '.join(where)} "
            "ORDER BY COALESCE(started_ms, first_seen_ms) DESC, run_id DESC LIMIT ?",
            (*args, count + 1))]
        out = []
        for run in rows[:count]:
            item = self.describe_run(run)
            stored = self.db.execute("SELECT body FROM summaries WHERE run_pk = ?",
                                     (run["run_pk"],)).fetchone()
            if stored:
                body = json.loads(stored["body"])
                item["headline"] = body["headline"]
                item["coverage"] = {k: body["coverage"][k] for k in ("pct", "status")}
            item["alerts"] = self._alert_counts(*self._alerts_of(run))
            out.append(item)
        more = len(rows) > count
        last = rows[count - 1] if more else None
        return {"runs": out, "next_cursor": (
            f"{last['started_ms'] or last['first_seen_ms']}:{last['run_id']}" if last else None)}

    @staticmethod
    def _alerts_of(run: Dict[str, Any]) -> Tuple[str, List[Any]]:
        """The alerts that matter to a run: its own, and the failures of services
        that overlap it.  Those belong to no run; one that began in the run
        before and went on into this one is stored under that run."""
        start, end = summary.run_bounds(run)
        return ("(run_id = ? OR (first_ms <= ? AND last_ms >= ? "
                "AND (run_id IS NULL OR of_a_service(rule))))",
                [run["run_id"], end if run["state"] == "closed" and end else 2 ** 62, start or 0])

    def _alert_counts(self, where: str, args: Sequence[Any]) -> Dict[str, Any]:
        """``open`` and ``resolved`` count everything; a note ("info") is no
        alarm, so the same alerts are also counted by severity.  Once for all of
        them and once for each place where alerts are shown."""
        def empty() -> Dict[str, Any]:
            return {"open": 0, "resolved": 0,
                    "open_by_severity": {name: 0 for name in SEVERITIES},
                    "by_severity": {name: 0 for name in SEVERITIES}}
        out = empty()
        out["by_destination"] = {name: empty() for name in rules.DESTINATIONS}
        out["by_rule"] = {}
        for place, rule, state, severity, count in self.db.execute(
                "SELECT shown_in(rule, category), rule, state, severity, COUNT(*) FROM alerts "
                f"WHERE {where} GROUP BY 1, 2, 3, 4", tuple(args)):
            out["by_rule"][rule] = out["by_rule"].get(rule, 0) + count
            for part in (out, out["by_destination"][place]):
                part[state] += count
                for name in ("by_severity", *(["open_by_severity"] if state == "open" else [])):
                    part[name][severity] = part[name].get(severity, 0) + count
        return out

    def _reliability(self, run: Dict[str, Any], body: Dict[str, Any],
                     notes: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
        """Whether the figures and charts of a run can be read as they stand, and
        if not, why.  The details are for the Diagnostics tab."""
        told = [note for note in notes
                if note["level"] == "warning" and note["destination"] != rules.ANALYTICS]
        why = [note["text"] for note in told]
        gaps = [g for g in body["coverage"].get("gaps") or [] if g["reason"] != "held"]
        if gaps:
            why.append(f"{len(gaps)} gap{'s' if len(gaps) > 1 else ''} in the readings.")
        where, args = self._alerts_of(run)
        for rule, category in self.db.execute(
                f"SELECT DISTINCT rule, category FROM alerts WHERE {where} AND severity != 'info' "
                "ORDER BY rule", tuple(args)):
            if rules.casts_doubt(rule, category) and rule not in {note["rule"] for note in told}:
                known = rules.BY_ID.get(rule)
                why.append(f"{known.title if known else rule}.")
        if run["state"] != "closed":
            why.extend(self._service_doubts())
        return {"complete": not why, "reasons": why[:8]}

    def _losses(self, run: Dict[str, Any]) -> Dict[str, Any]:
        """What was written down about missing readings while the run went on:
        whose, when, and which numbers of messages never came."""
        start, end = summary.run_bounds(run)
        until = end if run["state"] == "closed" and end else 2 ** 62
        where = ("reason != 'held' AND (run_id = ? OR (run_id IS NULL AND start_ms <= ? "
                 "AND (end_ms IS NULL OR end_ms >= ?)))")
        args = (run["run_id"], until, start or 0)
        rows = [{**dict(r), "destination": rules.DATA_QUALITY if r["scope"] == "device"
                 else rules.COMMUNICATION} for r in self.db.execute(
            "SELECT scope, asset_id, reason, start_ms, end_ms, farm_start, farm_end, detail "
            f"FROM gaps WHERE {where} ORDER BY start_ms DESC, gap_id DESC LIMIT 60", args)]
        return {"count": self.db.execute(f"SELECT COUNT(*) FROM gaps WHERE {where}",
                                         args).fetchone()[0], "newest": rows}

    def _service_doubts(self) -> List[str]:
        """What keeps new readings, or a verdict on them, from a day that is running."""
        status = read_meta(self.db, "collector_status") or {}
        beat = read_meta(self.db, "collector_heartbeat_ms")
        if beat is None or self._now() * 1000 - beat >= COLLECTOR_FRESH_S * 1000:
            return ["The history service does not report, so nothing new is being recorded."]
        out = []
        if (status.get("broker") or {}).get("reachable") is False:
            out.append("The context broker does not answer, so nothing new arrives.")
        failed = [f.get("title") or rule for rule, f in
                  ((status.get("rules") or {}).get("failures") or {}).items()
                  if rules.destination(rule) == rules.ANALYTICS]
        out.extend(f'The rule "{title}" stopped with an error and watches nothing.'
                   for title in failed)
        return out

    # ---------------------------------------------------------------- summary --
    def summary(self, run_id: Optional[str]) -> Dict[str, Any]:
        run = self._run_row(run_id)
        stored = self.db.execute("SELECT * FROM summaries WHERE run_pk = ?",
                                 (run["run_pk"],)).fetchone()
        if stored and (run["finalized"] or run["raw_expired_ms"] is not None):
            body, computed = json.loads(stored["body"]), stored["computed_ms"]
        else:
            body, computed = summary.summarise(self.db, run), int(self._now() * 1000)
        notes = summary.placed(body["data_quality"])
        return {"run": self.describe_run(run, config=True), "computed_ms": computed,
                "final": bool(run["finalized"]),
                "alerts": self._alert_counts(*self._alerts_of(run)),
                "reliability": self._reliability(run, body, notes), "losses": self._losses(run),
                "provenance": self._provenance(run), **body, "data_quality": notes}

    def compare(self, first: Optional[str], second: Optional[str]) -> Dict[str, Any]:
        if not first or not second or first == second:
            raise BadQuery("two different runs are needed: run_id and with")
        sides = [self.summary(first), self.summary(second)]
        return {"runs": sides, **comparability(*sides)}

    # ----------------------------------------------------------------- series --
    def series(self, run_id: Optional[str], *, metric: Optional[str] = None,
               asset_id: Optional[str] = None, start: Optional[str] = None,
               end: Optional[str] = None, clock: Optional[str] = None,
               max_points: Optional[str] = None) -> Dict[str, Any]:
        run = self._run_row(run_id)
        clock = self._clock(run, clock)
        points = whole(max_points, "max_points", DEFAULT_POINTS, 4, MAX_POINTS)
        low, high = moment(start, clock, "start"), moment(end, clock, "end")
        if low is not None and high is not None and high < low:
            raise BadQuery("end is before start")
        names = many_of(metric, catalog.BY_NAME, "metric")
        if not names:
            raise BadQuery("metric is required")
        assets = assets_of(asset_id)
        rows = [r for r in self.db.execute(
            "SELECT series_id, metric, asset_id FROM series WHERE run_pk = ? "
            "ORDER BY metric, asset_id", (run["run_pk"],))
            if r["metric"] in names and (not assets or r["asset_id"] in assets)]
        if len(rows) > MAX_SERIES:
            raise BadQuery(f"more than {MAX_SERIES} series; name fewer metrics or assets")
        out = [self._one_series(run, r, clock, low, high, points) for r in rows]
        found = {s["metric"] for s in out}
        return {"run": self.describe_run(run), "clock": clock,
                "range": {"start": low, "end": high}, "series": out,
                "missing": [n for n in names if n not in found]}

    def _clock(self, run: Dict[str, Any], clock: Optional[str]) -> str:
        chosen = one_of(clock, ("farm", "utc"), "clock")
        if run["time_base"] != "farm":
            if chosen == "farm":
                raise BadQuery("this run has no farm clock; use clock=utc")
            return "utc"
        return chosen or "farm"

    def _samples(self, run: Dict[str, Any], series_id: int, kind: str, clock: str,
                 low: Optional[float], high: Optional[float]
                 ) -> Tuple[List[kpis.Sample], str]:
        """The stored samples in range, or what is left of them once expired."""
        if run["raw_expired_ms"] is not None and kind in ("gauge", "counter"):
            rows = []
            for r in self.db.execute("SELECT * FROM rollups WHERE series_id = ? ORDER BY bucket",
                                     (series_id,)):
                kept = {r["ms_first"]: (r["ms_first"], r["farm_first"], r["vfirst"], 0),
                        r["ms_min"]: (r["ms_min"], r["farm_min"], r["vmin"], 0),
                        r["ms_max"]: (r["ms_max"], r["farm_max"], r["vmax"], 0),
                        r["ms_last"]: (r["ms_last"], r["farm_last"], r["vlast"], 0)}
                rows.extend(kept[ms] for ms in sorted(kept))
            width = kpis.ROLLUP_MINUTES[run["time_base"]]
            resolution = f"{width:g}-minute extremes"
        elif clock == "utc":
            return load_samples(self.db, series_id, None if low is None else int(low),
                                None if high is None else int(high)), "samples"
        else:
            rows, resolution = load_samples(self.db, series_id), "samples"
        index = 1 if clock == "farm" else 0
        if low is not None or high is not None:
            rows = [r for r in rows if r[index] is not None
                    and (low is None or r[index] >= low) and (high is None or r[index] <= high)]
        return rows, resolution

    def _one_series(self, run: Dict[str, Any], row: sqlite3.Row, clock: str,
                    low: Optional[float], high: Optional[float], points: int) -> Dict[str, Any]:
        metric = catalog.BY_NAME[row["metric"]]
        samples, resolution = self._samples(run, row["series_id"], metric.kind, clock, low, high)
        limit = kpis.gap_limit_ms(run["time_base"], run["mirror_period_s"], samples)
        if resolution != "samples":
            limit = max(limit, int(2.5 * kpis.ROLLUP_MINUTES[run["time_base"]] * 60_000))
        held = [(r[0], r[1] or 2 ** 62) for r in self.db.execute(
            "SELECT start_ms, end_ms FROM gaps WHERE run_id = ? AND reason = 'held'",
            (run["run_id"],))]
        seen = kpis.integrate(samples, kpis.Timeline(farm_clock=False, max_gap_ms=limit, held=held))
        span = samples[-1][0] - samples[0][0] if len(samples) > 1 else 0
        out: Dict[str, Any] = {
            **metric.describe(), "asset_id": row["asset_id"], "count": len(samples),
            "resolution": resolution, "coverage_pct": (
                round(100.0 * seen.covered_ms / span, 1) if span > 0 else None),
            "origins": self._counted_by_origin(run, row["series_id"], metric.kind),
            "gaps": [{**g, "reason": summary.gap_reason(self.db, run["run_id"], g["start_ms"],
                                                        g["end_ms"], row["asset_id"])}
                     for g in kpis.find_gaps(samples, limit)[:200]],
            "quality": {name: sum(1 for s in samples if s[3] & bit) for name, bit in (
                ("late", LATE), ("reconciled", RECONCILED), ("final", FINAL))}}
        if metric.kind in ("state", "flag"):
            spans = kpis.state_spans(samples, limit)
            names = labels_of(self.db, (s["value"] for s in spans)) if metric.kind == "state" \
                else {0: False, 1: True}
            out["spans"] = [{**s, "value": names.get(int(s["value"]))} for s in spans[:points]]
            out["truncated"] = len(spans) > points
        else:
            index = 1 if clock == "farm" else 0
            kept = kpis.downsample(samples, points, lambda s: s[index])
            out.update(ms=[s[0] for s in kept], farm=[s[1] for s in kept],
                       value=[s[2] for s in kept], downsampled=len(kept) < len(samples))
        return out

    def _counted_by_origin(self, run: Dict[str, Any], series_id: int, kind: str
                           ) -> Dict[str, int]:
        """How many readings of a series came which way.  Of a run whose
        samples have expired the summaries still say it, as far as they were
        told (``unknown``: summarised before that was counted)."""
        if run["raw_expired_ms"] is not None and kind in ("gauge", "counter"):
            dds, counted, unknown = self.db.execute(
                "SELECT COALESCE(SUM(n_dds), 0), "
                "COALESCE(SUM(CASE WHEN n_dds IS NOT NULL THEN n END), 0), "
                "COALESCE(SUM(CASE WHEN n_dds IS NULL THEN n END), 0) "
                "FROM rollups WHERE series_id = ?", (series_id,)).fetchone()
            ways = {DDS: dds, HTTP: counted - dds, UNKNOWN_ORIGIN: unknown}
        else:
            dds, everything, last = self.db.execute(
                "SELECT COALESCE(SUM(source != 0), 0), COUNT(*), "
                "COALESCE(SUM(source = 0 AND quality & ? != 0), 0) "
                "FROM samples WHERE series_id = ?", (FINAL, series_id)).fetchone()
            ways = {DDS: dds, HTTP: everything - dds}
            closing = self._closing_origin(run) if last else HTTP
            if closing != HTTP:         # they came the way their record came
                ways[HTTP] -= last
                ways[closing] = ways.get(closing, 0) + last
        return {name: count for name, count in ways.items() if count}

    def _closing_origin(self, run: Dict[str, Any]) -> str:
        """The way the record came that a run was closed with.  Its last
        readings are in it; they were once stored without their source."""
        row = self.db.execute(
            "SELECT origin FROM events WHERE run_id = ? AND kind = 'run.closed' "
            "ORDER BY ms DESC, seq DESC LIMIT 1", (run["run_id"],)).fetchone()
        return row[0] if row is not None and row[0] in (HTTP, DDS) else UNKNOWN_ORIGIN

    def _summarised_origins(self, series_id: int) -> Dict[int, str]:
        """For a series of which only summaries are left: the way of each moment
        they kept.  Where a quarter of an hour had samples of both ways, which of
        them these were is no longer known (``mixed``)."""
        out: Dict[int, str] = {}
        for r in self.db.execute("SELECT n, n_dds, ms_first, ms_min, ms_max, ms_last "
                                 "FROM rollups WHERE series_id = ?", (series_id,)):
            way = rollup_origin(r["n"], r["n_dds"])
            for name in ("ms_first", "ms_min", "ms_max", "ms_last"):
                out[r[name]] = way
        return out

    # ------------------------------------------------------- events and alerts --
    def events(self, run_id: Optional[str], *, kind: Optional[str] = None,
               subject: Optional[str] = None, asset_id: Optional[str] = None,
               limit: Optional[str] = None, cursor: Optional[str] = None) -> Dict[str, Any]:
        run = self._run_row(run_id)
        count = whole(limit, "limit", 200, 1, 1000)
        where, args = ["run_id = ?"], [run["run_id"]]
        prefix = one_of(kind, ("task", "run"), "kind")
        if prefix:
            where.append("kind LIKE ?")
            args.append(f"{prefix}.%")
        for column, value in (("subject", subject), ("tractor_id", asset_id)):
            if value:
                if not _ASSET.fullmatch(value):
                    raise BadQuery(f"{column} is not valid")
                where.append(f"{column} = ?")
                args.append(value)
        after = page_cursor(cursor)
        if after:
            where.append("(ms, event_id) > (?, ?)")
            args.extend(after)
        rows = [dict(r) for r in self.db.execute(
            f"SELECT * FROM events WHERE {' AND '.join(where)} ORDER BY ms, event_id LIMIT ?",
            (*args, count + 1))]
        out = [{**{k: r[k] for k in ("event_id", "kind", "ms", "farm", "subject", "tractor_id",
                                     "seq", "stream_id", "received_ms", "origin")},
                "data": json.loads(r["data"]) if r["data"] else {},
                # The parts that have not arrived: an event too large for one
                # ROS 2 text is here as its outline until its record comes.
                "missing": _missing(r["incomplete"])} for r in rows[:count]]
        for event in out:
            event["data"].pop("final", None)            # stored as samples already
        last = out[-1] if len(rows) > count else None
        return {"run": self.describe_run(run), "events": out,
                "next_cursor": f"{last['ms']}:{last['event_id']}" if last else None}

    def alerts(self, run_id: Optional[str] = None, *, state: Optional[str] = None,
               severity: Optional[str] = None, category: Optional[str] = None,
               destination: Optional[str] = None, asset_id: Optional[str] = None,
               tractor: Optional[str] = None, alert_id: Optional[str] = None,
               order: Optional[str] = None, limit: Optional[str] = None,
               cursor: Optional[str] = None) -> Dict[str, Any]:
        """Alerts of one run, or -- without a run -- of the services themselves
        and every run, newest first; with ``order=open_first`` those still open
        before all others.

        ``counts`` is about everything the run, the place and the equipment
        select, whatever the state, the severity and the page."""
        count = whole(limit, "limit", 100, 1, MAX_PAGE)
        open_first = one_of(order, ("newest", "open_first"), "order") == "open_first"
        where, args = ["1 = 1"], []

        def only(column: str, values: Sequence[str]) -> None:
            if values:
                where.append(f"{column} IN ({','.join('?' * len(values))})")
                args.extend(values)

        run = self._run_row(run_id) if run_id else None
        if run:
            mine, bound = self._alerts_of(run)
            where.append(mine)
            args.extend(bound)
        only("category", many_of(category, CATEGORIES, "category"))
        only("shown_in(rule, category)", many_of(destination, rules.DESTINATIONS, "destination"))
        about = "(SELECT value FROM json_each(COALESCE(related, json_array(asset_id))))"
        assets = assets_of(asset_id)
        if assets:
            where.append(f"EXISTS (SELECT 1 FROM {about} WHERE value IN "
                         f"({','.join('?' * len(assets))}))")
            args.extend(assets)
        if tractor:
            self._concerning(run, tractor, about, where, args)
        counts = self._alert_counts(" AND ".join(where), args)
        only("state", many_of(state, ALERT_STATES, "state"))
        only("severity", many_of(severity, SEVERITIES, "severity"))
        only("alert_id", ids_of(alert_id))
        after = page_cursor(cursor, open_first)
        place = "(state = 'open'), first_ms, alert_id" if open_first else "first_ms, alert_id"
        if after:
            where.append(f"({place}) < ({','.join('?' * len(after))})")
            args.extend(after)
        rows = [dict(r) for r in self.db.execute(
            f"SELECT *, shown_in(rule, category) AS destination FROM alerts "
            f"WHERE {' AND '.join(where)} "
            f"ORDER BY {place.replace(',', ' DESC,')} DESC LIMIT ?", (*args, count + 1))]
        out = []
        for row in rows[:count]:
            row["evidence"] = json.loads(row["evidence"]) if row["evidence"] else {}
            row["limits"] = json.loads(row["limits"]) if row["limits"] else {}
            row["related"] = json.loads(row["related"]) if row["related"] else [row["asset_id"]]
            if row["detected_ms"] is not None:
                row["seconds_to_detect"] = round((row["detected_ms"] - row["first_ms"]) / 1000.0, 1)
            known = rules.BY_ID.get(row["rule"])
            # As the rule was understood when it raised this alert.
            texts = known.explain(row["rule_version"]) if known else {
                "title": row["rule"], "meaning": "", "causes": [], "checks": [], "metrics": []}
            row["rule_title"] = texts.pop("title")
            row.update(texts)
            out.append(row)
        last = out[-1] if len(rows) > count else None
        group = f"{int(last['state'] == 'open')}:" if last and open_first else ""
        return {"run": self.describe_run(run) if run else None, "alerts": out, "counts": counts,
                "next_cursor": f"{group}{last['first_ms']}:{last['alert_id']}" if last else None}

    def _concerning(self, run: Optional[Dict[str, Any]], tractor: str, about: str,
                    where: List[str], args: List[Any]) -> None:
        """What one tractor's view shows: everything about it, and everything
        that is about no tractor in particular."""
        name, = assets_of(tractor) or [""]
        others = [t for t in self._tractors_of(run) if t != name] if run else []
        where.append(f"(EXISTS (SELECT 1 FROM {about} WHERE value = ?) OR NOT EXISTS "
                     f"(SELECT 1 FROM {about} WHERE value IN ({','.join('?' * len(others))})))")
        args.extend([name, *others])

    def _tractors_of(self, run: Dict[str, Any]) -> List[str]:
        config = json.loads(run["config"]) if run["config"] else {}
        seen = self.db.execute(
            "SELECT DISTINCT asset_id FROM series WHERE run_pk = ? AND metric IN "
            "('tractor.soc_pct', 'motion.distance_m', 'telemetry.soc_pct')", (run["run_pk"],))
        return sorted({str(t) for t in config.get("tractors") or []} | {r[0] for r in seen})

    # ----------------------------------------------------------------- health --
    def health(self) -> Dict[str, Any]:
        now = int(self._now() * 1000)
        status = read_meta(self.db, "collector_status") or {}
        beat = read_meta(self.db, "collector_heartbeat_ms")
        fresh = beat is not None and now - beat < COLLECTOR_FRESH_S * 1000
        first, last = self.db.execute(
            "SELECT MIN(COALESCE(started_ms, first_seen_ms)), MAX(last_ms) FROM runs").fetchone()
        streams = [dict(r) for r in self.db.execute(
            "SELECT stream_id, first_seq, delivered_seq, last_seq, lost, durable, updated_ms "
            "FROM streams ORDER BY updated_ms DESC LIMIT 5")]
        counts = {"runs": self.db.execute("SELECT COUNT(*) FROM runs").fetchone()[0],
                  "events": self.db.execute("SELECT COUNT(*) FROM events").fetchone()[0]}
        page = self.db.execute("PRAGMA page_size").fetchone()[0]
        pages = self.db.execute("PRAGMA page_count").fetchone()[0]
        return {
            "now_ms": now, "history_started_ms": read_meta(self.db, "history_started_ms"),
            "first_run_ms": first, "last_observation_ms": last,
            "collector": {"running": fresh, "heartbeat_ms": beat,
                          "age_s": round((now - beat) / 1000.0, 1) if beat else None, **status},
            "streams": streams, "counts": counts, "database_bytes": page * pages,
            "dds_sources": [dict(r) for r in self.db.execute(
                "SELECT topic, stream, kind, participant, first_seq, last_seq, received, duplicates, "
                "missing, withheld, first_ms, last_ms FROM sources ORDER BY last_ms DESC LIMIT 40")],
            "gaps": [dict(r) for r in self.db.execute(
                "SELECT scope, asset_id, run_id, start_ms, end_ms, reason, detail FROM gaps "
                "ORDER BY start_ms DESC LIMIT 30")],
            "database_schema": SCHEMA_VERSION}

    # ----------------------------------------------------------------- export --
    def export(self, run_id: Optional[str], *, what: Optional[str] = None,
               fmt: Optional[str] = None, metric: Optional[str] = None,
               asset_id: Optional[str] = None, start: Optional[str] = None,
               end: Optional[str] = None, clock: Optional[str] = None
               ) -> Tuple[str, str, Iterator[str]]:
        """``(filename, media type, chunks)``.  Every check happens before the
        first chunk, so a bad request is refused and never half delivered."""
        run = self._run_row(run_id)
        what = one_of(what, ("samples", "events", "alerts", "summary"), "what") or "samples"
        fmt = one_of(fmt, ("csv", "json"), "format") or "csv"
        clock = self._clock(run, clock)
        if what == "samples":
            low, high = moment(start, clock, "start"), moment(end, clock, "end")
            names = many_of(metric, catalog.BY_NAME, "metric")
            assets = assets_of(asset_id)
            chosen = [r for r in self.db.execute(
                "SELECT series_id, metric, asset_id FROM series WHERE run_pk = ? "
                "ORDER BY metric, asset_id", (run["run_pk"],))
                if r["metric"] in catalog.BY_NAME and (not names or r["metric"] in names)
                and (not assets or r["asset_id"] in assets)]
            total = sum(self.db.execute("SELECT COUNT(*) FROM samples WHERE series_id = ?",
                                        (r["series_id"],)).fetchone()[0] for r in chosen)
            if total > MAX_EXPORT_ROWS:
                raise BadQuery(f"{total} rows; name metrics or assets to stay below "
                               f"{MAX_EXPORT_ROWS}")
            columns, rows = SAMPLE_COLUMNS, self._sample_rows(run, chosen, clock, low, high)
        elif what == "events":
            columns, rows = EVENT_COLUMNS, self._event_rows(run)
        elif what == "alerts":
            columns, rows = ALERT_COLUMNS, self._alert_rows(run)
        else:
            body = self.summary(run["run_id"])
            if fmt == "json":
                return (f"harvest_run_{run['run_id'][:8]}_summary.json", "application/json",
                        iter([json.dumps({"schema": SCHEMA, **body}, ensure_ascii=False)]))
            columns, rows = SUMMARY_COLUMNS, iter(summary_rows(body))
        name = f"harvest_run_{run['run_id'][:8]}_{what}.{fmt}"
        if fmt == "csv":
            return name, "text/csv; charset=utf-8", _csv(columns, rows)
        head = {"schema": SCHEMA, "run": self.describe_run(run, config=True), "what": what,
                "columns": list(columns)}
        return name, "application/json", _json_rows(head, rows)

    def _sample_rows(self, run: Dict[str, Any], chosen: Sequence[sqlite3.Row], clock: str,
                     low: Optional[float], high: Optional[float]) -> Iterator[Tuple[Any, ...]]:
        streams = {r["source_id"]: r["stream"] for r in self.db.execute(
            "SELECT source_id, stream FROM sources")}
        closing: Optional[str] = None
        for row in chosen:
            metric = catalog.BY_NAME[row["metric"]]
            samples, resolution = self._samples(run, row["series_id"], metric.kind, clock,
                                                low, high)
            names = labels_of(self.db, (s[2] for s in samples)) if metric.kind == "state" else {}
            raw = resolution == "samples"
            # Which message brought each: in the order load_samples() has them.
            messages = iter(self.db.execute(
                "SELECT ms, source, seq FROM samples WHERE series_id = ? ORDER BY ms, source, seq",
                (row["series_id"],))) if raw else iter(())
            kept = {} if raw else self._summarised_origins(row["series_id"])
            for ms, farm, value, quality in samples:
                # None: not looked up, which is not the same as "the mirror".
                source: Optional[int] = None
                seq = 0
                for at, found, number in messages:
                    if at == ms:
                        source, seq = found, number
                        break
                if not raw:
                    way = kept.get(ms, UNKNOWN_ORIGIN)
                elif source is None:
                    way = UNKNOWN_ORIGIN
                elif source:
                    way = DDS
                elif quality & FINAL:
                    # Stored without a source: by the mirror's record, or by an
                    # earlier version whatever the way.  The record says which.
                    if closing is None:
                        closing = self._closing_origin(run)
                    way = closing
                else:
                    way = HTTP
                shown: Any = names.get(int(value)) if metric.kind == "state" \
                    else bool(value) if metric.kind == "flag" else value
                yield (run["run_id"], row["asset_id"], metric.name, metric.unit, iso(ms), farm,
                       shown, quality_name(quality) if raw else "summarised",
                       metric.entity_type, metric.attribute, way,
                       streams.get(source) if source else None, seq or None)

    def _event_rows(self, run: Dict[str, Any]) -> Iterator[Tuple[Any, ...]]:
        for r in self.db.execute("SELECT * FROM events WHERE run_id = ? ORDER BY ms, seq",
                                 (run["run_id"],)):
            data = json.loads(r["data"]) if r["data"] else {}
            data.pop("final", None)
            yield (r["run_id"], r["event_id"], r["seq"], r["kind"], iso(r["ms"]), r["farm"],
                   r["subject"], r["tractor_id"], json.dumps(data, sort_keys=True), r["origin"],
                   " ".join(_missing(r["incomplete"])))

    def _alert_rows(self, run: Dict[str, Any]) -> Iterator[Tuple[Any, ...]]:
        for r in self.db.execute("SELECT * FROM alerts WHERE run_id = ? ORDER BY first_ms",
                                 (run["run_id"],)):
            yield (r["run_id"], r["alert_id"], r["rule"], r["rule_version"], r["category"],
                   r["severity"], r["asset_id"], r["state"], iso(r["first_ms"]), iso(r["last_ms"]),
                   r["first_farm"], r["last_farm"], r["occurrences"], r["title"], r["detail"],
                   r["evidence"], r["limits"], iso(r["detected_ms"]), r["detected_farm"])


# --------------------------------------------------------------------------- #
#  Comparing two runs
# --------------------------------------------------------------------------- #
#: What must agree for two runs' figures to mean the same, and why.
_COMPARED = (
    ("profile", "Farm profile", True), ("tractors", "Tractors", True),
    ("chargers", "Charger ratings (kW)", True), ("loads", "Farm loads (kW)", True),
    ("grid_cap_kw", "Grid cap (kW)", True), ("off_grid", "Off-grid", True),
    ("pv_peak_kw", "PV peak (kW)", True), ("storage_kwh", "Storage (kWh)", True),
    ("battery_capacity_kwh", "Battery capacity (kWh)", True),
    ("energy_model", "Battery energy model", True), ("tariffs", "Tariffs", True),
    ("task_set", "Task set", True), ("tasks_total", "Number of tasks", True),
    ("task_seed", "Task seed", False), ("farm_minutes_per_s", "Farm minutes per second", False),
    ("engine", "Engine", False), ("source_kind", "Source", True),
)


#: Levels further apart than this are another start; so are other hours.
START_SOC_PCT, START_CLOCK_MIN = 2.0, 15.0
#: Energy left in the batteries matters above this share of the larger import.
STORED_SHARE, STORED_MIN_KWH = 0.02, 1.0


def _first_levels(side: Dict[str, Any]) -> Dict[str, float]:
    levels = {t["asset_id"]: (t.get("soc") or {}).get("start_pct") for t in side["tractors"]}
    return {name: level for name, level in levels.items() if level is not None}


def _hours(run: Dict[str, Any]) -> Optional[str]:
    ends = [run.get("farm_start"), run.get("farm_end")]
    if run.get("time_base") != "farm" or None in ends:
        return None
    return " to ".join(f"{int(m) // 60:02d}:{int(m) % 60:02d}" for m in ends)


def _stored_kwh(side: Dict[str, Any]) -> Optional[float]:
    """How much more energy the batteries of the farm held at the end."""
    changes = [(t.get("battery_change_kwh") or {}).get("value") for t in side["tractors"]]
    changes.append(((side["grid"] or {}).get("storage_change_kwh") or {}).get("value"))
    known = [c for c in changes if c is not None]
    return round(sum(known), 1) if known else None


def _observed_conditions(a: Dict[str, Any], b: Dict[str, Any]) -> List[Dict[str, Any]]:
    """What no configuration says and matters as much: a day that begins with
    full batteries, or covers fewer hours, imports less whatever it did."""
    out = []
    levels = _first_levels(a), _first_levels(b)
    if any(abs(level - levels[1][name]) > START_SOC_PCT
           for name, level in levels[0].items() if name in levels[1]):
        out.append({"field": "soc_start", "label": "Battery level at the start (%)",
                    "a": levels[0], "b": levels[1], "decisive": True})
    hours = _hours(a["run"]), _hours(b["run"])
    if None not in hours and any(abs(a["run"][end] - b["run"][end]) > START_CLOCK_MIN
                                 for end in ("farm_start", "farm_end")):
        out.append({"field": "hours", "label": "Hours of the day", "a": hours[0], "b": hours[1],
                    "decisive": True})
    return out


def comparability(a: Dict[str, Any], b: Dict[str, Any]) -> Dict[str, Any]:
    """What differs between two runs, and whether one may be called better.

    A run is never ranked above another because it did less: with different
    conditions, incomplete work or poor coverage the figures stand side by side
    and no verdict is given.
    """
    def value(side: Dict[str, Any], key: str) -> Any:
        run = side["run"]
        return run[key] if key in ("profile", "engine", "source_kind") else run["config"].get(key)

    differences = [{"field": key, "label": label, "a": value(a, key), "b": value(b, key),
                    "decisive": decisive}
                   for key, label, decisive in _COMPARED if value(a, key) != value(b, key)]
    differences += _observed_conditions(a, b)
    decisive = [d["label"].partition(" (")[0].lower() for d in differences if d["decisive"]]
    reasons = [f"Different conditions: {', '.join(decisive)}."] if decisive else []
    for name, side in (("first", a), ("second", b)):
        coverage = side["coverage"]
        if coverage["pct"] is None or coverage["pct"] < 100.0 * kpis.COVERAGE_GOOD:
            reasons.append(f"The {name} run was not observed well enough "
                           f"({coverage['pct'] if coverage['pct'] is not None else 0:g} %).")
        if side["run"]["state"] != "closed":
            reasons.append(f"The {name} run has not ended.")
    done = [(side["tasks"] or {}).get("completed") for side in (a, b)]
    if done[0] != done[1]:
        reasons.append("They completed a different number of tasks "
                       f"({done[0] if done[0] is not None else '-'} and "
                       f"{done[1] if done[1] is not None else '-'}).")
    stored = _stored_kwh(a), _stored_kwh(b)
    if None not in stored:
        bought = [((side["grid"] or {}).get("imported_kwh") or {}).get("value") or 0.0
                  for side in (a, b)]
        if abs(stored[0] - stored[1]) > max(STORED_MIN_KWH, STORED_SHARE * max(bought)):
            reasons.append("Part of the energy is still in the batteries: they ended "
                           + " and ".join(f"{kwh:+.1f} kWh" for kwh in stored)
                           + " against their start.")
    return {"differences": differences, "same_conditions": not any(
        d["decisive"] for d in differences), "rankable": not reasons, "reasons": reasons,
        "stored_kwh": list(stored)}


# --------------------------------------------------------------------------- #
#  Export formats
# --------------------------------------------------------------------------- #
SAMPLE_COLUMNS = ("run_id", "asset_id", "metric", "unit", "observed_utc", "farm_min", "value",
                  "quality", "entity_type", "attribute", "origin", "dds_stream", "dds_seq")
EVENT_COLUMNS = ("run_id", "event_id", "seq", "kind", "occurred_utc", "farm_min", "subject",
                 "tractor_id", "data", "origin", "missing")


def _missing(incomplete: Optional[str]) -> List[str]:
    """The parts of an event that never arrived (``events.incomplete``)."""
    try:
        parts = json.loads(incomplete).get("parts") if incomplete else None
    except (AttributeError, ValueError):
        parts = None
    return [str(p) for p in parts] if isinstance(parts, list) else (["data"] if incomplete else [])
ALERT_COLUMNS = ("run_id", "alert_id", "rule", "rule_version", "category", "severity", "asset_id",
                 "state", "first_utc", "last_utc", "first_farm_min", "last_farm_min",
                 "occurrences", "title", "detail", "evidence", "limits", "detected_utc",
                 "detected_farm_min")
SUMMARY_COLUMNS = ("section", "asset_id", "figure", "value", "unit", "status", "coverage_pct",
                   "method")


def rollup_origin(n: int, n_dds: Optional[int]) -> str:
    """The way a summary's samples came: one of the two, both, or not known."""
    if n_dds is None:
        return UNKNOWN_ORIGIN
    return DDS if n_dds >= n else HTTP if n_dds <= 0 else MIXED


def quality_name(bits: int) -> str:
    names = [name for name, bit in (("late", LATE), ("reconciled", RECONCILED), ("final", FINAL))
             if bits & bit]
    return "+".join(names) or "good"


def iso(ms: Optional[int]) -> Optional[str]:
    if ms is None:
        return None
    seconds, part = divmod(int(ms), 1000)
    return time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime(seconds)) + f".{part:03d}Z"


_FORMULA = ("=", "+", "-", "@", "\t", "\r", "\n")


def cell(value: Any) -> Any:
    """A CSV cell that a spreadsheet will not run.

    Text that starts like a formula gets a leading apostrophe, the usual sign
    for "this is text".  Numbers are numbers and stay as they are, negative
    ones included.  :func:`uncell` undoes it.
    """
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return repr(value)
    text = str(value)
    return "'" + text if text.startswith(_FORMULA) or text.startswith("'") else text


def uncell(text: str) -> str:
    """What :func:`cell` was given, for reading an export back."""
    return text[1:] if text.startswith("'") else text


def _csv(columns: Sequence[str], rows: Iterable[Sequence[Any]]) -> Iterator[str]:
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\r\n")
    writer.writerow(columns)
    for index, row in enumerate(rows):
        writer.writerow([cell(v) for v in row])
        if index % 500 == 499:
            yield buffer.getvalue()
            buffer.seek(0)
            buffer.truncate()
    yield buffer.getvalue()


def _json_rows(head: Dict[str, Any], rows: Iterable[Sequence[Any]]) -> Iterator[str]:
    yield json.dumps(head, ensure_ascii=False)[:-1] + ', "rows": ['
    part: List[str] = []
    started = False
    for row in rows:
        part.append(json.dumps(row, ensure_ascii=False))
        if len(part) == 500:
            yield ("," if started else "") + ",".join(part)
            started, part = True, []
    if part:
        yield ("," if started else "") + ",".join(part)
    yield "]}"


def summary_rows(body: Dict[str, Any]) -> List[Tuple[Any, ...]]:
    """The summary as a flat table: one row per figure."""
    out: List[Tuple[Any, ...]] = []

    def take(section: str, asset: Optional[str], name: str, item: Any) -> None:
        if isinstance(item, dict) and "status" in item and "value" in item:
            out.append((section, asset, name, item["value"], item.get("unit"), item["status"],
                        item.get("coverage_pct"), item.get("method")))
        elif isinstance(item, (int, float)) and not isinstance(item, bool):
            out.append((section, asset, name, item, None, "ok", None, None))

    out.append(("run", None, "coverage", body["coverage"]["pct"], "%",
                body["coverage"]["status"], None, "observed / run time"))
    for name, item in (body["grid"] or {}).items():
        take("grid", "grid", name, item)
    for section in ("tractors", "chargers", "loads"):
        for row in body[section]:
            for name, item in row.items():
                if name in ("activity_min", "soc") and isinstance(item, dict):
                    for key, number in item.items():
                        out.append((section, row["asset_id"], f"{name}.{key}", number,
                                    "min" if name == "activity_min" else "%", "ok",
                                    row.get("coverage_pct"), None))
                elif name != "asset_id":
                    take(section, row["asset_id"], name, item)
    for name, item in (body["tasks"] or {}).items():
        take("tasks", None, name, item)
    return out


__all__ = ["ALERT_COLUMNS", "BadQuery", "EVENT_COLUMNS", "History", "MAX_EXPORT_ROWS",
           "MAX_POINTS", "MAX_SERIES", "NotFound", "SAMPLE_COLUMNS", "SCHEMA", "cell",
           "comparability", "iso", "summary_rows", "uncell"]
