"""Run identity, and the durable outbox of task events, at their SOURCE.

WHY THIS EXISTS.  The FIWARE mirror is a sample of the farm every couple of
seconds, and the farm clock runs at 60x: a task can be assigned, driven to and
finished between two samples, two farm days carry the same date, and every run
has a ``tractor_1``.  Nothing downstream can repair that afterwards, so the two
facts history needs are produced here, where they happen:

* a RUN -- one farm day executed by one simulator session -- gets a UUID when
  the day really starts, and everything mirrored while it lasts carries it.
  Membership is stated by the producer, never inferred from a tractor id or a
  calendar date;
* every task transition becomes one numbered EVENT with a stable id, kept in a
  bounded outbox until the FIWARE sync has delivered it.  Delivering an event
  twice is harmless (same id), missing one is visible (a hole in the numbers).

A run ends when its simulator session ends, when a new day is started, or when
the farm clock passes midnight; each farm day is its own run.  While the day is
HELD (no simulator reporting) the run stays open but is marked held, and
nothing observed then counts as part of the day.

A DAY ENDS EVEN IF ITS WORK DOES NOT.  The scheduler lets tractors finish what
they have in hand before it starts the next day.  A tractor that cannot move
would keep that day open for ever.  Only the RECORD is cut there, never the
work: once midnight has passed and nothing in hand makes progress any more, the
run is closed with the reason ``work_unfinished`` and the list of what was left
undone, and a new run carries on from there (``continues``).  No task is
finished, missed, released or given to anybody else by this.

WHAT CAN STILL BE LOST.  Events are written to disk by a background thread, so
the scheduler never waits for a disk; an event is offered for delivery only
once it is on disk.  A crash therefore loses at most the events of the last
write (milliseconds).  Beyond ``max_events`` / ``max_age_s`` the oldest are
trimmed and COUNTED (``trimmed``); a consumer that had not read them sees the
hole in the numbers.  Without a state directory the outbox lives in memory and
says so (``durable: false``).

Standard library only.
"""
from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import threading
import time
import uuid
from collections import deque
from datetime import date, timedelta
from pathlib import Path
from typing import Any, Callable, Deque, Dict, Iterable, List, Optional, Tuple

from .simulators.battery import SOC_STEP_PCT

SCHEMA = "harvest-run/1"
OUTBOX_FILE = "outbox.sqlite3"
STATE_DIR_ENV = "HARVEST_STATE_DIR"

#: Retention of the outbox: whichever limit is reached first.  A farm day makes
#: a few dozen events (a few hundred on the larger default farm), so this is
#: days of disconnection, not minutes.
MAX_EVENTS = 5000
MAX_AGE_S = 7 * 86400.0

DAY_MIN = 1440.0
#: Work in hand after midnight keeps its day's record open as long as it makes
#: progress: a drive or a job that stood still for this long does not...
STANDSTILL_MIN = 60.0
#: ... and nothing does for longer than this (farm minutes).
OVERRUN_MIN = 360.0
#: Unfinished tasks named in a run's last event.
UNFINISHED_LISTED = 50
#: The states of a task that a tractor has in hand, and of one that is over.
IN_HAND, SETTLED = ("assigned", "active"), ("completed", "missed")

#: The task-event vocabulary, by the state a task moved INTO.
_KIND_BY_STATE = {
    "pending": "task.released", "assigned": "task.assigned", "active": "task.started",
    "completed": "task.completed", "deferred": "task.deferred", "missed": "task.missed",
}
EVENT_KINDS = tuple(sorted(set(_KIND_BY_STATE.values()) | {
    "task.reassigned", "run.started", "run.updated", "run.held", "run.resumed",
    "run.work_completed", "run.closed"}))
#: Besides those, a run holds what was noted in it (:meth:`RunRecorder.note`):
#: ``charging.<name>`` for what the charging policy did (charging.EVENTS).


class EventOutbox:
    """A bounded, numbered, durable queue of events awaiting delivery.

    One STREAM per process start: numbers run 1, 2, 3 ... within it, so a
    consumer can tell "nothing happened" from "something was lost".  Events of
    earlier streams stay on offer until retention removes them.
    """

    def __init__(self, path: Optional[Path] = None, *, max_events: int = MAX_EVENTS,
                 max_age_s: float = MAX_AGE_S, now: Callable[[], float] = time.time):
        self.stream_id = uuid.uuid4().hex
        self.max_events, self.max_age_s, self._now = int(max_events), float(max_age_s), now
        self._path = Path(path) if path else None
        self._cond = threading.Condition()
        self._events: Deque[Dict[str, Any]] = deque()
        self._unsaved: Deque[Dict[str, Any]] = deque()
        self._seq = 0
        self._saved_seq = 0              # of THIS stream; only these are on offer when durable
        self._trimmed = 0                # removed by retention, this process
        self._error = ""
        self._durable = False
        self._closing = False
        self._db: Optional[sqlite3.Connection] = None
        self._thread: Optional[threading.Thread] = None
        if self._path is not None:
            try:
                self._open()
                self._durable = True
            except (sqlite3.Error, OSError) as exc:
                self._error = f"{type(exc).__name__}: {exc}"
        if self._durable:
            self._thread = threading.Thread(target=self._write_loop, name="outbox-writer",
                                            daemon=True)
            self._thread.start()

    # -- storage ----------------------------------------------------------------
    def _open(self) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        db = sqlite3.connect(str(self._path), timeout=5.0, check_same_thread=False,
                             isolation_level=None)
        db.execute("PRAGMA journal_mode=WAL")
        db.execute("PRAGMA synchronous=FULL")
        db.execute("""CREATE TABLE IF NOT EXISTS outbox (
            pos INTEGER PRIMARY KEY AUTOINCREMENT, stream_id TEXT NOT NULL, seq INTEGER NOT NULL,
            ts REAL NOT NULL, body TEXT NOT NULL, UNIQUE (stream_id, seq))""")
        for (body,) in db.execute("SELECT body FROM outbox ORDER BY pos"):
            try:
                self._events.append(json.loads(body))
            except ValueError:
                continue
        self._db = db
        self._trim()

    def _write_loop(self) -> None:
        while True:
            with self._cond:
                while not self._unsaved and not self._closing:
                    self._cond.wait(1.0)
                batch = list(self._unsaved)
                if not batch and self._closing:
                    return
            if not batch:
                continue
            try:
                self._db.execute("BEGIN IMMEDIATE")
                self._db.executemany(
                    "INSERT OR IGNORE INTO outbox (stream_id, seq, ts, body) VALUES (?, ?, ?, ?)",
                    [(e["stream_id"], e["seq"], e["ts"], json.dumps(e, separators=(",", ":")))
                     for e in batch])
                self._db.execute(
                    "DELETE FROM outbox WHERE ts < ? OR pos <= "
                    "(SELECT MAX(pos) FROM outbox) - ?",
                    (self._now() - self.max_age_s, self.max_events))
                self._db.execute("COMMIT")
            except (sqlite3.Error, OSError) as exc:
                try:
                    self._db.execute("ROLLBACK")
                except sqlite3.Error:
                    pass
                with self._cond:
                    # The disk is unavailable: keep serving from memory, say so,
                    # and keep trying.  A new stream starts with the next process,
                    # so numbers served now can never be reused for other events.
                    self._error, self._durable = f"{type(exc).__name__}: {exc}", False
                    while len(self._unsaved) > self.max_events:
                        self._unsaved.popleft()
                    if self._closing:
                        return
                    self._cond.wait(2.0)
                continue
            with self._cond:
                for event in batch:
                    if self._unsaved and self._unsaved[0] is event:
                        self._unsaved.popleft()
                self._saved_seq = max(self._saved_seq, batch[-1]["seq"])
                self._error, self._durable = "", True
                self._cond.notify_all()

    def _trim(self) -> None:
        horizon = self._now() - self.max_age_s
        while self._events and (len(self._events) > self.max_events
                                or self._events[0].get("ts", 0.0) < horizon):
            self._events.popleft()
            self._trimmed += 1

    # -- use --------------------------------------------------------------------
    def append(self, kind: str, *, run_id: Optional[str], ts: Optional[float] = None,
               farm_min: Optional[float] = None, subject: Optional[str] = None,
               tractor_id: Optional[str] = None, data: Optional[Dict[str, Any]] = None
               ) -> Dict[str, Any]:
        """Record one event.  Never blocks on storage."""
        with self._cond:
            self._seq += 1
            event = {
                "event_id": f"{self.stream_id}-{self._seq}", "stream_id": self.stream_id,
                "seq": self._seq, "run_id": run_id, "kind": kind,
                "ts": round(ts if ts is not None else self._now(), 3),
                "farm_min": None if farm_min is None else round(float(farm_min), 2),
                "subject": subject, "tractor_id": tractor_id, "data": data or {},
            }
            self._events.append(event)
            if self._db is not None:
                self._unsaved.append(event)
            self._trim()
            self._cond.notify_all()
            return event

    def after(self, cursor: Optional[str] = None, limit: int = 200,
              last: Optional[int] = None) -> Dict[str, Any]:
        """The next events after ``cursor`` (an event id), oldest first.

        An unknown cursor -- the consumer is new, or what it saw has been
        trimmed -- starts from the oldest event still held: a repeat is
        harmless, a silent hole is not.  A consumer that only wants the present
        asks for the ``last`` few instead.
        """
        limit = max(1, min(int(limit), 1000))
        with self._cond:
            ready = [e for e in self._events
                     if e["stream_id"] != self.stream_id or self._db is None
                     or not self._durable or e["seq"] <= self._saved_seq]
            start, found = 0, False
            if cursor:
                for index in range(len(ready) - 1, -1, -1):
                    if ready[index]["event_id"] == cursor:
                        start, found = index + 1, True
                        break
            if not found and last is not None:
                start = max(0, len(ready) - last)
            page = ready[start:start + limit]
            return {
                "stream_id": self.stream_id, "last_seq": self._seq,
                "durable": self._durable, "error": self._error or None,
                "trimmed": self._trimmed, "retained": len(self._events),
                "retention": {"max_events": self.max_events, "max_age_s": self.max_age_s},
                "cursor_found": found, "more": len(ready) > start + limit,
                "events": [dict(e) for e in page],
            }

    def retained(self) -> List[Dict[str, Any]]:
        """Every event still held, oldest first (delivered or not)."""
        with self._cond:
            return [dict(e) for e in self._events]

    def flush(self, timeout_s: float = 5.0) -> bool:
        """Wait until everything appended so far is on disk (tests, shutdown)."""
        if self._db is None:
            return True
        deadline = time.monotonic() + timeout_s
        with self._cond:
            while self._unsaved and time.monotonic() < deadline:
                self._cond.wait(0.05)
            return not self._unsaved

    def close(self) -> None:
        self.flush(2.0)
        with self._cond:
            self._closing = True
            self._cond.notify_all()
        if self._thread is not None:
            self._thread.join(timeout=3.0)
        if self._db is not None:
            try:
                self._db.close()
            except sqlite3.Error:
                pass
            self._db = None


def outbox_from_env() -> EventOutbox:
    """The outbox under ``$HARVEST_STATE_DIR``, or one in memory without it."""
    root = os.environ.get(STATE_DIR_ENV, "").strip()
    return EventOutbox(Path(root) / OUTBOX_FILE if root else None)


# --------------------------------------------------------------------------- #
#  Configuration facts of a run (what "comparable" is decided on)
# --------------------------------------------------------------------------- #
def run_config(cfg: Dict[str, Any], tasks: Iterable[Any] = (),
               battery: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """The inputs that decide whether two runs may be compared.  Configured
    values, labelled as such wherever they are shown.

    ``battery``: ``energy_use`` of a simulated tractor, None when driving and work
    cost it nothing.  The device says itself which model it keeps and with which
    parameters: it reads its configuration at every start of an engine, HARVEST
    only when it starts.  A run from before that has no ``energy_model`` at all.

    ``energy_calibration`` is there only when a calibration of the consumption
    model has a say (energy_calibration.py): it changes a number, or it was
    written down and refused.  The numbers themselves are in ``energy_model``;
    this says where they come from and what was claimed for them.
    """
    from harvest_integrations.energy_calibration import Calibration, REFUSED   # noqa: PLC0415
    tasks = list(tasks)
    model = (cfg.get("tractors") or {}).get("model") or {}
    fleet = [t for t in (cfg.get("tractors") or {}).get("fleet") or [] if t.get("enabled", True)]
    settings = (cfg.get("integrations") or {}).get("fleet") or {}
    generation = cfg.get("task_generation") or {}
    task_rows = sorted(
        (str(t.task_id), round(float(t.location[0]), 1), round(float(t.location[1]), 1),
         int(t.duration_minutes), str(t.earliest_start)[11:16], str(t.latest_finish)[11:16])
        for t in tasks)
    static = str(generation.get("mode", "generated")) == "static"
    tariffs = {name: {"price_eur_per_kwh": float(row.get("price_eur_per_kwh", 0.0)),
                      "intervals": [[str(i.get("start")), str(i.get("end"))]
                                    for i in row.get("intervals") or []]}
               for name, row in ((cfg.get("tariffs") or {}).get("energy_periods") or {}).items()}
    calibration = Calibration.from_model(model)
    named = {}
    if calibration.changes or calibration.state == REFUSED:
        document = calibration.document()
        named = {"energy_calibration": {key: document[key] for key in (
            "state", "pto_load_factor", "driving_kwh_per_km", "idle_kwh_per_h", "source",
            "validation", "fitted_on", "problems")}}
    return {
        **named,
        "tractors": [str(t["id"]) for t in fleet],
        "battery_capacity_kwh": _number(model.get("battery_capacity_kwh")),
        "battery_voltage_v": _number(model.get("battery_voltage_v")),
        "energy_model": None if battery is None else {
            "version": int(battery["model"]), "soc_step_pct": SOC_STEP_PCT,
            **battery["parameters"],
            "pto_kw": {str(t.task_id): float(t.pto_power_kw) for t in tasks if t.uses_pto}},
        "chargers": {str(c["id"]): _number(c.get("max_power_kw"))
                     for c in (cfg.get("charging") or {}).get("stations") or []},
        "loads": {str(c["id"]): _number(c.get("power_kw"))
                  for c in cfg.get("energy_consumers") or []},
        "grid_cap_kw": _number((cfg.get("grid") or {}).get("max_power_kw")),
        "off_grid": bool(settings.get("off_grid", False)),
        "pv_peak_kw": _number((cfg.get("pv") or {}).get("farm_fixed_peak_kw")),
        # The plan's hourly shape of the PV output (hour -> share of the peak),
        # hours without any left out.  What "expected" means in the history.
        "pv_profile": {str(int(hour)): float(share) for hour, share in sorted(
            ((cfg.get("pv") or {}).get("profile") or {}).items()) if _number(share)},
        "storage_kwh": _number((cfg.get("storage") or {}).get("capacity_kwh")),
        "tariffs": tariffs,
        "tasks_total": len(task_rows),
        "task_mode": "static" if static else "generated",
        "task_seed": None if static else generation.get("seed"),
        "task_set": hashlib.sha256(json.dumps(task_rows).encode()).hexdigest()[:16]
        if task_rows else None,
        "farm_minutes_per_s": _number(settings.get("sim_minutes_per_s", 1.0)),
    }


def _number(value: Any) -> Optional[float]:
    try:
        return None if value is None else float(value)
    except (TypeError, ValueError):
        return None


def _listed(left: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Unfinished work, short enough for a message: the first of it, and how much
    there is."""
    return {"unfinished": left[:UNFINISHED_LISTED], "unfinished_total": len(left)}


def _next_day(day: str) -> str:
    try:
        return (date.fromisoformat(day) + timedelta(days=1)).isoformat()
    except ValueError:
        return day


def config_hash(config: Dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps(config, sort_keys=True, default=str).encode()).hexdigest()[:16]


# --------------------------------------------------------------------------- #
#  The recorder
# --------------------------------------------------------------------------- #
class RunRecorder:
    """Decides which run is current and turns task-state changes into events.

    Driven by :class:`~harvest_integrations.tasks.LiveTaskService`, which owns
    the farm day; read by the server (``GET /api/runs/live``) for the FIWARE
    sync.  ``describe`` supplies the facts only the server knows (profile,
    engine, session, source); it must answer from memory.
    """

    def __init__(self, outbox: EventOutbox,
                 describe: Optional[Callable[[], Dict[str, Any]]] = None,
                 closing: Optional[Callable[[], Dict[str, Any]]] = None,
                 now: Callable[[], float] = time.time):
        self.outbox = outbox
        self._describe = describe or (lambda: {})
        #: What else belongs in a run's last sample (the odometers).
        self._closing = closing or (lambda: {})
        self._now = now
        self._lock = threading.RLock()
        self._run: Optional[Dict[str, Any]] = None
        self._last_closed: Optional[Dict[str, Any]] = None
        self._tasks: Dict[str, Tuple[str, Optional[str]]] = {}
        #: Every task as last seen, and since when it has not moved on.
        self._rows: Dict[str, Dict[str, Any]] = {}
        self._progress: Dict[str, Tuple[Any, Optional[float]]] = {}
        #: Midnights between the scheduler's day and this run's (in minutes): the
        #: windows of work carried over are told on the run's own clock.
        self._axis = 0.0
        self._clock_prev: Optional[float] = None
        self._clock_offset = 0.0
        self._facts_at = 0.0
        self._final: Dict[str, Any] = {}
        self._errors = 0
        self._close_interrupted()

    def _close_interrupted(self) -> None:
        """Runs of an earlier process that never got their closing event (it
        was killed, or the power went) are closed now, as interrupted.  When
        they really stopped is not known, and is not claimed."""
        opened: Dict[str, Dict[str, Any]] = {}
        for event in self.outbox.retained():
            run_id, kind = event.get("run_id"), event.get("kind")
            if kind == "run.started":
                opened[run_id] = {"last": event, "complete": False, "tasks": {}}
            elif run_id in opened:
                opened[run_id]["last"] = event
                if kind == "run.work_completed":
                    opened[run_id]["complete"] = True
                elif kind == "run.closed":
                    del opened[run_id]
                elif event.get("subject"):
                    opened[run_id]["tasks"][event["subject"]] = event
        for run_id, seen in opened.items():
            left = [{"task_id": task_id, "name": (last.get("data") or {}).get("name"),
                     "state": (last.get("data") or {}).get("to"), "tractor": last.get("tractor_id")}
                    for task_id, last in sorted(seen["tasks"].items())
                    if (last.get("data") or {}).get("to") not in SETTLED]
            self.outbox.append(
                "run.closed", run_id=run_id, ts=self._now(), farm_min=seen["last"].get("farm_min"),
                data={"reason": "interrupted", "end_unknown": True,
                      "outcome": "complete" if seen["complete"] else "partial",
                      **_listed(left), "last_event_unix": seen["last"].get("ts")})

    # -- facts --------------------------------------------------------------------
    def _facts(self) -> Dict[str, Any]:
        try:
            return dict(self._describe() or {})
        except Exception:                                      # noqa: BLE001
            self._errors += 1
            return {}

    def _unwrap(self, clock_min: Optional[float]) -> Optional[float]:
        """Minutes since the run's own midnight.  The device clock is a time of
        day that wraps; a run that finishes its work just after midnight must
        not jump back to the morning."""
        if clock_min is None:
            return None
        clock = float(clock_min)
        if self._clock_prev is not None and clock + 720.0 < self._clock_prev:
            self._clock_offset += 1440.0
        self._clock_prev = clock
        return clock + self._clock_offset

    # -- the day, as LiveTaskService drives it -------------------------------------
    def begin(self, reason: str, *, day: str, day_serial: int, segment: int,
              clock_min: float, config: Dict[str, Any], tasks: Iterable[Dict[str, Any]] = (),
              continues: Optional[str] = None) -> Dict[str, Any]:
        """A farm day starts now.  Any open run is closed first.

        ``continues``: the run whose unfinished work this one goes on with.
        What that run already finished is not reported a second time.
        """
        with self._lock:
            if self._run is not None:
                self.end("next_day" if reason == "midnight" else "new_run")
            self._clock_prev, self._clock_offset = None, 0.0
            farm_min = self._unwrap(clock_min)
            facts = self._facts()
            now = self._now()
            self._run = {
                "run_id": str(uuid.uuid4()), "state": "active", "reason": reason,
                "farm_id": facts.get("farm_id") or "harvest", "farm_name": facts.get("farm_name"),
                "profile": facts.get("profile"), "engine": facts.get("engine"),
                "session_id": facts.get("session_id"), "backend": facts.get("backend"),
                "source_kind": facts.get("source_kind") or "unknown",
                "day": day, "day_serial": int(day_serial), "segment": int(segment),
                "started_unix": round(now, 3), "farm_start_min": farm_min, "farm_min": farm_min,
                "work_completed_min": None, "config": config, "config_hash": config_hash(config),
            }
            data = {"reason": reason, "day": day}
            rows = [dict(row) for row in tasks]
            self._tasks, self._rows, self._progress = {}, {}, {}
            self._axis = self._axis + DAY_MIN if continues else 0.0
            if continues:
                self._run["continues"] = data["continues"] = continues
                self._tasks = {str(r["id"]): (str(r["state"]), r.get("tractor")) for r in rows
                               if r["state"] in SETTLED}
            self._facts_at = now
            self._final = {}
            self.outbox.append("run.started", run_id=self._run["run_id"], ts=now,
                               farm_min=farm_min, data=data)
            self._observe_tasks(rows, now, farm_min)
            return dict(self._run)

    def observe(self, *, clock_min: float, tasks: Iterable[Dict[str, Any]],
                final: Optional[Dict[str, Any]] = None, day_complete: bool = False,
                settled: bool = True) -> None:
        """One tick of a running day: task changes become events.

        ``settled=False``: the scheduler has not had its say in this tick.  What
        tractors did is a fact by then; a passed deadline is not yet a missed
        one, because the scheduler may extend it.
        """
        with self._lock:
            run = self._run
            if run is None:
                return
            now = self._now()
            farm_min = self._unwrap(clock_min)
            run["farm_min"] = farm_min
            if run["state"] == "held":
                run["state"] = "active"
                self.outbox.append("run.resumed", run_id=run["run_id"], ts=now, farm_min=farm_min)
            if final:
                self._final = dict(final, ts=round(now, 3), farm_min=farm_min)
            if now - self._facts_at > 5.0:
                self._refresh_facts(now, farm_min)
            self._observe_tasks(tasks if settled else [
                row for row in tasks if row["state"] != "missed"], now, farm_min)
            if settled and day_complete and run["work_completed_min"] is None:
                run["work_completed_min"] = farm_min
                self.outbox.append("run.work_completed", run_id=run["run_id"], ts=now,
                                   farm_min=farm_min)
            if settled and self._day_is_over(farm_min):
                self._carry_over(clock_min)

    def _day_is_over(self, farm_min: Optional[float]) -> bool:
        """Midnight has passed, the scheduler still waits for work in hand, and
        that work stands still (or has taken far too long)."""
        if farm_min is None or farm_min < DAY_MIN:
            return False
        in_hand = [task_id for task_id, row in self._rows.items() if row["state"] in IN_HAND]
        if not in_hand:
            return False                        # the scheduler starts the next day itself
        return farm_min >= DAY_MIN + OVERRUN_MIN or all(
            self._standstill(task_id, farm_min) >= STANDSTILL_MIN for task_id in in_hand)

    def _standstill(self, task_id: str, farm_min: Optional[float]) -> float:
        """Farm minutes since this task last moved on."""
        since = (self._progress.get(task_id) or (None, None))[1]
        return max(0.0, farm_min - since) if since is not None and farm_min is not None else 0.0

    def _carry_over(self, clock_min: float) -> None:
        """Close the day's record and go on in a new one, for the work that is
        left.  The farm does not notice."""
        old, rows = dict(self._run), [dict(r) for r in self._rows.values()]
        standing = dict(self._progress)
        self.end("work_unfinished")
        left = [r for r in rows if r["state"] not in SETTLED]
        config = {**old["config"], "tasks_total": len(left), "task_set": hashlib.sha256(
            json.dumps(sorted(str(r["id"]) for r in left)).encode()).hexdigest()[:16]}
        self.begin("carried_over", day=_next_day(old["day"]), day_serial=old["day_serial"],
                   segment=old["segment"], clock_min=clock_min, config=config, tasks=rows,
                   continues=old["run_id"])
        # What stood still before midnight has stood still since.
        for task_id, (mark, since) in standing.items():
            if task_id in self._progress and since is not None:
                self._progress[task_id] = (mark, since - DAY_MIN)

    def _refresh_facts(self, now: float, farm_min: Optional[float]) -> None:
        """An engine that attaches to a day already running (the clock-driven
        modes) is added to the run; it does not start a new one."""
        self._facts_at = now
        facts, changed = self._facts(), {}
        for key in ("engine", "session_id", "source_kind"):
            value = facts.get(key)
            if value and value != self._run.get(key):
                changed[key] = self._run[key] = value
        if changed:
            self.outbox.append("run.updated", run_id=self._run["run_id"], ts=now,
                               farm_min=farm_min, data=changed)

    def _observe_tasks(self, rows: Iterable[Dict[str, Any]], now: float,
                       farm_min: Optional[float]) -> None:
        run_id = self._run["run_id"]
        for row in rows:
            task_id, state, tractor = str(row["id"]), str(row["state"]), row.get("tractor")
            mark = (state, tractor, row.get("progress"))
            if (self._progress.get(task_id) or (None,))[0] != mark:
                self._progress[task_id] = (mark, farm_min)
            self._rows[task_id] = dict(row)
            before = self._tasks.get(task_id)
            self._tasks[task_id] = (state, tractor)
            if before == (state, tractor) or (before is None and state == "pending"):
                continue
            if before is not None and before[0] == state:
                if state != "assigned":                        # only a hand-over is news
                    continue
                kind = "task.reassigned"
            else:
                kind = _KIND_BY_STATE.get(state)
                if kind is None:
                    continue
            data = {"from": before[0] if before else None, "to": state,
                    "name": row.get("name"), "deadline_min": self._on_axis(row, "deadline_min"),
                    "earliest_min": self._on_axis(row, "earliest_min"),
                    "duration_min": row.get("duration_min"),
                    "previous_tractor": before[1] if before else None}
            if row.get("completed_by"):
                data["completed_by"] = row["completed_by"]
            if row.get("interruptions"):
                data["interruptions"] = row["interruptions"]
            if before is None and self._run.get("continues"):
                data["carried_over"] = True
            self.outbox.append(kind, run_id=run_id, ts=now, farm_min=farm_min, subject=task_id,
                               tractor_id=tractor, data=data)

    def note(self, kind: str, *, tractor_id: Optional[str] = None,
             subject: Optional[str] = None, clock_min: Optional[float] = None,
             data: Optional[Dict[str, Any]] = None) -> None:
        """Something that happened in the open run and is no change of a task: a
        tractor that was sent back to charge.  Nothing while no run is open."""
        with self._lock:
            if self._run is None:
                return
            farm_min = self._run.get("farm_min")
            if clock_min is not None:
                farm_min = self.farm_minute(clock_min)     # on this run's own axis
            self.outbox.append(kind, run_id=self._run["run_id"], ts=self._now(),
                               farm_min=farm_min, subject=subject, tractor_id=tractor_id,
                               data=data)

    def _on_axis(self, row: Dict[str, Any], name: str) -> Optional[float]:
        """A time of the scheduler's day, on the clock of this run."""
        value = row.get(name)
        return value - self._axis if value is not None and self._axis else value

    def hold(self, *, session_ended: bool) -> None:
        """No simulator is reporting.  A session that has ENDED ends its run;
        one that is merely silent keeps it open, held, and uncounted."""
        with self._lock:
            run = self._run
            if run is None:
                return
            if session_ended:
                self.end("session_stopped")
                return
            if run["state"] != "held":
                run["state"] = "held"
                self.outbox.append("run.held", run_id=run["run_id"], ts=self._now(),
                                   farm_min=run["farm_min"])

    def end(self, reason: str) -> None:
        """Close the open run, with the last sample taken while it ran: the
        mirror may not get another one out before the farm behind it is gone,
        and a reading taken afterwards is not part of the day."""
        with self._lock:
            run = self._run
            if run is None:
                return
            now = self._now()
            closing = dict(self._final)
            try:
                closing.update(self._closing() or {})
            except Exception:                                  # noqa: BLE001
                self._errors += 1
            outcome = "complete" if run["work_completed_min"] is not None else "partial"
            left = self._unfinished(run["farm_min"], closing.get("motion"))
            self.outbox.append(
                "run.closed", run_id=run["run_id"], ts=now, farm_min=run["farm_min"],
                data={"reason": reason, "outcome": outcome, **_listed(left),
                      "work_completed_min": run["work_completed_min"], "final": closing})
            run.update(state="closed", ended_unix=round(now, 3), closed_reason=reason,
                       outcome=outcome, **_listed(left))
            self._last_closed, self._run, self._tasks, self._final = run, None, {}, {}
            self._rows, self._progress = {}, {}

    def _unfinished(self, farm_min: Optional[float], motion: Any) -> List[Dict[str, Any]]:
        """The tasks that were neither completed nor missed when the run ended:
        in which state each was left, and what its tractor reported."""
        out = []
        for task_id, row in sorted(self._rows.items()):
            if row["state"] in SETTLED:
                continue
            item = {"task_id": task_id, "name": row.get("name"), "state": row["state"],
                    "tractor": row.get("tractor") if row["state"] in IN_HAND else None,
                    "deadline_min": self._on_axis(row, "deadline_min")}
            seen = (motion if isinstance(motion, dict) else {}).get(item["tractor"])
            if row["state"] in IN_HAND:
                item["without_progress_min"] = round(self._standstill(task_id, farm_min), 1)
                if isinstance(seen, dict) and seen.get("task_id") == task_id \
                        and seen.get("blocked"):
                    item["blocked_reason"] = seen.get("blocked_reason")
            out.append({k: v for k, v in item.items() if v is not None})
        return out

    # -- reading --------------------------------------------------------------------
    def current(self) -> Optional[Dict[str, Any]]:
        with self._lock:
            return dict(self._run) if self._run is not None else None

    def identity(self) -> Optional[Dict[str, Any]]:
        """The short form attached to every snapshot: which run, in which
        simulator session, and whether the day is really running.  Whoever reads
        several documents joins them by this (fiware/entities.same_farm_day)."""
        with self._lock:
            if self._run is None:
                return None
            return {"run_id": self._run["run_id"], "state": self._run["state"],
                    "farm_min": self._run["farm_min"],
                    "session_id": self._run.get("session_id")}

    def farm_minute(self, clock_min: Any) -> Optional[float]:
        """A clock reading on the open run's own axis (changes nothing)."""
        clock = _number(clock_min)
        with self._lock:
            if self._run is None or clock is None:
                return None
            offset = self._clock_offset
            if self._clock_prev is not None and clock + 720.0 < self._clock_prev:
                offset += 1440.0                               # read just after midnight
            elif self._clock_prev is not None and clock - 720.0 > self._clock_prev and offset:
                offset -= 1440.0                               # read just before it
            return clock + offset

    def last_closed(self) -> Optional[Dict[str, Any]]:
        with self._lock:
            return dict(self._last_closed) if self._last_closed is not None else None

    def close(self) -> None:
        self.end("service_stopped")
        self.outbox.close()


__all__ = ["EVENT_KINDS", "EventOutbox", "MAX_AGE_S", "MAX_EVENTS", "OUTBOX_FILE",
           "RunRecorder", "SCHEMA", "STATE_DIR_ENV", "config_hash", "outbox_from_env",
           "run_config"]
