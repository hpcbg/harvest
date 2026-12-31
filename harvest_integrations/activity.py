"""What each tractor really did, as running totals for its simulated battery.

WHY THIS EXISTS.  The battery of a simulated tractor lives in the device
simulator (simulators/farm_state.py): every battery reading in HARVEST comes from
there, and that process sees no tractor drive or work.  The HARVEST server does:
the engine's accepted reports pass through it (motion.py), and it knows the PTO
power of every task and whether the farm day is running (tasks.py).  This module
turns that into one small document per tractor.  It goes to the device simulator
over the OPC-UA connection that is open anyway, and the device simulator alone
turns it into energy (simulators/battery.py).

RUNNING TOTALS, NOT AMOUNTS.  A document says "300 m since counting began", never
"another 2 m".  One that is lost, late or delivered twice therefore changes
nothing: the next one carries the whole sum.

* ``source`` and ``seq`` put the documents in order: one source per server
  process, one rising number for all it says.  Its totals never fall;
* ``run`` names the farm day in hand, one per engine session and day (runs.py),
  and ``since`` says where the totals stood when it began.  So it is always clear
  which day a metre belongs to, however many documents were lost in between;
* ``busy`` says whether the tractor has been given a task.  It is not counted: a
  full tractor that gets work leaves its charger (farm_state.py).

WHAT IS COUNTED.

* metres: what the odometer accepted (motion.py), never a planned distance;
* PTO energy: the task's configured power, for the farm minutes in which the
  engine reported that tractor working on that task;
* standby: farm minutes in which the tractor neither drove nor worked with its
  PTO.  Waiting, blocked, charging and work without a PTO all count.

Farm minutes are those the device simulator has counted since it started, and
only while the farm day is running.  Each one is shared out by what the engine's
reports said about it.  A minute that no report covers is counted as unobserved
and costs nothing: nothing is guessed.

Standard library only.
"""
from __future__ import annotations

import json
import math
import threading
import time
import uuid
from typing import Any, Callable, Collection, Dict, Mapping, NamedTuple, Optional, Tuple

SCHEMA = "harvest-activity/1"
#: The farm day is running, it is paused, or there is none.
ACTIVE, HELD, NONE = "active", "held", "none"
#: Far above any real document: something else was written there.
MAX_TEXT = 4096
#: An unchanged document is said again this often, for a device that restarted
#: and for one that has to know that HARVEST is still there.
REPEAT_S = 5.0
#: What an odometer row says a tractor did with its time (motion.py).
DRIVING, STILL, _UNOBSERVED = "driving", "still", "unobserved"


class Totals(NamedTuple):
    """What one tractor did since the counting began."""
    distance_m: float = 0.0
    pto_kwh: float = 0.0
    standby_min: float = 0.0

    def minus(self, other: "Totals") -> "Totals":
        return Totals(*(a - b for a, b in zip(self, other)))

    def plus(self, other: "Totals") -> "Totals":
        return Totals(*(a + b for a, b in zip(self, other)))


class Document(NamedTuple):
    """One document, read and checked."""
    tractor: str
    source: str
    seq: int
    age_s: float                                    # how long this source has been counting
    state: str
    run: Optional[str]
    totals: Totals
    since: Totals                                   # the totals when the run began
    busy: bool = False                              # it has been given a task


def read(text: str) -> Document:
    """A document from the wire.  ValueError for anything that is not one."""
    if len(text) > MAX_TEXT:
        raise ValueError("too long")
    try:
        raw = json.loads(text)
    except RecursionError:
        raise ValueError("nested too deeply") from None
    if not isinstance(raw, dict) or raw.get("schema") != SCHEMA:
        raise ValueError(f"not a {SCHEMA} document")
    state, run, seq = raw.get("state"), raw.get("run"), raw.get("seq")
    if state not in (ACTIVE, HELD, NONE) or (run is None) != (state == NONE):
        raise ValueError("no such state")
    if isinstance(seq, bool) or not isinstance(seq, int) or seq < 1:
        raise ValueError("no sequence number")
    busy = raw.get("busy", False)
    if not isinstance(busy, bool):
        raise ValueError("busy or not")
    totals = _totals(raw)
    since = totals if run is None else _totals(raw.get("since"))
    if min(totals.minus(since)) < 0.0:
        raise ValueError("a run cannot begin after now")
    return Document(_name(raw.get("tractor")), _name(raw.get("source")), seq,
                    _amount(raw.get("age_s")), state,
                    None if run is None else _name(run), totals, since, busy)


def _name(value: Any) -> str:
    if not isinstance(value, str) or not 0 < len(value) <= 120:
        raise ValueError("a name is missing")
    return value


def _amount(value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("a total is no number")
    value = float(value) if abs(value) < 1e12 else math.inf
    if not math.isfinite(value) or value < 0.0:
        raise ValueError("a total is out of range")
    return value


def _totals(raw: Any) -> Totals:
    if not isinstance(raw, dict):
        raise ValueError("the totals are missing")
    return Totals(*(_amount(raw.get(name)) for name in Totals._fields))


class _Account:
    """The totals of one tractor, and up to where its odometer has been counted."""

    def __init__(self) -> None:
        self.totals = Totals()
        self.unobserved_min = 0.0
        self._minutes = 0.0                         # farm minutes not shared out yet
        self._distance_m = 0.0
        self._seconds: Dict[Tuple[str, str], float] = {}

    def start_from(self, row: Optional[Mapping[str, Any]]) -> None:
        """Counts from this odometer reading on; from zero for a new odometer."""
        self._distance_m, self._seconds = row["distance_m"] if row else 0.0, _seconds(row)

    def drive(self, row: Mapping[str, Any]) -> None:
        metres, self._distance_m = row["distance_m"] - self._distance_m, row["distance_m"]
        if metres > 0.0:
            self.totals = self.totals.plus(Totals(distance_m=metres))

    def spend(self, row: Mapping[str, Any], minutes: Optional[float],
              pto_kw: Callable[[str], float]) -> None:
        """Shares farm minutes out over what was reported since the last time.

        Reports and farm time advance on their own: whichever is ahead waits for
        the other, so no minute counts twice and none is left out.  ``None``:
        nobody knows how much time has passed.  Then it goes on from here.
        """
        now = _seconds(row)
        if minutes is None:
            self.unobserved_min += self._minutes
            self._minutes, self._seconds = 0.0, now
            return
        self._minutes += minutes
        spent = {key: value - self._seconds.get(key, 0.0) for key, value in now.items()}
        total = sum(spent.values())
        if self._minutes <= 0.0 or total <= 0.0:
            return
        per_second, self._minutes, self._seconds = self._minutes / total, 0.0, now
        pto_kwh = standby_min = 0.0
        for (doing, task), seconds in spent.items():
            share = seconds * per_second
            power = pto_kw(task) if task else 0.0
            if doing == _UNOBSERVED:
                self.unobserved_min += share
            elif power > 0.0:
                pto_kwh += power * share / 60.0
            elif doing == STILL:
                standby_min += share
        self.totals = self.totals.plus(Totals(pto_kwh=pto_kwh, standby_min=standby_min))


def _seconds(row: Optional[Mapping[str, Any]]) -> Dict[Tuple[str, str], float]:
    """The time of an odometer row by (what the tractor did, at which task)."""
    return {(_UNOBSERVED, ""): row["unobserved_s"], **row["spent_s"]} if row else {}


class ActivityLedger:
    """Keeps the totals of every tractor, through all farm days of this process.

    ``odometer`` is the server's MotionTracker.  The live task service calls
    :meth:`tick` in every scheduling cycle of a running day, :meth:`hold` while
    the day is paused and :meth:`close` when it is over.  Who watches the farm
    plays no part: no browser, mirror or collector is involved.
    """

    def __init__(self, odometer: Any, *, now: Callable[[], float] = time.monotonic,
                 source: Optional[str] = None):
        self._odometer, self._now = odometer, now
        self.source = source or uuid.uuid4().hex[:12]
        self._born = now()
        self._lock = threading.Lock()
        self._seq = 0
        self._state = NONE
        self._run: Optional[str] = None
        self._since: Dict[str, Totals] = {}
        self._busy: Collection[str] = ()
        self._session: Any = None                       # whose odometer it is
        self._farm_min: Optional[float] = None
        self._accounts: Dict[str, _Account] = {}
        #: Called after every change; must return at once.
        self.on_news: Callable[[], None] = lambda: None

    # -- the farm day, as the task service drives it --------------------------------
    def tick(self, run: str, farm_min: float,
             pto_kw: Callable[[str, str], float] = lambda tractor, task: 0.0,
             busy: Collection[str] = ()) -> None:
        """The farm day ``run`` is running.

        ``farm_min``: the farm minutes the device simulator has counted since it
        started.  ``pto_kw(tractor, task)``: the PTO power of a task that HARVEST
        gave to that tractor, and 0 for any other.  ``busy``: the tractors that
        have a task now.
        """
        seen = self._odometer.totals()
        with self._lock:
            if self._run is None:                       # a launch: it all begins here
                self._session = seen["session"]
                for tractor, row in seen["tractors"].items():
                    self._account(tractor).start_from(row)
            else:                                       # up to now it was the same day
                self._count(seen, self._elapsed(farm_min), pto_kw)
            if run != self._run:
                self._run = run
                self._since = {name: account.totals for name, account in self._accounts.items()}
            self._farm_min, self._state = float(farm_min), ACTIVE
            self._busy = frozenset(busy)
            self._seq += 1
        self.on_news()

    def hold(self) -> None:
        """The day is paused: no farm minute counts until the next tick."""
        with self._lock:
            if self._run is None or self._state == HELD:
                return
            self._state, self._farm_min = HELD, None
            self._seq += 1
        self.on_news()

    def close(self) -> None:
        """The day is over.  What was driven until now still belongs to it."""
        seen = self._odometer.totals()
        with self._lock:
            if self._run is None:
                return
            if seen["session"] == self._session:
                for tractor, row in seen["tractors"].items():
                    self._account(tractor).drive(row)
            self._run, self._state, self._farm_min, self._busy = None, NONE, None, ()
            self._seq += 1
        self.on_news()

    # -- counting ---------------------------------------------------------------------
    def _elapsed(self, farm_min: float) -> Optional[float]:
        """Farm minutes since the last tick.  None when nobody can tell: after a
        pause, and when the counter fell, because the device simulator restarted."""
        if self._farm_min is None or farm_min < self._farm_min:
            return None
        return float(farm_min) - self._farm_min

    def _count(self, seen: Mapping[str, Any], minutes: Optional[float],
               pto_kw: Callable[[str, str], float]) -> None:
        if seen["session"] != self._session:            # another engine: a new odometer
            self._session = seen["session"]
            for account in self._accounts.values():
                account.start_from(None)
        for tractor, row in seen["tractors"].items():
            account = self._account(tractor)
            account.drive(row)
            account.spend(row, minutes, lambda task, who=tractor: pto_kw(who, task))

    def _account(self, tractor: str) -> _Account:
        return self._accounts.setdefault(tractor, _Account())

    # -- what is said about it ----------------------------------------------------------
    def documents(self) -> Dict[str, Dict[str, Any]]:
        """The newest document of every tractor that was ever seen."""
        with self._lock:
            return {name: self._document(name, account)
                    for name, account in sorted(self._accounts.items())}

    def _document(self, tractor: str, account: _Account) -> Dict[str, Any]:
        document: Dict[str, Any] = {
            "schema": SCHEMA, "tractor": tractor, "source": self.source, "seq": self._seq,
            "age_s": round(self._now() - self._born, 3), "state": self._state,
            "run": self._run, "session": self._session, "busy": tractor in self._busy,
            **account.totals._asdict()}
        if self._run is not None:
            document["since"] = self._since.get(tractor, Totals())._asdict()
        return document

    def status(self) -> Dict[str, Any]:
        """For Diagnostics: what has been counted for the day in hand."""
        with self._lock:
            return {"state": self._state, "run": self._run, "seq": self._seq, "tractors": {
                name: {**account.totals.minus(self._since.get(name, Totals()))._asdict(),
                       "unobserved_min": account.unobserved_min}
                for name, account in sorted(self._accounts.items())}
                if self._run is not None else {}}


class ActivityWriter:
    """Hands the newest documents to the simulated devices, beside the scheduler.

    ``write(tractor, text)`` returns False when that device takes none (a real
    one, or a simulator from before this model) and raises when it cannot be
    reached.  Either way only the newest document is ever owed: there is no queue
    that could overflow or be delivered late.
    """

    def __init__(self, ledger: ActivityLedger, write: Callable[[str, str], bool], *,
                 period_s: float = 1.0, now: Callable[[], float] = time.monotonic,
                 start: bool = True):
        self._ledger, self._write, self._period, self._now = ledger, write, period_s, now
        self._told: Dict[str, Tuple[int, float]] = {}         # tractor -> number, and when
        self._stop, self._news = threading.Event(), threading.Event()
        self._written = self._failed = 0
        self._accepted: Optional[bool] = None
        self._error: Optional[str] = None
        ledger.on_news = self._news.set                 # do not wait for the period to end
        self._thread = threading.Thread(target=self._loop, name="activity-writer", daemon=True)
        if start:
            self._thread.start()

    def _loop(self) -> None:
        while not self._stop.is_set():
            self._news.wait(self._period)
            self._news.clear()
            if not self._stop.is_set():
                self.round()

    def round(self) -> None:
        for tractor, document in self._ledger.documents().items():
            number, when = self._told.get(tractor, (0, -math.inf))
            if document["seq"] == number and self._now() - when < REPEAT_S:
                continue
            try:
                self._accepted = bool(self._write(tractor, json.dumps(
                    document, separators=(",", ":"))))
            except Exception as exc:                           # noqa: BLE001
                # The next round carries the same totals, and what came since.
                self._failed += 1
                self._error = f"{type(exc).__name__}: {exc}"[:200]
                continue
            self._told[tractor] = (document["seq"], self._now())
            self._written += self._accepted
            self._error = None

    def status(self) -> Dict[str, Any]:
        """``accepted`` is None until a device has been asked."""
        return {"accepted": self._accepted, "written": self._written, "failed": self._failed,
                "last_error": self._error, **self._ledger.status()}

    def close(self) -> None:
        self._stop.set()
        self._news.set()
        if self._thread.is_alive():
            self._thread.join(timeout=2.0)


__all__ = ["ACTIVE", "ActivityLedger", "ActivityWriter", "DRIVING", "Document", "HELD",
           "MAX_TEXT", "NONE", "REPEAT_S", "SCHEMA", "STILL", "Totals", "read"]
