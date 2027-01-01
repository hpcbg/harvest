"""From NGSI-LD entities to history rows: validate, date, attribute, de-duplicate.

The broker sends WHOLE entities, whatever changed: attributes nobody has
touched for an hour come along with fresh ones, and a mirror that repeats the
last reading of a dead device refreshes the entity without observing anything.
So each attribute is judged by its OWN ``observedAt`` -- when the source was
really read -- and never by when the entity was written or received.  An
observation already stored is recognised by that time and ignored; a real new
observation of an unchanged value has a new time and is kept.

What is refused is counted by reason and never repaired: a value of the wrong
type or unit, a reading without a time or from the future, an entity whose type
or id is not one HARVEST publishes.

Entities that Orion-LD's DDS module writes hold messages instead of readings;
``dds_intake.py`` opens those and hands the contents back to the same methods.
"""
from __future__ import annotations

import datetime as _dt
import json
import math
import re
from collections import Counter, deque
from dataclasses import dataclass, field
from typing import Any, Deque, Dict, Iterable, List, Optional, Sequence, Tuple

from ..dds import manifest
from . import catalog
from .dds_intake import DdsIntake
from .origins import HOLD_MS, RUN_FAMILY, Origins
from .store import DDS, FINAL, HTTP, LATE, RECONCILED, HistoryStore

NO_RUN = "none"
#: A reading dated later than this after its receipt is a clock error.
FUTURE_TOLERANCE_MS = 60_000
#: Farm time is taken from the meter read in the same mirror cycle; a reading
#: this much older or newer than it has no known farm time.
FARM_CLOCK_REACH_MS = 3_000
#: A reading may precede its run's start by the length of one tick.
RUN_START_SLACK_MS = 1_500

_LOCAL_ID = re.compile(r"[A-Za-z0-9_.\-]{1,120}")
_RUN_ID = re.compile(r"[A-Za-z0-9\-]{8,64}")
#: The events the history keeps, by the family of their kind: a run's own
#: (``run.started``), a task's transitions (``task.assigned``) and what the
#: charging policy did (``charging.returning``, charging.py).  Anything else is
#: refused -- and since events are numbered at their source, a refused one is a
#: missing number, which the history reports as an event that was lost
#: (``events.lost``).  A new family therefore has to be named here BEFORE
#: anything records it.
EVENT_KIND = r"(run|task|charging)\.[a-z_]{1,40}"
_DEFAULT_CONTEXT = "https://uri.etsi.org/ngsi-ld/default-context/"
_MAX_TEXT = 200
#: A few seconds of a whole farm's readings.
_MAX_HELD = 20_000
#: What became of one copy of an event (Ingestor.store_event).
STORED, COMPLETED, REPEATED, REFUSED = "stored", "completed", "repeated", "refused"
#: The transitions whose record says more about the run than that they happened:
#: when their details come after their outline, they are applied once more.
_TOLD_BY_ITS_DATA = ("run.started", "run.closed")


@dataclass
class Observation:
    """One accepted reading, as the rules see it."""
    run_id: str
    asset_id: str
    metric: str
    ms: int
    farm: Optional[float]
    value: Any                      # a number, a bool or a word


@dataclass
class Result:
    entities: int = 0
    stored: int = 0
    duplicates: int = 0             # already stored: a repeat, not a new reading
    late: int = 0
    outside_run: int = 0            # no farm day running (or held): not history
    superseded: int = 0             # told by the other way into the broker already
    withheld: int = 0               # the publisher said it was too large to send
    events: int = 0
    completed: int = 0              # an event of which only the outline was here
    rejected: Counter = field(default_factory=Counter)
    observations: List[Observation] = field(default_factory=list)
    new_events: List[Dict[str, Any]] = field(default_factory=list)
    #: (asset, when, answered) in the order it was reported
    reachable: List[Tuple[str, int, bool]] = field(default_factory=list)
    runs: set = field(default_factory=set)

    def reject(self, reason: str) -> None:
        self.rejected[reason] += 1


def parse_time(value: Any) -> Optional[int]:
    """An ISO 8601 instant as UTC milliseconds."""
    if not isinstance(value, str) or len(value) > 40:
        return None
    try:
        stamp = _dt.datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None
    if stamp.tzinfo is None:
        return None
    return int(round(stamp.timestamp() * 1000))


def _attribute(entity: Dict[str, Any], name: str) -> Optional[Dict[str, Any]]:
    """A Property by its short name, also when the context left it expanded."""
    found = entity.get(name)
    if found is None:
        found = entity.get(_DEFAULT_CONTEXT + name)
    if not isinstance(found, dict) or found.get("type") not in (None, "Property"):
        return None
    return found if "value" in found else None


def _value(entity: Dict[str, Any], name: str) -> Any:
    found = _attribute(entity, name)
    return found["value"] if found else None


def _short_type(value: Any) -> str:
    text = str(value or "")
    return text[len(_DEFAULT_CONTEXT):] if text.startswith(_DEFAULT_CONTEXT) else text


def _finite(value: Any) -> Optional[float]:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        return None
    return float(value)


def _json(text: Any) -> Dict[str, Any]:
    try:
        found = json.loads(text) if isinstance(text, str) else None
    except ValueError:
        found = None
    return found if isinstance(found, dict) else {}


class Ingestor:
    """Applies entities to the store.  Call :meth:`apply` inside a transaction."""

    STORED, COMPLETED, REPEATED, REFUSED = STORED, COMPLETED, REPEATED, REFUSED

    def __init__(self, store: HistoryStore):
        self.store = store
        self.origins = Origins(store)
        self.dds = DdsIntake(store, self)
        self._runs: Dict[str, Dict[str, Any]] = {}
        self._newest: Dict[int, int] = {}
        #: The mirror's readings that wait to see whether DDS tells them too:
        #: (received, run id, the arguments of store_reading), oldest first.
        self._held: Deque[Tuple[int, str, Tuple[Any, ...]]] = deque()

    def forget(self) -> None:
        """After a rollback: what was remembered may not have been stored."""
        self._runs.clear()
        self._newest.clear()
        self.origins.forget()
        self.dds.forget()

    # ----------------------------------------------------------------- entry --
    def apply(self, entities: Iterable[Any], received_ms: int, reconciled: bool = False
              ) -> Result:
        result = Result()
        readings: List[Tuple[str, str, Dict[str, Any]]] = []
        records: List[Tuple[str, str, Dict[str, Any]]] = []
        messages: List[Tuple[str, str, Dict[str, Any]]] = []
        for entity in entities:
            result.entities += 1
            if not isinstance(entity, dict):
                result.reject("not_an_entity")
                continue
            kind, urn = _short_type(entity.get("type")), str(entity.get("id") or "")
            prefix = f"{catalog.URN}{kind}:"
            if kind not in catalog.ENTITY_TYPES and kind not in manifest.HISTORY_TYPES:
                result.reject("entity_type")
            elif not urn.startswith(prefix) or not _LOCAL_ID.fullmatch(urn[len(prefix):]):
                result.reject("entity_id")
            elif kind in manifest.HISTORY_TYPES:
                messages.append((kind, urn[len(prefix):], entity))
            elif kind == catalog.RUN_TYPE:
                self.run_entity(urn[len(prefix):], entity, received_ms, result)
            elif kind in (catalog.EVENT_TYPE, catalog.STREAM_TYPE):
                records.append((kind, urn[len(prefix):], entity))
            else:
                readings.append((kind, urn[len(prefix):], entity))
        for kind, local_id, entity in messages:
            self.dds.take(kind, local_id, entity, received_ms, reconciled, result)
        for kind, local_id, entity in readings:
            self._reading(kind, local_id, entity, received_ms, reconciled, result)
        # Events in the order they happened; the delivery mark after them, since
        # it says which of them should be here.
        for kind, local_id, entity in sorted(records, key=lambda r: (
                r[0] == catalog.STREAM_TYPE, _finite(_value(r[2], "seq")) or 0.0)):
            if kind == catalog.EVENT_TYPE:
                self._event(local_id, entity, received_ms, result)
            else:
                self._stream(entity, received_ms)
        return result

    def due(self, now_ms: int) -> Result:
        """Work that waits for time to pass, not for a notification."""
        result = Result()
        self.dds.due(now_ms, result)
        self.dds.close_silent(now_ms)
        while self._held and now_ms - self._held[0][0] >= HOLD_MS:
            received_ms, run_id, (metric, asset, ms, value, farm, reconciled) = self._held.popleft()
            result.runs.add(run_id)
            self.store_reading(self.run(run_id, received_ms), metric, asset, ms, value, farm,
                               received_ms, reconciled, result, waited=True)
        return result

    # ------------------------------------------------------------------ runs --
    def run(self, run_id: str, received_ms: int) -> Dict[str, Any]:
        run = self._runs.get(run_id)
        if run is None:
            run = self._runs[run_id] = self.store.ensure_run(run_id, received_ms)
            if len(self._runs) > 64:
                self._runs = {run_id: run}
        return run

    def update_run(self, run: Dict[str, Any], **fields: Any) -> None:
        changed = {k: v for k, v in fields.items() if run.get(k) != v}
        if changed:
            self.store.update_run(run["run_pk"], **changed)
            run.update(changed)

    def run_entity(self, run_id: str, entity: Dict[str, Any], received_ms: int,
                   result: Result, origin: str = HTTP) -> None:
        if not _RUN_ID.fullmatch(run_id):
            result.reject("run_id")
            return
        run = self.run(run_id, received_ms)
        # The mirror writes a run again and again: one that is passed over while
        # DDS may still tell it is not lost.
        if (origin == HTTP and self.origins.undecided(run["run_pk"], "farm", RUN_FAMILY, received_ms)) \
                or not self.origins.admits(run["run_pk"], "farm", RUN_FAMILY, origin, received_ms):
            result.superseded += 1
            return
        result.runs.add(run_id)
        fields: Dict[str, Any] = {}
        for attr, column in (("farmId", "farm_id"), ("farmName", "farm_name"),
                             ("profile", "profile"), ("engine", "engine"), ("backend", "backend"),
                             ("sourceKind", "source_kind"), ("sessionId", "session_id"),
                             ("farmDay", "farm_day"), ("startReason", "start_reason"),
                             ("configHash", "config_hash"), ("timeBase", "time_base"),
                             ("continuesRunId", "continues")):
            value = _value(entity, attr)
            if isinstance(value, str) and value:
                fields[column] = value[:_MAX_TEXT]
        for attr, column in (("daySerial", "day_serial"), ("segment", "segment")):
            number = _finite(_value(entity, attr))
            if number is not None:
                fields[column] = int(number)
        for attr, column in (("farmStartMin", "farm_start"), ("workCompletedMin", "work_completed"),
                             ("mirrorPeriodS", "mirror_period_s")):
            number = _finite(_value(entity, attr))
            if number is not None:
                fields[column] = number
        started = parse_time(_value(entity, "startedAt"))
        if started is not None:
            fields["started_ms"] = started
        config = _value(entity, "config")
        if isinstance(config, dict):
            text = json.dumps(config, sort_keys=True, separators=(",", ":"))
            if len(text) <= 65536:
                fields["config"] = text
        if fields.get("time_base") not in ("farm", "recorded", "utc"):
            fields.pop("time_base", None)
        farm_min = _finite(_value(entity, "farmMin"))
        state = _value(entity, "state")
        if run["state"] != "closed" or run.get("closed_reason") == "superseded":
            if state in ("active", "held", "closed"):
                fields["state"] = state
            if state in ("active", "held") and run["state"] == "closed":
                # It was only presumed over; it is still speaking.
                fields.update(closed_reason=None, outcome=None, ended_ms=None, finalized=0)
            if farm_min is not None:
                fields["farm_end"] = farm_min
            if state == "closed":
                fields["ended_ms"] = parse_time(_value(entity, "endedAt")) or run.get("last_ms")
                for attr, column in (("closedReason", "closed_reason"), ("outcome", "outcome")):
                    value = _value(entity, attr)
                    if isinstance(value, str):
                        fields[column] = value[:_MAX_TEXT]
        left = _value(entity, "unfinishedTasks")
        if isinstance(left, dict):
            fields.update(_unfinished(left.get("tasks"), left.get("total")))
        fields["last_seen_ms"] = max(received_ms, run.get("last_seen_ms") or 0)
        self.update_run(run, **fields)

    # -------------------------------------------------------------- readings --
    def _reading(self, kind: str, local_id: str, entity: Dict[str, Any], received_ms: int,
                 reconciled: bool, result: Result) -> None:
        asset = catalog.asset_of(kind, local_id)
        reach = _attribute(entity, "reachable")
        if reach is not None and isinstance(reach["value"], bool):
            at = parse_time(reach.get("observedAt"))
            if at is not None:
                result.reachable.append((asset, at, reach["value"]))
        if kind == "IntegrationHealth" and local_id == "ros2":
            self._ros_switch(entity)
        run_id = _value(entity, "runId")
        if not isinstance(run_id, str) or run_id == NO_RUN:
            result.outside_run += 1
            return
        if not _RUN_ID.fullmatch(run_id):
            result.reject("run_id")
            return
        run = self.run(run_id, received_ms)
        result.runs.add(run_id)
        clock = _attribute(entity, "farmMin")
        farm = _finite(clock["value"]) if clock else None
        farm_at = parse_time(clock.get("observedAt")) if clock else None
        for metric in catalog.BY_ENTITY[kind]:
            name, _, key = metric.attribute.partition(".")
            attribute = _attribute(entity, name)
            if attribute is None:
                continue
            value = attribute["value"]
            if key:
                value = value.get(key) if isinstance(value, dict) else None
                if value is None:
                    continue
            self._sample(run, metric, asset, attribute, value, farm, farm_at, received_ms,
                         reconciled, result)

    def _ros_switch(self, entity: Dict[str, Any]) -> None:
        """HARVEST says whether ROS 2 is in use.  Only "switched off, and its
        node was stopped at this moment" lets the mirror take over from DDS
        (origins.py).  "Not in use" alone does not: that is also what a
        publisher that died looks like from where HARVEST stands, and then the
        missing readings are a gap and an alert, not somebody else's turn."""
        found = _attribute(entity, "expected")
        if found is None or parse_time(found.get("observedAt")) is None:
            return
        stopped = parse_time(_value(entity, "disabledAt"))
        if _value(entity, "desired") == "off" and stopped is not None:
            self.origins.ros_off_ms = stopped
        elif found["value"] is True or _value(entity, "desired") == "on":
            self.origins.ros_off_ms = None

    def _sample(self, run: Dict[str, Any], metric: catalog.Metric, asset: str,
                attribute: Dict[str, Any], value: Any, farm: Optional[float],
                farm_at: Optional[int], received_ms: int, reconciled: bool,
                result: Result) -> None:
        ms = parse_time(attribute.get("observedAt"))
        if ms is None:
            result.reject("no_observation_time")
            return
        unit = attribute.get("unitCode")
        if unit != metric.unit_code and not (unit is None and metric.unit_code is None):
            result.reject("unit")
            return
        if farm is not None and (farm_at is None or abs(farm_at - ms) > FARM_CLOCK_REACH_MS):
            farm = None
        self.store_reading(run, metric, asset, ms, value, farm, received_ms, reconciled, result)

    def store_reading(self, run: Dict[str, Any], metric: catalog.Metric, asset: str, ms: int,
                      value: Any, farm: Optional[float], received_ms: int, reconciled: bool,
                      result: Result, *, source: int = 0, seq: int = 0, waited: bool = False
                      ) -> bool:
        """Store one reading, however it came.  ``source`` and ``seq`` name the
        DDS message it was in; the mirror's entities have none (0, 0), and are
        told apart by the time of the reading."""
        if ms > received_ms + FUTURE_TOLERANCE_MS:
            result.reject("future")
            return False
        number = self._number(metric, value)
        if number is None:
            result.reject("value")
            return False
        if run["time_base"] == "farm" and run.get("started_ms") \
                and ms < run["started_ms"] - RUN_START_SLACK_MS:
            result.outside_run += 1         # read before this day began
            return False
        family = metric.name.partition(".")[0]
        if not source and not waited and self.origins.undecided(
                run["run_pk"], asset, family, received_ms):
            if len(self._held) < _MAX_HELD:
                self._held.append((received_ms, run["run_id"],
                                   (metric, asset, ms, value, farm, reconciled)))
            else:
                result.reject("too_many_waiting")
            return False
        if not self.origins.admits(run["run_pk"], asset, family, DDS if source else HTTP, ms):
            result.superseded += 1
            return False
        series = self.store.series_id(run["run_pk"], metric.name, asset)
        if series not in self._newest:
            self._newest[series] = self.store.last_ms(series) or 0
            if len(self._newest) > 20000:
                self._newest = {series: self._newest[series]}
        newest = self._newest[series]
        if ms == newest and not source:
            result.duplicates += 1
            return False
        quality = (RECONCILED if reconciled else 0) | (LATE if ms < newest else 0)
        delay = max(0, received_ms - ms) if run["time_base"] != "recorded" else None
        if not self.store.add_sample(series, ms, farm, number, quality, delay, source, seq):
            result.duplicates += 1
            return False
        result.stored += 1
        if ms < newest:
            result.late += 1
            run["_late_ms"] = min(ms, run.get("_late_ms", ms))
        else:
            self._newest[series] = ms
            result.observations.append(Observation(
                run["run_id"], asset, metric.name, ms, farm, value))
        bounds: Dict[str, Any] = {}
        if run.get("first_ms") is None or ms < run["first_ms"]:
            bounds["first_ms"] = ms
        if run.get("last_ms") is None or ms > run["last_ms"]:
            bounds["last_ms"] = ms
            if farm is not None and run["state"] != "closed":
                # The day is as far as its newest reading; the run document,
                # which says it too, comes only now and then.
                bounds["farm_end"] = max(farm, run.get("farm_end") or farm)
        if run.get("finalized"):
            bounds["finalized"] = 0         # its summary no longer says everything
        run.update(bounds)
        if bounds:
            run["_dirty"] = True
        return True

    def flush(self) -> None:
        """Write what :meth:`apply` only remembered (first and last sample
        times change with every reading; once per batch is enough)."""
        self.origins.flush()
        self.dds.flush()
        for run in self._runs.values():
            if run.pop("_dirty", False):
                self.store.update_run(run["run_pk"], first_ms=run["first_ms"],
                                      last_ms=run["last_ms"], farm_end=run.get("farm_end"),
                                      finalized=run["finalized"])
            late = run.pop("_late_ms", None)
            if late is not None:
                # The stretches that were already added up are missing it.
                self.store.db.execute("DELETE FROM segments WHERE run_pk = ? AND to_ms > ?",
                                      (run["run_pk"], late))

    def _number(self, metric: catalog.Metric, value: Any) -> Optional[float]:
        """The stored form of a value, or None when it is not of the metric's
        kind.  Nothing is coerced: "7.5" is not a number here."""
        if metric.kind == "flag":
            return float(value) if isinstance(value, bool) else None
        if metric.kind == "state":
            if not isinstance(value, str) or not value or len(value) > _MAX_TEXT:
                return None
            return float(self.store.label_id(value))
        return _finite(value)

    # ---------------------------------------------------------------- events --
    def _event(self, event_id: str, entity: Dict[str, Any], received_ms: int,
               result: Result) -> None:
        self.store_event({
            "event_id": event_id, "stream_id": _value(entity, "streamId"),
            "seq": _value(entity, "seq"), "run_id": _value(entity, "runId"),
            "kind": _value(entity, "kind"), "ms": parse_time(_value(entity, "occurredAt")),
            "farm": _value(entity, "farmMin"), "subject": _value(entity, "subject"),
            "tractor_id": _value(entity, "tractorId"), "data": _value(entity, "data")},
            received_ms, result)

    def store_event(self, record: Dict[str, Any], received_ms: int, result: Result,
                    origin: str = HTTP, missing: Sequence[str] = (), *, source: int = 0,
                    message_seq: int = 0) -> str:
        """One transition, stored once whichever way it came first.  Its id is
        given at its source; its time identifies nothing.

        ``source`` and ``message_seq`` name the DDS message this copy came in
        (0, 0 for the mirror's): the readings a closing record brings are stored
        under them, like any other reading of that message.

        ``missing``: the parts this copy came without.  An event too large for
        one ROS 2 text travels as its OUTLINE: what happened, to whom and when,
        without the details.  An outline is stored as one.  The whole record
        takes its place whenever it comes, and whichever came first the history
        ends up the same; an outline never replaces a whole record.

        Says what became of this copy: ``STORED``, ``COMPLETED``, ``REPEATED``
        or ``REFUSED``."""
        event_id, stream_id, kind = (record[k] for k in ("event_id", "stream_id", "kind"))
        seq, ms, data = _finite(record["seq"]), record["ms"], record["data"]
        if (not isinstance(stream_id, str) or not isinstance(kind, str) or seq is None
                or not 0 <= seq <= 1 << 53 or ms is None or event_id != f"{stream_id}-{int(seq)}"
                or not re.fullmatch(EVENT_KIND, kind)):
            result.reject("event")
            return REFUSED
        run_id = record["run_id"]
        run_id = run_id if isinstance(run_id, str) and _RUN_ID.fullmatch(run_id) else None
        data = data if isinstance(data, dict) else {}
        text = json.dumps(data, separators=(",", ":"))
        if len(text) > 65536:
            result.reject("event")
            return REFUSED
        event = {"event_id": event_id, "stream_id": stream_id, "seq": int(seq), "run_id": run_id,
                 "kind": kind, "ms": ms, "farm": _finite(record["farm"]),
                 "subject": _text(record["subject"]), "tractor_id": _text(record["tractor_id"]),
                 "data": data}
        parts = sorted({str(part)[:40] for part in missing})[:8]
        known = self.store.db.execute("SELECT incomplete FROM events WHERE event_id = ?",
                                      (event_id,)).fetchone()
        completes = known is not None and known[0] is not None and not parts
        if known is None:
            self.store.db.execute(
                "INSERT INTO events (event_id, stream_id, seq, run_id, kind, ms, farm, subject, "
                "tractor_id, data, received_ms, origin, incomplete) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (event_id, stream_id, int(seq), run_id, kind, ms, event["farm"], event["subject"],
                 event["tractor_id"], text, received_ms, origin,
                 json.dumps({"parts": parts}, separators=(",", ":")) if parts else None))
        elif completes:
            # The record is this copy's now, and so is its origin: what is stored
            # did not come the way its outline did.
            self.store.db.execute(
                "UPDATE events SET data = ?, origin = ?, incomplete = NULL, farm = COALESCE(farm, ?), "
                "subject = COALESCE(subject, ?), tractor_id = COALESCE(tractor_id, ?) "
                "WHERE event_id = ?",
                (text, origin, event["farm"], event["subject"], event["tractor_id"], event_id))
            gap = _json(known[0]).get("gap")
            if isinstance(gap, int):
                self.store.db.execute("DELETE FROM gaps WHERE gap_id = ? AND reason = 'too_large'",
                                      (gap,))
        if origin == DDS:
            # Published in the order of their numbers: a number below this one
            # that is not here yet has been lost, or is still on its way.
            self.store.db.execute(
                "INSERT INTO streams (stream_id, first_seq, delivered_seq, updated_ms) "
                "VALUES (?, ?, ?, ?) ON CONFLICT (stream_id) DO UPDATE SET "
                "first_seq = MIN(first_seq, excluded.first_seq), delivered_seq = "
                "MAX(COALESCE(delivered_seq, 0), excluded.delivered_seq), "
                "updated_ms = excluded.updated_ms", (stream_id, int(seq), int(seq), received_ms))
        if known is not None and not completes:
            result.duplicates += 1
            return REPEATED
        if completes:
            result.completed += 1
        else:
            result.events += 1
            result.new_events.append(event)
        if run_id is not None:
            result.runs.add(run_id)
            run = self.run(run_id, received_ms)
            if completes and kind not in _TOLD_BY_ITS_DATA:
                # That it happened has been applied; only what is calculated from
                # its details (the summary) has to be done again.
                if run.get("finalized"):
                    self.update_run(run, finalized=0)
            else:
                self._run_event(run, event, result, source, message_seq)
        return COMPLETED if completes else STORED

    def outline_gap(self, event_id: str, gap_id: int) -> None:
        """The gap that says an event's details are missing goes when they come."""
        row = self.store.db.execute("SELECT incomplete FROM events WHERE event_id = ?",
                                    (event_id,)).fetchone()
        if row is not None and row[0] is not None:
            self.store.db.execute(
                "UPDATE events SET incomplete = ? WHERE event_id = ?",
                (json.dumps({**_json(row[0]), "gap": int(gap_id)}, separators=(",", ":")),
                 event_id))

    def _run_event(self, run: Dict[str, Any], event: Dict[str, Any], result: Result,
                   source: int = 0, seq: int = 0) -> None:
        kind, ms, farm, data = event["kind"], event["ms"], event["farm"], event["data"]
        store = self.store
        if run.get("finalized"):
            self.update_run(run, finalized=0)
        if kind == "run.started":
            self.update_run(run, started_ms=ms, **({"farm_start": farm} if farm is not None else {}),
                            **({"farm_day": str(data["day"])} if data.get("day") else {}),
                            **({"continues": str(data["continues"])[:64]}
                               if data.get("continues") else {}))
        elif kind == "run.held":
            store.add_gap("run", "held", ms, run_id=run["run_id"], farm_start=farm,
                          detail="No simulator was reporting; the farm day was paused.")
            if run["state"] != "closed":
                self.update_run(run, state="held")
        elif kind == "run.resumed":
            gap = store.open_gap("run", "held", run_id=run["run_id"])
            if gap:
                store.close_gap(gap["gap_id"], ms, farm)
            if run["state"] != "closed":
                self.update_run(run, state="active")
        elif kind == "run.work_completed":
            self.update_run(run, work_completed=farm)
        elif kind == "run.closed":
            gap = store.open_gap("run", "held", run_id=run["run_id"])
            if gap:
                store.close_gap(gap["gap_id"], ms, farm)
            # A run that was cut off ended at its last known sign of life; when
            # exactly, nobody saw.
            ended = run.get("last_ms") or run.get("last_seen_ms") if data.get("end_unknown") else ms
            self.update_run(run, state="closed", ended_ms=ended,
                            closed_reason=str(data.get("reason") or "unknown")[:_MAX_TEXT],
                            outcome=str(data.get("outcome") or "partial")[:_MAX_TEXT],
                            **_unfinished(data.get("unfinished"), data.get("unfinished_total")),
                            **({"farm_end": farm} if farm is not None else {}),
                            **({"work_completed": float(data["work_completed_min"])}
                               if _finite(data.get("work_completed_min")) is not None else {}))
            if isinstance(data.get("final"), dict):
                self._final(run, data["final"], result, source, seq)

    def _final(self, run: Dict[str, Any], final: Dict[str, Any], result: Result,
               source: int = 0, seq: int = 0) -> None:
        """The last sample of a run, from the record it was closed with: it came
        the way that record came, and says so like any other sample."""
        stamp, farm = _finite(final.get("ts")), _finite(final.get("farm_min"))
        if stamp is None:
            return
        ms = int(round(stamp * 1000))
        for asset, metric, value in final_readings(final):
            number = self._number(catalog.BY_NAME[metric], value)
            if number is None:
                continue
            series = self.store.series_id(run["run_pk"], metric, asset)
            newest = self._newest.get(series, self.store.last_ms(series) or 0)
            if ms <= newest:
                continue                    # a later one got out by itself
            if self.store.add_sample(series, ms, farm, number, FINAL, None, source, seq):
                self._newest[series] = ms
                result.stored += 1
                if run.get("last_ms") is None or ms > run["last_ms"]:
                    run.update(last_ms=ms, _dirty=True)
                    if run.get("first_ms") is None:
                        run["first_ms"] = ms

    def _stream(self, entity: Dict[str, Any], received_ms: int) -> None:
        """How far the producer says its events have been delivered: against
        this, a number that never arrived is a known loss."""
        stream_id = _value(entity, "deliveredStreamId")
        delivered = _finite(_value(entity, "deliveredSeq"))
        if not isinstance(stream_id, str) or delivered is None or not _LOCAL_ID.fullmatch(stream_id):
            return
        same = stream_id == _value(entity, "streamId")
        last = _finite(_value(entity, "lastSeq")) if same else None
        durable = _value(entity, "durable")
        first = self.store.db.execute("SELECT MIN(seq) FROM events WHERE stream_id = ?",
                                      (stream_id,)).fetchone()[0]
        self.store.db.execute(
            "INSERT INTO streams (stream_id, first_seq, delivered_seq, last_seq, durable, "
            "updated_ms) VALUES (?, ?, ?, ?, ?, ?) ON CONFLICT (stream_id) DO UPDATE SET "
            "first_seq = MIN(first_seq, excluded.first_seq), "
            "delivered_seq = MAX(COALESCE(delivered_seq, 0), excluded.delivered_seq), "
            "last_seq = COALESCE(excluded.last_seq, last_seq), "
            "durable = COALESCE(excluded.durable, durable), updated_ms = excluded.updated_ms",
            (stream_id, int(first if first is not None else delivered + 1), int(delivered),
             int(last) if last is not None else None,
             int(durable) if isinstance(durable, bool) else None, received_ms))


def _unfinished(rows: Any, total: Any) -> Dict[str, Any]:
    """What a run left undone, as the producer listed it when it ended."""
    if not isinstance(rows, list):
        return {}
    kept = [{k: v for k, v in row.items() if k in (
        "task_id", "name", "state", "tractor", "deadline_min", "without_progress_min",
        "blocked_reason") and isinstance(v, (str, int, float))}
        for row in rows[:200] if isinstance(row, dict)]
    count = _finite(total)
    return {"unfinished": json.dumps({"total": max(len(kept), int(count or 0)), "tasks": kept},
                                     separators=(",", ":"))}


def _text(value: Any) -> Optional[str]:
    return value[:_MAX_TEXT] if isinstance(value, str) and value else None


_FINAL_GRID = {"grid_draw_kw": "grid.draw_kw", "grid_cap_kw": "grid.cap_kw", "pv_kw": "grid.pv_kw",
               "price_eur_per_kwh": "grid.price_eur_per_kwh", "tariff": "grid.tariff"}
_FINAL_ENERGY = {"grid_import_kwh": "grid.import_kwh", "pv_used_kwh": "grid.pv_used_kwh",
                 "unmet_kwh": "grid.unmet_kwh", "unmet_kw": "grid.unmet_kw",
                 "pv_curtailed_kw": "grid.pv_curtailed_kw"}


def final_readings(final: Dict[str, Any]) -> List[Tuple[str, str, Any]]:
    """(asset, metric, value) of a run's closing record."""
    out: List[Tuple[str, str, Any]] = []

    def take(asset: str, row: Any, names: Dict[str, str]) -> None:
        if isinstance(row, dict):
            out.extend((asset, metric, row[key]) for key, metric in names.items()
                       if row.get(key) is not None)

    grid = final.get("grid") if isinstance(final.get("grid"), dict) else {}
    take("grid", grid, _FINAL_GRID)
    take("grid", grid.get("energy"), _FINAL_ENERGY)
    for section, names in (
            ("tractors", {"soc_pct": "tractor.soc_pct", "energy_kwh": "tractor.energy_kwh",
                          "charging": "tractor.charging"}),
            ("chargers", {"power_kw": "charger.power_kw"}),
            ("motion", {"distance_m": "motion.distance_m", "moving_s": "motion.moving_s"})):
        for asset, row in (final.get(section) or {}).items() \
                if isinstance(final.get(section), dict) else ():
            if _LOCAL_ID.fullmatch(str(asset)):
                take(str(asset), row, names)
    take("farm", final.get("counts"), {state: f"tasks.{state}" for state in (
        "pending", "assigned", "active", "completed", "deferred", "missed")})
    return out


__all__ = ["COMPLETED", "EVENT_KIND", "Ingestor", "NO_RUN", "Observation", "REFUSED",
           "REPEATED", "Result", "STORED", "final_readings", "parse_time"]
