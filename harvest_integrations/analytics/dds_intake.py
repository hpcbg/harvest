"""What Orion-LD received over DDS, on its way into the history.

The entities whose type starts with ``Ros`` are written by the broker's own DDS
module, one attribute per ROS 2 topic (``dds/manifest.py``).  Their attributes
hold a MESSAGE, not a reading:

* an ``observation`` document names its publisher, its number, the farm day and
  the time each device was read (``dds/observations.py``).  That is what the
  history is made of.  Its identity is (topic, publisher, number): a message the
  broker hands out again after a restart is recognised whatever its time, and a
  hole in the numbers is a loss with a size;
* a plain number (``/harvest/grid/draw_kw``) says none of this.  Next to its
  document it is the same reading once more, and ignored.  From a publisher that
  sends nothing else it is kept as what it is: a value, the time it was
  published, and no farm day.  It goes into a recording of its own, one per day
  (``ros2-2026-12-31``), and never into a farm day it did not name;
* ``"uninitialized"`` is the broker's word for "nothing yet", and no sample.

A topic has one publisher at a time.  A new one replaces the old (a restarted
node); if the old one goes on publishing nevertheless, there are two, its
messages are refused, and the topic is reported.

A value the broker is ASKED for does not say how old it is (``dds/values.py``).
A document says so itself.  A plain value read back that way is stored only if
the look before it, a moment ago, showed another one.

TWO FORMS, TWO ACCOUNTS.  Documents and plain values reach the collector by a
subscription each, and either may fail alone.  When each last came in, and when
it last added to the history, is therefore kept per form (:data:`FORMS`), and
when a reading was last stored per RUN: values that are kept as a recording of
their own say nothing about the farm day, which is made of documents.
"""
from __future__ import annotations

import datetime as _dt
import json
from collections import deque
from typing import Any, Deque, Dict, List, Optional, Set, Tuple

from ..dds import manifest, observations, values
from ..dds.observations import Message, Refused
from . import catalog
from .store import DDS, HistoryStore

#: A plain value waits this long for the document that may come with it.
COMPANION_WAIT_MS, COMPANION_MS = 3_000, 15_000
#: Farm time holds for readings this close to it (see ingest.FARM_CLOCK_REACH_MS).
_FARM_REACH_MS = 3_000
RECORDING_PREFIX = "ros2-"
#: A recording without news for this long is over, until there is some.
RECORDING_SILENT_MS = 60_000
#: A publisher that was replaced may take over again when the newer one has been
#: silent for this long.
TAKEOVER_MS = 15_000
#: Two publishers on one topic are reported for this long after they were seen.
RIVAL_MS = 30_000
_MAX_HOLES = 200

NEW, LATE_ARRIVAL, REPEATED = "new", "late", "repeated"
#: The two forms in which readings travel (dds/manifest.py).
DOCUMENTS, VALUES = "documents", "values"
FORMS = (DOCUMENTS, VALUES)
_MAX_RUNS = 8


class DdsIntake:
    """Owns the ``sources`` table.  Runs inside the ingestor's transaction."""

    def __init__(self, store: HistoryStore, ingestor: Any):
        self.store, self.ingestor = store, ingestor
        self._sources: Dict[Tuple[str, str], Dict[str, Any]] = {}
        self._current: Dict[str, str] = {}              # topic -> the stream that counts
        self._replaced: Dict[str, Set[str]] = {}        # topic -> streams a newer one replaced
        #: (type, id, attribute) -> (as last seen, when, whether it was taken in)
        self._seen: Dict[Tuple[str, str, str], Tuple[Dict[str, Any], int, bool]] = {}
        #: (type, id) -> its last documents: (when it came, from which participant)
        self._documents: Dict[Tuple[str, str], Deque[Tuple[int, Optional[str]]]] = {}
        self._waiting: Deque[Tuple[int, manifest.Topic, str, values.Sample, int]] = deque()
        #: For the collector's status: what each mapped attribute holds.
        self.states: Dict[Tuple[str, str, str], str] = {}
        self.received_ms: Optional[int] = None          # when a DDS message last came in
        self.stored_ms: Optional[int] = None            # when one last added to the history
        #: The same, for each form on its own.  A plain value "came in" when it
        #: was new here, whether or not it is kept beside its document.
        self.forms: Dict[str, Dict[str, Optional[int]]] = {
            form: {"received_ms": None, "stored_ms": None} for form in FORMS}
        #: run -> when a reading of it was last stored from DDS
        self._kept: Dict[str, int] = {}
        self.undated = 0                                # plain values read back too late
        self.rivals: Dict[str, int] = {}                # topic -> when two publishers were seen

    def forget(self) -> None:
        """After a rollback, only what the database holds is true."""
        self._sources.clear()
        self._current.clear()
        self._replaced.clear()
        self._seen.clear()

    # ----------------------------------------------------------------- entry --
    def take(self, kind: str, local_id: str, entity: Dict[str, Any], received_ms: int,
             reconciled: bool, result: Any) -> None:
        for (entity_type, attribute), entry in manifest.BY_ATTRIBUTE.items():
            found = values.attribute(entity, attribute) if entity_type == kind else None
            if found is None:
                continue                # this notification is about another attribute
            key = (kind, local_id, attribute)
            state = self.states[key] = values.state(found)
            if state not in (values.REAL, values.OVERSIZED):
                continue
            before = self._seen.get(key)
            again = before is not None and values.same(found, before[0])
            self._seen[key] = (found, received_ms, bool(again and before[2]))
            if state == values.OVERSIZED:
                if not again:
                    self._oversized(kind, local_id, found, received_ms, result)
            elif "." in entry.content:
                if not (again and before[2]):
                    self._plain(entry, local_id, key, found, before, received_ms)
            else:
                sample = values.read(found)
                document = values.document(sample.data)
                try:
                    if document is None:
                        raise Refused("dds_json")
                    self._document(entry, _topic(entry, local_id), kind, local_id, document,
                                   sample, received_ms, reconciled, result)
                except Refused as refused:
                    if not again:       # the same text read back is refused only once
                        result.reject(str(refused.args[0]))

    def _plain(self, entry: manifest.Topic, local_id: str, key: Tuple[str, str, str],
               found: Dict[str, Any], before: Any, received_ms: int) -> None:
        sample = values.read(found)
        ms = sample.published_ms
        if ms is None and before is not None and received_ms - before[1] <= values.RECENT_MS \
                and not values.same(found, before[0]):
            ms = values.recent_ms(sample.low, received_ms)
        if ms is None:
            self.undated += before is not None and not values.same(found, before[0])
            return
        self._seen[key] = (found, received_ms, True)
        self.forms[VALUES]["received_ms"] = received_ms
        self._waiting.append((received_ms, entry, local_id, sample, ms))

    def _oversized(self, kind: str, local_id: str, found: Dict[str, Any], received_ms: int,
                   result: Any) -> None:
        """Lost in the broker: its publisher should have held it back."""
        result.reject("dds_oversized")
        self.received_ms = self.forms[DOCUMENTS]["received_ms"] = received_ms
        self.store.add_gap(
            "dds", "too_large", received_ms, received_ms, asset_id=manifest.asset_of(kind, local_id),
            detail="A message was longer than the broker takes (about 65500 characters). It kept "
                   "nothing of it.")

    def _document(self, entry: manifest.Topic, topic: str, kind: str, local_id: str,
                  document: Dict[str, Any], sample: values.Sample, received_ms: int,
                  reconciled: bool, result: Any) -> None:
        period: Optional[float] = None
        payload: Optional[Dict[str, Any]] = None
        if entry.content == manifest.OBSERVATION:
            message = observations.parse_observation(document, kind, local_id)
        elif entry.content == manifest.RUN:
            message, payload, period = observations.parse_run(document)
        else:
            message, payload = observations.parse_event(document)
        if entry.content == manifest.OBSERVATION:
            self._documents.setdefault((kind, local_id), deque(maxlen=20)).append(
                (received_ms, sample.participant))
        asset = manifest.asset_of(kind, local_id)
        source = self._source(topic, message.stream, entry.content, sample.participant, message)
        if not self._is_the_publisher(topic, message, source, received_ms):
            result.reject("dds_second_publisher")
            return
        order = self._number(source, message, asset, reconciled)
        if order == REPEATED:
            if not reconciled:
                result.duplicates += 1
            return
        self.received_ms = self.forms[DOCUMENTS]["received_ms"] = received_ms
        if message.withheld and entry.content != manifest.EVENT:
            self._withheld(source, message, asset, result)
        before, readings = result.stored + result.events, result.stored
        if entry.content == manifest.OBSERVATION:
            if not reconciled:
                self.ingestor.origins.dds_heard_ms = received_ms
            self._readings(message, source["source_id"], received_ms, reconciled, result)
            if result.stored > readings and message.run_id is not None:
                self._keep(message.run_id, received_ms)
        elif entry.content == manifest.RUN:
            self._run(payload, period, message, received_ms, result)
        else:
            self._event(payload, message, source, asset, received_ms, result)
        if result.stored + result.events > before:
            self.stored_ms = self.forms[DOCUMENTS]["stored_ms"] = received_ms

    def _keep(self, run_id: str, received_ms: int) -> None:
        """A reading of this run was stored from DDS just now."""
        self._kept.pop(run_id, None)                    # the newest last
        self._kept[run_id] = received_ms
        while len(self._kept) > 4 * _MAX_RUNS:
            del self._kept[next(iter(self._kept))]

    # ------------------------------------------------------------- publishers --
    def _source(self, topic: str, stream: str, kind: str, participant: Optional[str],
                message: Optional[Message], at_ms: Optional[int] = None) -> Dict[str, Any]:
        key = (topic, stream)
        source = self._sources.get(key)
        if source is None:
            at = message.sent_ms if message is not None else int(at_ms or 0)
            self.store.db.execute(
                "INSERT OR IGNORE INTO sources (topic, stream, kind, participant, first_ms, last_ms) "
                "VALUES (?, ?, ?, ?, ?, ?)", (topic, stream, kind, participant, at, at))
            source = dict(self.store.db.execute(
                "SELECT * FROM sources WHERE topic = ? AND stream = ?", key).fetchone())
            source["holes"] = json.loads(source["holes"]) if source["holes"] else []
            source["dirty"] = True
            if len(self._sources) > 2000:
                self.flush()
                self._sources.clear()
            self._sources[key] = source
        if participant:
            source["participant"] = participant
        return source

    def _is_the_publisher(self, topic: str, message: Message, source: Dict[str, Any],
                          received_ms: int) -> bool:
        """Two nodes on one topic would tell everything twice: the newer counts."""
        current = self._current.get(topic)
        if current is None:
            row = self.store.db.execute(
                "SELECT stream FROM sources WHERE topic = ? AND first_seq IS NOT NULL "
                "ORDER BY source_id DESC LIMIT 1", (topic,)).fetchone()
            current = self._current[topic] = row[0] if row else message.stream
        if current == message.stream:
            return True
        old = self._replaced.setdefault(topic, set())
        newer = self._sources.get((topic, current)) or self._source(
            topic, current, source["kind"], None, None, at_ms=message.sent_ms)
        if (message.stream not in old and source["first_seq"] is None) \
                or message.sent_ms - newer["last_ms"] > TAKEOVER_MS:
            old.add(current)
            old.discard(message.stream)
            self._current[topic] = message.stream
            return True
        if source["last_seq"] is not None and message.seq <= source["last_seq"]:
            return True                 # an old message delivered again; its number settles it
        # Its number is spent all the same: refused is not lost.
        source.update(first_seq=source["first_seq"] or message.seq, last_seq=message.seq, dirty=True)
        self.rivals[topic] = received_ms
        return False

    def _number(self, source: Dict[str, Any], message: Message, asset: str, reconciled: bool
                ) -> str:
        """Is this number new, was it missing, or is it here already?

        What is known of a publisher is the range of its numbers that was heard,
        ``first_seq`` to ``last_seq``, and the holes in it.  Inside the range a
        number that fills no hole is here already.  OUTSIDE it nothing is known:
        the first number heard is not the first one published (the collector
        came later, or the newest message was read back from the broker while
        the ones before it were still on their way).  A number below the range
        is therefore a message like any other, the range begins with it from
        then on, and what lies between it and the old beginning was published
        and has not arrived."""
        seq, last = message.seq, source["last_seq"]
        if last is None:
            source.update(first_seq=seq, last_seq=seq, received=1, first_ms=message.sent_ms,
                          last_ms=message.sent_ms, dirty=True)
            return NEW
        if seq > last:
            if seq > last + 1:
                self._hole(source, last + 1, seq - 1, source["last_ms"],
                           max(source["last_ms"], message.sent_ms), message, asset)
            source.update(last_seq=seq, received=source["received"] + 1,
                          last_ms=max(source["last_ms"], message.sent_ms), dirty=True)
            return NEW
        first = source["first_seq"]
        if first is not None and seq < first:
            began = min(source["first_ms"], message.sent_ms)
            if seq < first - 1:
                self._hole(source, seq + 1, first - 1, began, source["first_ms"], message, asset,
                           before=True)
            source.update(first_seq=seq, first_ms=began, received=source["received"] + 1,
                          dirty=True)
            return LATE_ARRIVAL
        for hole in source["holes"]:
            if hole[0] <= seq <= hole[1]:
                self._fill(source, hole, seq)
                source.update(received=source["received"] + 1, missing=source["missing"] - 1,
                              dirty=True)
                return LATE_ARRIVAL
        if not reconciled:
            source.update(duplicates=source["duplicates"] + 1, dirty=True)
        return REPEATED

    def _hole(self, source: Dict[str, Any], first: int, last: int, start_ms: int, end_ms: int,
              message: Message, asset: str, before: bool = False) -> None:
        """Numbers ``first`` to ``last`` were published between the two moments
        and are not here.  ``before``: the message that shows it was sent before
        them, not after."""
        gap = self.store.add_gap(
            "dds", "messages_lost", start_ms, end_ms, asset_id=asset, run_id=message.run_id,
            detail=_lost(first, last),
            **({"farm_start": message.farm_min} if before else {"farm_end": message.farm_min}))
        source["holes"].append([first, last, gap])
        del source["holes"][:-_MAX_HOLES]
        source.update(missing=source["missing"] + last - first + 1, dirty=True)

    def _fill(self, source: Dict[str, Any], hole: List[int], seq: int) -> None:
        first, last, gap = hole
        source["holes"].remove(hole)
        left = [part for part in ([first, seq - 1, gap], [seq + 1, last, gap]) if part[0] <= part[1]]
        source["holes"].extend(left)
        remaining = sorted(h for h in source["holes"] if h[2] == gap)
        if remaining:
            self.store.db.execute("UPDATE gaps SET detail = ? WHERE gap_id = ?", (
                _lost(remaining[0][0], remaining[-1][1], sum(h[1] - h[0] + 1 for h in remaining)),
                gap))
        else:
            self.store.db.execute("DELETE FROM gaps WHERE gap_id = ?", (gap,))

    def _withheld(self, source: Dict[str, Any], message: Message, asset: str, result: Any) -> int:
        """The publisher left something out: counted on its topic, and a gap
        where the history lacks it.  Returns that gap."""
        what = message.withheld or {}
        size, limit = what.get("bytes"), what.get("limit")
        assets = [a for a in what.get("assets") or () if isinstance(a, str)] or [asset]
        source.update(withheld=source["withheld"] + 1, dirty=True)
        result.withheld += 1
        return self.store.add_gap(
            "dds", "too_large", message.sent_ms, message.sent_ms, asset_id=assets[0][:120],
            run_id=message.run_id, farm_start=message.farm_min, farm_end=message.farm_min,
            detail=f"The publisher held back {size} bytes; the broker takes {limit}."
            if isinstance(size, int) and isinstance(limit, int) else
            "The publisher held back a message that was too large for the broker.")

    # --------------------------------------------------------------- contents --
    def _readings(self, message: Message, source: int, received_ms: int, reconciled: bool,
                  result: Any) -> None:
        for reading in message.readings:
            if reading.reachable is not None:
                result.reachable.append((reading.asset, reading.observed_ms, reading.reachable))
            if not reading.metrics:
                continue
            if message.run_id is None:
                result.outside_run += 1
                continue
            run = self.ingestor.run(message.run_id, received_ms)
            result.runs.add(message.run_id)
            farm = message.farm_min
            if abs(message.sent_ms - reading.observed_ms) > _FARM_REACH_MS:
                farm = None
            for name, value in reading.metrics.items():
                metric = catalog.BY_NAME.get(name)
                if metric is None:
                    result.reject("dds_metric")
                    continue
                self.ingestor.store_reading(run, metric, reading.asset, reading.observed_ms, value,
                                            farm, received_ms, reconciled, result,
                                            source=source, seq=message.seq)

    def _run(self, run: Dict[str, Any], period: Optional[float], message: Message,
             received_ms: int, result: Any) -> None:
        from ..fiware.entities import iso_from_epoch, run_entity       # noqa: PLC0415
        try:
            entity = run_entity(run, period or 1.0, iso_from_epoch(message.sent_ms / 1000.0))
        except (KeyError, TypeError, ValueError):
            result.reject("run")
            return
        self.ingestor.run_entity(run["run_id"], entity, received_ms, result, origin=DDS)

    def _event(self, event: Dict[str, Any], message: Message, source: Dict[str, Any], asset: str,
               received_ms: int, result: Any) -> None:
        """An event, or the outline of one that was too large for one text.  The
        whole record comes over HTTP (the outbox): where that is here already,
        nothing is missing, and the outline is one more copy of it."""
        notice = message.withheld
        parts = [p for p in (notice or {}).get("parts") or () if isinstance(p, str)] \
            or (["data"] if notice else [])
        became = self.ingestor.store_event({
            "event_id": event["event_id"], "stream_id": event.get("stream_id"),
            "seq": event.get("seq"), "run_id": event.get("run_id"), "kind": event.get("kind"),
            "ms": int(round(float(event["ts"]) * 1000)), "farm": event.get("farm_min"),
            "subject": event.get("subject"), "tractor_id": event.get("tractor_id"),
            "data": event.get("data")}, received_ms, result, origin=DDS, missing=parts,
            source=source["source_id"], message_seq=message.seq)
        if not notice:
            return
        if became != self.ingestor.STORED:
            # Held back on this way and whole in the history: counted on the
            # topic, and no gap.
            source.update(withheld=source["withheld"] + 1, dirty=True)
            return
        message.run_id = event.get("run_id") if isinstance(event.get("run_id"), str) else None
        message.farm_min = event.get("farm_min") if isinstance(
            event.get("farm_min"), (int, float)) else None
        self.ingestor.outline_gap(event["event_id"],
                                  self._withheld(source, message, asset, result))

    # ------------------------------------------------------- values on their own --
    def due(self, now_ms: int, result: Any) -> None:
        """Decide about the plain values that have waited long enough."""
        while self._waiting and now_ms - self._waiting[0][0] >= COMPANION_WAIT_MS:
            received_ms, entry, local_id, sample, ms = self._waiting.popleft()
            near = {who for at, who in self._documents.get((entry.entity_type, local_id), ())
                    if abs(at - received_ms) <= COMPANION_MS}
            if not near:
                self._value(entry, local_id, sample, ms, received_ms, result)
            elif sample.participant and None not in near and sample.participant not in near:
                # The documents of this device come from another node.  (The last
                # values of a node that was restarted have its own beside them.)
                self.rivals[_topic(entry, local_id)] = received_ms

    def _value(self, entry: manifest.Topic, local_id: str, sample: values.Sample, ms: int,
               received_ms: int, result: Any) -> None:
        metric, asset = catalog.BY_NAME[entry.content], manifest.asset_of(entry.entity_type, local_id)
        day = _dt.datetime.fromtimestamp(ms / 1000.0, _dt.timezone.utc).date().isoformat()
        run = self.ingestor.run(RECORDING_PREFIX + day, received_ms)
        source = self._source(_topic(entry, local_id), sample.participant or "unknown", "value",
                              sample.participant, None, at_ms=ms)
        if sample.stamp is None and self.store.db.execute(
                "SELECT 1 FROM samples WHERE series_id = ? AND source = ? AND ms BETWEEN ? AND ?",
                (self.store.series_id(run["run_pk"], metric.name, asset), source["source_id"],
                 ms - 1, ms + 1)).fetchone():
            return                      # read back from the broker, and here already
        self._open_recording(run, ms, received_ms)
        result.runs.add(run["run_id"])
        self.received_ms = received_ms
        if self.ingestor.store_reading(
                run, metric, asset, ms, sample.data, None, received_ms, sample.stamp is None, result,
                source=source["source_id"], seq=sample.stamp or ms * 100):
            self.stored_ms = self.forms[VALUES]["stored_ms"] = received_ms
            self._keep(run["run_id"], received_ms)
            source.update(received=source["received"] + 1, last_ms=max(source["last_ms"], ms),
                          dirty=True)

    def _open_recording(self, run: Dict[str, Any], ms: int, received_ms: int) -> None:
        fields: Dict[str, Any] = {"last_seen_ms": max(received_ms, run.get("last_seen_ms") or 0)}
        if run["source_kind"] != "ros":
            fields.update(source_kind="ros", time_base="utc", started_ms=ms, state="active",
                          farm_name="ROS 2 values without a farm day")
        elif run["state"] == "closed":
            fields.update(state="active", closed_reason=None, ended_ms=None, finalized=0)
        self.ingestor.update_run(run, **fields)

    def close_silent(self, now_ms: int) -> None:
        for row in self.store.db.execute(
                "SELECT run_id, last_ms FROM runs WHERE source_kind = 'ros' AND state != 'closed' "
                "AND last_seen_ms < ?", (now_ms - RECORDING_SILENT_MS,)).fetchall():
            run = self.ingestor.run(row["run_id"], now_ms)
            self.ingestor.update_run(run, state="closed", closed_reason="source_silent",
                                     ended_ms=row["last_ms"])

    # ---------------------------------------------------------------- the rest --
    def flush(self) -> None:
        for source in self._sources.values():
            if source.pop("dirty", False):
                self.store.db.execute(
                    "UPDATE sources SET participant = ?, first_seq = ?, last_seq = ?, received = ?, "
                    "duplicates = ?, missing = ?, withheld = ?, holes = ?, first_ms = ?, "
                    "last_ms = ? WHERE source_id = ?",
                    (source["participant"], source["first_seq"], source["last_seq"],
                     source["received"], source["duplicates"], source["missing"],
                     source["withheld"], json.dumps(source["holes"], separators=(",", ":")),
                     source["first_ms"], source["last_ms"], source["source_id"]))

    def status(self) -> Dict[str, Any]:
        """What the collector knows of the DDS side, for its status."""
        counts: Dict[str, int] = {}
        for state in self.states.values():
            counts[state] = counts.get(state, 0) + 1
        rows = [dict(r) for r in self.store.db.execute(
            "SELECT topic, stream, kind, participant, first_seq, last_seq, received, duplicates, "
            "missing, withheld, first_ms, last_ms FROM sources WHERE source_id IN "
            "(SELECT MAX(source_id) FROM sources GROUP BY topic) ORDER BY topic LIMIT 60")]
        # The days and recordings that are being made of DDS data, the newest
        # first: a farm day of documents, a recording of values on their own.
        runs = [{"run_id": row["run_id"], "form": VALUES if row["source_kind"] == "ros"
                 else DOCUMENTS, "stored_ms": self._kept.get(row["run_id"])}
                for row in self.store.db.execute(
                    "SELECT run_id, source_kind FROM runs WHERE state = 'active' AND run_pk IN "
                    "(SELECT run_pk FROM origins WHERE origin = 'dds') ORDER BY run_pk DESC "
                    "LIMIT ?", (_MAX_RUNS,))]
        recording = bool(runs)
        newest = max(self.received_ms or 0, *self.rivals.values(), 0)
        self.rivals = {t: at for t, at in self.rivals.items() if newest - at < RIVAL_MS}
        outlines = self.store.db.execute(
            "SELECT COUNT(*), MIN(received_ms), MAX(received_ms) FROM events "
            "WHERE incomplete IS NOT NULL").fetchone()
        return {"received_ms": self.received_ms, "stored_ms": self.stored_ms,
                "forms": {form: dict(times) for form, times in self.forms.items()},
                "recording": recording, "runs": runs, "attributes": counts, "topics": rows,
                "undated": self.undated, "second_publisher": dict(self.rivals),
                # Events of which only the outline is here; their record is
                # expected over HTTP.
                "outlines": {"count": int(outlines[0]), "oldest_ms": outlines[1],
                             "newest_ms": outlines[2]}}


def _topic(entry: manifest.Topic, local_id: str) -> str:
    return entry.name.replace("{tractor}", manifest.ros_name(local_id)).replace(
        "{charger}", manifest.ros_name(local_id))


def _lost(first: int, last: int, count: Optional[int] = None) -> str:
    count = last - first + 1 if count is None else count
    return (f"{count} message{'s' if count != 1 else ''} never arrived "
            f"(number {first}{f' to {last}' if last != first else ''}).")


__all__ = ["DOCUMENTS", "DdsIntake", "FORMS", "RECORDING_PREFIX", "VALUES"]
