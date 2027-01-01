"""What HARVEST's ROS 2 node has to say, once a second.  No ROS in here.

:class:`FarmReader` asks HARVEST for its live documents and turns them into
messages for the topics of ``manifest.py``; ``harvest_ros/bridge.py`` publishes
them, and Orion-LD receives them over DDS.  The entities in between are built by
the mapper of the HTTP mirror (``fiware/entities.py``), so that a metric means
the same thing whichever way it reached the broker.

From HARVEST to this node goes HTTP, from this node to the broker goes DDS and
nothing else: neither ``fiware-sync`` nor any HARVEST address is involved in it.

Standard library only (the mapper included): it runs inside a ROS 2 container.
"""
from __future__ import annotations

import json
import time
import urllib.parse
import urllib.request
from collections import Counter
from typing import Any, Callable, Dict, Iterable, List, NamedTuple, Optional

from ..codec import snapshot_from_dict
from ..fiware import entities as mapper
from . import manifest
from .observations import MAX_BYTES, Producer, wire_bytes

STRING, FLOAT32 = manifest.STRING, manifest.FLOAT32
#: The task board and the engine's status change slowly.
SLOW_EVERY_S = 2.0
EVENT_PAGE = 200
#: A node that starts repeats this many events: the ones that happened while
#: nobody published are among them, and their ids tell the rest apart.
EVENTS_REPEATED = 50


class Outgoing(NamedTuple):
    topic: str
    message: str                # STRING or FLOAT32
    data: Any
    content: str                # manifest: OBSERVATION, RUN, EVENT, or a metric


class FarmReader:
    """``cycle()`` returns what is new since the last one, documents first."""

    def __init__(self, url: str, *, period_s: float = 1.0, now: Callable[[], float] = time.time,
                 get: Optional[Callable[[str], Any]] = None, stream: Optional[str] = None,
                 client: str = "ros2-bridge", documents: bool = True):
        self.url, self.period_s, self.client = url.rstrip("/"), period_s, client
        self.documents = documents
        self._now, self._get = now, get or self._http
        self.producer = Producer(stream=stream, now=now)
        self.snapshot: Optional[Dict[str, Any]] = None      # as HARVEST sent it, for /fleet/snapshot
        self.published: Counter = Counter()
        self.errors: Counter = Counter()
        self.last_error = ""
        self._slow: Dict[str, Any] = {}
        self._slow_at = float("-inf")
        self._slow_day: Any = None                          # the farm day they were read in
        #: Parts left out because they were read under another farm day.
        self.left_out: Counter = Counter()
        self._cursor: Optional[str] = None
        self._told: Dict[str, float] = {}                   # device -> its last reading's time
        self._closed: set = set()

    # -- HARVEST --------------------------------------------------------------------
    def _http(self, path: str) -> Any:
        request = urllib.request.Request(self.url + path, headers={"X-Harvest-Client": self.client})
        with urllib.request.urlopen(request, timeout=5.0) as answer:
            return json.loads(answer.read().decode())

    def _ask(self, path: str) -> Optional[Dict[str, Any]]:
        """A document, or None: one that is missing takes only its own part away."""
        try:
            found = self._get(path)
        except Exception as exc:                               # noqa: BLE001
            self.errors[path.partition("?")[0]] += 1
            self.last_error = f"{path.partition('?')[0]}: {exc}"[:200]
            return None
        return found if isinstance(found, dict) and "error" not in found else None

    # -- one second -------------------------------------------------------------------
    def cycle(self) -> List[Outgoing]:
        self.snapshot = self._ask("/api/fleet/snapshot")
        if self.snapshot is None:
            return []
        out = self._documents() if self.documents else []
        out.extend(self._values(self.snapshot))
        self.published.update(row.topic for row in out)
        return out

    def _documents(self) -> List[Outgoing]:
        live = self._live() or {}
        now = self._now()
        run = self.snapshot.get("run")
        day = _day(run)
        if now - self._slow_at >= SLOW_EVERY_S or day != self._slow_day:
            # What is remembered of the task board and of the engines is that of
            # the day it was read in: another day asks again.
            self._slow_at, self._slow_day = now, day
            self._slow = {"tasks": self._ask("/api/tasks"),
                          "integrations": self._ask("/api/integrations/status")}
        out = [Outgoing(topic, STRING, text, manifest.RUN) for topic, text in self._runs(live)]
        out.extend(Outgoing(topic, STRING, text, manifest.OBSERVATION) for topic, text in
                   self.producer.observations(self._entities(live, run), run))
        out.extend(Outgoing(topic, STRING, text, manifest.EVENT) for topic, text in
                   self._events(live))
        return out

    def _entities(self, live: Dict[str, Any], run: Optional[Dict[str, Any]]) -> Iterable[Dict[str, Any]]:
        """What this cycle has to say about the farm day ``run``, the one the
        snapshot was read under.  The other documents were read after it, the
        task board and the engines up to ``SLOW_EVERY_S`` before: a part that
        names another day, or another simulator session, is left out of this
        cycle (``mapper.same_farm_day``) and read again for the next.  Every
        message carries ONE farm day for all its readings, so nothing of
        another day may be among them."""
        stamp = mapper.iso_from_epoch(self._now())
        # A reading keeps the time it was made: what is remembered was read then.
        read_at = mapper.iso_from_epoch(self._slow_at)
        board = self._slow.get("tasks")
        board = board if board and "counts" in board else None
        if not mapper.read_in(run, board):
            board = self._leave_out("tasks")
        entities = mapper.snapshot_to_entities(
            snapshot_from_dict(self.snapshot), stamp, run, (board or {}).get("assignments"))
        if board is None and self._slow.get("tasks"):
            # Which task a tractor has, only the board says: not known this time
            # is not "none".
            for entity in entities:
                entity.pop("currentTask", None)
        motion = live.get("motion") or {}
        if motion.get("tractors") and not (
                mapper.read_in(run, live) and mapper.of_session(run, motion.get("session"))):
            motion = self._leave_out("motion") or {}
        entities.extend(mapper.motion_entities(motion, run, stamp))
        engines, names = mapper.running_engines(self._slow.get("integrations"), motion, run,
                                                read_at)
        if len(engines) < len(names):
            self._leave_out("engines")
        entities.extend(engines)
        if board is not None:
            entities.append(mapper.task_board_entity(board, read_at, run))
        return entities

    def _leave_out(self, part: str) -> None:
        self.left_out[part] += 1
        self._slow_at = float("-inf")           # ask again next time, whatever the hour
        return None

    # -- farm days and events ------------------------------------------------------------
    def _live(self) -> Optional[Dict[str, Any]]:
        query = {"limit": EVENT_PAGE, "last": EVENTS_REPEATED,
                 **({"after": self._cursor} if self._cursor else {})}
        return self._ask("/api/runs/live?" + urllib.parse.urlencode(query))

    def _runs(self, live: Dict[str, Any]) -> Iterable[Any]:
        """The end of a day once, then the day that is running."""
        closed = live.get("last_closed")
        if isinstance(closed, dict) and closed.get("run_id") not in self._closed:
            self._closed.add(closed.get("run_id"))
            yield from filter(None, [self.producer.run_message(closed, self.period_s)])
        yield from filter(None, [self.producer.run_message(live.get("run"), self.period_s)])

    def _events(self, live: Dict[str, Any]) -> Iterable[Any]:
        for event in (live.get("outbox") or {}).get("events") or []:
            self._cursor = str(event["event_id"])
            yield from filter(None, [self.producer.event_message(event)])

    # -- plain numbers ---------------------------------------------------------------------
    def _values(self, snapshot: Dict[str, Any]) -> List[Outgoing]:
        """The scalar topics.  Only what was read, and only when it was read
        again: a missing value is not zero, and an old one is not repeated."""
        out: List[Outgoing] = []
        observed = snapshot.get("observed") or {}

        def news(device: str) -> bool:
            row = observed.get(device)
            if not isinstance(row, dict):
                return True                     # this backend cannot say when it read it
            if row.get("reachable") is False or not row.get("ts") \
                    or self._told.get(device) == row["ts"]:
                return False
            self._told[device] = row["ts"]
            return True

        grid = snapshot.get("grid") or {}
        if news("grid"):
            for key, metric in _GRID_VALUES:
                value = grid.get(key)
                if metric == "grid.tariff":
                    if isinstance(value, str) and value:
                        # A text is measured like a document: the broker passes
                        # on whatever it is handed, and one that is too long
                        # for it is not handed over.
                        if wire_bytes(value) > MAX_BYTES:
                            self.producer.oversized += 1
                            continue
                        out.append(Outgoing(_PLAIN[metric].name, STRING, value, metric))
                elif _is_number(value):
                    out.append(Outgoing(_PLAIN[metric].name, FLOAT32, float(value), metric))
        for tractor in snapshot.get("tractors") or []:
            name = str(tractor.get("id") or "")
            if name and _is_number(tractor.get("soc_pct")) and news(name):
                topic = _PLAIN["tractor.soc_pct"].name.replace("{tractor}", manifest.ros_name(name))
                out.append(Outgoing(topic, FLOAT32, float(tractor["soc_pct"]), "tractor.soc_pct"))
        return out

    # -- for the page -------------------------------------------------------------------------
    def status(self) -> Dict[str, Any]:
        """What was handed to ROS 2; what became of it is for others to say."""
        return {"stream": self.producer.stream, "period_s": self.period_s,
                "documents": dict(self.producer.sent), "published": dict(self.published),
                "too_large": self.producer.oversized, "errors": dict(self.errors),
                "last_error": self.last_error or None,
                # Parts of a cycle that were read under another farm day.
                "left_out": dict(self.left_out)}


_PLAIN = {t.content: t for t in manifest.TOPICS if "." in t.content}
_GRID_VALUES = (("grid_draw_kw", "grid.draw_kw"), ("pv_kw", "grid.pv_kw"),
                ("price_eur_per_kwh", "grid.price_eur_per_kwh"), ("tariff", "grid.tariff"))


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _day(run: Any) -> Any:
    """What tells one farm day from another: its id and its simulator session."""
    return (run.get("run_id"), run.get("session_id")) if isinstance(run, dict) else None


__all__ = ["FLOAT32", "FarmReader", "Outgoing", "STRING"]
