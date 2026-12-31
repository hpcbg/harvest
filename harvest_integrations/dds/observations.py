"""The messages that carry readings, farm days and events over DDS.

A number on a topic does not say when it was measured, which farm day it
belongs to, or whether the one before it was lost.  An OBSERVATION does.  It is
a JSON object in a ``std_msgs/String``, which Orion-LD bridges as it is:

    {"schema": "harvest-observation/1",
     "stream": "5b1c...",             who publishes: new at every start of the node
     "seq": 412,                      its number on this topic, from 1, no holes
     "sent_at": 1798711308.701,       when it was published (UTC, seconds)
     "run_id": "90177975-...",        the farm day, or null: none is running
     "farm_min": 1233.0,              that day's own clock, in minutes
     "readings": [
       {"asset": "tractor_1", "observed_at": 1798711308.636, "reachable": true,
        "metrics": {"tractor.soc_pct": 80.0, "tractor.charging": false}}]}

``observed_at`` is when the SOURCE was read: the device for a battery, the
engine's own step for a speed.  Metric names, units and meaning are those of
``analytics/catalog.py`` and of the Analytics API.

IDENTITY.  A message is ``(topic, stream, seq)``, never its time: two readings
of one millisecond are two readings, and one that is delivered again after a
broker restart is still the same one.  A hole in ``seq`` is a message that was
lost on the way.

A reading is published once.  When a device stops answering, its last values
are not repeated: the reading then says ``"reachable": false`` and has no
metrics.  A reading that is too large for the broker (``manifest.MAX_TEXT``) is
withheld, and its number is spent on a notice that says so:

     "readings": [], "withheld": {"reason": "too_large", "bytes": 20311,
                                  "limit": 16384, "assets": ["tractor_1"]}

``Producer`` builds these from the very entities the HTTP mirror would write, so
both ways to the broker mean the same thing by the same metric; ``parse_*`` is
the receiving side, which repairs nothing and says why it refuses something.

Standard library only: the producer runs inside a ROS 2 container.
"""
from __future__ import annotations

import json
import math
import re
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Tuple

from ..analytics import catalog
from . import manifest

SCHEMA, RUN_SCHEMA, EVENT_SCHEMA = "harvest-observation/1", "harvest-farm-run/1", "harvest-event/1"

MAX_BYTES = manifest.MAX_TEXT
MAX_READINGS = 400
#: Beyond this a JSON number is not exact any more.
MAX_SEQ = 1 << 53


def wire_bytes(text: str) -> int:
    """The size of a text inside the broker's JSON, where quotes are escaped."""
    return len(json.dumps(text, ensure_ascii=False).encode())

#: Entity type of the HTTP mirror -> topic on which its readings travel.
_TOPIC_OF = {
    "FarmEnergySystem": "/harvest/grid/observation",
    "ElectricTractor": "/harvest/tractors/{tractor}/observation",
    "TractorMotion": "/harvest/tractors/{tractor}/observation",
    "ChargingStation": "/harvest/chargers/{charger}/observation",
    "EnergyConsumer": "/harvest/farm/observation",
    "FarmSimulation": "/harvest/farm/observation",
    "FarmTaskBoard": "/harvest/farm/observation",
}
#: DDS entity type -> the metric families its observations may hold.
FAMILIES = {
    manifest.GRID: ("grid", "storage"), manifest.TRACTOR: ("tractor", "motion"),
    manifest.CHARGER: ("charger",), manifest.FARM: ("load", "engine", "tasks"),
}
#: Every family that reaches the broker over DDS.
DDS_FAMILIES = frozenset(name for names in FAMILIES.values() for name in names)

_STREAM = re.compile(r"[A-Za-z0-9\-]{8,64}")
_RUN = re.compile(r"[A-Za-z0-9\-]{8,64}")
_ASSET = re.compile(r"[A-Za-z0-9_.\-]{1,120}")


# --------------------------------------------------------------------------- #
#  Publishing side
# --------------------------------------------------------------------------- #
class Producer:
    """Numbers messages and lets each reading out once."""

    def __init__(self, stream: Optional[str] = None, now=time.time):
        self.stream, self._now = stream or uuid.uuid4().hex, now
        self.sent: Dict[str, int] = {}              # topic -> last number
        self.oversized = 0
        #: (entity type, id, metric) -> the time of the reading last let out
        self._last: Dict[Tuple[str, str, str], int] = {}
        self._reached: Dict[Tuple[str, str], Optional[bool]] = {}
        self._run_text = ""
        self._run_at = 0.0

    def _message(self, topic: str, schema: str, body: Dict[str, Any]) -> Optional[str]:
        """The numbered text, or None when it would be too long for the broker."""
        head = {"schema": schema, "stream": self.stream, "seq": self.sent.get(topic, 0) + 1,
                "sent_at": round(self._now(), 3)}
        text = dump({**head, **body})
        if wire_bytes(text) > MAX_BYTES:
            return None
        self.sent[topic] = head["seq"]
        return text

    def _notice(self, topic: str, schema: str, body: Dict[str, Any], what: Dict[str, Any],
                size: int) -> Optional[Tuple[str, str]]:
        """Says, under a number of its own, that something was too large."""
        self.oversized += 1
        text = self._message(topic, schema, {**body, "withheld": {
            "reason": "too_large", "bytes": size, "limit": MAX_BYTES, **what}})
        return (topic, text) if text is not None else None

    # -- readings -------------------------------------------------------------
    def observations(self, entities: Iterable[Dict[str, Any]], run: Optional[Dict[str, Any]]
                     ) -> List[Tuple[str, str]]:
        """``(topic, text)`` for every device with something new to say.

        ``entities``: what ``fiware/entities.py`` builds.  A tractor whose data
        come from real telemetry is left to its own path.
        """
        by_topic: Dict[str, List[Dict[str, Any]]] = {}
        for entity in entities:
            kind, local = _identity(entity)
            topic = _TOPIC_OF.get(kind)
            if topic is None or "dataSource" in entity:
                continue
            for reading in self._readings(kind, local, entity):
                name = re.sub(r"\{\w+\}", manifest.ros_name(local), topic)
                by_topic.setdefault(name, []).append(reading)
        active = isinstance(run, dict) and run.get("run_id") and run.get("state") == "active"
        body = {"run_id": str(run["run_id"]) if active else None}
        if active and _number(run.get("farm_min")) is not None:
            body["farm_min"] = round(float(run["farm_min"]), 2)
        out: List[Tuple[str, str]] = []
        for topic, readings in by_topic.items():
            out.extend(self._split(topic, body, readings))
        return out

    def _split(self, topic: str, body: Dict[str, Any], readings: List[Dict[str, Any]]
               ) -> List[Tuple[str, str]]:
        """As few messages as the size limit allows."""
        text = self._message(topic, SCHEMA, {**body, "readings": readings})
        if text is not None:
            return [(topic, text)]
        if len(readings) == 1:
            size = wire_bytes(dump({**body, "readings": readings}))
            notice = self._notice(topic, SCHEMA, {**body, "readings": []},
                                  {"assets": [readings[0]["asset"]]}, size)
            return [notice] if notice else []
        half = len(readings) // 2
        return self._split(topic, body, readings[:half]) + self._split(topic, body, readings[half:])

    def _readings(self, kind: str, local: str, entity: Dict[str, Any]) -> List[Dict[str, Any]]:
        asset = catalog.asset_of(kind, local)
        groups: Dict[int, Dict[str, Any]] = {}
        for metric in catalog.BY_ENTITY.get(kind, ()):
            name, _, key = metric.attribute.partition(".")
            found = entity.get(name)
            if not isinstance(found, dict):
                continue
            value = found.get("value")
            if key:
                value = value.get(key) if isinstance(value, dict) else None
            stamp = _milliseconds(found.get("observedAt"))
            if value is None or stamp is None or (
                    isinstance(value, float) and not math.isfinite(value)):
                continue
            # Out already?  Told by the SAME time, not by an earlier one: the
            # attributes of one device are read at different moments, and the
            # clock of its computer may be set back.
            if self._last.get((kind, local, metric.name)) == stamp:
                continue
            self._last[(kind, local, metric.name)] = stamp
            groups.setdefault(stamp, {})[metric.name] = value
        reach = (entity.get("reachable") or {}).get("value")
        reach = reach if isinstance(reach, bool) else None
        known = self._reached.get((kind, local))
        self._reached[(kind, local)] = reach
        if reach is False:                  # what it last said is not repeated
            return [{"asset": asset, "observed_at": round(self._now(), 3), "reachable": False,
                     "metrics": {}}] if known is not False else []
        return [{"asset": asset, "observed_at": stamp / 1000.0, "metrics": groups[stamp],
                 **({"reachable": reach} if reach is not None else {})}
                for stamp in sorted(groups)]

    # -- the farm day ------------------------------------------------------------
    def run_message(self, run: Optional[Dict[str, Any]], period_s: float,
                    every_s: float = 10.0) -> Optional[Tuple[str, str]]:
        """The farm day, when it changed or was last told ``every_s`` ago."""
        if not isinstance(run, dict) or not run.get("run_id"):
            return None
        told = {k: v for k, v in run.items() if k != "farm_min"}
        text = dump(told)
        if text == self._run_text and self._now() - self._run_at < every_s:
            return None
        topic = "/harvest/farm/run"
        self._run_text, self._run_at = text, self._now()
        out = self._message(topic, RUN_SCHEMA, {"period_s": period_s, "run": run})
        if out is not None:
            return topic, out
        # A very large farm: its identity and state, without the configuration.
        return self._notice(topic, RUN_SCHEMA, {
            "period_s": period_s, "run": {k: v for k, v in run.items() if k != "config"}},
            {"parts": ["config"]}, wire_bytes(text))

    # -- events --------------------------------------------------------------------
    def event_message(self, event: Dict[str, Any]) -> Optional[Tuple[str, str]]:
        """One record of the outbox (runs.py) under the number it already has."""
        topic = "/harvest/farm/event"
        out = self._message(topic, EVENT_SCHEMA, {"event": event})
        if out is not None:
            return topic, out
        # What happened, without the details; those stay in the outbox, from
        # which the event also reaches the broker complete.
        return self._notice(topic, EVENT_SCHEMA,
                            {"event": {k: v for k, v in event.items() if k != "data"}},
                            {"parts": ["data"]}, wire_bytes(dump(event)))


def _identity(entity: Dict[str, Any]) -> Tuple[str, str]:
    kind = str(entity.get("type") or "")
    return kind, str(entity.get("id") or "")[len(f"{catalog.URN}{kind}:"):]


def dump(value: Any) -> str:
    return json.dumps(value, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def _milliseconds(stamp: Any) -> Optional[int]:
    from ..analytics.ingest import parse_time                 # noqa: PLC0415
    return parse_time(stamp)


# --------------------------------------------------------------------------- #
#  Receiving side
# --------------------------------------------------------------------------- #
@dataclass
class Reading:
    asset: str
    observed_ms: int
    metrics: Dict[str, Any]
    reachable: Optional[bool] = None


@dataclass
class Message:
    stream: str
    seq: int
    sent_ms: int
    run_id: Optional[str] = None
    farm_min: Optional[float] = None
    readings: List[Reading] = field(default_factory=list)
    #: What the publisher left out because the broker could not have taken it.
    withheld: Optional[Dict[str, Any]] = None


class Refused(ValueError):
    """Not a message of this contract; ``args[0]`` is a word for the counters."""


def parse_observation(document: Any, entity_type: str, local_id: str) -> Message:
    if not isinstance(document, dict) or document.get("schema") != SCHEMA:
        raise Refused("dds_schema")
    message = _head(document)
    run_id = document.get("run_id")
    if run_id is not None and not (isinstance(run_id, str) and _RUN.fullmatch(run_id)):
        raise Refused("run_id")
    message.run_id, message.farm_min = run_id, _number(document.get("farm_min"))
    rows = document.get("readings")
    if not isinstance(rows, list) or len(rows) > MAX_READINGS:
        raise Refused("dds_readings")
    own = manifest.asset_of(entity_type, local_id)
    families = FAMILIES.get(entity_type, ())
    for row in rows:
        if not isinstance(row, dict) or not isinstance(row.get("metrics", {}), dict):
            raise Refused("dds_readings")
        asset, observed = row.get("asset", own), _instant(row.get("observed_at"))
        if not isinstance(asset, str) or not _ASSET.fullmatch(asset):
            raise Refused("entity_id")
        if entity_type != manifest.FARM and asset != own:
            raise Refused("dds_asset")          # one attribute, one device
        if observed is None:
            raise Refused("no_observation_time")
        metrics = row.get("metrics", {})
        if any(str(name).partition(".")[0] not in families for name in metrics):
            raise Refused("dds_metric")
        reach = row.get("reachable")
        message.readings.append(Reading(asset, observed, metrics,
                                        reach if isinstance(reach, bool) else None))
    return message


def parse_run(document: Any) -> Tuple[Message, Dict[str, Any], Optional[float]]:
    """``(head, the run document, seconds between two observations)``"""
    if not isinstance(document, dict) or document.get("schema") != RUN_SCHEMA:
        raise Refused("dds_schema")
    run = document.get("run")
    if not isinstance(run, dict) or not isinstance(run.get("run_id"), str) \
            or not _RUN.fullmatch(run["run_id"]):
        raise Refused("run_id")
    return _head(document), run, _number(document.get("period_s"))


def parse_event(document: Any) -> Tuple[Message, Dict[str, Any]]:
    if not isinstance(document, dict) or document.get("schema") != EVENT_SCHEMA:
        raise Refused("dds_schema")
    event = document.get("event")
    if not isinstance(event, dict) or _instant(event.get("ts")) is None \
            or not isinstance(event.get("event_id"), str) or not _ASSET.fullmatch(event["event_id"]):
        raise Refused("event")
    return _head(document), event


def _head(document: Dict[str, Any]) -> Message:
    stream, seq, sent = document.get("stream"), document.get("seq"), _instant(document.get("sent_at"))
    if not isinstance(stream, str) or not _STREAM.fullmatch(stream):
        raise Refused("dds_stream")
    if isinstance(seq, bool) or not isinstance(seq, int) or not 1 <= seq <= MAX_SEQ:
        raise Refused("dds_sequence")
    if sent is None:
        raise Refused("dds_time")
    withheld = document.get("withheld")
    return Message(stream, seq, sent,
                   withheld=withheld if isinstance(withheld, dict) else None)


def _number(value: Any) -> Optional[float]:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        return None
    return float(value)


def _instant(seconds: Any) -> Optional[int]:
    """Seconds since 1970 as milliseconds, if that can be a time at all."""
    value = _number(seconds)
    return int(round(value * 1000.0)) if value is not None and 0 < value < 4e10 else None


__all__ = ["DDS_FAMILIES", "EVENT_SCHEMA", "FAMILIES", "MAX_BYTES", "Message", "Producer",
           "RUN_SCHEMA", "Reading", "Refused", "SCHEMA", "dump", "parse_event",
           "parse_observation", "parse_run", "wire_bytes"]
