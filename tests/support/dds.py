"""The made-up farm again, this time on its way over ROS 2 and DDS.  Tests ONLY.

What HARVEST's ROS 2 node publishes is built by the real producer; what comes
out here is what Orion-LD was seen to hand on for each message (1.13.0-PRE-1835):
one entity with the one attribute that changed, its time in steps of 10
microseconds in a notification, and only the low 32 bits of the nanoseconds in
the answer to a query.  No ROS, no DDS and no broker are involved.
"""
from __future__ import annotations

import json
from typing import Any, Dict, List, Optional, Tuple

from harvest_integrations.dds import manifest, mapping
from harvest_integrations.dds.observations import Producer

FLEET = manifest.Fleet(("tractor_1", "tractor_2"), ("charger_1", "charger_2"))
_ROWS = {row.topic: row for row in manifest.expand(FLEET)}


def as_notified(topic: str, data: Any, at_ms: float, participant: str = "01.0f.aa",
                queried: bool = False) -> Dict[str, Any]:
    """The entity Orion-LD sends after one message, or shows when asked."""
    row = _ROWS[topic]
    ns = int(at_ms * 1_000_000)
    low = ns & 0xFFFFFFFF
    published = ns // 10_000 if not queried else low - (1 << 32) if low >= 1 << 31 else low
    kind = row.entry.message.rpartition("/")[2] + "_"
    return {"id": row.entity_id, "type": row.entry.entity_type, row.entry.attribute: {
        "type": "Property", "value": {"data": data},
        "participantId": {"type": "Property", "value": participant},
        "ddsDataType": {"type": "Property", "value": f"std_msgs::msg::dds_::{kind}"},
        "publishedAt": {"type": "Property", "value": published}}}


class Wire:
    """HARVEST's ROS 2 node for a :class:`FakeFarm`."""

    def __init__(self, farm: Any, participant: str = "01.0f.aa", stream: Optional[str] = None):
        self.farm, self.participant = farm, participant
        self.producer = Producer(stream=stream, now=lambda: farm.ms / 1000.0 + 0.02)
        #: Every (topic, text, ms) that was published, for sending one again.
        self.log: List[Tuple[str, str, int]] = []

    @property
    def stream(self) -> str:
        return self.producer.stream

    def cycle(self) -> List[Dict[str, Any]]:
        """Everything the node publishes after reading the farm once."""
        entities = [e for e in self.farm.entities() if e["type"] != "FarmRun"]
        messages = self.producer.observations(entities, self.farm.run)
        run = self.producer.run_message(self.farm.run, 1.0)
        return [self._send(*message) for message in ([run] if run else []) + messages]

    def event(self, kind: str, subject: Optional[str] = None, tractor: Optional[str] = None,
              **data: Any) -> Dict[str, Any]:
        """The next record of the outbox, under the number it has there."""
        self.farm.seq += 1
        return self._send(*self.producer.event_message({
            "event_id": f"{self.farm.stream}-{self.farm.seq}", "stream_id": self.farm.stream,
            "seq": self.farm.seq, "kind": kind, "run_id": self.farm.run_id,
            "ts": self.farm.ms / 1000.0, "farm_min": self.farm.farm, "subject": subject,
            "tractor_id": tractor, "data": data}))

    def value(self, topic: str, data: Any, *, at_ms: Optional[float] = None, queried: bool = False
              ) -> Dict[str, Any]:
        return as_notified(topic, data, self.farm.ms + 20 if at_ms is None else at_ms,
                           self.participant, queried)

    def _send(self, topic: str, text: str) -> Dict[str, Any]:
        at = self.farm.ms + 20
        self.log.append((topic, text, at))
        return as_notified(topic, text, at, self.participant)

    def again(self, number: int, queried: bool = False) -> Dict[str, Any]:
        """A message that was sent before, delivered once more."""
        topic, text, at = self.log[number]
        return as_notified(topic, text, at, self.participant, queried)


def text_of(entity: Dict[str, Any]) -> Dict[str, Any]:
    """The document inside a notified entity."""
    return next(json.loads(v["value"]["data"]) for v in entity.values()
                if isinstance(v, dict) and "participantId" in v)


def mapped(sandbox: bool = False) -> Dict[str, Dict[str, str]]:
    return mapping.topics_of(FLEET, sandbox=sandbox)


__all__ = ["FLEET", "Wire", "as_notified", "mapped", "text_of"]
