"""Which ROS 2 topic is which NGSI-LD attribute: the one list all sides use.

The broker's mapping is generated from it (``mapping.py``), the ROS nodes
publish what it names, and the history collector accepts nothing else.

ONE WRITER.  Every attribute below is written by DDS, from one topic, which has
one publishing node.  The entities are therefore separate from the ones the
HTTP mirror writes (``ElectricTractor``, ``FarmEnergySystem``, ...): their type
starts with ``Ros``, their value has the shape DDS gives it
(``value.data``), and no HARVEST program ever writes them over HTTP.  That is
more than tidiness: Orion-LD republishes ALL mapped attributes of an entity on
ROS 2 whenever any part of it is written over HTTP.

TWO FORMS of the same readings travel side by side:

* plain numbers and words (``Float32``, ``String``), one topic each, for
  dashboards, ``ros2 topic echo`` and any NGSI-LD client.  They have no time, no
  number and no farm day;
* an ``observation`` per device, a JSON document in a ``String`` that has all
  three (``observations.py``).  The history is built from these.

What is NOT here stays on ROS 2: poses at engine rate, transforms, paths, point
clouds and images.  A context broker is no sensor bus.  What the broker gets of
them is a DESCRIPTION (``.../sensors``): which streams a tractor has, on which
topic, of which type, in which frame, how fast, and whether they flow.

SIZE.  Orion-LD 1.13.0-PRE-1835 has two limits (measured, see
docs/dds-fiware-experimental-validation.md).  One TEXT: above 65 465 characters
it is replaced by the words "too big string".  One NOTIFICATION, which by
default holds the WHOLE entity: the broker process dies when the body exceeds
about 61 900 bytes, whichever attribute grew.  So a text may
have ``MAX_TEXT`` bytes, and ``mapping.py`` refuses an entity whose attributes
could add up to more than ``MAX_ENTITY``.

THE FLEET is expanded when the mapping is generated: ``{tractor}`` and
``{charger}`` stand for every tractor and charger of every farm profile the
dashboard offers, so that choosing another farm needs no new broker.

Standard library only.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

URN = "urn:ngsi-ld:"

STRING, FLOAT32 = "std_msgs/msg/String", "std_msgs/msg/Float32"

#: The messages Orion-LD's DDS module turns into ``value.data`` (both ways).
#: HARMONY's list, checked again here; without Int64, which this broker cuts to
#: 32 bits: 1798710276605123456 arrived as 1927584640.
MESSAGES = (STRING, FLOAT32, "std_msgs/msg/Float64", "std_msgs/msg/Bool", "std_msgs/msg/Int32")
#: The largest text a HARVEST node publishes on a mapped topic, in bytes as the
#: broker sends it on (quotes and backslashes escaped).
MAX_TEXT = 16384
#: What all attributes of one entity may add up to.  The broker survived
#: 61 817 bytes and died at 61 917.
MAX_ENTITY = 56000
#: What an attribute adds besides its value: names, type, publisher, time.
ATTRIBUTE_OVERHEAD = 400
#: A topic whose last part is ``status`` is never bridged (it is reserved for
#: ROS 2 actions), and nothing says so.
RESERVED_LEAF = "status"
#: PICTURES NEVER GO TO THE BROKER.  A topic with one of these words as a part
#: of its name is a raw sensor stream by ROS convention (image_transport,
#: sensor_msgs, tf2), and ``mapping.py`` refuses it whatever message type its
#: entry claims.  It is the fourth thing between a camera and Orion-LD, after
#: the closed list below, the message types the broker can bridge at all
#: (``MESSAGES``: numbers, words, switches) and the allowlist that keeps it from
#: subscribing to anything unmapped.
SENSOR_STREAM_PARTS = frozenset({
    "camera", "camera_info", "image", "image_raw", "image_rect", "image_color",
    "image_rect_color", "compressed", "compressedDepth", "theora", "depth", "points", "scan",
    "tf", "tf_static"})

# What an attribute holds, besides the name of a metric:
OBSERVATION, EVENT, RUN, SENSORS, COMMAND, ACK = (
    "observation", "event", "run", "sensors", "command", "ack")

#: The node that publishes the fleet's topics, and the one with the tractors' motion.
FLEET_NODE, TELEMETRY_NODE = "harvest_fleet_bridge", "harvest_telemetry"
SANDBOX_NODE = "harvest_sandbox"
BROKER = "orion-ld"


@dataclass(frozen=True)
class Topic:
    name: str                   # ROS 2 name; may hold {tractor} or {charger}
    message: str
    entity_type: str
    entity: str                 # local id, or {tractor} / {charger}
    attribute: str
    content: str                # a metric (analytics/catalog.py) or one of the words above
    writer: str                 # the only node that publishes it
    note: str
    sandbox: bool = False       # mapped in the test stack only


GRID, TRACTOR, CHARGER, FARM = ("RosGridTelemetry", "RosTractorTelemetry",
                                "RosChargerTelemetry", "RosFarmTelemetry")
FARM_RUN, FARM_EVENTS, SENSOR_SET = "RosFarmRun", "RosFarmEvents", "RosSensorSet"
SANDBOX_COMMAND, SANDBOX_ACK = "RosSandboxCommand", "RosSandboxAck"

TOPICS: Tuple[Topic, ...] = (
    # -- the grid connection ------------------------------------------------------
    Topic("/harvest/grid/draw_kw", FLOAT32, GRID, "main", "drawKw", "grid.draw_kw",
          FLEET_NODE, "Grid import in kW; negative while exporting"),
    Topic("/harvest/grid/pv_kw", FLOAT32, GRID, "main", "pvKw", "grid.pv_kw",
          FLEET_NODE, "PV output in kW"),
    Topic("/harvest/grid/price_eur_per_kwh", FLOAT32, GRID, "main", "priceEurPerKwh",
          "grid.price_eur_per_kwh", FLEET_NODE, "Price now, EUR/kWh"),
    Topic("/harvest/grid/tariff", STRING, GRID, "main", "tariff", "grid.tariff",
          FLEET_NODE, "Tariff period now"),
    Topic("/harvest/grid/observation", STRING, GRID, "main", "observation", OBSERVATION,
          FLEET_NODE, "The meter and the supply model behind it"),
    # -- tractors and chargers ----------------------------------------------------
    Topic("/harvest/tractors/{tractor}/soc_pct", FLOAT32, TRACTOR, "{tractor}", "socPct",
          "tractor.soc_pct", FLEET_NODE, "State of charge, 0 to 100 %"),
    Topic("/harvest/tractors/{tractor}/observation", STRING, TRACTOR, "{tractor}",
          "observation", OBSERVATION, FLEET_NODE,
          "Battery and state from the device; speed, distance and activity from the engine"),
    # An entity of its own, so that no subscriber gets it with every reading.
    Topic("/harvest/tractors/{tractor}/sensors", STRING, SENSOR_SET, "{tractor}", "sensors",
          SENSORS, TELEMETRY_NODE,
          "Which sensor and motion streams the tractor has on ROS 2, not their data"),
    Topic("/harvest/chargers/{charger}/observation", STRING, CHARGER, "{charger}",
          "observation", OBSERVATION, FLEET_NODE, "Delivered power, occupant, level"),
    # -- the farm -----------------------------------------------------------------
    Topic("/harvest/farm/observation", STRING, FARM, "main", "observation", OBSERVATION,
          FLEET_NODE, "Loads, simulation engine and task board"),
    Topic("/harvest/farm/run", STRING, FARM_RUN, "main", "run", RUN,
          FLEET_NODE, "The farm day that is running, or the last one"),
    Topic("/harvest/farm/event", STRING, FARM_EVENTS, "main", "event", EVENT,
          FLEET_NODE, "One task or run transition, numbered at its source"),
    # -- the reverse direction, in the test stack only ----------------------------
    Topic("/harvest/sandbox/command", STRING, SANDBOX_COMMAND, "main", "command", COMMAND,
          BROKER, "A signed command for the sandbox's lamp", sandbox=True),
    # An entity of its own: writing the command makes the broker publish every
    # mapped attribute of the SAME entity again.
    Topic("/harvest/sandbox/ack", STRING, SANDBOX_ACK, "main", "ack", ACK,
          SANDBOX_NODE, "What became of that command", sandbox=True),
)

#: The entity types only DDS writes.
ENTITY_TYPES: Tuple[str, ...] = tuple(dict.fromkeys(t.entity_type for t in TOPICS))
#: The ones that carry readings, runs and events: what the history follows.
#: Commands and their answers are none of its business, nor are descriptions.
HISTORY_TYPES: Tuple[str, ...] = tuple(dict.fromkeys(
    t.entity_type for t in TOPICS if not t.sandbox and t.content != SENSORS))
#: Their attributes, in the two forms described above.
DOCUMENTS: Tuple[str, ...] = tuple(dict.fromkeys(
    t.attribute for t in TOPICS if t.content in (OBSERVATION, RUN, EVENT)))
PLAIN: Tuple[str, ...] = tuple(dict.fromkeys(
    t.attribute for t in TOPICS if t.entity_type in HISTORY_TYPES and "." in t.content))
#: (entity type, attribute) -> topic entry
BY_ATTRIBUTE: Dict[Tuple[str, str], Topic] = {(t.entity_type, t.attribute): t for t in TOPICS}

#: The entity of the HTTP mirror that stands for the same thing.
_MIRRORED = {"FarmEnergySystem": GRID, "ElectricTractor": TRACTOR, "ChargingStation": CHARGER}
#: The asset a reading of the entity is about, as analytics/catalog.py names it.
_ASSETS = {(GRID, "main"): "grid", (FARM, "main"): "farm"}


# --------------------------------------------------------------------------- #
#  The fleet
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class Fleet:
    tractors: Tuple[str, ...] = ()
    chargers: Tuple[str, ...] = ()

    def __add__(self, other: "Fleet") -> "Fleet":
        return Fleet(tuple(dict.fromkeys(self.tractors + other.tractors)),
                     tuple(dict.fromkeys(self.chargers + other.chargers)))


#: What a configuration without a fleet gets (harvest_integrations/simulators).
DEFAULT_FLEET = Fleet(("tractor_1", "tractor_2", "tractor_3"), ("charger_1", "charger_2"))


def fleet_of(config: Optional[dict]) -> Fleet:
    """The tractors and chargers of one configuration."""
    config = config if isinstance(config, dict) else {}

    def ids(section: str, key: str, default: Sequence[str]) -> Tuple[str, ...]:
        rows = (config.get(section) or {}).get(key)
        if not rows:
            return tuple(default)
        return tuple(str(r["id"]) for r in rows if isinstance(r, dict) and r.get("id")
                     and r.get("enabled", True))
    return Fleet(ids("tractors", "fleet", DEFAULT_FLEET.tractors),
                 ids("charging", "stations", DEFAULT_FLEET.chargers))


def ros_name(identifier: str) -> str:
    """A device id as one part of a ROS 2 name; usual ids stay as they are."""
    name = re.sub(r"[^A-Za-z0-9_]", "_", str(identifier)) or "unnamed"
    return name if not name[0].isdigit() else f"t_{name}"


@dataclass(frozen=True)
class Mapped:
    """One line of the broker's mapping."""
    topic: str                  # ROS 2 name
    entry: Topic
    entity_id: str              # the whole URN
    device: Optional[str]       # the tractor or charger it was expanded for

    @property
    def dds_name(self) -> str:
        """ROS 2 ``/a/b`` is ``rt/a/b`` in DDS."""
        return "rt/" + self.topic.lstrip("/")


def expand(fleet: Fleet, *, sandbox: bool = False) -> List[Mapped]:
    out: List[Mapped] = []
    for entry in TOPICS:
        if entry.sandbox and not sandbox:
            continue
        devices: Iterable[Optional[str]] = (None,)
        for mark, ids in (("{tractor}", fleet.tractors), ("{charger}", fleet.chargers)):
            if mark in entry.name:
                devices = ids
        for device in devices:
            local = device if device is not None else entry.entity
            name = entry.name
            if device is not None:
                name = re.sub(r"\{\w+\}", ros_name(device), name)
            out.append(Mapped(name, entry, f"{URN}{entry.entity_type}:{local}", device))
    return out


# --------------------------------------------------------------------------- #
#  Relations to the farm's own entities
# --------------------------------------------------------------------------- #
def counterpart(entity_id: str) -> Optional[str]:
    """The DDS-written entity about the same device as one of the HTTP mirror's."""
    kind, _, local = entity_id[len(URN):].partition(":") if entity_id.startswith(URN) else ("",) * 3
    twin = _MIRRORED.get(kind)
    return f"{URN}{twin}:{local}" if twin and local else None


def asset_of(entity_type: str, local_id: str) -> str:
    return _ASSETS.get((entity_type, local_id), local_id)


__all__ = ["ACK", "BY_ATTRIBUTE", "COMMAND", "DEFAULT_FLEET", "DOCUMENTS", "ENTITY_TYPES", "EVENT",
           "Fleet", "HISTORY_TYPES", "MAX_ENTITY", "MAX_TEXT", "MESSAGES", "Mapped", "OBSERVATION",
           "PLAIN", "RESERVED_LEAF", "RUN", "SENSORS", "SENSOR_STREAM_PARTS", "TOPICS", "Topic",
           "URN", "asset_of", "counterpart", "expand", "fleet_of", "ros_name"]
