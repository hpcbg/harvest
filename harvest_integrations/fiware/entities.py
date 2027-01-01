"""
Fleet snapshot <-> NGSI-LD entity mapping.

The HARVEST device-agent model is authoritative: entities are *derived* from
``harvest_control`` snapshots each sync cycle and never drive internal state
(the single inbound path is the ``FarmCommand`` entity, which carries the same
JSON command schema as ``POST /api/fleet/command``).

Entity types (SAREF-aligned: every device is a saref:Device; power attributes
correspond to saref:PowerMeasurement with unitCode KWT, state flags to
saref:State -- the alignment is documented here rather than imposed through a
custom @context so entities stay usable with the NGSI-LD core context alone):

======================  =====================================================
urn:ngsi-ld:...         attributes
======================  =====================================================
ElectricTractor:<id>    socPct, energyKwh, available, charging, discharging,
                        dischargeKw, currentTask, position {x,y}
ChargingStation:<id>    level (off|half|full), powerKw, occupiedBy
EnergyConsumer:<id>     name, shed, powerKw
FarmEnergySystem:main   clockMin, gridDrawKw, gridCapKw, pvKw, tariff,
                        priceEurPerKwh
FarmCommand:main        command (inbound, JSON string), lastResult, lastNonce
FarmRun:<run uuid>      one farm day by one simulator session (runs.py): profile,
                        engine, sourceKind, day, state, config ...
TractorMotion:<id>      low-rate motion summary from the engine's own reports:
                        speedMps, distanceM (odometer), activity, taskId, blocked ...
FarmEvent:<stream>-<n>  one task or run transition, numbered at its source
FarmEventStream:main    how far those events have been delivered
TractorTelemetry:<id>   real ZETRABOT telemetry (see :func:`telemetry_entities`):
                        source, missionId, socPct, batteryVoltageV,
                        batteryCurrentA, batteryPowerKw, dischargedEnergyKwh,
                        temperatures, ptoActive, driveActive, speedKmh ...
                        ``observedAt`` = the ROBOT's timestamp, not sync time
======================  =====================================================

Attributes carry ``observedAt`` so freshness travels in the data (the broker
mirrors current state, it is not a history log -- WISEPACK's ``runCorrelation``
lesson; the history is harvest_integrations/analytics, fed by the broker's
notifications).  ``observedAt`` is when the SOURCE was read: a device that stops
answering keeps its last value in the mirror with its last ``observedAt``.

Entities of the running farm day also carry ``runId`` and ``farmMin`` (minutes
since that day's midnight).  ``runId`` is ``"none"`` while no day is running or
the day is held -- stated, because an upsert never removes an attribute.
"""
from __future__ import annotations

import datetime as _dt
import json
from typing import Any, Dict, List, Optional, Set, Tuple

from harvest_control.interface import FleetSnapshot

ENTITY_PREFIX = "urn:ngsi-ld:"
COMMAND_ENTITY_ID = f"{ENTITY_PREFIX}FarmCommand:main"
GRID_ENTITY_ID = f"{ENTITY_PREFIX}FarmEnergySystem:main"
SIMULATION_ENTITY_ID = f"{ENTITY_PREFIX}FarmSimulation:isaac"
TASK_BOARD_ENTITY_ID = f"{ENTITY_PREFIX}FarmTaskBoard:main"

_UNIT_KW = "KWT"        # UN/CEFACT: kilowatt
_UNIT_KWH = "KWH"       # kilowatt hour
_UNIT_PCT = "P1"        # percent
_UNIT_MIN = "MIN"       # minute
_UNIT_M = "MTR"         # metre
_UNIT_MPS = "MTS"       # metre per second
_UNIT_DEG = "DD"        # degree
_UNIT_S = "SEC"         # second

RUN_ENTITY_TYPE = "FarmRun"
EVENT_ENTITY_TYPE = "FarmEvent"
MOTION_ENTITY_TYPE = "TractorMotion"
EVENT_STREAM_ENTITY_ID = f"{ENTITY_PREFIX}FarmEventStream:main"
NO_RUN = "none"


def entity_id(entity_type: str, local_id: str) -> str:
    return f"{ENTITY_PREFIX}{entity_type}:{local_id}"


def _now_iso() -> str:
    return _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"


def iso_from_epoch(ts: Optional[float]) -> Optional[str]:
    if ts is None:
        return None
    return _dt.datetime.fromtimestamp(float(ts), _dt.timezone.utc).strftime(
        "%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"


def run_attributes(run: Optional[Dict[str, Any]], observed_at: str) -> Dict[str, Any]:
    """Which farm day a reading belongs to, and that day's minute.  A held day
    is no day: its clock is not the farm's."""
    active = bool(run) and run.get("run_id") and run.get("state") == "active"
    out = {"runId": _prop(str(run["run_id"]) if active else NO_RUN, observed_at)}
    if active and run.get("farm_min") is not None:
        out["farmMin"] = _prop(round(float(run["farm_min"]), 2), observed_at, _UNIT_MIN)
    return out


def same_farm_day(run: Any, other: Any) -> bool:
    """Do two documents that were read one after the other speak of the same
    farm day, in the same simulator session?

    A publisher reads HARVEST several times for one cycle (the snapshot, the
    live day with the tractors' motion, the task board, the engines), and some
    of it less often than the rest.  A day that ends in between, or a simulator
    that is replaced, leaves it with parts of two days.  The part that does not
    belong to the snapshot's day is LEFT OUT of that cycle: it was read under
    another day, and the next cycle reads it again.  Nothing is renamed, and no
    reading gets a time other than its own.

    ``None`` on both sides is the same day too: no farm day is running.
    """
    a, b = (r if isinstance(r, dict) else {} for r in (run, other))
    if (a.get("run_id") or None) != (b.get("run_id") or None):
        return False
    return of_session(a, b.get("session_id"))


def read_in(run: Any, document: Any) -> bool:
    """Whether one of HARVEST's live documents was read in the farm day ``run``.
    One that names no day at all (a HARVEST from before farm days had ids) is
    taken as it always was."""
    return not isinstance(document, dict) or "run" not in document \
        or same_farm_day(run, document["run"])


def of_session(run: Any, session: Any) -> bool:
    """Whether a report from simulator session ``session`` (or launch id) can
    belong to the farm day ``run``.  Where either side does not say, it can."""
    mine = str((run.get("session_id") if isinstance(run, dict) else None) or "")
    theirs = str(session or "")
    return not mine or not theirs or mine in (theirs, f"launch:{theirs}")


def _without_nulls(value: Any) -> Any:
    """JSON null has no meaning in an NGSI-LD value; an unknown is left out."""
    if isinstance(value, dict):
        return {str(k): _without_nulls(v) for k, v in value.items() if v is not None}
    if isinstance(value, (list, tuple)):
        return [_without_nulls(v) for v in value if v is not None]
    return value


def _prop(value: Any, observed_at: Optional[str] = None,
          unit_code: Optional[str] = None) -> Dict[str, Any]:
    prop: Dict[str, Any] = {"type": "Property", "value": value}
    if observed_at:
        prop["observedAt"] = observed_at
    if unit_code:
        prop["unitCode"] = unit_code
    return prop


#: Supply-model readings of the grid meter -> (attribute, unit).  The counters
#: run from the start of the farm day and return to zero at midnight.
_ENERGY_ATTRS = (
    ("grid_import_kwh", "gridImportKwh", _UNIT_KWH), ("pv_used_kwh", "pvUsedKwh", _UNIT_KWH),
    ("unmet_kwh", "unmetKwh", _UNIT_KWH), ("unmet_kw", "unmetKw", _UNIT_KW),
    ("unmet_charging_kw", "unmetChargingKw", _UNIT_KW),
    ("pv_curtailed_kw", "pvCurtailedKw", _UNIT_KW), ("off_grid", "offGrid", None),
)
_STORAGE_ATTRS = (
    ("storage_kw", "storageKw", _UNIT_KW), ("storage_soc_pct", "storageSocPct", _UNIT_PCT),
    ("storage_capacity_kwh", "storageCapacityKwh", _UNIT_KWH),
)


def snapshot_to_entities(snap: FleetSnapshot, observed_at: Optional[str] = None,
                         run: Any = False,
                         assignments: Optional[Dict[str, str]] = None) -> List[Dict[str, Any]]:
    """Map one fleet snapshot to a batch-upsert payload.

    ``run``: the snapshot's run identity (a dict, or None when no farm day is
    running); leave it out for a producer that does not know about runs.
    ``assignments``: tractor -> task from the task board, for backends whose
    devices have no notion of a task.
    """
    now = observed_at or _now_iso()
    observed = snap.observed or {}
    entities: List[Dict[str, Any]] = []

    def seen(device_id: str) -> Optional[str]:
        """When this device was last really read; now, if the backend cannot
        say.  None: it has never answered, so the zeros in the snapshot are
        placeholders and must not be published as measurements."""
        if device_id not in observed:
            return now
        stamp = (observed[device_id] or {}).get("ts")
        if stamp:
            return iso_from_epoch(stamp)
        return now if (observed[device_id] or {}).get("source") else None

    def tag(entity: Dict[str, Any], real: bool = False) -> Dict[str, Any]:
        if run is not False:
            # A real tractor's telemetry is merged into the snapshot; it is not
            # part of the simulated day, and says so.
            entity.update(run_attributes(None if real else run, now))
        return entity

    def reachable(device_id: str) -> Dict[str, Any]:
        """Whether the device answered THIS time, which its values cannot say."""
        state = (observed.get(device_id) or {}).get("reachable")
        return {} if state is None else {"reachable": _prop(bool(state), now)}

    g, ts = snap.grid, seen("grid")
    grid: Dict[str, Any] = {
        "id": GRID_ENTITY_ID,
        "type": "FarmEnergySystem",
        "clockMin": _prop(g.clock_min, ts),
        "gridDrawKw": _prop(round(g.grid_draw_kw, 3), ts, _UNIT_KW),
        "gridCapKw": _prop(round(g.grid_cap_kw, 3), ts, _UNIT_KW),
        "pvKw": _prop(round(g.pv_kw, 3), ts, _UNIT_KW),
        "tariff": _prop(g.tariff, ts),
        "priceEurPerKwh": _prop(g.price_eur_per_kwh, ts),
    }
    if isinstance(g.energy, dict):
        for key, attr, unit in _ENERGY_ATTRS + (
                _STORAGE_ATTRS if g.energy.get("storage_installed") else ()):
            if g.energy.get(key) is not None:
                grid[attr] = _prop(g.energy[key], ts, unit)
    if ts is not None:
        entities.append(tag({**grid, **reachable("grid")}))

    for t in snap.tractors:
        ts = seen(t.id)
        if ts is None:
            continue
        source = (observed.get(t.id) or {}).get("source")
        task = t.current_task or (assignments or {}).get(t.id)
        entity: Dict[str, Any] = {
            "id": entity_id("ElectricTractor", t.id),
            "type": "ElectricTractor",
            "socPct": _prop(round(t.soc_pct, 2), ts, _UNIT_PCT),
            "energyKwh": _prop(round(t.energy_kwh, 3), ts, _UNIT_KWH),
            "available": _prop(t.available, ts),
            "charging": _prop(t.charging, ts),
            "discharging": _prop(t.discharging, ts),
            "dischargeKw": _prop(round(t.discharge_kw, 3), ts, _UNIT_KW),
            # HARVEST's own knowledge, true now -- not a reading of the device.
            "currentTask": _prop(task or "none", now if assignments is not None else ts),
        }
        if source:
            entity["dataSource"] = _prop(str(source), ts)
        if t.position is not None:
            # Farm-local metres, not lon/lat -- a plain Property, deliberately
            # not a GeoProperty (which would claim WGS84 coordinates).
            entity["position"] = _prop({"x": t.position[0], "y": t.position[1]}, ts)
        entities.append(tag({**entity, **reachable(t.id)}, real=bool(source)))

    for c in snap.chargers:
        ts = seen(c.id)
        if ts is None:
            continue
        entities.append(tag({
            "id": entity_id("ChargingStation", c.id),
            "type": "ChargingStation",
            "level": _prop(c.level.value, ts),
            "powerKw": _prop(round(c.power_kw, 3), ts, _UNIT_KW),
            "occupiedBy": _prop(c.occupied_by or "none", ts),
            **reachable(c.id),
        }))

    for l in snap.loads:
        ts = seen(l.id)
        if ts is None:
            continue
        entities.append(tag({
            "id": entity_id("EnergyConsumer", l.id),
            "type": "EnergyConsumer",
            "name": _prop(l.name),
            "shed": _prop(l.shed, ts),
            "powerKw": _prop(round(l.power_kw, 3), ts, _UNIT_KW),
            **reachable(l.id),
        }))

    return entities


# --------------------------------------------------------------------------- #
#  The farm day, the motion summaries and the task events (runs.py, motion.py)
# --------------------------------------------------------------------------- #
def run_entity(run: Dict[str, Any], mirror_period_s: float,
               observed_at: Optional[str] = None) -> Dict[str, Any]:
    """One farm day by one simulator session.  Unknown facts are left out."""
    ts = observed_at or _now_iso()
    entity: Dict[str, Any] = {"id": entity_id(RUN_ENTITY_TYPE, str(run["run_id"])),
                              "type": RUN_ENTITY_TYPE}
    for key, attr in (("farm_id", "farmId"), ("farm_name", "farmName"), ("profile", "profile"),
                      ("engine", "engine"), ("backend", "backend"), ("source_kind", "sourceKind"),
                      ("time_base", "timeBase"),
                      ("session_id", "sessionId"), ("day", "farmDay"), ("day_serial", "daySerial"),
                      ("segment", "segment"), ("state", "state"), ("reason", "startReason"),
                      ("config_hash", "configHash"), ("closed_reason", "closedReason"),
                      ("outcome", "outcome"), ("continues", "continuesRunId")):
        if run.get(key) is not None:
            entity[attr] = _prop(run[key], ts)
    if run.get("unfinished_total") is not None:
        entity["unfinishedTasks"] = _prop({"total": run["unfinished_total"],
                                           "tasks": run.get("unfinished") or []}, ts)
    for key, attr in (("farm_start_min", "farmStartMin"), ("farm_min", "farmMin"),
                      ("work_completed_min", "workCompletedMin")):
        if run.get(key) is not None:
            entity[attr] = _prop(round(float(run[key]), 2), ts, _UNIT_MIN)
    for key, attr in (("started_unix", "startedAt"), ("ended_unix", "endedAt")):
        if run.get(key) is not None:
            entity[attr] = _prop(iso_from_epoch(run[key]), ts)
    entity["config"] = _prop(_without_nulls(run.get("config") or {}), ts)
    entity["mirrorPeriodS"] = _prop(float(mirror_period_s), ts, _UNIT_S)
    return entity


def motion_entities(motion: Dict[str, Any], run: Optional[Dict[str, Any]],
                    observed_at: Optional[str] = None) -> List[Dict[str, Any]]:
    """Per-tractor motion summaries.  ``observedAt`` is the engine's own stamp.

    Low rate by design: this is what a chart of the day needs, not the pose
    stream (which stays on ``/api/simulator/state`` and ROS 2).
    """
    now = observed_at or _now_iso()
    out: List[Dict[str, Any]] = []
    for tid, row in sorted((motion.get("tractors") or {}).items()):
        ts = iso_from_epoch(row.get("ts")) or now
        entity: Dict[str, Any] = {
            "id": entity_id(MOTION_ENTITY_TYPE, tid), "type": MOTION_ENTITY_TYPE,
            "engine": _prop(str(motion.get("engine") or "unknown"), ts),
            "distanceM": _prop(float(row.get("distance_m") or 0.0), ts, _UNIT_M),
            "movingS": _prop(float(row.get("moving_s") or 0.0), ts, _UNIT_S),
            "activity": _prop(str(row.get("activity") or "unknown"), ts),
            "physicalState": _prop(str(row.get("physical_state") or "unknown"), ts),
            "taskId": _prop(str(row.get("task_id") or "none"), ts),
            "atTask": _prop(bool(row.get("at_task")), ts),
            "blocked": _prop(bool(row.get("blocked")), ts),
            "blockedReason": _prop(str(row.get("blocked_reason") or "none"), ts),
            "contactWith": _prop(str(row.get("contact_with") or "none"), ts),
            "localPosition": _prop({"x": round(row["x"], 2), "y": round(row["y"], 2)}, ts, _UNIT_M),
            "jumpsIgnored": _prop(int(row.get("jumps_ignored") or 0), ts),
        }
        for key, attr, unit in (("speed_mps", "speedMps", _UNIT_MPS),
                                ("heading_deg", "headingDeg", _UNIT_DEG),
                                ("distance_to_task_m", "distanceToTaskM", _UNIT_M),
                                ("seq", "engineSeq", None)):
            if row.get(key) is not None:
                entity[attr] = _prop(row[key], ts, unit)
        # What it is MEANT to be doing (intent.py), where HARVEST said so.  Left
        # out otherwise: a summary without it claims nothing about waiting.  The
        # end of a wait is there only where HARVEST itself has set one.
        if row.get("intent"):
            entity["intent"] = _prop(str(row["intent"]), ts)
            entity["waitReason"] = _prop(str(row.get("wait_reason") or "none"), ts)
            if isinstance(row.get("wait_until_min"), (int, float)) \
                    and not isinstance(row.get("wait_until_min"), bool):
                entity["waitUntilMin"] = _prop(round(float(row["wait_until_min"]), 2), ts,
                                               _UNIT_MIN)
        entity.update(run_attributes(run, now))
        out.append(entity)
    return out


def event_entity(event: Dict[str, Any]) -> Dict[str, Any]:
    """One transition as an entity of its own, under its stable id: delivering
    it again replaces it with itself."""
    ts = iso_from_epoch(event["ts"])
    entity: Dict[str, Any] = {
        "id": entity_id(EVENT_ENTITY_TYPE, str(event["event_id"])), "type": EVENT_ENTITY_TYPE,
        "streamId": _prop(str(event["stream_id"]), ts), "seq": _prop(int(event["seq"]), ts),
        "kind": _prop(str(event["kind"]), ts), "occurredAt": _prop(ts, ts),
        "runId": _prop(str(event.get("run_id") or NO_RUN), ts),
    }
    if event.get("farm_min") is not None:
        entity["farmMin"] = _prop(float(event["farm_min"]), ts, _UNIT_MIN)
    for key, attr in (("subject", "subject"), ("tractor_id", "tractorId")):
        if event.get(key):
            entity[attr] = _prop(str(event[key]), ts)
    if event.get("data"):
        entity["data"] = _prop(_without_nulls(event["data"]), ts)
    return entity


def event_stream_entity(outbox: Dict[str, Any], delivered: Optional[Dict[str, Any]],
                        observed_at: Optional[str] = None) -> Dict[str, Any]:
    """How far the events have been delivered, kept beside the events: a broker
    whose data is gone has also lost this mark, and gets everything again."""
    ts = observed_at or _now_iso()
    entity = {
        "id": EVENT_STREAM_ENTITY_ID, "type": "FarmEventStream",
        "streamId": _prop(str(outbox["stream_id"]), ts),
        "lastSeq": _prop(int(outbox["last_seq"]), ts),
        "durable": _prop(bool(outbox["durable"]), ts),
        "trimmed": _prop(int(outbox.get("trimmed") or 0), ts),
    }
    if delivered:
        entity["deliveredEventId"] = _prop(str(delivered["event_id"]), ts)
        entity["deliveredStreamId"] = _prop(str(delivered["stream_id"]), ts)
        entity["deliveredSeq"] = _prop(int(delivered["seq"]), ts)
    return entity


def engine_entity(kind: str, status: Optional[Dict[str, Any]], motion: Dict[str, Any],
                  connected: bool, run: Optional[Dict[str, Any]] = None,
                  observed_at: Optional[str] = None) -> Dict[str, Any]:
    """``FarmSimulation:<engine>`` for the engines HARVEST launches itself.

    The same attributes as the Isaac entity.  An engine that has gone is
    written once more as disconnected, so the broker never keeps claiming that
    a stopped simulator is running.
    """
    ts = observed_at or _now_iso()
    rows = (motion.get("tractors") or {}) if connected else {}
    health = (status or {}).get("health") or {}
    entity = {
        "id": entity_id("FarmSimulation", kind), "type": "FarmSimulation",
        "connected": _prop(bool(connected), ts),
        "simulatorKind": _prop(kind, ts),
        "simulatorState": _prop("running" if connected else "stopped", ts),
        "tractorsSynced": _prop(len(rows), ts),
        "physicalStates": _prop({tid: str(row.get("physical_state") or "unknown")
                                 for tid, row in sorted(rows.items())}, ts),
        "dockedTractors": _prop(sorted(t for t, row in rows.items() if row.get("docked")), ts),
    }
    if connected and (status or {}).get("steps_per_s") is not None:
        entity["stepsPerS"] = _prop(float(status["steps_per_s"]), ts)
    if connected and health.get("sim_time_s") is not None:
        entity["simTimeS"] = _prop(float(health["sim_time_s"]), ts, _UNIT_S)
    entity.update(run_attributes(run if connected else None, ts))
    return entity


#: A client's status document older than this no longer speaks for it.
CLIENT_FRESH_S, ENGINE_FRESH_S = 30.0, 10.0


def running_engines(integrations: Optional[Dict[str, Any]], motion: Optional[Dict[str, Any]],
                    run: Optional[Dict[str, Any]] = None, observed_at: Optional[str] = None
                    ) -> Tuple[List[Dict[str, Any]], Set[str]]:
    """``(entities, names)`` of the engines that report to HARVEST now.  Isaac Sim
    does through its ROS bridge, Lightweight and MuJoCo directly.

    ``observed_at``: when ``integrations`` was read, if that was not just now.
    An engine of another simulator session than the farm day's is running, and
    named, but has no entity this time: what it reports is not that day's
    (:func:`same_farm_day`)."""
    clients = (integrations or {}).get("clients") or {}
    out: List[Dict[str, Any]] = []
    names: Set[str] = set()
    info = clients.get("isaac-bridge") or {}
    if info and info.get("age_s", 1e9) <= CLIENT_FRESH_S:
        status = info.get("status") or {}
        entity = simulation_entity(status, observed_at)
        entity.update(run_attributes(run, entity["connected"]["observedAt"]))
        if of_session(run, (status.get("simulator") or {}).get("launch_id")):
            out.append(entity)
        if entity["connected"]["value"]:
            names.add("isaac")
    info = clients.get("sim-runner") or {}
    status = info.get("status") or {}
    engine = str(status.get("engine") or "")
    if engine and info.get("age_s", 1e9) <= ENGINE_FRESH_S:
        if of_session(run, status.get("launch_id")):
            out.append(engine_entity(engine, status, motion or {}, True, run, observed_at))
        names.add(engine)
    return out, names


def integration_entity(name: str, health: Dict[str, Any], run: Optional[Dict[str, Any]] = None,
                       observed_at: Optional[str] = None) -> Dict[str, Any]:
    """``IntegrationHealth:<name>``: does an optional integration work?

    ``health`` is the ``ros`` part of ``GET /api/integrations/status``.  What
    HARVEST itself knows and nobody else can say: whether the integration is
    WANTED, and whether its service runs.  Nothing measured on ROS 2 goes this
    way; that reaches the broker over DDS (dds/manifest.py).

    Three things that must not be mixed up (ros_health.py):

    ``expected``    it is in use, as far as HARVEST can tell
    ``desired``     what an operator asked for: ``on``, ``off``, or ``unknown``
                    when nothing here controls it
    ``disabledAt``  when its service was CONFIRMED stopped after being switched
                    off, or ``none``.  Only this lets the history take a farm
                    day's readings from the HTTP mirror again; a publisher that
                    merely stopped reporting never has it.
    """
    ts = observed_at or _now_iso()
    entity = {
        "id": entity_id("IntegrationHealth", name), "type": "IntegrationHealth",
        "expected": _prop(bool(health.get("expected")), ts),
        "state": _prop(str(health.get("state") or "unknown"), ts),
    }
    desired = health.get("desired")
    if desired in ("on", "off", "unknown"):
        stopped = health.get("disabled_unix")
        confirmed = desired == "off" and isinstance(stopped, (int, float)) \
            and not isinstance(stopped, bool) and stopped > 0
        entity["desired"] = _prop(desired, ts)
        # Always written: an attribute left out would keep its last value in the broker.
        entity["disabledAt"] = _prop(iso_from_epoch(float(stopped)) if confirmed else "none", ts)
    entity.update(run_attributes(run, ts))
    return entity


def simulation_entity(status: Dict[str, Any],
                      observed_at: Optional[str] = None) -> Dict[str, Any]:
    """Mirror of the optional Isaac Sim layer's state.

    ``status`` is the isaac-bridge document from
    ``GET /api/integrations/status`` (its ``status`` field).

    WHAT IS AND IS NOT MIRRORED.  Summary state and the physical OUTCOME per
    tractor — which state each one is physically in, and which are docked — but
    not the live pose stream.  A pose at 2 Hz is telemetry, and a context broker
    is not a telemetry bus: mirroring it would rewrite this entity on every
    frame for no consumer's benefit, and the live values are already on the
    HARVEST/ROS side (``/api/integrations/status`` and the Diagnostics view).
    What an NGSI-LD consumer needs is the semantic answer -- *did the tractor
    physically arrive* -- which is exactly ``dockedTractors``.
    """
    ts = observed_at or _now_iso()
    sim = (status or {}).get("simulator") or {}
    entities = sim.get("entities") or {}
    tractors = {eid: row for eid, row in entities.items()
                if isinstance(row, dict) and row.get("kind") == "tractor"}
    physical_states = {eid: str(row.get("physical_state") or "unknown")
                       for eid, row in sorted(tractors.items())}
    docked = sorted(eid for eid, row in tractors.items() if row.get("docked"))
    entity = {
        "id": SIMULATION_ENTITY_ID,
        "type": "FarmSimulation",
        "connected": _prop(bool(sim.get("connected")), ts),
        "simulatorKind": _prop(str(sim.get("kind") or "none"), ts),
        "simulatorState": _prop(str(sim.get("state") or "unknown"), ts),
        "entitiesSynced": _prop(int(sim.get("entities_synced") or 0), ts),
        "sceneFingerprint": _prop(str(sim.get("scene_fingerprint") or ""), ts),
        "sceneAcknowledged": _prop(bool(sim.get("scene_acknowledged")), ts),
        # The physical outcome, which is the part HARVEST did not compute.
        "tractorsSynced": _prop(len(tractors), ts),
        "physicalStates": _prop(physical_states, ts),
        "dockedTractors": _prop(docked, ts),
    }
    model = sim.get("robot_model") or {}
    if model.get("id"):
        # Which body is standing in for a tractor, so a consumer can tell a
        # proxy demonstration from a run against the real vehicle model.
        entity["robotModel"] = _prop(str(model["id"]), ts)
    view = sim.get("visualization") or {}
    if view:
        entity["liveViewAvailable"] = _prop(
            view.get("state") == "serving", ts)
    return entity


def task_board_entity(document: Dict[str, Any],
                      observed_at: Optional[str] = None, run: Any = False) -> Dict[str, Any]:
    """Mirror of HARVEST's live task board.

    ``document`` is ``GET /api/tasks``.

    ONE ENTITY, NOT ONE PER TASK, and a summary rather than a stream.  What an
    NGSI-LD consumer needs from the farm's work is the semantic answer -- how
    much work is due, what is being done right now, by which tractor, and
    whether the physical layer or HARVEST's own clock is executing it.  Mirroring
    twenty tasks with a progress percentage each would rewrite the broker several
    times a second to say almost nothing; the whole schedule stays one HTTP call
    away at ``/api/tasks``, the same rule applied to the simulator's pose stream.
    """
    ts = observed_at or _now_iso()
    counts = document.get("counts") or {}
    assignments = document.get("assignments") or {}
    tasks = document.get("tasks") or []
    active = sorted(t["id"] for t in tasks
                    if isinstance(t, dict) and t.get("state") == "active")
    return {
        **(run_attributes(run, ts) if run is not False else {}),
        "id": TASK_BOARD_ENTITY_ID,
        "type": "FarmTaskBoard",
        "day": _prop(str(document.get("day") or ""), ts),
        "clock": _prop(str(document.get("clock") or ""), ts),
        # Who decided all of this.  Stated in the broker because "HARVEST is
        # authoritative for scheduling" is a property of the system worth
        # publishing, not just a claim in a document.
        "scheduler": _prop(str(document.get("scheduler") or ""), ts),
        "executedBy": _prop(str(document.get("execution") or "unknown"), ts),
        "tasksTotal": _prop(len(tasks), ts),
        "taskCounts": _prop({k: int(v) for k, v in counts.items()}, ts),
        "activeTasks": _prop(active, ts),
        "assignments": _prop({str(k): str(v) for k, v in assignments.items()}, ts),
    }


TELEMETRY_ENTITY_TYPE = "TractorTelemetry"

# canonical field -> (NGSI-LD attribute, unitCode or None)
_TELEMETRY_SCALARS = (
    ("soc_pct", "socPct", _UNIT_PCT),
    ("aux_soc_pct", "auxSocPct", _UNIT_PCT),
    ("battery_voltage_v", "batteryVoltageV", "VLT"),
    ("aux_battery_voltage_v", "auxBatteryVoltageV", "VLT"),
    ("battery_current_a", "batteryCurrentA", "AMP"),
    ("battery_temp_c", "batteryTempC", "CEL"),
    ("battery_power_kw", "batteryPowerKw", _UNIT_KW),
    ("discharged_energy_session_kwh", "dischargedEnergySessionKwh", _UNIT_KWH),
    ("discharged_energy_kwh", "dischargedEnergyKwh", _UNIT_KWH),
    ("speed_kmh", "speedKmh", "KMH"),
    ("controller_motor_temp_c", "controllerMotorTempC", "CEL"),
    ("oil_temp_c", "oilTempC", "CEL"),
    ("pto_active", "ptoActive", None),
    ("pto_speed_rpm", "ptoSpeedRpm", "RPM"),
    ("pto_current_a", "ptoCurrentA", "AMP"),
    ("pto_temp_c", "ptoTempC", "CEL"),
    ("drive_active", "driveActive", None),
    ("parked", "parked", None),
    ("drive_mode", "driveMode", None),
    ("move_mode", "moveMode", None),
    ("steering_angle_deg", "steeringAngleDeg", "DD"),
    ("brake_pedal_pct", "brakePedalPct", _UNIT_PCT),
    ("hydraulic_pressure_bar", "hydraulicPressureBar", "BAR"),
    ("lifetime_km", "lifetimeKm", "KMT"),
    ("lifetime_hours", "lifetimeHours", "HUR"),
)
_TELEMETRY_MAPS = (
    ("wheel_speed_rpm", "wheelSpeedRpm", "RPM"),
    ("motor_current_a", "motorCurrentA", "AMP"),
    ("motor_temp_c", "motorTempC", "CEL"),
    ("implement_speed_rpm", "implementSpeedRpm", "RPM"),
    ("implement_current_a", "implementCurrentA", "AMP"),
    ("implement_temp_c", "implementTempC", "CEL"),
    ("function_leds", "functionLeds", None),
)


def telemetry_entities(document: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Mirror of the real ZETRABOT telemetry (``GET /api/telemetry``).

    One ``TractorTelemetry`` entity per real tractor, id
    ``urn:ngsi-ld:TractorTelemetry:<harvest id>`` so it pairs with the
    ``ElectricTractor`` entity the fleet snapshot already produces for the
    same id.  Two honesty rules:

    * **absent stays absent** -- a canonical field that is ``None`` (never
      observed) produces no attribute at all, rather than a zero; position
      is never emitted (no GPS in the data) and there is no GeoProperty;
    * **observedAt is the robot's time** -- for a replay that is a 2026-05
      timestamp, so a consumer can see it is recorded data; ``source``
      (``csv-replay``) and ``replayState`` say so explicitly.
    """
    entities: List[Dict[str, Any]] = []
    replay = document.get("replay") or {}
    for t in document.get("tractors") or []:
        ts = t.get("timestamp") or _now_iso()
        # Per-field observation times: SOC arrives every ~2 min, current
        # several times a second -- each attribute carries its own stamp.
        seen: Dict[str, str] = t.get("observed_at") or {}
        entity: Dict[str, Any] = {
            "id": entity_id(TELEMETRY_ENTITY_TYPE, str(t.get("harvest_id") or t.get("tractor_id"))),
            "type": TELEMETRY_ENTITY_TYPE,
            "source": _prop(str(t.get("source") or "unknown"), ts),
            "mode": _prop(str(document.get("mode") or "unknown"), ts),
            "robotTractorId": _prop(str(t.get("tractor_id")), ts),
            "available": _prop(bool(t.get("available")), ts),
            "messagesIngested": _prop(int(t.get("messages") or 0), ts),
            "refElectricTractor": {
                "type": "Relationship",
                "object": entity_id("ElectricTractor", str(t.get("harvest_id") or t.get("tractor_id"))),
            },
        }
        if t.get("mission_id") is not None:
            entity["missionId"] = _prop(str(t["mission_id"]), ts)
        run_id = (document.get("run") or {}).get("run_id")
        if run_id:
            entity["runId"] = _prop(str(run_id), ts)
        if replay:
            entity["replayState"] = _prop(str(replay.get("state") or "unknown"), ts)
            if replay.get("progress_pct") is not None:
                entity["replayProgressPct"] = _prop(float(replay["progress_pct"]), ts, _UNIT_PCT)
        for field_name, attr, unit in _TELEMETRY_SCALARS:
            value = t.get(field_name)
            if value is None:
                continue
            if isinstance(value, float):
                value = round(value, 3)
            entity[attr] = _prop(value, seen.get(field_name) or ts, unit)
        for field_name, attr, unit in _TELEMETRY_MAPS:
            value = t.get(field_name)
            if value:
                entity[attr] = _prop({k: (round(v, 3) if isinstance(v, float) else v)
                                      for k, v in value.items()}, seen.get(field_name) or ts, unit)
        unknown = t.get("unknown_signals") or {}
        if unknown:
            # Preserved, not interpreted: whatever the robot sent that the
            # dictionary does not know yet travels to the broker verbatim.
            entity["unknownSignals"] = _prop(dict(unknown), ts)
        entities.append(entity)
    return entities


def command_entity() -> Dict[str, Any]:
    """Initial state of the single inbound command entity.

    External systems PATCH ``command`` with a JSON string::

        {"nonce": "<unique>", "commands": [{"type": "shed_load",
                                            "target_id": "cold_storage"}]}

    ``nonce`` is the name the sender gives this command (1 to 120 of
    ``A-Z a-z 0-9 _ . : -``) and is REQUIRED: a command without one is refused,
    because nothing else tells a repetition from a new wish.  The sync daemon
    passes the command to ``POST /api/fleet/command`` as ``command_id``
    ``fiware:<nonce>``; HARVEST carries each name out once and remembers its
    answer (harvest_integrations/commands.py).  The answer is written back into
    ``lastResult`` and the nonce into ``lastNonce``: acks as before, now with
    ``command_id``, ``state`` (``done``, ``conflict``, ``failed``,
    ``indeterminate``, ``refused``, ``expired``) and ``duplicate``.
    """
    return {
        "id": COMMAND_ENTITY_ID,
        "type": "FarmCommand",
        "command": _prop(""),
        "lastNonce": _prop(""),
        "lastResult": _prop(""),
    }


def parse_command_value(raw_value: Any) -> Optional[Dict[str, Any]]:
    """Decode a ``command`` attribute value into ``{nonce, commands}`` or None."""
    if raw_value in (None, ""):
        return None
    if isinstance(raw_value, str):
        try:
            raw_value = json.loads(raw_value)
        except json.JSONDecodeError:
            return None
    if not isinstance(raw_value, dict) or "commands" not in raw_value:
        return None
    return raw_value
