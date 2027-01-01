"""The metric catalogue: every NGSI-LD attribute the history keeps, and what it
means.

An attribute that is not listed here is not stored -- which is also how command
payloads, live camera views and pose streams stay out of the history.  Units
are checked against the ``unitCode`` the producer wrote; a mismatch is a
rejected reading, never a silent conversion.

``kind`` decides how a metric may be used:

=========  ==================================================================
gauge      a measured level (kW, %, m/s): integrate or average over time
counter    a running total that may return to zero: use differences
step       a level that holds until it changes (a price, a cap)
flag       true / false
state      one of a few words (an activity, an occupant)
=========  ==================================================================
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

URN = "urn:ngsi-ld:"

RUN_TYPE, EVENT_TYPE, STREAM_TYPE = "FarmRun", "FarmEvent", "FarmEventStream"
TELEMETRY_TYPE = "TractorTelemetry"

KINDS = ("gauge", "counter", "step", "flag", "state")

#: UN/CEFACT code the producers write -> the unit shown to people.
UNITS = {"KWT": "kW", "KWH": "kWh", "P1": "%", "MIN": "min", "MTR": "m", "MTS": "m/s",
         "SEC": "s", "DD": "deg", "VLT": "V", "AMP": "A", "CEL": "°C", "KMH": "km/h",
         "RPM": "rpm", "BAR": "bar", "KMT": "km", "HUR": "h"}


@dataclass(frozen=True)
class Metric:
    name: str                       # what the API calls it
    entity_type: str
    attribute: str                  # NGSI-LD attribute, or "attribute.key" of a map value
    kind: str
    unit_code: Optional[str]        # None: the producer writes no unit
    label: str
    note: str = ""
    unit_name: Optional[str] = None  # for units that have no UN/CEFACT code here

    @property
    def unit(self) -> Optional[str]:
        return self.unit_name or UNITS.get(self.unit_code or "")

    def describe(self) -> Dict[str, Any]:
        return {"metric": self.name, "label": self.label, "kind": self.kind, "unit": self.unit,
                "entity_type": self.entity_type, "attribute": self.attribute,
                "note": self.note or None}


def _m(name: str, entity: str, attribute: str, kind: str, unit: Optional[str], label: str,
       note: str = "", unit_name: Optional[str] = None) -> Metric:
    assert kind in KINDS
    return Metric(name, entity, attribute, kind, unit, label, note, unit_name)


_GRID, _TRACTOR, _CHARGER, _LOAD = (
    "FarmEnergySystem", "ElectricTractor", "ChargingStation", "EnergyConsumer")
_MOTION, _ENGINE, _BOARD = "TractorMotion", "FarmSimulation", "FarmTaskBoard"
_INTEGRATION = "IntegrationHealth"

METRICS: Tuple[Metric, ...] = (
    # -- the grid connection and the supply model behind it -----------------------
    _m("grid.draw_kw", _GRID, "gridDrawKw", "gauge", "KWT", "Grid import",
       "Measured at the meter; negative while exporting."),
    _m("grid.cap_kw", _GRID, "gridCapKw", "step", "KWT", "Grid cap",
       "Configured contract limit; 0 for an off-grid farm."),
    _m("grid.pv_kw", _GRID, "pvKw", "gauge", "KWT", "PV output",
       "Production, not self-consumption."),
    _m("grid.price_eur_per_kwh", _GRID, "priceEurPerKwh", "step", None, "Tariff price",
       unit_name="EUR/kWh"),
    _m("grid.tariff", _GRID, "tariff", "state", None, "Tariff period"),
    _m("grid.off_grid", _GRID, "offGrid", "flag", None, "Off-grid"),
    _m("grid.import_kwh", _GRID, "gridImportKwh", "counter", "KWH", "Imported energy",
       "The meter's own total since midnight, 0.1 kWh steps."),
    _m("grid.pv_used_kwh", _GRID, "pvUsedKwh", "counter", "KWH", "PV energy used on the farm",
       "The meter's own total since midnight, 0.1 kWh steps."),
    _m("grid.unmet_kwh", _GRID, "unmetKwh", "counter", "KWH", "Unserved energy",
       "Demand the supply could not serve, total since midnight."),
    _m("grid.unmet_kw", _GRID, "unmetKw", "gauge", "KWT", "Unserved demand"),
    _m("grid.unmet_charging_kw", _GRID, "unmetChargingKw", "gauge", "KWT",
       "Charging held back by the supply"),
    _m("grid.pv_curtailed_kw", _GRID, "pvCurtailedKw", "gauge", "KWT", "PV with nowhere to go"),
    _m("storage.power_kw", _GRID, "storageKw", "gauge", "KWT", "Storage power",
       "Positive while discharging to the farm."),
    _m("storage.soc_pct", _GRID, "storageSocPct", "gauge", "P1", "Storage state of charge"),
    # -- tractors ------------------------------------------------------------------
    _m("tractor.soc_pct", _TRACTOR, "socPct", "gauge", "P1", "Battery state of charge"),
    _m("tractor.energy_kwh", _TRACTOR, "energyKwh", "gauge", "KWH", "Battery energy",
       "Energy remaining in the battery, not energy used."),
    _m("tractor.charging", _TRACTOR, "charging", "flag", None, "Charging requested and connected",
       "Docked, asking for charge and not full; says nothing about delivered power."),
    _m("tractor.discharging", _TRACTOR, "discharging", "flag", None, "Feeding the farm (V2L)"),
    _m("tractor.discharge_kw", _TRACTOR, "dischargeKw", "gauge", "KWT", "V2L power"),
    _m("tractor.task", _TRACTOR, "currentTask", "state", None, "Assigned task"),
    _m("tractor.available", _TRACTOR, "available", "flag", None, "Available"),
    # -- chargers and loads -----------------------------------------------------------
    _m("charger.power_kw", _CHARGER, "powerKw", "gauge", "KWT", "Delivered power",
       "Measured delivery, not the rating; negative while a tractor feeds the farm."),
    _m("charger.occupied_by", _CHARGER, "occupiedBy", "state", None, "Occupied by",
       "What the charger reports; it does not prove that the tractor stands there."),
    _m("charger.level", _CHARGER, "level", "state", None, "Charging level",
       "OFF is an intentional limit set by HARVEST or an operator."),
    _m("load.power_kw", _LOAD, "powerKw", "gauge", "KWT", "Load power",
       "Actual consumption; 0 while switched off or shed."),
    _m("load.shed", _LOAD, "shed", "flag", None, "Shed"),
    # -- motion, from the engine's own reports ---------------------------------------
    _m("motion.speed_mps", _MOTION, "speedMps", "gauge", "MTS", "Speed"),
    _m("motion.distance_m", _MOTION, "distanceM", "counter", "MTR", "Distance driven",
       "Odometer over the engine's reported poses; never the planned route."),
    _m("motion.moving_s", _MOTION, "movingS", "counter", "SEC", "Time in motion"),
    _m("motion.activity", _MOTION, "activity", "state", None, "Activity"),
    _m("motion.physical_state", _MOTION, "physicalState", "state", None, "Physical state"),
    _m("motion.task", _MOTION, "taskId", "state", None, "Task being executed"),
    _m("motion.at_task", _MOTION, "atTask", "flag", None, "At the work area"),
    _m("motion.blocked", _MOTION, "blocked", "flag", None, "Reported blocked"),
    _m("motion.blocked_reason", _MOTION, "blockedReason", "state", None, "Reason for the block"),
    _m("motion.contact_with", _MOTION, "contactWith", "state", None, "In contact with",
       "Measured by engines with contact physics; \"none\" elsewhere."),
    _m("motion.distance_to_task_m", _MOTION, "distanceToTaskM", "gauge", "MTR",
       "Distance to the target"),
    _m("motion.seq", _MOTION, "engineSeq", "counter", None, "Engine report number"),
    _m("motion.intent", _MOTION, "intent", "state", None, "Intent",
       "What HARVEST means it to do: idle, travel, work, charge, wait or stopped. Absent "
       "where the source does not say."),
    _m("motion.wait_reason", _MOTION, "waitReason", "state", None, "Reason for standing still",
       "Why it stands still on purpose; \"none\" while it does not wait."),
    _m("motion.wait_until_min", _MOTION, "waitUntilMin", "gauge", "MIN", "End of the wait",
       "Farm minute at which the wait is due to end; only where HARVEST itself has set one."),
    # -- the engine and the task board -------------------------------------------------
    _m("engine.connected", _ENGINE, "connected", "flag", None, "Simulator connected"),
    _m("engine.steps_per_s", _ENGINE, "stepsPerS", "gauge", None, "Simulation steps per second",
       unit_name="1/s"),
    _m("engine.sim_time_s", _ENGINE, "simTimeS", "counter", "SEC", "Physics time"),
    *(_m(f"tasks.{state}", _BOARD, f"taskCounts.{state}", "gauge", None, f"Tasks {state}",
         "A snapshot of the board; transitions are counted from task events.", "tasks")
      for state in ("pending", "assigned", "active", "completed", "deferred", "missed")),
    _m("tasks.executed_by", _BOARD, "executedBy", "state", None, "Execution evidence",
       "physical: a simulator's reports; clock: HARVEST's own time model."),
    # -- optional integrations, while they are in use -----------------------------------
    _m("integration.expected", _INTEGRATION, "expected", "flag", None, "Integration in use",
       "Switched on, or needed by the running simulator."),
    _m("integration.state", _INTEGRATION, "state", "state", None, "Integration state",
       "delivering: a separate subscriber receives what is due."),
    # -- real tractor telemetry (recorded or live) ------------------------------------
    *(_m(f"telemetry.{name}", TELEMETRY_TYPE, attribute, kind, unit, label, note)
      for name, attribute, kind, unit, label, note in (
          ("soc_pct", "socPct", "gauge", "P1", "Battery state of charge", ""),
          ("battery_voltage_v", "batteryVoltageV", "gauge", "VLT", "Battery voltage", ""),
          ("battery_current_a", "batteryCurrentA", "gauge", "AMP", "Battery current", ""),
          ("battery_power_kw", "batteryPowerKw", "gauge", "KWT", "Battery power",
           "Derived: voltage x current."),
          ("battery_temp_c", "batteryTempC", "gauge", "CEL", "Battery temperature", ""),
          ("discharged_energy_kwh", "dischargedEnergyKwh", "counter", "KWH", "Energy discharged",
           "Estimated: per-session counters added up."),
          ("speed_kmh", "speedKmh", "gauge", "KMH", "Speed", ""),
          ("drive_active", "driveActive", "flag", None, "Driving", ""),
          ("pto_active", "ptoActive", "flag", None, "PTO engaged", ""),
          ("controller_motor_temp_c", "controllerMotorTempC", "gauge", "CEL",
           "Motor controller temperature", ""),
          ("oil_temp_c", "oilTempC", "gauge", "CEL", "Oil temperature", ""),
          ("lifetime_km", "lifetimeKm", "counter", "KMT", "Odometer", ""),
          ("lifetime_hours", "lifetimeHours", "counter", "HUR", "Hour meter", ""),
          ("mission", "missionId", "state", None, "Mission", ""))),
)

BY_NAME: Dict[str, Metric] = {m.name: m for m in METRICS}

#: entity type -> its metrics.  The keys, with the three record types, are the
#: entity types the collector subscribes to and accepts.
BY_ENTITY: Dict[str, Tuple[Metric, ...]] = {
    kind: tuple(m for m in METRICS if m.entity_type == kind)
    for kind in dict.fromkeys(m.entity_type for m in METRICS)}

ENTITY_TYPES: Tuple[str, ...] = tuple(BY_ENTITY) + (RUN_TYPE, EVENT_TYPE, STREAM_TYPE)

#: Attributes a reading's entity carries besides its metrics.
RUN_ATTRS = ("runId", "farmMin")

#: The one entity of these types stands for the whole farm.
_ASSET_NAMES = {("FarmEnergySystem", "main"): "grid", ("FarmTaskBoard", "main"): "farm"}


def asset_of(entity_type: str, local_id: str) -> str:
    return _ASSET_NAMES.get((entity_type, local_id), local_id)


def asset_kind(metric: str) -> str:
    return metric.split(".", 1)[0]


def names_for(kinds: List[str]) -> List[str]:
    return [m.name for m in METRICS if m.kind in kinds]


__all__ = ["BY_ENTITY", "BY_NAME", "ENTITY_TYPES", "EVENT_TYPE", "METRICS", "Metric", "RUN_ATTRS",
           "RUN_TYPE", "STREAM_TYPE", "TELEMETRY_TYPE", "UNITS", "URN", "asset_kind", "asset_of",
           "names_for"]
