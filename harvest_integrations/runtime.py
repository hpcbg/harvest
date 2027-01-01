"""
Live fleet runtime.

Builds a :class:`harvest_control.FleetInterface` backend from the
``integrations.fleet`` section of ``config.yaml`` and, for simulation
backends, advances it continuously on a background thread so HTTP/FIWARE/ROS
consumers see a farm that moves in real time.

Backend selection (``integrations.fleet.backend``, env override
``HARVEST_FLEET_BACKEND``):

* ``sim``     -- ``harvest_control.SimulationFleetInterface`` (zero deps);
* ``devices`` -- :class:`DeviceFleetInterface` talking Modbus/OPC-UA to real
  hardware or to the bundled farm simulator.

For the ``devices`` backend the endpoint list is *derived from the farm
config* (fleet, charging stations, energy consumers) using the same wire
conventions the bundled simulator serves, so config.yaml stays the single
source of device identity.  Fully custom endpoints (arbitrary point maps,
extra protocols) can be appended under ``integrations.fleet.custom_devices``.

Real telemetry (``integrations.telemetry``, env ``HARVEST_TELEMETRY_*``) is a
separate, inbound-only layer: a :class:`~harvest_integrations.telemetry.service.TelemetryService`
feeds canonical ZETRABOT states into a registry, and this runtime *merges*
those tractors into every snapshot (as ``zetrabot_<id>`` unless mapped onto
an existing fleet id).  Commands never go through it -- control stays with
the fleet backend (DeviceIO / Modbus / OPC-UA).
"""
from __future__ import annotations

import os
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from harvest_control.interface import Command, CommandAck, FleetInterface, FleetSnapshot
from harvest_control.sim_backend import SimulationFleetInterface

from .activity import ActivityWriter
from .devices.base import DeviceEndpoint, PointSpec, endpoint_from_dict
from .devices.fleet_backend import DeviceFleetInterface

_REPO_ROOT = Path(__file__).resolve().parents[1]

# Wire conventions shared with harvest_integrations.simulators (see
# modbus_server.py / opcua_server.py for the authoritative maps).
_MODBUS_GRID_POINTS = {
    "clock_min": (0, 1.0), "grid_draw_kw": (1, 0.1), "grid_cap_kw": (2, 0.1),
    "pv_kw": (3, 0.1), "tariff_code": (4, 1.0), "price_eur_per_kwh": (5, 0.001),
    # Supply model (see modbus_server.py); a meter without them reads zeros.
    "unmet_kw": (6, 0.1), "storage_kw": (7, 0.1), "storage_soc_pct": (8, 0.1),
    "grid_import_kwh": (9, 0.1), "unmet_kwh": (10, 0.1), "pv_used_kwh": (11, 0.1),
    "supply_flags": (12, 1.0), "unmet_charging_kw": (13, 0.1),
    "pv_curtailed_kw": (14, 0.1), "storage_capacity_kwh": (15, 0.1),
}
_CHARGER_BASE, _LOAD_BASE, _STRIDE = 100, 200, 10
_OPCUA_TRACTOR_POINTS = {
    "soc_pct": "SoC_pct", "energy_kwh": "Energy_kWh", "available": "Available",
    "charging": "Charging", "discharging": "Discharging",
    "discharge_kw": "Discharge_kW", "pos_x": "Pos_X", "pos_y": "Pos_Y",
}
_OPCUA_TRACTOR_WRITABLE = {"charge_request": "Charge_Request", "v2l_kw": "V2L_kW"}
#: Which charger a tractor is asked to take (its number from 1, 0 for any).  Only
#: the bundled device simulator has it, and an older one of those has not: it is
#: optional, and a request works without it.
_OPCUA_SIMULATED_WRITABLE = {"charge_target": "Charge_Target"}
#: Only the bundled device simulator has these (simulators/battery.py), and only
#: since it models consumption: optional, and never looked for on a real tractor.
_OPCUA_SIMULATED_BATTERY = {
    "sim_model": "Sim_Model", "sim_exhausted": "Sim_Exhausted", "sim_seq": "Sim_Activity_Seq",
    "model_capacity_kwh": "Sim_Model_Capacity_kWh",
    "model_driving_kwh_per_km": "Sim_Model_Driving_kWh_per_km",
    "model_idle_kwh_per_h": "Sim_Model_Idle_kWh_per_h",
    "model_charging_efficiency": "Sim_Model_Charging_Efficiency",
    "sim_elapsed_min": "Sim_Elapsed_min",
    "sim_start_kwh": "Sim_Start_kWh", "sim_driving_kwh": "Sim_Driving_kWh",
    "sim_pto_kwh": "Sim_PTO_kWh", "sim_standby_kwh": "Sim_Standby_kWh",
    "sim_charged_kwh": "Sim_Charged_kWh", "sim_v2l_kwh": "Sim_V2L_kWh",
    "sim_short_kwh": "Sim_Short_kWh", "sim_distance_m": "Sim_Distance_m",
}
#: Where that simulator takes what a tractor did (activity.py).
SIMULATED_ACTIVITY = "Sim_Activity"


def fleet_settings(cfg: Dict[str, Any]) -> Dict[str, Any]:
    return (cfg.get("integrations") or {}).get("fleet") or {}


#: Hosts of the bundled farm-device simulator (the Compose service, or the same
#: program on this computer).  Devices anywhere else are taken to be real ones.
_SIMULATED_DEVICE_HOSTS = ("farm-sim", "127.0.0.1", "localhost", "::1")


def source_kind(cfg: Dict[str, Any]) -> str:
    """What the live fleet readings ARE: ``simulation`` or ``field_devices``.

    Speaking Modbus and OPC-UA does not make a reading real: the default stack
    speaks both to a simulator.  A site whose real gateway is on this computer
    says so with ``integrations.fleet.source_kind: field_devices``.
    """
    settings = fleet_settings(cfg)
    explicit = str(settings.get("source_kind") or "").strip().lower()
    if explicit in ("simulation", "field_devices"):
        return explicit
    backend = os.environ.get("HARVEST_FLEET_BACKEND", str(settings.get("backend", "sim"))).lower()
    if backend != "devices":
        return "simulation"
    host = os.environ.get("HARVEST_MODBUS_HOST", str(settings.get("modbus_host", "127.0.0.1")))
    return "simulation" if host in _SIMULATED_DEVICE_HOSTS else "field_devices"


# --------------------------------------------------------------------------- #
#  Endpoint derivation
# --------------------------------------------------------------------------- #
def build_device_endpoints(cfg: Dict[str, Any]) -> List[DeviceEndpoint]:
    """Derive device endpoints from the farm config + integration settings."""
    settings = fleet_settings(cfg)
    modbus_host = os.environ.get(
        "HARVEST_MODBUS_HOST", str(settings.get("modbus_host", "127.0.0.1")))
    modbus_port = int(os.environ.get(
        "HARVEST_MODBUS_PORT", settings.get("modbus_port", 5020)))
    opcua_endpoint = os.environ.get(
        "HARVEST_OPCUA_ENDPOINT",
        str(settings.get("opcua_endpoint", "opc.tcp://127.0.0.1:4840/harvest/")))
    modbus_opts = {"host": modbus_host, "port": modbus_port}

    endpoints: List[DeviceEndpoint] = [DeviceEndpoint(
        device_id="grid",
        kind="grid",
        protocol="modbus",
        options=dict(modbus_opts),
        points={
            name: PointSpec(name, addr, scale)
            for name, (addr, scale) in _MODBUS_GRID_POINTS.items()
        },
    )]

    fleet = (cfg.get("tractors") or {}).get("fleet") or []
    for entry in fleet:
        if not entry.get("enabled", True):
            continue
        tid = str(entry["id"])
        points = {
            name: PointSpec(name, node) for name, node in _OPCUA_TRACTOR_POINTS.items()
        }
        points.update({
            name: PointSpec(name, node, writable=True)
            for name, node in _OPCUA_TRACTOR_WRITABLE.items()
        })
        if source_kind(cfg) == "simulation":
            points.update({name: PointSpec(name, node, optional=True)
                           for name, node in _OPCUA_SIMULATED_BATTERY.items()})
            points.update({name: PointSpec(name, node, writable=True, optional=True)
                           for name, node in _OPCUA_SIMULATED_WRITABLE.items()})
        endpoints.append(DeviceEndpoint(
            device_id=tid, kind="tractor", protocol="opcua",
            options={"endpoint": opcua_endpoint, "object_path": tid},
            points=points,
        ))

    stations = (cfg.get("charging") or {}).get("stations") or []
    for i, entry in enumerate(stations):
        base = _CHARGER_BASE + i * _STRIDE
        endpoints.append(DeviceEndpoint(
            device_id=str(entry["id"]), kind="charger", protocol="modbus",
            options=dict(modbus_opts),
            points={
                "power_kw": PointSpec("power_kw", base + 0, 0.1),
                "level": PointSpec("level", base + 1, writable=True),
                "occupied": PointSpec("occupied", base + 2),
            },
        ))

    for i, entry in enumerate(cfg.get("energy_consumers") or []):
        base = _LOAD_BASE + i * _STRIDE
        endpoints.append(DeviceEndpoint(
            device_id=str(entry["id"]), kind="load", protocol="modbus",
            options=dict(modbus_opts),
            points={
                "power_kw": PointSpec("power_kw", base + 0, 0.1),
                "shed": PointSpec("shed", base + 1, writable=True),
            },
        ))

    for raw in settings.get("custom_devices") or []:
        endpoints.append(endpoint_from_dict(raw))
    return endpoints


# --------------------------------------------------------------------------- #
#  Runtime
# --------------------------------------------------------------------------- #
class FleetRuntime:
    """Thread-safe facade over a live fleet backend.

    For non-real-time backends a daemon thread advances the simulation by
    ``sim_minutes_per_s`` every second (default 1.0: one real second is one
    simulated minute, matching the bundled farm simulator's 60x speedup).
    """

    def __init__(self, cfg: Dict[str, Any]):
        settings = fleet_settings(cfg)
        self.backend_name = os.environ.get(
            "HARVEST_FLEET_BACKEND", str(settings.get("backend", "sim"))).lower()
        self.sim_minutes_per_s = float(settings.get("sim_minutes_per_s", 1.0))
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None

        if self.backend_name == "devices":
            self.fleet: FleetInterface = DeviceFleetInterface(build_device_endpoints(cfg))
        elif self.backend_name == "sim":
            grid_cap = float((cfg.get("grid") or {}).get("max_power_kw", 10.5))
            self.fleet = SimulationFleetInterface(grid_cap_kw=grid_cap)
        else:
            raise ValueError(
                f"Unknown integrations.fleet.backend {self.backend_name!r} "
                "(expected 'sim' or 'devices')")
        #: Tells the SIMULATED tractors what they did (see follow_activity).
        self.activity: Optional[ActivityWriter] = None
        self._simulated_devices = (self.backend_name == "devices"
                                   and source_kind(cfg) == "simulation")

        if not self.fleet.is_real_time():
            self._thread = threading.Thread(
                target=self._advance_loop, name="fleet-advance", daemon=True)
            self._thread.start()

        # Real telemetry (optional, inbound only).  A misconfigured or
        # not-yet-implemented source (the AWS scaffold) is REPORTED through
        # telemetry_error / Diagnostics, never allowed to take the fleet down.
        self.telemetry = None
        self.telemetry_error = ""
        try:
            from .telemetry.service import build_telemetry_service
            self.telemetry = build_telemetry_service(cfg, repo_root=_REPO_ROOT)
        except Exception as exc:                                   # noqa: BLE001
            self.telemetry_error = f"{type(exc).__name__}: {exc}"

    # -- boundary methods (thread-safe) ---------------------------------------
    def snapshot(self) -> FleetSnapshot:
        with self._lock:
            snap = self.fleet.snapshot()
        if snap.observed is None:
            # An in-process backend computes its state when asked: now is when.
            now = round(time.time(), 3)
            snap.observed = {dev: {"ts": now, "reachable": True} for dev in (
                ["grid"] + [t.id for t in snap.tractors] + [c.id for c in snap.chargers]
                + [l.id for l in snap.loads])}
        return self._merge_telemetry(snap)

    def submit(self, commands: List[Command]) -> List[CommandAck]:
        with self._lock:
            return list(self.fleet.submit(commands))

    def follow_activity(self, ledger: Any) -> None:
        """From now on every simulated tractor is told what ``ledger`` counts for
        it: its battery pays for that (activity.py).  A real tractor knows what
        it did, and nothing is ever written to it."""
        if self._simulated_devices and self.activity is None:
            self.activity = ActivityWriter(ledger, self._write_activity)

    def _write_activity(self, tractor_id: str, text: str) -> bool:
        with self._lock:
            return self.fleet.write_document(tractor_id, SIMULATED_ACTIVITY, text)

    def status(self) -> Dict[str, Any]:
        doc = {
            "backend": self.backend_name,
            "real_time": self.fleet.is_real_time(),
            "sim_minutes_per_s": None if self.fleet.is_real_time() else self.sim_minutes_per_s,
        }
        if self.telemetry is not None:
            doc["telemetry"] = self.telemetry.status()
        elif self.telemetry_error:
            doc["telemetry"] = {"source": None, "error": self.telemetry_error}
        if self.activity is not None:
            doc["activity"] = self.activity.status()
        return doc

    # -- real telemetry --------------------------------------------------------
    def _merge_telemetry(self, snap: FleetSnapshot) -> FleetSnapshot:
        """Add (or, when mapped onto an existing id, replace) real tractors."""
        if self.telemetry is None:
            return snap
        try:
            real = self.telemetry.tractor_states()
        except Exception:                                          # noqa: BLE001
            return snap
        if not real:
            return snap
        by_id = {t.id: t for t in real}
        # A real (or replayed) tractor is marked as such, so nothing downstream
        # can count it as part of the simulated farm day.
        observed = dict(snap.observed or {})
        for t in real:
            observed[t.id] = {**observed.get(t.id, {}), "source": self.telemetry.source_kind(),
                              "reachable": bool(t.available)}
        merged = [by_id.pop(t.id, t) for t in snap.tractors]
        merged.extend(by_id.values())
        return FleetSnapshot(grid=snap.grid, tractors=merged,
                             chargers=snap.chargers, loads=snap.loads, observed=observed)

    def telemetry_document(self) -> Dict[str, Any]:
        """``GET /api/telemetry`` -- honest even when nothing is configured."""
        if self.telemetry is not None:
            return self.telemetry.document()
        if self.telemetry_error:
            return {"state": "failed", "mode": None, "source": None, "tractors": [],
                    "error": self.telemetry_error}
        return {"state": "inactive", "mode": None, "source": None, "tractors": [],
                "error": "",
                "detail": "no telemetry source configured (integrations.telemetry.source "
                          "/ HARVEST_TELEMETRY_SOURCE=csv, or ./run_harvest_dashboard.sh replay)"}

    def device_diagnostics(self) -> List[Dict[str, Any]]:
        """Per-device rows for the Diagnostics view.

        ``devices`` backend: real protocol/reachability data from
        :meth:`DeviceFleetInterface.diagnostics`.  ``sim`` backend: the same
        row shape synthesised from the reference simulation, with protocol
        ``sim`` — deliberate simulation must read as such, never as a failure
        or as a live protocol (WISEPACK's honesty rule).
        """
        diag = getattr(self.fleet, "diagnostics", None)
        if callable(diag):
            with self._lock:
                rows = list(diag())
            return rows + self._telemetry_rows()
        now = time.time()
        with self._lock:
            snap = self.fleet.snapshot()          # backend only: real rows come from telemetry
        rows: List[Dict[str, Any]] = []
        for t in snap.tractors:
            rows.append(_sim_row(t.id, "tractor", now, {
                "soc_pct": round(t.soc_pct, 2), "charging": float(t.charging),
                "discharging": float(t.discharging)}))
        for c in snap.chargers:
            rows.append(_sim_row(c.id, "charger", now, {
                "power_kw": round(c.power_kw, 3),
                "occupied": 1.0 if c.occupied_by else 0.0}))
        for l in snap.loads:
            rows.append(_sim_row(l.id, "load", now, {
                "power_kw": round(l.power_kw, 3), "shed": float(l.shed)}))
        rows.append(_sim_row("grid", "grid", now, {
            "grid_draw_kw": round(snap.grid.grid_draw_kw, 3),
            "pv_kw": round(snap.grid.pv_kw, 3),
            "grid_cap_kw": round(snap.grid.grid_cap_kw, 3)}))
        return rows + self._telemetry_rows()

    def _telemetry_rows(self) -> List[Dict[str, Any]]:
        """Device rows for real tractors, tagged with the source kind (``csv-replay``)."""
        if self.telemetry is None:
            return []
        try:
            return self.telemetry.device_rows()
        except Exception:                                          # noqa: BLE001
            return []

    def close(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        if self.activity is not None:
            self.activity.close()
        if self.telemetry is not None:
            self.telemetry.close()
        close = getattr(self.fleet, "close", None)
        if callable(close):
            close()

    # -- background advance ----------------------------------------------------
    def _advance_loop(self) -> None:
        while not self._stop.wait(1.0):
            with self._lock:
                self.fleet.advance(self.sim_minutes_per_s)


def _sim_row(dev_id: str, kind: str, now: float, values: Dict[str, float]) -> Dict[str, Any]:
    return {
        "id": dev_id, "kind": kind, "protocol": "sim",
        "endpoint": "in-process reference simulation",
        "reachable": True, "last_read_ts": now, "values": values,
    }


