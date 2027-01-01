"""
DeviceFleetInterface -- a :class:`harvest_control.FleetInterface` backend that
reads and actuates *real* field devices through the ``DeviceIO`` seam.

This is the third implementation of the fleet contract, next to
``SimulationFleetInterface`` (pure Python) and the ROS 2 bridge:

    decision layer -> FleetInterface -> { simulation | ROS 2 | field devices }

The HARVEST semantic model stays authoritative: everything returned from
:meth:`snapshot` is a ``harvest_control`` dataclass, and protocol details
(registers, node ids, scaling) never cross this module's boundary.

Wire conventions (matching the bundled farm simulators, overridable per point
in configuration):

======== ==========================================================
kind     expected points
======== ==========================================================
grid     clock_min, grid_draw_kw, grid_cap_kw, pv_kw, tariff_code,
         price_eur_per_kwh
tractor  soc_pct, energy_kwh, available, charging, discharging,
         discharge_kw, pos_x, pos_y  [+ writable charge_request, v2l_kw]
charger  power_kw, level, occupied   [level writable 0=off 1=half 2=full;
         occupied = 1-based index into the configured tractor list, 0=free]
load     power_kw, shed              [shed writable 0/1]
======== ==========================================================

A SIMULATED tractor says more about its battery: the ``sim_*`` and ``model_*``
points of ``simulators/battery.py``, which reach the snapshot as ``energy_use``,
and one document that is written to it, not read (:meth:`write_document`).
"""
from __future__ import annotations

import threading
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

from harvest_control.interface import (
    ChargerLevel,
    ChargerState,
    Command,
    CommandAck,
    CommandType,
    FleetInterface,
    FleetSnapshot,
    GridState,
    LoadState,
    TractorState,
)

from .base import DeviceEndpoint, DeviceIO, create_device_io

_TARIFF_BY_CODE = {0: "valle", 1: "llano", 2: "punta"}
_LEVEL_BY_CODE = {0: ChargerLevel.OFF, 1: ChargerLevel.HALF, 2: ChargerLevel.FULL}
_CODE_BY_LEVEL = {v: k for k, v in _LEVEL_BY_CODE.items()}

Reading = Tuple[float, Optional[Dict[str, float]]]      # when, and what (None: unreachable)

#: A server none of whose devices has answered for this long keeps nobody
#: waiting: what is missing counts as unreachable until it answers.
SILENT_SERVER_S = 1.5
#: Read in memory: they cannot hang.
_IN_MEMORY = ("fake",)


class _ServerReader:
    """Reads the devices behind one server, one after the other, beside the caller.

    A device that is off refuses the connection, and that takes no time.  One that
    hangs, or whose cable was cut, does not answer at all.  Fifteen of those used
    to hold up every snapshot, and with it the dashboard, the scheduler and the
    FIWARE mirror, for more than a minute (measured with a frozen device server).
    """

    def __init__(self) -> None:
        self.ios: Dict[str, DeviceIO] = {}
        self._news = threading.Condition()
        self._found: Dict[str, Reading] = {}
        self.busy = False                       # a round is under way
        self._silent = False                    # and somebody has waited in vain for it

    def start(self) -> None:
        """Begins a round, unless the last one is still under way or has left
        readings that came too late for the snapshot that asked for them."""
        with self._news:
            if self.busy or self._found:
                return
            self.busy, self._silent = True, False
        threading.Thread(target=self._round, name="device-read", daemon=True).start()

    def _round(self) -> None:
        try:
            for device_id, io in self.ios.items():
                values = io.read()
                with self._news:
                    self._found[device_id] = (time.time(), values)
                    self._news.notify_all()
        finally:
            with self._news:
                self.busy = False
                self._news.notify_all()

    def collect(self) -> Dict[str, Reading]:
        """What was read.  Waits as long as one device after the other answers."""
        with self._news:
            while self.busy and not self._silent:
                known = len(self._found)
                self._news.wait_for(lambda: not self.busy or len(self._found) > known,
                                    SILENT_SERVER_S)
                self._silent = self.busy and len(self._found) == known
            found, self._found = self._found, {}
            return found


class DeviceFleetInterface(FleetInterface):
    """Aggregates one ``DeviceIO`` per endpoint into fleet snapshots/commands."""

    def __init__(self, endpoints: Sequence[DeviceEndpoint]):
        self._endpoints: Dict[str, DeviceEndpoint] = {}
        self._ios: Dict[str, DeviceIO] = {}
        self._last_good: Dict[str, Dict[str, float]] = {}
        # Per-device read health, kept for the diagnostics view:
        # device_id -> {"reachable": bool, "ts": epoch of last attempt,
        #               "ok_ts": epoch of last successful read}
        self._read_health: Dict[str, Dict[str, Any]] = {}
        self._lock = threading.Lock()
        self._readers: Dict[str, _ServerReader] = {}        # by server
        for ep in endpoints:
            self._endpoints[ep.device_id] = ep
            io = self._ios[ep.device_id] = create_device_io(ep)
            if ep.protocol.lower() not in _IN_MEMORY:
                server = f"{ep.protocol} {_endpoint_label(ep)}"
                self._readers.setdefault(server, _ServerReader()).ios[ep.device_id] = io
        self._tractor_ids: List[str] = [
            ep.device_id for ep in endpoints if ep.kind == "tractor"
        ]
        self._charger_ids: List[str] = [
            ep.device_id for ep in endpoints if ep.kind == "charger"
        ]

    # -- FleetInterface -------------------------------------------------------
    def snapshot(self) -> FleetSnapshot:
        with self._lock:
            found = self._read_all()
        now = time.time()
        readings = {}
        for dev_id in self._ios:
            read_at, vals = found.get(dev_id, (now, None))
            readings[dev_id] = vals
            health = self._read_health.setdefault(dev_id, {"ok_ts": None})
            health["reachable"] = vals is not None
            health["ts"] = now
            if vals is not None:
                health["ok_ts"] = read_at
        grid = GridState(0, 0.0, 0.0, 0.0, "valle", 0.0)
        tractors: List[TractorState] = []
        chargers: List[ChargerState] = []
        loads: List[LoadState] = []

        for dev_id, ep in self._endpoints.items():
            vals = readings.get(dev_id)
            reachable = vals is not None
            if reachable:
                self._last_good[dev_id] = vals
            else:
                vals = self._last_good.get(dev_id, {})

            if ep.kind == "grid":
                grid = GridState(
                    clock_min=int(vals.get("clock_min", 0)),
                    grid_draw_kw=vals.get("grid_draw_kw", 0.0),
                    grid_cap_kw=vals.get("grid_cap_kw", 0.0),
                    pv_kw=vals.get("pv_kw", 0.0),
                    tariff=_TARIFF_BY_CODE.get(int(vals.get("tariff_code", 0)), "valle"),
                    price_eur_per_kwh=vals.get("price_eur_per_kwh", 0.0),
                    energy=_energy(vals),
                )
            elif ep.kind == "tractor":
                pos = None
                if "pos_x" in vals and "pos_y" in vals:
                    pos = (vals["pos_x"], vals["pos_y"])
                tractors.append(TractorState(
                    id=dev_id,
                    soc_pct=vals.get("soc_pct", 0.0),
                    energy_kwh=vals.get("energy_kwh", 0.0),
                    available=reachable and bool(round(vals.get("available", 1.0))),
                    charging=bool(round(vals.get("charging", 0.0))),
                    current_task=None,       # task state lives in HARVEST, not on the wire
                    position=pos,
                    discharging=bool(round(vals.get("discharging", 0.0))),
                    discharge_kw=vals.get("discharge_kw", 0.0),
                    energy_use=_energy_use(vals),
                ))
            elif ep.kind == "charger":
                occ = int(round(vals.get("occupied", 0.0)))
                occupied_by = (
                    self._tractor_ids[occ - 1]
                    if 0 < occ <= len(self._tractor_ids) else None
                )
                chargers.append(ChargerState(
                    id=dev_id,
                    level=_LEVEL_BY_CODE.get(int(round(vals.get("level", 0.0))), ChargerLevel.OFF),
                    power_kw=vals.get("power_kw", 0.0),
                    occupied_by=occupied_by,
                ))
            elif ep.kind == "load":
                loads.append(LoadState(
                    id=dev_id,
                    name=str(ep.options.get("name", dev_id)),
                    shed=bool(round(vals.get("shed", 0.0))),
                    power_kw=vals.get("power_kw", 0.0),
                ))
        observed = {
            dev_id: {"ts": round(health["ok_ts"], 3) if health.get("ok_ts") else None,
                     "reachable": bool(health.get("reachable"))}
            for dev_id, health in self._read_health.items()}
        return FleetSnapshot(grid=grid, tractors=tractors, chargers=chargers, loads=loads,
                             observed=observed)

    def _read_all(self) -> Dict[str, Reading]:
        """All servers at once, the devices behind each in turn."""
        for reader in self._readers.values():
            reader.start()
        found: Dict[str, Reading] = {}
        for reader in self._readers.values():
            found.update(reader.collect())
        for device_id, io in self._ios.items():
            if self._endpoints[device_id].protocol.lower() in _IN_MEMORY:
                found[device_id] = (time.time(), io.read())
        return found

    def submit(self, commands: Sequence[Command]) -> list[CommandAck]:
        return [self._submit_one(cmd) for cmd in commands]

    def is_real_time(self) -> bool:
        return True

    def diagnostics(self) -> List[Dict[str, Any]]:
        """Per-device health rows for the Diagnostics view.

        Reflects the *last snapshot's* read results; call :meth:`snapshot`
        first for fresh data.  Values are last-good engineering units, so a
        temporarily unreachable device still shows what it last reported.
        """
        rows: List[Dict[str, Any]] = []
        for dev_id, ep in self._endpoints.items():
            health = self._read_health.get(dev_id, {})
            rows.append({
                "id": dev_id,
                "kind": ep.kind,
                "protocol": ep.protocol,
                "endpoint": _endpoint_label(ep),
                "reachable": health.get("reachable"),   # None = not read yet
                "last_read_ts": health.get("ok_ts"),
                "values": dict(self._last_good.get(dev_id, {})),
            })
        return rows

    def close(self) -> None:
        with self._lock:
            for io in self._ios.values():
                io.close()

    # -- command mapping ------------------------------------------------------
    def _submit_one(self, cmd: Command) -> CommandAck:
        try:
            if cmd.type == CommandType.SET_CHARGER_LEVEL:
                level = cmd.value if isinstance(cmd.value, ChargerLevel) else ChargerLevel(cmd.value)
                self._write(cmd.target_id, "level", _CODE_BY_LEVEL[level])
            elif cmd.type == CommandType.SHED_LOAD:
                self._write(cmd.target_id, "shed", 1)
            elif cmd.type == CommandType.RESTORE_LOAD:
                self._write(cmd.target_id, "shed", 0)
            elif cmd.type == CommandType.REQUEST_CHARGE:
                note = self._name_charger(cmd)
                self._write(cmd.target_id, "charge_request", 1)
                return CommandAck(cmd, True, note)
            elif cmd.type == CommandType.RELEASE_CHARGE:
                self._write(cmd.target_id, "charge_request", 0)
            elif cmd.type == CommandType.V2L_START:
                self._write(cmd.target_id, "v2l_kw", float(cmd.value or 0.0))
            elif cmd.type == CommandType.V2L_STOP:
                self._write(cmd.target_id, "v2l_kw", 0.0)
            else:
                # Task assignment stays inside HARVEST's decision layer; field
                # devices have no notion of it.
                return CommandAck(cmd, False,
                                  f"{cmd.type.value} not supported by device backend")
            return CommandAck(cmd, True)
        except Exception as exc:
            return CommandAck(cmd, False, str(exc))

    def _name_charger(self, cmd: Command) -> str:
        """Tells a tractor which charger it is asked to take, BEFORE the request:
        its number in the list of chargers from 1, and 0 when none was named (so
        that an earlier choice does not stay).  Returns what to say about it.

        Only a tractor that has the point can be told (the bundled simulator).
        Any other takes the request as before, and the answer says so.
        """
        wanted = None if cmd.value in (None, "") else str(cmd.value)
        if wanted is not None and wanted not in self._charger_ids:
            raise KeyError(f"Unknown charger id {wanted!r}")
        endpoint = self._endpoints.get(cmd.target_id)
        unable = (f"{cmd.target_id} cannot be told a charger: it takes the first free one"
                  if wanted else "")
        if endpoint is None or "charge_target" not in endpoint.points:
            return unable
        try:
            self._write(cmd.target_id, "charge_target",
                        self._charger_ids.index(wanted) + 1 if wanted else 0)
        except LookupError:
            return unable                   # an older simulator, without that node
        return f"at {wanted}" if wanted else ""

    def _write(self, device_id: str, point: str, value: float) -> None:
        io = self._ios.get(device_id)
        if io is None:
            raise KeyError(f"Unknown device id {device_id!r}")
        with self._lock:
            self._must_answer(device_id)
            io.write(point, value)

    def write_document(self, device_id: str, address: str, text: str) -> bool:
        """Hands a text to a device, beside its points.  False when this device
        or its protocol takes none; ConnectionError while it does not answer."""
        write = getattr(self._ios.get(device_id), "write_text", None)
        if write is None:
            return False
        with self._lock:
            self._must_answer(device_id)
            return bool(write(address, text))

    def _must_answer(self, device_id: str) -> None:
        if any(r.busy and device_id in r.ios for r in self._readers.values()):
            raise ConnectionError(f"{device_id} does not answer")


def _endpoint_label(ep: DeviceEndpoint) -> str:
    """Human-readable connection target (no secrets — host/port/URL only)."""
    if ep.protocol == "modbus":
        return f"{ep.options.get('host', '?')}:{ep.options.get('port', '?')}"
    if ep.protocol == "opcua":
        return str(ep.options.get("endpoint", "?"))
    return ep.protocol


def _energy_use(vals: Dict[str, float]) -> Optional[Dict[str, Any]]:
    """The balance of a simulated battery, when the device keeps one."""
    if not vals.get("sim_model"):
        return None
    return {"model": int(vals["sim_model"]), "exhausted": bool(vals.get("sim_exhausted")),
            "seq": int(vals.get("sim_seq", 0)),
            "parameters": {name[6:]: value for name, value in vals.items()
                           if name.startswith("model_")},
            **{name[4:]: round(value, 4) for name, value in vals.items()
               if name.startswith("sim_") and name.endswith(("_kwh", "_m", "_min"))}}


def _energy(vals):
    """The supply-model readings of the grid meter, when it reports them."""
    if "supply_flags" not in vals:
        return None
    flags = int(vals.get("supply_flags") or 0) & 0xFFFF
    keys = ("unmet_kw", "unmet_charging_kw", "storage_kw", "storage_soc_pct",
            "storage_capacity_kwh", "grid_import_kwh", "unmet_kwh", "pv_used_kwh",
            "pv_curtailed_kw")
    out = {key: round(float(vals.get(key, 0.0)), 2) for key in keys}
    out.update(off_grid=bool(flags & 1), limit_enforced=bool(flags & 2),
               storage_installed=bool(flags & 4))
    return out
