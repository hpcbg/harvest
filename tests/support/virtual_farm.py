"""A whole farm in virtual time: an experiment comes out the same on every computer.

The parts are the real ones -- the simulated devices (``FarmState``) behind the
device fleet interface, the scheduler and its task service, the Lightweight
engine on the real farm layout, the run recorder, the odometer, the FIWARE sync
with its NGSI-LD mapper, the history's ingestor and its alert rules.

Two things are not real.  The clock moves only when it is told to, so a farm day
takes seconds.  And the wires between the parts are function calls: no HTTP, no
Modbus or OPC-UA, no broker, no ROS 2 -- nothing outside this process, and no
running stack, is touched.
"""
from __future__ import annotations

import contextlib
import json
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple
from unittest import mock

import yaml

from harvest_control.interface import Command, CommandType
from harvest_integrations import activity, motion, runs
from harvest_integrations.analytics.rules import Engine as RuleEngine
from harvest_integrations.codec import snapshot_to_dict
from harvest_integrations.devices.base import DeviceEndpoint
from harvest_integrations.devices.fleet_backend import DeviceFleetInterface
from harvest_integrations.farm import build_layout, profiles
from harvest_integrations.fiware import entities as mapper
from harvest_integrations.fiware.client import ContextBrokerError
from harvest_integrations.fiware.sync import ContextSync
from harvest_integrations.runtime import build_device_endpoints
from harvest_integrations.simulators import adapter as adapters
from harvest_integrations.simulators.battery import MODEL_VERSION
from harvest_integrations.simulators.farm_state import FarmState
from harvest_integrations.simulators.opcua_server import charger_by_number
from harvest_integrations.simulators.isaac import contract
from harvest_integrations.tasks import LiveTaskService
from tests.support.history import History

REPO = Path(__file__).resolve().parents[2]
#: 2026-06-01T06:00:00Z; any moment would do.
START_UNIX = 1_780_293_600.0
#: Engine steps per second (as the engines' runner), and every how many of them
#: each part has its turn: the periods of the running stack.
HZ = 30
EVERY = {"devices": HZ, "goals": HZ, "tasks": HZ, "command": HZ // 2, "report": HZ // 5,
         "rules": HZ}


class Clock:
    def __init__(self, unix: float):
        self.unix = self._zero = unix

    def time(self) -> float:
        return self.unix

    def monotonic(self) -> float:
        return 1000.0 + self.unix - self._zero


class _Broker:
    """The context broker's place: keeps the newest entities, tells the history."""

    def __init__(self, deliver: Callable[[List[Dict[str, Any]]], None]):
        self.entities: Dict[str, Dict[str, Any]] = {}
        self._deliver = deliver
        self.reachable = True

    def upsert_entities(self, entities):
        if not self.reachable:
            raise ContextBrokerError("the broker does not answer")
        for entity in entities:
            self.entities.setdefault(entity["id"], {}).update(entity)
        self._deliver(entities)
        return []

    def get_entity(self, entity_id):
        entity = self.entities.get(entity_id)
        return entity and {k: v.get("value", v.get("object")) if isinstance(v, dict) else v
                           for k, v in entity.items()}

    def query_entities(self, *_args, **_kwargs):
        return []

    def delete_entities(self, entity_ids):
        for entity_id in entity_ids:
            self.entities.pop(entity_id, None)

    def dds_topics(self):
        return None


class VirtualFarm:
    """One farm with its simulator, its schedule, its history and its alerts."""

    def __init__(self, folder: Any, profile: str = "pilot6_grid", engine: str = "lightweight",
                 mirror_s: float = 2.0, rules: Optional[Dict[str, Any]] = None,
                 config: Optional[Dict[str, Any]] = None, mirror_phase: int = 0,
                 devices: type = FarmState, consumption: bool = False,
                 charging: Optional[Dict[str, Any]] = None,
                 adjust: Optional[Callable[[Dict[str, Any]], None]] = None):
        """``consumption``: the batteries pay for driving, work and standby, as in
        the running stack.  Without it the devices are those from before that
        model, which the recorded case of tractor 3 was made with.

        ``charging``: settings of the charging policy (charging.py), which is
        then switched on.  Without it nothing charges a tractor by itself, as in
        every experiment that was recorded before there was such a policy.

        ``adjust``: called with the configuration once its profile is applied
        and before anything is built from it -- other battery levels at the
        start of the day, fewer tasks."""
        # config.yaml alone: a computer's own config.local.yaml has no say here.
        base = config or yaml.safe_load((REPO / "config.yaml").read_text(encoding="utf-8"))
        self.cfg = profiles.apply(base, profile)
        integrations = self.cfg.setdefault("integrations", {})
        integrations["charging_policy"] = {
            **(integrations.get("charging_policy") or {}),
            **({"enabled": True, **charging} if charging is not None else {"enabled": False})}
        if adjust is not None:
            adjust(self.cfg)
        self.profile, self.engine_id = profile, engine
        self.clock, self._steps = Clock(START_UNIX), 0
        self.mirror_every, self.mirror_phase = max(1, int(mirror_s * HZ)), int(mirror_phase)
        self._patches = [mock.patch("time.time", self.clock.time),
                         mock.patch("time.monotonic", self.clock.monotonic),
                         mock.patch.object(mapper, "_now_iso", lambda: mapper.iso_from_epoch(
                             self.clock.unix))]
        for patch in self._patches:
            patch.start()
        self.layout = build_layout(self.cfg)
        self.scene = contract.scene_from_config(self.cfg)
        self._device_model = devices
        self.devices = devices.from_config(self.cfg)
        self.fleet = DeviceFleetInterface([
            DeviceEndpoint(e.device_id, e.kind, "fake", {}, e.points)
            for e in build_device_endpoints(self.cfg)])
        self.motion, self.launches, self.token, self.engine = motion.MotionTracker(), 0, None, None
        self.ledger = activity.ActivityLedger(self.motion, now=self.clock.monotonic)
        self.writer = activity.ActivityWriter(self.ledger, self._tell, now=self.clock.monotonic,
                                              start=False) if consumption else None
        self._told: Dict[str, str] = {}
        self.outbox = runs.EventOutbox(now=self.clock.time)
        self.recorder = runs.RunRecorder(
            self.outbox, now=self.clock.time, describe=lambda: {
                "farm_id": "virtual_farm", "farm_name": "Virtual farm", "profile": profile,
                "backend": "devices", "source_kind": "simulation", "engine": engine,
                "session_id": self.session},
            closing=lambda: {"motion": self.motion.document().get("tractors") or {}})
        self.service = LiveTaskService(
            self.cfg, self, tick_period_s=10 ** 6, require_simulator=True,
            simulator_ready=lambda: self.token, recorder=self.recorder, activity=self.ledger)
        self.history = History(Path(folder) / "history.sqlite3")
        self.alarms = RuleEngine(self.history.store, rules, now=self.clock.time)
        self.broker, self._broker_since = _Broker(self._deliver), START_UNIX
        self.sync = ContextSync(self, self.broker, mirror_s)
        self.goals: Dict[str, Any] = {}
        #: Called after every step, with this farm: probes of the experiment.
        self.probes: List[Callable[["VirtualFarm"], None]] = []
        self._publish()

    def close(self) -> None:
        self.service.stop()
        self.history.close()
        for patch in self._patches:
            patch.stop()

    # -- the devices, as their servers show them (resolution of the wire) -----------
    def _publish(self) -> None:
        state, io = self.devices, self.fleet._ios
        tenth = lambda value: int(value * 10) / 10.0            # noqa: E731
        io["grid"].values = {
            "clock_min": int(state.clock_min), "grid_draw_kw": tenth(state.grid_draw_kw),
            "grid_cap_kw": tenth(state.grid_cap_kw), "pv_kw": tenth(state.pv_kw),
            "tariff_code": state.tariff_code, "price_eur_per_kwh": state.price_eur_per_kwh,
            "unmet_kw": tenth(state.unmet_kw), "storage_kw": tenth(state.storage_kw),
            "storage_soc_pct": tenth(state.storage_soc_pct),
            "grid_import_kwh": tenth(state.grid_import_kwh), "unmet_kwh": tenth(state.unmet_kwh),
            "pv_used_kwh": tenth(state.pv_used_kwh),
            "supply_flags": (int(state.off_grid) | int(state.enforce_limit) << 1
                             | int(state.storage_capacity_kwh > 0) << 2),
            "unmet_charging_kw": tenth(state.unmet_charging_kw),
            "pv_curtailed_kw": tenth(state.pv_curtailed_kw),
            "storage_capacity_kwh": tenth(state.storage_capacity_kwh)}
        for t in state.tractors:
            io[t.id].values.update(
                soc_pct=round(t.soc_pct, 2), energy_kwh=round(t.energy_kwh, 3),
                available=float(t.available), charging=float(t.charging),
                discharging=float(t.discharging), discharge_kw=t.v2l_kw if t.discharging else 0.0,
                pos_x=t.pos[0], pos_y=t.pos[1])
            if self.writer is not None:
                io[t.id].values.update(
                    sim_model=MODEL_VERSION, sim_exhausted=float(t.exhausted),
                    sim_seq=t.meter.seq, sim_elapsed_min=state.elapsed_min,
                    model_capacity_kwh=t.capacity_kwh,
                    **{f"model_{name}": value for name, value in state.model._asdict().items()},
                    **{f"sim_{name}": round(value, 4) for name, value in vars(t.use).items()})
        numbers = {t.id: n + 1 for n, t in enumerate(state.tractors)}
        for c in state.chargers:
            io[c.id].values.update(power_kw=tenth(c.power_kw), level=c.level,
                                   occupied=numbers.get(c.docked, 0))
        for load in state.loads:
            io[load.id].values.update(power_kw=tenth(load.power_kw), shed=float(load.shed))

    def _device_second(self) -> None:
        for t in self.devices.tractors:
            asked = self.fleet._ios[t.id].values
            if t.request_over:
                asked["charge_request"], t.request_over = 0.0, False
            t.charge_request = bool(asked.get("charge_request"))
            t.charge_target = charger_by_number(self.devices, asked.get("charge_target", 0))
            t.v2l_kw = max(0.0, float(asked.get("v2l_kw", 0.0)))
            t.meter.offer(self._told.get(t.id))
        for c in self.devices.chargers:
            c.level = int(self.fleet._ios[c.id].values.get("level", c.level))
        for load in self.devices.loads:
            load.shed = bool(self.fleet._ios[load.id].values.get("shed", load.shed))
        self.devices.tick(60.0)
        self._publish()

    def restart_devices(self) -> None:
        """The simulated devices start again, as "Run another farm day" does it."""
        self.devices = self._device_model.from_config(self.cfg)
        self._told.clear()
        for io in self.fleet._ios.values():
            io.values.clear()
        self._publish()

    def _tell(self, tractor: str, text: str) -> bool:
        """What a tractor did, on its way to its device."""
        if self.fleet._ios[tractor].offline:
            raise ConnectionError(f"{tractor} does not answer")
        self._told[tractor] = text
        return True

    # -- what the task service and the sync ask HARVEST for ----------------------------
    def snapshot(self) -> Any:
        """A fleet snapshot: an object for the scheduler, a document for the sync."""
        return self.fleet.snapshot()

    def submit(self, commands):
        return self.fleet.submit(commands)

    @property
    def session(self) -> Optional[str]:
        return f"launch:{self.launches}" if self.launches else None

    def _with_run(self, document: Dict[str, Any]) -> Dict[str, Any]:
        run = self.recorder.identity()
        if run and "grid" in document:
            run["farm_min"] = self.recorder.farm_minute(document["grid"]["clock_min"])
        return {**document, "run": run}

    def runs_live(self, after=None, limit=200):
        return {"run": self.recorder.current(), "last_closed": self.recorder.last_closed(),
                "motion": self.motion.document(self.session),
                "outbox": self.outbox.after(after, limit, None)}

    def tasks(self):
        return self._with_run(self.service.document())

    def telemetry(self):
        return {}

    def integrations_status(self):
        return {}

    # -- the engine ------------------------------------------------------------------------
    def start_engine(self) -> None:
        """A new simulator session: every tractor stands at its place."""
        self.launches += 1
        self.engine = adapters.create(self.engine_id)
        self.engine.start(self.layout, self.scene, contract.scene_fingerprint(self.scene))
        self.goals = {}

    def _command(self) -> None:
        derived = contract.goals_from_snapshot(
            self.scene, snapshot_to_dict(self.snapshot()), self.goals or None)
        self.engine.apply_command(contract.command_message(self.scene, derived, False))

    def _report(self) -> None:
        rows = {}
        for name, row in self.engine.entities().items():
            if row.get("kind") == "tractor":
                rows[name] = {**row, "distance_to_task_m": row.get("distance_to_target_m")}
        report = {"kind": self.engine_id, "seq": self._steps, "ts": self.clock.unix,
                  "tractors": rows}
        self.motion.update(report, self.session)
        self.service.report_physical(report)

    # -- the history ---------------------------------------------------------------------------
    def _deliver(self, entities: List[Dict[str, Any]]) -> None:
        # Through JSON, as on the wire: what does not survive it is not real.
        self.alarms.observe(self.history.take(json.loads(json.dumps(entities)),
                                              int(self.clock.unix * 1000)))

    def _judge(self) -> None:
        with self.history.store.transaction():
            self.alarms.evaluate({"updated_ms": int(self.clock.unix * 1000),
                                  "broker": {"reachable": self.broker.reachable,
                                             "since_ms": int(self._broker_since * 1000)}})

    # -- time ------------------------------------------------------------------------------------
    def step(self) -> None:
        self._steps += 1
        self.clock.unix = START_UNIX + self._steps / HZ
        due = lambda part: self._steps % EVERY[part] == 0       # noqa: E731
        if due("devices"):
            self._device_second()
        if due("tasks"):
            self.service.tick()
            if self.writer is not None:
                self.writer.round()
        if self.engine is not None:
            if due("goals"):
                self.goals = self.service.task_goals()
            if due("command"):
                self._command()
            self.engine.step(1.0 / HZ)
            if due("report"):
                self._report()
        if self._steps % self.mirror_every == self.mirror_phase:
            self.sync.harvest = _Documents(self)
            with contextlib.suppress(ContextBrokerError):       # the daemon tries again
                self.sync.sync_once()
        if due("rules"):
            self._judge()
        for probe in self.probes:
            probe(self)

    def run(self, seconds: float) -> None:
        for _ in range(int(round(seconds * HZ))):
            self.step()

    def until(self, what: Callable[[], Any], limit_s: float = 3000.0) -> Any:
        for _ in range(int(limit_s * HZ)):
            found = what()
            if found:
                return found
            self.step()
        raise AssertionError(f"not within {limit_s:.0f} s of farm time: {what}")

    # -- what a person does -----------------------------------------------------------------------
    def start_day(self, *, preparing_s: float = 0.0) -> Dict[str, Any]:
        """"Start simulation" or "Run another farm day".

        The engine is up before the simulated devices have been started again;
        for ``preparing_s`` it still reads what they said last.
        """
        self.service.begin_day()
        self.token = None
        self.start_engine()
        self.run(preparing_s)
        self.restart_devices()
        self.token = self.session
        return self.until(self.recorder.current, 60)

    def farm_min(self) -> Optional[float]:
        run = self.recorder.current()
        return run["farm_min"] if run else None

    def until_farm_min(self, minute: float) -> None:
        run = self.recorder.current()["run_id"]
        self.until(lambda: self.recorder.current()["run_id"] != run or self.farm_min() >= minute)

    def request_charge(self, tractor: str) -> None:
        self.submit([Command(CommandType.REQUEST_CHARGE, tractor)])

    def release_charge(self, tractor: str) -> None:
        self.submit([Command(CommandType.RELEASE_CHARGE, tractor)])

    # -- what may fail -------------------------------------------------------------------------------
    def broker_answers(self, yes: bool) -> None:
        self.broker.reachable, self._broker_since = yes, self.clock.unix

    def devices_answer(self, yes: bool) -> None:
        for io in self.fleet._ios.values():
            io.offline = not yes

    # -- what the history says afterwards ----------------------------------------------------------
    def alerts(self, rule: Optional[str] = None) -> List[Dict[str, Any]]:
        rows = [dict(r) for r in self.history.store.db.execute(
            "SELECT * FROM alerts WHERE (? IS NULL OR rule = ?) ORDER BY first_ms", (rule, rule))]
        for row in rows:
            row["evidence"] = json.loads(row["evidence"])
        return rows

    def events(self, run_id: str) -> List[Tuple[str, Optional[str], Optional[str], float]]:
        return [tuple(r) for r in self.history.store.db.execute(
            "SELECT kind, subject, tractor_id, farm FROM events WHERE run_id = ? "
            "ORDER BY ms, seq", (run_id,))]


class _Documents:
    """The HARVEST API's place, as the FIWARE sync reads it."""

    def __init__(self, farm: VirtualFarm):
        self._farm = farm

    def snapshot(self):
        return self._farm._with_run(snapshot_to_dict(self._farm.snapshot()))

    def __getattr__(self, name):
        return getattr(self._farm, name)


__all__ = ["Clock", "HZ", "START_UNIX", "VirtualFarm"]
