"""A made-up farm, for tests of the history and of the alert rules ONLY.

The values are invented here; everything after that is the real thing: they go
through the real NGSI-LD mapper into the real ingestor and database.  Nothing
in this file talks to a broker, a device or a running stack.
"""
from __future__ import annotations

import time
import uuid
from typing import Any, Dict, List, Optional

from harvest_control.interface import (ChargerLevel, ChargerState, FleetSnapshot, GridState,
                                       LoadState, TractorState)
from harvest_integrations.analytics.ingest import Ingestor, Result
from harvest_integrations.analytics.store import HistoryStore
from harvest_integrations.fiware import entities as mapper

#: 2026-06-01T06:00:00Z
START_MS = 1_780_293_600_000

#: What a run records whose batteries react to driving and work (FakeFarm(energy_model=...)).
#: T1 is mowing, everything else is work without the PTO.
ENERGY_MODEL = {"version": 1, "soc_step_pct": 0.01, "capacity_kwh": 40.0,
                "driving_kwh_per_km": 0.5, "idle_kwh_per_h": 0.3, "charging_efficiency": 0.95,
                "pto_kw": {"T1": 10.0}}


class FakeFarm:
    """Two tractors, two 6 kW chargers, one load; 60 times real time."""

    def __init__(self, start_ms: int = START_MS, farm_min: float = 480.0, period_s: float = 2.0,
                 run_id: Optional[str] = None, **config: Any):
        self.ms, self.farm, self.period_s = start_ms, farm_min, period_s
        self.rate = 1.0                                 # farm minutes per second
        self.started_ms, self.farm_start = start_ms, farm_min
        self.run_id = run_id or str(uuid.uuid4())
        self.session_id = "launch:test"                 # the simulator session of the day
        self.state, self.closed = "active", {}
        self.stream, self.seq = uuid.uuid4().hex, 0
        self.config = {"tractors": ["tractor_1", "tractor_2"], "tasks_total": 2,
                       "chargers": {"charger_1": 6.0, "charger_2": 6.0}, "grid_cap_kw": 10.5,
                       "off_grid": False, "pv_peak_kw": 0.0, "farm_minutes_per_s": 1.0,
                       "battery_capacity_kwh": 40.0, "task_set": "abc", **config}
        self.profile, self.engine, self.farm_id = "pilot6_grid", "lightweight", "test_farm"
        self.source_kind = "simulation"
        self.draw_kw, self.cap_kw, self.pv_kw, self.price = 4.0, 10.5, 0.0, 0.20
        self.import_kwh, self.off_grid = 0.0, False
        self.unmet_kw = self.unmet_charging_kw = 0.0
        self.storage_soc: Optional[float] = None        # a stationary battery, if there is one
        self.load_kw = 4.0
        self.tractors = {t: {"soc": 50.0, "charging": False, "task": None}
                         for t in self.config["tractors"]}
        self.chargers = {c: {"level": ChargerLevel.FULL, "kw": 0.0, "by": None}
                         for c in self.config["chargers"]}
        self.motion = {t: {"distance_m": 0.0, "moving_s": 0.0, "speed_mps": 0.0,
                           "activity": "idle", "physical_state": "parked", "task_id": None,
                           "at_task": False, "blocked": False, "x": 0.0, "y": 0.0, "seq": 0,
                           "distance_to_task_m": 50.0} for t in self.tractors}
        #: Devices that do not answer: device -> the last moment they did.
        self.silent: Dict[str, int] = {}

    # -- what the producer would send ------------------------------------------------
    @property
    def run(self) -> Dict[str, Any]:
        return {"run_id": self.run_id, "state": self.state, "farm_min": self.farm,
                "farm_id": self.farm_id, "farm_name": "Test farm", "profile": self.profile,
                "engine": self.engine, "backend": "devices", "source_kind": self.source_kind,
                "time_base": "farm", "session_id": self.session_id, "day": "2026-06-01",
                "day_serial": 1, "segment": 0, "reason": "launch",
                "started_unix": self.started_ms / 1000.0, "farm_start_min": self.farm_start,
                "config": self.config, "config_hash": "cfg", **self.closed}

    def snapshot(self) -> FleetSnapshot:
        seen = {name: {"ts": self.silent.get(name, self.ms) / 1000.0,
                       "reachable": name not in self.silent}
                for name in ("grid", *self.tractors, *self.chargers, "house")}
        capacity = self.config["battery_capacity_kwh"]
        storage = {} if self.storage_soc is None else {
            "storage_installed": True, "storage_soc_pct": self.storage_soc, "storage_kw": 0.0,
            "storage_capacity_kwh": self.config["storage_kwh"]}
        return FleetSnapshot(
            grid=GridState(
                clock_min=int(self.farm), grid_draw_kw=self.draw_kw, grid_cap_kw=self.cap_kw,
                pv_kw=self.pv_kw, tariff="flat", price_eur_per_kwh=self.price,
                energy={"grid_import_kwh": self.import_kwh, "off_grid": self.off_grid,
                        "unmet_kw": self.unmet_kw,
                        "unmet_charging_kw": self.unmet_charging_kw, **storage}),
            tractors=[TractorState(
                id=t, soc_pct=row["soc"], energy_kwh=row["soc"] / 100.0 * capacity,
                available=True, charging=row["charging"], current_task=row["task"])
                for t, row in self.tractors.items()],
            chargers=[ChargerState(id=c, level=row["level"], power_kw=row["kw"],
                                   occupied_by=row["by"])
                      for c, row in self.chargers.items()],
            loads=[LoadState(id="house", name="House", power_kw=self.load_kw, shed=False)],
            observed=seen)

    def entities(self) -> List[Dict[str, Any]]:
        """One cycle of the mirror, as NGSI-LD entities."""
        stamp = mapper.iso_from_epoch(self.ms / 1000.0)
        motion = {"engine": self.engine,
                  "tractors": {t: {**row, "ts": self.silent.get("engine", self.ms) / 1000.0}
                               for t, row in self.motion.items()}}
        assigned = {t: row["task"] for t, row in self.tractors.items() if row["task"]}
        return [mapper.run_entity(self.run, self.period_s, stamp),
                *mapper.snapshot_to_entities(self.snapshot(), stamp, self.run, assigned),
                *mapper.motion_entities(motion, self.run, stamp),
                mapper.task_board_entity({"counts": {"completed": 0}, "execution": "physical"},
                                         stamp, self.run)]

    def event(self, kind: str, subject: Optional[str] = None, tractor: Optional[str] = None,
              **data: Any) -> Dict[str, Any]:
        self.seq += 1
        return mapper.event_entity({
            "event_id": f"{self.stream}-{self.seq}", "stream_id": self.stream, "seq": self.seq,
            "kind": kind, "run_id": self.run_id, "ts": self.ms / 1000.0, "farm_min": self.farm,
            "subject": subject, "tractor_id": tractor, "data": data})

    def delivered(self, seq: Optional[int] = None) -> Dict[str, Any]:
        """The producer's mark: events up to ``seq`` have been handed over."""
        last = self.seq if seq is None else seq
        return mapper.event_stream_entity(
            {"stream_id": self.stream, "last_seq": self.seq, "durable": True},
            {"event_id": f"{self.stream}-{last}", "stream_id": self.stream, "seq": last},
            mapper.iso_from_epoch(self.ms / 1000.0))

    # -- time ---------------------------------------------------------------------------
    def tick(self, seconds: Optional[float] = None) -> "FakeFarm":
        """Time passes; meters and batteries follow the present powers."""
        seconds = self.period_s if seconds is None else seconds
        minutes = seconds * self.rate
        self.ms += int(round(seconds * 1000))
        self.farm += minutes
        self.import_kwh += max(0.0, self.draw_kw) * minutes / 60.0
        for row in self.chargers.values():
            tractor = self.tractors.get(row["by"] or "")
            if tractor and tractor["charging"] and not tractor.get("fixed"):
                tractor["soc"] += 95.0 * row["kw"] * minutes / 60.0 \
                    / self.config["battery_capacity_kwh"]
        model = self.config.get("energy_model")
        for name, row in self.motion.items() if model else ():
            driven, pto = row["speed_mps"] * seconds, model["pto_kw"].get(row["task_id"], 0.0) \
                if row["activity"] == "working" else 0.0
            used = driven / 1000.0 * model["driving_kwh_per_km"] + minutes / 60.0 * (
                pto or (0.0 if driven else model["idle_kwh_per_h"]))
            if not self.tractors[name].get("fixed"):
                self.tractors[name]["soc"] = max(0.0, self.tractors[name]["soc"] - 100.0 * used
                                                 / self.config["battery_capacity_kwh"])
        for row in self.motion.values():
            row["seq"] += 1
            row["distance_m"] += row["speed_mps"] * seconds
            row["moving_s"] += seconds if row["speed_mps"] else 0.0
        return self

    # -- what happens on it ----------------------------------------------------------------
    def plug_in(self, tractor: str, charger: str, kw: float) -> None:
        self.tractors[tractor]["charging"] = True
        self.chargers[charger].update(by=tractor, kw=kw)
        self.motion[tractor].update(activity="charging", speed_mps=0.0,
                                    physical_state="charging" if kw > 0 else "docked")

    def unplug(self, tractor: str) -> None:
        self.tractors[tractor]["charging"] = False
        for row in self.chargers.values():
            if row["by"] == tractor:
                row.update(by=None, kw=0.0)
        self.motion[tractor].update(activity="idle", physical_state="parked")

    def drive(self, tractor: str, task: str, speed: float = 3.0) -> None:
        self.tractors[tractor]["task"] = task
        self.motion[tractor].update(activity="travelling", physical_state="moving", task_id=task,
                                    at_task=False, speed_mps=speed)

    def work(self, tractor: str, task: str) -> None:
        self.tractors[tractor]["task"] = task
        self.motion[tractor].update(activity="working", physical_state="parked", task_id=task,
                                    at_task=True, speed_mps=0.0)

    def close(self, reason: str = "session_stopped") -> Dict[str, Any]:
        self.state = "closed"
        self.closed = {"ended_unix": self.ms / 1000.0, "closed_reason": reason,
                       "outcome": "partial"}
        return self.event("run.closed", None, None, reason=reason, outcome="partial")


class History:
    """A store with its ingestor, fed one batch at a time."""

    def __init__(self, path: Any):
        self.store = HistoryStore(path)
        self.ingestor = Ingestor(self.store)

    def take(self, entities: List[Dict[str, Any]], received_ms: Optional[int] = None,
             reconciled: bool = False) -> Result:
        received = received_ms if received_ms is not None else int(time.time() * 1000)
        with self.store.transaction():
            result = self.ingestor.apply(entities, received, reconciled)
            self.ingestor.flush()
        return result

    def play(self, farm: FakeFarm, cycles: int) -> None:
        for _ in range(cycles):
            self.take(farm.entities(), farm.ms + 50)
            farm.tick()

    def rows(self, metric: str, asset: str, run_id: Optional[str] = None) -> List[Any]:
        return [tuple(r) for r in self.store.db.execute(
            "SELECT ms, farm, value, quality FROM samples JOIN series USING (series_id) "
            "JOIN runs USING (run_pk) WHERE metric = ? AND asset_id = ? "
            "AND (? IS NULL OR run_id = ?) ORDER BY ms", (metric, asset, run_id, run_id))]

    def close(self) -> None:
        self.store.close()


__all__ = ["ENERGY_MODEL", "FakeFarm", "History", "START_MS"]
