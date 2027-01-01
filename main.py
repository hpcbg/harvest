from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta, time
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any
import math
import copy

import yaml
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from matplotlib.gridspec import GridSpec

from task_generator import generate_tasks
try:
    from predictor import build_predictors, ForecastBundle
    _PREDICTOR_AVAILABLE = True
except ImportError:
    _PREDICTOR_AVAILABLE = False

try:
    from marl import build_marl_engine
    _MARL_AVAILABLE = True
except ImportError:
    _MARL_AVAILABLE = False

try:
    from farmview import render_farm, render_marl_log
    _FARMVIEW_AVAILABLE = True
except ImportError:
    _FARMVIEW_AVAILABLE = False


# ============================================================
# Utilities
# ============================================================

def parse_dt(value: str) -> datetime:
    return datetime.fromisoformat(value)


def parse_hhmm(value: str) -> time:
    hh, mm = map(int, value.split(":"))
    return time(hour=hh, minute=mm)


def euclidean_distance_m(a: Tuple[float, float], b: Tuple[float, float]) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def fmt(v: Any, decimals: int = 2) -> str:
    if isinstance(v, float):
        return f"{v:.{decimals}f}"
    return str(v)


# ============================================================
# Data models
# ============================================================

# Task lifecycle phases:
# PENDING   – not yet assigned / window not open yet
# TRANSIT   – tractor driving to location (interruptible by higher-priority task)
# EXECUTING – PTO engaged / active work (not interruptible)
# DONE      – completed successfully
# DELAYED   – original window expired but task re-queued for later execution
# INTERRUPTED – was in TRANSIT, preempted; will be re-scheduled

@dataclass
class Task:
    task_id: str
    name: str
    location: Tuple[float, float]
    earliest_start: datetime
    latest_finish: datetime
    duration_minutes: int
    distance_km: float
    priority: str
    can_wait: bool
    uses_pto: bool
    pto_power_kw: float
    # ── Runtime state ──
    assigned_tractor_id: Optional[str] = None
    started_at: Optional[datetime] = None       # transit start time
    work_start: Optional[datetime] = None        # actual work start (post-transit)
    finished_at: Optional[datetime] = None
    phase: str = "PENDING"                       # PENDING|TRANSIT|EXECUTING|DONE|DELAYED|INTERRUPTED
    progress_pct: float = 0.0                    # 0-100 work progress
    transit_progress_pct: float = 0.0            # 0-100 transit progress
    is_active: bool = False
    is_done: bool = False
    is_delayed: bool = False
    delay_reason: str = ""
    interruption_count: int = 0
    relaxed_finish: Optional[datetime] = None    # extended deadline for delayed tasks
    # ── ROI / diesel-comparison metering ──
    work_speed_kmh: float = 4.0                   # working (in-field) speed for work-distance derivation
    work_distance_km: float = 0.0                # derived: duration_hours × work_speed_kmh
    distance_source: str = "provided"            # provided | calculated | derived | unavailable

    def duration_hours(self) -> float:
        return self.duration_minutes / 60.0

    def effective_deadline(self) -> datetime:
        return self.relaxed_finish if self.relaxed_finish is not None else self.latest_finish

    def transit_hours(self, speed_kmh: float) -> float:
        return self.distance_km / max(speed_kmh, 0.1)

    @property
    def status_label(self) -> str:
        if self.phase == "DONE":         return f"Done  ({self.finished_at.strftime('%H:%M') if self.finished_at else '?'})"
        if self.phase == "EXECUTING":    return f"Executing  {self.progress_pct:.0f}%"
        if self.phase == "TRANSIT":      return f"Transit  {self.transit_progress_pct:.0f}%"
        if self.phase == "INTERRUPTED":  return f"Interrupted x{self.interruption_count}"
        if self.phase == "DELAYED":      return f"Delayed  ({self.delay_reason})"
        return "Pending"


@dataclass
class Charger:
    charger_id: str
    location: Tuple[float, float]
    max_power_kw: float


@dataclass
class EnergyConsumer:
    consumer_id: str
    power_kw: float
    priority: str          # critical | high | normal | low
    start: Optional[time] = None
    end: Optional[time] = None
    always_on: bool = False

    def is_active(self, now: datetime, shed_low: bool = False) -> bool:
        """Return True if consumer is drawing power at this moment.

        When shed_low=True, 'low' and 'normal' priority non-critical loads
        are suppressed to reduce grid demand.
        """
        if shed_low and self.priority in ("low", "normal") and not self.always_on:
            return False

        if self.always_on:
            return True
        if self.start is None or self.end is None:
            return False
        current = now.time()
        # Handle midnight-crossing windows (e.g. 22:00 – 06:00)
        if self.start <= self.end:
            return self.start <= current < self.end
        return current >= self.start or current < self.end


@dataclass
class TractorModel:
    name: str
    battery_capacity_kwh: float
    swappable_capacity_kwh: float
    module_capacity_kwh: float
    modules_total: int
    modules_swappable: int
    max_charge_power_kw: float
    full_charge_time_h: float
    nominal_power_kw: float
    max_power_kw: float
    pto_power_kw: float
    max_speed_kmh: float
    eco_speed_kmh: float
    charging_efficiency: float
    driving_kwh_per_km: float
    idle_kwh_per_h: float
    #: The mean draw of PTO work as a share of a task's pto_power_kw.  1.0 unless
    #: a calibration is switched on (tractors.model.calibration); it is already
    #: in every task built from the configuration, and kept for tasks made later.
    pto_load_factor: float = 1.0


@dataclass
class TractorPVConfig:
    panel_peak_w: float      # Wp per tractor
    field_derating: float    # fraction of peak when working
    parked_derating: float   # fraction of peak when parked / charging


@dataclass
class Tractor:
    tractor_id: str
    soc_percent: float
    location: Tuple[float, float]
    enabled: bool
    has_pv_roof: bool = False
    current_task_id: Optional[str] = None
    is_charging: bool = False
    assigned_charger_id: Optional[str] = None
    requested_charge_power_kw: float = 0.0
    actual_charge_power_kw: float = 0.0
    battery_swaps_count: int = 0
    # accumulated downtime (hours spent idle waiting for charge or tasks)
    idle_hours: float = 0.0
    # Vehicle-to-Load (V2L) state
    is_discharging: bool = False
    discharge_power_kw: float = 0.0

    def battery_kwh(self, model: TractorModel) -> float:
        return (self.soc_percent / 100.0) * model.battery_capacity_kwh

    def set_battery_kwh(self, model: TractorModel, value_kwh: float) -> None:
        self.soc_percent = clamp(100.0 * value_kwh / model.battery_capacity_kwh, 0.0, 100.0)

    def pv_output_kw(self, pv_cfg: TractorPVConfig, pv_shape: float) -> float:
        """Instantaneous roof PV output in kW, given normalised solar irradiance 0-1."""
        if not self.has_pv_roof:
            return 0.0
        peak_kw = pv_cfg.panel_peak_w / 1000.0
        derating = pv_cfg.parked_derating if self.current_task_id is None else pv_cfg.field_derating
        return peak_kw * pv_shape * derating


@dataclass
class ScenarioDef:
    name: str
    charging_strategy: str   # naive | night_only | smart | smart_with_swap | marl
    tractor_pv_enabled: bool
    load_shedding: bool
    use_marl: bool = False


@dataclass
class SimulationConfig:
    start_time: datetime
    end_time: datetime
    step_minutes: int
    grid_max_power_kw: float
    tractors_model: TractorModel
    tractors: List[Tractor]
    chargers: List[Charger]
    tasks: List[Task]
    consumers: List[EnergyConsumer]
    pv_profile: Dict[int, float]          # normalised 0-1 hourly shape
    farm_fixed_peak_kw: float             # farm array installed capacity
    tractor_pv_cfg: TractorPVConfig
    objective_weights: Dict[str, float]
    scenario_def: ScenarioDef
    # V2L (Vehicle-to-Load) settings
    v2l_enabled: bool = False
    v2l_min_soc_pct: float = 35.0
    v2l_max_discharge_kw: float = 6.6
    v2l_trigger_overload_kw: float = 0.5
    #: What a configured calibration of the consumption model came to
    #: (harvest_integrations/energy_calibration.py); None when none is configured.
    energy_calibration: Optional[Dict[str, Any]] = None


@dataclass
class SimEvent:
    """A dynamic plan-change event fired during the simulation."""
    timestamp: datetime
    event_type: str   # task_inject | tractor_offline | grid_reduce | grid_restore
    label: str
    detail: dict      # event-specific payload (task_id, tractor_id, new_max_kw, …)


@dataclass
class StepMetrics:
    timestamp: datetime
    scenario: str
    # Power flows
    farm_fixed_pv_kw: float
    tractor_pv_kw: float
    total_pv_kw: float
    farm_load_kw: float           # non-tractor consumers
    tractor_charge_kw: float
    total_demand_kw: float        # farm_load + tractor_charge
    grid_kw: float                # max(0, demand - total_pv - v2l)
    v2l_discharge_kw: float       # power supplied by tractor batteries to loads
    # Energy / cost accumulators (per step)
    grid_energy_kwh: float
    pv_energy_used_kwh: float
    cost_eur: float
    # Task state
    completed_tasks: int
    missed_tasks: int
    # Fleet state
    average_soc_percent: float
    tractors_charging: int
    tractors_working: int
    tractors_idle: int
    tractors_discharging: int
    # ── ROI asset-level metering (optional; default 0 for backward-compat) ──
    grid_farm_kwh: float = 0.0          # grid energy serving farm loads
    grid_tractor_kwh: float = 0.0       # grid energy serving tractor charging
    charge_cost_eur: float = 0.0        # tariff-specific cost of grid tractor charging
    charging_loss_kwh: float = 0.0      # charger conversion losses this step
    farm_pv_used_kwh: float = 0.0       # PV consumed by farm loads
    tractor_pv_used_kwh: float = 0.0    # PV consumed by tractor charging
    critical_load_kw: float = 0.0       # active critical-priority farm load (for reliability)
    energy_price_eur_per_kwh: float = 0.0


# ============================================================
# Tariff
# ============================================================

class TariffModel:
    def __init__(self, config_dict: Dict[str, Any]) -> None:
        self.energy_periods = config_dict["tariffs"]["energy_periods"]

    @staticmethod
    def _time_in_interval(t: time, start_str: str, end_str: str) -> bool:
        start = parse_hhmm(start_str)
        end = parse_hhmm(end_str)
        if start <= end:
            return start <= t < end
        return t >= start or t < end

    def get_energy_price(self, now: datetime) -> float:
        if now.weekday() >= 5:
            valle = self.energy_periods.get("valle", {})
            if valle.get("weekend_all_day_valle", False):
                return float(valle["price_eur_per_kwh"])

        for _, period_cfg in self.energy_periods.items():
            for interval in period_cfg.get("intervals", []):
                if self._time_in_interval(now.time(), interval["start"], interval["end"]):
                    return float(period_cfg["price_eur_per_kwh"])

        return float(self.energy_periods["llano"]["price_eur_per_kwh"])


# ============================================================
# PV model
# ============================================================

class PVModel:
    """
    Handles both the fixed farm array and per-tractor roof panels.

    Accepts an optional BasePVPredictor backend.  When a predictor is
    supplied (e.g. NNPVPredictor, OpenMeteoPVPredictor) it replaces the
    static hourly profile for shape_at().  When None the original static
    profile dict is used — full backward compatibility.
    """

    def __init__(
        self,
        normalised_profile: Dict[int, float],
        farm_fixed_peak_kw: float,
        predictor=None,   # Optional[BasePVPredictor]
    ) -> None:
        self.profile = normalised_profile
        self.farm_fixed_peak_kw = farm_fixed_peak_kw
        self._predictor = predictor   # None → use static profile

    def shape_at(self, now: datetime) -> float:
        """Normalised irradiance 0-1 for this hour."""
        if self._predictor is not None:
            return float(self._predictor.predict_shape(now))
        return float(self.profile.get(now.hour, 0.0))

    def farm_fixed_kw(self, now: datetime) -> float:
        if self._predictor is not None:
            return float(self._predictor.predict_farm_kw(now))
        return self.farm_fixed_peak_kw * self.shape_at(now)

    def tractor_fleet_kw(
        self,
        tractors: List[Tractor],
        pv_cfg: TractorPVConfig,
        now: datetime,
        enabled: bool,
    ) -> float:
        if not enabled:
            return 0.0
        shape = self.shape_at(now)
        return sum(tr.pv_output_kw(pv_cfg, shape) for tr in tractors if tr.enabled)


# ============================================================
# Configuration builder
# ============================================================

def _energy_calibration(model_cfg: Dict[str, Any]):
    """The calibration of the consumption model, when the configuration holds
    one (``tractors.model.calibration``); None when it holds none, and then
    nothing below changes a number.  Whether a block counts is decided in ONE
    place, harvest_integrations/energy_calibration.py, which the simulated
    devices and the comparison with the measured mission read as well."""
    if model_cfg.get("calibration") is None:
        return None
    from harvest_integrations.energy_calibration import Calibration
    calibration = Calibration.from_model(model_cfg)
    if calibration.changes or calibration.state == "refused":
        print(f"  [config] {calibration.label()}")
    return calibration


def build_simulation_config(raw: Dict[str, Any],
                            scenario_def: ScenarioDef) -> SimulationConfig:
    """Build the typed :class:`SimulationConfig` from a merged config dict.

    Module-level ON PURPOSE.  This is where the farm's tasks are CREATED --
    generated (task_generator) or taken from ``config.yaml`` -- along with the
    tractor model, the fleet, the chargers and the energy consumers, and it is
    therefore the single authoritative description of what work the farm has to
    do.  The live task service
    (:mod:`harvest_integrations.tasks`, which drives the Isaac Sim
    demonstrator) calls this directly rather than re-deriving tasks, so there is
    exactly one task-creation path in HARVEST and the simulated day and the live
    demonstrator cannot disagree about what a task is.

    It builds no simulator, no predictors and no MARL engine, so it is cheap
    enough to call from a request handler.
    """
    cfg = raw
    mc = cfg["tractors"]["model"]
    calibration = _energy_calibration(mc)

    def calibrated(kind: str, nominal: float) -> float:
        return nominal if calibration is None else getattr(calibration, kind)(nominal)

    model = TractorModel(
        name=mc["name"],
        battery_capacity_kwh=float(mc["battery_capacity_kwh"]),
        swappable_capacity_kwh=float(mc["swappable_capacity_kwh"]),
        module_capacity_kwh=float(mc["module_capacity_kwh"]),
        modules_total=int(mc["modules_total"]),
        modules_swappable=int(mc["modules_swappable"]),
        max_charge_power_kw=float(mc["max_charge_power_kw"]),
        full_charge_time_h=float(mc["full_charge_time_h"]),
        nominal_power_kw=float(mc["nominal_power_kw"]),
        max_power_kw=float(mc["max_power_kw"]),
        pto_power_kw=float(mc["pto_power_kw"]),
        max_speed_kmh=float(mc["max_speed_kmh"]),
        eco_speed_kmh=float(mc["eco_speed_kmh"]),
        charging_efficiency=float(mc["charging_efficiency"]),
        driving_kwh_per_km=calibrated("driving", float(mc["driving_kwh_per_km"])),
        idle_kwh_per_h=calibrated("idle", float(mc["idle_kwh_per_h"])),
        pto_load_factor=calibrated("pto_kw", 1.0),
    )

    tpv_raw = cfg.get("tractor_pv", {})
    tractor_pv_cfg = TractorPVConfig(
        panel_peak_w=float(tpv_raw.get("panel_peak_w", 650)),
        field_derating=float(tpv_raw.get("field_derating", 0.70)),
        parked_derating=float(tpv_raw.get("parked_derating", 0.95)),
    )

    tractors = [
        Tractor(
            tractor_id=tr["id"],
            soc_percent=float(tr["initial_soc_percent"]),
            location=(float(tr["initial_location"]["x"]), float(tr["initial_location"]["y"])),
            enabled=bool(tr["enabled"]),
            has_pv_roof=bool(tr.get("has_pv_roof", False)),
        )
        for tr in cfg["tractors"]["fleet"]
    ]

    chargers = [
        Charger(
            charger_id=ch["id"],
            location=(float(ch["location"]["x"]), float(ch["location"]["y"])),
            max_power_kw=float(ch["max_power_kw"]),
        )
        for ch in cfg["charging"]["stations"]
    ]

    tg = cfg.get("task_generation", {})
    default_work_speed = float(tg.get("work_speed_kmh", 4.0))
    if tg.get("mode", "static") == "generated":
        task_items = generate_tasks(
            start_date=cfg["simulation"]["start_time"],
            num_tasks=int(tg.get("num_tasks", 12)),
            seed=int(tg.get("seed", 42)),
            map_width_m=float(cfg["farm"]["map"]["width_m"]),
            map_height_m=float(cfg["farm"]["map"]["height_m"]),
        )
    else:
        task_items = cfg.get("tasks", [])

    tasks = []
    for t in task_items:
        duration_minutes = int(t["duration_minutes"])
        # Work (in-field) distance is derived from execution time × working speed —
        # the simulator has no explicit work-distance field for generated tasks.
        work_speed = float(t.get("work_speed_kmh", default_work_speed))
        work_distance = round(duration_minutes / 60.0 * work_speed, 3)
        tasks.append(Task(
            task_id=t.get("id", t.get("task_id")),
            name=t["name"],
            location=(float(t["location"]["x"]), float(t["location"]["y"])),
            earliest_start=parse_dt(t["earliest_start"]),
            latest_finish=parse_dt(t["latest_finish"]),
            duration_minutes=duration_minutes,
            distance_km=float(t["distance_km"]),
            priority=str(t["priority"]),
            can_wait=bool(t["can_wait"]),
            uses_pto=bool(t["uses_pto"]),
            pto_power_kw=calibrated("pto_kw", float(t["pto_power_kw"])),
            work_speed_kmh=work_speed,
            work_distance_km=work_distance,
            # transit distance is provided by the generator; work distance is derived
            distance_source="provided",
        ))

    consumers: List[EnergyConsumer] = []
    for c in cfg.get("energy_consumers", []):
        schedule = c.get("schedule")
        consumers.append(EnergyConsumer(
            consumer_id=c["id"],
            power_kw=float(c["power_kw"]),
            priority=str(c["priority"]),
            start=parse_hhmm(schedule["start"]) if schedule else None,
            end=parse_hhmm(schedule["end"]) if schedule else None,
            always_on=bool(c.get("always_on", False)),
        ))

    v2l_cfg = cfg.get("v2l", {})
    return SimulationConfig(
        start_time=parse_dt(cfg["simulation"]["start_time"]),
        end_time=parse_dt(cfg["simulation"]["end_time"]),
        step_minutes=int(cfg["simulation"]["time_step_minutes"]),
        grid_max_power_kw=float(cfg["grid"]["max_power_kw"]),
        tractors_model=model,
        tractors=tractors,
        chargers=chargers,
        tasks=tasks,
        consumers=consumers,
        pv_profile={int(k): float(v) for k, v in cfg["pv"]["profile"].items()},
        farm_fixed_peak_kw=float(cfg["pv"]["farm_fixed_peak_kw"]),
        tractor_pv_cfg=tractor_pv_cfg,
        objective_weights=cfg["scheduler"]["objective_weights"],
        scenario_def=scenario_def,
        v2l_enabled=bool(v2l_cfg.get("enabled", False)),
        v2l_min_soc_pct=float(v2l_cfg.get("min_soc_pct", 35.0)),
        v2l_max_discharge_kw=float(v2l_cfg.get("max_discharge_kw", 6.6)),
        v2l_trigger_overload_kw=float(v2l_cfg.get("trigger_overload_kw", 0.5)),
        energy_calibration=None if calibration is None else calibration.document(),
    )


# ============================================================
# Scheduler
# ============================================================

class Scheduler:
    def __init__(self, config: SimulationConfig) -> None:
        self.cfg = config

    def assign_tasks(self, now: datetime) -> None:
        """
        Assign pending/delayed/interrupted tasks to free or interruptible tractors.

        A task in TRANSIT can be preempted: its tractor is released back to the
        pool and the task goes to INTERRUPTED state (re-queued).  A task with an
        expired window is marked DELAYED and given a relaxed deadline so it can
        still be completed later.
        """
        from datetime import timedelta as _td

        # --- Mark expired windows as DELAYED (re-queue with relaxed deadline) ---
        for t in self.cfg.tasks:
            if (not t.is_done
                    and t.phase not in ("EXECUTING", "DONE", "DELAYED", "INTERRUPTED")
                    and t.assigned_tractor_id is None
                    and now > t.latest_finish):
                t.phase = "DELAYED"
                t.is_delayed = True
                # Give 6 h from now, but cap at end of simulation day (23:59)
                t.relaxed_finish = now + _td(hours=6)
                t.delay_reason = f"window closed at {t.latest_finish.strftime('%H:%M')}"

        # --- Collect candidates ---
        pending = [
            t for t in self.cfg.tasks
            if not t.is_done
            and t.assigned_tractor_id is None
            and t.phase in ("PENDING", "DELAYED", "INTERRUPTED")
            and now >= t.earliest_start
            and now <= t.effective_deadline()
        ]
        if not pending:
            return

        priority_order = {"urgent": 0, "normal": 1, "flexible": 2}
        # Delayed tasks sort after on-time tasks of same priority
        # Sort by priority then by soonest effective deadline.
        # Delayed tasks are NOT penalised — they compete equally so they
        # don't starve behind a growing queue of freshly-opened tasks.
        pending.sort(key=lambda x: (
            priority_order.get(x.priority, 99),
            x.effective_deadline()
        ))

        # Free tractors (idle, not charging, no task)
        free = [
            tr for tr in self.cfg.tractors
            if tr.enabled and tr.current_task_id is None and not tr.is_charging
        ]

        # Tractors in TRANSIT that can be preempted for a higher-priority task
        transit_tasks = {t.task_id: t for t in self.cfg.tasks if t.phase == "TRANSIT"}
        preemptible = []
        for tr in self.cfg.tractors:
            if tr.enabled and tr.current_task_id in transit_tasks:
                preemptible.append(tr)

        # Charging tractors with enough SOC (last resort)
        interruptible = [
            tr for tr in self.cfg.tractors
            if tr.enabled and tr.current_task_id is None and tr.is_charging
            and tr.soc_percent >= 40.0
        ]

        for task in pending:
            best, best_score = None, float("inf")

            # Pool priority: free > preemptible (only for urgent) > charging
            candidate_pools = [free]
            if task.priority == "urgent":
                # Only preempt transit if the displaced task has plenty of time
                # (its window > 2h remaining) to avoid cascading interruptions
                safe_preemptible = [
                    tr for tr in preemptible
                    if tr.current_task_id and any(
                        t.task_id == tr.current_task_id
                        and (t.effective_deadline() - now).total_seconds() > 7200
                        for t in self.cfg.tasks
                    )
                ]
                candidate_pools.append(safe_preemptible)
            candidate_pools.append(interruptible)

            for pool in candidate_pools:
                for tr in pool:
                    required_kwh = self._task_energy(task)
                    if tr.battery_kwh(self.cfg.tractors_model) < required_kwh + 3.0:
                        continue
                    dist_m = euclidean_distance_m(tr.location, task.location)
                    # Convert to transit minutes for human-readable scoring
                    # 1 map-metre ≈ 1 real metre; eco_speed=10km/h=167m/min
                    transit_min = dist_m / (self.cfg.tractors_model.eco_speed_kmh * 1000 / 60)
                    soc_penalty = max(0.0, (50.0 - tr.soc_percent)) * 0.5  # in minutes equivalent
                    # Urgency bonus: prefer assigning soon-expiring tasks to closest tractor
                    time_left_min = (task.effective_deadline() - now).total_seconds() / 60.0
                    urgency_bonus = 10.0 if time_left_min < 60 else 0.0
                    score = transit_min + soc_penalty - urgency_bonus
                    if score < best_score:
                        best_score, best = score, tr
                if best:
                    break   # found one in this pool, stop trying lower-priority pools

            if best:
                # If preempting a transit task, send it back to interrupted
                if best.current_task_id and best.current_task_id in transit_tasks:
                    old_task = transit_tasks[best.current_task_id]
                    old_task.phase = "INTERRUPTED"
                    old_task.assigned_tractor_id = None
                    old_task.started_at = None
                    old_task.transit_progress_pct = 0.0
                    old_task.interruption_count += 1
                    # Give at least 6 h from now, or push to end of working day
                    new_relaxed = now + _td(hours=6)
                    # Don't shorten an already-generous relaxed window
                    if old_task.relaxed_finish is None or new_relaxed > old_task.relaxed_finish:
                        old_task.relaxed_finish = new_relaxed
                    old_task.delay_reason = f"preempted by {task.task_id} at {now.strftime('%H:%M')}"
                    best.current_task_id = None

                # Interrupt charging or V2L if needed
                if best.is_charging:
                    best.is_charging = False
                    best.assigned_charger_id = None
                    best.requested_charge_power_kw = 0.0
                    best.actual_charge_power_kw = 0.0
                if best.is_discharging:
                    best.is_discharging = False
                    best.discharge_power_kw = 0.0

                task.assigned_tractor_id = best.tractor_id
                task.phase = "TRANSIT"
                best.current_task_id = task.task_id

                for pool in (free, preemptible, interruptible):
                    if best in pool:
                        pool.remove(best)
                        break

    def _task_energy(self, task: Task) -> float:
        model = self.cfg.tractors_model
        return (task.distance_km * model.driving_kwh_per_km
                + (task.duration_hours() * task.pto_power_kw if task.uses_pto else 0.0))

    def maybe_swap_battery(self, now: datetime) -> None:
        strategy = self.cfg.scenario_def.charging_strategy
        if strategy not in {"smart", "smart_with_swap"}:
            return
        urgent_pending = [
            t for t in self.cfg.tasks
            if not t.is_done and t.assigned_tractor_id is None
            and t.priority == "urgent" and now <= t.latest_finish
        ]
        if not urgent_pending:
            return
        if strategy == "smart_with_swap":
            for tr in self.cfg.tractors:
                if tr.current_task_id is None and tr.soc_percent < 20.0:
                    tr.soc_percent = min(80.0, tr.soc_percent + 50.0)
                    tr.battery_swaps_count += 1
                    break

    def allocate_charging(self, now: datetime, net_available_kw: float) -> None:
        """Assign chargers to idle tractors based on active strategy."""
        for tr in self.cfg.tractors:
            tr.is_charging = False
            tr.assigned_charger_id = None
            tr.requested_charge_power_kw = 0.0
            tr.actual_charge_power_kw = 0.0

        idle = [
            tr for tr in self.cfg.tractors
            if tr.enabled and tr.current_task_id is None and tr.soc_percent < 90.0
            and not tr.is_discharging
        ]
        strategy = self.cfg.scenario_def.charging_strategy

        if strategy == "naive":
            self._charge_naive(idle)
        elif strategy == "night_only":
            self._charge_night_only(now, idle)
        else:
            self._charge_smart(now, idle, net_available_kw)

    # ── Charging strategies ─────────────────────────────────────────────────

    def _charge_naive(self, idle: List[Tractor]) -> None:
        chargers = list(self.cfg.chargers)
        for tr in idle:
            if not chargers:
                break
            ch = chargers.pop(0)
            req = min(ch.max_power_kw, self.cfg.tractors_model.max_charge_power_kw)
            tr.is_charging = True
            tr.assigned_charger_id = ch.charger_id
            tr.requested_charge_power_kw = req
            tr.actual_charge_power_kw = req

    def _charge_night_only(self, now: datetime, idle: List[Tractor]) -> None:
        if not (now.hour >= 22 or now.hour < 8):
            return
        available = self.cfg.grid_max_power_kw
        chargers = list(self.cfg.chargers)
        idle.sort(key=lambda tr: tr.soc_percent)
        for tr in idle:
            if not chargers or available <= 0.5:
                break
            ch = chargers.pop(0)
            req = min(ch.max_power_kw, self.cfg.tractors_model.max_charge_power_kw)
            alloc = min(req, available)
            tr.is_charging = True
            tr.assigned_charger_id = ch.charger_id
            tr.requested_charge_power_kw = req
            tr.actual_charge_power_kw = alloc
            available -= alloc

    def _charge_smart(self, now: datetime, idle: List[Tractor], net_available_kw: float) -> None:
        available = max(0.0, net_available_kw)
        chargers = list(self.cfg.chargers)

        def priority_key(tr: Tractor) -> Tuple[int, float]:
            urgent_flag = 1
            nearest_deadline = 1e9
            for task in self.cfg.tasks:
                if task.is_done or task.assigned_tractor_id is not None:
                    continue
                if now <= task.latest_finish:
                    remaining = (task.latest_finish - now).total_seconds() / 60.0
                    nearest_deadline = min(nearest_deadline, remaining)
                    if task.priority == "urgent":
                        urgent_flag = 0
            return (urgent_flag, tr.soc_percent + 0.001 * nearest_deadline)

        idle.sort(key=priority_key)
        for tr in idle:
            if not chargers or available <= 0.5:
                break
            ch = chargers.pop(0)
            req = min(ch.max_power_kw, self.cfg.tractors_model.max_charge_power_kw)
            alloc = min(req, available)
            if alloc <= 0.5:
                continue
            tr.is_charging = True
            tr.assigned_charger_id = ch.charger_id
            tr.requested_charge_power_kw = req
            tr.actual_charge_power_kw = alloc
            available -= alloc


# ============================================================
# Simulator
# ============================================================

class Simulator:
    def __init__(self, config_dict: Dict[str, Any], scenario_def: ScenarioDef) -> None:
        self.raw = copy.deepcopy(config_dict)
        self.scenario_def = scenario_def
        self.config = self._build_config()
        self.scheduler = Scheduler(self.config)
        self.tariff = TariffModel(config_dict)
        # Build PV predictor — uses prediction module if available and configured
        _pv_predictor  = None
        _load_predictor = None
        if _PREDICTOR_AVAILABLE:
            try:
                _pv_predictor, _load_predictor = build_predictors(self.raw)
            except Exception as _e:
                pass  # fall back to static on any error

        self.pv_model = PVModel(
            normalised_profile={int(k): float(v) for k, v in self.raw["pv"]["profile"].items()},
            farm_fixed_peak_kw=float(self.raw["pv"]["farm_fixed_peak_kw"]),
            predictor=_pv_predictor,
        )
        self._load_predictor = _load_predictor
        self.metrics: List[StepMetrics] = []
        # ── ROI asset-level metering: per-tractor activity/energy accumulators ──
        self.tractor_meter: Dict[str, Dict[str, float]] = {
            tr.tractor_id: {
                "distance_km": 0.0,        # transit (travel) distance actually driven
                "work_distance_km": 0.0,   # in-field work distance (derived)
                "transit_hours": 0.0,
                "execution_hours": 0.0,
                "charging_hours": 0.0,
                "pto_hours": 0.0,          # execution hours where PTO engaged
                "charge_input_kwh": 0.0,   # energy drawn from charger (grid side)
                "drive_kwh": 0.0,          # gross battery energy for driving/transit
                "work_kwh": 0.0,           # gross battery energy for PTO work
                "discharge_kwh": 0.0,      # V2L discharge energy
                "tasks_completed": 0.0,
            }
            for tr in self.config.tractors
        }
        self.total_charging_loss_kwh: float = 0.0
        # Dynamic event tracking
        self.fired_events: List[SimEvent] = []
        self.injected_task_ids: set = set()
        self._raw_events = self._load_events()
        self._original_grid_cap = float(self.raw["grid"]["max_power_kw"])

        # Build MARL engine when the scenario requests it
        self.marl_engine = None
        if _MARL_AVAILABLE and self.scenario_def.use_marl:
            try:
                self.marl_engine = build_marl_engine(
                    self.config, self.raw, self.tariff, self.pv_model
                )
                if self.marl_engine is not None:
                    print(
                        f"  [marl] Engine active — "
                        f"{len(self.marl_engine.tractor_agents)} tractor agents, "
                        f"{len(self.marl_engine.charger_agents)} charger agents, "
                        f"{len(self.marl_engine.load_agents)} load agents"
                    )
            except Exception:
                pass  # fall back to rule-based on any error

    # ── Config builder ──────────────────────────────────────────────────────

    def _build_config(self) -> SimulationConfig:
        """Delegates to :func:`build_simulation_config` -- see the note there
        about task creation living in exactly one place."""
        return build_simulation_config(self.raw, self.scenario_def)

    # ── Dynamic events ──────────────────────────────────────────────────────

    def _load_events(self):
        if not self.raw.get("dynamic_events_enabled", True):
            return []
        raw = self.raw.get("dynamic_events", [])
        result = []
        for e in raw:
            result.append({"at": parse_dt(e["at"]), "params": e, "_fired": False})
        return sorted(result, key=lambda x: x["at"])

    def _apply_event(self, ev: dict, now: datetime) -> None:
        params = ev["params"]
        etype  = params["type"]
        label  = params.get("label", etype)

        if etype == "task_inject":
            tc      = params["task"]
            task_id = f"dyn_{len(self.injected_task_ids) + 1:03d}"
            priority = tc.get("priority", "urgent")
            loc      = (float(tc["location"]["x"]), float(tc["location"]["y"]))
            task     = Task(
                task_id=task_id,
                name=tc["name"],
                location=loc,
                earliest_start=now,
                latest_finish=now + timedelta(hours=(4 if priority == "urgent" else 10)),
                duration_minutes=int(tc.get("duration_minutes", 45)),
                distance_km=float(tc.get("distance_km", 1.5)),
                priority=priority,
                can_wait=(priority != "urgent"),
                uses_pto=bool(tc.get("uses_pto", False)),
                pto_power_kw=(float(tc.get("pto_power_kw", 0.0))
                              * self.config.tractors_model.pto_load_factor),
            )
            self.config.tasks.append(task)
            self.injected_task_ids.add(task_id)
            self.fired_events.append(SimEvent(
                timestamp=now, event_type=etype, label=label,
                detail={"task_id": task_id, "task_name": tc["name"]},
            ))

        elif etype == "tractor_offline":
            tid = params["tractor_id"]
            tr  = next((t for t in self.config.tractors if t.tractor_id == tid), None)
            if tr:
                tr.enabled = False
                if tr.current_task_id:
                    task = next(
                        (t for t in self.config.tasks if t.task_id == tr.current_task_id), None
                    )
                    if task:
                        task.phase = "INTERRUPTED"
                        task.assigned_tractor_id = None
                        task.interruption_count += 1
                    tr.current_task_id = None
                tr.is_charging = False
                tr.assigned_charger_id = None
                tr.requested_charge_power_kw = 0.0
                tr.actual_charge_power_kw = 0.0
                self.fired_events.append(SimEvent(
                    timestamp=now, event_type=etype, label=label,
                    detail={"tractor_id": tid},
                ))

        elif etype == "grid_reduce":
            self.config.grid_max_power_kw = float(params["new_max_kw"])
            self.fired_events.append(SimEvent(
                timestamp=now, event_type=etype, label=label,
                detail={"new_max_kw": params["new_max_kw"]},
            ))

        elif etype == "grid_restore":
            self.config.grid_max_power_kw = self._original_grid_cap
            self.fired_events.append(SimEvent(
                timestamp=now, event_type=etype, label=label,
                detail={"restored_kw": self._original_grid_cap},
            ))

        elif etype == "power_outage":
            self.config.grid_max_power_kw = 0.0
            self.fired_events.append(SimEvent(
                timestamp=now, event_type=etype, label=label,
                detail={"grid_kw": 0.0},
            ))

    # ── Main loop ───────────────────────────────────────────────────────────

    def run(self) -> List[StepMetrics]:
        now = self.config.start_time
        dt_h = self.config.step_minutes / 60.0
        shed = self.scenario_def.load_shedding
        pv_roof_on = self.scenario_def.tractor_pv_enabled

        while now < self.config.end_time:
            # --- Dynamic events ---
            for ev in self._raw_events:
                if not ev["_fired"] and now >= ev["at"]:
                    self._apply_event(ev, now)
                    ev["_fired"] = True

            # --- PV generation ---
            farm_fixed_kw = self.pv_model.farm_fixed_kw(now)
            tractor_pv_kw = self.pv_model.tractor_fleet_kw(
                self.config.tractors, self.config.tractor_pv_cfg, now, pv_roof_on
            )
            total_pv_kw = farm_fixed_kw + tractor_pv_kw

            # --- Farm load (non-tractor consumers) ---
            if self.marl_engine and self.marl_engine.load_agents:
                # Compute base load first so MARL agents can observe headroom before shedding
                base_farm_load_kw = sum(
                    c.power_kw for c in self.config.consumers if c.is_active(now)
                )
                base_net_kw = self.config.grid_max_power_kw + total_pv_kw - base_farm_load_kw
                farm_load_kw = sum(
                    c.power_kw for c in self.config.consumers
                    if c.is_active(now) and self.marl_engine.consumer_is_active(c, now, base_net_kw)
                )
            else:
                farm_load_kw = sum(
                    c.power_kw for c in self.config.consumers if c.is_active(now, shed_low=shed)
                )

            # --- Headroom available for charging ---
            # grid cap + PV surplus - farm load
            net_available_kw = self.config.grid_max_power_kw + total_pv_kw - farm_load_kw

            # --- V2L: activate before charging allocation so discharging tractors
            #         are excluded from charging and the scheduler knows they're busy ---
            v2l_kw = self._decide_v2l(farm_load_kw, total_pv_kw)

            # --- Scheduling ---
            self.scheduler.maybe_swap_battery(now)
            self.scheduler.assign_tasks(now)          # assign to already-free tractors
            self._progress_tasks(now, dt_h, pv_roof_on)
            self.scheduler.assign_tasks(now)          # re-assign to tractors that just finished
            if self.marl_engine:
                self.marl_engine.apply_charging(now, net_available_kw)
            else:
                self.scheduler.allocate_charging(now, net_available_kw)
            self._apply_charging(dt_h)
            self._apply_v2l_discharge(dt_h)
            # Recompute v2l_kw after discharge (some tractors may have hit SOC floor)
            v2l_kw = sum(tr.discharge_power_kw for tr in self.config.tractors)
            self._accumulate_idle(dt_h)
            for tr in self.config.tractors:
                if tr.is_charging:
                    self.tractor_meter[tr.tractor_id]["charging_hours"] += dt_h

            # --- Power accounting ---
            tractor_charge_kw = sum(tr.actual_charge_power_kw for tr in self.config.tractors)
            total_demand_kw = farm_load_kw + tractor_charge_kw
            # V2L discharge offsets grid draw directly (battery power to loads)
            grid_kw = max(0.0, total_demand_kw - total_pv_kw - v2l_kw)
            pv_used_kwh = min(total_demand_kw, total_pv_kw) * dt_h
            grid_energy_kwh = grid_kw * dt_h
            price = self.tariff.get_energy_price(now)
            cost_eur = grid_energy_kwh * price

            # --- Asset-level metering (allocation for ROI reporting) ---
            # PV serves farm loads first (critical/priority); the flexible tractor
            # charging draws whatever grid remains — this matches the smart charging
            # intent and lets ROI cost tractor charging directly (not from a blended
            # farm average).  V2L only ever supplies farm loads.
            pv_surplus_after_farm = max(0.0, total_pv_kw - farm_load_kw)
            grid_tractor_kw = max(0.0, tractor_charge_kw - pv_surplus_after_farm)
            grid_tractor_kw = min(grid_tractor_kw, grid_kw)
            grid_tractor_kwh = grid_tractor_kw * dt_h
            grid_farm_kwh = grid_energy_kwh - grid_tractor_kwh
            charge_cost_eur = grid_tractor_kwh * price
            farm_pv_used_kw = min(farm_load_kw, total_pv_kw)
            tractor_pv_used_kw = max(0.0, pv_used_kwh / max(dt_h, 1e-9) - farm_pv_used_kw)
            charge_eff = self.config.tractors_model.charging_efficiency
            self.total_charging_loss_kwh += tractor_charge_kw * (1.0 - charge_eff) * dt_h
            critical_kw = sum(
                c.power_kw for c in self.config.consumers
                if c.priority == "critical" and c.is_active(now)
            )

            # --- Task & fleet counters ---
            completed = sum(1 for t in self.config.tasks if t.is_done)
            missed = sum(1 for t in self.config.tasks if not t.is_done and now > t.latest_finish)
            avg_soc = (sum(tr.soc_percent for tr in self.config.tractors)
                       / max(1, len(self.config.tractors)))
            n_charging     = sum(1 for tr in self.config.tractors if tr.is_charging)
            n_discharging  = sum(1 for tr in self.config.tractors if tr.is_discharging)
            n_working      = sum(1 for tr in self.config.tractors if tr.current_task_id is not None)
            n_idle         = len(self.config.tractors) - n_charging - n_working - n_discharging

            # Record MARL step log (actions already captured; add outcomes + rewards)
            if self.marl_engine:
                self.marl_engine.record_step(
                    now, grid_kw, cost_eur, completed,
                    self.config.objective_weights,
                    v2l_kw=v2l_kw,
                )

            self.metrics.append(StepMetrics(
                timestamp=now,
                scenario=self.scenario_def.name,
                farm_fixed_pv_kw=farm_fixed_kw,
                tractor_pv_kw=tractor_pv_kw,
                total_pv_kw=total_pv_kw,
                farm_load_kw=farm_load_kw,
                tractor_charge_kw=tractor_charge_kw,
                total_demand_kw=total_demand_kw,
                grid_kw=grid_kw,
                v2l_discharge_kw=v2l_kw,
                grid_energy_kwh=grid_energy_kwh,
                pv_energy_used_kwh=pv_used_kwh,
                cost_eur=cost_eur,
                completed_tasks=completed,
                missed_tasks=missed,
                average_soc_percent=avg_soc,
                tractors_charging=n_charging,
                tractors_working=n_working,
                tractors_idle=n_idle,
                tractors_discharging=n_discharging,
                grid_farm_kwh=grid_farm_kwh,
                grid_tractor_kwh=grid_tractor_kwh,
                charge_cost_eur=charge_cost_eur,
                charging_loss_kwh=tractor_charge_kw * (1.0 - charge_eff) * dt_h,
                farm_pv_used_kwh=farm_pv_used_kw * dt_h,
                tractor_pv_used_kwh=tractor_pv_used_kw * dt_h,
                critical_load_kw=critical_kw,
                energy_price_eur_per_kwh=price,
            ))

            now += timedelta(minutes=self.config.step_minutes)

        return self.metrics

    # ── Step helpers ────────────────────────────────────────────────────────

    def _progress_tasks(self, now: datetime, dt_h: float, pv_roof_on: bool) -> None:
        """Advance each active tractor's task by one time step.

        Two-phase model:
          TRANSIT   – tractor drives to the task location (energy: driving only)
          EXECUTING – tractor performs work at location   (energy: driving + PTO)

        A TRANSIT task can be preempted by assign_tasks(); EXECUTING cannot.
        """
        model = self.config.tractors_model
        tasks_by_id = {t.task_id: t for t in self.config.tasks}

        for tr in self.config.tractors:
            if tr.current_task_id is None:
                shape = self.pv_model.shape_at(now)
                roof_kw = tr.pv_output_kw(self.config.tractor_pv_cfg, shape) if pv_roof_on else 0.0
                net_drain = max(0.0, model.idle_kwh_per_h * dt_h - roof_kw * dt_h)
                tr.set_battery_kwh(model, tr.battery_kwh(model) - net_drain)
                continue

            task = tasks_by_id.get(tr.current_task_id)
            if task is None:
                tr.current_task_id = None
                continue

            shape = self.pv_model.shape_at(now)
            roof_kw = tr.pv_output_kw(self.config.tractor_pv_cfg, shape) if pv_roof_on else 0.0

            transit_h = task.transit_hours(model.eco_speed_kmh)
            work_h    = task.duration_hours()

            meter = self.tractor_meter[tr.tractor_id]

            # ── TRANSIT phase ─────────────────────────────────────────────
            if task.phase == "TRANSIT":
                if task.started_at is None:
                    task.started_at = now
                    task.is_active  = True

                elapsed_transit_h = (now - task.started_at).total_seconds() / 3600.0

                # Energy: driving only during transit
                transit_drain_per_h = (task.distance_km * model.driving_kwh_per_km
                                       / max(transit_h, 1e-6))
                net_drain = max(0.0, transit_drain_per_h - roof_kw) * dt_h
                tr.set_battery_kwh(model, tr.battery_kwh(model) - net_drain)

                # Metering: gross drive energy + transit time (travel distance is
                # booked once, on transit completion, to stay exact)
                meter["transit_hours"] += dt_h
                meter["drive_kwh"] += transit_drain_per_h * dt_h

                # Update transit progress
                if transit_h > 0:
                    task.transit_progress_pct = min(100.0,
                        (elapsed_transit_h + dt_h) / transit_h * 100.0)
                else:
                    task.transit_progress_pct = 100.0

                # Transit complete → switch to EXECUTING
                if elapsed_transit_h + dt_h >= transit_h:
                    task.phase      = "EXECUTING"
                    task.work_start = now + timedelta(hours=dt_h)
                    tr.location     = task.location
                    task.transit_progress_pct = 100.0
                    meter["distance_km"] += task.distance_km

            # ── EXECUTING phase ───────────────────────────────────────────
            elif task.phase == "EXECUTING":
                if task.work_start is None:
                    task.work_start = now

                elapsed_work_h = (now - task.work_start).total_seconds() / 3600.0

                # Energy: PTO + residual driving (already at location)
                work_energy_total = (task.pto_power_kw * work_h if task.uses_pto else 0.0)
                work_drain_per_h  = work_energy_total / max(work_h, 1e-6)
                net_drain = max(0.0, work_drain_per_h - roof_kw) * dt_h
                tr.set_battery_kwh(model, tr.battery_kwh(model) - net_drain)

                # Metering: execution time, PTO hours, gross work energy, work distance
                meter["execution_hours"] += dt_h
                meter["work_kwh"] += work_drain_per_h * dt_h
                if task.uses_pto:
                    meter["pto_hours"] += dt_h
                meter["work_distance_km"] += task.work_speed_kmh * dt_h

                # Update work progress
                task.progress_pct = min(100.0,
                    (elapsed_work_h + dt_h) / max(work_h, 1e-6) * 100.0)

                # Work complete
                if elapsed_work_h + dt_h >= work_h:
                    task.finished_at  = now + timedelta(hours=dt_h)
                    task.phase        = "DONE"
                    task.is_done      = True
                    task.is_active    = False
                    task.progress_pct = 100.0
                    tr.current_task_id = None
                    meter["tasks_completed"] += 1.0

            # ── Fallback: legacy tasks without explicit phase ─────────────
            else:
                # Treat as already executing
                task.phase = "EXECUTING"
                if task.work_start is None:
                    task.work_start = task.started_at or now

    def _apply_charging(self, dt_h: float) -> None:
        model = self.config.tractors_model
        for tr in self.config.tractors:
            if tr.is_charging and tr.actual_charge_power_kw > 0:
                added = tr.actual_charge_power_kw * model.charging_efficiency * dt_h
                tr.set_battery_kwh(model, tr.battery_kwh(model) + added)
                self.tractor_meter[tr.tractor_id]["charge_input_kwh"] += (
                    tr.actual_charge_power_kw * dt_h
                )

    def _decide_v2l(self, farm_load_kw: float, total_pv_kw: float) -> float:
        """Activate V2L on eligible idle tractors.  Returns total discharge kW this step.

        Triggers when farm loads exceed grid cap + PV by more than trigger_overload_kw
        (covers both grid overload and full outage when grid_cap == 0).
        Eligible tractors: enabled, no active task, not already being tasked,
        SOC >= v2l_min_soc_pct.  Highest-SOC tractors discharge first.
        """
        for tr in self.config.tractors:
            tr.is_discharging = False
            tr.discharge_power_kw = 0.0

        if not self.config.v2l_enabled:
            return 0.0

        shortfall = farm_load_kw - total_pv_kw - self.config.grid_max_power_kw
        if shortfall < self.config.v2l_trigger_overload_kw:
            return 0.0

        # Tractors eligible for V2L: idle (no task), sufficient SOC
        eligible = sorted(
            [tr for tr in self.config.tractors
             if tr.enabled
             and tr.current_task_id is None
             and tr.soc_percent >= self.config.v2l_min_soc_pct],
            key=lambda t: -t.soc_percent,   # highest SOC first
        )

        remaining = shortfall
        total_v2l = 0.0
        for tr in eligible:
            if remaining <= 0.01:
                break
            kw = min(self.config.v2l_max_discharge_kw, remaining)
            tr.is_discharging = True
            tr.discharge_power_kw = kw
            total_v2l += kw
            remaining -= kw

        return total_v2l

    def _apply_v2l_discharge(self, dt_h: float) -> None:
        """Drain SOC of all tractors currently in V2L discharge mode."""
        model = self.config.tractors_model
        for tr in self.config.tractors:
            if tr.is_discharging and tr.discharge_power_kw > 0:
                drained = tr.discharge_power_kw * dt_h
                tr.set_battery_kwh(model, tr.battery_kwh(model) - drained)
                self.tractor_meter[tr.tractor_id]["discharge_kwh"] += drained
                # Stop V2L if SOC has dropped to minimum
                if tr.soc_percent <= self.config.v2l_min_soc_pct:
                    tr.is_discharging = False
                    tr.discharge_power_kw = 0.0

    def _accumulate_idle(self, dt_h: float) -> None:
        for tr in self.config.tractors:
            if tr.enabled and tr.current_task_id is None and not tr.is_charging:
                tr.idle_hours += dt_h

    # ── Summary & export ────────────────────────────────────────────────────

    def _finalise_tasks(self) -> None:
        """At simulation end, close out tasks that were mid-execution.

        A task >80% complete is marked DONE (it will finish within minutes
        of the simulation window).  A task in TRANSIT that never reached the
        field is left as INTERRUPTED so it shows up honestly.
        """
        for t in self.config.tasks:
            if t.phase == "EXECUTING" and t.progress_pct >= 80.0:
                t.phase = "DONE"
                t.is_done = True
                t.is_active = False
                if t.finished_at is None:
                    t.finished_at = self.config.end_time

    def summarize(self) -> Dict[str, Any]:
        self._finalise_tasks()
        total_grid_kwh = sum(m.grid_energy_kwh for m in self.metrics)
        total_pv_kwh = sum(m.pv_energy_used_kwh for m in self.metrics)
        total_demand_kwh = sum(m.total_demand_kw * (self.config.step_minutes / 60.0)
                               for m in self.metrics)
        total_cost = sum(m.cost_eur for m in self.metrics)
        peak_grid_kw = max((m.grid_kw for m in self.metrics), default=0.0)
        total_farm_pv_gen = sum(
            m.farm_fixed_pv_kw * (self.config.step_minutes / 60.0) for m in self.metrics
        )
        total_tractor_pv_gen = sum(
            m.tractor_pv_kw * (self.config.step_minutes / 60.0) for m in self.metrics
        )

        completed = self.metrics[-1].completed_tasks if self.metrics else 0
        missed = self.metrics[-1].missed_tasks if self.metrics else 0
        total_tasks = len(self.config.tasks)

        total_possible_tractor_h = (
            len(self.config.tractors)
            * (self.config.end_time - self.config.start_time).total_seconds() / 3600.0
        )
        total_idle_h = sum(tr.idle_hours for tr in self.config.tractors)
        downtime_pct = 100.0 * total_idle_h / max(1.0, total_possible_tractor_h)

        pv_share_pct = 100.0 * total_pv_kwh / max(1e-6, total_demand_kwh)
        # pv_utilisation: what fraction of generated PV was actually consumed on-site
        # (not inflated by low demand — honest measure of solar integration)
        total_pv_generated = total_farm_pv_gen + total_tractor_pv_gen
        pv_utilisation_pct = 100.0 * total_pv_kwh / max(1e-6, total_pv_generated)
        swaps = sum(tr.battery_swaps_count for tr in self.config.tractors)

        # ── ROI asset-level aggregates ──────────────────────────────────────
        farm_load_kwh = sum(m.farm_load_kw * (self.config.step_minutes / 60.0)
                            for m in self.metrics)
        grid_farm_kwh = sum(m.grid_farm_kwh for m in self.metrics)
        grid_tractor_kwh = sum(m.grid_tractor_kwh for m in self.metrics)
        tractor_charge_cost_eur = sum(m.charge_cost_eur for m in self.metrics)
        farm_pv_used_kwh = sum(m.farm_pv_used_kwh for m in self.metrics)
        tractor_pv_used_kwh = sum(m.tractor_pv_used_kwh for m in self.metrics)
        v2l_discharge_kwh = sum(m.v2l_discharge_kw * (self.config.step_minutes / 60.0)
                                for m in self.metrics)

        meter = self.tractor_meter
        fleet_transit_distance_km = sum(m["distance_km"] for m in meter.values())
        fleet_work_distance_km = sum(m["work_distance_km"] for m in meter.values())
        fleet_execution_hours = sum(m["execution_hours"] for m in meter.values())
        fleet_transit_hours = sum(m["transit_hours"] for m in meter.values())
        fleet_charging_hours = sum(m["charging_hours"] for m in meter.values())
        fleet_pto_hours = sum(m["pto_hours"] for m in meter.values())
        fleet_charge_input_kwh = sum(m["charge_input_kwh"] for m in meter.values())
        fleet_drive_kwh = sum(m["drive_kwh"] for m in meter.values())
        fleet_work_kwh = sum(m["work_kwh"] for m in meter.values())
        fleet_discharge_kwh = sum(m["discharge_kwh"] for m in meter.values())
        fleet_idle_hours = sum(tr.idle_hours for tr in self.config.tractors)
        battery_discharge_kwh = fleet_drive_kwh + fleet_work_kwh + fleet_discharge_kwh

        per_tractor = []
        for tr in self.config.tractors:
            m = meter[tr.tractor_id]
            per_tractor.append({
                "tractor_id": tr.tractor_id,
                "has_pv_roof": bool(tr.has_pv_roof),
                "distance_km": round(m["distance_km"], 3),
                "work_distance_km": round(m["work_distance_km"], 3),
                "transit_hours": round(m["transit_hours"], 3),
                "execution_hours": round(m["execution_hours"], 3),
                "charging_hours": round(m["charging_hours"], 3),
                "idle_hours": round(tr.idle_hours, 3),
                "pto_hours": round(m["pto_hours"], 3),
                "charge_input_kwh": round(m["charge_input_kwh"], 3),
                "discharge_kwh": round(m["discharge_kwh"], 3),
                "tasks_completed": int(m["tasks_completed"]),
            })

        return {
            "scenario": self.scenario_def.name,
            "charging_strategy": self.scenario_def.charging_strategy,
            "tractor_pv": self.scenario_def.tractor_pv_enabled,
            "load_shedding": self.scenario_def.load_shedding,
            "use_marl": self.scenario_def.use_marl,
            "marl_tractor_agents": len(self.marl_engine.tractor_agents) if self.marl_engine else 0,
            "marl_charger_agents": len(self.marl_engine.charger_agents) if self.marl_engine else 0,
            "marl_load_agents": len(self.marl_engine.load_agents) if self.marl_engine else 0,
            # Task KPIs
            "total_tasks": total_tasks,
            "completed_tasks": completed,
            "missed_tasks": missed,
            "task_completion_pct": round(100.0 * completed / max(1, total_tasks), 1),
            # Energy KPIs
            "total_demand_kwh": round(total_demand_kwh, 2),
            "total_grid_kwh": round(total_grid_kwh, 2),
            "total_pv_used_kwh": round(total_pv_kwh, 2),
            "farm_pv_generated_kwh": round(total_farm_pv_gen, 2),
            "tractor_pv_generated_kwh": round(total_tractor_pv_gen, 2),
            "pv_self_use_share_pct": round(pv_share_pct, 1),
            # Fraction of generated PV consumed (honest: not skewed by low demand)
            "pv_utilisation_pct": round(pv_utilisation_pct, 1),
            "peak_grid_kw": round(peak_grid_kw, 2),
            # Cost KPIs
            "total_cost_eur": round(total_cost, 2),
            "cost_per_completed_task_eur": round(total_cost / max(1, completed), 2),
            # Fleet KPIs
            "tractor_downtime_pct": round(downtime_pct, 1),
            "battery_swaps": swaps,
            # Normalised energy — exposes night_only "cheap because less work" effect
            "grid_kwh_per_completed_task": round(total_grid_kwh / max(1, completed), 2),
            # ── ROI asset-level metering ──
            "farm_load_kwh": round(farm_load_kwh, 3),
            "grid_farm_kwh": round(grid_farm_kwh, 3),
            "grid_tractor_kwh": round(grid_tractor_kwh, 3),
            "tractor_charge_input_kwh": round(fleet_charge_input_kwh, 3),
            "tractor_charge_cost_eur": round(tractor_charge_cost_eur, 4),
            "charging_loss_kwh": round(self.total_charging_loss_kwh, 3),
            "farm_pv_used_kwh": round(farm_pv_used_kwh, 3),
            "tractor_pv_used_kwh": round(tractor_pv_used_kwh, 3),
            "v2l_discharge_kwh": round(v2l_discharge_kwh, 3),
            "battery_discharge_kwh": round(battery_discharge_kwh, 3),
            "fleet_transit_distance_km": round(fleet_transit_distance_km, 3),
            "fleet_work_distance_km": round(fleet_work_distance_km, 3),
            "fleet_total_distance_km": round(fleet_transit_distance_km + fleet_work_distance_km, 3),
            "fleet_execution_hours": round(fleet_execution_hours, 3),
            "fleet_transit_hours": round(fleet_transit_hours, 3),
            "fleet_operating_hours": round(fleet_execution_hours + fleet_transit_hours, 3),
            "fleet_charging_hours": round(fleet_charging_hours, 3),
            "fleet_idle_hours": round(fleet_idle_hours, 3),
            "fleet_pto_hours": round(fleet_pto_hours, 3),
            "per_tractor": per_tractor,
        }

    def to_dataframe(self) -> pd.DataFrame:
        return pd.DataFrame([{
            "timestamp": m.timestamp,
            "scenario": m.scenario,
            "farm_fixed_pv_kw": m.farm_fixed_pv_kw,
            "tractor_pv_kw": m.tractor_pv_kw,
            "total_pv_kw": m.total_pv_kw,
            "farm_load_kw": m.farm_load_kw,
            "tractor_charge_kw": m.tractor_charge_kw,
            "total_demand_kw": m.total_demand_kw,
            "grid_kw": m.grid_kw,
            "v2l_discharge_kw": m.v2l_discharge_kw,
            "grid_energy_kwh": m.grid_energy_kwh,
            "pv_energy_used_kwh": m.pv_energy_used_kwh,
            "cost_eur": m.cost_eur,
            "completed_tasks": m.completed_tasks,
            "missed_tasks": m.missed_tasks,
            "average_soc_percent": m.average_soc_percent,
            "tractors_charging": m.tractors_charging,
            "tractors_working": m.tractors_working,
            "tractors_idle": m.tractors_idle,
            "tractors_discharging": m.tractors_discharging,
        } for m in self.metrics])

    def task_schedule_dataframe(self) -> pd.DataFrame:
        rows = [{
            "task_id": t.task_id,
            "name": t.name,
            "priority": t.priority,
            "uses_pto": t.uses_pto,
            "earliest_start": t.earliest_start,
            "latest_finish": t.latest_finish,
            "duration_minutes": t.duration_minutes,
            "distance_km": t.distance_km,
            "assigned_tractor": t.assigned_tractor_id,
            "started_at": t.started_at,
            "work_start": t.work_start,
            "finished_at": t.finished_at,
            "phase": t.phase,
            "progress_pct": t.progress_pct,
            "transit_progress_pct": t.transit_progress_pct,
            "is_done": t.is_done,
            "is_delayed": t.is_delayed,
            "delay_reason": t.delay_reason,
            "interruption_count": t.interruption_count,
            "status_label": t.status_label,
        } for t in self.config.tasks]
        return pd.DataFrame(rows).sort_values("earliest_start").reset_index(drop=True)

    # ── Structured records for the ROI engine (no file I/O) ─────────────────

    def timeseries_records(self) -> List[Dict[str, Any]]:
        """Per-step time-series as a list of plain dicts (ROI-friendly)."""
        return [{
            "timestamp": m.timestamp.isoformat(sep=" "),
            "scenario": m.scenario,
            "farm_fixed_pv_kw": m.farm_fixed_pv_kw,
            "tractor_pv_kw": m.tractor_pv_kw,
            "total_pv_kw": m.total_pv_kw,
            "farm_load_kw": m.farm_load_kw,
            "tractor_charge_kw": m.tractor_charge_kw,
            "total_demand_kw": m.total_demand_kw,
            "grid_kw": m.grid_kw,
            "grid_farm_kwh": m.grid_farm_kwh,
            "grid_tractor_kwh": m.grid_tractor_kwh,
            "v2l_discharge_kw": m.v2l_discharge_kw,
            "grid_energy_kwh": m.grid_energy_kwh,
            "pv_energy_used_kwh": m.pv_energy_used_kwh,
            "charge_cost_eur": m.charge_cost_eur,
            "cost_eur": m.cost_eur,
            "critical_load_kw": m.critical_load_kw,
            "energy_price_eur_per_kwh": m.energy_price_eur_per_kwh,
        } for m in self.metrics]

    def task_records(self) -> List[Dict[str, Any]]:
        """Per-task records incl. distance/work-time fields for the diesel model."""
        rows = []
        for t in self.config.tasks:
            transit_km = t.distance_km
            work_km = t.work_distance_km
            rows.append({
                "task_id": t.task_id,
                "name": t.name,
                "priority": t.priority,
                "assigned_tractor": t.assigned_tractor_id,
                "uses_pto": bool(t.uses_pto),
                "pto_power_kw": t.pto_power_kw,
                "duration_minutes": t.duration_minutes,
                "execution_hours": round(t.duration_minutes / 60.0, 4),
                "transit_distance_km": round(transit_km, 3),
                "work_distance_km": round(work_km, 3),
                "total_distance_km": round(transit_km + work_km, 3),
                "distance_source": t.distance_source,
                "is_done": bool(t.is_done),
                "phase": t.phase,
            })
        return rows


# ============================================================
# Reusable simulation API (used by the ROI engine)
# ============================================================

def run_simulation(
    config: Dict[str, Any],
    selected_scenarios: Optional[List[str]] = None,
    output_enabled: bool = False,
    start_date: Optional[Any] = None,
    seed: Optional[int] = None,
    include_dynamic_events: Optional[bool] = None,
) -> Dict[str, Any]:
    """Run the pilot6 simulation and return structured Python data.

    This is the reusable entry point behind both the dashboard and the ROI
    engine.  It never writes CSV files or charts (that stays in ``main()``).

    Parameters
    ----------
    config
        A fully merged configuration dict (as produced by ``load_yaml_with_local``).
    selected_scenarios
        Names of scenarios to run.  ``None`` runs every scenario in the config.
    output_enabled
        Kept for API symmetry; this function never writes files regardless.
    start_date
        Optional calendar date (``datetime`` or ``"YYYY-MM-DD[ HH:MM:SS]"``) to
        simulate.  The window is set to that whole day (00:00 → next 00:00).
        When supplied, one-off dynamic demo events are disabled by default so
        long-period ROI aggregation stays deterministic.
    seed
        Optional deterministic task-generation seed override.
    include_dynamic_events
        Force dynamic events on/off; defaults to off when ``start_date`` is set,
        otherwise leaves the config value untouched.

    Returns
    -------
    dict with keys ``meta`` and ``scenarios`` (list of per-scenario dicts each
    carrying ``summary``, ``timeseries`` and ``tasks``).
    """
    cfg = copy.deepcopy(config)

    if start_date is not None:
        if isinstance(start_date, datetime):
            sd = start_date
        else:
            sd = parse_dt(str(start_date)) if " " in str(start_date) else \
                datetime.fromisoformat(str(start_date))
        sd = datetime(sd.year, sd.month, sd.day)
        cfg.setdefault("simulation", {})
        cfg["simulation"]["start_time"] = sd.strftime("%Y-%m-%d %H:%M:%S")
        cfg["simulation"]["end_time"] = (sd + timedelta(days=1)).strftime("%Y-%m-%d %H:%M:%S")
        if include_dynamic_events is None:
            cfg["dynamic_events_enabled"] = False

    if include_dynamic_events is not None:
        cfg["dynamic_events_enabled"] = bool(include_dynamic_events)

    if seed is not None:
        cfg.setdefault("task_generation", {})["seed"] = int(seed)

    scenario_cfgs = cfg.get("scenarios", [])
    if selected_scenarios:
        wanted = set(selected_scenarios)
        scenario_cfgs = [s for s in scenario_cfgs if s["name"] in wanted]

    scenarios_out: List[Dict[str, Any]] = []
    calibration: Optional[Dict[str, Any]] = None
    for s in scenario_cfgs:
        sdef = ScenarioDef(
            name=s["name"],
            charging_strategy=s["charging_strategy"],
            tractor_pv_enabled=bool(s.get("tractor_pv_enabled", False)),
            load_shedding=bool(s.get("load_shedding", False)),
            use_marl=bool(s.get("use_marl", False)),
        )
        sim = Simulator(cfg, sdef)
        sim.run()
        calibration = sim.config.energy_calibration
        scenarios_out.append({
            "summary": sim.summarize(),
            "timeseries": sim.timeseries_records(),
            "tasks": sim.task_records(),
        })

    meta: Dict[str, Any] = {
        "start_time": cfg["simulation"]["start_time"],
        "end_time": cfg["simulation"]["end_time"],
        "seed": int(cfg.get("task_generation", {}).get("seed", 0)),
        "scenarios_run": [s["name"] for s in scenario_cfgs],
    }
    # Named only when it has a say: results of a calibrated model must not pass
    # for results of the nominal one, and a calibration that was written down
    # but refused must not pass for one that counts.
    if calibration and (calibration["changes"] or calibration["state"] == "refused"):
        meta["energy_calibration"] = calibration
    return {"meta": meta, "scenarios": scenarios_out}


# ============================================================
# Plots
# ============================================================

PALETTE = {
    "grid":        "#e05c5c",
    "pv_farm":     "#f5c842",
    "pv_tractor":  "#f59842",
    "farm_load":   "#5c8ae0",
    "charge":      "#5ce07a",
    "soc":         "#9b5ce0",
    "cost":        "#e05ca0",
    "completed":   "#3ab56e",
    "missed":      "#e05c5c",
}


def plot_scenario_power(df: pd.DataFrame, out_dir: Path, name: str,
                        task_df: Optional[pd.DataFrame] = None) -> None:
    s = df[df["scenario"] == name].copy()

    fig = plt.figure(figsize=(16, 10))
    gs = GridSpec(3, 1, figure=fig, hspace=0.45)

    # --- Top: power flows ---
    ax1 = fig.add_subplot(gs[0])
    ax1.stackplot(s["timestamp"],
                  s["farm_fixed_pv_kw"], s["tractor_pv_kw"],
                  labels=["Farm PV (kW)", "Tractor roof PV (kW)"],
                  colors=[PALETTE["pv_farm"], PALETTE["pv_tractor"]], alpha=0.7)
    ax1.plot(s["timestamp"], s["grid_kw"], color=PALETTE["grid"], lw=1.5, label="Grid draw (kW)")
    ax1.plot(s["timestamp"], s["total_demand_kw"], color=PALETTE["charge"],
             lw=1.2, ls="--", label="Total demand (kW)")
    if "v2l_discharge_kw" in s.columns and s["v2l_discharge_kw"].sum() > 0:
        ax1.fill_between(s["timestamp"], s["v2l_discharge_kw"],
                         alpha=0.55, color="#1ABC9C", label="V2L discharge (kW)")
        ax1.plot(s["timestamp"], s["v2l_discharge_kw"],
                 color="#1ABC9C", lw=1.2, ls=":")
    ax1.set_ylabel("kW")
    ax1.set_title(f"Power flows — {name}")
    ax1.legend(loc="upper left", fontsize=8)
    ax1.grid(True, alpha=0.3)

    # --- Middle: SOC + fleet state ---
    ax2 = fig.add_subplot(gs[1])
    ax2.plot(s["timestamp"], s["average_soc_percent"], color=PALETTE["soc"], lw=1.5, label="Avg SOC (%)")
    ax2.axhline(20, color="red", ls=":", lw=0.8, label="Low (20%)")
    ax2.axhline(90, color="green", ls=":", lw=0.8, label="Full (90%)")
    ax2.set_ylim(0, 105)
    ax2.set_ylabel("%")
    ax2.set_title("Fleet average SOC")
    ax2b = ax2.twinx()
    ax2b.bar(s["timestamp"], s["tractors_working"], width=0.008, color="#5c8ae0", alpha=0.4, label="Working")
    ax2b.bar(s["timestamp"], s["tractors_charging"], width=0.008, color=PALETTE["charge"], alpha=0.4,
             bottom=s["tractors_working"], label="Charging")
    ax2b.bar(s["timestamp"], s["tractors_idle"], width=0.008, color="grey", alpha=0.3,
             bottom=s["tractors_working"] + s["tractors_charging"], label="Idle")
    ax2b.set_ylabel("Tractors")
    ax2b.set_ylim(0, len(df["tractors_working"].unique()) * 3)
    lines2, labels2 = ax2.get_legend_handles_labels()
    bars2, blabels2 = ax2b.get_legend_handles_labels()
    ax2.legend(lines2 + bars2, labels2 + blabels2, loc="upper left", fontsize=7)
    ax2.grid(True, alpha=0.3)

    # --- Bottom: cumulative cost + task completion ---
    ax3 = fig.add_subplot(gs[2])
    cumcost = s["cost_eur"].cumsum()
    ax3.plot(s["timestamp"], cumcost, color=PALETTE["cost"], lw=1.5, label="Cumulative cost (€)")
    ax3.set_ylabel("€")
    ax3.set_title("Cumulative energy cost & tasks")
    ax3b = ax3.twinx()
    if task_df is not None and not task_df.empty:
        ax3b.step(s["timestamp"], s["completed_tasks"], where="post",
                  color=PALETTE["completed"], lw=1.2, label="Completed tasks")
        ax3b.step(s["timestamp"], s["missed_tasks"], where="post",
                  color=PALETTE["missed"], lw=1.2, ls=":", label="Missed tasks")
    ax3b.set_ylabel("Tasks")
    lines3, labels3 = ax3.get_legend_handles_labels()
    lines3b, labels3b = ax3b.get_legend_handles_labels()
    ax3.legend(lines3 + lines3b, labels3 + labels3b, loc="upper left", fontsize=7)
    ax3.grid(True, alpha=0.3)

    fig.savefig(out_dir / f"{name}_detail.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_kpi_comparison(summaries: List[Dict[str, Any]], out_dir: Path) -> None:
    df = pd.DataFrame(summaries)
    scenarios = df["scenario"].tolist()
    x = list(range(len(scenarios)))
    w = 0.38

    def bar_chart(ax, values, title, ylabel, color="#5c8ae0", fmt_str="{:.1f}"):
        bars = ax.bar(x, values, color=color, alpha=0.85, edgecolor="white", linewidth=0.5)
        ax.set_xticks(x)
        ax.set_xticklabels(scenarios, rotation=20, ha="right", fontsize=8)
        ax.set_ylabel(ylabel, fontsize=9)
        ax.set_title(title, fontsize=10, fontweight="bold")
        for bar, val in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01 * max(values),
                    fmt_str.format(val), ha="center", va="bottom", fontsize=7)
        ax.grid(axis="y", alpha=0.3)

    fig, axes = plt.subplots(3, 3, figsize=(18, 13))
    fig.suptitle("Scenario KPI Comparison", fontsize=14, fontweight="bold", y=1.01)

    # Row 0 – Energy
    bar_chart(axes[0, 0], df["total_grid_kwh"], "Grid energy consumed", "kWh", "#e05c5c")
    bar_chart(axes[0, 1], df["total_pv_used_kwh"], "PV energy used on-site", "kWh", PALETTE["pv_farm"])
    bar_chart(axes[0, 2], df["pv_self_use_share_pct"], "PV self-use share", "%", PALETTE["pv_tractor"],
              fmt_str="{:.1f}")

    # Row 1 – Cost & power
    bar_chart(axes[1, 0], df["total_cost_eur"], "Total energy cost", "€", PALETTE["cost"])
    bar_chart(axes[1, 1], df["cost_per_completed_task_eur"], "Cost per completed task", "€/task",
              "#c05c9b")
    bar_chart(axes[1, 2], df["peak_grid_kw"], "Peak grid draw", "kW", "#e07a5c")

    # Row 2 – Tasks & fleet
    # Grouped: completed vs missed
    ax = axes[2, 0]
    bars_c = ax.bar([xi - w / 2 for xi in x], df["completed_tasks"], w,
                    label="Completed", color=PALETTE["completed"], alpha=0.85, edgecolor="white")
    bars_m = ax.bar([xi + w / 2 for xi in x], df["missed_tasks"], w,
                    label="Missed", color=PALETTE["missed"], alpha=0.85, edgecolor="white")
    ax.set_xticks(x)
    ax.set_xticklabels(scenarios, rotation=20, ha="right", fontsize=8)
    ax.set_ylabel("Tasks", fontsize=9)
    ax.set_title("Task completion", fontsize=10, fontweight="bold")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)

    bar_chart(axes[2, 1], df["task_completion_pct"], "Task completion rate", "%",
              PALETTE["completed"], fmt_str="{:.1f}")
    bar_chart(axes[2, 2], df["tractor_downtime_pct"], "Tractor idle / downtime", "%",
              "grey", fmt_str="{:.1f}")

    fig.tight_layout()
    fig.savefig(out_dir / "kpi_comparison.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_pv_breakdown(summaries: List[Dict[str, Any]], out_dir: Path) -> None:
    """Stacked bar: grid vs farm PV vs tractor PV energy for every scenario."""
    df = pd.DataFrame(summaries)
    scenarios = df["scenario"].tolist()
    x = list(range(len(scenarios)))

    fig, ax = plt.subplots(figsize=(14, 5))
    ax.bar(x, df["total_grid_kwh"], label="Grid", color=PALETTE["grid"], alpha=0.85)
    ax.bar(x, df["farm_pv_generated_kwh"], bottom=0,
           label="Farm PV generated", color=PALETTE["pv_farm"], alpha=0.7)
    # show tractor PV on top of farm PV bar (it's additive generation)
    ax.bar(x, df["tractor_pv_generated_kwh"], bottom=df["farm_pv_generated_kwh"],
           label="Tractor roof PV generated", color=PALETTE["pv_tractor"], alpha=0.7)
    ax.set_xticks(x)
    ax.set_xticklabels(scenarios, rotation=15, ha="right")
    ax.set_ylabel("kWh")
    ax.set_title("Energy source breakdown per scenario")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_dir / "pv_breakdown.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


# ============================================================
# Console helpers
# ============================================================

def print_farm_banner(config: Dict[str, Any]) -> None:
    tg = config.get("task_generation", {})
    fleet = config["tractors"]["fleet"]
    chargers = config["charging"]["stations"]
    consumers = config.get("energy_consumers", [])
    pv = config["pv"]
    tpv = config.get("tractor_pv", {})
    grid_cap = config["grid"]["max_power_kw"]
    n_pv_roof = sum(1 for t in fleet if t.get("has_pv_roof", False))

    farm_pv_peak = float(pv["farm_fixed_peak_kw"])
    panel_w = float(tpv.get("panel_peak_w", 0))
    tractor_pv_peak_kw = n_pv_roof * panel_w / 1000.0
    total_pv_peak = farm_pv_peak + tractor_pv_peak_kw

    always_on_kw = sum(c["power_kw"] for c in consumers if c.get("always_on", False))
    peak_consumer_kw = sum(c["power_kw"] for c in consumers)

    print(f"\n{'═' * 68}")
    print(f"  {config['project']['name']}  v{config['project']['version']}")
    print(f"{'═' * 68}")
    print(f"  {'Simulation window':<30} {config['simulation']['start_time']} → {config['simulation']['end_time']}")
    print(f"  {'Time step':<30} {config['simulation']['time_step_minutes']} min")
    print(f"{'─' * 68}")
    print(f"  {'Grid cap':<30} {grid_cap:.1f} kW")
    print(f"{'─' * 68}  PV")
    print(f"  {'Farm fixed array (peak)':<30} {farm_pv_peak:.1f} kW")
    print(f"  {'Tractor roof panels':<30} {n_pv_roof} × {panel_w:.0f} W = {tractor_pv_peak_kw:.2f} kW peak")
    print(f"  {'Total PV installed':<30} {total_pv_peak:.2f} kW peak")
    print(f"{'─' * 68}  Fleet")
    print(f"  {'Tractors':<30} {len(fleet)} (model: {config['tractors']['model']['name']})")
    print(f"  {'Chargers':<30} {len(chargers)} × {chargers[0]['max_power_kw']} kW")
    print(f"  {'Battery capacity':<30} {config['tractors']['model']['battery_capacity_kwh']} kWh / tractor")
    print(f"{'─' * 68}  Farm loads")
    print(f"  {'Always-on load':<30} {always_on_kw:.2f} kW")
    print(f"  {'Peak simultaneous load':<30} {peak_consumer_kw:.2f} kW")
    for c in consumers:
        sched = c.get("schedule", {})
        when = "always" if c.get("always_on") else f"{sched.get('start','?')}–{sched.get('end','?')}"
        print(f"    {c['id']:<32} {c['power_kw']:.1f} kW  [{c['priority']}]  {when}")
    print(f"{'─' * 68}  Tasks")
    print(f"  {'Mode':<30} {tg.get('mode','static')}")
    print(f"  {'Count':<30} {tg.get('num_tasks', len(config.get('tasks', [])))}  (seed={tg.get('seed','n/a')})")
    print(f"{'═' * 68}\n")


def print_scenario_result(summary: Dict[str, Any]) -> None:
    name = summary["scenario"]
    flags = []
    if summary["tractor_pv"]:
        flags.append("tractor-PV")
    if summary["load_shedding"]:
        flags.append("load-shed")
    flag_str = "  [" + ", ".join(flags) + "]" if flags else ""
    print(f"\n  ┌─ {name}  ({summary['charging_strategy']}){flag_str}")
    kpis = [
        ("Tasks completed", f"{summary['completed_tasks']}/{summary['total_tasks']}  ({summary['task_completion_pct']}%)"),
        ("Tasks missed", str(summary["missed_tasks"])),
        ("Grid energy", f"{summary['total_grid_kwh']} kWh"),
        ("PV self-use", f"{summary['total_pv_used_kwh']} kWh  ({summary['pv_self_use_share_pct']}% of demand)"),
        ("Farm PV gen.", f"{summary['farm_pv_generated_kwh']} kWh"),
        ("Tractor PV gen.", f"{summary['tractor_pv_generated_kwh']} kWh"),
        ("Peak grid draw", f"{summary['peak_grid_kw']} kW"),
        ("Total cost", f"€ {summary['total_cost_eur']}"),
        ("Cost / task done", f"€ {summary['cost_per_completed_task_eur']}"),
        ("Tractor downtime", f"{summary['tractor_downtime_pct']}%"),
        ("Battery swaps", str(summary["battery_swaps"])),
    ]
    for label, value in kpis:
        print(f"  │  {label:<26} {value}")
    print(f"  └{'─' * 50}")


def print_task_schedule(task_df: pd.DataFrame) -> None:
    W = 102
    print(f"\n{'─' * W}")
    print(f"{'ID':<12} {'Name':<26} {'Pri':<10} {'Start':<18} {'Deadline':<18} {'Dur(m)':<8} {'Assigned':<14} Done")
    print(f"{'─' * W}")
    for _, r in task_df.iterrows():
        done = "✓" if r["is_done"] else ("✗" if pd.isna(r["started_at"]) else "~")
        assigned = r["assigned_tractor"] if r["assigned_tractor"] else "—"
        print(f"{r['task_id']:<12} {r['name']:<26} {r['priority']:<10} "
              f"{str(r['earliest_start'])[:16]:<18} {str(r['latest_finish'])[:16]:<18} "
              f"{r['duration_minutes']:<8} {assigned:<14} {done}")
    print(f"{'─' * W}")


# ============================================================
# Config loader
# ============================================================

def load_yaml(path: str | Path) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


#: Environment variable naming an optional PROFILE: one more YAML file
#: deep-merged on top of config.yaml (+ config.local.yaml).  Unset -- the
#: default -- nothing changes.  It exists so a purpose-built scenario (e.g.
#: examples/isaac_fast_demo.yaml, the short Isaac Sim documentation demo) can be
#: run without editing config.yaml, whose numbers the KPI results are quoted from.
CONFIG_PROFILE_ENV = "HARVEST_CONFIG_PROFILE"


def deep_merge_config(base: dict, override: dict) -> dict:
    """``override`` on top of ``base``: dicts merge key by key, anything else
    (lists included) is replaced whole."""
    import copy

    result = copy.deepcopy(base)
    for k, v in override.items():
        if k in result and isinstance(result[k], dict) and isinstance(v, dict):
            result[k] = deep_merge_config(result[k], v)
        else:
            result[k] = copy.deepcopy(v)
    return result


def apply_config_profile(config: Dict[str, Any],
                         base_dir: str | Path = ".") -> Dict[str, Any]:
    """Merge the profile named by ``HARVEST_CONFIG_PROFILE``, if any.

    A relative path is resolved against ``base_dir`` (the directory holding
    config.yaml).  A profile that is named but missing is an error rather than
    a silent fall-back to the default scenario: whoever set the variable is
    expecting a different farm, and running the wrong one quietly is worse than
    not starting.
    """
    import os

    name = os.environ.get(CONFIG_PROFILE_ENV, "").strip()
    if not name:
        return config
    profile_path = Path(name)
    if not profile_path.is_absolute():
        profile_path = Path(base_dir) / profile_path
    if not profile_path.exists():
        raise FileNotFoundError(
            f"{CONFIG_PROFILE_ENV}={name!r}: no such profile ({profile_path})")
    profile = load_yaml(profile_path) or {}
    print(f"  [config] Applied profile {profile_path.name} ({CONFIG_PROFILE_ENV})")
    return deep_merge_config(config, profile)


def load_yaml_with_local(path: str | Path) -> Dict[str, Any]:
    """
    Load config.yaml and deep-merge config.local.yaml on top if it exists.

    config.local.yaml is gitignored and lets you override any setting
    (e.g. prediction backend, num_tasks, seed) without touching the
    tracked config.yaml.

    Example config.local.yaml:
        prediction:
          pv:
            backend: nn
            model_path: models/harvest_nn_hu50_ep2000_dropNone.keras
        task_generation:
          num_tasks: 10

    A profile named by ``HARVEST_CONFIG_PROFILE`` is merged last; see
    :func:`apply_config_profile`.
    """
    base = load_yaml(path)
    base_dir = Path(path).parent

    local_path = base_dir / "config.local.yaml"
    local = load_yaml(local_path) if local_path.exists() else None
    if not local:
        return apply_config_profile(base, base_dir)

    merged = deep_merge_config(base, local)
    print(f"  [config] Loaded overrides from config.local.yaml")
    return apply_config_profile(merged, base_dir)


# ============================================================
# Main
# ============================================================

def main() -> None:
    config_path = Path("config.yaml")
    outputs_dir = Path("outputs")
    ensure_dir(outputs_dir)

    config = load_yaml_with_local(config_path)
    print_farm_banner(config)

    # Build scenario definitions from config
    scenario_defs: List[ScenarioDef] = [
        ScenarioDef(
            name=s["name"],
            charging_strategy=s["charging_strategy"],
            tractor_pv_enabled=bool(s.get("tractor_pv_enabled", False)),
            load_shedding=bool(s.get("load_shedding", False)),
            use_marl=bool(s.get("use_marl", False)),
        )
        for s in config.get("scenarios", [])
    ]

    all_frames: List[pd.DataFrame] = []
    all_summaries: List[Dict[str, Any]] = []

    for sdef in scenario_defs:
        print(f"▶  Running: {sdef.name}  "
              f"(strategy={sdef.charging_strategy}, "
              f"tractor_pv={sdef.tractor_pv_enabled}, "
              f"shed={sdef.load_shedding}) ...", end="", flush=True)

        sim = Simulator(config, sdef)
        sim.run()

        df = sim.to_dataframe()
        summary = sim.summarize()
        task_df = sim.task_schedule_dataframe()

        all_frames.append(df)
        all_summaries.append(summary)

        save_dataframe_csv(df, outputs_dir / f"timeseries_{sdef.name}.csv")
        save_dataframe_csv(task_df, outputs_dir / f"task_schedule_{sdef.name}.csv")
        plot_scenario_power(df, outputs_dir, sdef.name, task_df)

        # Farm map + MARL dashboard via farmview (when available)
        if _FARMVIEW_AVAILABLE:
            farm_cfg  = config.get("farm", {}).get("map", {})
            map_w     = float(farm_cfg.get("width_m", 800.0))
            map_h     = float(farm_cfg.get("height_m", 500.0))
            done_cnt  = sum(1 for t in sim.config.tasks if t.is_done)
            total_cnt = len(sim.config.tasks)
            label     = sdef.name.replace("_", " ").upper()
            events    = sim.fired_events if sim.fired_events else None

            farm_out = outputs_dir / f"{sdef.name}_farm_map.png"
            render_farm(
                tractors=sim.config.tractors,
                tasks=sim.config.tasks,
                chargers=sim.config.chargers,
                model=sim.config.tractors_model,
                title=f"HARVEST - {label}  |  Tasks {done_cnt}/{total_cnt} completed  |  End-of-day snapshot",
                map_w=map_w, map_h=map_h,
                output=farm_out, dpi=150,
                events=events,
                injected_task_ids=sim.injected_task_ids if sim.injected_task_ids else None,
            )
            plt.close("all")

            if sim.marl_engine and sim.marl_engine.step_log:
                event_note = "  |  plan changes active" if events else ""
                marl_out = outputs_dir / f"{sdef.name}_marl_dashboard.png"
                render_marl_log(
                    step_log=sim.marl_engine.step_log,
                    output=marl_out,
                    title=f"MARL Agent Log - {label}  |  {len(sim.marl_engine.step_log)} steps{event_note}",
                    dpi=150,
                    events=events,
                )
                plt.close("all")

        print(" done.")
        print_scenario_result(summary)
        print_task_schedule(task_df)

    # Combined outputs
    combined_df = pd.concat(all_frames, ignore_index=True)
    summary_df = pd.DataFrame(all_summaries)

    save_dataframe_csv(combined_df, outputs_dir / "timeseries_all_scenarios.csv")
    save_summary_csv(all_summaries, outputs_dir / "scenario_summary.csv")

    plot_kpi_comparison(all_summaries, outputs_dir)
    plot_pv_breakdown(all_summaries, outputs_dir)

    print(f"\n{'═' * 68}")
    print("  Outputs saved to ./outputs/")
    print("    timeseries_<scenario>.csv")
    print("    task_schedule_<scenario>.csv")
    print("    <scenario>_detail.png        (power / SOC / cost per scenario)")
    print("    kpi_comparison.png           (9-panel KPI dashboard)")
    print("    pv_breakdown.png             (energy source stacked bar)")
    print("    scenario_summary.csv")
    print(f"{'═' * 68}\n")


def save_dataframe_csv(df: pd.DataFrame, path: Path) -> None:
    df.to_csv(path, index=False)


def save_summary_csv(rows: List[Dict[str, Any]], path: Path) -> None:
    pd.DataFrame(rows).to_csv(path, index=False)


if __name__ == "__main__":
    main()
