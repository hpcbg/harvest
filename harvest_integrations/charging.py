"""Automatic return to charge for the simulated tractors of the live farm.

WHAT IT DECIDES.  When a tractor has to go back to a charger, which charger it
goes to, who waits when both are taken, when a tractor gives its charger up, and
when it may be given work again.  Nothing else: which tractor does which task is
still decided by HARVEST's scheduler (``main.Scheduler``), called from
``tasks.py`` exactly as before.  This module only

* WITHHOLDS a tractor from the scheduler while it is on its way to a charger,
  waits for one, or is not charged enough yet;
* takes a task AWAY from a tractor that must go back now (``tasks.py`` keeps the
  work that was done, so the task is continued, not started again);
* asks the devices for a charge when the tractor STANDS AT its charger, and ends
  the charge when the tractor is needed or somebody else needs the charger.

THE RULES, in the order they are applied to a tractor that is free to act:

1. *Return level.*  ``reserve_pct`` plus what the way to the nearest charger
   costs (straight-line metres x ``trip_margin`` x the driving consumption of the
   battery model).  At or below it the tractor goes back at once, also out of a
   task.  The reserve is what it should still hold when it arrives -- so the
   level is taken as it will be ``REACTION_MIN`` farm minutes from now, at the
   rate the battery fell since the last look: a tractor at PTO work goes on
   working until the stop has reached it.
2. *No new work.*  Below ``no_new_work_below_pct`` a tractor that has no task
   gets none before it has charged.
3. *Top-up.*  Below ``top_up_below_pct`` a tractor with nothing to do goes to a
   charger that is free, if nobody is waiting.  It never waits in the queue, the
   scheduler may still give it work, and it gives way to a tractor that needs
   the charge more.

A tractor that had to come back (rules 1 and 2) is given work again from
``resume_at_pct``.  With others waiting it gives its charger up from
``yield_at_pct``.

WHAT AN OPERATOR CAN DO.  Switch the policy off and on, set a tractor to
``manual`` (the policy then leaves it alone, whatever its battery says), send a
tractor to a charger of their choice now, or end its charge.  A charge or a
release that reaches the devices by any other way (the fleet API, FIWARE, ROS 2)
is not undone either: the policy sees it in the devices and goes on from there.

WHAT IT NEVER DOES.  It never moves a tractor by itself: it names a place, and
the engine drives.  It asks for a charge only when the engine's measured pose is
at the charger and the tractor stands still -- without an engine, after the time
the way takes at the model's speed.  It does not charge a tractor that ran empty
out in the field: that needs a person, and it says so.  And it is off for real
field devices unless ``allow_field_devices`` is set: an automatism that was
tested on simulated tractors must not start commanding real ones because a host
name changed.

Standard library only; every decision is a pure function of what it is shown, so
it can be tested without a farm.
"""
from __future__ import annotations

import math
import os
from collections import deque
from dataclasses import asdict, dataclass, field, replace
from typing import Any, Deque, Dict, List, Mapping, Optional, Sequence, Set, Tuple

from harvest_control.interface import Command

SCHEMA = "harvest-charging/1.0"
Point = Tuple[float, float]

# ---- what a tractor is doing, as far as this policy is concerned --------------
#: Nothing: the scheduler may use it (it is idle, or at work).
READY = "ready"
#: On its way to the charger that is kept for it.
RETURNING = "returning"
#: Needs a charge and no charger can be had: it waits at its waiting place.
QUEUED = "queued"
#: The devices have it on a charger.
CHARGING = "charging"
#: Makes room at a charger: it drives to its waiting place.
LEAVING = "leaving"
#: Its battery is empty and it stands where it stopped.
STRANDED = "stranded"
STATES = (READY, RETURNING, QUEUED, CHARGING, LEAVING, STRANDED)

#: Why a tractor charges.
REQUIRED, TOP_UP, OPERATOR = "required", "top_up", "operator"
AUTO, MANUAL = "auto", "manual"

#: From here a battery counts as full (the devices top it up again from 98 %).
FULL_PCT = 99.5
#: Farm minutes a request may take to show in the devices before it is said again.
#: (One farm minute is one real second at the usual speed, and the devices are
#: read once a second.)
PATIENCE_MIN = 5.0
#: A tractor that stands this near a charger's pad is in the way of another one.
BLOCK_RADIUS_M = 2.5
#: Without an engine: farm minutes a tractor takes to be out of a bay.
LEAVE_MIN = 1.0
#: A top-up gives way to a tractor whose battery is this much lower.
GIVE_WAY_GAP_PCT = 10.0
#: Farm minutes between "it has to go back" and the tractor really doing nothing
#: else: one for the look itself (the farm is looked at once a farm minute, and
#: the level may be crossed right after a look) and one for the stop to reach
#: the engine and its devices.  Measured without it on the pilot farm: a mower
#: at 10 kW was sent back at 10.11 % and stood at its charger with 9.63 %.
REACTION_MIN = 2.0
#: The devices call a battery empty at 2 % and usable again from 3 %
#: (simulators/battery.py): a reserve below that is none.
MIN_RESERVE_PCT = 3.0
EVENTS_KEPT = 60
#: What the policy records, as it happens (the run's events: ``charging.<name>``).
EVENTS = ("needs_charge", "top_up", "returning", "queued", "charger_taken", "asks_for_charge",
          "charging", "charging_outside", "yields", "leaving", "released_for_work",
          "released_by_operator", "released_outside", "ready", "stranded", "manual", "auto",
          "policy_off")


def _number(raw: Mapping[str, Any], name: str, default: float, low: float, high: float,
            problems: List[str]) -> float:
    value = raw.get(name, default)
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        problems.append(f"{name}: {value!r} is not a number, {default} is used")
        return default
    if not low <= float(value) <= high:
        clamped = min(high, max(low, float(value)))
        problems.append(f"{name}: {value} is outside {low}..{high}, {clamped} is used")
        return clamped
    return float(value)


@dataclass(frozen=True)
class Settings:
    """``integrations.charging_policy`` of the configuration, checked."""
    enabled: bool = False
    reserve_pct: float = 10.0
    trip_margin: float = 2.0
    no_new_work_below_pct: float = 25.0
    top_up_below_pct: float = 60.0
    resume_at_pct: float = 50.0
    yield_at_pct: float = 80.0
    #: ``nearest`` (the shortest way) or ``first`` (the order of the configuration).
    selection: str = "nearest"
    #: ``need`` (the lowest battery first) or ``fifo`` (who waited longest).
    queue: str = "need"
    #: The engine's pose within this of the pad, standing still, is "at the
    #: charger".  The devices let go of a plug at 2 m (farm_state.PLUG_M).
    arrive_radius_m: float = 2.0
    #: A tractor that leaves a bay has left it when it is this far from the pad.
    clear_radius_m: float = 6.0
    #: Farm minutes after an operator ended a charge in which no top-up begins.
    release_hold_min: float = 30.0
    allow_field_devices: bool = False
    #: What was wrong with the configured values, in words.  Never silently used.
    problems: Tuple[str, ...] = ()

    @classmethod
    def from_mapping(cls, raw: Optional[Mapping[str, Any]], *,
                     base: Optional["Settings"] = None) -> "Settings":
        """Settings from a mapping.  With ``base``, only what ``raw`` names changes."""
        raw = dict(raw or {})
        start = base or cls()
        problems: List[str] = []
        known = {f for f in cls.__dataclass_fields__ if f != "problems"}
        for name in sorted(set(raw) - known - {"waiting"}):
            problems.append(f"{name}: not a setting of the charging policy")

        def flag(name: str) -> bool:
            value = raw.get(name, getattr(start, name))
            if not isinstance(value, bool):
                problems.append(f"{name}: {value!r} is neither true nor false, "
                                f"{getattr(start, name)} is used")
                return bool(getattr(start, name))
            return value

        def choice(name: str, allowed: Tuple[str, ...]) -> str:
            value = raw.get(name, getattr(start, name))
            if value not in allowed:
                problems.append(f"{name}: {value!r} is not one of {', '.join(allowed)}, "
                                f"{getattr(start, name)} is used")
                return str(getattr(start, name))
            return str(value)

        def number(name: str, low: float, high: float) -> float:
            return _number(raw, name, getattr(start, name), low, high, problems)

        reserve = number("reserve_pct", MIN_RESERVE_PCT, 60.0)
        no_new = number("no_new_work_below_pct", 0.0, 90.0)
        resume = number("resume_at_pct", 5.0, 100.0)
        give_up = number("yield_at_pct", 5.0, 100.0)
        if no_new and no_new < reserve:
            problems.append(f"no_new_work_below_pct {no_new} is below reserve_pct {reserve}: "
                            f"{reserve} is used")
            no_new = reserve
        # A tractor that may work again must not be sent straight back.
        floor = max(reserve, no_new) + 5.0
        if resume < floor:
            problems.append(f"resume_at_pct {resume} is not 5 above the levels at which a "
                            f"tractor is sent back: {floor} is used")
            resume = floor
        if give_up < resume:
            problems.append(f"yield_at_pct {give_up} is below resume_at_pct {resume}: "
                            f"{resume} is used")
            give_up = resume
        return cls(
            enabled=flag("enabled"), reserve_pct=reserve,
            trip_margin=number("trip_margin", 1.0, 10.0),
            no_new_work_below_pct=no_new,
            top_up_below_pct=number("top_up_below_pct", 0.0, 100.0),
            resume_at_pct=resume, yield_at_pct=give_up,
            selection=choice("selection", ("nearest", "first")),
            queue=choice("queue", ("need", "fifo")),
            arrive_radius_m=number("arrive_radius_m", 0.5, 5.0),
            clear_radius_m=number("clear_radius_m", 3.0, 30.0),
            release_hold_min=number("release_hold_min", 0.0, 24 * 60.0),
            allow_field_devices=flag("allow_field_devices"),
            problems=tuple(problems))

    @classmethod
    def from_config(cls, cfg: Mapping[str, Any]) -> "Settings":
        """From a HARVEST configuration.  ``HARVEST_AUTO_CHARGE`` (0/1) decides
        ``enabled`` when it is set."""
        raw = dict(((cfg.get("integrations") or {}).get("charging_policy")) or {})
        switch = os.environ.get("HARVEST_AUTO_CHARGE", "").strip().lower()
        if switch in ("1", "true", "yes", "on"):
            raw["enabled"] = True
        elif switch in ("0", "false", "no", "off"):
            raw["enabled"] = False
        return cls.from_mapping(raw)

    def public(self) -> Dict[str, Any]:
        out = asdict(self)
        out["problems"] = list(self.problems)
        return out


@dataclass
class Seen:
    """One tractor, as it is at this moment."""
    id: str
    soc_pct: float
    #: Where it is: the engine's measured pose, or what HARVEST believes.
    position: Optional[Point] = None
    #: ``position`` was measured by an engine in the last seconds.
    physical: bool = False
    moving: Optional[bool] = None
    #: The task the scheduler gave it.
    task: Optional[str] = None
    #: Too empty to drive or work (simulators/battery.py).
    exhausted: bool = False
    #: The engine says it cannot get on, and why.
    blocked: Optional[str] = None


@dataclass
class Decision:
    """What one look at the farm leads to."""
    #: Tractors the scheduler must not give work to now.
    withhold: Set[str] = field(default_factory=set)
    #: tractor -> why its task is taken away from it.
    interrupt: Dict[str, str] = field(default_factory=dict)
    commands: List[Command] = field(default_factory=list)
    #: What happened in this look, for the record: dicts as ``events`` keeps them.
    events: List[Dict[str, Any]] = field(default_factory=list)


@dataclass
class _Plan:
    state: str = READY
    need: Optional[str] = None
    mode: str = AUTO
    charger: Optional[str] = None            # kept for it, or the one it is on
    wanted: Optional[str] = None             # an operator named this one
    since: float = 0.0
    reason: str = ""
    asked: Optional[float] = None            # when the request was last sent
    asks: int = 0
    queued_at: Optional[float] = None
    eta: Optional[float] = None              # without an engine: when the way ends
    vacating: Optional[str] = None           # the charger it is making room at
    released: Optional[float] = None         # when its release was last sent
    releases: int = 0
    hold_until: float = 0.0
    forced: Optional[str] = None             # an operator's wish, not yet acted on
    task_taken: Optional[str] = None
    soc_pct: Optional[float] = None
    measured: Optional[Tuple[float, float]] = None   # (when, level) the fall is counted from
    drop_per_min: float = 0.0                # percent a farm minute the battery fell
    return_at_pct: Optional[float] = None
    blocked: Optional[str] = None


class ChargePolicy:
    """See the module text.  One instance per live task service; not thread-safe
    by itself (the service calls it under its own lock)."""

    def __init__(self, settings: Settings, *, chargers: Mapping[str, Point],
                 homes: Mapping[str, Point], capacity_kwh: float, driving_kwh_per_km: float,
                 speed_m_per_min: float, simulated: bool = True,
                 waiting: Optional[Mapping[str, Point]] = None):
        self.settings = settings
        #: In the order of the configuration (``selection: first`` goes by it).
        self.chargers: Dict[str, Point] = {str(k): (float(v[0]), float(v[1]))
                                           for k, v in chargers.items()}
        self.homes: Dict[str, Point] = {str(k): (float(v[0]), float(v[1]))
                                        for k, v in homes.items()}
        self.waiting: Dict[str, Point] = {**self.homes, **{
            str(k): (float(v[0]), float(v[1])) for k, v in (waiting or {}).items()}}
        self.capacity_kwh = max(1e-6, float(capacity_kwh))
        self.driving_kwh_per_km = max(0.0, float(driving_kwh_per_km))
        self.speed_m_per_min = max(1e-6, float(speed_m_per_min))
        #: The fleet is the bundled device simulator, not real field devices.
        self.simulated = bool(simulated)
        self._plans: Dict[str, _Plan] = {}
        self._t = 0.0                             # farm minutes this policy has seen
        self._clock: Optional[float] = None
        self._clock_min = 0.0
        self._seen: Dict[str, Seen] = {}
        self._occupied: Dict[str, Optional[str]] = {c: None for c in self.chargers}
        self._blocked_by: Dict[str, str] = {}
        self._events: Deque[Dict[str, Any]] = deque(maxlen=EVENTS_KEPT)
        #: What happened between two looks (a person's request): handed out
        #: with the next look, so that it reaches the record of the run too.
        self._between: List[Dict[str, Any]] = []
        self._was_active = False

    # ------------------------------------------------------------ construction --
    @classmethod
    def from_config(cls, cfg: Mapping[str, Any], *, simulated: bool = True) -> "ChargePolicy":
        """For the farm a HARVEST configuration describes (its profile applied)."""
        tractors = cfg.get("tractors") or {}
        model = tractors.get("model") or {}
        homes: Dict[str, Point] = {}
        for entry in tractors.get("fleet") or []:
            if not entry.get("enabled", True):
                continue
            place = entry.get("initial_location") or {}
            homes[str(entry["id"])] = (float(place.get("x", 50.0)), float(place.get("y", 50.0)))
        chargers: Dict[str, Point] = {}
        for entry in (cfg.get("charging") or {}).get("stations") or []:
            place = entry.get("location") or {}
            chargers[str(entry["id"])] = (float(place.get("x", 40.0)),
                                          float(place.get("y", 40.0)))
        raw = ((cfg.get("integrations") or {}).get("charging_policy")) or {}
        waiting = {str(k): (float(v[0]), float(v[1]))
                   for k, v in (raw.get("waiting") or {}).items()
                   if isinstance(v, (list, tuple)) and len(v) >= 2}
        # The way back is paid for at the rate the batteries are drained with:
        # the calibrated one when a calibration is switched on.
        from .energy_calibration import Calibration          # noqa: PLC0415
        driving = Calibration.from_model(model).driving(
            float(model.get("driving_kwh_per_km", 0.5)))
        return cls(Settings.from_config(cfg), chargers=chargers, homes=homes,
                   capacity_kwh=float(model.get("battery_capacity_kwh", 44.8)),
                   driving_kwh_per_km=driving,
                   speed_m_per_min=float(model.get("eco_speed_kmh", 10.0)) * 1000.0 / 60.0,
                   simulated=simulated, waiting=waiting)

    # ------------------------------------------------------------------ status --
    @property
    def active(self) -> bool:
        return self.inactive_reason is None

    @property
    def inactive_reason(self) -> Optional[str]:
        if not self.settings.enabled:
            return "switched off"
        if not self.chargers:
            return "no charger is configured"
        if not self.simulated and not self.settings.allow_field_devices:
            return ("the fleet is real field devices and "
                    "integrations.charging_policy.allow_field_devices is not set")
        return None

    def plan(self, tractor: str) -> _Plan:
        if tractor not in self._plans:
            self._plans[tractor] = _Plan(since=self._t)
        return self._plans[tractor]

    def reset(self) -> None:
        """A new farm day on restarted devices: nothing of the old one holds.
        What an operator set for a tractor (``manual``) stays."""
        for plan in self._plans.values():
            mode = plan.mode
            plan.__dict__.update(_Plan(since=self._t, mode=mode).__dict__)
        self._blocked_by = {}
        self._clock = None

    def _measure_fall(self, plan: _Plan, soc_pct: float) -> None:
        """Percent a farm minute the battery fell since it was last measured.
        Looks closer together than a quarter of a farm minute are one
        measurement; a longer gap than five (a restart, a pause) says nothing
        about now."""
        if plan.measured is not None:
            minutes = self._t - plan.measured[0]
            if minutes < 0.25:
                return
            plan.drop_per_min = (max(0.0, (plan.measured[1] - soc_pct) / minutes)
                                 if minutes <= 5.0 else 0.0)
        plan.measured = (self._t, soc_pct)

    def configure(self, changes: Mapping[str, Any]) -> Settings:
        """Change settings while the farm runs.  Only what is named changes, and
        nothing changes when one of the values is wrong: the answer then carries
        ``problems``, and the settings in use stay as they were."""
        wanted = Settings.from_mapping(changes, base=replace(self.settings, problems=()))
        if not wanted.problems:
            self.settings = wanted
        return wanted

    # ---------------------------------------------------------------- numbers --
    def trip_pct(self, metres: float) -> float:
        """What a way costs, in percent of the battery, with the margin."""
        kwh = max(0.0, metres) / 1000.0 * self.driving_kwh_per_km * self.settings.trip_margin
        return kwh / self.capacity_kwh * 100.0

    def _where(self, seen: Seen) -> Point:
        return seen.position or self.homes.get(seen.id) or next(iter(self.chargers.values()))

    def nearest(self, seen: Seen) -> Tuple[Optional[str], float]:
        """The nearest charger, taken or not, and the straight-line metres to it."""
        here, best, best_m = self._where(seen), None, math.inf
        for charger_id, pad in self.chargers.items():
            metres = math.hypot(pad[0] - here[0], pad[1] - here[1])
            if metres < best_m:
                best, best_m = charger_id, metres
        return best, (best_m if best else 0.0)

    def return_level(self, seen: Seen) -> float:
        """The battery level at or below which this tractor goes back now."""
        return self.settings.reserve_pct + self.trip_pct(self.nearest(seen)[1])

    # ----------------------------------------------------------------- operator --
    def operator(self, tractor: str, action: str, charger: Optional[str] = None
                 ) -> Dict[str, Any]:
        """What a person asks for one tractor: ``auto``, ``manual``, ``charge``
        (optionally at ``charger``) or ``release``.  Acted on at the next look."""
        if tractor not in self.homes:
            return {"accepted": False, "reason": f"unknown tractor {tractor!r}"}
        plan = self.plan(tractor)
        if action == MANUAL:
            if plan.state == READY and plan.mode != MANUAL:
                self._note(tractor, "manual", "set to manual by an operator")
            self._to(tractor, plan, READY, "set to manual by an operator", event="manual")
            plan.mode, plan.forced, plan.wanted = MANUAL, None, None
            return {"accepted": True, "mode": MANUAL}
        if action == AUTO:
            if plan.mode != AUTO:
                self._note(tractor, "auto", "handed back to the policy by an operator")
            plan.mode = AUTO
            return {"accepted": True, "mode": AUTO}
        if action == "charge":
            if charger is not None and charger not in self.chargers:
                return {"accepted": False, "reason": f"unknown charger {charger!r}"}
            if not self.active:
                return {"accepted": False,
                        "reason": f"the charging policy is not active: {self.inactive_reason}. "
                                  f"Use the fleet command request_charge instead"}
            if plan.mode == MANUAL:
                return {"accepted": False, "reason": f"{tractor} is in manual: set it to auto, "
                                                     f"or use the fleet command request_charge"}
            if plan.state == STRANDED:
                return {"accepted": False, "reason": (
                    f"{tractor} is empty and cannot drive to a charger. The fleet command "
                    f"request_charge charges it where it stands")}
            plan.forced, plan.wanted = "charge", charger
            return {"accepted": True, "charger": charger}
        if action == "release":
            seen = self._seen.get(tractor)
            if seen is not None and plan.mode == AUTO and self.active:
                level = self.return_level(seen)
                if seen.soc_pct <= level:
                    return {"accepted": False, "reason": (
                        f"battery {seen.soc_pct:.1f} % is at or below the return level "
                        f"{level:.1f} %: the policy would send {tractor} straight back. "
                        f"Set it to manual to decide yourself")}
            plan.forced = "release"
            return {"accepted": True}
        return {"accepted": False,
                "reason": f"unknown action {action!r} (auto, manual, charge, release)"}

    # ------------------------------------------------------------------ record --
    def _note(self, tractor: str, event: str, reason: str, charger: Optional[str] = None,
              into: Optional[Decision] = None) -> None:
        row = {"clock_min": round(self._clock_min, 1), "tractor": tractor, "event": event,
               "reason": reason, "charger": charger}
        self._events.append(row)
        if into is not None:
            into.events.append(row)
        else:
            self._between = (self._between + [row])[-EVENTS_KEPT:]

    def _to(self, tractor: str, plan: _Plan, state: str, reason: str, *,
            event: Optional[str] = None, charger: Optional[str] = None,
            into: Optional[Decision] = None) -> None:
        """Move a tractor to a state.  Whatever belonged to the old one is dropped."""
        changed = plan.state != state or plan.charger != charger
        plan.state, plan.reason, plan.charger = state, reason, charger
        plan.asked, plan.asks, plan.eta = None, 0, None
        if state != QUEUED:
            plan.queued_at = None
        if state != LEAVING:
            plan.vacating = None
        if state in (READY, STRANDED):
            plan.need = None
        if state == READY:
            plan.task_taken = None
        if changed:
            plan.since = self._t
            self._note(tractor, event or state, reason, charger, into)

    # -------------------------------------------------------------------- look --
    def decide(self, clock_min: float, tractors: Sequence[Seen],
               occupied: Mapping[str, Optional[str]]) -> Decision:
        """One look at the farm.  ``occupied``: charger -> the tractor the devices
        have on it."""
        self._advance(float(clock_min))
        out = Decision()
        out.events.extend(self._between)
        self._between = []
        self._seen = {t.id: t for t in tractors if t.id in self.homes}
        self._occupied = {c: (str(occupied[c]) if occupied.get(c) else None)
                          for c in self.chargers}
        for seen in self._seen.values():
            plan = self.plan(seen.id)
            self._measure_fall(plan, seen.soc_pct)
            plan.soc_pct, plan.blocked = seen.soc_pct, seen.blocked
            plan.return_at_pct = round(self.return_level(seen), 2)
        if not self.active:
            if self._was_active:
                for tractor, plan in self._plans.items():
                    if plan.state != READY:
                        self._to(tractor, plan, READY, "the charging policy was switched off",
                                 event="policy_off", into=out)
                    plan.forced = None
            self._was_active = False
            return out
        self._was_active = True
        ordered = [self._seen[k] for k in sorted(self._seen)]
        on = {tractor: charger for charger, tractor in self._occupied.items() if tractor}
        for seen in ordered:
            plan = self.plan(seen.id)
            if plan.mode == AUTO:
                self._reconcile(seen, plan, on.get(seen.id), out)
        for seen in ordered:
            plan = self.plan(seen.id)
            if plan.mode == AUTO:
                self._needs(seen, plan, out)
        self._allocate(ordered, out)
        for seen in ordered:
            plan = self.plan(seen.id)
            if plan.mode == AUTO:
                self._progress(seen, plan, out)
        return out

    def _advance(self, clock_min: float) -> None:
        if self._clock is not None:
            step = clock_min - self._clock
            if step < -12 * 60.0:
                step += 24 * 60.0                      # the clock went round midnight
            if 0.0 < step <= 60.0:
                self._t += step                        # anything else: a restart, no time
        self._clock = self._clock_min = clock_min

    # -- 1. what the devices say against what was planned -------------------------
    def _reconcile(self, seen: Seen, plan: _Plan, device: Optional[str],
                   out: Decision) -> None:
        tractor = seen.id
        if plan.state == CHARGING:
            if device is not None:
                plan.charger = device
            elif seen.task:
                # The devices let a full tractor go when it is given work.
                self._to(tractor, plan, READY, f"left its charger for {seen.task}", into=out)
            else:
                plan.hold_until = self._t + self.settings.release_hold_min
                self._to(tractor, plan, READY, "its charge was ended outside the policy",
                         event="released_outside", into=out)
            return
        if device is None:
            plan.released, plan.releases = None, 0
            return
        if plan.state == RETURNING and plan.asked is not None:
            self._to(tractor, plan, CHARGING, plan.reason, charger=device, into=out)
            return
        if plan.released is not None:
            return                                     # its release is on its way: _progress
        if seen.task:
            return                                     # a full tractor driving off to work
        # On a charger, and nobody here asked for it: a person did, or it was
        # there before this policy began.
        plan.need = OPERATOR
        self._to(tractor, plan, CHARGING, "a charge was asked for outside the policy",
                 event="charging_outside", charger=device, into=out)

    # -- 2. who has to charge ----------------------------------------------------------
    def _needs(self, seen: Seen, plan: _Plan, out: Decision) -> None:
        tractor, s = seen.id, self.settings
        if seen.exhausted:
            if plan.state not in (STRANDED, CHARGING):
                if seen.task:
                    out.interrupt[tractor] = "its battery is empty"
                    plan.task_taken = seen.task
                self._to(tractor, plan, STRANDED, (
                    f"battery {seen.soc_pct:.1f} % is empty and it stands where it stopped. "
                    f"The policy does not charge a tractor out in the field: ask for a charge "
                    f"(request_charge) to bring it back"), into=out)
            return
        if plan.state == STRANDED:
            self._to(tractor, plan, READY, "its battery is usable again", into=out)
        forced, plan.forced = plan.forced, None
        if forced == "release":
            self._release_for_operator(seen, plan, out)
            return
        if forced == "charge":
            plan.need = OPERATOR
            if plan.state != CHARGING:
                self._send_back(seen, plan, "an operator sent it to charge"
                                + (f" at {plan.wanted}" if plan.wanted else ""), out)
            return
        level = self.return_level(seen)
        if plan.state in (READY, LEAVING):
            charger, metres = self.nearest(seen)
            ahead = plan.drop_per_min * REACTION_MIN
            if seen.soc_pct - ahead <= level:
                plan.need = REQUIRED
                made_of = (f"reserve {s.reserve_pct:g} % + {level - s.reserve_pct:.1f} % for the "
                           f"{metres:.0f} m to {charger}")
                if seen.soc_pct <= level:
                    reason = (f"battery {seen.soc_pct:.1f} % has reached the return level "
                              f"{level:.1f} % ({made_of})")
                else:
                    reason = (f"battery {seen.soc_pct:.1f} % falls by {plan.drop_per_min:.2f} % "
                              f"a farm minute and reaches the return level {level:.1f} % within "
                              f"{REACTION_MIN:g} minutes ({made_of})")
                self._send_back(seen, plan, reason, out)
            elif (not seen.task and seen.soc_pct < s.no_new_work_below_pct
                  and self._t >= plan.hold_until):
                plan.need = REQUIRED
                self._send_back(seen, plan, (
                    f"battery {seen.soc_pct:.1f} % is below {s.no_new_work_below_pct:g} %: "
                    f"no new work before a charge"), out)
        elif plan.need == TOP_UP and plan.state in (RETURNING, CHARGING) and (
                seen.soc_pct <= level or seen.soc_pct < s.no_new_work_below_pct):
            plan.need = REQUIRED                       # what began as a top-up is needed now
            plan.reason = (f"battery {seen.soc_pct:.1f} % is low: the charge is needed, "
                           f"not a top-up any more")

    def _send_back(self, seen: Seen, plan: _Plan, reason: str, out: Decision) -> None:
        if seen.task:
            out.interrupt[seen.id] = reason
            plan.task_taken = seen.task
        if plan.state == QUEUED:
            plan.reason = reason
            return
        self._to(seen.id, plan, QUEUED, reason, event="needs_charge", into=out)
        plan.queued_at = self._t

    def _release_for_operator(self, seen: Seen, plan: _Plan, out: Decision) -> None:
        plan.hold_until = self._t + self.settings.release_hold_min
        if plan.state == CHARGING:
            out.commands.append(Command.release_charge(seen.id))
            plan.released, plan.releases = self._t, 1
        if plan.state in (CHARGING, RETURNING, QUEUED, LEAVING):
            self._to(seen.id, plan, READY, "released by an operator",
                     event="released_by_operator", into=out)

    # -- 3. who gets which charger ---------------------------------------------------------
    def _queue_order(self, tractor: str) -> Tuple[Any, ...]:
        plan, seen = self._plans[tractor], self._seen[tractor]
        first = 0 if plan.need == OPERATOR else 1
        if self.settings.queue == "fifo":
            return (first, plan.queued_at or 0.0, tractor)
        return (first, round(seen.soc_pct, 1), plan.queued_at or 0.0, tractor)

    def _standing_at(self, charger: str, apart_from: str) -> Optional[str]:
        """A tractor the engine sees standing on this pad, who is not ``apart_from``."""
        pad = self.chargers[charger]
        for other in self._seen.values():
            if other.id == apart_from or not other.physical or other.position is None:
                continue
            if math.hypot(other.position[0] - pad[0], other.position[1] - pad[1]) \
                    <= BLOCK_RADIUS_M:
                return other.id
        return None

    def _free_for(self, tractor: str) -> List[str]:
        """Chargers this tractor could have now, in the order of the configuration."""
        kept = {p.charger for t, p in self._plans.items()
                if t != tractor and p.state == RETURNING and p.charger}
        vacating = {p.vacating for t, p in self._plans.items()
                    if t != tractor and p.state == LEAVING and p.vacating}
        free = []
        for charger in self.chargers:
            if self._occupied.get(charger) not in (None, tractor):
                continue
            if charger in kept or charger in vacating:
                continue
            in_the_way = self._standing_at(charger, tractor)
            if in_the_way is not None:
                self._blocked_by[charger] = in_the_way
                continue
            free.append(charger)
        return free

    def _choose(self, seen: Seen, plan: _Plan, free: List[str]) -> Optional[str]:
        if plan.wanted:
            return plan.wanted if plan.wanted in free else None
        if not free:
            return None
        if self.settings.selection == "first":
            return free[0]
        here = self._where(seen)
        return min(free, key=lambda c: (round(math.hypot(
            self.chargers[c][0] - here[0], self.chargers[c][1] - here[1]), 1),
            list(self.chargers).index(c)))

    def _allocate(self, ordered: Sequence[Seen], out: Decision) -> None:
        self._blocked_by = {}
        waiting = sorted((s.id for s in ordered if self._plans[s.id].state == QUEUED
                          and self._plans[s.id].mode == AUTO), key=self._queue_order)
        still: List[str] = []
        for tractor in waiting:
            seen, plan = self._seen[tractor], self._plans[tractor]
            charger = self._choose(seen, plan, self._free_for(tractor))
            if charger is None:
                still.append(tractor)
                continue
            self._to(tractor, plan, RETURNING, plan.reason, charger=charger, into=out)
        if not still:
            self._top_ups(ordered, out)
            return
        # Somebody waits.  Chargers that are being left come free by themselves;
        # for the others who wait, somebody has to give one up.
        coming = sum(1 for p in self._plans.values() if p.state == LEAVING and p.vacating)
        for tractor in still[coming:]:
            if not self._make_room(tractor, out):
                break

    def _make_room(self, waiting: str, out: Decision) -> bool:
        s, needy = self.settings, self._seen[waiting]
        wanted = self._plans[waiting].wanted
        # A charger nobody is on, with an idle tractor standing on its pad.
        for charger, in_the_way in sorted(self._blocked_by.items()):
            plan, seen = self._plans.get(in_the_way), self._seen.get(in_the_way)
            if wanted and charger != wanted:
                continue
            if (plan is None or seen is None or plan.mode != AUTO or plan.state != READY
                    or seen.task or seen.exhausted):
                continue
            self._to(in_the_way, plan, LEAVING,
                     f"makes room at {charger} for {waiting}", into=out)
            plan.vacating = charger
            return True
        best: Optional[Tuple[float, str]] = None
        for tractor, plan in self._plans.items():
            seen = self._seen.get(tractor)
            if (seen is None or plan.state != CHARGING or plan.mode != AUTO
                    or plan.released is not None or not plan.charger):
                continue
            if wanted and plan.charger != wanted:
                continue
            if plan.need == OPERATOR and seen.soc_pct < FULL_PCT:
                continue                               # a person put it there
            gives = seen.soc_pct >= s.yield_at_pct or (
                plan.need == TOP_UP and seen.soc_pct >= needy.soc_pct + GIVE_WAY_GAP_PCT)
            if gives and (best is None or seen.soc_pct > best[0]):
                best = (seen.soc_pct, tractor)
        if best is None:
            return False
        tractor = best[1]
        plan, charger = self._plans[tractor], self._plans[tractor].charger
        out.commands.append(Command.release_charge(tractor))
        self._to(tractor, plan, LEAVING,
                 f"gives {charger} up at {best[0]:.1f} % for {waiting} "
                 f"({needy.soc_pct:.1f} %)", event="yields", into=out)
        plan.vacating, plan.released, plan.releases = charger, self._t, 1
        return True

    def _top_ups(self, ordered: Sequence[Seen], out: Decision) -> None:
        s = self.settings
        if s.top_up_below_pct <= 0.0:
            return
        idle = [seen for seen in ordered
                if self._plans[seen.id].state == READY and self._plans[seen.id].mode == AUTO
                and not seen.task and not seen.exhausted
                and seen.soc_pct < s.top_up_below_pct
                and self._t >= self._plans[seen.id].hold_until]
        for seen in sorted(idle, key=lambda x: (round(x.soc_pct, 1), x.id)):
            plan = self._plans[seen.id]
            charger = self._choose(seen, plan, self._free_for(seen.id))
            if charger is None:
                continue
            plan.need = TOP_UP
            self._to(seen.id, plan, RETURNING, (
                f"nothing to do and battery {seen.soc_pct:.1f} % is below "
                f"{s.top_up_below_pct:g} %: tops up at {charger}"),
                event="top_up", charger=charger, into=out)

    # -- 4. the way there, the charge, the way out --------------------------------------
    def _progress(self, seen: Seen, plan: _Plan, out: Decision) -> None:
        tractor, s = seen.id, self.settings
        here = self._where(seen)
        if plan.state == RETURNING:
            charger = plan.charger or ""
            pad = self.chargers.get(charger) or here
            taken_by = self._occupied.get(charger, "nobody knows that charger")
            if taken_by not in (None, tractor):
                need, taken = plan.need, plan.task_taken
                self._to(tractor, plan, QUEUED if need != TOP_UP else READY,
                         f"{charger} was taken by {taken_by}", event="charger_taken", into=out)
                if need != TOP_UP:
                    plan.need, plan.task_taken, plan.queued_at = need, taken, self._t
                return
            if plan.need == TOP_UP and seen.task:
                self._to(tractor, plan, READY, f"was given {seen.task} before its top-up",
                         into=out)
                return
            metres = math.hypot(pad[0] - here[0], pad[1] - here[1])
            if plan.asked is None:
                if seen.physical:
                    there = metres <= s.arrive_radius_m and not seen.moving
                else:
                    if plan.eta is None:
                        plan.eta = self._t + metres / self.speed_m_per_min
                    there = self._t >= plan.eta
                if there:
                    out.commands.append(Command.request_charge(tractor, charger))
                    plan.asked, plan.asks = self._t, 1
                    self._note(tractor, "asks_for_charge", f"stands at {charger}", charger, out)
            elif self._t - plan.asked > PATIENCE_MIN:
                # The devices do not show it yet: said again, as often as it takes.
                out.commands.append(Command.request_charge(tractor, charger))
                plan.asked, plan.asks = self._t, plan.asks + 1
            if plan.need != TOP_UP:
                out.withhold.add(tractor)
        elif plan.state == QUEUED:
            out.withhold.add(tractor)
        elif plan.state == CHARGING:
            if seen.task:
                # The scheduler took it (it may: it is charged enough).
                out.commands.append(Command.release_charge(tractor))
                self._to(tractor, plan, READY, f"ends its charge for {seen.task}",
                         event="released_for_work", into=out)
                plan.released, plan.releases = self._t, 1
                return
            if plan.need == OPERATOR and seen.soc_pct >= FULL_PCT:
                plan.need = None                       # what the person wanted is done
            if (plan.need == REQUIRED and seen.soc_pct < s.resume_at_pct) or (
                    plan.need == OPERATOR):
                out.withhold.add(tractor)
        elif plan.state == LEAVING:
            if seen.task:
                self._to(tractor, plan, READY, f"was given {seen.task}", into=out)
            else:
                place = self.waiting.get(tractor, here)
                if seen.physical:
                    parked = (math.hypot(place[0] - here[0], place[1] - here[1])
                              <= s.arrive_radius_m and not seen.moving)
                    if plan.vacating:
                        pad = self.chargers[plan.vacating]
                        if parked or math.hypot(pad[0] - here[0],
                                                pad[1] - here[1]) >= s.clear_radius_m:
                            plan.vacating = None
                else:
                    parked = self._t - plan.since >= LEAVE_MIN
                    if parked:
                        plan.vacating = None
                if parked:
                    self._to(tractor, plan, READY, "stands at its waiting place", into=out)
        elif plan.state == STRANDED:
            out.withhold.add(tractor)
        # A release that the devices do not show yet is said again; after three
        # times somebody else wants that charge, and it is theirs.
        if plan.released is not None and plan.state != CHARGING:
            if self._occupied_by(tractor) is None:
                plan.released, plan.releases = None, 0
            elif self._t - plan.released > PATIENCE_MIN:
                if plan.releases >= 3:
                    plan.released, plan.releases = None, 0
                else:
                    out.commands.append(Command.release_charge(tractor))
                    plan.released, plan.releases = self._t, plan.releases + 1

    def _occupied_by(self, tractor: str) -> Optional[str]:
        return next((c for c, t in self._occupied.items() if t == tractor), None)

    # ----------------------------------------------------------------- outputs --
    def goals(self) -> Dict[str, Dict[str, Any]]:
        """Where the policy wants each tractor that it is moving: for the goal
        builder (simulators/isaac/contract.py).  Only tractors on their way to a
        charger, waiting for one, or making room."""
        out: Dict[str, Dict[str, Any]] = {}
        if not self.active:
            return out
        for tractor, plan in self._plans.items():
            if plan.mode != AUTO:
                continue
            if plan.state == RETURNING and plan.charger in self.chargers:
                pad = self.chargers[plan.charger]
                out[tractor] = {"state": RETURNING, "charger": plan.charger,
                                "target": [pad[0], pad[1]], "reason": plan.reason}
            elif plan.state in (QUEUED, LEAVING) and tractor in self.waiting:
                place = self.waiting[tractor]
                out[tractor] = {"state": plan.state, "charger": None,
                                "target": [place[0], place[1]], "reason": plan.reason}
        return out

    def waits(self) -> Dict[str, Dict[str, Any]]:
        """Tractors that stand still on purpose, and why: so that nobody takes a
        tractor that waits for a charger for one that is stuck."""
        out: Dict[str, Dict[str, Any]] = {}
        for tractor, plan in self._plans.items():
            if plan.state == QUEUED:
                out[tractor] = {"intent": "waiting", "wait_reason": "charger_queue",
                                "detail": plan.reason}
            elif plan.state == CHARGING:
                out[tractor] = {"intent": "charging", "wait_reason": "charging",
                                "detail": plan.reason}
            elif plan.state == STRANDED:
                out[tractor] = {"intent": "stopped", "wait_reason": "battery_empty",
                                "detail": plan.reason}
        return out

    def plans(self) -> Dict[str, Dict[str, Any]]:
        """Every tractor's state in the policy, for intent.py: what it is meant
        to do as far as charging goes.  ``left_min`` is there only where the
        policy itself has set an end to a wait: a request for charge is repeated
        when the devices have not answered it within PATIENCE_MIN."""
        out: Dict[str, Dict[str, Any]] = {}
        if not self.active:
            return out
        for tractor, plan in self._plans.items():
            row: Dict[str, Any] = {"state": plan.state, "mode": plan.mode,
                                   "asked": plan.asked is not None}
            if plan.state == RETURNING and plan.asked is not None:
                row["left_min"] = max(0.0, PATIENCE_MIN - (self._t - plan.asked))
            # Where the policy sent it (as in goals()): intent.py judges "arrived"
            # against this place, not against the goal an engine still drives to.
            if plan.state == RETURNING and plan.charger in self.chargers:
                row["target"] = [self.chargers[plan.charger][0], self.chargers[plan.charger][1]]
            elif plan.state in (QUEUED, LEAVING) and tractor in self.waiting:
                row["target"] = [self.waiting[tractor][0], self.waiting[tractor][1]]
            out[tractor] = row
        return out

    def document(self) -> Dict[str, Any]:
        """Everything about the policy, for ``GET /api/charging`` and the pages."""
        waiting = sorted((t for t, p in self._plans.items()
                          if p.state == QUEUED and t in self._seen), key=self._queue_order)
        tractors: Dict[str, Any] = {}
        for tractor in sorted(self._plans):
            plan = self._plans[tractor]
            tractors[tractor] = {
                "state": plan.state, "mode": plan.mode, "need": plan.need,
                "charger": plan.charger, "reason": plan.reason or None,
                "soc_pct": None if plan.soc_pct is None else round(plan.soc_pct, 2),
                "return_at_pct": plan.return_at_pct,
                "falling_pct_per_min": round(plan.drop_per_min, 3),
                "since_min": round(self._t - plan.since, 1),
                "queue_position": waiting.index(tractor) + 1 if tractor in waiting else None,
                "task_taken": plan.task_taken,
                "blocked": plan.blocked,
            }
        chargers: Dict[str, Any] = {}
        for charger in self.chargers:
            kept = next((t for t, p in self._plans.items()
                         if p.state == RETURNING and p.charger == charger), None)
            vacating = next((t for t, p in self._plans.items()
                             if p.state == LEAVING and p.vacating == charger), None)
            chargers[charger] = {
                "occupied_by": self._occupied.get(charger), "kept_for": kept,
                "being_left_by": vacating, "blocked_by": self._blocked_by.get(charger)}
        return {
            "schema": SCHEMA,
            "enabled": self.settings.enabled,
            "active": self.active,
            "inactive_reason": self.inactive_reason,
            "simulated_fleet": self.simulated,
            "settings": self.settings.public(),
            "clock_min": round(self._clock_min, 1),
            "tractors": tractors,
            "chargers": chargers,
            "queue": waiting,
            "events": list(self._events),
        }


def seen_from(tractor_id: str, soc_pct: float, *, position: Optional[Sequence[float]],
              report: Optional[Mapping[str, Any]], task: Optional[str],
              exhausted: bool) -> Seen:
    """A :class:`Seen` from what the task service has: the device's level, the
    engine's report (when there is a fresh one) and the scheduler's task."""
    pose = (report or {}).get("pose")
    physical = bool(pose) and len(pose) >= 2
    if physical:
        position = (float(pose[0]), float(pose[1]))
    moving: Optional[bool] = None
    if report:
        if isinstance(report.get("moving"), bool):
            moving = report["moving"]
        elif isinstance(report.get("speed_mps"), (int, float)):
            moving = abs(float(report["speed_mps"])) > 0.1
    blocked = None
    if report and report.get("blocked"):
        blocked = str(report.get("blocked_reason") or "blocked")
    return Seen(id=tractor_id, soc_pct=float(soc_pct),
                position=(float(position[0]), float(position[1])) if position else None,
                physical=physical, moving=moving, task=task,
                exhausted=bool(exhausted), blocked=blocked)


__all__ = ["AUTO", "CHARGING", "ChargePolicy", "Decision", "EVENTS", "LEAVING", "MANUAL",
           "OPERATOR", "QUEUED", "REACTION_MIN", "READY", "REQUIRED", "RETURNING", "SCHEMA",
           "STATES", "STRANDED", "Seen", "Settings", "TOP_UP", "seen_from"]
