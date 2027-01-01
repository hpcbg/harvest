"""Alerts that explain themselves.

A RULE looks at what a run has reported and says, for each asset, whether its
condition holds, does not hold, or cannot be judged (an input is missing or
old).  The ENGINE does everything else, the same way for every rule:

* persistence -- a condition must hold for ``hold`` before it is an alert;
* recovery    -- it must be gone for ``clear`` before the alert is resolved;
* coalescing  -- the same condition coming back within ``rejoin`` continues the
  alert it left, with one more occurrence, instead of raising another;
* identity    -- the alert's id follows from run, rule, asset and the moment it
  began, so the same data give the same alert, also after a restart;
* missing data opens nothing and resolves nothing.

Conditions of the farm are timed on the run's own farm clock, so a rule means
the same in a 24-minute simulated day and on a real one; engine motion and the
services are timed in real seconds, because that is the clock they run on.

An alert is a statement for a person.  Nothing here can send a command, and
nothing listens to alerts to change charging, routes or a simulation.

New rules: subclass :class:`Rule`, add an instance to :data:`RULES`.  A rule
that infers instead of checking a limit sets ``method = "statistical"`` and is
shown apart from confirmed violations.
"""
from __future__ import annotations

import json
import statistics
import time
import uuid
from collections import defaultdict, deque
from dataclasses import dataclass, field, replace
from typing import Any, Deque, Dict, Iterable, List, Optional, Sequence, Tuple

from .baselines import DELAY_METRICS, FLOOR_KW, MIN_TRIP_M, Baseline, Baselines
from .energy import CHANGE_PCT, Flows, Model, model_of
from .ingest import Observation, Result
from .store import HistoryStore

SEVERITIES = ("critical", "warning", "info")
_NAMESPACE = uuid.UUID("5e0a1c1e-6c0a-4c5e-9d3c-7f1b0c7a4a11")

#: Slower than this is standing still (as in summary.py).
MOVING_MPS = 0.05
#: Observations further apart than this belong to different mirror cycles.
_CYCLE_MS = 700
#: Open alerts are rewritten at most this often while nothing but time passes.
_REFRESH_MS = 5_000
#: The whole record of an event too large for one ROS 2 message comes over HTTP
#: within a few seconds; only after this long is its outline worth a word.
OUTLINE_WAIT_MS = 30_000


@dataclass(frozen=True)
class Limit:
    """One configurable number of a rule."""
    default: float
    unit: str
    low: float
    high: float
    text: str


@dataclass
class Finding:
    """What a rule says about one asset at one moment."""
    asset_id: str
    active: Optional[bool]                      # None: cannot be judged now
    title: str = ""
    detail: str = ""
    observed: Dict[str, Any] = field(default_factory=dict)
    threshold: Dict[str, Any] = field(default_factory=dict)
    context: Dict[str, Any] = field(default_factory=dict)
    related: Sequence[str] = ()                 # every asset it concerns
    score: float = 0.0                          # the larger, the worse
    since: Optional[Tuple[int, Optional[float]]] = None     # when it began, if known
    severity: Optional[str] = None              # instead of the rule's own
    version: Optional[int] = None               # of the rule, if an earlier reading applies


def duration(seconds: float) -> str:
    """``45 seconds``, ``12 minutes``, ``3 h 20 min``: as long as it matters."""
    if seconds < 120:
        return f"{seconds:.0f} seconds"
    minutes = int(seconds // 60)
    return f"{minutes} minutes" if minutes < 120 else f"{minutes // 60} h {minutes % 60:02d} min"


def reading(metric: str, value: Any, unit: Optional[str]) -> Dict[str, Any]:
    return {"metric": metric, "value": value, "unit": unit}


class RunView:
    """The newest of everything one run has reported."""

    def __init__(self, run: Dict[str, Any]):
        self.run = run
        self.run_id: str = run["run_id"]
        self.config: Dict[str, Any] = json.loads(run["config"]) if run.get("config") else {}
        self.latest: Dict[Tuple[str, str], Observation] = {}
        #: (metric, asset) -> receipt time of the last NEW observation.  Ages are
        #: taken from receipt, so that two computers' clocks need not agree.
        self.received: Dict[Tuple[str, str], int] = {}
        self.received_any = 0
        self.now_ms = 0
        self.now_farm: Optional[float] = None
        #: What a rule remembers between cycles (by rule id).  Forgotten after a
        #: pause or an outage: time nobody watched is no evidence of anything.
        self.memory: Dict[str, Dict[str, Any]] = defaultdict(dict)
        #: When the way all readings share was last found silent.  Not in
        #: ``memory``: that is evidence about equipment, and a gap ends it.
        self.way_silent_ms = 0
        #: Group of devices -> when all of them were last found silent together.
        self.silent_together: Dict[str, int] = {}
        #: Assets on which the rule being judged is waiting or has an open alert.
        self.tracked: frozenset = frozenset()
        self.missed: Dict[str, Dict[str, Any]] = {}
        #: Devices that HARVEST itself reports as not answering -> since when.
        self.unreachable: Dict[str, int] = {}
        #: (metric, asset) -> how long its newest reading took to arrive, in ms;
        #: and the last few of them, for what is usual now.
        self.delay: Dict[Tuple[str, str], int] = {}
        self.delays: Dict[Tuple[str, str], Deque[int]] = {}
        #: What is usual on this farm, from earlier days (baselines.py); the
        #: engine sets it.  None: no statistical rule can be judged.
        self.baselines: Any = None

    @property
    def active(self) -> bool:
        return self.run["state"] == "active"

    @property
    def farm_clock(self) -> bool:
        return self.run["time_base"] == "farm"

    @property
    def stale_ms(self) -> int:
        """How old an input may be, next to the newest one, to be judged with."""
        return int(max(6.0, 3.0 * float(self.run.get("mirror_period_s") or 2.0)) * 1000)

    def take(self, seen: Observation, received_ms: int) -> None:
        self.latest[(seen.metric, seen.asset_id)] = seen
        self.received[(seen.metric, seen.asset_id)] = received_ms
        self.delay[(seen.metric, seen.asset_id)] = received_ms - seen.ms
        self.delays.setdefault((seen.metric, seen.asset_id), deque(maxlen=15)).append(
            received_ms - seen.ms)
        self.received_any = max(self.received_any, received_ms)
        if self.now_ms and seen.ms - self.now_ms > self.stale_ms:
            self.memory.clear()
        self.now_ms = max(self.now_ms, seen.ms)
        if seen.farm is not None and (self.now_farm is None or seen.farm > self.now_farm):
            self.now_farm = seen.farm

    def get(self, metric: str, asset: str = "grid") -> Optional[Observation]:
        """The newest reading, unless it is too old to go with the others."""
        seen = self.latest.get((metric, asset))
        return seen if seen is not None and self.now_ms - seen.ms <= self.stale_ms else None

    def value(self, metric: str, asset: str = "grid", default: Any = None) -> Any:
        seen = self.get(metric, asset)
        return seen.value if seen is not None else default

    def together(self, *seen: Observation) -> bool:
        """Whether readings of different devices describe the same moment.

        What was missed during an outage is delivered afterwards device by device:
        a tractor that has just begun to charge must not be held against what its
        charger said some seconds earlier.
        """
        stamps = [s.ms for s in seen]
        return max(stamps) - min(stamps) <= 2500.0 * float(self.run.get("mirror_period_s") or 2.0)

    def assets(self, metric: str) -> List[str]:
        return sorted(asset for name, asset in self.latest if name == metric)

    def remember(self, rule: str, asset: str) -> Dict[str, Any]:
        return self.memory[rule].setdefault(asset, {})

    def charger_of(self, tractor: str) -> Optional[str]:
        return next((c for c in self.assets("charger.occupied_by")
                     if self.value("charger.occupied_by", c) == tractor), None)

    def reported(self, metric: str, asset: str = "grid") -> bool:
        """Whether this run has ever carried the reading.  One that came before
        and is late now is a gap; one that never came is not part of the source."""
        return (metric, asset) in self.latest


#: The places where alerts are shown: what happened on the farm, whether the
#: services talk to each other, and whether the readings can be trusted.
ANALYTICS, COMMUNICATION, DATA_QUALITY = "analytics", "communication", "data_quality"
DESTINATIONS = (ANALYTICS, COMMUNICATION, DATA_QUALITY)
_SHOWN_IN = {"operational": ANALYTICS, "service": COMMUNICATION, "quality": DATA_QUALITY}


class Rule:
    """One condition worth telling somebody about."""
    id = ""
    version = 1
    category = "operational"                    # operational | quality | service
    #: The place of its alerts, where the category alone would name another one.
    shown_in: Optional[str] = None
    #: Whether the stored readings must be read with care because of it.
    casts_doubt = False
    severity = "warning"
    method = "rule"                             # rule | statistical
    #: Not yet proven on faults that really happened: said wherever it is shown.
    experimental = False
    clock = "farm"                              # hold/clear/rejoin: farm minutes | wall seconds
    trigger = "observation"                     # judged per mirror cycle | per "second"
    scope = "run"                               # run | service (belongs to no run)
    title = ""
    meaning = ""
    causes: Tuple[str, ...] = ()
    checks: Tuple[str, ...] = ()
    #: The stored readings a verdict rests on, for whoever wants to look at them.
    metrics: Tuple[str, ...] = ()
    limits: Dict[str, Limit] = {}
    #: What an alert of an earlier version meant, where that differs.  Stored
    #: alerts keep the explanation of their time.
    earlier: Dict[int, Dict[str, Any]] = {}

    def explain(self, version: Optional[int] = None) -> Dict[str, Any]:
        texts = {"title": self.title, "meaning": self.meaning, "causes": self.causes,
                 "checks": self.checks, "metrics": self.metrics,
                 **self.earlier.get(self.version if version is None else version, {})}
        return {k: list(v) if isinstance(v, tuple) else v for k, v in texts.items()}

    def applies(self, view: RunView) -> bool:
        return view.farm_clock

    def judge(self, view: Optional[RunView], limit: Dict[str, float],
              status: Dict[str, Any]) -> Iterable[Finding]:
        raise NotImplementedError

    def describe(self, limits: Optional[Dict[str, float]] = None, severity: Optional[str] = None,
                 enabled: bool = True) -> Dict[str, Any]:
        values = limits or {k: v.default for k, v in self.limits.items()}
        return {"id": self.id, "version": self.version, "category": self.category,
                "destination": destination(self.id, self.category),
                "severity": severity or self.severity, "method": self.method, "clock": self.clock,
                "experimental": self.experimental, "enabled": enabled, **self.explain(),
                "limits": {k: {"value": values[k], "unit": v.unit, "text": v.text}
                           for k, v in self.limits.items()}}


def _timing(hold: float, clear: float, rejoin: float, unit: str) -> Dict[str, Limit]:
    return {"hold": Limit(hold, unit, 0, 10_000, "how long it must last to become an alert"),
            "clear": Limit(clear, unit, 0, 10_000, "how long it must be gone to be resolved"),
            "rejoin": Limit(rejoin, unit, 0, 10_000,
                            "coming back within this continues the same alert")}


def name_of(asset: str) -> str:
    """``tractor_2`` -> ``Tractor 2``.  A ROS 2 topic keeps its spelling."""
    return asset if asset.startswith("/") else asset.replace("_", " ").capitalize()


def _listed(names: Sequence[str], most: int = 4) -> str:
    shown = [name_of(n) for n in names[:most]]
    rest = len(names) - len(shown)
    return ", ".join(shown) + (f" and {rest} more" if rest > 0 else "")


# --------------------------------------------------------------------------- #
#  The farm
# --------------------------------------------------------------------------- #
class GridOverCap(Rule):
    id, title = "grid.over_cap", "Grid import above the cap"
    meaning = "The meter measured more import than the farm's configured grid cap allows."
    causes = ("Loads or chargers started together.", "The cap in the profile is lower than the "
              "farm's real connection.", "Load management is off or too slow.")
    checks = ("Compare load and charger power at the time of the peak.",
              "Check the grid cap in the farm profile.")
    metrics = ("grid.draw_kw", "grid.cap_kw", "charger.power_kw")
    limits = {"tolerance_kw": Limit(0.2, "kW", 0, 100, "import above the cap that is still "
                                                       "rounding (the meter reads in 0.1 kW)"),
              **_timing(2, 3, 15, "farm min")}

    def judge(self, view, limit, status):
        draw, cap = view.value("grid.draw_kw"), view.value("grid.cap_kw")
        if draw is None or cap is None or view.value("grid.off_grid") is None:
            return [Finding("grid", None)]
        over = draw - cap
        if view.value("grid.off_grid") or cap <= 0:
            return [Finding("grid", False)]
        # Once above, it is over only when the import is back at the cap.
        inside = over <= (0 if "grid" in view.tracked else limit["tolerance_kw"])
        return [Finding(
            "grid", not inside, f"Grid import is {draw:g} kW, above the {cap:g} kW cap",
            f"{over:.1f} kW more than the configured cap.",
            reading("grid.draw_kw", draw, "kW"), reading("grid.cap_kw", cap, "kW"),
            {"chargers_kw": round(sum(view.value("charger.power_kw", c, 0.0)
                                      for c in view.assets("charger.power_kw")), 1),
             "loads_kw": round(sum(view.value("load.power_kw", a, 0.0)
                                   for a in view.assets("load.power_kw")), 1)}, score=over)]


class OffgridImport(Rule):
    id, title = "grid.offgrid_import", "Grid import on an off-grid farm"
    severity = "critical"
    meaning = ("The active farm has no grid connection, yet the meter measured import. "
               "Demand the farm could not serve is reported separately and is not a fault.")
    causes = ("The wrong farm profile is active.", "The meter is wired or scaled wrongly.")
    checks = ("Check which farm profile is active.", "Compare the meter with PV output and storage.")
    metrics = ("grid.draw_kw", "grid.off_grid", "grid.pv_kw", "grid.unmet_kw")
    limits = {"import_kw": Limit(0.3, "kW", 0, 100, "import that is no longer meter noise"),
              **_timing(3, 3, 15, "farm min")}

    def judge(self, view, limit, status):
        draw, island = view.value("grid.draw_kw"), view.value("grid.off_grid")
        if draw is None or island is None:
            return [Finding("grid", None)]
        return [Finding(
            "grid", bool(island) and draw > limit["import_kw"],
            f"{draw:g} kW imported on an off-grid farm", "This profile has no grid connection.",
            reading("grid.draw_kw", draw, "kW"),
            {"value": limit["import_kw"], "unit": "kW", "meaning": "meter noise"},
            {"pv_kw": view.value("grid.pv_kw"), "unserved_kw": view.value("grid.unmet_kw")},
            score=draw)]


#: A charger's level that delivers nothing on purpose (tariff delay, operator).
_LEVEL_OFF = ("off", "0", "l0")


def charging_explained(view: RunView, floor_kw: float, full_pct: float = 99.5
                       ) -> List[Dict[str, Any]]:
    """Why each occupied charger delivers what it delivers, in one word, from
    readings alone.  ``unknown`` where a reading that would decide it is missing:
    nothing is assumed in its place."""
    held = view.value("grid.unmet_charging_kw")
    rows: List[Dict[str, Any]] = []
    for charger in view.assets("charger.occupied_by"):
        tractor = view.value("charger.occupied_by", charger)
        if tractor in (None, "none"):
            continue
        power, level = (view.value(m, charger) for m in ("charger.power_kw", "charger.level"))
        asking, soc = (view.value(m, str(tractor)) for m in ("tractor.charging",
                                                             "tractor.soc_pct"))
        if power is None or level is None or asking is None:
            why = "unknown"
        elif power < -floor_kw:
            why = "feeding_the_farm"
        elif power > floor_kw:
            why = "reduced_by_supply" if held is not None and held > floor_kw else "delivering"
        elif not asking:
            why = "not_asking"
        elif str(level).lower() in _LEVEL_OFF:
            why = "switched_off"
        elif soc is not None and soc >= full_pct:
            why = "battery_full"
        elif held is None:
            why = "unknown"
        else:
            why = "held_back_by_supply" if held > floor_kw else "no_delivery"
        rows.append({"charger": charger, "tractor": str(tractor), "power_kw": power,
                     "rated_kw": (view.config.get("chargers") or {}).get(charger),
                     "level": level, "soc_pct": soc, "why": why})
    return rows


class ChargingNoDelivery(Rule):
    id, title, severity = "charging.no_delivery", "Charging without delivery", "critical"
    version = 2
    meaning = ("A tractor is connected and asking for charge and the charger is switched on, but "
               "no power is delivered, and the supply does not report that it holds charging "
               "back. A source that does not report the supply's state at all cannot rule that "
               "out: its alert is a warning and says so.")
    earlier = {1: {"meaning": (
        "A tractor is connected and asking for charge, the charger is switched on and the "
        "supply is not limited, but no power is delivered.")}}
    causes = ("The charger has a fault or tripped its protection.",
              "The plug or cable makes no contact.", "The tractor's battery refuses the charge.")
    checks = ("Look at the charger's status lights and breaker.",
              "Unplug and reconnect the tractor.", "Try the other charger.")
    metrics = ("charger.power_kw", "charger.occupied_by", "charger.level", "tractor.charging",
               "tractor.soc_pct", "grid.unmet_charging_kw")
    limits = {"power_kw": Limit(0.05, "kW", 0, 10, "below this nothing is delivered"),
              "full_pct": Limit(99.5, "%", 50, 100, "a battery this full needs nothing"),
              **_timing(5, 3, 20, "farm min")}

    def judge(self, view, limit, status):
        for charger in view.assets("charger.occupied_by"):
            tractor = view.value("charger.occupied_by", charger)
            asking = view.get("tractor.charging", tractor) if tractor not in (None, "none") \
                else None
            if tractor is None or (asking is None and tractor != "none"):
                yield Finding(charger, None)
                continue
            if asking is None or not asking.value:
                yield Finding(charger, False)
                continue
            given, level = view.get("charger.power_kw", charger), view.value("charger.level", charger)
            soc = view.value("tractor.soc_pct", tractor)
            held_back, unserved = (view.value(m) for m in ("grid.unmet_charging_kw",
                                                           "grid.unmet_kw"))
            if given is None or level is None or soc is None or not view.together(asking, given):
                yield Finding(charger, None)
                continue
            power = given.value
            # Nothing is delivered on purpose: a full battery, a charger switched
            # off (tariff delay, operator).
            on_purpose = soc >= limit["full_pct"] or str(level).lower() in _LEVEL_OFF
            supply = {"grid.unmet_charging_kw": held_back, "grid.unmet_kw": unserved}
            # What the supply does not say is not known -- and is never read as
            # "nothing is held back".
            unsaid = sorted(m for m, v in supply.items() if v is None)
            if power < limit["power_kw"] and not on_purpose:
                if any(v is not None and v > limit["power_kw"] for v in supply.values()):
                    # The supply has nothing left to give: a charger that gets no
                    # share looks like a dead one.  That is no fault -- and no
                    # recovery of one that was found before
                    # (charging.supply_limited tells it).
                    yield Finding(charger, None)
                    continue
                if any(view.reported(m) for m in unsaid):
                    # It was reported before and is late now: a gap proves nothing.
                    yield Finding(charger, None)
                    continue
            rated = (view.config.get("chargers") or {}).get(charger)
            yield Finding(
                charger, power < limit["power_kw"] and not on_purpose,
                f"{name_of(charger)} delivers nothing to {name_of(tractor)}",
                f"{name_of(tractor)} is connected at {soc:g} % and asks for charge. The charger "
                f"is set to {str(level).lower()}"
                + (". Whether the supply holds charging back is not reported by this source."
                   if unsaid else " and the supply is not limited."),
                reading("charger.power_kw", power, "kW"),
                {"value": limit["power_kw"], "unit": "kW", "meaning": "least delivery expected"},
                {"tractor": tractor, "soc_pct": soc, "level": level, "rated_kw": rated,
                 "supply_held_back_kw": held_back, "unserved_kw": unserved,
                 "supply_not_reported": unsaid},
                related=(charger, tractor), severity="warning" if unsaid else None)


class ChargingSupplyLimited(Rule):
    id, title, severity = "charging.supply_limited", "Charging is held back by the supply", "info"
    meaning = ("Tractors ask for more charging power than the farm's supply can give: the grid "
               "cap or, without a grid, the PV output and the stationary battery leave less than "
               "the chargers would deliver. The supply holds charging back on purpose. Nothing is "
               "broken; the charge takes longer.")
    causes = ("Several tractors charge at the same time under the grid cap.",
              "Other loads take most of what the connection allows.",
              "An off-grid farm has little PV output and an empty stationary battery.")
    checks = ("No repair is needed: expect the charge to take longer.",
              "If it happens every day, move charging or loads to hours with more supply.")
    metrics = ("grid.unmet_charging_kw", "charger.power_kw", "charger.level", "tractor.charging",
               "grid.draw_kw", "grid.cap_kw", "grid.pv_kw", "storage.soc_pct")
    limits = {"held_kw": Limit(0.5, "kW", 0.05, 1000, "held-back charging power worth telling"),
              "floor_kw": Limit(0.05, "kW", 0, 10, "below this nothing is delivered"),
              **_timing(10, 5, 30, "farm min")}

    def judge(self, view, limit, status):
        held = view.get("grid.unmet_charging_kw")
        if held is None:
            return [Finding("grid", None)]                  # not reported: nothing is claimed
        rows = charging_explained(view, limit["floor_kw"])
        short = [r for r in rows if r["why"] in ("held_back_by_supply", "reduced_by_supply")]
        draw, cap, pv, island, storage = (view.value(m) for m in (
            "grid.draw_kw", "grid.cap_kw", "grid.pv_kw", "grid.off_grid", "storage.soc_pct"))
        why = []
        if island:
            why.append("The farm has no grid connection"
                       + (f"; PV gives {pv:g} kW" if pv is not None else "")
                       + (f", the stationary battery is at {storage:g} %" if storage is not None
                          else "") + ".")
        elif draw is not None and cap is not None:
            why.append(f"The grid connection carries {draw:g} of the {cap:g} kW it may.")
        if short:
            why.append("Affected: " + ", ".join(
                f"{name_of(r['charger'])} ({name_of(r['tractor'])}, {r['power_kw']:g} kW"
                + (f" of {r['rated_kw']:g}" if r["rated_kw"] else "") + ")" for r in short[:4])
                + ".")
        return [Finding(
            "grid", held.value >= limit["held_kw"],
            f"{held.value:g} kW of charging is held back by the supply",
            " ".join(why) or "The supply reports it; the chargers' own readings are missing.",
            reading("grid.unmet_charging_kw", held.value, "kW"),
            {"value": limit["held_kw"], "unit": "kW", "meaning": "worth telling from"},
            {"chargers": rows, "grid_draw_kw": draw, "grid_cap_kw": cap, "pv_kw": pv,
             "off_grid": island, "storage_soc_pct": storage},
            related=["grid", *(r["charger"] for r in short), *(r["tractor"] for r in short)],
            score=held.value)]


class _Since:
    """What should have changed a tractor's battery since a given moment, told by
    everything except the battery itself."""

    def __init__(self) -> None:
        self.flows = Flows()
        self._last: Optional[Tuple[float, Optional[float], float]] = None

    def interrupt(self) -> None:
        """An input is missing: the time until it is back is not counted."""
        self._last = None

    def step(self, view: RunView, model: Model, tractor: str) -> bool:
        """Count what happened since the last step.  False: it cannot be known."""
        metres, doing, task = (view.get(m, tractor) for m in (
            "motion.distance_m", "motion.activity", "motion.task"))
        # Without an engine nothing drives and nothing works; one that has gone
        # silent is something else.
        engine = ("motion.distance_m", tractor) in view.latest
        charger = view.charger_of(tractor)
        power = view.value("charger.power_kw", charger) if charger else 0.0
        if view.now_farm is None or power is None or (engine and None in (metres, doing, task)):
            self.interrupt()
            return False
        driven = metres.value if engine else None
        last, self._last = self._last, (view.now_farm, driven, power)
        if last is None:
            return True
        minutes = max(0.0, view.now_farm - last[0])
        moved = max(0.0, driven - last[1]) if engine and last[1] is not None else 0.0
        self.flows.drive(model, moved)
        if engine and doing.value == "working" and task.value in model.pto_kw:
            self.flows.work(model, task.value, minutes)
        elif moved <= 0.0:
            self.flows.stand(model, minutes)
        self.flows.charged_kwh += model.at_battery((last[2] + power) / 2.0 * minutes / 60.0)
        return True


class BatteryInconsistent(Rule):
    id, title, version = "battery.inconsistent", "Battery level does not follow the charge", 2
    meaning = ("Over one charge, the battery's energy rose much less, or more, than the charger "
               "delivered. What the tractor used at the same time is taken into account.")
    causes = ("Charging losses are unusually high.", "The charger's power reading is wrong.",
              "The battery capacity in the farm profile is wrong.")
    checks = ("Compare the tractor's own display with the reported level.",
              "Check the battery capacity in the farm profile.")
    earlier = {1: {
        "meaning": "Over one charge, the battery's energy rose much less, or more, than the "
                   "charger delivered.",
        "causes": ("The battery reports a fixed or wrong level.",
                   "Charging losses are unusually high.", "The charger's power reading is wrong.")}}
    metrics = ("tractor.energy_kwh", "tractor.charging", "charger.power_kw")
    limits = {"min_kwh": Limit(2.0, "kWh", 0.1, 1000, "delivery needed before judging"),
              "ratio_low": Limit(0.6, "", 0, 1, "least share that must arrive in the battery"),
              "ratio_high": Limit(1.25, "", 1, 10, "largest share that is still plausible"),
              "jump_kwh": Limit(5.0, "kWh", 0.1, 1000,
                                "a step this large between two readings is a battery swap or reset"),
              **_timing(0, 5, 30, "farm min")}

    def judge(self, view, limit, status):
        model = model_of(view.config)
        for tractor in view.assets("tractor.energy_kwh"):
            memory = view.remember(self.id, tractor)
            energy, charging = (view.get(m, tractor) for m in ("tractor.energy_kwh",
                                                               "tractor.charging"))
            charger = view.charger_of(tractor)
            power = view.get("charger.power_kw", charger) if charger else None
            if energy is None or charging is None:
                yield Finding(tractor, None)
                continue
            if not charging.value or power is None or energy.farm is None:
                memory.clear()
                yield Finding(tractor, False)
                continue
            last = memory.get("last")
            if last is None or memory["charger"] != charger or power.value < 0 \
                    or energy.ms - last[0] > 3 * view.stale_ms \
                    or abs(energy.value - last[3]) > limit["jump_kwh"]:
                memory.update(charger=charger, start=(energy.ms, energy.farm), energy=energy.value,
                              kwh=0.0, since=_Since())
            elif energy.ms > last[0]:
                memory["kwh"] += (last[2] + power.value) / 2.0 * (energy.farm - last[1]) / 60.0
            memory["last"] = (energy.ms, energy.farm, power.value, energy.value)
            if model is not None:
                memory["since"].step(view, model, tractor)
            delivered, gained = memory["kwh"], energy.value - memory["energy"]
            used = memory["since"].flows.used_kwh
            still = abs(gained) < 1e-6
            if delivered < limit["min_kwh"] or (still and model is not None):
                # A level that does not move at all is a reading that stands still
                # (battery.constant), not a battery that takes too little.
                yield Finding(tractor, None)
                continue
            share = (gained + used) / delivered
            yield Finding(
                tractor, not limit["ratio_low"] <= share <= limit["ratio_high"],
                f"{name_of(tractor)}'s battery level did not react to {delivered:.1f} kWh of charge"
                if still else f"{name_of(tractor)}'s battery gained {gained:.1f} kWh of "
                              f"{delivered:.1f} kWh delivered",
                "The level looks like a fixed placeholder, so it says nothing about the battery."
                if still else "Charging losses explain a small difference, not this one."
                + (f" The {used:.1f} kWh the tractor used meanwhile are taken into account."
                   if used >= 0.05 else ""),
                {"metric": "tractor.energy_kwh", "value": round(gained, 2), "unit": "kWh",
                 "meaning": "gained in the battery"},
                {"value": round(delivered * limit["ratio_low"] - used, 2), "unit": "kWh",
                 "meaning": f"at least {limit['ratio_low']:.0%} of what was delivered"
                            + (", less its own use" if used >= 0.05 else "")},
                {"delivered_kwh": round(delivered, 2), "charger": charger,
                 **({"used_kwh": round(used, 3)} if model is not None else {})},
                related=(tractor, charger), since=memory["start"], score=abs(1.0 - share),
                severity="info" if still else None, version=None if model is not None else 1)


class BatteryEmpty(Rule):
    id, title = "battery.empty", "Battery empty"
    meaning = ("A tractor's battery is too empty to drive or work. A simulated tractor stops at "
               "this level, keeps its task, and goes on once it has been charged a little.")
    causes = ("Nobody asked for a charge. The live farm starts none by itself.",
              "The charger delivered less than the tractor used.")
    checks = ("Ask for a charge for this tractor.",
              "Look at its battery level and its charging before that moment.")
    metrics = ("tractor.soc_pct", "tractor.charging", "charger.power_kw", "motion.activity")
    limits = {"empty_pct": Limit(2.0, "%", 0, 100, "from here down the battery is empty"),
              "usable_pct": Limit(3.0, "%", 0, 100, "from here up it is not any more"),
              **_timing(1, 0, 30, "farm min")}

    def judge(self, view, limit, status):
        for tractor in view.assets("tractor.soc_pct"):
            level = view.value("tractor.soc_pct", tractor)
            if level is None:
                yield Finding(tractor, None)
                continue
            task = view.value("tractor.task", tractor, "none")
            yield Finding(
                tractor, level <= limit["empty_pct"]
                or (tractor in view.tracked and level < limit["usable_pct"]),
                f"{name_of(tractor)}'s battery is empty",
                f"{level:g} % left. " + (f"Task {task} waits. " if task != "none" else "")
                + ("It is being charged." if view.value("tractor.charging", tractor)
                   else "Nobody has asked for a charge."),
                reading("tractor.soc_pct", level, "%"),
                {"value": limit["empty_pct"], "unit": "%", "meaning": "too empty to drive or work"},
                {"task": task, "energy_kwh": view.value("tractor.energy_kwh", tractor)},
                score=100.0 - level)


class BatteryConstant(Rule):
    """Version 1 was written for devices whose batteries only charging could
    change.  For those, and for every run recorded with them, it still applies as
    it was; what it means is kept in ``earlier``."""
    id, title, version = "battery.constant", "Battery level stands still", 2
    category = "quality"
    casts_doubt = True
    meaning = ("A tractor drove, worked with its PTO or was charged, enough for its battery level "
               "to change visibly, and the level it reports did not move at all. The reading is "
               "stuck; it says nothing about the battery. A tractor that only stands there, with "
               "or without a task, is no evidence for this, nor is use that a charger made up for.")
    causes = ("The device simulator does not learn what the tractors do.",
              "The device repeats an old value.", "The battery value is a fixed setting.")
    checks = ("Open Diagnostics, Simulated batteries: do the activity reports arrive?",
              "Do not draw conclusions about battery health or range from this run.")
    earlier = {1: {
        "title": "Battery level stands still during work",
        "meaning": "Tractors drive and work without their reported battery level changing. That is "
                   "a placeholder, or a device model without consumption, not a healthy battery.",
        "causes": ("The simulated devices model no consumption for driving and work.",
                   "The battery value is a fixed setting."),
        "checks": ("Do not draw conclusions about battery health or range from this run.",),
        "metrics": ("tractor.soc_pct", "motion.activity")}}
    metrics = ("tractor.soc_pct", "motion.distance_m", "motion.activity", "charger.power_kw")
    limits = {"change_pct": Limit(CHANGE_PCT, "%", 0.01, 100,
                                  "change the level must be due before it is judged"),
              "readings": Limit(5, "readings", 1, 10_000, "that still show the old level then"),
              "busy_min": Limit(60, "farm min", 5, 10_000, "driving and working without a change, "
                                "where the devices model no consumption"),
              **_timing(0, 5, 10_000, "farm min")}

    def judge(self, view, limit, status):
        model = model_of(view.config)
        if model is None:
            return self._unmodelled(view, limit)
        return [self._modelled(view, limit, model, t) for t in view.assets("tractor.soc_pct")]

    def _modelled(self, view: RunView, limit: Dict[str, float], model: Model, tractor: str
                  ) -> Finding:
        memory = view.remember(self.id, tractor)
        level = view.get("tractor.soc_pct", tractor)
        if level is None:
            if "since" in memory:
                memory["since"].interrupt()
            return Finding(tractor, None)
        before = memory.get("level")
        if before is None or abs(level.value - before) > 1e-9:
            memory.update(level=level.value, began=(level.ms, level.farm), since=_Since(),
                          ms=level.ms, shown=0, due=0.0)
            memory["since"].step(view, model, tractor)
            return Finding(tractor, None if before is None else False)
        known = memory["since"].step(view, model, tractor)
        due = memory["since"].flows.certain_pct(model)
        # An empty battery cannot fall, and a full one cannot rise.
        stuck = level.value <= model.soc_step_pct if due < 0 \
            else level.value >= 100.0 - model.soc_step_pct
        if known and not stuck and abs(due) >= model.visible_pct(limit["change_pct"]):
            memory["shown"] += level.ms > memory["ms"]
            if abs(due) > abs(memory["due"]):
                memory.update(due=due, flows=replace(memory["since"].flows))
        memory["ms"] = level.ms
        if memory["shown"] < limit["readings"]:
            return Finding(tractor, None)
        due, flows = memory["due"], memory["flows"]
        did = [text for value, text in (
            (flows.metres, f"drove {flows.metres:.0f} m"),
            (flows.pto_min, f"worked {flows.pto_min:.0f} farm minutes with its PTO"),
            (flows.charged_kwh, f"received {flows.charged_kwh:.1f} kWh"),
            (-flows.charged_kwh, f"gave {-flows.charged_kwh:.1f} kWh back")) if value >= 0.05]
        return Finding(
            tractor, True, f"{name_of(tractor)}'s battery level stands still at {level.value:g} %",
            f"It {' and '.join(did)}, which should have changed the level by at least "
            f"{abs(due):.2f} %. {memory['shown']} readings since then show the same value.",
            {"metric": "tractor.soc_pct", "value": 0.0, "unit": "%", "meaning": "change"},
            {"value": round(due, 2), "unit": "%", "meaning": "change expected at the least"},
            {"level_pct": level.value, "driven_m": round(flows.metres, 1),
             "pto_min": round(flows.pto_min, 1), "driving_kwh": round(flows.driving_kwh, 3),
             "pto_kwh": round(flows.pto_kwh, 3), "charged_kwh": round(flows.charged_kwh, 3),
             "readings": memory["shown"], "energy_model": model.version},
            score=abs(due), since=memory["began"])

    def _unmodelled(self, view: RunView, limit: Dict[str, float]) -> List[Finding]:
        """Version 1.  Driving and work cost these batteries nothing."""
        still = []
        for tractor in view.assets("tractor.soc_pct"):
            memory = view.remember(self.id, tractor)
            soc, doing = view.get("tractor.soc_pct", tractor), view.value("motion.activity", tractor)
            if doing == "travelling" and view.value("motion.speed_mps", tractor, 0.0) <= MOVING_MPS:
                doing = "standing"                      # on its way, but going nowhere
            if soc is None or doing is None or soc.farm is None:
                memory.pop("farm", None)                # a gap is not counted as activity
                continue
            if "soc" not in memory or abs(soc.value - memory["soc"]) > 1e-9:
                memory.update(soc=soc.value, busy=0.0)
            elif doing in ("working", "travelling") and "farm" in memory:
                memory["busy"] += max(0.0, soc.farm - memory["farm"])
            memory["farm"] = soc.farm
            if memory["busy"] >= limit["busy_min"]:
                still.append(tractor)
        if not still:
            return []
        busiest = max(view.memory[self.id][t]["busy"] for t in still)
        return [Finding(
            "tractors", True, "Battery level does not react to driving and work",
            f"{_listed(still)}: unchanged over up to {busiest:.0f} farm minutes of activity.",
            {"metric": "tractor.soc_pct", "value": 0.0, "unit": "%", "meaning": "change"},
            {"value": limit["busy_min"], "unit": "farm min", "meaning": "activity without change"},
            {"busy_min": {t: round(view.memory[self.id][t]["busy"], 1) for t in still}},
            related=still, score=busiest, severity="info", version=1)]


#: The intent (harvest_integrations/intent.py) that means a tractor should be on
#: its way.  Every other one is no stall.
_TRAVEL = "travel"


class TractorStalled(Rule):
    id, title, clock = "tractor.stalled", "Tractor makes no progress", "wall"
    version = 2
    meaning = ("A tractor is meant to travel -- to its task, to a charger or to its waiting "
               "place -- but its odometer has not moved. Standing still on purpose is no stall: "
               "work, charging, waiting for a charger and standing without an errand are told by "
               "the intent HARVEST reports with the motion. A source without that intent is "
               "judged as before: assigned to a task and not at it counts as travelling. Turning "
               "on the spot takes seconds and stays below the limit.")
    causes = ("Another tractor or an obstacle is in the way.", "No route leads to the target.",
              "The vehicle has lost traction.")
    checks = ("Look at the tractor and its surroundings.", "Check its route and the tractors near it.")
    metrics = ("motion.distance_m", "motion.speed_mps", "motion.intent", "motion.wait_reason",
               "motion.activity", "motion.task", "motion.distance_to_task_m",
               "motion.blocked_reason", "motion.contact_with")
    earlier = {1: {
        "meaning": ("A tractor is assigned to travel to its task but its odometer has not moved. "
                    "Work, charging and standing without a task are not stalls; turning on the "
                    "spot takes seconds and stays below the limit."),
        "metrics": ("motion.distance_m", "motion.speed_mps", "motion.activity", "motion.task",
                    "motion.distance_to_task_m", "motion.blocked_reason", "motion.contact_with")}}
    limits = {"stalled_s": Limit(45, "s", 5, 3600, "time without progress"),
              "progress_m": Limit(1.0, "m", 0.1, 100, "distance that counts as progress"),
              "arrived_m": Limit(3.0, "m", 0, 100, "closer than this to the target is arriving"),
              **_timing(0, 10, 60, "s")}

    def judge(self, view, limit, status):
        for tractor in view.assets("motion.distance_m"):
            memory = view.remember(self.id, tractor)
            driven, task, doing = (view.get(m, tractor) for m in (
                "motion.distance_m", "motion.task", "motion.activity"))
            if driven is None or task is None or doing is None:
                memory.clear()                          # an old pose proves nothing
                yield Finding(tractor, None)
                continue
            left = view.value("motion.distance_to_task_m", tractor)
            away = not view.value("motion.at_task", tractor) \
                and (left is None or left > limit["arrived_m"])
            meant = view.get("motion.intent", tractor)
            if meant is not None:
                # HARVEST says what the tractor is meant to do, with or without a
                # task: on its way to a charger it can be stuck as well.
                travelling = meant.value == _TRAVEL and away
            elif view.reported("motion.intent", tractor):
                # Said before and not now: nobody can tell a wait from a stall.
                memory.clear()
                yield Finding(tractor, None)
                continue
            else:
                travelling = task.value != "none" and doing.value == "travelling" and away
            errand = (task.value, meant.value if meant is not None else None)
            anchor = memory.get("anchor")
            if not travelling or anchor is None or memory.get("task") != errand \
                    or driven.value - anchor[2] >= limit["progress_m"] or driven.value < anchor[2]:
                memory.update(anchor=(driven.ms, driven.farm, driven.value), task=errand,
                              known=anchor is not None or not travelling)
                yield Finding(tractor, False if memory["known"] else None)
                continue
            waited = (driven.ms - anchor[0]) / 1000.0
            if waited < limit["stalled_s"]:
                yield Finding(tractor, False if memory["known"] else None)
                continue
            # A cause is named only where the engine measured one.
            blocked, reason = view.value("motion.blocked", tractor), \
                view.value("motion.blocked_reason", tractor)
            touching = view.value("motion.contact_with", tractor)
            detail = (f"In contact with {name_of(touching)}." if touching not in (None, "none")
                      else "The simulator reports contact with an obstacle."
                      if reason == "obstacle_contact"
                      else f"The simulator reports it blocked: {str(reason).replace('_', ' ')}."
                      if blocked and reason not in (None, "none", "no_progress")
                      else "No obstruction was measured.")
            on_task = task.value != "none"
            yield Finding(
                tractor, True, f"{name_of(tractor)} has made no progress for {duration(waited)} "
                               + ("while assigned to travel" if on_task
                                  else "on its way to a charger or waiting place"),
                (f"Task {task.value}" if on_task else "No task: sent by the charging policy")
                + (f", {left:.0f} m from the target. " if left else ". ") + detail,
                {"metric": "motion.distance_m", "value": round(driven.value - anchor[2], 2),
                 "unit": "m", "meaning": "driven since"},
                {"value": limit["stalled_s"], "unit": "s", "meaning": "without progress"},
                {"task": task.value, "distance_to_target_m": left, "blocked": blocked,
                 "blocked_reason": reason, "contact_with": touching,
                 "intent": meant.value if meant is not None else None,
                 "intent_reported": meant is not None},
                related=[tractor] + ([touching] if touching in view.assets("motion.distance_m")
                                     else []),
                score=waited, since=(anchor[0], anchor[1]))


class PvBelowExpected(Rule):
    id, title = "pv.below_expected", "PV output far below the plan"
    meaning = ("The PV array produces much less than the farm's own plan expects for this hour: "
               "the installed peak times the configured hourly profile. The plan knows neither "
               "clouds nor seasons, so a dull day and a fault look the same here; the alert says "
               "how large the shortfall is and leaves the cause to a look at the array.")
    causes = ("Heavy cloud, snow or dirt on the modules.",
              "An inverter or a string is switched off or has tripped.",
              "The configured peak or profile does not fit the installation.")
    checks = ("Look at the sky, then at the inverter.",
              "Compare with the same hour of earlier days in Analytics.")
    metrics = ("grid.pv_kw",)
    limits = {"expected_kw": Limit(1.0, "kW", 0.1, 100_000, "judged only when the plan expects this much"),
              "share_pct": Limit(20, "%", 1, 95, "less than this share of the plan is a shortfall"),
              **_timing(10, 5, 60, "farm min")}

    @staticmethod
    def expected(view: RunView, farm_min: float) -> Optional[float]:
        """What the plan expects at this farm minute, or None where the run does
        not record its plan."""
        peak, profile = view.config.get("pv_peak_kw"), view.config.get("pv_profile")
        if not isinstance(peak, (int, float)) or not isinstance(profile, dict):
            return None
        share = profile.get(str(int(farm_min // 60) % 24), 0.0)
        return float(peak) * float(share) if isinstance(share, (int, float)) else None

    def judge(self, view, limit, status):
        seen = view.get("grid.pv_kw")
        expected = None if seen is None or seen.farm is None else self.expected(view, seen.farm)
        if expected is None:
            return [Finding("grid", None)]
        if expected < limit["expected_kw"]:
            return [Finding("grid", False)]             # night, dawn: nothing to compare with
        share = 100.0 * seen.value / expected
        return [Finding(
            "grid", share < limit["share_pct"],
            f"PV gives {seen.value:g} kW where the plan expects {expected:g} kW",
            f"That is {share:.0f} % of the plan for this hour (installed peak "
            f"{view.config['pv_peak_kw']:g} kW times the configured profile). The plan does not "
            "know the weather.",
            reading("grid.pv_kw", seen.value, "kW"),
            {"value": round(expected * limit["share_pct"] / 100.0, 3), "unit": "kW",
             "meaning": f"{limit['share_pct']:g} % of the plan"},
            {"expected_kw": round(expected, 3), "share_pct": round(share, 1),
             "peak_kw": view.config["pv_peak_kw"],
             "expected_from": "installed peak x configured hourly profile"},
            score=100.0 - share)]


class PowerBalance(Rule):
    id, title, category = "power.balance", "Power readings do not add up", "quality"
    casts_doubt = True
    meaning = ("On a farm whose every consumer is known, what comes in -- grid, PV, stationary "
               "battery, tractors that feed the farm -- equals what the loads and chargers take. "
               "A difference that stays means that a reading is wrong, left out or taken at "
               "another moment. Judged only for HARVEST's own simulated farm, where all loads are "
               "configured: on a real farm the difference is whatever is not metered.")
    causes = ("A device reports a value that stands still, or with the wrong sign or unit.",
              "A load or a charger exists that the configuration does not name.",
              "Readings of different devices are seconds apart while powers change.")
    checks = ("Compare the charts of the meter, the chargers and the loads at that time.",
              "Check that every consumer of the farm is in the configuration.")
    metrics = ("grid.draw_kw", "grid.pv_kw", "grid.pv_curtailed_kw", "storage.power_kw",
               "load.power_kw", "charger.power_kw")
    limits = {"residual_kw": Limit(0.5, "kW", 0.05, 1000, "a smaller difference is rounding"),
              "share_pct": Limit(5, "%", 0.5, 50, "or a smaller share of the power that flows"),
              **_timing(5, 3, 30, "farm min")}

    def applies(self, view: RunView) -> bool:
        return view.farm_clock and view.run.get("source_kind") == "simulation" \
            and isinstance(view.config.get("loads"), dict) \
            and isinstance(view.config.get("chargers"), dict)

    def judge(self, view, limit, status):
        config = view.config
        meter, pv = view.get("grid.draw_kw"), view.get("grid.pv_kw")
        loads = [view.get("load.power_kw", name) for name in config["loads"]]
        chargers = [view.get("charger.power_kw", name) for name in config["chargers"]]
        needed = [meter, pv, *loads, *chargers]
        if any(row is None for row in needed) or not view.together(*needed):
            return [Finding("grid", None)]
        # A flow the farm does not have is no part of the sum.  One it has, and
        # that is not reported now, leaves the sum unknown -- it is not zero.
        flows = {"grid.pv_curtailed_kw": bool(config.get("off_grid")),
                 "storage.power_kw": bool(config.get("storage_kwh"))}
        extra: Dict[str, Optional[float]] = {}
        for metric, has_it in flows.items():
            seen = view.get(metric)
            if seen is None and (has_it or view.reported(metric)):
                return [Finding("grid", None)]
            extra[metric] = None if seen is None else seen.value
        curtailed, storage = extra["grid.pv_curtailed_kw"], extra["storage.power_kw"]
        into = meter.value + pv.value - (curtailed if curtailed is not None else 0.0) \
            + (storage if storage is not None else 0.0)
        taken = sum(row.value for row in loads) + sum(row.value for row in chargers)
        residual = into - taken
        through = max(abs(into), abs(taken))
        allowed = max(limit["residual_kw"], limit["share_pct"] / 100.0 * through)
        return [Finding(
            "grid", abs(residual) > allowed,
            f"{abs(residual):.2f} kW " + ("come in that nobody takes" if residual > 0
                                          else "are taken that do not come in"),
            f"Grid {meter.value:g} kW + PV {pv.value:g} kW"
            + (f" - curtailed {curtailed:g} kW" if curtailed is not None else "")
            + (f" + storage {storage:g} kW" if storage is not None else "")
            + f" = {into:.2f} kW in; loads and chargers take {taken:.2f} kW.",
            {"metric": "power.residual_kw", "value": round(residual, 3), "unit": "kW"},
            {"value": round(allowed, 3), "unit": "kW",
             "meaning": f"{limit['residual_kw']:g} kW or {limit['share_pct']:g} % of the flow"},
            {"grid_kw": meter.value, "pv_kw": pv.value, "pv_curtailed_kw": curtailed,
             "storage_kw": storage,
             "loads_kw": {name: row.value for name, row in zip(config["loads"], loads)},
             "chargers_kw": {name: row.value for name, row in zip(config["chargers"], chargers)}},
            score=abs(residual))]


class TaskMissed(Rule):
    id, title = "task.missed", "Tasks missed their deadline"
    meaning = "The scheduler reported tasks that can no longer be finished in time."
    causes = ("Too little tractor or battery capacity for the plan.",
              "A tractor was held up on the way.", "The time windows are too tight.")
    checks = ("Look for stalls and charging before the deadline.",
              "Compare the plan with the number of tractors.")
    metrics = ("tasks.missed", "motion.activity", "motion.task")
    limits = _timing(0, 0, 10_000, "farm min")

    def judge(self, view, limit, status):
        if not view.missed:
            return []
        rows = list(view.missed.values())
        tractors = sorted({r["tractor"] for r in rows if r["tractor"]})
        first = min(rows, key=lambda r: r["ms"])
        names = ", ".join(sorted(view.missed)[:6]) + (" ..." if len(rows) > 6 else "")
        return [Finding(
            "farm", True, f"{len(rows)} task{'s' if len(rows) > 1 else ''} missed the deadline",
            f"{names}.", {"metric": "task.missed", "value": len(rows), "unit": "tasks"},
            {"value": 0, "unit": "tasks", "meaning": "missed deadlines"},
            {"tasks": {k: {"farm_min": v["farm"], "tractor": v["tractor"]}
                       for k, v in sorted(view.missed.items())[:50]}},
            related=["farm", *tractors], score=len(rows), since=(first["ms"], first["farm"]))]


class AssignmentConflict(Rule):
    id, title, clock = "assignment.conflict", "Conflicting assignment", "wall"
    category = "quality"
    casts_doubt = True
    meaning = ("At the same moment one tractor is reported at two chargers, or two tractors report "
               "executing the same task.")
    causes = ("Two sources describe the same tractor.", "A device kept an old value.")
    checks = ("Compare the source and time of both readings.",)
    metrics = ("charger.occupied_by", "motion.task")
    limits = {"together_ms": Limit(1500, "ms", 0, 60_000, "readings this close are simultaneous"),
              **_timing(8, 6, 60, "s")}

    def judge(self, view, limit, status):
        found = [*self._pairs(view, limit, "charger.occupied_by", "is reported at two chargers"),
                 *self._pairs(view, limit, "motion.task", "is executed by two tractors")]
        yield from found
        yield from (Finding(asset, False)
                    for asset in view.tracked - {f.asset_id for f in found})

    def _pairs(self, view: RunView, limit: Dict[str, float], metric: str, text: str
               ) -> Iterable[Finding]:
        holders: Dict[str, List[Observation]] = defaultdict(list)
        for asset in view.assets(metric):
            seen = view.get(metric, asset)
            if seen is not None and seen.value not in (None, "none"):
                holders[str(seen.value)].append(seen)
        for key, rows in holders.items():
            stamps, assets = [r.ms for r in rows], [r.asset_id for r in rows]
            if len(rows) > 1 and max(stamps) - min(stamps) <= limit["together_ms"]:
                yield Finding(
                    key, True, f"{name_of(key)} {text}", f"{_listed(assets)}.",
                    {"metric": metric, "value": len(rows), "unit": "holders"},
                    {"value": 1, "unit": "holder", "meaning": "at any one time"},
                    {"reported_by": {r.asset_id: r.ms for r in rows}}, related=[key, *assets])


class ChargerOccupancy(Rule):
    id, title, version = "charger.occupancy", "Charger reports a tractor that is elsewhere", 2
    category, severity = "quality", "info"
    meaning = ("A charger reports a tractor as connected and delivers nothing, while the engine "
               "sees that tractor away from every charger. Both cannot be true.")
    causes = ("The charger was not told that the charge is over.",
              "The tractor was unplugged without the charger noticing.")
    checks = ("Do not take the reported occupancy as the time a tractor stood there.",
              "Check whether another tractor is waiting for this charger.")
    earlier = {1: {"causes": (
        "The charge was never ended: a simulated charger releases a tractor only when it is told "
        "to stop.", "The tractor was unplugged without the charger noticing.")}}
    metrics = ("charger.occupied_by", "charger.power_kw", "motion.physical_state",
               "motion.activity")
    limits = {"floor_kw": Limit(0.05, "kW", 0, 5, "less than this is no delivery"),
              **_timing(10, 5, 60, "farm min")}

    def judge(self, view, limit, status):
        for charger in view.assets("charger.occupied_by"):
            tractor = view.value("charger.occupied_by", charger)
            if tractor in (None, "none"):
                yield Finding(charger, None if tractor is None else False)
                continue
            given, seen = (view.get("charger.power_kw", charger),
                           view.get("motion.physical_state", str(tractor)))
            if given is None or seen is None or not view.together(given, seen):
                yield Finding(charger, None)
                continue
            power, place = given.value, seen.value
            yield Finding(
                charger, abs(power) <= limit["floor_kw"] and place not in ("docked", "charging"),
                f"{name_of(charger)} still reports {name_of(str(tractor))}, which is elsewhere",
                f"The engine sees {name_of(str(tractor))} {place}, not at a charger.",
                reading("charger.occupied_by", tractor, None),
                {"value": "none", "unit": None, "meaning": "expected while the tractor is away"},
                {"physical_state": place, "power_kw": power,
                 "activity": view.value("motion.activity", str(tractor)),
                 "speed_mps": view.value("motion.speed_mps", str(tractor))},
                related=[charger, str(tractor)])


# --------------------------------------------------------------------------- #
#  The data
# --------------------------------------------------------------------------- #
class TelemetryStale(Rule):
    id, title, category = "telemetry.stale", "Devices stopped reporting", "quality"
    casts_doubt = True
    clock, trigger = "wall", "second"
    version = 2
    meaning = ("A farm day is running and HARVEST is alive, but some equipment has sent no new "
               "reading. A value that repeats is a reading; silence is not. Alerts that depend "
               "on the silent equipment are not raised. The alert says which kind of silence it "
               "is: unavailable, when HARVEST itself reports that it cannot reach the device, "
               "and missing, when nothing arrives and nobody says why.")
    earlier = {1: {"meaning": (
        "A farm day is running and HARVEST is alive, but some equipment has sent no new "
        "reading. A value that repeats is a reading; silence is not. Alerts that depend "
        "on the silent equipment are not raised.")}}
    causes = ("The device or its network connection is down.",
              "The device's server process has stopped.")
    checks = ("Check power and network of the named devices.",
              "Diagnostics shows whether HARVEST still reaches them.")
    metrics = ("grid.draw_kw", "tractor.soc_pct", "charger.power_kw", "motion.distance_m")
    limits = {"after_s": Limit(15, "s", 3, 86_400, "time without a new reading"),
              **_timing(0, 6, 60, "s")}

    #: What must keep reporting, by the source that would take them all down.
    GROUPS = (("devices", "All farm devices", ("grid.draw_kw", "tractor.soc_pct",
                                               "charger.power_kw")),
              ("engine", "The simulator's motion reports", ("motion.distance_m",)))

    def applies(self, view: RunView) -> bool:
        return view.run["time_base"] in ("farm", "utc")

    def judge(self, view, limit, status):
        # A tractor reports twice: its battery is a device, its motion comes from
        # the engine.  It gets one verdict, the worst of the two.
        rank, verdicts = {True: 2, None: 1, False: 0}, {}
        for finding in self._by_group(view, limit, status):
            known = verdicts.get(finding.asset_id)
            if known is None or rank[finding.active] > rank[known.active]:
                verdicts[finding.asset_id] = finding
        return list(verdicts.values())

    def _by_group(self, view: RunView, limit: Dict[str, float],
                  status: Dict[str, Any]) -> Iterable[Finding]:
        now, period = status["updated_ms"], float(view.run.get("mirror_period_s") or 2.0)
        after = max(limit["after_s"], 5.0 * period) * 1000
        groups = self.GROUPS
        if not view.farm_clock:
            after = max(after, 120_000.0)
            groups = (("devices", "The tractor", tuple({m for m, _ in view.latest})),)
        # Silence on the way they all share says nothing about any of them.  It
        # is recognised well before the first of them would count as silent.
        whole = not view.active or now - view.received_any > after / 2 \
            or (dds_silence(status) or 0.0) * 1000 > after / 2
        if whole:
            view.way_silent_ms = now
        for group, label, metrics in groups:
            newest: Dict[str, int] = {}
            for (metric, asset), at in view.received.items():
                if metric in metrics:
                    newest[asset] = max(at, newest.get(asset, 0))
            if not newest:
                continue
            if whole:
                # Nothing arrives at all, or the day is paused: not this rule's
                # subject (see fiware.degraded, dds.interrupted), and no verdict
                # on any device.
                yield from (Finding(a, None) for a in (group, *newest))
                continue
            silent = sorted(a for a, at in newest.items() if now - at >= after)
            if silent and now - view.way_silent_ms < after:
                # The way they share is only just back.  What comes first may be
                # anything; everybody gets the usual time to report.
                yield from (Finding(a, None if a in silent else False) for a in newest)
                yield Finding(group, None)
                continue
            # The last readings of one cycle arrive a moment apart: whoever is
            # nearly as late has gone silent with the others.
            nearly = after - max(1500.0, 1500.0 * period)
            everything = bool(silent) and len(newest) > 1 and all(
                now - at >= nearly for at in newest.values())
            if everything:
                view.silent_together[group] = now
            elif silent and now - view.silent_together.get(group, 0) < after:
                # They come back one after the other.  Whoever does not within the
                # usual time is a case of its own.
                yield from (Finding(a, None if a in silent else False) for a in newest)
                yield Finding(group, False)
                continue
            for asset in newest:
                if asset not in silent:
                    yield Finding(asset, False)
                elif not everything:
                    yield self._finding(view, asset, [asset], newest[asset], now, limit,
                                        f"The simulator no longer reports {name_of(asset)}"
                                        if group == "engine" else
                                        f"{name_of(asset)} has stopped reporting", group)
            if everything:
                yield self._finding(view, group, sorted(newest), max(newest.values()), now, limit,
                                    f"{label} stopped reporting"
                                    if group == "devices" else f"{label} stopped", group)
            elif len(newest) > 1:
                yield Finding(group, False)

    def _finding(self, view: RunView, asset: str, silent: List[str], last: int, now: int,
                 limit: Dict[str, float], title: str, group: str = "devices") -> Finding:
        age = (now - last) / 1000.0
        # Which kind of silence: HARVEST says itself when it cannot reach a device.
        away = sorted(a for a in silent if a in view.unreachable) if group == "devices" else []
        kind = "unavailable" if away and len(away) == len(silent) else "missing"
        return Finding(
            asset, True, title, f"No new reading for {age:.0f} s from {_listed(silent)}. "
            + ("HARVEST reports that it cannot reach "
               f"{'it' if len(silent) == 1 else 'them'}. " if kind == "unavailable" else "")
            + "Their charts have a gap.",
            {"metric": "age", "value": round(age, 1), "unit": "s"},
            {"value": limit["after_s"], "unit": "s", "meaning": "longest silence expected"},
            {"silent": silent, "class": kind, "unreachable": away},
            related=[asset, *silent] if asset not in silent else silent,
            score=age, since=(last, view.now_farm))


class TelemetryDelayed(Rule):
    id, title, category = "telemetry.delayed", "Readings arrive late", "quality"
    severity, clock = "info", "wall"
    meaning = ("New readings keep arriving, but each is already old when it arrives: the way "
               "from the device to the history is slow. The values are right; charts and alerts "
               "lag behind by that much. Only lateness beyond the least this farm day has shown "
               "counts, so two computers whose clocks disagree raise nothing.")
    causes = ("The network or the context broker is slow or overloaded.",
              "A producer sends its readings in late batches.")
    checks = ("Compare with the other devices: one late device points at its own connection.",
              "Diagnostics, Communication, shows the broker and the ROS 2 link.")
    metrics = TelemetryStale.metrics
    limits = {"late_s": Limit(10, "s", 1, 86_400, "lateness beyond the usual that counts"),
              **_timing(20, 10, 60, "s")}

    def judge(self, view, limit, status):
        # A tractor reports twice (battery: a device; motion: the engine) and gets
        # one verdict, the worst of the two -- as in telemetry.stale.
        rank, verdicts = {True: 2, None: 1, False: 0}, {}
        for finding in self._by_group(view, limit):
            known = verdicts.get(finding.asset_id)
            if known is None or rank[finding.active] > rank[known.active]:
                verdicts[finding.asset_id] = finding
        return list(verdicts.values())

    def _by_group(self, view: RunView, limit: Dict[str, float]) -> Iterable[Finding]:
        least = view.memory.setdefault(self.id + ".least", {})
        for group, label, metrics in TelemetryStale.GROUPS:
            late: Dict[str, Optional[float]] = {}
            for metric in metrics:
                for asset in view.assets(metric):
                    took = view.delay.get((metric, asset)) \
                        if view.get(metric, asset) is not None else None
                    if took is None:
                        late.setdefault(asset, None)        # silent: telemetry.stale's subject
                        continue
                    usual = least[(metric, asset)] = min(took, least.get((metric, asset), took))
                    late[asset] = max(late.get(asset) or 0.0, (took - usual) / 1000.0)
            known = {a: v for a, v in late.items() if v is not None}
            over = sorted(a for a, v in known.items() if v >= limit["late_s"])
            # All of them late: the way they share is slow, which is one thing to say.
            everything = len(known) > 1 and len(over) == len(known)
            for asset, beyond in sorted(late.items()):
                if beyond is None:
                    yield Finding(asset, None)
                elif everything:
                    yield Finding(asset, False)
                else:
                    yield self._finding(asset, beyond, limit, f"{name_of(asset)}'s readings "
                                        "arrive late", [asset])
            if known:
                worst = max(known.values())
                yield self._finding(group, worst if everything else 0.0, limit,
                                    f"{label} arrive late", sorted(known))

    @staticmethod
    def _finding(asset: str, beyond: float, limit: Dict[str, float], title: str,
                 late: List[str]) -> Finding:
        return Finding(
            asset, beyond >= limit["late_s"], title,
            f"Each reading is {beyond:.0f} s older on arrival than the quickest of this farm "
            "day. The values are right; they are shown that much later.",
            {"metric": "delay", "value": round(beyond, 1), "unit": "s"},
            {"value": limit["late_s"], "unit": "s", "meaning": "lateness beyond the usual"},
            {"class": "delayed", "late": late},
            related=[asset, *late] if asset not in late else late, score=beyond)


class TelemetryFrozen(Rule):
    id, title, category = "telemetry.frozen", "Readings arrive but do not advance", "quality"
    casts_doubt = True
    clock = "wall"
    meaning = ("New readings keep arriving with a clock or a report number that stands still. "
               "The producer repeats itself.")
    causes = ("The device's clock has stopped.", "A program resends its last message.")
    checks = ("Restart the named producer.",)
    metrics = ("grid.draw_kw", "motion.seq")
    limits = {"after_s": Limit(30, "s", 5, 86_400, "time without the clock or number advancing"),
              **_timing(0, 6, 60, "s")}

    def judge(self, view, limit, status):
        rate = float(view.config.get("farm_minutes_per_s") or 1.0)
        meter = view.get("grid.draw_kw")
        if meter is not None and meter.farm is not None:
            # A real-time farm moves on by a minute every 60 s: wait for five.
            after = max(limit["after_s"], 5.0 / max(rate, 1e-6))
            yield self._stands(view, "grid", meter.ms, meter.farm, after,
                               "The farm clock stands still", "farm clock")
        for tractor in view.assets("motion.seq"):
            seen = view.get("motion.seq", tractor)
            if seen is not None:
                yield self._stands(view, tractor, seen.ms, seen.value, limit["after_s"],
                                   f"{name_of(tractor)}'s motion report repeats", "report number")

    def _stands(self, view: RunView, asset: str, ms: int, value: float, after: float, title: str,
                what: str) -> Finding:
        memory = view.remember(self.id, asset)
        if memory.get("value") != value or not view.active:
            memory.update(value=value, ms=ms)
        age = (ms - memory["ms"]) / 1000.0
        return Finding(asset, age >= after, title,
                       f"The {what} has been {value:g} for {age:.0f} s while readings arrive.",
                       {"metric": what, "value": value, "unit": None},
                       {"value": round(after, 1), "unit": "s", "meaning": "longest standstill"},
                       {"standstill_s": round(age, 1)}, score=age,
                       since=(memory["ms"], view.now_farm))


# --------------------------------------------------------------------------- #
#  What is unusual: compared with earlier farm days (experimental)
# --------------------------------------------------------------------------- #
class Statistical(Rule):
    """A rule that compares with a baseline of earlier, comparable farm days
    (baselines.py).  Without a baseline it judges nothing; its alerts are notes,
    show the range they were held against and how many days it rests on, and
    say that the method is experimental."""
    method, severity, experimental = "statistical", "info", True
    kind = ""

    def usual(self, view: RunView, key: str) -> Optional[Baseline]:
        if view.baselines is None:
            return None
        found = view.baselines.of(self.kind, view.run, key)
        return found if found.usable else None

    @staticmethod
    def compared(usual: Baseline, spreads: float, deviation: float) -> Dict[str, Any]:
        return {"baseline": usual.describe(spreads), "deviation_spreads": round(deviation, 2),
                "deviation_pct": None if not usual.median else round(
                    100.0 * deviation * usual.spread / abs(usual.median), 1),
                "experimental": True}

    @staticmethod
    def rests_on(usual: Baseline, what: str) -> str:
        return (f"Compared with {usual.episodes} {what} of {usual.runs} earlier farm days "
                "(median and median absolute deviation). Statistical and experimental: it says "
                "what is unusual, not what is wrong.")


class StatChargerPower(Statistical):
    id, title, kind = "stat.charger_power", "A charge delivers less than usual", "charger_power"
    meaning = ("A charger delivers clearly less power during a charge than it usually did at "
               "the same level on earlier, comparable farm days, although the supply holds "
               "nothing back. Experimental: judged only with at least 20 earlier charges from "
               "5 farm days, and never while the supply limits charging.")
    causes = ("The charger derates: heat, a fault in one phase, a worn contact.",
              "The tractor's battery accepts less than before.",
              "The farm was changed and the earlier days no longer compare.")
    checks = ("Compare this charge with earlier ones of the same charger in Analytics.",
              "Look at the charger and the cable.")
    metrics = ("charger.power_kw", "charger.level", "charger.occupied_by", "tractor.charging",
               "grid.unmet_charging_kw")
    limits = {"deviation": Limit(4, "spreads", 2, 50, "this far below the usual counts"),
              "min_min": Limit(5, "farm min", 1, 600, "a charge is judged after this long"),
              **_timing(5, 5, 30, "farm min")}

    def judge(self, view, limit, status):
        for charger in view.assets("charger.power_kw"):
            memory = view.remember(self.id, charger)
            given, level = view.get("charger.power_kw", charger), \
                view.value("charger.level", charger)
            tractor = view.value("charger.occupied_by", charger)
            asking = view.value("tractor.charging", str(tractor)) \
                if tractor not in (None, "none") else False
            if given is None or level is None or tractor is None or asking is None \
                    or given.farm is None:
                memory.clear()
                yield Finding(charger, None)
                continue
            if not asking or given.value <= FLOOR_KW:
                memory.clear()
                yield Finding(charger, False)               # no charge: nothing to compare
                continue
            held = view.value("grid.unmet_charging_kw")
            if held is None or held > FLOOR_KW:
                # The supply explains a low power, or nobody can say whether it does.
                memory.clear()
                yield Finding(charger, None)
                continue
            word = str(level).lower()
            if memory.get("level") != word or memory.get("tractor") != tractor:
                # The first reading of a charge is its ramp: it begins the charge
                # and is not part of its mean (as in the baseline).
                memory.clear()
                memory.update(level=word, tractor=tractor, began=given.farm, at=given.ms,
                              sum=0.0, n=0)
            elif given.ms != memory["at"]:
                memory.update(at=given.ms, sum=memory["sum"] + given.value, n=memory["n"] + 1)
            usual = self.usual(view, f"{charger}|{word}")
            if usual is None or memory["n"] < 3 \
                    or given.farm - memory["began"] < limit["min_min"]:
                yield Finding(charger, None)
                continue
            mean = memory["sum"] / memory["n"]
            deviation = usual.deviation(mean)
            low = usual.band(limit["deviation"])[0]
            yield Finding(
                charger, deviation <= -limit["deviation"],
                f"{name_of(charger)} delivers {mean:.1f} kW where {usual.median:.1f} kW is usual",
                f"This charge of {name_of(str(tractor))} at level {word} has a mean of "
                f"{mean:.2f} kW; earlier ones lay around {usual.median:.2f} kW. The supply holds "
                f"nothing back. {self.rests_on(usual, 'charges')}",
                {"metric": "charger.power_kw", "value": round(mean, 3), "unit": "kW",
                 "meaning": "mean of this charge"},
                {"value": round(low, 3), "unit": "kW", "meaning": "lower end of the usual range"},
                {"tractor": str(tractor), "level": word, "readings": memory["n"],
                 **self.compared(usual, limit["deviation"], deviation)},
                related=[charger, str(tractor)], score=abs(deviation),
                since=(memory["at"], given.farm))


class StatTravelPace(Statistical):
    id, title, kind = "stat.travel_pace", "A trip took longer than usual", "travel_pace"
    meaning = ("A tractor needed clearly more time per metre on its way to a task than trips on "
               "earlier, comparable farm days did. The note is written when the tractor arrives "
               "and stays for a while. Experimental: judged only with at least 20 earlier trips "
               "from 5 farm days.")
    causes = ("The tractor was held up: another tractor, an obstacle, a detour.",
              "It towed a trailer where earlier trips did not.",
              "The farm or its routes were changed and the earlier days no longer compare.")
    checks = ("Look at the tractor's track and speed during the trip in Analytics.",
              "Look for a stall alert of the same tractor.")
    metrics = ("motion.task", "motion.at_task", "motion.distance_m")
    limits = {"deviation": Limit(4, "spreads", 2, 50, "this far above the usual counts"),
              "shown_min": Limit(30, "farm min", 1, 1440, "how long the note stays after arrival"),
              **_timing(0, 0, 30, "farm min")}

    def judge(self, view, limit, status):
        for tractor in view.assets("motion.distance_m"):
            memory = view.remember(self.id, tractor)
            task, there, driven = (view.get(m, tractor) for m in (
                "motion.task", "motion.at_task", "motion.distance_m"))
            if task is None or there is None or driven is None or driven.farm is None:
                memory.pop("began", None)               # a gap: this trip cannot be measured
            elif task.value == "none" or (memory.get("began") or (task.value,))[0] != task.value:
                memory.pop("began", None)
                if task.value != "none" and not there.value:
                    memory["began"] = (task.value, driven.farm, driven.value)
            elif there.value:
                began = memory.pop("began", None)
                usual = self.usual(view, "fleet")
                if began and usual is not None and driven.value - began[2] >= MIN_TRIP_M \
                        and driven.farm > began[1]:
                    minutes, metres = driven.farm - began[1], driven.value - began[2]
                    memory["last"] = {"task": task.value, "minutes": minutes, "metres": metres,
                                      "pace": 100.0 * minutes / metres, "farm": driven.farm,
                                      "ms": driven.ms}
            elif "began" not in memory:
                memory["began"] = (task.value, driven.farm, driven.value)
            last, usual = memory.get("last"), self.usual(view, "fleet")
            if last is None or usual is None or view.now_farm is None:
                yield Finding(tractor, None if last is None else False)
                continue
            deviation = usual.deviation(last["pace"])
            fresh = view.now_farm - last["farm"] <= limit["shown_min"]
            high = usual.band(limit["deviation"])[1]
            yield Finding(
                tractor, fresh and deviation >= limit["deviation"],
                f"{name_of(tractor)} took {last['minutes']:.0f} farm minutes for "
                f"{last['metres']:.0f} m to {last['task']}",
                f"That is {last['pace']:.2f} farm minutes per 100 m; earlier trips lay around "
                f"{usual.median:.2f}. {self.rests_on(usual, 'trips')}",
                {"metric": "travel.pace", "value": round(last["pace"], 3),
                 "unit": "farm min per 100 m", "meaning": "this trip"},
                {"value": round(high, 3), "unit": "farm min per 100 m",
                 "meaning": "upper end of the usual range"},
                {"task": last["task"], "minutes": round(last["minutes"], 1),
                 "metres": round(last["metres"], 1),
                 **self.compared(usual, limit["deviation"], deviation)},
                score=abs(deviation), since=(last["ms"], last["farm"]))


class StatReadingDelay(Statistical):
    id, title, kind = "stat.reading_delay", "Readings take longer than usual", "reading_delay"
    category, clock = "quality", "wall"
    meaning = ("The readings of a group of devices take clearly longer to arrive than they "
               "usually did on earlier, comparable farm days. The values are right; everything "
               "shown lags by that much. Experimental: judged only with at least 20 device-days "
               "from 5 farm days.")
    causes = ("The computer, the network or the context broker is busier than before.",
              "More is published than on the earlier days.")
    checks = ("Diagnostics, Communication: the broker's and the ROS 2 link's state.",
              "Compare the load of the computer with earlier days.")
    metrics = TelemetryStale.metrics
    limits = {"deviation": Limit(6, "spreads", 2, 100, "this far above the usual counts"),
              **_timing(30, 20, 120, "s")}

    def judge(self, view, limit, status):
        for group, metrics in DELAY_METRICS.items():
            usual = self.usual(view, group)
            now = []
            for metric in metrics:
                for asset in view.assets(metric):
                    kept = view.delays.get((metric, asset))
                    if kept is not None and len(kept) >= 10 \
                            and view.get(metric, asset) is not None:
                        now.append((float(statistics.median(kept)), asset))
            if usual is None or not now:
                yield Finding(group, None)
                continue
            worst, asset = max(now)
            typical = float(statistics.median(value for value, _ in now))
            deviation = usual.deviation(typical)
            high = usual.band(limit["deviation"])[1]
            yield Finding(
                group, deviation >= limit["deviation"],
                f"Readings of the {'simulator' if group == 'engine' else 'devices'} take "
                f"{typical / 1000.0:.1f} s where {usual.median / 1000.0:.1f} s is usual",
                f"Slowest now: {name_of(asset)} with {worst / 1000.0:.1f} s. "
                f"{self.rests_on(usual, 'device-days')}",
                {"metric": "delay", "value": round(typical, 0), "unit": "ms",
                 "meaning": "median over the group's devices"},
                {"value": round(high, 0), "unit": "ms", "meaning": "upper end of the usual range"},
                {"slowest": asset, "slowest_ms": round(worst, 0), "devices": len(now),
                 "class": "delayed", **self.compared(usual, limit["deviation"], deviation)},
                score=abs(deviation))


# --------------------------------------------------------------------------- #
#  The services
# --------------------------------------------------------------------------- #
def _recorded_form(dds: Dict[str, Any]) -> Optional[str]:
    """The form the readings in question travel in: a farm day is made of
    documents; values on their own are a recording only where no farm day is."""
    forms = {run.get("form") for run in dds.get("runs") or ()}
    return "documents" if "documents" in forms else "values" if "values" in forms else None


def dds_silence(status: Dict[str, Any]) -> Optional[float]:
    """Seconds since the last message over DDS, while a farm day's readings are
    taken from there and nobody switched ROS 2 off.

    The last message OF THE FORM THE DAY IS MADE OF.  Plain values travel beside
    the documents and may go on arriving when those have stopped; they are then
    kept as a recording of their own, and are no reading of the farm day."""
    dds = status.get("dds") or {}
    if not dds.get("recording") or dds.get("switched_off_ms") is not None:
        return None
    form = _recorded_form(dds)
    heard = dds.get("received_ms") if form is None else (
        (dds.get("forms") or {}).get(form) or {}).get("received_ms")
    last = heard or status.get("started_ms")
    return max(0.0, status["updated_ms"] - last) / 1000.0 if last else None


class FiwareDegraded(Rule):
    id, title, category = "fiware.degraded", "FIWARE history is interrupted", "service"
    casts_doubt = True
    clock, trigger, scope = "wall", "second", "service"
    meaning = ("The context broker does not answer, or nothing has reached it while a farm day "
               "was running. The farm itself is not affected. Readings may be lost, and rules "
               "about equipment wait until data return.")
    causes = ("Orion-LD or its database is down or restarting.",
              "The fiware-sync service or HARVEST itself has stopped.")
    checks = ("Run ./run_harvest_dashboard.sh status.",
              "Read the logs of orion, mongodb and fiware-sync.")
    metrics = ("grid.draw_kw",)
    limits = {"after_s": Limit(20, "s", 5, 86_400, "time without the broker or without data"),
              **_timing(0, 6, 60, "s")}

    def judge(self, view, limit, status):
        now, broker = status["updated_ms"], status.get("broker") or {}
        after = limit["after_s"] * 1000
        cause = None
        if broker.get("reachable") is False:
            since = broker.get("since_ms") or now
            cause = (since, "The context broker does not answer", broker.get("error") or "")
        elif view is not None and view.active and view.received_any:
            quiet = max(after, 5000.0 * float(view.run.get("mirror_period_s") or 2.0))
            if now - view.received_any >= quiet:
                back = (broker.get("since_ms") or 0) > view.received_any
                cause = (view.received_any, "The context broker did not answer",
                         "It answers again; the first data are awaited.") if back else (
                    view.received_any, "No farm data reach the context broker",
                    "The broker answers, but nobody updates it.")
        if cause is None or (broker.get("reachable") is not False and dds_silence(status)):
            return [Finding("fiware", False)]
        since, title, detail = cause
        if detail:                                  # an error text, or one of ours
            detail = f"{detail[0].upper()}{detail[1:]}".rstrip(". ") + "."
            detail = "" if detail == title + "." else detail
        age = (now - since) / 1000.0
        if age < limit["after_s"]:
            # Too early to raise it, and no reason to call it over either.
            return [Finding("fiware", None)]
        return [Finding(
            "fiware", True, title, (detail + " " if detail else "")
            + f"Interrupted for {duration(age)}. The farm keeps running; readings of this time "
            "arrive late or are missing.",
            {"metric": "age", "value": round(age, 1), "unit": "s"},
            {"value": limit["after_s"], "unit": "s", "meaning": "longest interruption expected"},
            {"broker_reachable": broker.get("reachable"),
             "subscription": (status.get("subscription") or {}).get("state")},
            score=age, since=(since, view.now_farm if view is not None else None))]


class HistoryOverloaded(Rule):
    id, title, category = "history.dropped", "History could not keep up", "service"
    casts_doubt = True
    clock, trigger, scope = "wall", "second", "service"
    meaning = "The collector had to drop data, or could not write to its disk."
    causes = ("The disk is full or very slow.", "The database file is locked by another program.")
    checks = ("Check free space on the volume harvest_history.",
              "Diagnostics and Analytics health show the last write error.")
    limits = _timing(0, 60, 600, "s")

    def __init__(self) -> None:
        self._seen: Optional[int] = None

    def judge(self, view, limit, status):
        total = int(status.get("queue_dropped") or 0) + int(status.get("batches_lost") or 0)
        before, self._seen = self._seen, total
        return [Finding(
            "history", before is not None and total > before, "The history lost data",
            status.get("last_error") or "The collector's queue was full.",
            {"metric": "dropped", "value": total, "unit": "batches"},
            {"value": 0, "unit": "batches", "meaning": "dropped"}, score=total,
            since=(status["updated_ms"], None))]


class EventsLost(Rule):
    id, title, category = "events.lost", "Task events are missing", "quality"
    casts_doubt = True
    shown_in = COMMUNICATION
    clock, trigger, scope = "wall", "second", "service"
    meaning = ("Events are numbered at their source. A number reported as delivered that never "
               "arrived is an event that happened and is not in the history.")
    causes = ("The broker expired events before the collector could read them.",
              "The broker's database was deleted while events were on their way.")
    checks = ("Treat task counts of the affected run as a lower bound.",)
    limits = _timing(30, 10, 3600, "s")

    def judge(self, view, limit, status):
        lost = int(status.get("events_lost") or 0)
        return [Finding(
            "events", lost > 0, f"{lost} task event{'s' if lost != 1 else ''} never arrived",
            "Task figures of the affected run may be too low.",
            {"metric": "events.lost", "value": lost, "unit": "events"},
            {"value": 0, "unit": "events", "meaning": "missing numbers"}, score=lost)]


class DdsInterrupted(Rule):
    id, title, category = "dds.interrupted", "ROS 2 readings have stopped", "service"
    casts_doubt = True
    clock, trigger, scope = "wall", "second", "service"
    meaning = ("This farm day's readings come from ROS 2 over DDS into the context broker, and "
               "none arrive any more. HARVEST does not switch to its own HTTP mirror unasked: "
               "the history has a gap, and rules about equipment wait.")
    causes = ("The ROS 2 publisher has stopped or is restarting.",
              "Publisher and broker use different values of ROS_DOMAIN_ID.",
              "Plain values still arrive, but the numbered documents the farm day is made of "
              "do not: HARVEST's own node is not the one that publishes.")
    checks = ("Open Diagnostics, ROS 2 integration: it shows the first link that fails.",
              "Read its log: ./run_harvest_dashboard.sh logs ros2-telemetry",
              "Switched off in Diagnostics, ROS 2 hands the readings back to HTTP.")
    limits = {"after_s": Limit(10, "s", 3, 86_400, "longest silence expected"),
              **_timing(0, 6, 60, "s")}
    earlier = {1: {"causes": ("The ROS 2 publisher has stopped or is restarting.",
                              "Publisher and broker use different values of ROS_DOMAIN_ID.")}}
    version = 2

    def judge(self, view, limit, status):
        if (status.get("broker") or {}).get("reachable") is False:
            return [Finding("dds", None)]               # the broker is the cause
        silent = dds_silence(status)
        if silent is None or silent < limit["after_s"]:
            return [Finding("dds", False)]
        now, dds = status["updated_ms"], status.get("dds") or {}
        service = view.value("integration.state", "ros2") if view is not None else None
        known = RosDegraded.words.get(service)
        # The other form, if it still comes: then a publisher is alive, and what
        # is missing are the documents.
        other = ((dds.get("forms") or {}).get("values") or {}).get("received_ms") \
            if _recorded_form(dds) == "documents" else None
        beside = other is not None and now - other < limit["after_s"] * 1000
        return [Finding(
            "dds", True, "Readings from ROS 2 have stopped arriving",
            (f"No observation document over DDS for {duration(silent)}. Plain values still "
             "arrive: a publisher runs, but the numbered documents the farm day is made of do "
             "not come through. " if beside else f"No message over DDS for {duration(silent)}. ")
            + (f"{known} " if known else "")
            + "The farm keeps running; readings of this time are missing.",
            {"metric": "age", "value": round(silent, 1), "unit": "s"},
            {"value": limit["after_s"], "unit": "s", "meaning": "longest silence expected"},
            {"mode": dds.get("mode"), "ros2_service": service,
             "plain_values_arrive": beside}, score=silent,
            since=(int(now - silent * 1000), view.now_farm if view is not None else None))]


class DdsMessages(Rule):
    id, title, category = "dds.messages", "ROS 2 messages were lost or refused", "quality"
    casts_doubt = True
    shown_in = COMMUNICATION
    clock, trigger, scope = "wall", "second", "service"
    meaning = ("Every message has a number, so a loss has a size. Lost, too large for the broker, "
               "or sent by a second publisher on the same topic: in each case the history lacks "
               "readings, and says which. An event too large for one message travels as its "
               "outline and is completed from the record sent over HTTP; only one that stays "
               "an outline is reported.")
    causes = ("The broker was down for longer than the publisher keeps messages.",
              "The collector was down: the broker keeps the last value only.",
              "Two ROS 2 nodes publish the same HARVEST topic.",
              "The FIWARE mirror, which delivers the whole record of a large event, is not "
              "running.")
    checks = ("Diagnostics, Communication, lists the lost messages by their numbers.",
              "ros2 topic info -v <topic> lists the publishers.")
    limits = _timing(0, 60, 600, "s")
    earlier = {1: {
        "meaning": ("Every message has a number, so a loss has a size. Lost, too large for the "
                    "broker, or sent by a second publisher on the same topic: in each case the "
                    "history lacks readings, and says which."),
        "causes": ("The broker was down for longer than the publisher keeps messages.",
                   "The collector was down: the broker keeps the last value only.",
                   "Two ROS 2 nodes publish the same HARVEST topic.")}}
    version = 2

    def __init__(self) -> None:
        self._seen: Optional[Tuple[int, int, int]] = None

    def judge(self, view, limit, status):
        dds = status.get("dds") or {}
        topics = dds.get("topics") or []
        lost = sum(int(t.get("missing") or 0) for t in topics)
        # What was held back from an EVENT is not missing where its record came
        # over HTTP; what still is, the outlines say.
        large = sum(int(t.get("withheld") or 0) for t in topics if t.get("kind") != "event") \
            + int((status.get("rejected") or {}).get("dds_oversized") or 0)
        outlines = dds.get("outlines") or {}
        waited = status["updated_ms"] - int(outlines.get("newest_ms") or status["updated_ms"])
        bare = int(outlines.get("count") or 0) if waited >= OUTLINE_WAIT_MS else (
            self._seen[2] if self._seen else 0)
        rivals = sorted(dds.get("second_publisher") or {})
        before, self._seen = self._seen, (lost, large, bare)
        if before is None:
            before = self._seen                         # what is older is no news
        new_lost, new_large = max(0, lost - before[0]), max(0, large - before[1])
        new_bare = max(0, bare - before[2])
        if rivals:
            title, detail = "Two publishers send the same ROS 2 topic", (
                f"{_listed(rivals)}. The newer one counts; the other's messages are refused.")
        elif new_large:
            title, detail = "A ROS 2 message was too large for the broker", (
                "Its readings are missing. The gap says from which device.")
        elif new_bare:
            title = (f"The details of {new_bare} event{'s' if new_bare != 1 else ''} "
                     "did not arrive")
            detail = ("Too large for one ROS 2 message, and the whole record has not come over "
                      "HTTP. The history has what happened and when, and marks the event as "
                      "incomplete.")
        else:
            title = f"{new_lost} ROS 2 message{'s' if new_lost != 1 else ''} never arrived"
            detail = "Their numbers are missing. The gap says from which device and when."
        return [Finding(
            "dds", bool(rivals or new_large or new_lost or new_bare), title, detail,
            {"metric": "dds.messages", "value": new_lost + new_large + new_bare,
             "unit": "messages"},
            {"value": 0, "unit": "messages", "meaning": "lost or refused"},
            {"lost_in_all": lost, "too_large_in_all": large, "incomplete_events": bare,
             "topics": rivals},
            score=new_lost + new_large + new_bare + len(rivals),
            since=(status["updated_ms"], None))]


class RosDegraded(Rule):
    id, title, category = "ros.degraded", "ROS 2 integration does not work", "service"
    clock, trigger = "wall", "second"
    meaning = ("ROS 2 is switched on, or the active simulator needs it, but its service does not "
               "deliver. Switched off, ROS 2 is no fault.")
    causes = ("The ROS 2 service has stopped or is restarting.",
              "Discovery works but data do not (Fast DDS transport).")
    checks = ("Open Diagnostics, ROS 2 integration.",
              "Read its log: ./run_harvest_dashboard.sh logs ros2-telemetry")
    metrics = ("integration.expected", "integration.state")
    #: Works, with or without a simulation to report on; or is being started.
    healthy = ("delivering", "waiting", "starting")
    limits = _timing(20, 6, 60, "s")

    words = {"failed": "ROS 2 is switched on, but the service does not report.",
             "silent": "Topics are published, but nothing was ever received.",
             "interrupted": "Messages arrived before and stopped arriving."}

    def judge(self, view, limit, status):
        # The farm day's readings are missing as well: that is one episode, and
        # dds.interrupted tells it.
        told = (dds_silence(status) or 0.0) > 3.0
        for asset in view.assets("integration.expected"):
            expected, state = (view.value(m, asset) for m in ("integration.expected",
                                                              "integration.state"))
            # "unverified": it runs, and nobody can say more.
            if expected is None or state is None or (
                    expected and (told or state == "unverified")):
                yield Finding(asset, None)
                continue
            yield Finding(
                asset, bool(expected) and state not in self.healthy,
                "The ROS 2 integration does not deliver",
                self.words.get(state, f"The integration reports: {state}."),
                reading("integration.state", state, None),
                {"value": "delivering", "unit": None, "meaning": "expected state"})


RULES: Tuple[Rule, ...] = (
    ChargingNoDelivery(), ChargingSupplyLimited(), OffgridImport(), GridOverCap(),
    PvBelowExpected(), TractorStalled(), TaskMissed(),
    BatteryEmpty(), BatteryInconsistent(), AssignmentConflict(), ChargerOccupancy(),
    PowerBalance(), TelemetryStale(), TelemetryDelayed(), TelemetryFrozen(),
    BatteryConstant(), StatChargerPower(), StatTravelPace(), StatReadingDelay(),
    EventsLost(), FiwareDegraded(), HistoryOverloaded(), DdsInterrupted(),
    DdsMessages(), RosDegraded())
BY_ID: Dict[str, Rule] = {rule.id: rule for rule in RULES}


def destination(rule: Optional[str], category: Optional[str] = None) -> str:
    """The one place where an alert is shown.

    The only policy there is: the API filters and counts with it, and no page
    sorts alerts by itself.  An alert of a rule that this version does not know
    goes where its stored category says; if that is unknown too, to data
    quality.  None is ever left out."""
    known = BY_ID.get(rule or "")
    if known:
        category = category or known.category
    return (known.shown_in if known else None) or _SHOWN_IN.get(category or "", DATA_QUALITY)


def of_a_service(rule: str) -> bool:
    """Whether it watches a service, which goes on from one farm day to the next."""
    known = BY_ID.get(rule)
    return known is not None and known.scope == "service"


def casts_doubt(rule: str, category: str) -> bool:
    """Whether figures and charts must be read with care because of such an alert."""
    known = BY_ID.get(rule)
    return known.casts_doubt if known else category != "operational"


# --------------------------------------------------------------------------- #
#  Configuration
# --------------------------------------------------------------------------- #
@dataclass
class Setting:
    enabled: bool
    severity: str
    limits: Dict[str, float]


def configure(overrides: Optional[Dict[str, Any]], rules: Sequence[Rule] = RULES
              ) -> Tuple[Dict[str, Setting], List[str]]:
    """``analytics.rules`` applied to the defaults.  What makes no sense is
    ignored and named; it never silences a rule by accident."""
    out = {r.id: Setting(True, r.severity, {k: v.default for k, v in r.limits.items()})
           for r in rules}
    known, problems = {r.id: r for r in rules}, []
    for rule_id, given in (overrides or {}).items():
        rule = known.get(rule_id)
        if rule is None or not isinstance(given, dict):
            problems.append(f"analytics.rules.{rule_id}: no such rule")
            continue
        for key, value in given.items():
            where = f"analytics.rules.{rule_id}.{key}"
            if key == "enabled" and isinstance(value, bool):
                out[rule_id].enabled = value
            elif key == "severity" and value in SEVERITIES:
                out[rule_id].severity = value
            elif key in rule.limits:
                limit = rule.limits[key]
                if isinstance(value, (int, float)) and not isinstance(value, bool) \
                        and limit.low <= value <= limit.high:
                    out[rule_id].limits[key] = float(value)
                else:
                    problems.append(f"{where}: {value!r} ignored (allowed {limit.low:g} to "
                                    f"{limit.high:g})")
            else:
                problems.append(f"{where}: ignored")
    return out, problems


# --------------------------------------------------------------------------- #
#  The engine
# --------------------------------------------------------------------------- #
@dataclass
class _Track:
    """One rule on one asset: waiting to become an alert, or being one."""
    rule: Rule
    run_id: Optional[str]
    asset_id: str
    since: Tuple[int, Optional[float]]
    seen: int = 0
    alert: Optional[Dict[str, Any]] = None
    clear: Optional[Tuple[int, Optional[float]]] = None
    written_ms: int = 0
    dirty: bool = False


class Engine:
    """Runs the rules and owns the ``alerts`` table."""

    def __init__(self, store: HistoryStore, overrides: Optional[Dict[str, Any]] = None, *,
                 rules: Sequence[Rule] = RULES, now=time.time):
        self.store, self._now, self.rules = store, now, tuple(rules)
        self.settings, self.problems = configure(overrides, self.rules)
        self.views: Dict[str, RunView] = {}
        #: Rules that raised an error: they watch nothing, which must be said.
        self.failures: Dict[str, Dict[str, Any]] = {}
        self._tracks: Dict[Tuple[Optional[str], str, str], _Track] = {}
        self._recent: Dict[Tuple[Optional[str], str, str], Dict[str, Any]] = {}
        #: What is usual on this farm, for the statistical rules.
        self.baselines = Baselines(store.db, casts_doubt, now)
        self._resume()

    def _resume(self) -> None:
        """Open alerts outlive a restart: they go on, and are not raised again."""
        for row in self.store.db.execute("SELECT * FROM alerts WHERE state = 'open'").fetchall():
            row = dict(row)
            rule = next((r for r in self.rules if r.id == row["rule"]), None)
            if rule is None or not self.settings[rule.id].enabled:
                row.update(state="resolved", resolution="rule_disabled",
                           resolved_ms=int(self._now() * 1000))
                self._write(row)
                continue
            for name in ("evidence", "limits", "related"):
                row[name] = json.loads(row[name]) if row[name] else None
            run_id = None if rule.scope == "service" else row["run_id"]
            self._tracks[(run_id, rule.id, row["asset_id"])] = _Track(
                rule, run_id, row["asset_id"], (row["first_ms"], row["first_farm"]), 2, row)

    # -- input --------------------------------------------------------------------
    def view(self, run_id: str) -> Optional[RunView]:
        if run_id not in self.views:
            run = self.store.run(run_id)
            if run is None or run["state"] == "closed":
                return None
            view = self.views[run_id] = RunView(run)
            view.baselines = self.baselines
            for row in self.store.db.execute(
                    "SELECT subject, tractor_id, ms, farm FROM events WHERE run_id = ? "
                    "AND kind = 'task.missed'", (run_id,)).fetchall():
                view.missed[str(row["subject"])] = {"ms": row["ms"], "farm": row["farm"],
                                                    "tractor": row["tractor_id"]}
        return self.views[run_id]

    def observe(self, result: Result) -> None:
        """New observations, judged cycle by cycle in the order they were made."""
        received = int(self._now() * 1000)
        for run_id in result.runs:
            view = self.view(run_id)
            if view is None:
                continue
            row = self.store.run(run_id)
            if row is not None and row != view.run:
                view.run = row
                view.config = json.loads(row["config"]) if row.get("config") else {}
            for event in result.new_events:
                if event["run_id"] == run_id and event["kind"] == "task.missed":
                    view.missed[str(event["subject"])] = {
                        "ms": event["ms"], "farm": event["farm"], "tractor": event["tractor_id"]}
            if view.active:
                for asset, at_ms, reached in getattr(result, "reachable", ()):
                    if reached:
                        view.unreachable.pop(asset, None)
                    else:
                        view.unreachable.setdefault(asset, at_ms)
            rows = sorted((o for o in result.observations if o.run_id == run_id),
                          key=lambda o: o.ms)
            start: Optional[int] = None
            for seen in rows:
                if start is not None and seen.ms - start > _CYCLE_MS:
                    self._cycle(view)
                    start = None
                start = seen.ms if start is None else start
                view.take(seen, received)
            if rows or result.new_events:
                self._cycle(view)

    def _cycle(self, view: RunView) -> None:
        if view.active:
            self._judge(view, "observation", {}, view.now_ms, view.now_farm)

    def _judge(self, view: Optional[RunView], trigger: str, status: Dict[str, Any], ms: int,
               farm: Optional[float], scope: str = "run") -> None:
        for rule in self.rules:
            setting = self.settings[rule.id]
            if rule.trigger != trigger or rule.scope != scope or not setting.enabled:
                continue
            if scope == "run" and not rule.applies(view):
                continue
            if view is not None:
                view.tracked = frozenset(k[2] for k in self._tracks
                                         if k[0] == view.run_id and k[1] == rule.id)
            try:
                for finding in rule.judge(view, setting.limits, status):
                    self._apply(rule, setting, view, finding, ms, farm)
            except Exception as exc:                           # noqa: BLE001
                # One broken rule must not take the others, or the history, down.
                self.failures[rule.id] = {"error": f"{type(exc).__name__}: {exc}"[:200],
                                          "title": rule.title, "ms": int(self._now() * 1000)}

    # -- one verdict ----------------------------------------------------------------
    @staticmethod
    def _elapsed(rule: Rule, start: Tuple[int, Optional[float]], ms: int,
                 farm: Optional[float]) -> float:
        if rule.clock == "wall":
            return (ms - start[0]) / 1000.0
        if farm is not None and start[1] is not None:
            return farm - start[1]
        return (ms - start[0]) / 60_000.0

    def _apply(self, rule: Rule, setting: Setting, view: Optional[RunView], finding: Finding,
               ms: int, farm: Optional[float]) -> None:
        key = (None if rule.scope == "service" else view.run_id, rule.id, finding.asset_id)
        track, limits = self._tracks.get(key), setting.limits
        if finding.active is None:
            if track is not None and track.alert is None:
                del self._tracks[key]                   # a gap proves nothing
            return
        if not finding.active:
            if track is None:
                return
            if track.alert is None:
                del self._tracks[key]
                return
            track.clear = track.clear or (ms, farm)
            if self._elapsed(rule, track.clear, ms, farm) >= limits["clear"]:
                self._resolve(key, track.clear, "cleared")
            return
        if track is None:
            track = self._tracks[key] = _Track(rule, key[0], finding.asset_id,
                                               finding.since or (ms, farm))
        track.seen += 1
        if track.alert is not None:
            if track.clear is not None:
                track.clear = None
                track.alert["occurrences"] += 1
            self._update(track, finding, ms, farm)
        elif self._elapsed(rule, track.since, ms, farm) >= limits["hold"] \
                and (track.seen >= 2 or finding.since is not None or limits["hold"] == 0):
            self._open(key, track, setting, view, finding, ms, farm)

    def _open(self, key: Tuple[Optional[str], str, str], track: _Track, setting: Setting,
              view: Optional[RunView], finding: Finding, ms: int, farm: Optional[float]) -> None:
        rule, run_id = track.rule, view.run_id if view is not None else None
        before = self._recent.pop(key, None)
        if before is not None and before["resolution"] == "cleared" and self._elapsed(
                rule, (before["resolved_ms"], before["resolved_farm"]), track.since[0],
                track.since[1]) <= setting.limits["rejoin"]:
            before.update(state="open", resolved_ms=None, resolved_farm=None, resolution=None,
                          occurrences=before["occurrences"] + 1)
            track.alert = before
        else:
            track.alert = {
                "alert_id": str(uuid.uuid5(_NAMESPACE, "|".join(
                    (run_id or "-", rule.id, finding.asset_id, str(track.since[0]))))),
                "run_id": run_id, "rule": rule.id,
                "rule_version": finding.version or rule.version,
                "category": rule.category, "severity": finding.severity or setting.severity,
                "method": rule.method, "asset_id": finding.asset_id, "state": "open",
                "first_ms": track.since[0], "first_farm": track.since[1],
                "resolved_ms": None, "resolved_farm": None, "resolution": None, "occurrences": 1,
                "limits": dict(setting.limits), "evidence": {},
                # On the wall clock, delivery included.  A recording has none: there
                # the reading that settled it counts.
                "detected_ms": ms if view is not None and view.run["time_base"] == "recorded"
                else int(self._now() * 1000), "detected_farm": farm}
        self._update(track, finding, ms, farm)
        track.dirty = True

    def _update(self, track: _Track, finding: Finding, ms: int, farm: Optional[float]) -> None:
        alert = track.alert
        duration = self._elapsed(track.rule, (alert["first_ms"], alert["first_farm"]), ms, farm)
        evidence = {
            "observed": finding.observed, "threshold": finding.threshold,
            "context": finding.context,
            "duration": {"value": round(duration, 1),
                         "unit": "s" if track.rule.clock == "wall" else "farm min"}}
        worst = (alert["evidence"] or {}).get("worst")
        if worst is None or finding.score > worst["score"]:
            worst = {"score": round(finding.score, 4), "observed": finding.observed, "ms": ms,
                     "farm": farm}
        evidence["worst"] = worst
        changed = finding.title != alert.get("title") or alert["occurrences"] != \
            alert.get("_occurrences")
        alert.update(title=finding.title, detail=finding.detail, evidence=evidence,
                     related=sorted({finding.asset_id, *(r for r in finding.related if r)}),
                     last_ms=ms, last_farm=farm, _occurrences=alert["occurrences"])
        # Text that merely counts seconds is not worth a write every second.
        if ms - track.written_ms >= _REFRESH_MS or (changed and track.written_ms == 0):
            track.dirty = True

    def _resolve(self, key: Tuple[Optional[str], str, str], at: Tuple[int, Optional[float]],
                 resolution: str) -> None:
        track = self._tracks.pop(key)
        alert = track.alert
        if alert is None:
            return
        alert.update(state="resolved", resolved_ms=max(at[0], alert["first_ms"]),
                     resolved_farm=at[1], resolution=resolution)
        self._recent[key] = alert
        while len(self._recent) > 500:
            self._recent.pop(next(iter(self._recent)))
        self._write(alert)

    # -- once a second -----------------------------------------------------------------
    def evaluate(self, status: Dict[str, Any]) -> None:
        """Silence sends no observations, so it is judged by the clock.  Called
        inside a transaction; everything that changed is written here."""
        now = int(status["updated_ms"])
        for run_id, view in list(self.views.items()):
            view.run = self.store.run(run_id) or {**view.run, "state": "closed"}
            if view.run["state"] == "closed":
                end = (view.run.get("ended_ms") or view.run.get("last_ms") or now,
                       view.run.get("farm_end"))
                for key in [k for k in self._tracks if k[0] == run_id]:
                    self._resolve(key, end, "run_ended")
                del self.views[run_id]
                continue
            self._judge(view, "second", status, now, view.now_farm)
        live = max((v for v in self.views.values() if v.farm_clock),
                   key=lambda v: v.received_any, default=None)
        self._judge(live, "second", status, now, live.now_farm if live else None, scope="service")
        for key in [k for k in self._tracks if k[0] is not None and k[0] not in self.views]:
            # Resumed from an earlier process, and its run is over (or gone).
            run = self.store.run(key[0])
            if run is None or run["state"] == "closed":
                self._resolve(key, ((run or {}).get("ended_ms") or now,
                                    (run or {}).get("farm_end")), "run_ended")
        for track in self._tracks.values():
            if track.dirty and track.alert is not None:
                self._write(track.alert)
                track.dirty, track.written_ms = False, track.alert["last_ms"]

    def _write(self, alert: Dict[str, Any]) -> None:
        row = {k: v for k, v in alert.items() if not k.startswith("_")}
        for name in ("evidence", "limits", "related"):
            if not isinstance(row.get(name), (str, type(None))):
                row[name] = json.dumps(row[name], separators=(",", ":"), sort_keys=True)
        row["updated_ms"] = int(self._now() * 1000)
        names = list(row)
        self.store.db.execute(
            f"INSERT INTO alerts ({', '.join(names)}) VALUES ({', '.join('?' * len(names))}) "
            "ON CONFLICT (alert_id) DO UPDATE SET "
            + ", ".join(f"{n} = excluded.{n}" for n in names if n != "alert_id"),
            [row[n] for n in names])

    # -- status ----------------------------------------------------------------------------
    def status(self) -> Dict[str, Any]:
        rules: List[Dict[str, Any]] = [
            r.describe(self.settings[r.id].limits, self.settings[r.id].severity,
                       self.settings[r.id].enabled) for r in self.rules]
        return {"open": sum(1 for t in self._tracks.values() if t.alert is not None),
                "waiting": sum(1 for t in self._tracks.values() if t.alert is None),
                "problems": self.problems, "failures": dict(self.failures), "catalog": rules}


__all__ = ["ANALYTICS", "BY_ID", "COMMUNICATION", "DATA_QUALITY", "DESTINATIONS", "Engine",
           "Finding", "Limit", "RULES", "Rule", "RunView", "Setting", "casts_doubt", "configure",
           "destination", "duration", "name_of", "of_a_service", "reading"]
