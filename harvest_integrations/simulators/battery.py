"""The energy balance of a simulated tractor battery.

ONE BALANCE FOR EVERY ENGINE.  Lightweight, MuJoCo and Isaac Sim move tractors;
none of them keeps a battery.  This is the only place where a simulated battery
is charged or drained, and it runs in the device simulator, which is where every
battery reading comes from.

    energy now = energy when the farm day began
               + charged    what the charger delivered x charging_efficiency
               - V2L        what the tractor gave back to the farm
               - driving    accepted metres / 1000     x driving_kwh_per_km
               - PTO work   the task's own PTO power   x farm hours really worked
               - standby    farm hours without driving and without PTO work
                                                       x idle_kwh_per_h

It is the formula that the comparison with the real tractor uses
(telemetry/kpi.py, "HARVEST model applied to the measured profile"), with the
parameters of the active farm profile (tractors.model).  It is an ESTIMATE from
configured values, not a measurement.

A CALIBRATION that is switched on (tractors.model.calibration, read by
energy_calibration.py) replaces the kWh per km and per hour of standing here; its
PTO factor is already in the PTO power that HARVEST names with each task.  None
is switched on as shipped.

WHICH LOADS CAN COEXIST.  Driving and PTO work add up, because the kWh per km
hold no PTO work.  Standby is what is left when neither runs, so it never adds to
them.  Charging and V2L go on whatever the tractor does.

WHAT IS NOT IN IT.  Solar panels on a tractor's roof, slopes, soil, a towed load,
heat, cold and ageing.  Standby runs day and night, as in Operations; the real
tractor is switched off at night and uses less.

THE INPUT comes as running totals (activity.py).  :class:`ActivityMeter` takes
each metre and minute once, whatever happens to the documents on their way.
Without documents nothing is drained: silence is no work.

Standard library only.
"""
from __future__ import annotations

import math
import time
from collections import deque
from dataclasses import dataclass
from typing import Any, Callable, Deque, Dict, List, Mapping, NamedTuple, Optional, Tuple

from ..activity import HELD, NONE, Totals, read
from ..energy_calibration import Calibration

#: Which balance this is.  A reading from before it has none, and never fell by
#: driving or work: whoever judges stored readings has to know (analytics/rules.py).
MODEL_VERSION = 1

#: A battery at this level drives and works no more.  The stop takes a few seconds
#: to reach the tractor, and what is left covers them: 2 % of 44.8 kWh runs a
#: 10 kW PTO for five farm minutes, which are five seconds.
EMPTY_PCT = 2.0
#: From here on it does again.  Above the level it stopped at, so that a tractor
#: does not stop and go while it is being charged.
USABLE_PCT = 3.0
#: A full tractor that stays at its charger is not charged again before it has
#: fallen to this level.
RECHARGE_PCT = 98.0
#: The steps in which the level is reported (opcua_server.py): recorded with every
#: run, because a change smaller than this cannot be seen.
SOC_STEP_PCT = 0.01
#: A pause that HARVEST no longer confirms is over (it repeats itself every
#: activity.REPEAT_S): the devices go on by themselves, as without HARVEST.
SILENT_S = 30.0


class EnergyModel(NamedTuple):
    """The parameters, from ``tractors.model`` of the active farm profile."""
    driving_kwh_per_km: float = 0.5
    idle_kwh_per_h: float = 0.3
    charging_efficiency: float = 0.95

    @classmethod
    def from_config(cls, cfg: Optional[Mapping[str, Any]]) -> "EnergyModel":
        given = ((cfg or {}).get("tractors") or {}).get("model") or {}
        out = {}
        for name, default in cls._field_defaults.items():
            try:
                value = float(given.get(name, default))
            except (TypeError, ValueError):
                value = math.nan
            valid = value >= 0.0 and (name != "charging_efficiency" or 0.0 < value <= 1.0)
            out[name] = value if valid and math.isfinite(value) else default
        calibration = Calibration.from_model(given)
        out["driving_kwh_per_km"] = calibration.driving(out["driving_kwh_per_km"])
        out["idle_kwh_per_h"] = calibration.idle(out["idle_kwh_per_h"])
        return cls(**out)


@dataclass
class EnergyUse:
    """Where the energy of one farm day came from and went, in kWh at the battery."""
    start_kwh: float
    driving_kwh: float = 0.0
    pto_kwh: float = 0.0
    standby_kwh: float = 0.0
    charged_kwh: float = 0.0
    v2l_kwh: float = 0.0
    #: Asked for by driving and PTO work when the battery had nothing left.  Not
    #: taken from it, so not part of the balance.
    short_kwh: float = 0.0
    #: The metres behind ``driving_kwh``, to compare with the odometer.
    distance_m: float = 0.0

    def expected_kwh(self) -> float:
        """What has to be in the battery now, if nothing is missing here."""
        return (self.start_kwh + self.charged_kwh - self.v2l_kwh
                - self.driving_kwh - self.pto_kwh - self.standby_kwh)


class ActivityMeter:
    """Takes the documents about one tractor and hands out what is new in them.

    IN ORDER.  A document counts when its number is higher than the last one of
    the same source.  When another source speaks (HARVEST was restarted), the old
    one has had its say: what still arrives from it is refused.

    FROM WHERE.  A source that began to count while this device was running counts
    from zero.  For one that is older than this device, the device was restarted
    under way: what it says first is the baseline, because the battery of before
    is gone as well.  Totals that fall have been reset: a new baseline too, and
    nothing is drained for it.
    """

    def __init__(self, tractor: str, now: Optional[Callable[[], float]] = None):
        self.tractor, self._now = tractor, now or time.monotonic
        self._born = self._now()
        self.state, self.run, self.seq = NONE, None, 0
        #: HARVEST has given the tractor a task.  Kept until it says otherwise.
        self.busy = False
        self._source: Optional[str] = None
        self._former: Deque[str] = deque(maxlen=32)
        self._text: Optional[str] = None
        self._seen = Totals()
        self._due: List[Tuple[Optional[str], Totals]] = []
        self._heard: Optional[float] = None
        self.counted: Dict[str, int] = {"taken": 0, "late": 0, "refused": 0, "reset": 0}

    @property
    def distance_m(self) -> float:
        """What the source in hand has counted: only differences mean anything."""
        return self._seen.distance_m

    @property
    def held(self) -> bool:
        """The farm day is paused: nothing flows into or out of the battery.  Only
        as long as HARVEST goes on saying so."""
        return self.state == HELD and self._now() - self._heard <= SILENT_S

    def offer(self, text: Any) -> None:
        """What is written on the device now, whether it is news or not."""
        if not text or text == self._text:
            return
        self._text = text
        try:
            document = read(str(text))
            if document.tractor != self.tractor:
                raise ValueError("about another tractor")
        except ValueError:
            self.counted["refused"] += 1
            return
        if document.source in self._former or (
                document.source == self._source and document.seq < self.seq):
            self.counted["late"] += 1
            return
        if document.source != self._source:
            if self._source is not None:
                self._former.append(self._source)
            self._source = document.source
            ours = document.age_s <= self._now() - self._born
            self._seen = Totals() if ours else document.totals
        elif document.seq == self.seq:
            self._heard = self._now()                        # said again: HARVEST is there
            return
        self.seq, self.state, self._heard = document.seq, document.state, self._now()
        self.busy = document.busy
        self.counted["taken"] += 1
        if document.run is not None and document.run != self.run:
            if min(document.since.minus(self._seen)) >= 0.0:
                self._count(document.since)                  # the rest of the day before
            self.run = document.run
            self._due.append((self.run, Totals()))
        self._count(document.totals)

    def _count(self, totals: Totals) -> None:
        new, self._seen = totals.minus(self._seen), totals
        if min(new) < 0.0:
            self.counted["reset"] += 1
        elif max(new) > 0.0:
            due = self._due.pop()[1] if self._due and self._due[-1][0] == self.run else Totals()
            self._due.append((self.run, due.plus(new)))

    def take(self) -> List[Tuple[Optional[str], Totals]]:
        """What was done since the last call, by farm day.  Each part once."""
        due, self._due = self._due, []
        return due


__all__ = ["ActivityMeter", "EMPTY_PCT", "EnergyModel", "EnergyUse", "MODEL_VERSION",
           "RECHARGE_PCT", "SILENT_S", "SOC_STEP_PCT", "USABLE_PCT"]
