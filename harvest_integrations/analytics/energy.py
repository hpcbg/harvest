"""What a run's simulated batteries should have done, worked out from other readings.

The device simulator keeps the balance itself (simulators/battery.py).  This is
the same model, with the parameters the run recorded about itself, applied to
what was stored INDEPENDENTLY of the battery: the odometer, the work, the
charger's power and the clock.  So a battery reading can be checked against
something else than itself.

Two kinds of runs have no such model, and in both a level that stands still
during work is no surprise: one from before the model says nothing about it
(``energy_model`` is missing), and devices without one say so (``null``).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, Mapping, NamedTuple, Optional

#: A level has to be expected to move this far before its standing still means
#: anything (percentage points) ...
CHANGE_PCT = 0.1
#: ... and at least this many of the steps in which it is reported.
STEPS = 10


class Model(NamedTuple):
    version: int
    capacity_kwh: float
    driving_kwh_per_km: float
    idle_kwh_per_h: float
    charging_efficiency: float
    soc_step_pct: float
    pto_kw: Dict[str, float]                    # by task; a task not in it draws nothing

    def visible_pct(self, wanted: float = CHANGE_PCT) -> float:
        """The smallest change whose absence says something about the reading."""
        return max(wanted, STEPS * self.soc_step_pct)

    def at_battery(self, charger_kwh: float) -> float:
        """What a charger's energy means for the battery (negative: V2L)."""
        return charger_kwh * (self.charging_efficiency if charger_kwh > 0.0 else 1.0)


@dataclass
class Flows:
    """What went into and out of one battery over some time, in kWh at the battery."""
    metres: float = 0.0
    driving_kwh: float = 0.0
    pto_min: float = 0.0
    pto_kwh: float = 0.0
    standby_kwh: float = 0.0
    charged_kwh: float = 0.0                    # negative: given back to the farm (V2L)

    @property
    def used_kwh(self) -> float:
        return self.driving_kwh + self.pto_kwh + self.standby_kwh

    def drive(self, model: Model, metres: float) -> None:
        self.metres += metres
        self.driving_kwh += metres / 1000.0 * model.driving_kwh_per_km

    def work(self, model: Model, task: Any, minutes: float) -> None:
        """Working minutes; they count only if the task uses the PTO."""
        power = model.pto_kw.get(str(task), 0.0)
        if power > 0.0:
            self.pto_min += minutes
            self.pto_kwh += power * minutes / 60.0

    def stand(self, model: Model, minutes: float) -> None:
        self.standby_kwh += model.idle_kwh_per_h * minutes / 60.0

    def certain_pct(self, model: Model) -> float:
        """By how much the level must have changed, at the least (percentage
        points; negative: fallen).

        Reckoned with and without standby demand, and the smaller change counts:
        a tractor that merely stands there, with a task or without, is no
        evidence.  Charging and use that cancel each other are none either.
        """
        active = self.charged_kwh - self.driving_kwh - self.pto_kwh
        both = active, active - self.standby_kwh
        if min(both) < 0.0 < max(both):
            return 0.0
        return 100.0 * min(both, key=abs) / model.capacity_kwh


def model_of(config: Mapping[str, Any]) -> Optional[Model]:
    """The model a run's batteries follow, or None: driving and work cost them
    nothing.  What came over a broker may be anything, so it is checked."""
    given = config.get("energy_model")
    if not isinstance(given, dict):
        return None

    def number(value: Any) -> float:
        value = float(value)
        if not math.isfinite(value) or value < 0.0:
            raise ValueError("not a quantity")
        return value

    try:
        model = Model(
            int(given["version"]), number(given["capacity_kwh"]),
            number(given["driving_kwh_per_km"]), number(given["idle_kwh_per_h"]),
            number(given["charging_efficiency"]), number(given["soc_step_pct"]),
            {str(task): number(kw) for task, kw in (given.get("pto_kw") or {}).items()})
    except (AttributeError, KeyError, TypeError, ValueError):
        return None
    return model if model.version >= 1 and model.capacity_kwh > 0.0 else None


__all__ = ["CHANGE_PCT", "Flows", "Model", "STEPS", "model_of"]
