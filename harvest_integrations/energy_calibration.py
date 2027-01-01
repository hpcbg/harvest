"""A calibration of the consumption model, kept apart from the model.

``tractors.model`` holds what HARVEST reckons a tractor to use: kWh per km
driven, kWh per hour of standing, and each task's own PTO power.  Those are the
NOMINAL values.  A measured mission can show that the real tractor uses
something else (docs/telemetry.md, "Why the model is 37 % high").  A correction
that follows from it is written here and not over the nominal values, so that it
can be switched off with one word and is named wherever a result is shown::

    tractors:
      model:
        calibration:
          enabled: false            # as shipped: the nominal values count
          pto_load_factor: 1.0      # x each task's pto_power_kw
          driving_kwh_per_km: null  # in place of the nominal value
          idle_kwh_per_h: null      # in place of the nominal value
          source: ""                # where the numbers come from
          fitted_on: []             # sha256 of the telemetry they were fitted to
          validation: none          # none | within_mission | independent

WHO READS IT.  Everything that turns the three parameters into energy reads them
through this module: the tasks and the tractor model of a simulated day
(main.build_simulation_config, so Operations and Live Farm alike), the battery
of the simulated devices (simulators/battery.py), and the comparison with a
measured mission (telemetry/kpi.py).  They cannot disagree about whether a
calibration counts.

ALL OR NOTHING.  A block that is switched on but cannot be read as a whole --
a factor outside its range, a word that is not a number, a key this module does
not know -- is NOT applied: the nominal values stay, and ``problems`` says why.
Half a calibration would be a third model that nobody asked for.

WHAT IT IS NOT.  A calibration is a fit, and ``validation`` is what whoever
wrote the block says about it; HARVEST shows the word and does not check it.
``within_mission`` means that parts of the very mission the numbers were fitted
to were held out; it says nothing about another mission, implement or field.
telemetry/calibration.py makes the numbers and says which of the three words
they have earned.  Nothing in HARVEST ever writes this block.

Standard library only.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, Mapping, Optional, Tuple

SCHEMA = "harvest-energy-calibration/1.0"

NONE, OFF, ON, REFUSED = "none", "off", "on", "refused"

#: What whoever wrote the block may say about it.
VALIDATION = {
    "none": "not validated",
    "within_mission": "checked only against held-out parts of the mission it was fitted to",
    "independent": "checked against a mission it was not fitted to",
}

#: Ranges outside which a value is a slip of the pen and not a calibration.
LIMITS: Dict[str, Tuple[float, float]] = {
    "pto_load_factor": (0.05, 2.0),
    "driving_kwh_per_km": (0.0, 10.0),
    "idle_kwh_per_h": (0.0, 10.0),
}
KEYS = ("enabled", *LIMITS, "source", "fitted_on", "validation", "note")
TEXT_MAX = 240


@dataclass(frozen=True)
class Calibration:
    state: str = NONE
    pto_load_factor: float = 1.0
    driving_kwh_per_km: Optional[float] = None
    idle_kwh_per_h: Optional[float] = None
    source: str = ""
    validation: str = "none"
    fitted_on: Tuple[str, ...] = ()
    problems: Tuple[str, ...] = ()

    # ---- reading ------------------------------------------------------------
    @classmethod
    def from_config(cls, cfg: Optional[Mapping[str, Any]]) -> "Calibration":
        """From a whole configuration (``tractors.model.calibration``)."""
        tractors = (cfg or {}).get("tractors")
        model = tractors.get("model") if isinstance(tractors, Mapping) else None
        return cls.from_model(model if isinstance(model, Mapping) else None)

    @classmethod
    def from_model(cls, model: Optional[Mapping[str, Any]]) -> "Calibration":
        """From ``tractors.model``.  No block at all is no calibration."""
        block = (model or {}).get("calibration")
        if block is None:
            return cls()
        if not isinstance(block, Mapping):
            return cls(state=REFUSED, problems=("calibration is not a block of settings",))
        problems = [f"{key}: not a setting of a calibration" for key in block if key not in KEYS]
        enabled = block.get("enabled", False)
        if not isinstance(enabled, bool):
            problems.append(f"enabled: {enabled!r} is neither true nor false")
            enabled = True                       # it was meant to count: say why it does not
        values: Dict[str, Optional[float]] = {}
        for name, (low, high) in LIMITS.items():
            given = block.get(name)
            if given is None:
                values[name] = None
                continue
            try:
                if isinstance(given, bool):
                    raise ValueError
                value = float(given)
            except (TypeError, ValueError):
                problems.append(f"{name}: {given!r} is not a number")
                continue
            if not math.isfinite(value) or not low <= value <= high:
                problems.append(f"{name}: {given!r} is outside {low:g} to {high:g}")
                continue
            values[name] = value
        validation = str(block.get("validation") or "none").strip().lower()
        if validation not in VALIDATION:
            problems.append(f"validation: {block.get('validation')!r} is none of "
                            + ", ".join(VALIDATION))
            validation = "none"
        fitted = block.get("fitted_on") or ()
        if isinstance(fitted, str):
            fitted = (fitted,)
        if not isinstance(fitted, (list, tuple)) or not all(isinstance(f, str) for f in fitted):
            problems.append("fitted_on: has to be a list of sha256 sums")
            fitted = ()
        state = OFF if not enabled else (REFUSED if problems else ON)
        return cls(
            state=state,
            pto_load_factor=1.0 if values.get("pto_load_factor") is None
            else values["pto_load_factor"],
            driving_kwh_per_km=values.get("driving_kwh_per_km"),
            idle_kwh_per_h=values.get("idle_kwh_per_h"),
            source=str(block.get("source") or "").strip()[:TEXT_MAX],
            validation=validation,
            fitted_on=tuple(f.strip().lower() for f in fitted if f.strip()),
            problems=tuple(problems))

    # ---- what counts ---------------------------------------------------------
    @property
    def applied(self) -> bool:
        return self.state == ON

    @property
    def changes(self) -> bool:
        """It is applied and a number really differs from the nominal model."""
        return self.applied and (self.pto_load_factor != 1.0
                                 or self.driving_kwh_per_km is not None
                                 or self.idle_kwh_per_h is not None)

    def pto_kw(self, rated_kw: float) -> float:
        """The mean draw of PTO work at a task's configured PTO power."""
        return rated_kw * self.pto_load_factor if self.applied else rated_kw

    def driving(self, nominal: float) -> float:
        if self.applied and self.driving_kwh_per_km is not None:
            return self.driving_kwh_per_km
        return nominal

    def idle(self, nominal: float) -> float:
        if self.applied and self.idle_kwh_per_h is not None:
            return self.idle_kwh_per_h
        return nominal

    def fitted_to(self, sha256: Optional[str]) -> bool:
        """These numbers were fitted to the file with this checksum: comparing
        the model with that file again shows the fit, not how good the model is."""
        return bool(sha256) and str(sha256).strip().lower() in self.fitted_on

    # ---- what is shown ---------------------------------------------------------
    def label(self) -> str:
        """One sentence for wherever a result of the model is shown."""
        if self.state == NONE:
            return "Nominal consumption model: no calibration is configured."
        if self.state == OFF:
            return "Nominal consumption model: a calibration is configured and switched off."
        if self.state == REFUSED:
            return ("Nominal consumption model: the configured calibration was NOT applied ("
                    + "; ".join(self.problems) + ").")
        if not self.changes:
            return "Nominal consumption model: the calibration is switched on and changes nothing."
        parts = []
        if self.pto_load_factor != 1.0:
            parts.append(f"PTO work at {self.pto_load_factor:g} of each task's PTO power")
        if self.driving_kwh_per_km is not None:
            parts.append(f"{self.driving_kwh_per_km:g} kWh per km driven")
        if self.idle_kwh_per_h is not None:
            parts.append(f"{self.idle_kwh_per_h:g} kWh per hour of standing")
        return ("CALIBRATED consumption model: " + ", ".join(parts)
                + (f" (source: {self.source})" if self.source else " (no source stated)")
                + f". Stated validation: {VALIDATION[self.validation]}.")

    def document(self) -> Dict[str, Any]:
        return {
            "schema": SCHEMA, "state": self.state, "applied": self.applied,
            "changes": self.changes,
            "pto_load_factor": self.pto_load_factor if self.applied else 1.0,
            "driving_kwh_per_km": self.driving_kwh_per_km if self.applied else None,
            "idle_kwh_per_h": self.idle_kwh_per_h if self.applied else None,
            "source": self.source, "validation": self.validation,
            "validation_means": VALIDATION[self.validation],
            "fitted_on": list(self.fitted_on), "problems": list(self.problems),
            "label": self.label(),
        }


def effective_model(model: Optional[Mapping[str, Any]]) -> Dict[str, Any]:
    """``tractors.model`` as the consumption model really uses it: the two rates
    replaced where an applied calibration says so, and the PTO factor beside them.
    The nominal values stay readable under ``nominal``."""
    model = dict(model or {})
    calibration = Calibration.from_model(model)
    out = {key: value for key, value in model.items() if key != "calibration"}
    nominal = {}
    for name, use in (("driving_kwh_per_km", calibration.driving),
                      ("idle_kwh_per_h", calibration.idle)):
        if out.get(name) is None:
            continue
        try:
            nominal[name] = float(out[name])
        except (TypeError, ValueError):
            continue
        out[name] = use(nominal[name])
    out["pto_load_factor"] = calibration.pto_load_factor if calibration.applied else 1.0
    out["nominal"] = nominal
    out["calibration"] = calibration.document()
    return out


__all__ = ["Calibration", "KEYS", "LIMITS", "NONE", "OFF", "ON", "REFUSED", "SCHEMA",
           "VALIDATION", "effective_model"]
