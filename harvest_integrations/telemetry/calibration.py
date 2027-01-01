"""
Fit the consumption model to a measured mission -- and say how far the fit goes.

    python -m harvest_integrations.telemetry.calibration telemetry/telemetria_mision_63.csv
    python -m harvest_integrations.telemetry.calibration <csv> --json fit.json
    python -m harvest_integrations.telemetry.calibration <csv> --check <another mission.csv>

THE MODEL is the one of kpi.py and simulators/battery.py::

    E = PTO draw x PTO hours + driving_kwh_per_km x km + idle_kwh_per_h x idle hours

TWO FORMS of calibration (harvest_integrations/energy_calibration.py applies them):

``pto``   one number, ``pto_load_factor``: the mean draw of PTO work as a share of
          the configured PTO power.  Driving and standing keep their nominal values.
``full``  three numbers: the factor, ``driving_kwh_per_km`` and ``idle_kwh_per_h``.

HOW A NUMBER IS MADE.  Each is the ratio that reproduces its own operating
regime (analysis.py, exclusive regimes), so each can be said in one sentence::

    idle_kwh_per_h     = energy / hours    standing, PTO off          (full only)
    driving_kwh_per_km = energy / km       moving, PTO off            (full only)
    PTO draw           = (energy with the PTO on - driving_kwh_per_km x km driven
                          with the PTO on) / hours with the PTO on
    pto_load_factor    = PTO draw / configured pto_power_kw

No least squares and no optimiser: nothing is tuned until a total agrees.

HOW FAR IT GOES.  Three different things, and they are kept apart everywhere:

* IN SAMPLE -- the fit applied to the data it was made from.  For ``full`` the
  error is zero by construction.  It is shown so that nobody has to wonder, and
  it is evidence of nothing.
* HELD OUT, WITHIN THE MISSION -- fitted to all days but one and applied to the
  day left out, in turn; the same for every block of powered time.  The tractor,
  the implement, the field and the week are those of the fit: this shows whether
  the numbers are stable inside one mission.  It is NOT an independent validation.
* INDEPENDENT -- applied to a mission that had no part in the fit (``--check``).
  There is one recorded mission, so there is none yet.  The check refuses the
  file the fit was made from and a file that carries the same mission number.

WHAT COMES OUT is a report and a block for ``config.local.yaml``, printed.  This
module writes no configuration: whether a fit is used is a person's decision.

Standard library and PyYAML only.
"""
from __future__ import annotations

import argparse
import datetime as _dt
import json
import sys
from collections import OrderedDict
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, NamedTuple, Optional, Sequence

from .analysis import DEFAULT_GAP_CAP_S, MissionAnalysis
from .kpi import MIN_REGIME_H, MIN_REGIME_KM, load_model, sha256_file

SCHEMA = "harvest-energy-calibration-fit/1.0"
FORMS = ("pto", "full")
REGIMES = ("pto_moving", "pto_stationary", "moving_no_pto", "stationary_no_pto")
#: ``full`` is preferred to ``pto`` only when it is this much better on held-out
#: days (points of energy-weighted error): two more numbers have to earn their place.
FULL_HAS_TO_GAIN_PTS = 2.0
#: Below this share of the configured transit speed, a measured cost per km says
#: nothing about transit.
TRANSIT_SPEED_SHARE = 0.5
#: How many held-out parts the text lists; the report has all of them.
TEXT_FOLDS = 12

IN_SAMPLE_NOTE = ("the fit applied to the data it was made from: shows that the arithmetic is "
                  "right, and nothing about how good the calibration is")
WITHIN_NOTE = ("fitted without the part that is predicted, but to the same tractor, implement, "
               "field and days: stability inside one mission, NOT an independent validation")
NO_INDEPENDENT = ("no mission that had no part in the fit was given (--check): the calibration "
                  "is not independently validated")


def _r(value: Optional[float], nd: int = 3) -> Optional[float]:
    return None if value is None else round(float(value), nd)


def _pct(predicted: float, measured: float) -> Optional[float]:
    return None if not measured else (predicted - measured) / abs(measured) * 100.0


class Sums(NamedTuple):
    """Hours, km and kWh of some blocks, by what the model makes of them."""
    pto_h: float = 0.0
    pto_kwh: float = 0.0
    pto_km: float = 0.0
    free_h: float = 0.0          # moving, PTO off
    free_kwh: float = 0.0
    free_km: float = 0.0
    idle_h: float = 0.0          # standing, PTO off
    idle_kwh: float = 0.0
    still_h: float = 0.0         # standing, PTO on (part of pto_*): the cross-check
    still_kwh: float = 0.0

    @classmethod
    def of(cls, blocks: Sequence[Mapping[str, Any]]) -> "Sums":
        t = dict.fromkeys(cls._fields, 0.0)
        for block in blocks:
            regimes = block.get("regimes") or {}

            def part(name: str) -> tuple:
                reg = regimes.get(name) or {}
                km = reg.get("allocated_distance_km")
                if km is None:
                    km = reg.get("speed_integral_km") or 0.0
                return (reg.get("hours") or 0.0), (reg.get("energy_kwh") or 0.0), km
            for name in ("pto_moving", "pto_stationary"):
                h, e, km = part(name)
                t["pto_h"] += h; t["pto_kwh"] += e; t["pto_km"] += km
            h, e, _ = part("pto_stationary")
            t["still_h"] += h; t["still_kwh"] += e
            h, e, km = part("moving_no_pto")
            t["free_h"] += h; t["free_kwh"] += e; t["free_km"] += km
            h, e, _ = part("stationary_no_pto")
            t["idle_h"] += h; t["idle_kwh"] += e
        return cls(**t)

    @property
    def measured_kwh(self) -> float:
        return self.pto_kwh + self.free_kwh + self.idle_kwh

    @property
    def hours(self) -> float:
        return self.pto_h + self.free_h + self.idle_h


class Parameters(NamedTuple):
    pto_kw: float
    driving_kwh_per_km: float
    idle_kwh_per_h: float

    def energy(self, s: Sums) -> float:
        return (self.pto_kw * s.pto_h + self.driving_kwh_per_km * (s.pto_km + s.free_km)
                + self.idle_kwh_per_h * s.idle_h)

    def terms(self, s: Sums) -> Dict[str, float]:
        return {"pto_active": self.pto_kw * s.pto_h + self.driving_kwh_per_km * s.pto_km,
                "driving_no_pto": self.driving_kwh_per_km * s.free_km,
                "idle": self.idle_kwh_per_h * s.idle_h}


def nominal_parameters(model: Mapping[str, Any]) -> Parameters:
    """The three nominal values of ``tractors.model``; a ValueError names what is missing."""
    missing = [name for name in ("pto_power_kw", "driving_kwh_per_km", "idle_kwh_per_h")
               if model.get(name) is None]
    if missing:
        raise ValueError("tractors.model lacks " + ", ".join(missing))
    return Parameters(float(model["pto_power_kw"]), float(model["driving_kwh_per_km"]),
                      float(model["idle_kwh_per_h"]))


def fit(s: Sums, nominal: Parameters, form: str) -> Optional[Parameters]:
    """The parameters that reproduce the regimes of ``s``; None without PTO work.

    A regime without data leaves its parameter nominal: nothing is invented."""
    if form not in FORMS:
        raise ValueError(f"unknown form {form!r}")
    if s.pto_h <= 0.0:
        return None
    driving, idle = nominal.driving_kwh_per_km, nominal.idle_kwh_per_h
    if form == "full":
        if s.free_km > 0.0:
            driving = s.free_kwh / s.free_km
        if s.idle_h > 0.0:
            idle = s.idle_kwh / s.idle_h
    pto_kw = max(0.0, (s.pto_kwh - driving * s.pto_km) / s.pto_h)
    return Parameters(pto_kw, driving, idle)


def _parameters_doc(p: Parameters, nominal: Parameters, form: str) -> Dict[str, Any]:
    return {"pto_load_factor": _r(p.pto_kw / nominal.pto_kw, 4) if nominal.pto_kw else None,
            "pto_draw_kw": _r(p.pto_kw), "driving_kwh_per_km": _r(p.driving_kwh_per_km, 4),
            "idle_kwh_per_h": _r(p.idle_kwh_per_h, 4),
            "fitted": ["pto_load_factor"] + (["driving_kwh_per_km", "idle_kwh_per_h"]
                                             if form == "full" else [])}


def held_out(blocks: Sequence[Mapping[str, Any]], nominal: Parameters, form: str,
             key: Callable[[Mapping[str, Any]], str], what: str) -> Dict[str, Any]:
    """Leave one group out, fit to the rest, predict the group; for every group."""
    groups: "OrderedDict[str, List[Mapping[str, Any]]]" = OrderedDict()
    for block in blocks:
        groups.setdefault(key(block), []).append(block)
    if len(groups) < 2:
        return {"state": "not_possible", "unit": what,
                "why": f"the data hold only one {what}: nothing can be left out"}
    folds: List[Dict[str, Any]] = []
    predicted = measured = absolute = nominal_pred = nominal_abs = 0.0
    fits: List[Parameters] = []
    for name, held in groups.items():
        rest = Sums.of([b for other, bs in groups.items() if other != name for b in bs])
        test = Sums.of(held)
        p = fit(rest, nominal, form)
        fold: Dict[str, Any] = {"held_out": name, "hours": _r(test.hours),
                                "measured_kwh": _r(test.measured_kwh)}
        if p is None or test.measured_kwh <= 0.0:
            fold.update(state="no_fit", why=("no PTO work outside it" if p is None
                                             else "no measured energy in it"))
            folds.append(fold)
            continue
        fits.append(p)
        e, n = p.energy(test), nominal.energy(test)
        predicted += e; measured += test.measured_kwh; absolute += abs(e - test.measured_kwh)
        nominal_pred += n; nominal_abs += abs(n - test.measured_kwh)
        fold.update(state="predicted", predicted_kwh=_r(e), error_pct=_r(_pct(e, test.measured_kwh), 1),
                    nominal_kwh=_r(n), nominal_error_pct=_r(_pct(n, test.measured_kwh), 1),
                    fitted_without_it=_parameters_doc(p, nominal, form))
        folds.append(fold)
    done = [f for f in folds if f["state"] == "predicted"]
    if len(done) < 2:
        return {"state": "not_possible", "unit": what, "folds": folds,
                "why": f"fewer than two {what}s could be predicted from the others"}
    worst = max(done, key=lambda f: abs(f["error_pct"]))
    return {
        "state": "done", "unit": what, "folds": folds,
        "pooled_error_pct": _r(_pct(predicted, measured), 1),
        "weighted_abs_error_pct": _r(absolute / measured * 100.0, 1),
        "worst": {"held_out": worst["held_out"], "error_pct": worst["error_pct"],
                  "measured_kwh": worst["measured_kwh"]},
        "nominal_pooled_error_pct": _r(_pct(nominal_pred, measured), 1),
        "nominal_weighted_abs_error_pct": _r(nominal_abs / measured * 100.0, 1),
        "parameter_range": {
            "pto_load_factor": [_r(min(p.pto_kw for p in fits) / nominal.pto_kw, 4),
                                _r(max(p.pto_kw for p in fits) / nominal.pto_kw, 4)]
            if nominal.pto_kw else None,
            "driving_kwh_per_km": [_r(min(p.driving_kwh_per_km for p in fits), 4),
                                   _r(max(p.driving_kwh_per_km for p in fits), 4)],
            "idle_kwh_per_h": [_r(min(p.idle_kwh_per_h for p in fits), 4),
                               _r(max(p.idle_kwh_per_h for p in fits), 4)]},
        "note": WITHIN_NOTE,
    }


def _form(blocks: Sequence[Mapping[str, Any]], whole: Sums, nominal: Parameters,
          form: str, eco_speed: Optional[float]) -> Dict[str, Any]:
    p = fit(whole, nominal, form)
    if p is None:
        return {"state": "no_fit", "why": "no time with the PTO on in the data"}
    flags: List[str] = []
    if whole.pto_h < MIN_REGIME_H:
        flags.append(f"low confidence: only {whole.pto_h:.2f} h with the PTO on")
    if form == "full":
        if whole.free_km <= 0.0:
            flags.append("driving_kwh_per_km left nominal: no driving with the PTO off")
        elif whole.free_h < MIN_REGIME_H or whole.free_km < MIN_REGIME_KM:
            flags.append(f"driving_kwh_per_km is low confidence: {whole.free_h:.2f} h and "
                         f"{whole.free_km:.2f} km of driving with the PTO off")
        if whole.free_h > 0.0 and eco_speed:
            speed = whole.free_km / whole.free_h
            if speed < TRANSIT_SPEED_SHARE * float(eco_speed):
                flags.append(f"driving_kwh_per_km was measured at {speed:.1f} km/h; HARVEST "
                             f"applies it to transit at {float(eco_speed):g} km/h, which the "
                             "data do not cover")
        if whole.idle_h <= 0.0:
            flags.append("idle_kwh_per_h left nominal: no standing with the PTO off")
        elif whole.idle_h < MIN_REGIME_H:
            flags.append(f"idle_kwh_per_h is low confidence: only {whole.idle_h:.2f} h")
    if p.pto_kw <= 0.0:
        flags.append("driving alone explains more than the energy measured with the PTO on: "
                     "the model does not describe these data")
    energy = p.energy(whole)
    return {
        "state": "fitted", "parameters": _parameters_doc(p, nominal, form), "flags": flags,
        "in_sample": {"model_kwh": _r(energy), "measured_kwh": _r(whole.measured_kwh),
                      "error_pct": _r(_pct(energy, whole.measured_kwh), 1),
                      "terms_kwh": {k: _r(v) for k, v in p.terms(whole).items()},
                      "note": IN_SAMPLE_NOTE + ("; zero by construction for this form"
                                                if form == "full" else "")},
        "held_out": {
            "by_day": held_out(blocks, nominal, form, lambda b: str(b.get("day")), "day"),
            "by_block": held_out(
                blocks, nominal, form,
                lambda b: f"{b.get('index')} ({str(b.get('start'))[5:16].replace('T', ' ')})",
                "block")},
    }


def _eligible(doc: Dict[str, Any], whole: Sums, form: str) -> bool:
    if doc.get("state") != "fitted" or whole.pto_h < MIN_REGIME_H:
        return False
    if form == "full" and (whole.free_h < MIN_REGIME_H or whole.free_km < MIN_REGIME_KM
                           or whole.idle_h < MIN_REGIME_H):
        return False
    return (doc["parameters"]["pto_draw_kw"] or 0.0) > 0.0


def _held(doc: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """The hold-out that counts: by day where there are days, else by block."""
    for part in (doc["held_out"]["by_day"], doc["held_out"]["by_block"]):
        if part["state"] == "done":
            return part
    return None


def _choose(forms: Dict[str, Dict[str, Any]], whole: Sums) -> Dict[str, Any]:
    """The simplest form that the data carry; fixed rules, stated with the choice.

    No form is recommended that, held out, is not better than the nominal model:
    a calibration that cannot predict the parts it has not seen is no gain,
    however well it fits the whole."""
    able = {form: _eligible(forms[form], whole, form) for form in FORMS}
    if not able["pto"]:
        return {"form": None, "why": (f"fewer than {MIN_REGIME_H:g} h with the PTO on: too "
                                      "little to calibrate anything")}
    for form in FORMS:
        held = _held(forms[form]) if able[form] else None
        if held and held["weighted_abs_error_pct"] >= held["nominal_weighted_abs_error_pct"]:
            able[form] = False
            forms[form]["flags"].append(
                f"held out by {held['unit']}, it is no better than the nominal model "
                f"({held['weighted_abs_error_pct']:g} % against "
                f"{held['nominal_weighted_abs_error_pct']:g} %)")
    if not able["pto"] and not able["full"]:
        return {"form": None, "why": ("held out, no calibration predicts the parts it has not "
                                      "seen better than the nominal model does: these data "
                                      "carry none")}

    def score(form: str) -> Optional[float]:
        held = _held(forms[form])
        return None if held is None else held["weighted_abs_error_pct"]
    if not able["full"]:
        return {"form": "pto", "why": ("the PTO factor alone: the data do not carry a number "
                                       "of their own for driving and for standing")}
    one, three = score("pto"), score("full")
    if not able["pto"] or (one is not None and three is not None
                           and one - three > FULL_HAS_TO_GAIN_PTS):
        return {"form": "full", "why": ("held out, the three numbers are better than the "
                                        "factor alone by more than "
                                        f"{FULL_HAS_TO_GAIN_PTS:g} points")}
    return {"form": "pto", "why": ("the PTO factor alone: held out, the three numbers are not "
                                   f"{FULL_HAS_TO_GAIN_PTS:g} points better than it")}


def _level(doc: Dict[str, Any]) -> str:
    held = doc["held_out"]
    return "within_mission" if "done" in (held["by_day"]["state"],
                                          held["by_block"]["state"]) else "none"


def _config_block(doc: Dict[str, Any], form: str, level: str, source: Dict[str, Any],
                  missions: Sequence[str]) -> Dict[str, Any]:
    p = doc["parameters"]
    block: Dict[str, Any] = {"enabled": True, "pto_load_factor": _r(p["pto_load_factor"], 3)}
    if form == "full":
        block["driving_kwh_per_km"] = _r(p["driving_kwh_per_km"], 2)
        block["idle_kwh_per_h"] = _r(p["idle_kwh_per_h"], 3)
    where = "mission " + ", ".join(missions) if missions else "a telemetry file"
    held = _held(doc)
    if held is not None:
        quality = (f"; held-out {held['unit']}s {held['weighted_abs_error_pct']:g} % "
                   f"(worst {held['worst']['error_pct']:+g} %)")
    else:
        quality = "; nothing could be held out"
    block["source"] = f"{where}, {form} form{quality}"
    block["fitted_on"] = [source["sha256"]] if source.get("sha256") else []
    block["validation"] = level
    return block


def calibrate(result: Dict[str, Any], model: Mapping[str, Any], *,
              source: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """The calibration report of one analysed mission (``MissionAnalysis.run()``)."""
    import yaml

    source = dict(source or {})
    base = {"schema": SCHEMA,
            "generated_at": _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "input": source, "applied_to_config": False,
            "note": ("A report, not a setting: nothing here is written to config.yaml or "
                     "config.local.yaml.")}
    if not result or "error" in result:
        return {**base, "state": "empty", "error": (result or {}).get("error", "no analysis")}
    try:
        nominal = nominal_parameters(model)
    except ValueError as exc:
        return {**base, "state": "empty", "error": str(exc)}
    blocks = result.get("blocks") or []
    whole = Sums.of(blocks)
    if whole.hours <= 0.0:
        return {**base, "state": "empty",
                "error": "no classified powered time (needs PtoLed and SpeedDisplay)"}
    missions = (result.get("mission") or {}).get("mission_ids") or []
    forms = {form: _form(blocks, whole, nominal, form, model.get("eco_speed_kmh"))
             for form in FORMS}
    nominal_kwh = nominal.energy(whole)
    choice = _choose(forms, whole)
    recommended: Dict[str, Any] = dict(choice)
    level = "none"
    if choice["form"]:
        level = _level(forms[choice["form"]])
        block = _config_block(forms[choice["form"]], choice["form"], level, source, missions)
        recommended["config"] = {"tractors": {"model": {"calibration": block}}}
        recommended["yaml"] = yaml.safe_dump(recommended["config"], sort_keys=False,
                                             allow_unicode=True, width=120)
        recommended["for_file"] = "config.local.yaml (or a HARVEST_CONFIG_PROFILE overlay)"
    full = forms["full"]
    cross = None
    if full.get("state") == "fitted" and whole.still_h > 0.0:
        net, still = full["parameters"]["pto_draw_kw"], whole.still_kwh / whole.still_h
        cross = {"pto_draw_net_of_driving_kw": _r(net), "pto_on_standing_kw": _r(still),
                 "standing_hours": _r(whole.still_h), "difference_pct": _r(_pct(net, still), 1),
                 "note": ("two ways to the PTO draw from the same mission: what is left of the "
                          "energy with the PTO on after the measured cost of driving, and the "
                          "mean power with the PTO on while standing. Agreement supports adding "
                          "PTO and driving as the model does; it is not a second mission.")}
    limits = [
        "One tractor, one implement, one field, one week: a factor for PTO work is applied to "
        "every task that uses the PTO, whatever the implement.",
        "Standing is billed by HARVEST day and night; the measured tractor is switched off at "
        "night (docs/telemetry.md). No calibration of idle_kwh_per_h mends that.",
        "Distance per block is the speed integral scaled to the LifetimeKm counter of the whole "
        "mission (0.1 km resolution); the export has no GPS.",
    ]
    return {
        **base, "state": "ok",
        "mission_ids": missions, "tractor_ids": (result.get("mission") or {}).get("tractor_ids"),
        "nominal": {"pto_power_kw": nominal.pto_kw,
                    "driving_kwh_per_km": nominal.driving_kwh_per_km,
                    "idle_kwh_per_h": nominal.idle_kwh_per_h,
                    "model_kwh": _r(nominal_kwh), "measured_kwh": _r(whole.measured_kwh),
                    "error_pct": _r(_pct(nominal_kwh, whole.measured_kwh), 1),
                    "terms_kwh": {k: _r(v) for k, v in nominal.terms(whole).items()}},
        "data": {"blocks": len(blocks), "days": len({b.get("day") for b in blocks}),
                 "hours": {"pto_on": _r(whole.pto_h), "driving_pto_off": _r(whole.free_h),
                           "standing_pto_off": _r(whole.idle_h)},
                 "km": {"pto_on": _r(whole.pto_km), "driving_pto_off": _r(whole.free_km)},
                 "measured_kwh": {"pto_on": _r(whole.pto_kwh), "driving_pto_off": _r(whole.free_kwh),
                                  "standing_pto_off": _r(whole.idle_kwh)}},
        "forms": forms, "cross_check": cross, "recommended": recommended,
        "validation": {
            "level": level,
            "in_sample": IN_SAMPLE_NOTE,
            "within_mission": WITHIN_NOTE,
            "independent": {"state": "not_available", "why": NO_INDEPENDENT}},
        "limits": limits,
    }


def check_against(report: Dict[str, Any], other: Dict[str, Any], model: Mapping[str, Any], *,
                  source: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Apply the fits of ``report`` to a mission that had no part in them.

    Returns the ``independent`` part of the validation.  A file with the checksum
    or the mission number of the fit is refused: it would be the fit again."""
    source = dict(source or {})
    if report.get("state") != "ok":
        return {"state": "not_available", "why": "there is no fit to check"}
    if not other or "error" in other:
        return {"state": "not_available", "input": source,
                "why": "the other file could not be analysed: " + str((other or {}).get("error"))}
    same_file = source.get("sha256") and source["sha256"] == (report.get("input") or {}).get("sha256")
    missions = (other.get("mission") or {}).get("mission_ids") or []
    shared = sorted(set(missions) & set(report.get("mission_ids") or []))
    if same_file or shared:
        return {"state": "refused", "input": source,
                "why": ("the file is the one the fit was made from" if same_file else
                        "the file carries the mission number of the fit (" + ", ".join(shared) + ")")
                + ": that would be the fit again, not an independent check"}
    nominal = nominal_parameters(model)
    whole = Sums.of(other.get("blocks") or [])
    if whole.measured_kwh <= 0.0:
        return {"state": "not_available", "input": source,
                "why": "the other file holds no classified powered time with energy"}
    out: Dict[str, Any] = {
        "state": "checked", "input": source, "mission_ids": missions,
        "hours": _r(whole.hours), "measured_kwh": _r(whole.measured_kwh),
        "nominal": {"model_kwh": _r(nominal.energy(whole)),
                    "error_pct": _r(_pct(nominal.energy(whole), whole.measured_kwh), 1)},
        "forms": {},
        "note": ("the fits of the first mission applied, unchanged, to a mission they have not "
                 "seen. One mission is one check: it bounds the error for that tractor, "
                 "implement and field, not for all of them."),
    }
    for form in FORMS:
        fitted = report["forms"][form]
        if fitted.get("state") != "fitted":
            continue
        p = fitted["parameters"]
        params = Parameters(p["pto_draw_kw"], p["driving_kwh_per_km"], p["idle_kwh_per_h"])
        energy = params.energy(whole)
        out["forms"][form] = {"model_kwh": _r(energy),
                              "error_pct": _r(_pct(energy, whole.measured_kwh), 1)}
    return out


def with_check(report: Dict[str, Any], independent: Dict[str, Any]) -> Dict[str, Any]:
    """The report with an independent check in it; the recommended block may say
    ``independent`` only when the check really ran."""
    report = json.loads(json.dumps(report))
    if report.get("state") != "ok":
        return report
    report["validation"]["independent"] = independent
    if independent.get("state") == "checked" and report["recommended"].get("config"):
        form = report["recommended"]["form"]
        checked = (independent.get("forms") or {}).get(form)
        if checked:
            import yaml
            block = report["recommended"]["config"]["tractors"]["model"]["calibration"]
            block["validation"] = "independent"
            block["source"] += ("; independent mission " + ", ".join(independent.get("mission_ids") or ["?"])
                                + f" {checked['error_pct']:+g} %")
            report["validation"]["level"] = "independent"
            report["recommended"]["yaml"] = yaml.safe_dump(
                report["recommended"]["config"], sort_keys=False, allow_unicode=True, width=120)
    return report


# --------------------------------------------------------------------------- #
#  Files and text
# --------------------------------------------------------------------------- #
def _analyse(path: Any, model: Mapping[str, Any], gap_cap_s: float, tractor_id: Optional[str]):
    from .zetrack import CsvParseStats, read_csv
    stats = CsvParseStats()
    messages = read_csv(path, stats)
    source = {"kind": "csv-file", "file": str(path), "sha256": sha256_file(path),
              "messages": len(messages)}
    analysis = MissionAnalysis(messages, gap_cap_s=gap_cap_s, harvest_model=dict(model),
                               tractor_id=tractor_id)
    return analysis.run(), source


def calibration_from_csv(path: Any, config_path: Optional[Any] = None, *,
                         check: Optional[Any] = None, gap_cap_s: float = DEFAULT_GAP_CAP_S,
                         tractor_id: Optional[str] = None) -> Dict[str, Any]:
    model = load_model(config_path)
    result, source = _analyse(path, model, gap_cap_s, tractor_id)
    report = calibrate(result, model, source=source)
    report["config_file"] = str(config_path) if config_path else None
    if check is not None:
        other, other_source = _analyse(check, model, gap_cap_s, tractor_id)
        report = with_check(report, check_against(report, other, model, source=other_source))
    return report


def text(report: Dict[str, Any]) -> str:
    if report.get("state") != "ok":
        return f"no calibration: {report.get('error')}"
    n, d = report["nominal"], report["data"]
    lines = [
        f"Mission {', '.join(report['mission_ids']) or '?'}: {d['blocks']} blocks of powered time "
        f"on {d['days']} day(s)",
        f"  PTO on {d['hours']['pto_on']} h / {d['km']['pto_on']} km / {d['measured_kwh']['pto_on']} kWh,"
        f"  driving PTO off {d['hours']['driving_pto_off']} h / {d['km']['driving_pto_off']} km / "
        f"{d['measured_kwh']['driving_pto_off']} kWh,  standing PTO off "
        f"{d['hours']['standing_pto_off']} h / {d['measured_kwh']['standing_pto_off']} kWh",
        "",
        f"NOMINAL model ({n['pto_power_kw']:g} kW PTO, {n['driving_kwh_per_km']:g} kWh/km, "
        f"{n['idle_kwh_per_h']:g} kWh/h): {n['model_kwh']} kWh vs {n['measured_kwh']} measured "
        f"({n['error_pct']:+g} %)",
    ]
    for form in FORMS:
        f = report["forms"][form]
        lines.append("")
        if f.get("state") != "fitted":
            lines.append(f"FORM {form}: no fit -- {f.get('why')}")
            continue
        p = f["parameters"]
        lines.append(f"FORM {form}: PTO factor {p['pto_load_factor']} ({p['pto_draw_kw']} kW), "
                     f"driving {p['driving_kwh_per_km']} kWh/km, standing {p['idle_kwh_per_h']} kWh/h"
                     f"   [fitted: {', '.join(p['fitted'])}]")
        lines.append(f"  in sample           {f['in_sample']['error_pct']:+g} %   ({f['in_sample']['note']})")
        for name in ("by_day", "by_block"):
            h = f["held_out"][name]
            if h["state"] != "done":
                lines.append(f"  held out {name[3:]:<10s} not possible: {h['why']}")
                continue
            lines.append(f"  held out {name[3:]:<10s} {h['weighted_abs_error_pct']:g} % energy-weighted, "
                         f"pooled {h['pooled_error_pct']:+g} %, worst {h['worst']['error_pct']:+g} % "
                         f"({h['worst']['held_out']}, {h['worst']['measured_kwh']} kWh)   "
                         f"[nominal: {h['nominal_weighted_abs_error_pct']:g} %]")
            for fold in h["folds"][:TEXT_FOLDS]:
                if fold["state"] == "predicted":
                    lines.append(f"      {fold['held_out']:<18s} {fold['predicted_kwh']:>7} vs "
                                 f"{fold['measured_kwh']:>7} kWh  {fold['error_pct']:+6.1f} %   "
                                 f"nominal {fold['nominal_error_pct']:+6.1f} %")
                else:
                    lines.append(f"      {fold['held_out']:<18s} not predicted: {fold['why']}")
            if len(h["folds"]) > TEXT_FOLDS:
                lines.append(f"      ... and {len(h['folds']) - TEXT_FOLDS} more (--json has all)")
        lines += [f"  ! {flag}" for flag in f["flags"]]
    cross = report.get("cross_check")
    if cross:
        lines += ["", f"CROSS-CHECK  PTO draw net of driving {cross['pto_draw_net_of_driving_kw']} kW vs "
                      f"{cross['pto_on_standing_kw']} kW with the PTO on while standing "
                      f"({cross['standing_hours']} h): {cross['difference_pct']:+g} %"]
    v = report["validation"]
    lines += ["", "HOW FAR THIS GOES",
              f"  level reached: {v['level']}",
              f"  within the mission: {v['within_mission']}"]
    ind = v["independent"]
    if ind.get("state") == "checked":
        lines.append(f"  independent: mission {', '.join(ind.get('mission_ids') or ['?'])} "
                     f"({ind['hours']} h, {ind['measured_kwh']} kWh): nominal "
                     f"{ind['nominal']['error_pct']:+g} %, " + ", ".join(
                         f"{form} {doc['error_pct']:+g} %" for form, doc in ind["forms"].items()))
        lines.append(f"      {ind['note']}")
    else:
        lines.append(f"  independent: {ind.get('state')} -- {ind.get('why')}")
    rec = report["recommended"]
    lines += ["", "RECOMMENDED: " + (f"form {rec['form']} -- {rec['why']}" if rec.get("form")
                                     else f"none -- {rec['why']}")]
    if rec.get("yaml"):
        lines += [f"  For {rec['for_file']}. NOT applied: HARVEST never writes a calibration.", ""]
        lines += ["    " + row for row in rec["yaml"].rstrip().splitlines()]
    lines += ["", "LIMITS"] + [f"  - {limit}" for limit in report["limits"]]
    return "\n".join(lines)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Fit HARVEST's consumption model to a measured mission (nothing is applied)")
    parser.add_argument("csv", help="Zetrack telemetry export (CSV) to fit to")
    parser.add_argument("--config", default=str(Path(__file__).resolve().parents[2] / "config.yaml"),
                        help="HARVEST config.yaml with the nominal tractors.model (read only)")
    parser.add_argument("--check", help="another mission (CSV) that has no part in the fit: "
                                        "the only independent validation there is")
    parser.add_argument("--json", help="write the report as JSON ('-' = stdout)")
    parser.add_argument("--gap-cap", type=float, default=DEFAULT_GAP_CAP_S)
    parser.add_argument("--tractor", help="restrict to one tractor_id")
    args = parser.parse_args(argv)
    if args.json and args.json != "-" and Path(args.json).suffix.lower() in (".yaml", ".yml"):
        parser.error("--json writes a report: a fit is never written into a configuration file")
    report = calibration_from_csv(args.csv, args.config, check=args.check,
                                  gap_cap_s=args.gap_cap, tractor_id=args.tractor)
    if args.json == "-":
        print(json.dumps(report, indent=2, ensure_ascii=False))
        return 0 if report.get("state") == "ok" else 1
    print(text(report))
    if args.json:
        Path(args.json).write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"\nJSON written to {args.json}")
    return 0 if report.get("state") == "ok" else 1


if __name__ == "__main__":
    raise SystemExit(main())
