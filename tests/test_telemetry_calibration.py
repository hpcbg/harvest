"""Where the model differs from a measured mission, and what a fit is worth
(telemetry/kpi.py ``discrepancy`` / ``calibrated_model``, telemetry/calibration.py).

The synthetic tractor below follows HARVEST's own model, with other numbers than
the nominal ones, so every result can be reckoned by hand (V = 100 V throughout)::

    a session of one day                        regime              power
    0..600 s      PTO off, speed 0              standing            c           = 0.2 kW
    600..1800 s   PTO on,  speed 6 km/h         PTO on, moving      a + b x 6   (2 km)
    1800..2100 s  PTO on,  speed 0              PTO on, standing    a
    2100..3000 s  PTO off, speed 4 km/h         moving, PTO off     b x 4       (1 km)
    3000..3600 s  PTO off, speed 0              standing            c

    with b = 0.25 kWh/km and a = 5 kW on an ordinary day:
      PTO on  5/12 h, 2 km, 6.5/3 + 5/12 = 2.58333 kWh
      driving 1/4 h,  1 km, 0.25 kWh            standing 1/3 h, 0.06667 kWh
      the day = 2.9 kWh;  nominal model (10 kW, 0.5 kWh/km, 0.3 kWh/h) = 5.76667 kWh

A "heavy" day has a = 6 kW: 3.0 kWh with the PTO on, 3.31667 kWh in all.
"""
from __future__ import annotations

import contextlib
import datetime as dt
import hashlib
import io
import json
import tempfile
import unittest
from pathlib import Path

import yaml

from harvest_integrations.energy_calibration import Calibration
from harvest_integrations.telemetry import TelemetryMessage
from harvest_integrations.telemetry import calibration as fitting
from harvest_integrations.telemetry.analysis import MissionAnalysis
from harvest_integrations.telemetry.kpi import mission_kpis

from tests.test_telemetry import FIXTURE, REAL, REPO

T0 = dt.datetime(2026, 5, 12, 8, 0, 0, tzinfo=dt.timezone.utc)
MODEL = {"battery_capacity_kwh": 20.0, "pto_power_kw": 10.0, "driving_kwh_per_km": 0.5,
         "idle_kwh_per_h": 0.3, "max_power_kw": 45.2, "eco_speed_kmh": 10}
B, C = 0.25, 0.2
DAY, HEAVY = 2.9, 3.0 + 0.25 + 0.2 / 3
NOMINAL_DAY = 10 * 5 / 12 + 0.5 * 3 + 0.3 / 3


def session(start_s: float, a: float, km0: float, mission: str = "m1", *, b: float = B,
            c: float = C, free_s: int = 900, times: int = 1):
    """One hour of work that begins ``start_s`` after T0; 3 km on the counter.

    ``b`` and ``c``: what this tractor really uses per km and per hour of
    standing.  ``free_s``: how long it drives with the PTO off.  ``times``:
    everything that many times as long."""
    out, n = [], [0]
    t1, t2, t3 = 600 * times, 1800 * times, 2100 * times
    t4 = t3 + free_s * times
    end = t4 + 600 * times
    km = (6.0 * (t2 - t1) + 4.0 * (t4 - t3)) / 3600.0

    def m(t, message, signals):
        n[0] += 1
        out.append(TelemetryMessage(
            tractor_id="7", timestamp=T0 + dt.timedelta(seconds=start_s + t),
            source_message=message, signals=signals, mission_id=mission,
            sequence=int(start_s) + n[0], record_id=f"{start_s}-{n[0]}", source="unit-test"))

    def state(t, pto, speed, kw):
        m(t, "FunctionStatus", {"PtoLed": pto, "GoLed": 1})
        m(t, "MiscInfo", {"SpeedDisplay": speed})
        m(t, "BatteryStatus3", {"BatteryCurrent": kw * 10.0})

    m(0, "BatteryStatus1", {"MainBatterySOC": 80, "MainBatteryVoltage": 100})
    m(0, "MiscInfo", {"LifetimeKm": km0})
    state(0, 0, 0, c)
    state(t1, 1, 6, a + b * 6)
    state(t2, 1, 0, a)
    state(t3, 0, 4, b * 4)
    state(t4, 0, 0, c)
    m(end, "MiscInfo", {"LifetimeKm": km0 + km})
    for t in range(60, end, 60):
        m(t, "LimitsStatus", {})
    return out


def mission(days, mission_id="m1", **kw):
    """``days``: the PTO draw of each day's session, one day apart.  The
    counter of kilometres goes on where the day before left it."""
    out, km = [], 100.0
    per_day = (6.0 * 1200 + 4.0 * kw.get("free_s", 900)) * kw.get("times", 1) / 3600.0
    for n, a in enumerate(days):
        out += session(n * 86400.0, a, km, mission_id, **kw)
        km += per_day
    return out


def analysed(messages, model=MODEL):
    return MissionAnalysis(messages, harvest_model=model).run()


def report(days, **kw):
    return fitting.calibrate(analysed(mission(days, **kw)), MODEL,
                             source={"sha256": "aa" * 32, "file": "synthetic"})


class TestBlocks(unittest.TestCase):
    """analysis.py: the blocks of powered time a calibration is fitted to."""

    @classmethod
    def setUpClass(cls):
        cls.result = analysed(mission([5.0, 5.0, 6.0]))

    def test_one_block_for_every_stretch_of_powered_time(self):
        blocks = self.result["blocks"]
        self.assertEqual([b["index"] for b in blocks], [1, 2, 3])
        self.assertEqual([b["day"] for b in blocks], ["2026-05-12", "2026-05-13", "2026-05-14"])
        for block in blocks:
            self.assertAlmostEqual(block["hours"], 1.0, places=6)

    def test_the_blocks_add_up_to_the_mission(self):
        blocks = self.result["blocks"]
        self.assertAlmostEqual(sum(b["hours"] for b in blocks), self.result["mission"]["active_h"], places=3)
        self.assertAlmostEqual(sum(b["energy_kwh"] for b in blocks),
                               self.result["power"]["integrated_kwh"], places=3)
        for name, whole in self.result["exclusive_regimes"].items():
            if not isinstance(whole, dict):
                continue
            parts = [b["regimes"][name] for b in blocks if name in b["regimes"]]
            self.assertAlmostEqual(sum(p["hours"] for p in parts), whole["hours"], places=3, msg=name)
            self.assertAlmostEqual(sum(p["energy_kwh"] for p in parts), whole["energy_kwh"], places=3)

    def test_a_block_holds_its_own_regimes_and_distance(self):
        first, heavy = self.result["blocks"][0], self.result["blocks"][2]
        self.assertAlmostEqual(first["energy_kwh"], DAY, places=5)
        self.assertAlmostEqual(heavy["energy_kwh"], HEAVY, places=5)
        self.assertAlmostEqual(first["regimes"]["pto_moving"]["allocated_distance_km"], 2.0, places=5)
        self.assertAlmostEqual(first["regimes"]["moving_no_pto"]["allocated_distance_km"], 1.0, places=5)
        self.assertAlmostEqual(first["regimes"]["pto_stationary"]["hours"], 1 / 12, places=5)
        self.assertAlmostEqual(self.result["motion"]["km_per_speed_km"], 1.0, places=5)


class TestWhereTheDifferenceComesFrom(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.doc = mission_kpis(mission([5.0]), MODEL, source={"kind": "unit-test"})
        cls.gap = cls.doc["discrepancy"]

    def test_the_terms_add_up_to_the_difference(self):
        self.assertEqual(self.gap["state"], "ok")
        # kpi.py reckons with the regime sums of the analysis, which are rounded
        # to three decimals: a hundredth of a kWh is as close as it gets.
        self.assertAlmostEqual(self.gap["difference_kwh"], NOMINAL_DAY - DAY, delta=0.01)
        self.assertAlmostEqual(sum(r["difference_kwh"] for r in self.gap["regimes"]),
                               self.gap["difference_kwh"], places=2)
        self.assertAlmostEqual(sum(c["difference_kwh"] for c in self.gap["causes"]),
                               self.gap["difference_kwh"], places=2)
        self.assertAlmostEqual(sum(c["share_of_difference_pct"] for c in self.gap["causes"]), 100.0,
                               delta=0.2)

    def test_each_term_by_hand(self):
        causes = {c["id"]: c for c in self.gap["causes"]}
        # PTO on: 10 kW x 5/12 h + 0.5 x 2 km = 5.16667 against 2.58333 measured
        self.assertAlmostEqual(causes["pto_term"]["difference_kwh"], 10 * 5 / 12 + 1.0 - 2.58333, delta=0.01)
        # driving, PTO off: 0.5 x 1 km against 0.25 kWh
        self.assertAlmostEqual(causes["driving_term"]["difference_kwh"], 0.25, delta=0.01)
        # standing: 0.3 x 1/3 h against 0.2 x 1/3
        self.assertAlmostEqual(causes["idle_term"]["difference_kwh"], 0.1 / 3, delta=0.01)
        self.assertIn("while moving", causes["pto_term"]["text"])
        self.assertIn("while standing", causes["pto_term"]["text"])
        self.assertIn("0.25 kWh per km over 1.00 km", causes["driving_term"]["text"])
        for cause in causes.values():
            self.assertTrue(cause["text"].endswith("too high."), cause["text"])
        self.assertTrue(causes["driving_term"]["low_confidence"])         # a quarter of an hour

    def test_the_regimes_show_mean_power_on_both_sides(self):
        rows = {r["regime"]: r for r in self.gap["regimes"]}
        for regime, model_kw, real_kw in (("pto_stationary", 10.0, 5.0), ("pto_moving", 13.0, 6.5),
                                          ("moving_no_pto", 2.0, 1.0), ("stationary_no_pto", 0.3, 0.2)):
            self.assertAlmostEqual(rows[regime]["model_mean_kw"], model_kw, delta=0.05, msg=regime)
            self.assertAlmostEqual(rows[regime]["real_mean_kw"], real_kw, delta=0.05, msg=regime)

    def test_it_is_a_finding_next_to_the_total(self):
        ids = [f["id"] for f in self.doc["findings"]]
        self.assertEqual(ids[:2], ["model_energy", "gap_explained"])
        finding = self.doc["findings"][1]
        self.assertIn("the PTO term is 2.58 kWh too high", finding["text"])
        self.assertIn("the other two terms together are 0.28 kWh too high", finding["text"])
        self.assertIn(f"+2.58 +0.25 +0.03 = {self.gap['difference_kwh']:+.2f} kWh", finding["text"])
        self.assertNotIn("hide part of it", finding["text"])
        self.assertEqual(set(finding["evidence"]), {"pto_term", "driving_term", "idle_term"})

    def test_a_term_that_is_too_low_hides_part_of_one_that_is_too_high(self):
        """The largest share may exceed 100 %: said, not smoothed over."""
        low = {**MODEL, "driving_kwh_per_km": 0.1, "idle_kwh_per_h": 0.1}
        gap = mission_kpis(mission([5.0]), low, source={})["discrepancy"]
        causes = {c["id"]: c for c in gap["causes"]}
        self.assertLess(causes["driving_term"]["difference_kwh"], 0.0)
        self.assertGreater(causes["pto_term"]["share_of_difference_pct"], 100.0)
        self.assertIn("hide part of it", gap["summary"])
        self.assertAlmostEqual(sum(c["difference_kwh"] for c in gap["causes"]),
                               gap["difference_kwh"], places=2)

    def test_without_regimes_nothing_is_explained(self):
        silent = [m for m in mission([5.0]) if m.source_message != "FunctionStatus"]
        doc = mission_kpis(silent, MODEL, source={})
        self.assertEqual(doc["discrepancy"]["state"], "unavailable")
        self.assertNotIn("gap_explained", [f["id"] for f in doc["findings"]])
        self.assertEqual(mission_kpis([], MODEL)["discrepancy"]["state"], "unavailable")


class TestACalibratedModelIsKeptApart(unittest.TestCase):
    """kpi.py: the comparison with the nominal model never changes; a calibration
    that is switched on gets its own block, which says whether it is in sample."""

    SHA = "cd" * 32
    BLOCK = {"enabled": True, "pto_load_factor": 0.5, "driving_kwh_per_km": 0.25,
             "idle_kwh_per_h": 0.2, "fitted_on": [SHA], "validation": "within_mission"}

    def doc(self, block, sha=SHA):
        model = dict(MODEL) if block is None else {**MODEL, "calibration": block}
        return mission_kpis(mission([5.0]), model, source={"sha256": sha})

    def test_nominal_comparison_is_the_same_with_and_without_a_calibration(self):
        plain, fitted = self.doc(None), self.doc(self.BLOCK)
        self.assertEqual(plain["comparison"], fitted["comparison"])
        self.assertEqual(plain["discrepancy"], fitted["discrepancy"])
        self.assertEqual(plain["summary"], fitted["summary"])
        self.assertEqual(plain["calibration_proposals"], fitted["calibration_proposals"])

    def test_without_one_nothing_is_compared(self):
        for block in (None, {**self.BLOCK, "enabled": False}, {"enabled": True},
                      {**self.BLOCK, "pto_load_factor": 9}):
            doc = self.doc(block)
            self.assertEqual(doc["calibrated_model"]["state"], "not_applied", block)
            self.assertNotIn("calibrated_model", [f["id"] for f in doc["findings"]])
        self.assertEqual(self.doc(None)["config"]["calibration"]["state"], "none")
        self.assertEqual(self.doc({**self.BLOCK, "pto_load_factor": 9})["config"]["calibration"]["state"],
                         "refused")

    def test_fitted_to_this_very_file_it_is_in_sample_and_says_so(self):
        doc = self.doc(self.BLOCK)
        fitted = doc["calibrated_model"]
        self.assertEqual((fitted["state"], fitted["in_sample"]), ("compared", True))
        self.assertAlmostEqual(fitted["model_kwh"], DAY, delta=0.01)     # the tractor's own numbers
        self.assertAlmostEqual(fitted["error_pct"], 0.0, delta=0.5)
        self.assertIn("IN SAMPLE", fitted["statement"])
        self.assertIn("not a validation", fitted["statement"])
        finding = {f["id"]: f for f in doc["findings"]}["calibrated_model"]
        self.assertEqual(finding["level"], "warning")
        self.assertTrue(finding["evidence"]["in_sample"])

    def test_against_another_file_it_is_not_in_sample_and_claims_no_more_than_was_stated(self):
        doc = self.doc(self.BLOCK, sha="ef" * 32)
        fitted = doc["calibrated_model"]
        self.assertEqual((fitted["state"], fitted["in_sample"]), ("compared", False))
        self.assertNotIn("IN SAMPLE", fitted["statement"])
        self.assertIn("held-out parts of the mission it was fitted to", fitted["statement"])
        self.assertEqual({f["id"]: f for f in doc["findings"]}["calibrated_model"]["level"], "info")

    def test_without_a_checksum_nothing_is_called_out_of_sample_by_mistake(self):
        """No checksum of the input: it cannot be the file of the fit as far as
        anybody can tell, and the statement says by what it was judged."""
        fitted = self.doc(self.BLOCK, sha=None)["calibrated_model"]
        self.assertFalse(fitted["in_sample"])
        self.assertIn("by checksum", fitted["statement"])


class TestTheFit(unittest.TestCase):
    def test_the_tractors_own_numbers_come_back(self):
        full = report([5.0, 5.0, 5.0])["forms"]["full"]
        p = full["parameters"]
        self.assertAlmostEqual(p["pto_draw_kw"], 5.0, places=3)
        self.assertAlmostEqual(p["pto_load_factor"], 0.5, places=4)
        self.assertAlmostEqual(p["driving_kwh_per_km"], B, places=4)
        self.assertAlmostEqual(p["idle_kwh_per_h"], C, places=4)
        self.assertEqual(p["fitted"], ["pto_load_factor", "driving_kwh_per_km", "idle_kwh_per_h"])

    def test_the_factor_alone_keeps_the_nominal_driving_and_standing(self):
        pto = report([5.0, 5.0, 5.0])["forms"]["pto"]
        p = pto["parameters"]
        # (2.58333 - 0.5 x 2 km) / (5/12 h) = 3.8 kW
        self.assertAlmostEqual(p["pto_draw_kw"], 3.8, places=3)
        self.assertAlmostEqual(p["pto_load_factor"], 0.38, places=4)
        self.assertEqual((p["driving_kwh_per_km"], p["idle_kwh_per_h"]), (0.5, 0.3))
        self.assertEqual(p["fitted"], ["pto_load_factor"])
        # 3.8 x 5/12 + 0.5 x 3 + 0.3 / 3 = 3.18333 against 2.9 measured
        self.assertAlmostEqual(pto["in_sample"]["error_pct"], (3.18333 - DAY) / DAY * 100, places=1)

    def test_in_sample_the_full_form_is_zero_by_construction_and_says_what_that_is_worth(self):
        for days in ([5.0, 5.0, 5.0], [5.0, 6.0, 4.0, 7.5]):
            full = report(days)["forms"]["full"]
            self.assertAlmostEqual(full["in_sample"]["error_pct"], 0.0, places=1)
            self.assertIn("zero by construction", full["in_sample"]["note"])
            self.assertIn("nothing about how good the calibration is", full["in_sample"]["note"])

    def test_alike_days_are_predicted_exactly_when_left_out(self):
        held = report([5.0, 5.0, 5.0])["forms"]["full"]["held_out"]["by_day"]
        self.assertEqual(held["state"], "done")
        self.assertEqual(len(held["folds"]), 3)
        self.assertEqual(held["weighted_abs_error_pct"], 0.0)
        self.assertAlmostEqual(held["nominal_weighted_abs_error_pct"],
                               (NOMINAL_DAY - DAY) / DAY * 100, places=1)
        self.assertIn("NOT an independent validation", held["note"])

    def test_a_day_that_differs_shows_in_the_hold_out_and_not_in_the_fit(self):
        """Two ordinary days and a heavy one, by hand: without the heavy day the
        draw is 5 kW and the heavy day comes out 12.6 % low; without an ordinary
        one it is 5.5 kW and the other ordinary day 7.2 % high."""
        full = report([5.0, 5.0, 6.0])["forms"]["full"]
        self.assertAlmostEqual(full["in_sample"]["error_pct"], 0.0, places=1)
        held = full["held_out"]["by_day"]
        folds = {f["held_out"]: f for f in held["folds"]}
        self.assertAlmostEqual(folds["2026-05-14"]["predicted_kwh"], 2.9, places=2)
        self.assertAlmostEqual(folds["2026-05-14"]["error_pct"], (2.9 - HEAVY) / HEAVY * 100, places=1)
        self.assertAlmostEqual(folds["2026-05-14"]["fitted_without_it"]["pto_draw_kw"], 5.0, places=3)
        self.assertAlmostEqual(folds["2026-05-12"]["fitted_without_it"]["pto_draw_kw"], 5.5, places=3)
        self.assertAlmostEqual(folds["2026-05-12"]["error_pct"], (5.5 * 5 / 12 + 0.75 + 0.2 / 3 - DAY) / DAY * 100,
                               places=1)
        self.assertAlmostEqual(held["weighted_abs_error_pct"],
                               (0.416667 + 2 * 0.208333) / (2 * DAY + HEAVY) * 100, places=1)
        self.assertEqual(held["worst"]["held_out"], "2026-05-14")
        self.assertEqual(held["parameter_range"]["pto_load_factor"], [0.5, 0.55])

    def test_one_day_cannot_be_held_out_by_day_and_one_block_not_at_all(self):
        one = report([5.0], times=2)               # one block, 50 minutes with the PTO on
        for form in ("pto", "full"):
            held = one["forms"][form]["held_out"]
            self.assertEqual((held["by_day"]["state"], held["by_block"]["state"]),
                             ("not_possible", "not_possible"))
        self.assertEqual(one["validation"]["level"], "none")
        self.assertEqual(one["recommended"]["config"]["tractors"]["model"]["calibration"]["validation"],
                         "none")
        self.assertIn("nothing could be held out",
                      one["recommended"]["config"]["tractors"]["model"]["calibration"]["source"])
        # two sessions on one day: by block, not by day
        same_day = session(0, 5.0, 100.0) + session(7200, 5.0, 103.0)
        two = fitting.calibrate(analysed(same_day), MODEL, source={})
        held = two["forms"]["pto"]["held_out"]
        self.assertEqual((held["by_day"]["state"], held["by_block"]["state"]), ("not_possible", "done"))
        self.assertEqual(two["validation"]["level"], "within_mission")

    def test_without_pto_work_there_is_no_fit_and_no_recommendation(self):
        silent = [m for m in mission([5.0, 5.0])
                  if not (m.source_message == "FunctionStatus" and m.signals.get("PtoLed"))]
        out = fitting.calibrate(analysed(silent), MODEL, source={})
        self.assertEqual(out["state"], "ok")
        self.assertEqual(out["forms"]["pto"]["state"], "no_fit")
        self.assertIsNone(out["recommended"]["form"])
        self.assertNotIn("config", out["recommended"])

    def test_a_regime_without_data_leaves_its_parameter_nominal(self):
        sums = fitting.Sums(pto_h=1.0, pto_kwh=6.0, pto_km=2.0)
        p = fitting.fit(sums, fitting.Parameters(10.0, 0.5, 0.3), "full")
        self.assertEqual((p.driving_kwh_per_km, p.idle_kwh_per_h), (0.5, 0.3))
        self.assertAlmostEqual(p.pto_kw, 5.0)
        self.assertIsNone(fitting.fit(fitting.Sums(), fitting.Parameters(10.0, 0.5, 0.3), "pto"))
        with self.assertRaises(ValueError):
            fitting.fit(sums, fitting.Parameters(10.0, 0.5, 0.3), "cubic")

    def test_missing_nominal_values_are_named(self):
        out = fitting.calibrate(analysed(mission([5.0])), {"pto_power_kw": 10.0}, source={})
        self.assertEqual(out["state"], "empty")
        self.assertIn("driving_kwh_per_km", out["error"])
        self.assertEqual(fitting.calibrate({"error": "no telemetry messages"}, MODEL)["state"], "empty")


class TestWhatIsRecommended(unittest.TestCase):
    def test_the_factor_alone_when_the_other_regimes_are_too_short(self):
        """Five minutes of driving with the PTO off a day: three days are a
        quarter of an hour, which carries no cost per km of its own -- however
        well three numbers would fit."""
        short = report([5.0, 5.0, 5.0], free_s=300)
        self.assertEqual(short["recommended"]["form"], "pto")
        self.assertIn("do not carry a number of their own", short["recommended"]["why"])
        self.assertTrue(any("low confidence" in f for f in short["forms"]["full"]["flags"]))
        block = short["recommended"]["config"]["tractors"]["model"]["calibration"]
        self.assertEqual(sorted(block), ["enabled", "fitted_on", "pto_load_factor", "source",
                                         "validation"])

    def test_three_numbers_when_they_earn_their_place(self):
        """This tractor uses half the nominal cost per km: held out, the factor
        alone is 9.8 % off and the three numbers are exact."""
        alike = report([5.0, 5.0, 5.0])
        held = {form: alike["forms"][form]["held_out"]["by_day"]["weighted_abs_error_pct"]
                for form in ("pto", "full")}
        self.assertAlmostEqual(held["pto"], (3.8 * 5 / 12 + 1.5 + 0.1 - DAY) / DAY * 100, places=1)
        self.assertEqual(held["full"], 0.0)
        self.assertEqual(alike["recommended"]["form"], "full")
        self.assertIn("better than the factor alone", alike["recommended"]["why"])
        block = alike["recommended"]["config"]["tractors"]["model"]["calibration"]
        self.assertEqual((block["enabled"], block["pto_load_factor"], block["driving_kwh_per_km"],
                          block["idle_kwh_per_h"]), (True, 0.5, 0.25, 0.2))
        self.assertEqual(block["validation"], "within_mission")
        self.assertEqual(block["fitted_on"], ["aa" * 32])
        self.assertIn("mission m1", block["source"])
        self.assertIn("held-out days", block["source"])

    def test_the_factor_alone_when_three_numbers_gain_nothing(self):
        """A tractor whose driving and standing are the nominal ones: both forms
        predict a day they have not seen exactly, and the simpler one stays."""
        nominal_rest = report([5.0, 5.0, 5.0], b=0.5, c=0.3)
        for form in ("pto", "full"):
            self.assertEqual(
                nominal_rest["forms"][form]["held_out"]["by_day"]["weighted_abs_error_pct"], 0.0)
        self.assertEqual(nominal_rest["recommended"]["form"], "pto")
        self.assertIn("not 2 points better", nominal_rest["recommended"]["why"])

    def test_the_block_is_one_that_harvest_reads(self):
        for days in ([5.0, 5.0], [5.0, 5.0, 5.0], [5.0, 6.0, 4.5]):
            out = report(days)
            model = yaml.safe_load(out["recommended"]["yaml"])["tractors"]["model"]
            calibration = Calibration.from_model(model)
            self.assertEqual((calibration.state, calibration.problems), ("on", ()), days)
            self.assertTrue(calibration.changes)
            self.assertTrue(calibration.fitted_to("AA" * 32))
            self.assertEqual(out["applied_to_config"], False)

    def test_none_when_it_does_not_beat_the_nominal_model_on_what_it_has_not_seen(self):
        """Days that have nothing in common: whatever is fitted to one says
        nothing about the other, and then nothing is recommended."""
        wild = report([0.5, 18.0])
        pto = wild["forms"]["pto"]["held_out"]["by_day"]
        self.assertGreater(pto["weighted_abs_error_pct"], pto["nominal_weighted_abs_error_pct"])
        self.assertIsNone(wild["recommended"]["form"])
        self.assertIn("carry none", wild["recommended"]["why"])
        self.assertNotIn("yaml", wild["recommended"])
        self.assertTrue(any("no better than the nominal model" in f
                            for f in wild["forms"]["pto"]["flags"]))

    def test_a_cost_per_km_measured_at_walking_pace_is_not_one_for_transit(self):
        full = report([5.0, 5.0, 5.0])["forms"]["full"]
        self.assertTrue(any("measured at 4.0 km/h" in f and "transit at 10 km/h" in f
                            for f in full["flags"]), full["flags"])

    def test_two_ways_to_the_pto_draw(self):
        cross = report([5.0, 5.0, 5.0])["cross_check"]
        self.assertAlmostEqual(cross["pto_draw_net_of_driving_kw"], 5.0, places=3)
        self.assertAlmostEqual(cross["pto_on_standing_kw"], 5.0, places=3)
        self.assertAlmostEqual(cross["difference_pct"], 0.0, places=1)
        self.assertIn("not a second mission", cross["note"])


class TestAnIndependentMission(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report = report([5.0, 5.0, 5.0])

    def other(self, days, mission_id="m2"):
        return analysed(mission(days, mission_id))

    def test_without_one_the_fit_is_not_independently_validated(self):
        independent = self.report["validation"]["independent"]
        self.assertEqual(independent["state"], "not_available")
        self.assertIn("not independently validated", independent["why"])
        self.assertEqual(self.report["validation"]["level"], "within_mission")

    def test_a_mission_the_fit_has_not_seen_is_a_check(self):
        check = fitting.check_against(self.report, self.other([6.0]), MODEL,
                                      source={"sha256": "bb" * 32})
        self.assertEqual(check["state"], "checked")
        self.assertAlmostEqual(check["measured_kwh"], HEAVY, places=3)
        self.assertAlmostEqual(check["forms"]["full"]["error_pct"], (2.9 - HEAVY) / HEAVY * 100, places=1)
        self.assertAlmostEqual(check["nominal"]["error_pct"], (NOMINAL_DAY - HEAVY) / HEAVY * 100, places=1)
        self.assertIn("One mission is one check", check["note"])
        merged = fitting.with_check(self.report, check)
        self.assertEqual(merged["validation"]["level"], "independent")
        block = merged["recommended"]["config"]["tractors"]["model"]["calibration"]
        self.assertEqual(block["validation"], "independent")
        self.assertIn("independent mission m2", block["source"])
        self.assertEqual(Calibration.from_model(
            yaml.safe_load(merged["recommended"]["yaml"])["tractors"]["model"]).state, "on")
        # the report it was made from is not changed
        self.assertEqual(self.report["validation"]["level"], "within_mission")

    def test_the_file_of_the_fit_is_refused(self):
        check = fitting.check_against(self.report, self.other([5.0]), MODEL,
                                      source={"sha256": "aa" * 32})
        self.assertEqual(check["state"], "refused")
        self.assertIn("the fit again", check["why"])
        merged = fitting.with_check(self.report, check)
        self.assertEqual(merged["validation"]["level"], "within_mission")
        self.assertEqual(merged["recommended"]["config"]["tractors"]["model"]["calibration"]["validation"],
                         "within_mission")

    def test_another_file_of_the_same_mission_is_refused(self):
        check = fitting.check_against(self.report, self.other([6.0], "m1"), MODEL,
                                      source={"sha256": "bb" * 32})
        self.assertEqual(check["state"], "refused")
        self.assertIn("mission number of the fit (m1)", check["why"])

    def test_a_file_without_energy_is_no_check(self):
        empty = fitting.check_against(self.report, {"error": "no telemetry messages"}, MODEL, source={})
        self.assertEqual(empty["state"], "not_available")


class TestTheCommand(unittest.TestCase):
    """The committed extract of the mission is every n-th record: too thin to
    calibrate, which is what the command has to say about it."""

    def run_main(self, *argv):
        out = io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(io.StringIO()):
            try:
                code = fitting.main([str(a) for a in argv])
            except SystemExit as exit_:
                code = exit_.code
        return code, out.getvalue()

    def test_it_reports_and_writes_no_configuration(self):
        before = {name: hashlib.sha256((REPO / name).read_bytes()).hexdigest()
                  for name in ("config.yaml",)}
        local = REPO / "config.local.yaml"
        local_before = local.read_bytes() if local.exists() else None
        with tempfile.TemporaryDirectory() as folder:
            target = Path(folder) / "fit.json"
            code, text = self.run_main(FIXTURE, "--config", REPO / "config.yaml", "--json", target)
            self.assertEqual(code, 0)
            saved = json.loads(target.read_text(encoding="utf-8"))
        self.assertEqual(saved["schema"], fitting.SCHEMA)
        self.assertEqual(saved["applied_to_config"], False)
        self.assertEqual(saved["input"]["sha256"], hashlib.sha256(FIXTURE.read_bytes()).hexdigest())
        self.assertIn("NOMINAL model", text)
        self.assertIn("HOW FAR THIS GOES", text)
        self.assertIn("not independently validated", text)
        for name, digest in before.items():
            self.assertEqual(hashlib.sha256((REPO / name).read_bytes()).hexdigest(), digest)
        self.assertEqual(local.read_bytes() if local.exists() else None, local_before)

    def test_the_thin_extract_carries_no_calibration(self):
        code, text = self.run_main(FIXTURE, "--config", REPO / "config.yaml")
        self.assertEqual(code, 0)
        self.assertIn("RECOMMENDED: none", text)
        self.assertNotIn("enabled: true", text)

    def test_a_report_is_never_written_into_a_configuration_file(self):
        with tempfile.TemporaryDirectory() as folder:
            target = Path(folder) / "config.local.yaml"
            code, _ = self.run_main(FIXTURE, "--json", target)
            self.assertEqual(code, 2)
            self.assertFalse(target.exists())

    def test_the_file_itself_is_no_independent_check(self):
        code, text = self.run_main(FIXTURE, "--config", REPO / "config.yaml", "--check", FIXTURE)
        self.assertEqual(code, 0)
        self.assertIn("independent: refused", text)
        self.assertIn("the fit again", text)

    def test_json_to_stdout(self):
        code, text = self.run_main(FIXTURE, "--config", REPO / "config.yaml", "--json", "-")
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(text)["state"], "ok")


@unittest.skipUnless(REAL.exists(), "the recorded mission is not in this checkout (git-ignored)")
class TestTheRecordedMission(unittest.TestCase):
    """Mission 63 as recorded: the numbers docs/telemetry.md quotes."""

    @classmethod
    def setUpClass(cls):
        cls.report = fitting.calibration_from_csv(REAL, REPO / "config.yaml")

    def test_the_nominal_model_is_37_percent_high(self):
        nominal = self.report["nominal"]
        self.assertAlmostEqual(nominal["error_pct"], 37.4, delta=0.2)
        self.assertAlmostEqual(nominal["measured_kwh"], 19.93, delta=0.02)
        self.assertEqual((self.report["data"]["blocks"], self.report["data"]["days"]), (6, 3))

    def test_the_pto_factor(self):
        pto = self.report["forms"]["pto"]
        self.assertAlmostEqual(pto["parameters"]["pto_load_factor"], 0.66, delta=0.005)
        self.assertAlmostEqual(pto["in_sample"]["error_pct"], -5.4, delta=0.2)
        held = pto["held_out"]["by_day"]
        self.assertAlmostEqual(held["weighted_abs_error_pct"], 9.5, delta=0.3)
        self.assertAlmostEqual(held["nominal_weighted_abs_error_pct"], 37.4, delta=0.3)
        self.assertAlmostEqual(held["worst"]["error_pct"], -18.0, delta=0.5)

    def test_three_numbers_are_no_better_held_out_and_driving_is_thin(self):
        full = self.report["forms"]["full"]
        self.assertAlmostEqual(full["parameters"]["driving_kwh_per_km"], 1.44, delta=0.02)
        self.assertAlmostEqual(full["held_out"]["by_day"]["weighted_abs_error_pct"], 9.6, delta=0.3)
        self.assertTrue(any("low confidence" in f for f in full["flags"]))
        self.assertTrue(any("transit at 10 km/h" in f for f in full["flags"]))

    def test_what_is_recommended_and_what_it_claims(self):
        self.assertEqual(self.report["recommended"]["form"], "pto")
        block = self.report["recommended"]["config"]["tractors"]["model"]["calibration"]
        self.assertEqual((block["pto_load_factor"], block["validation"]), (0.66, "within_mission"))
        self.assertNotIn("driving_kwh_per_km", block)
        self.assertEqual(self.report["validation"]["independent"]["state"], "not_available")

    def test_the_two_ways_to_the_pto_draw_agree(self):
        self.assertLess(abs(self.report["cross_check"]["difference_pct"]), 3.0)

    def test_the_difference_is_the_pto_term(self):
        from harvest_integrations.telemetry.kpi import kpis_from_csv
        gap = kpis_from_csv(REAL, REPO / "config.yaml")["discrepancy"]
        causes = {c["id"]: c for c in gap["causes"]}
        self.assertAlmostEqual(gap["difference_kwh"], 7.44, delta=0.02)
        self.assertAlmostEqual(causes["pto_term"]["difference_kwh"], 8.51, delta=0.02)
        self.assertAlmostEqual(causes["driving_term"]["difference_kwh"], -0.94, delta=0.02)
        self.assertAlmostEqual(causes["idle_term"]["difference_kwh"], -0.13, delta=0.02)


if __name__ == "__main__":
    unittest.main()
