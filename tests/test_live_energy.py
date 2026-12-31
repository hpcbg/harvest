"""The energy balance of the simulated tractors, from an engine's report to the
battery.  No Docker, no GPU, no ROS; the OPC-UA part needs ``asyncua``.

The numbers of the first class are the reference cases of the model: a 44.8 kWh
pack, 0.5 kWh per km, 0.3 kWh per hour of standby, 95 % charging efficiency.

Run:  python -m unittest tests.test_live_energy
"""
from __future__ import annotations

import asyncio
import contextlib
import importlib.util
import io
import json
import math
import os
import socket
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

from harvest_control.interface import Command
from harvest_integrations import activity
from harvest_integrations.activity import ActivityLedger, ActivityWriter, Totals
from harvest_integrations.analytics.energy import model_of
from harvest_integrations.codec import snapshot_from_dict, snapshot_to_dict
from harvest_integrations.motion import MotionTracker
from harvest_integrations.runs import run_config
from harvest_integrations.runtime import FleetRuntime
from harvest_integrations.simulators import battery
from harvest_integrations.simulators.battery import ActivityMeter, EnergyModel
from harvest_integrations.simulators.farm_state import FarmState
from harvest_integrations.simulators.isaac import contract


class Now:
    """A clock that is set by hand."""

    def __init__(self, at: float = 0.0):
        self.at = at

    def __call__(self) -> float:
        return self.at


def document(seq, run="day 1", *, tractor="tractor_1", source="server", state=None, age_s=0.0,
             since=(0.0, 0.0, 0.0), distance_m=0.0, pto_kwh=0.0, standby_min=0.0, **more):
    """What HARVEST writes to a simulated tractor (activity.py)."""
    body = {"schema": activity.SCHEMA, "tractor": tractor, "source": source, "seq": seq,
            "age_s": age_s, "state": state or ("active" if run else "none"), "run": run,
            "distance_m": distance_m, "pto_kwh": pto_kwh, "standby_min": standby_min, **more}
    if run:
        body["since"] = dict(zip(Totals._fields, since))
    return json.dumps(body)


def farm(soc=80.0, *, stations=None, **model):
    """A device simulator with one tractor and a charger of 6 kW, nothing else."""
    cfg = {"tractors": {"model": {"battery_capacity_kwh": 44.8, **model},
                        "fleet": [{"id": "tractor_1", "initial_soc_percent": soc}]},
           "charging": {"stations": stations or [{"id": "charger_1", "max_power_kw": 6.0}]},
           "energy_consumers": [{"id": "lamp", "power_kw": 0.0}],
           "grid": {"max_power_kw": 50.0}, "pv": {"farm_fixed_peak_kw": 0.0}}
    state = FarmState.from_config(cfg)
    return state, state.tractors[0]


def balance_error(tractor) -> float:
    """What the battery holds, less what its account says: 0 unless energy got lost."""
    return tractor.energy_kwh - tractor.use.expected_kwh()


class TestReferenceCases(unittest.TestCase):
    """Each flow by itself."""

    def after(self, soc=80.0, *, minutes=1, model=None, charge=False, v2l_kw=0.0, level=2, **done):
        state, tractor = farm(soc, **(model or {}))
        tractor.charge_request, tractor.v2l_kw = charge, v2l_kw
        state.chargers[0].level = level
        tractor.meter.offer(document(1, **done))
        for _ in range(minutes):
            state.tick(60.0)
        self.assertAlmostEqual(balance_error(tractor), 0.0, places=9)
        return state, tractor

    def test_one_kilometre(self):
        _, tractor = self.after(distance_m=1000.0)
        self.assertAlmostEqual(tractor.energy_kwh, 35.34, places=9)
        self.assertAlmostEqual(tractor.soc_pct, 78.884, places=3)
        self.assertAlmostEqual(tractor.use.driving_kwh, 0.5, places=9)

    def test_a_hundred_metres_are_a_tenth_of_a_percent(self):
        _, tractor = self.after(distance_m=100.0)
        self.assertAlmostEqual(80.0 - tractor.soc_pct, 0.1116, places=4)
        self.assertEqual(round(tractor.soc_pct), 80)            # flat at whole percent
        self.assertEqual(round(tractor.soc_pct, 2), 79.89)      # and not on the wire

    def test_pto_work(self):
        # 6 kW for ten farm minutes; the ledger's part is TestLedger.test_pto_work.
        _, tractor = self.after(pto_kwh=6.0 * 10 / 60)
        self.assertAlmostEqual(tractor.energy_kwh, 35.84 - 1.0, places=9)
        self.assertAlmostEqual(tractor.use.pto_kwh, 1.0, places=9)

    def test_an_hour_of_standby(self):
        _, tractor = self.after(standby_min=60.0)
        self.assertAlmostEqual(tractor.energy_kwh, 35.84 - 0.3, places=9)
        self.assertAlmostEqual(tractor.use.standby_kwh, 0.3, places=9)

    def test_standby_can_be_switched_off(self):
        _, tractor = self.after(standby_min=60.0, model={"idle_kwh_per_h": 0})
        self.assertEqual(tractor.energy_kwh, 35.84)

    def test_ten_minutes_of_charging(self):
        state, tractor = self.after(charge=True, minutes=10)
        self.assertAlmostEqual(tractor.energy_kwh, 35.84 + 0.95, places=9)
        self.assertAlmostEqual(tractor.use.charged_kwh, 0.95, places=9)
        self.assertAlmostEqual(state.charged_kwh, 1.0, places=9)        # at the grid
        self.assertAlmostEqual(state.chargers[0].power_kw, 6.0, places=9)

    def test_half_level_and_efficiency_come_from_the_configuration(self):
        state, tractor = self.after(charge=True, minutes=10, level=1,
                                    model={"charging_efficiency": 0.8})
        self.assertAlmostEqual(tractor.use.charged_kwh, 3.0 / 6 * 0.8, places=9)
        self.assertAlmostEqual(state.charged_kwh, 0.5, places=9)

    def test_a_full_battery_takes_only_what_fits(self):
        state, tractor = self.after(99.0, charge=True, minutes=10)
        self.assertEqual(tractor.soc_pct, 100.0)
        self.assertAlmostEqual(tractor.use.charged_kwh, 0.448, places=9)
        # And the meter pays for no more than that, losses included.
        self.assertAlmostEqual(state.charged_kwh, 0.448 / 0.95, places=9)
        self.assertEqual((state.chargers[0].power_kw, tractor.charging), (0.0, False))

    def test_feeding_the_farm(self):
        state, tractor = self.after(v2l_kw=3.0, minutes=10)
        self.assertAlmostEqual(tractor.energy_kwh, 35.84 - 0.5, places=9)
        self.assertAlmostEqual(tractor.use.v2l_kwh, 0.5, places=9)
        self.assertAlmostEqual(state.chargers[0].power_kw, -3.0, places=9)

    def test_feeding_the_farm_stops_at_the_reserve(self):
        _, tractor = self.after(6.0, v2l_kw=6.0, minutes=60)
        self.assertTrue(4.7 < tractor.soc_pct <= 5.0, tractor.soc_pct)

    def test_a_battery_cannot_give_more_than_it_has(self):
        _, tractor = self.after(5.0, distance_m=3000.0, pto_kwh=1.5)
        self.assertEqual(tractor.soc_pct, 0.0)
        self.assertTrue(tractor.exhausted)
        self.assertAlmostEqual(tractor.use.driving_kwh, 1.5, places=9)
        self.assertAlmostEqual(tractor.use.pto_kwh, 2.24 - 1.5, places=9)
        self.assertAlmostEqual(tractor.use.short_kwh, 3.0 - 2.24, places=9)

    def test_flows_that_coexist_add_up(self):
        state, tractor = self.after(charge=True, minutes=10, distance_m=200.0, pto_kwh=0.25,
                                    standby_min=9.0)
        self.assertAlmostEqual(tractor.energy_kwh, 35.84 + 0.95 - 0.1 - 0.25 - 0.045, places=9)

    def test_without_word_of_what_it_did_nothing_is_drained(self):
        state, tractor = farm()
        for _ in range(24 * 60):
            state.tick(60.0)
        self.assertEqual(tractor.soc_pct, 80.0)

    def test_the_grid_limit_holds_as_before(self):
        cfg = {"tractors": {"fleet": [{"id": f"tractor_{n}", "initial_soc_percent": 40}
                                      for n in (1, 2)]},
               "charging": {"stations": [{"id": f"charger_{n}", "max_power_kw": 6.6}
                                         for n in (1, 2)]},
               "energy_consumers": [{"id": "pump", "power_kw": 2.5, "always_on": True}],
               "grid": {"max_power_kw": 10.5}, "pv": {"farm_fixed_peak_kw": 0.0},
               "integrations": {"fleet": {"enforce_grid_limit": True}}}
        state = FarmState.from_config(cfg)
        for tractor in state.tractors:
            tractor.charge_request = True
        state.tick(60.0)
        self.assertAlmostEqual(state.grid_draw_kw, 10.5)
        self.assertAlmostEqual(sum(t.use.charged_kwh for t in state.tractors),
                               8.0 / 60 * 0.95, places=9)

    def test_senseless_parameters_fall_back_to_the_documented_ones(self):
        self.assertEqual(EnergyModel.from_config({"tractors": {"model": {
            "driving_kwh_per_km": -1, "idle_kwh_per_h": "nan", "charging_efficiency": 1.4}}}),
            EnergyModel())
        self.assertEqual(EnergyModel.from_config(None), EnergyModel(0.5, 0.3, 0.95))


class TestFullAndEmpty(unittest.TestCase):
    def test_a_full_tractor_is_done_charging_although_it_stands_by(self):
        """Charging wins over a task: a full one that is topped up for ever would
        never work again."""
        state, tractor = farm(99.9)
        tractor.charge_request = True
        charging = []
        for minute in range(1, 6 * 60):
            tractor.meter.offer(document(minute, standby_min=float(minute)))
            state.tick(60.0)
            charging.append(tractor.charging)
        full = charging.index(False)
        self.assertLess(full, 3)
        again = charging.index(True, full)
        self.assertTrue(2 * 60 < again < 4 * 60, again)          # 2 % of standby later
        self.assertFalse(charging[-1])
        self.assertAlmostEqual(balance_error(tractor), 0.0, places=9)

    def test_a_new_request_tops_up_at_once(self):
        state, tractor = farm(100.0)
        tractor.charge_request = True
        state.tick(60.0)
        tractor.meter.offer(document(1, standby_min=60.0))
        state.tick(60.0)
        self.assertLess(tractor.soc_pct, 99.4)
        self.assertFalse(tractor.charging)
        tractor.charge_request = False
        state.tick(60.0)
        tractor.charge_request = True
        state.tick(60.0)
        self.assertTrue(tractor.charging)

    def test_a_full_tractor_that_gets_work_leaves_its_charger(self):
        """Seen on a real stack: the request outlived the charge, so the charger
        went on charging a tractor in the field and called it back from its task."""
        state, tractor = farm(99.9)
        tractor.charge_request = True
        for minute in range(1, 4):
            tractor.meter.offer(document(minute, standby_min=float(minute)))
            state.tick(60.0)
        self.assertEqual((tractor.soc_pct > 99.9, tractor.docked_charger), (True, "charger_1"))
        received = tractor.use.charged_kwh
        for minute in range(4, 8 * 60):
            tractor.meter.offer(document(minute, standby_min=float(minute), busy=True,
                                         distance_m=5.0 * (minute - 4)))
            state.tick(60.0)
            self.assertFalse(tractor.charging)
            if minute == 4:
                self.assertEqual(state.chargers[0].docked, "tractor_1", "it still stands there")
        self.assertLess(tractor.soc_pct, 95.0)
        self.assertEqual(tractor.use.charged_kwh, received)
        self.assertEqual((tractor.docked_charger, state.chargers[0].docked), (None, None))
        tractor.charge_request = True                           # somebody asks again: it goes
        state.tick(60.0)
        self.assertTrue(tractor.charging)
        self.assertAlmostEqual(balance_error(tractor), 0.0, places=9)

    def test_a_tractor_that_is_stuck_at_its_charger_still_blocks_it(self):
        """It has work and cannot leave.  Nobody else may be sent there, it is not
        called back from its task to be topped up, and a new request counts."""
        state, tractor = farm(100.0)
        tractor.charge_request = True
        state.tick(60.0)
        for minute in range(2, 24 * 60):
            tractor.meter.offer(document(minute, standby_min=float(minute), busy=True,
                                         distance_m=0.3))
            state.tick(60.0)
            self.assertFalse(tractor.charging)
        self.assertEqual((state.chargers[0].docked, tractor.charge_request), ("tractor_1", False))
        self.assertLess(tractor.soc_pct, 85.0)
        tractor.charge_request = True
        state.tick(60.0)
        self.assertEqual((tractor.charging, tractor.docked_charger), (True, "charger_1"))

    def test_a_charge_that_is_under_way_comes_before_the_work(self):
        state, tractor = farm(97.0)
        tractor.charge_request = True
        state.tick(60.0)
        for minute in range(2, 60):
            tractor.meter.offer(document(minute, standby_min=float(minute), busy=True))
            state.tick(60.0)
            if not tractor.charging:
                break
        self.assertGreater(tractor.soc_pct, 99.9)
        for minute, metres, charger in ((60, 0.0, "charger_1"), (61, 3.0, None)):
            tractor.meter.offer(document(minute, standby_min=59.0, busy=True, distance_m=metres))
            state.tick(60.0)
            self.assertEqual(tractor.docked_charger, charger)

    def test_feeding_the_farm_goes_on_while_it_has_a_task(self):
        state, tractor = farm(100.0)
        tractor.charge_request, tractor.v2l_kw = True, 3.0
        for minute in range(1, 5):
            tractor.meter.offer(document(minute, busy=True))
            state.tick(60.0)
        self.assertEqual((tractor.docked_charger, tractor.discharging), ("charger_1", True))

    def test_empty_and_usable_again(self):
        state, tractor = farm(battery.EMPTY_PCT + 0.1)
        self.assertFalse(tractor.exhausted)
        tractor.meter.offer(document(1, distance_m=100.0))
        state.tick(60.0)
        self.assertTrue(tractor.exhausted)
        tractor.charge_request = True
        seen = []
        while tractor.soc_pct < 4.0:
            state.tick(60.0)
            seen.append((tractor.soc_pct, tractor.exhausted))
        self.assertTrue(all(empty == (soc < battery.USABLE_PCT) for soc, empty in seen), seen)

    def test_an_empty_tractor_neither_drives_nor_works(self):
        scene = {"entities": [
            {"id": "tractor_1", "kind": "tractor", "home": [10.0, 10.0]},
            {"id": "charger_1", "kind": "charger", "pose": [90.0, 90.0]}]}
        goals = {"tasks": {"task_1": {"location": [50.0, 50.0], "work_seconds": 12.0}},
                 "assignments": {"tractor_1": "task_1"}}

        def goal(exhausted, charging):
            use = {"model": 1, "exhausted": exhausted}
            return contract.goals_from_snapshot(scene, {
                "tractors": [{"id": "tractor_1", "soc_pct": 1.5, "charging": charging,
                              "position": [10.0, 10.0], "energy_use": use}],
                "chargers": [{"id": "charger_1", "power_kw": 6.0 if charging else 0.0,
                              "occupied_by": "tractor_1" if charging else None}]},
                goals)["goals"]["tractor_1"]

        self.assertEqual((goal(False, False)["activity"], goal(False, False)["task_id"]),
                         ("task", "task_1"))
        for charging in (False, True):
            with self.subTest(charging=charging):
                stopped = goal(True, charging)
                self.assertEqual((stopped["activity"], stopped["task_id"], stopped["charging"]),
                                 ("idle", None, charging))
        self.assertEqual((goal(False, True)["activity"], goal(False, True)["target"]),
                         ("charging", [90.0, 90.0]))


class TestConfiguration(unittest.TestCase):
    def test_the_devices_and_harvest_read_the_same_farm(self):
        """HARVEST records the model with every run and names it beside the chart.
        The devices once passed over config.local.yaml."""
        import yaml
        import main
        from harvest_integrations.farm import profiles
        from harvest_integrations.simulators.farm_sim import load_state
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "config.yaml"
            path.write_text((Path(main.__file__).parent / "config.yaml").read_text())
            for local in (None, {"tractors": {"model": {"driving_kwh_per_km": 1.25,
                                                        "idle_kwh_per_h": 0.1}}}):
                if local:
                    (Path(folder) / "config.local.yaml").write_text(yaml.safe_dump(local))
                for profile in ("", "default", *profiles.REGISTRY):
                    with self.subTest(local=bool(local), profile=profile), \
                            mock.patch.dict(os.environ, {"HARVEST_FARM_PROFILE": profile,
                                                         "HARVEST_CONFIG_PROFILE": ""}), \
                            contextlib.redirect_stdout(io.StringIO()):
                        cfg = profiles.apply(main.load_yaml_with_local(path), profile or None)
                        state = load_state(str(path))
                        self.assertEqual(state.model, EnergyModel.from_config(cfg))
                        self.assertEqual(state.model.driving_kwh_per_km, 1.25 if local else 0.5)
                        self.assertEqual(
                            {(t.id, t.capacity_kwh, t.soc_pct) for t in state.tractors},
                            {(t["id"], cfg["tractors"]["model"]["battery_capacity_kwh"],
                              float(t["initial_soc_percent"]))
                             for t in cfg["tractors"]["fleet"] if t.get("enabled", True)})


class TestMeter(unittest.TestCase):
    """The way of the documents to the device: each metre and minute counts once."""

    def setUp(self):
        self.now = Now(1000.0)
        self.meter = ActivityMeter("tractor_1", self.now)
        self.now.at += 100.0

    def metres(self, *documents):
        for text in documents:
            self.meter.offer(text)
        return sum(done.distance_m for _, done in self.meter.take())

    def test_lost_repeated_and_late_documents(self):
        first, second, third = (document(n, distance_m=n * 10.0) for n in (1, 2, 3))
        self.assertEqual(self.metres(first), 10.0)
        self.assertEqual(self.metres(third), 20.0)               # the second was lost
        self.assertEqual(self.metres(third, third, second, first), 0.0)
        self.assertEqual(self.meter.counted, {"taken": 2, "late": 2, "refused": 0, "reset": 0})

    def test_a_repetition_with_a_new_age_is_no_news(self):
        self.assertEqual(self.metres(document(1, distance_m=5.0, age_s=1.0),
                                     document(1, distance_m=5.0, age_s=6.0)), 5.0)

    def test_the_rest_of_the_old_day_goes_to_the_old_day(self):
        self.meter.offer(document(1, distance_m=100.0))
        self.meter.offer(document(2, "day 2", since=(130.0, 0.0, 0.0), distance_m=133.0))
        self.assertEqual([(run, round(done.distance_m, 6)) for run, done in self.meter.take()],
                         [("day 1", 130.0), ("day 2", 3.0)])

    def test_a_whole_day_without_connection_is_made_up_for(self):
        self.metres(document(1, distance_m=100.0))
        self.assertEqual(self.metres(document(900, "day 3", since=(700.0, 0, 0),
                                              distance_m=720.0)), 620.0)

    def test_a_day_that_ends_keeps_what_was_driven_last(self):
        self.metres(document(1, distance_m=100.0))
        self.assertEqual(self.metres(document(2, None, distance_m=104.0)), 4.0)
        self.assertEqual(self.metres(document(3, "day 2", since=(104.0, 0, 0),
                                              distance_m=104.0)), 0.0)

    def test_a_restarted_harvest_starts_a_count_of_its_own(self):
        self.metres(document(40, distance_m=100.0, source="before"))
        self.assertEqual(self.metres(document(1, "day 1b", distance_m=7.0, source="after")), 7.0)
        # What was still on its way from the old one is not taken any more.
        self.assertEqual(self.metres(document(41, distance_m=140.0, source="before")), 0.0)
        self.assertEqual(self.metres(document(2, "day 1b", distance_m=9.0, source="after")), 2.0)

    def test_a_restarted_device_starts_from_what_it_hears_first(self):
        # HARVEST has been counting for an hour, this device for 100 seconds.
        old = document(500, distance_m=4000.0, standby_min=600.0, age_s=3600.0)
        self.assertEqual(self.metres(old), 0.0)
        self.assertEqual(self.metres(document(501, distance_m=4003.0, standby_min=601.0,
                                              age_s=3601.0)), 3.0)
        self.meter.offer(document(502, "day 2", since=(4005.0, 0, 602.0), distance_m=4006.0,
                                  standby_min=602.0, age_s=3602.0))
        self.assertEqual([(run, done.distance_m) for run, done in self.meter.take()],
                         [("day 1", 2.0), ("day 2", 1.0)])

    def test_a_count_that_falls_is_a_new_baseline(self):
        self.metres(document(1, distance_m=500.0))
        self.assertEqual(self.metres(document(2, distance_m=20.0)), 0.0)
        self.assertEqual(self.metres(document(3, distance_m=25.0)), 5.0)
        self.assertEqual(self.meter.counted["reset"], 1)

    def test_nonsense_is_refused_and_counted(self):
        good = json.loads(document(1, distance_m=1.0))
        bad = ["", None, "no json", "[]", "{}", "[" * 3000, "x" * 5000,
               *(json.dumps({**good, **change}) for change in (
                   {"schema": "harvest-activity/2"}, {"seq": 0}, {"seq": 1.5}, {"seq": True},
                   {"distance_m": -1.0}, {"distance_m": "7"}, {"distance_m": None},
                   {"distance_m": 1e15}, {"distance_m": math.nan}, {"pto_kwh": math.inf},
                   {"tractor": "tractor_2"}, {"tractor": 1}, {"source": ""}, {"run": None},
                   {"state": "running"}, {"since": None}, {"since": [1, 2, 3]},
                   {"since": {"distance_m": 5.0, "pto_kwh": 0.0, "standby_min": 0.0}}))]
        for text in bad:
            with self.subTest(text=str(text)[:80]):
                self.assertEqual(self.metres(text), 0.0)
        self.assertEqual(self.meter.counted, {"taken": 0, "late": 0, "refused": len(bad) - 2,
                                              "reset": 0})
        self.assertEqual(self.metres(json.dumps(good)), 1.0)

    def test_a_pause_lasts_as_long_as_it_is_confirmed(self):
        self.meter.offer(document(1, state="held"))
        self.assertTrue(self.meter.held)
        self.now.at += battery.SILENT_S - 1
        self.meter.offer(document(1, state="held", age_s=29.0))
        self.now.at += battery.SILENT_S - 1
        self.assertTrue(self.meter.held)
        self.now.at += 2
        self.assertFalse(self.meter.held)

    def test_nothing_flows_during_a_pause(self):
        state, tractor = farm()
        for flow in ({"charge_request": True}, {"v2l_kw": 3.0}):
            with self.subTest(flow):
                state, tractor = farm()
                for name, value in flow.items():
                    setattr(tractor, name, value)
                tractor.meter.offer(document(1, state="held", distance_m=50.0))
                state.tick(60.0)
                before = tractor.energy_kwh                       # the 50 m were driven before
                for _ in range(30):
                    state.tick(60.0)
                self.assertEqual(tractor.energy_kwh, before)
                self.assertEqual((tractor.charging, tractor.discharging,
                                  state.chargers[0].power_kw), (False, False, 0.0))
                tractor.meter.offer(document(2, distance_m=50.0))
                state.tick(60.0)
                self.assertNotEqual(tractor.energy_kwh, before)
                self.assertAlmostEqual(balance_error(tractor), 0.0, places=9)


class TestOdometer(unittest.TestCase):
    """What the ledger takes from motion.py."""

    def setUp(self):
        self.tracker, self.at = MotionTracker(), 50_000.0

    def report(self, x, dt=0.2, session="s", y=0.0, **row):
        self.at += dt
        self.tracker.update({"kind": "lightweight", "ts": self.at, "tractors": {
            "tractor_1": {"pose": [x, y], "moving": False, **row}}}, session)
        return self.tracker.totals()["tractors"]["tractor_1"]

    def test_a_report_that_was_overtaken_changes_nothing(self):
        for x in (0.0, 1.0, 2.0):
            self.report(x, moving=True)
        self.report(1.0, dt=-0.2, moving=True)                    # the one before, too late
        self.at += 0.2
        self.assertAlmostEqual(self.report(3.0, moving=True)["distance_m"], 3.0)

    def test_an_engine_whose_clock_was_set_back_goes_on(self):
        for x in (0.0, 1.0, 2.0):
            self.report(x, moving=True)
        self.report(3.0, dt=-500.0, moving=True)
        for x in (4.0, 5.0, 6.0, 7.0):
            row = self.report(x, moving=True)
        self.assertAlmostEqual(row["distance_m"], 2.0 + 2.0)      # from the third one on

    def test_a_jump_and_another_session_are_not_driving(self):
        self.report(0.0)
        self.assertEqual(self.report(300.0, moving=True)["distance_m"], 0.0)
        self.assertEqual(self.report(301.0, session="other", moving=True)["distance_m"], 0.0)

    def test_the_last_digit_of_a_position_is_not_driving(self):
        """83.31 - 83.30 is a little more than 0.01 for a computer."""
        for turn in range(200):
            row = self.report(83.30 + 0.01 * (turn % 2), y=12.08 + 0.01 * (turn % 3 == 0))
        self.assertEqual(row["distance_m"], 0.0)
        self.assertAlmostEqual(self.report(84.30, y=12.08, moving=True)["distance_m"], 1.0, 1)

    def test_a_blocked_tractor_that_rocks_gets_nowhere(self):
        """As MuJoCo reported it from a tractor against a cabinet: 0.2 m/s now and then."""
        self.report(5.0, moving=True)
        for turn in range(300):
            row = self.report(5.0 + 0.04 * (turn % 3), moving=turn % 3 > 0, blocked=True)
        self.assertEqual(row["distance_m"], 0.0)
        self.assertEqual(set(row["spent_s"]), {("still", "")})
        row = self.report(5.3, moving=True)                       # it is free: 0.3 m from there
        self.assertAlmostEqual(row["distance_m"], 0.3)

    def test_a_blocked_tractor_that_does_get_away_has_driven(self):
        """One that is told to stop still rolls a little; a slow slide adds up as well."""
        self.report(0.0, moving=True)
        for turn in range(1, 21):
            row = self.report(0.1 * turn, moving=True, blocked=True)
        self.assertGreater(row["distance_m"], 1.4)
        self.assertAlmostEqual(self.report(2.1, moving=True)["distance_m"], 2.1)

    def test_what_the_time_was_spent_on(self):
        self.report(0.0)
        self.report(1.0, moving=True)
        self.report(1.0, moving=True)                             # the wheels turn, no more
        self.report(1.0, at_task=True, task_id="t")
        self.report(1.0, at_task=True, task_id="t", blocked=True)
        self.report(1.0, at_task=True, task_id="t", task_complete=True)
        row = self.report(1.0, dt=60.0)
        self.assertAlmostEqual(row["unobserved_s"], 60.0)
        self.assertEqual({key: round(value, 6) for key, value in row["spent_s"].items()},
                         {("driving", ""): 0.2, ("still", ""): 0.6, ("still", "t"): 0.2})

    def test_the_published_summary_has_not_changed(self):
        self.report(0.0)
        self.assertEqual(set(self.tracker._rows["tractor_1"]), {
            "distance_m", "moving_s", "jumps_ignored", "reports", "x", "y", "ts", "seq", "moving",
            "heading_deg", "speed_mps", "activity", "physical_state", "task_id", "at_task",
            "docked", "blocked", "blocked_reason", "distance_to_task_m", "contact_with",
            "contacts"})


class LedgerFarm:
    """An engine that drives one tractor by hand, the ledger, and the device."""

    def __init__(self, soc=80.0, pace=1.0, hz=5, tick_s=1.0, pto=None, **model):
        self.now, self.x = Now(50_000.0), 0.0
        self.tracker = MotionTracker()
        self.ledger = ActivityLedger(self.tracker, now=self.now, source="server")
        self.state, self.tractor = farm(soc, **model)
        self.tractor.meter = ActivityMeter("tractor_1", self.now)
        self.pace, self.hz, self.tick_s, self.pto = pace, hz, tick_s, pto or {}
        self.run_id, self.session, self.reports = "day 1", "engine 1", 0
        self.report()
        self.tell()

    def report(self, **row):
        self.tracker.update({"kind": "lightweight", "ts": self.now(), "tractors": {"tractor_1": {
            "pose": [self.x, 0.0], "moving": False, **row}}}, self.session)

    def tell(self, times=1):
        self.ledger.tick(self.run_id, self.state.elapsed_min,
                         lambda tractor, task: self.pto.get((tractor, task), 0.0))
        for _ in range(times):
            self.tractor.meter.offer(json.dumps(self.ledger.documents()["tractor_1"]))

    def second(self, metres=0.0, times=1, reports=True, **row):
        """One second of the farm: ``hz`` reports, then the device, then HARVEST."""
        for _ in range(self.hz):
            self.now.at += 1.0 / self.hz
            self.x += metres / self.hz
            if reports:
                self.report(moving=metres > 0.0, **row)
        self.state.tick(60.0 * self.pace)
        self.tell(times)

    def settle(self):
        self.state.tick(0.0)
        return self.tractor


class TestLedger(unittest.TestCase):
    """From the engine's reports to the battery, one kind of use at a time."""

    WORK = {"at_task": True, "task_id": "task_001", "activity": "working"}

    def test_one_kilometre(self):
        drive = LedgerFarm(idle_kwh_per_h=0)
        for _ in range(200):
            drive.second(metres=5.0)
        tractor = drive.settle()
        self.assertAlmostEqual(tractor.energy_kwh, 35.34, places=9)
        self.assertAlmostEqual(tractor.soc_pct, 78.884, places=3)
        self.assertAlmostEqual(tractor.use.distance_m, 1000.0, places=6)

    def test_driving_costs_no_standby(self):
        drive = LedgerFarm()
        for _ in range(200):
            drive.second(metres=5.0)
        self.assertAlmostEqual(drive.settle().use.standby_kwh, 0.0, places=9)

    def test_pto_work(self):
        work = LedgerFarm(pto={("tractor_1", "task_001"): 6.0})
        for _ in range(10):                                       # ten farm minutes
            work.second(**self.WORK)
        use = work.settle().use
        self.assertAlmostEqual(use.pto_kwh, 1.0, places=9)
        self.assertEqual(use.standby_kwh, 0.0)

    def test_work_without_pto_costs_standby_only(self):
        work = LedgerFarm()
        for _ in range(10):
            work.second(**self.WORK)
        use = work.settle().use
        self.assertEqual(use.pto_kwh, 0.0)
        self.assertAlmostEqual(use.standby_kwh, 0.3 / 6, places=9)

    def test_pto_power_belongs_to_the_task_and_its_tractor(self):
        work = LedgerFarm(pto={("tractor_2", "task_001"): 6.0, ("tractor_1", "task_002"): 6.0})
        for _ in range(10):
            work.second(**self.WORK)
        self.assertEqual(work.settle().use.pto_kwh, 0.0)

    def test_no_pto_on_the_way_when_blocked_or_when_done(self):
        for row in ({"task_id": "task_001"}, {**self.WORK, "blocked": True},
                    {**self.WORK, "task_complete": True}):
            with self.subTest(row):
                work = LedgerFarm(pto={("tractor_1", "task_001"): 6.0})
                for _ in range(10):
                    work.second(**row)
                self.assertEqual(work.settle().use.pto_kwh, 0.0)

    def test_an_hour_of_standing(self):
        still = LedgerFarm()
        for _ in range(60):
            still.second()
        self.assertAlmostEqual(still.settle().use.standby_kwh, 0.3, places=9)

    def test_a_blocked_tractor_drives_nowhere(self):
        """It wants to move and says so; its wheels turn and it rocks a little."""
        stuck = LedgerFarm()
        for _ in range(60):
            for turn in range(5):
                stuck.now.at, stuck.x = stuck.now.at + 0.2, 0.03 * (turn % 2)
                stuck.report(moving=True, speed_mps=4.0, task_id="task_001", blocked=True)
            stuck.state.tick(60.0)
            stuck.tell()
        use = stuck.settle().use
        self.assertEqual((use.distance_m, use.driving_kwh), (0.0, 0.0))
        self.assertAlmostEqual(use.standby_kwh, 0.3, places=9)

    def test_neither_pace_nor_polling_nor_repetition_changes_the_energy(self):
        """The same metres and farm minutes, told in different ways."""
        spent = []
        for pace, hz, times in ((1.0, 5, 1), (1.0, 5, 7), (1.0, 50, 1), (1.0, 1, 1),
                                (4.0, 5, 1), (0.25, 5, 3)):
            drive = LedgerFarm(pace=pace, hz=hz, pto={("tractor_1", "task_001"): 6.0})
            seconds = int(round(40 / pace))                       # 40 farm minutes of each
            for _ in range(seconds):
                drive.second(metres=200.0 / seconds, times=times)
            for _ in range(seconds):
                drive.second(times=times, **self.WORK)
            for _ in range(seconds):
                drive.second(times=times)
            use = drive.settle().use
            spent.append((use.driving_kwh, use.pto_kwh, use.standby_kwh, drive.tractor.soc_pct))
        for other in spent:
            for value, reference in zip(other, (0.1, 4.0, 0.2, 80.0 - 4.3 / 0.448)):
                self.assertAlmostEqual(value, reference, places=6)

    def test_a_silent_engine_costs_nothing_and_is_not_guessed_at(self):
        farm_ = LedgerFarm()
        for _ in range(20):
            farm_.second(reports=False)
        farm_.second()
        for _ in range(9):
            farm_.second()
        self.assertAlmostEqual(farm_.settle().use.standby_kwh, 0.3 / 6, delta=0.3 / 60)
        self.assertGreater(farm_.ledger.status()["tractors"]["tractor_1"]["unobserved_min"], 19.0)

    def test_a_pause_costs_nothing(self):
        farm_ = LedgerFarm()
        for _ in range(10):
            farm_.second()
        before = farm_.settle().energy_kwh
        farm_.ledger.hold()
        for _ in range(30):
            farm_.now.at += 1.0
            farm_.report()
            farm_.state.tick(60.0)
            farm_.tractor.meter.offer(json.dumps(farm_.ledger.documents()["tractor_1"]))
        self.assertTrue(farm_.tractor.meter.held)
        self.assertEqual(farm_.tractor.energy_kwh, before)
        farm_.tell()
        for _ in range(10):
            farm_.second()
        self.assertAlmostEqual(farm_.settle().use.standby_kwh, 0.1, places=9)

    def test_midnight_divides_the_days_and_loses_nothing(self):
        farm_ = LedgerFarm()
        for _ in range(100):
            farm_.second(metres=2.0)
        first = farm_.tractor.use
        farm_.run_id = "day 2"
        for _ in range(100):
            farm_.second(metres=2.0)
        second = farm_.settle().use
        self.assertIsNot(first, second)
        self.assertAlmostEqual(first.distance_m, 202.0, places=6)      # the tick that saw it
        self.assertAlmostEqual(second.distance_m, 198.0, places=6)
        self.assertAlmostEqual(second.start_kwh, first.expected_kwh(), places=9)
        self.assertAlmostEqual(balance_error(farm_.tractor), 0.0, places=9)
        self.assertAlmostEqual(farm_.tractor.energy_kwh, 35.84 - 0.2, places=9)

    def test_another_engine_takes_over_without_a_jump_in_energy(self):
        farm_ = LedgerFarm(idle_kwh_per_h=0)
        for _ in range(50):
            farm_.second(metres=2.0)
        farm_.ledger.close()
        farm_.session, farm_.run_id, farm_.x = "engine 2", "day 1 again", 0.0
        for _ in range(3):                                        # not anybody's day yet
            farm_.now.at += 1.0
            farm_.x += 5.0
            farm_.report(moving=True)
        farm_.tell()
        for _ in range(50):
            farm_.second(metres=2.0)
        self.assertAlmostEqual(farm_.settle().energy_kwh, 35.84 - 0.1, places=9)
        self.assertAlmostEqual(farm_.tractor.use.distance_m, 100.0, places=6)

    def test_a_device_that_restarts_is_not_billed_for_its_absence(self):
        """Its farm minutes begin again at zero.  Read as a time of day, that
        could look like hours of PTO work."""
        farm_ = LedgerFarm(pto={("tractor_1", "task_001"): 6.0})
        for _ in range(600):
            farm_.second(**self.WORK)
        farm_.state, farm_.tractor = farm(80.0)
        farm_.tractor.meter = ActivityMeter("tractor_1", farm_.now)
        farm_.tell()
        for _ in range(10):
            farm_.second(**self.WORK)
        farm_.settle()
        self.assertAlmostEqual(farm_.tractor.use.pto_kwh, 1.0, places=6)
        self.assertAlmostEqual(balance_error(farm_.tractor), 0.0, places=9)

    def test_an_outage_is_made_up_for_exactly(self):
        lost, told = LedgerFarm(), LedgerFarm()
        for second in range(120):
            lost.second(metres=1.5, times=0 if 20 <= second < 90 else 1)
            told.second(metres=1.5)
        self.assertAlmostEqual(lost.settle().energy_kwh, told.settle().energy_kwh, places=9)


class TestWriter(unittest.TestCase):
    def setUp(self):
        self.now, self.sent, self.answer = Now(), [], True
        tracker = MotionTracker()
        tracker.update({"ts": 5.0, "tractors": {"tractor_1": {"pose": [0, 0]}}}, "s")
        self.ledger = ActivityLedger(tracker, now=self.now)
        self.writer = ActivityWriter(self.ledger, self.write, now=self.now, start=False)

    def write(self, tractor, text):
        if isinstance(self.answer, Exception):
            raise self.answer
        self.sent.append(json.loads(text))
        return self.answer

    def test_only_news_is_written_and_repeated_now_and_then(self):
        self.writer.round()
        self.assertEqual(self.sent, [])                           # no farm day, nothing to say
        self.ledger.tick("day 1", 0.0)
        for _ in range(4):
            self.writer.round()
        self.assertEqual(len(self.sent), 1)
        self.now.at += activity.REPEAT_S
        self.writer.round()
        self.assertEqual([d["seq"] for d in self.sent], [1, 1])
        self.ledger.tick("day 1", 1.0)
        self.writer.round()
        self.assertEqual(self.sent[-1]["seq"], 2)

    def test_what_could_not_be_written_is_said_and_made_up_for(self):
        self.answer = ConnectionError("tractor_1 does not answer")
        self.ledger.tick("day 1", 0.0)
        self.writer.round()
        self.assertEqual((self.writer.status()["failed"], self.sent), (1, []))
        self.assertIn("does not answer", self.writer.status()["last_error"])
        self.answer = True
        self.writer.round()
        self.assertEqual(len(self.sent), 1)
        self.assertIsNone(self.writer.status()["last_error"])

    def test_a_device_without_such_a_battery(self):
        self.answer = False
        self.ledger.tick("day 1", 0.0)
        self.writer.round()
        self.assertEqual((self.writer.status()["accepted"], self.writer.status()["written"]),
                         (False, 0))

    def test_the_thread_writes_at_once_and_ends(self):
        done = threading.Event()
        writer = ActivityWriter(self.ledger, lambda *_: done.set() or True, period_s=60.0)
        self.ledger.tick("day 1", 0.0)
        self.assertTrue(done.wait(5.0))
        writer.close()
        self.assertFalse(writer._thread.is_alive())


async def _simulator_from_before(endpoint):
    """The tractors as the device simulator showed them before it had a balance."""
    from asyncua import Server, ua
    server = Server()
    await server.init()
    server.set_endpoint(endpoint)
    index = await server.register_namespace("harvest")
    tractor = await server.nodes.objects.add_object(index, "tractor_1")
    for name, value, kind in (
            ("SoC_pct", 80.0, "Double"), ("Energy_kWh", 35.84, "Double"),
            ("Available", True, "Boolean"), ("Charging", False, "Boolean"),
            ("Discharging", False, "Boolean"), ("Discharge_kW", 0.0, "Double"),
            ("Pos_X", 1.0, "Double"), ("Pos_Y", 2.0, "Double"),
            ("Charge_Request", 0, "Int32"), ("V2L_kW", 0.0, "Double")):
        node = await tractor.add_variable(index, name, value, getattr(ua.VariantType, kind))
        await node.set_writable()
    await server.start()
    return server


@unittest.skipUnless(importlib.util.find_spec("asyncua"), "asyncua is not installed")
class TestOverOpcUa(unittest.TestCase):
    """The same through a real OPC-UA server and HARVEST's own client."""

    def setUp(self):
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", 0))
            self.port = probe.getsockname()[1]
        self.endpoint = f"opc.tcp://127.0.0.1:{self.port}/harvest/"
        self.state, self.tractor = farm()
        self.pause, self.stop = 0.02, threading.Event()
        env = {k: v for k, v in os.environ.items() if not k.startswith("HARVEST_")}
        patch = mock.patch.dict(os.environ, env, clear=True)
        patch.start()
        self.addCleanup(patch.stop)

    def serve(self, before=False):
        from harvest_integrations.simulators.opcua_server import OpcUaFarmServer
        started = threading.Event()

        async def run():
            server = (await _simulator_from_before(self.endpoint) if before
                      else OpcUaFarmServer(self.state, self.endpoint))
            if not before:
                await server.start()
            started.set()
            while not self.stop.is_set():
                if not before:
                    self.state.tick(60.0)
                    await server.sync()
                await asyncio.sleep(self.pause)
            await server.stop()

        thread = threading.Thread(target=lambda: asyncio.run(run()), daemon=True)
        thread.start()
        self.addCleanup(thread.join, 10.0)
        self.addCleanup(self.stop.set)
        self.assertTrue(started.wait(15.0))

    def fleet(self, **settings):
        fleet = FleetRuntime({
            "tractors": {"fleet": [{"id": "tractor_1"}]},
            "integrations": {"fleet": {"backend": "devices", "modbus_host": "127.0.0.1",
                                       "modbus_port": 9, "opcua_endpoint": self.endpoint,
                                       **settings}}})
        self.addCleanup(fleet.close)
        return fleet

    def until(self, what, seconds=10.0):
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            found = what()
            if found:
                return found
            time.sleep(0.02)
        self.fail("it did not happen in time")

    def test_a_drive_reaches_the_battery_and_the_reading(self):
        self.serve()
        fleet, tracker = self.fleet(), MotionTracker()
        ledger = ActivityLedger(tracker)
        fleet.follow_activity(ledger)
        reading = self.until(lambda: fleet.snapshot().tractors[0].energy_use)
        self.assertEqual((reading["model"], reading["exhausted"], reading["start_kwh"]),
                         (battery.MODEL_VERSION, False, 35.84))
        at = time.time()
        for step in range(1001):                                  # one kilometre
            tracker.update({"ts": at + step * 0.2, "tractors": {"tractor_1": {
                "pose": [float(step), 0.0], "moving": True}}}, "s")
            if step in (0, 500, 1000):
                minutes = fleet.snapshot().tractors[0].energy_use["elapsed_min"]
                ledger.tick("day 1", minutes)
                self.until(lambda: fleet.activity.status()["written"] and self.tractor.meter.seq)
        self.until(lambda: self.tractor.use.distance_m >= 999.9)
        self.until(lambda: fleet.snapshot().tractors[0].energy_use["distance_m"] >= 999.9)
        seen = fleet.snapshot().tractors[0]
        self.assertEqual(seen.energy_use["driving_kwh"], 0.5)
        self.assertAlmostEqual(seen.energy_kwh, 35.34, places=2)
        self.assertAlmostEqual(seen.soc_pct, 78.88, places=2)
        self.assertEqual(seen.energy_use["seq"], self.tractor.meter.seq)
        # The snapshot survives the way to every other client.
        wire = json.loads(json.dumps(snapshot_to_dict(fleet.snapshot())))
        self.assertEqual(snapshot_from_dict(wire).tractors[0].energy_use["driving_kwh"], 0.5)

    def test_a_run_records_what_the_device_reckons_with(self):
        """The device reads its settings at every start of an engine, HARVEST only
        when it starts itself.  After an edit they differ, and the device counts."""
        self.state.model = EnergyModel(driving_kwh_per_km=0.7)
        self.serve()
        fleet = self.fleet()
        use = self.until(lambda: fleet.snapshot().tractors[0].energy_use)
        config = run_config({"tractors": {"model": {"driving_kwh_per_km": 0.5}}}, battery=use)
        model = model_of(json.loads(json.dumps(config)))
        self.assertEqual((model.driving_kwh_per_km, model.capacity_kwh, model.version),
                         (0.7, 44.8, battery.MODEL_VERSION))

    def test_nothing_is_written_to_a_real_tractor(self):
        self.serve()
        fleet = self.fleet(source_kind="field_devices")
        ledger = ActivityLedger(MotionTracker())
        fleet.follow_activity(ledger)
        self.assertIsNone(fleet.activity)
        seen = fleet.snapshot().tractors[0]
        self.assertIsNone(seen.energy_use)
        self.assertEqual(seen.soc_pct, 80.0)
        self.assertNotIn("energy_use", snapshot_to_dict(fleet.snapshot())["tractors"][0])
        self.assertEqual(self.tractor.meter.counted["taken"], 0)

    def test_a_simulator_from_before_this_model_still_works(self):
        self.serve(before=True)
        fleet, tracker = self.fleet(), MotionTracker()
        tracker.update({"ts": 5.0, "tractors": {"tractor_1": {"pose": [0, 0]}}}, "s")
        seen = fleet.snapshot().tractors[0]
        self.assertEqual((seen.soc_pct, seen.available, seen.energy_use), (80.0, True, None))
        ledger = ActivityLedger(tracker)
        fleet.follow_activity(ledger)
        ledger.tick("day 1", 0.0)
        self.until(lambda: fleet.activity.status()["accepted"] is False)
        self.assertIsNone(fleet.activity.status()["last_error"])
        self.assertTrue(fleet.snapshot().tractors[0].available)

    def test_a_tractor_that_leaves_ends_its_request_on_the_wire(self):
        """Otherwise the next request would say what the node says already."""
        self.tractor.soc_pct = 99.9
        self.serve()
        fleet = self.fleet()
        fleet.submit([Command.request_charge("tractor_1")])
        self.until(lambda: self.tractor.topped_up)
        self.assertEqual(self.tractor.docked_charger, "charger_1")
        tracker = MotionTracker()
        tracker.update({"ts": 5.0, "tractors": {"tractor_1": {"pose": [0, 0]}}}, "s")
        ledger = ActivityLedger(tracker)
        fleet.follow_activity(ledger)
        ledger.tick("day 1", 0.0, busy={"tractor_1"})
        self.until(lambda: self.tractor.leaving_m is not None)
        for step in range(1, 11):
            tracker.update({"ts": 5.0 + step, "tractors": {"tractor_1": {
                "pose": [step * 0.5, 0], "moving": True}}}, "s")
        ledger.tick("day 1", 1.0, busy={"tractor_1"})
        self.until(lambda: self.tractor.docked_charger is None)
        time.sleep(5 * self.pause)
        self.assertEqual((self.tractor.docked_charger, self.tractor.charge_request), (None, False))
        self.tractor.soc_pct = 60.0
        time.sleep(5 * self.pause)
        self.assertFalse(self.tractor.charging)
        fleet.submit([Command.request_charge("tractor_1")])
        self.until(lambda: self.tractor.charging)

    def test_a_device_that_is_away_is_told_the_rest_later(self):
        fleet, tracker = self.fleet(), MotionTracker()
        tracker.update({"ts": 5.0, "tractors": {"tractor_1": {"pose": [0, 0]}}}, "s")
        ledger = ActivityLedger(tracker)
        fleet.follow_activity(ledger)
        ledger.tick("day 1", 0.0)
        self.until(lambda: fleet.activity.status()["failed"])
        self.assertIn("ConnectionError", fleet.activity.status()["last_error"])
        self.serve()
        self.until(lambda: fleet.snapshot().tractors[0].energy_use and self.tractor.meter.seq)


if __name__ == "__main__":
    unittest.main()
