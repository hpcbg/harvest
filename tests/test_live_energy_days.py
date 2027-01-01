"""Whole farm days in virtual time: does the energy in the batteries follow what
the tractors really did, and nothing else?

The scheduler, the engine, the odometer, the devices, the FIWARE mapper, the
history and its alert rules are the real ones (tests/support/virtual_farm.py).
"""
import json
import random
import tempfile
import unittest

from harvest_integrations.analytics import summary
from tests.support.virtual_farm import HZ, VirtualFarm

CAPACITY, PER_KM, PER_HOUR = 44.0, 0.5, 0.3                      # pilot6_grid
FLOWS = ("start_kwh", "driving_kwh", "pto_kwh", "standby_kwh", "charged_kwh", "v2l_kwh")


def day_of(farm, run_id):
    """What the end of a farm day recorded about each tractor."""
    closed, = [e["data"] for e in farm.outbox.retained()
               if e["kind"] == "run.closed" and e["run_id"] == run_id]
    return closed["final"]["tractors"]


def explained(use):
    return (use["start_kwh"] + use["charged_kwh"] - use["driving_kwh"] - use["pto_kwh"]
            - use["standby_kwh"] - use["v2l_kwh"])


class FarmCase(unittest.TestCase):
    def farm(self, **settings):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        farm = VirtualFarm(folder.name, **{"consumption": True, **settings})
        self.addCleanup(farm.close)
        return farm

    def balances(self, farm):
        return {t.id: tuple(round(getattr(t.use, name), 6) for name in FLOWS)
                for t in farm.devices.tractors}


class TestTwoFarmDays(FarmCase):
    """One experiment, looked at from several sides."""

    @classmethod
    def setUpClass(cls):
        folder = tempfile.TemporaryDirectory()
        cls.addClassCleanup(folder.cleanup)
        cls.f = farm = VirtualFarm(folder.name, consumption=True)
        cls.addClassCleanup(farm.close)
        farm.start_day()
        farm.request_charge("tractor_3")                        # 30 %; the others are left alone
        cls.runs, cls.odometers, cls.moving_s = [], [], []
        for _ in range(2):
            run = farm.recorder.current()["run_id"]
            before = {t: dict(r) for t, r in farm.motion.document()["tractors"].items()}
            farm.until(lambda run=run: farm.recorder.current()["run_id"] != run, 4000)
            after = {t: dict(r) for t, r in farm.motion.document()["tractors"].items()}
            cls.runs.append(run)
            cls.odometers.append({t: after[t]["distance_m"] - before[t]["distance_m"]
                                  for t in after})
            cls.moving_s.append({t: after[t]["moving_s"] - before[t]["moving_s"] for t in after})
        cls.days = [day_of(farm, run) for run in cls.runs]
        farm.run(4)                                             # the mirror's last cycle

    def test_every_kilowatt_hour_is_explained(self):
        for day in self.days:
            for tractor, row in day.items():
                with self.subTest(tractor):
                    self.assertAlmostEqual(row["energy_kwh"], explained(row["energy_use"]),
                                           delta=0.002)
                    self.assertAlmostEqual(row["soc_pct"], 100 * row["energy_kwh"] / CAPACITY,
                                           delta=0.01)
                    self.assertEqual(str(row["energy_use"]["short_kwh"]), "0.0")  # not -0.0

    def test_driving_is_billed_by_the_odometer(self):
        self.assertGreater(sum(self.odometers[0].values()), 300.0)
        for day, odometers in zip(self.days, self.odometers):
            for tractor, row in day.items():
                with self.subTest(tractor):
                    self.assertAlmostEqual(row["energy_use"]["distance_m"], odometers[tractor],
                                           delta=0.2)
                    self.assertAlmostEqual(row["energy_use"]["driving_kwh"],
                                           odometers[tractor] / 1000.0 * PER_KM, delta=0.0002)

    def test_only_the_mowing_costs_pto_energy(self):
        """Six tasks a day, one of them with the PTO: 10 kW for its 12 farm minutes.

        (Until Phase 4B this experiment had work on its first day only: tractor
        3 came off its charger for the trailer task and stood on the pad, so the
        day was never finished and the next one had nothing new.  It pulls out
        to couple now, and the second day does its six tasks too.)"""
        for day in self.days:
            used = [row["energy_use"]["pto_kwh"] for row in day.values()]
            self.assertEqual(len([u for u in used if u]), 1)
            self.assertAlmostEqual(sum(used), 10.0 * 12 / 60, delta=0.02)

    def test_standing_costs_the_rest_of_the_day(self):
        """Day two is a whole day.  What a tractor neither drove (the odometer's
        own moving time: one second is one farm minute) nor worked with the PTO
        (10 kW), it stood."""
        for tractor, row in self.days[1].items():
            with self.subTest(tractor):
                use = row["energy_use"]
                stood_h = 24.0 - self.moving_s[1][tractor] / 60.0 - use["pto_kwh"] / 10.0
                self.assertGreater(self.moving_s[1][tractor], 30.0, "it did drive")
                self.assertAlmostEqual(use["standby_kwh"], stood_h * PER_HOUR, delta=0.03)
                self.assertLess(use["standby_kwh"], 24 * PER_HOUR)

    def test_the_second_day_starts_with_what_the_first_one_left(self):
        for tractor, row in self.days[1].items():
            left = self.days[0][tractor]["energy_kwh"]
            self.assertAlmostEqual(row["energy_use"]["start_kwh"], left, delta=0.02)

    def test_the_history_holds_what_the_devices_said(self):
        for run_id, day in zip(self.runs, self.days):
            for tractor, row in day.items():
                for metric, name in (("tractor.soc_pct", "soc_pct"),
                                     ("tractor.energy_kwh", "energy_kwh")):
                    with self.subTest(tractor, metric=metric):
                        stored = self.f.history.rows(metric, tractor, run_id)
                        self.assertGreater(len(stored), 400)
                        self.assertEqual(stored[-1][2], row[name])
                        if metric == "tractor.energy_kwh" and tractor != "tractor_3":
                            falls = [a[2] - b[2] for a, b in zip(stored, stored[1:])]
                            self.assertGreaterEqual(min(falls), 0.0, "nothing charged it")

    def test_the_summary_tells_the_same(self):
        store = self.f.history.store
        for run_id, day in zip(self.runs, self.days):
            body = summary.summarise(store.db, store.run(run_id))
            for row in body["tractors"]:
                use = day[row["asset_id"]]["energy_use"]
                with self.subTest(row["asset_id"]):
                    self.assertEqual(row["battery_signal"], "varies")
                    self.assertEqual(row["soc"]["end_pct"], day[row["asset_id"]]["soc_pct"])
                    # Power is stored in steps of 0.1 kW, a reading every other farm minute.
                    self.assertAlmostEqual(0.95 * row["charge_received_kwh"]["value"],
                                           use["charged_kwh"], delta=0.02 * use["charged_kwh"] + .2)

    def test_no_alert_doubts_the_batteries(self):
        self.assertEqual([a["rule"] for a in self.f.alerts() if a["rule"].startswith("battery.")],
                         [])


class TestWhatChangesNothing(FarmCase):
    """Who watches, how often, and what fails on the way there."""

    def until_noon(self, farm, during=lambda farm: None, then=lambda farm: None):
        farm.start_day()
        during(farm)
        farm.until_farm_min(720)
        then(farm)
        farm.run(3)
        return self.balances(farm)

    def test_watching_does_not_drain_a_battery(self):
        usual = self.until_noon(self.farm())
        self.assertGreater(usual["tractor_1"][1] + usual["tractor_2"][1], 0.05)
        for name, settings, during in (
                ("a mirror four times as fast", {"mirror_s": 0.5}, lambda f: None),
                ("no broker, no history", {}, lambda f: f.broker_answers(False)),
                ("a browser that asks every engine step", {},
                 lambda f: f.probes.append(lambda farm: farm.snapshot()))):
            with self.subTest(name):
                self.assertEqual(self.until_noon(self.farm(**settings), during), usual)

    def test_documents_that_come_late_or_twice(self):
        usual = self.until_noon(self.farm())
        farm, chance = self.farm(), random.Random(41)
        deliver, sent = farm.writer._write, []

        def unreliable(tractor, text):
            sent.append((tractor, text))
            if chance.random() < 0.2:
                deliver(*chance.choice(sent))                   # an old one again, out of order
            if chance.random() < 0.4:
                raise ConnectionError("lost on the way")
            return deliver(tractor, text)

        def reliable(farm):
            farm.writer._write = deliver

        farm.writer._write = unreliable
        balance = self.until_noon(farm, then=reliable)
        self.assertGreater(farm.writer.status()["failed"], 50)
        self.assertGreater(sum(t.meter.counted["late"] for t in farm.devices.tractors), 5)
        for tractor in usual:
            for name, a, b in zip(FLOWS, usual[tractor], balance[tractor]):
                with self.subTest(tractor, flow=name):
                    self.assertAlmostEqual(a, b, places=6)


class TestInterruptions(FarmCase):
    def test_a_pause_costs_nothing(self):
        farm = self.farm()
        farm.start_day()
        farm.request_charge("tractor_3")
        farm.until_farm_min(560)
        engine, farm.engine = farm.engine, None                 # it no longer reports
        farm.until(lambda: farm.recorder.current()["state"] == "held", 60)
        farm.run(2)
        before = self.balances(farm)
        farm.run(120)                                           # two farm hours, if they passed
        self.assertEqual(self.balances(farm), before)
        farm.engine = engine
        farm.run(30)
        after = self.balances(farm)
        self.assertEqual(farm.recorder.current()["state"], "active")
        self.assertGreater(after["tractor_3"][4], before["tractor_3"][4], "it charges again")
        spent = after["tractor_1"][3] - before["tractor_1"][3]
        self.assertGreater(spent, 0.0)
        self.assertLess(spent, 30 / 60 * PER_HOUR + 0.001, "nothing of the pause is caught up")

    def test_a_new_simulator_does_not_bill_the_way_home(self):
        """Every tractor is back at its place, without having driven there."""
        farm = self.farm()
        farm.start_day()
        farm.until(lambda: sum(t.use.distance_m for t in farm.devices.tractors) > 100)
        driven = {t.id: t.use.distance_m for t in farm.devices.tractors}
        farm.start_engine()
        farm.token = farm.session
        farm.run(1)
        self.assertLess(max(t.use.distance_m - driven[t.id] for t in farm.devices.tractors), 8.0)
        farm.until(lambda: sum(t.use.distance_m for t in farm.devices.tractors)
                   > sum(driven.values()) + 50)                 # and it goes on counting
        for t in farm.devices.tractors:
            self.assertAlmostEqual(t.energy_kwh, t.use.expected_kwh(), places=6)

    def test_a_charged_tractor_leaves_its_charger_for_work(self):
        """Tractor 3 is charged after the work of the first day, and nobody tells
        it to stop.  The next work begins at midnight."""
        farm = self.farm()
        farm.start_day()
        farm.until_farm_min(780)
        farm.request_charge("tractor_3")
        tractor = next(t for t in farm.devices.tractors if t.id == "tractor_3")
        first = farm.recorder.current()["run_id"]
        farm.until(lambda: tractor.topped_up, 1000)
        farm.run(200)                                           # there is nothing to do
        self.assertEqual(tractor.docked_charger, "charger_1")
        self.assertGreaterEqual(tractor.soc_pct, 98.0, "it is kept full meanwhile")
        farm.until(lambda: farm.recorder.current()["run_id"] != first, 1000)
        seen = []
        farm.probes.append(lambda f: seen.append((
            f.service.task_goals()["assignments"].get("tractor_3"), tractor.charging,
            tractor.docked_charger, next(c.power_kw for c in f.devices.chargers))))
        farm.run(120)
        at_work = [row for row in seen if row[0]]
        self.assertGreater(len(at_work), 30 * HZ)
        self.assertEqual({row[1:] for row in at_work[3 * HZ:]}, {(False, None, 0.0)},
                         "its device knows of the task three seconds later at the latest")
        self.assertGreater(tractor.use.distance_m, 100.0)
        self.assertEqual(farm.alerts("charger.occupancy"), [], "the charger knows that it left")

    def test_an_empty_battery_stops_a_tractor_until_it_is_charged(self):
        farm = self.farm()
        farm.start_day()
        moving = lambda: next((t for t, r in farm.motion.document()["tractors"].items()  # noqa: E731
                               if r["speed_mps"] > 2.0 and r["task_id"]), None)
        name = farm.until(moving)
        tractor = next(t for t in farm.devices.tractors if t.id == name)
        tractor.soc_pct = 2.02                                  # nearly empty, on its way
        tractor.use.start_kwh += tractor.energy_kwh - tractor.use.expected_kwh()
        farm.until(lambda: tractor.exhausted, 60)
        farm.run(4)                                             # the stop arrives, it brakes
        where = farm.motion.document()["tractors"][name]["distance_m"]
        task = farm.service.task_goals()["assignments"][name]
        farm.run(60)
        report = farm.motion.document()["tractors"][name]
        self.assertAlmostEqual(report["distance_m"], where, delta=0.1)
        self.assertEqual(farm.service.task_goals()["assignments"][name], task, "it keeps its task")
        self.assertEqual([a["asset_id"] for a in farm.alerts("battery.empty")], [name])
        self.assertEqual(farm.alerts("tractor.stalled"), [], "it is not stuck, it is empty")
        self.assertGreaterEqual(tractor.soc_pct, 0.0)
        farm.request_charge(name)
        farm.until(lambda: not tractor.exhausted, 60)
        farm.until(lambda: farm.motion.document()["tractors"][name]["distance_m"] > where + 5, 120)
        self.assertEqual(farm.alerts("battery.empty")[0]["state"], "resolved")


class TestStuckTractor(FarmCase):
    def test_one_that_rocks_against_an_obstacle_gets_nowhere(self):
        """Reported as MuJoCo reported a tractor behind its charger, for hours: the
        last digit flickers, and now and then it jolts at 0.2 m/s."""
        farm, dice = self.farm(), random.Random(4)
        farm.start_day()
        name = farm.until(lambda: next(
            (t for t, r in farm.motion.document()["tractors"].items()
             if r["speed_mps"] > 2.0 and r["task_id"] and r["distance_to_task_m"] > 20), None))
        entities, report = farm.engine.entities, dict(farm.engine.entities()[name])
        x, y = report["pose"][:2]

        def stuck():
            rows, jolt = entities(), dice.random() < 0.02
            rows[name] = {**report, "blocked": True, "blocked_reason": "obstacle_contact",
                          "pose": [round(x + dice.choice((0.0, 0.01)) + 0.03 * jolt, 2),
                                   round(y + dice.choice((0.0, 0.01)), 2)],
                          "speed_mps": 0.17 if jolt else 0.03, "moving": jolt,
                          "state_ts": rows[name].get("state_ts")}
            return rows

        farm.engine.entities = stuck
        farm.run(2)
        tractor = next(t for t in farm.devices.tractors if t.id == name)
        before = farm.motion.document()["tractors"][name]["distance_m"], tractor.use.driving_kwh
        farm.run(150)
        self.assertEqual(farm.motion.document()["tractors"][name]["distance_m"], before[0])
        self.assertEqual(tractor.use.driving_kwh, before[1])
        stall, = farm.alerts("tractor.stalled")
        self.assertEqual((stall["asset_id"], stall["state"], stall["occurrences"]), (name, "open", 1))


class TestStuckReading(FarmCase):
    def test_a_simulator_that_hears_nothing_is_noticed(self):
        """What the tractors do no longer reaches their batteries."""
        farm = self.farm()
        farm.start_day()
        farm.run(5)
        farm.writer._write = lambda tractor, text: True          # taken, and thrown away
        for t in farm.devices.tractors:
            t.meter.state = "none"
        farm.until_farm_min(1000)
        driven = {t: r["distance_m"] for t, r in farm.motion.document()["tractors"].items()}
        found = {a["asset_id"]: a for a in farm.alerts("battery.constant")}
        # Due after 0.1 % of 44 kWh, which is 88 m or 26 seconds of mowing.
        self.assertGreaterEqual(set(found), {t for t, m in driven.items() if m > 120})
        self.assertLessEqual(set(found), {t for t, m in driven.items() if m > 60})
        self.assertGreater(len(found), 0)
        for alert in found.values():
            self.assertEqual((alert["category"], alert["severity"]), ("quality", "warning"))
            self.assertLess(json.loads(json.dumps(alert["evidence"]))["threshold"]["value"], -0.09)


if __name__ == "__main__":
    unittest.main()
