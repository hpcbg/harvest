"""Farm days with the charging policy, in virtual time.

The whole farm of tests/support/virtual_farm.py: the simulated devices with
their battery model, HARVEST's scheduler and task service, the Lightweight
engine driving on the real layout, the recorder and the history.  Nothing is
set by hand during a day: the tractors are where the engine drove them, and the
batteries hold what the devices counted.

What is asserted is what was MEASURED by the probe of
tests/support/charging_watch.py, once a farm minute: where a tractor stood when
a charge was asked for it and when the devices took it on, how low each battery
fell, who stood on which pad.
"""
import tempfile
import unittest

from harvest_integrations import charging
from tests.support.charging_watch import Watch
from tests.support.virtual_farm import VirtualFarm


class DayCase(unittest.TestCase):
    """One farm day per class: it is run once, and every test reads what it measured."""
    policy: dict = {}
    levels: dict = {}
    only_tasks = None
    until_min = 23 * 60 + 50.0

    @classmethod
    def adjust(cls, cfg):
        for entry in cfg["tractors"]["fleet"]:
            if entry["id"] in cls.levels:
                entry["initial_soc_percent"] = cls.levels[entry["id"]]
        if cls.only_tasks is not None:
            cfg["tasks"] = [t for t in cfg["tasks"] if t["id"] in cls.only_tasks]

    @classmethod
    def before_the_day(cls):
        """For what a person sets before the day begins."""

    @classmethod
    def the_day(cls):
        cls.farm.until_farm_min(cls.until_min)

    @classmethod
    def setUpClass(cls):
        cls.folder = tempfile.TemporaryDirectory()
        cls.farm = VirtualFarm(cls.folder.name, consumption=True, charging=dict(cls.policy),
                               adjust=cls.adjust)
        try:
            cls.before_the_day()
            cls.run_id = cls.farm.start_day()["run_id"]
            cls.watch = Watch(cls.farm)
            cls.the_day()
            cls.tasks = {row["id"]: row for row in cls.farm.service.document()["tasks"]}
            cls.document = cls.farm.service.charging_document()
        except BaseException:
            cls.tearDownClass()
            raise

    @classmethod
    def tearDownClass(cls):
        cls.farm.close()
        cls.folder.cleanup()

    def assert_charges_were_real(self):
        """Every charge was asked for at a named charger by a tractor standing on
        its pad, and that is where the devices took it on."""
        s = self.farm.service.charging.settings
        self.assertTrue(self.watch.requests)
        for request in self.watch.requests:
            self.assertIn(request["charger"], self.watch.pads, request)
            self.assertLessEqual(request["metres"], s.arrive_radius_m, request)
            self.assertFalse(request["moving"], request)
        self.assertTrue(self.watch.dockings)
        for docking in self.watch.dockings:
            self.assertLessEqual(docking["metres"], s.arrive_radius_m, docking)
        self.assertEqual(self.watch.crowded, [], "two tractors on one pad")
        self.assertEqual(self.watch.docked_in_queue, [])


class TestAPilotDay(DayCase):
    """The pilot farm as it is shipped (80, 55 and 30 %), the policy as it is shipped."""

    def test_the_work_of_the_day_is_done(self):
        self.assertEqual({row["state"] for row in self.tasks.values()}, {"completed"})
        self.assertEqual(len(self.tasks), 6)
        self.assertEqual(sum(row["interruptions"] for row in self.tasks.values()), 0)

    def test_nobody_runs_empty_and_nobody_comes_near_the_reserve(self):
        self.assertEqual(self.watch.exhausted, set())
        self.assertGreater(min(self.watch.lowest.values()), 25.0, self.watch.lowest)

    def test_every_charge_was_real(self):
        self.assert_charges_were_real()

    def test_the_two_low_tractors_topped_up_before_the_work_began(self):
        first = {r["tractor"]: r for r in reversed(self.watch.requests)}
        # 55 % and 30 % go at once; 80 % stays above the top-up level all day.
        self.assertEqual(set(first), {"tractor_2", "tractor_3"})
        for tractor in ("tractor_2", "tractor_3"):
            self.assertLess(first[tractor]["min"], 8 * 60 + 15.0, tractor)
            self.assertIn("tops up at", self.watch.events("top_up", tractor)[0]["reason"])
        top_up = self.farm.service.charging.settings.top_up_below_pct
        self.assertGreater(self.watch.lowest["tractor_1"], top_up)
        self.assertEqual(self.watch.was("tractor_1", charging.RETURNING), [])

    def test_a_top_up_ends_when_the_scheduler_has_work(self):
        released = self.watch.events("released_for_work")
        self.assertTrue(released)
        for event in released:
            self.assertIn("ends its charge for task_", event["reason"])

    def test_the_day_ends_with_charged_tractors(self):
        levels = {t.id: t.soc_pct for t in self.farm.devices.tractors}
        self.assertGreater(levels["tractor_2"], 95.0)            # 55 % in the morning
        self.assertGreater(levels["tractor_3"], 95.0)            # 30 % in the morning
        self.assertGreater(levels["tractor_1"], 60.0)            # never had to
        self.assertEqual(self.document["queue"], [])

    def test_what_the_policy_did_is_in_the_history_of_the_run(self):
        kinds = {}
        for kind, subject, tractor, _farm in self.farm.events(self.run_id):
            if kind.startswith("charging."):
                kinds.setdefault(kind, []).append((tractor, subject))
        for kind in ("charging.top_up", "charging.asks_for_charge", "charging.charging",
                     "charging.released_for_work"):
            self.assertIn(kind, kinds)
        for tractor, charger in kinds["charging.asks_for_charge"]:
            self.assertIn(tractor, self.watch.homes)
            self.assertIn(charger, self.watch.pads)


class TestGoingBackInTheMiddleOfATask(DayCase):
    """One tractor with 13.5 %, one task: twelve minutes of mowing at 10 kW.

    The other two are set to manual and hold too little for the scheduler to
    use them, so the story is one tractor's: out, back before the battery is at
    its reserve, a charge, out again for the rest."""
    policy = {"top_up_below_pct": 0, "no_new_work_below_pct": 0, "resume_at_pct": 20}
    levels = {"tractor_1": 13.5, "tractor_2": 9.0, "tractor_3": 9.0}
    only_tasks = ("task_001",)
    until_min = 14 * 60.0

    @classmethod
    def before_the_day(cls):
        for tractor in ("tractor_2", "tractor_3"):
            cls.farm.service.charging_command({"tractor": tractor, "action": "manual"})

    def test_the_task_is_finished_by_the_tractor_that_began_it(self):
        row = self.tasks["task_001"]
        self.assertEqual((row["state"], row["assigned_tractor"], row["interruptions"]),
                         ("completed", "tractor_1", 1))

    def test_it_went_back_before_the_reserve_and_arrived_with_it(self):
        reserve = self.farm.service.charging.settings.reserve_pct
        event, = self.watch.events("needs_charge", "tractor_1")
        self.assertIn("falls by 0.38 % a farm minute", event["reason"])
        request, = self.watch.requests
        self.assertEqual((request["tractor"], request["charger"]), ("tractor_1", "charger_1"))
        self.assertGreaterEqual(request["soc"], reserve, "it stood at the charger below its reserve")
        self.assertLess(request["soc"], reserve + 1.0, "and it did not go back early either")
        self.assertGreaterEqual(self.watch.lowest["tractor_1"], reserve)

    def test_the_work_that_was_done_stayed_done(self):
        history = self.watch.tasks["task_001"]
        states = [state for _minute, state, _tractor, _progress in history]
        self.assertEqual(states, ["pending", "assigned", "active", "deferred", "assigned",
                                  "active", "completed"])
        taken_at = history[3][3]
        self.assertGreater(taken_at, 30.0)
        self.assertLess(taken_at, 80.0)
        self.assertEqual(history[4][3], taken_at, "it was given out again as far as it was")
        self.assertEqual(history[5][3], taken_at, "and it went on from there")
        # Twelve minutes at 10 kW are 2 kWh, whoever interrupts them.
        use = next(t.use for t in self.farm.devices.tractors if t.id == "tractor_1")
        self.assertAlmostEqual(use.pto_kwh, 2.0, delta=0.1)

    def test_every_charge_was_real(self):
        self.assert_charges_were_real()

    def test_the_scheduler_took_it_back_at_its_own_level(self):
        """``resume_at_pct`` 20 lets the scheduler have the tractor from 20 %;
        the scheduler itself takes a charging tractor from 40 % (main.py)."""
        release, = self.watch.releases
        self.assertEqual(release["tractor"], "tractor_1")
        self.assertGreaterEqual(release["soc"], 40.0)
        self.assertLess(release["soc"], 42.0)
        self.assertTrue(self.watch.events("released_for_work", "tractor_1"))

    def test_a_manual_tractor_is_left_alone(self):
        for tractor in ("tractor_2", "tractor_3"):
            self.assertEqual(self.watch.events(tractor=tractor)[0]["event"], "manual")
            self.assertEqual(len(self.watch.events(tractor=tractor)), 1)
            self.assertEqual(self.document["tractors"][tractor]["mode"], "manual")
            self.assertLess(self.watch.lowest[tractor], 9.0)     # below every level, and left


class TestThreeTractorsAndTwoChargers(DayCase):
    """All three have to charge at the start of the day (14, 18 and 12 %)."""
    policy = {"top_up_below_pct": 0, "resume_at_pct": 30, "yield_at_pct": 30}
    levels = {"tractor_1": 14.0, "tractor_2": 18.0, "tractor_3": 12.0}
    until_min = 12 * 60.0

    def test_the_lowest_battery_chooses_first_and_takes_its_nearest_charger(self):
        first = sorted(self.watch.requests, key=lambda r: r["min"])[:2]
        self.assertEqual({(r["tractor"], r["charger"]) for r in first},
                         {("tractor_3", "charger_2"), ("tractor_1", "charger_1")})

    def test_the_third_waits_at_its_place_and_is_not_charged_there(self):
        waited = self.watch.was("tractor_2", charging.QUEUED)
        self.assertTrue(waited)
        self.assertEqual(self.watch.docked_in_queue, [])
        self.assertLess(self.watch.queued_away["tractor_2"], 1.0)
        docked, = [d for d in self.watch.dockings if d["tractor"] == "tractor_2"]
        self.assertGreater(docked["min"] - waited[0], 60.0, "it did wait")

    def test_a_charger_is_handed_over_when_its_tractor_may_work_again(self):
        event, = self.watch.events("yields")
        self.assertEqual(event["tractor"], "tractor_1")
        self.assertIn("for tractor_2", event["reason"])
        release = next(r for r in self.watch.releases if r["tractor"] == "tractor_1")
        self.assertGreaterEqual(release["soc"], 30.0)
        self.assertLess(release["soc"], 31.0)
        docked = next(d for d in self.watch.dockings if d["tractor"] == "tractor_2")
        self.assertEqual(docked["charger"], "charger_1")
        self.assertGreater(docked["min"], release["min"])
        self.assertLess(docked["min"] - release["min"], 15.0)

    def test_nobody_is_on_a_pad_with_somebody_else(self):
        self.assert_charges_were_real()

    def test_nobody_runs_empty_while_waiting(self):
        self.assertEqual(self.watch.exhausted, set())
        reserve = self.farm.service.charging.settings.reserve_pct
        self.assertGreater(min(self.watch.lowest.values()), reserve, self.watch.lowest)

    def test_the_tractor_that_gave_way_went_to_work(self):
        release = next(r for r in self.watch.releases if r["tractor"] == "tractor_1")
        given = [minute for history in self.watch.tasks.values()
                 for minute, state, tractor, _p in history
                 if state == "assigned" and tractor == "tractor_1"]
        self.assertTrue(given)
        self.assertLess(min(given) - release["min"], 5.0)


class TestWhatAnOperatorDoes(DayCase):
    """Tractor 1 (80 %) is sent to charger 2 by a person at the start of the day."""
    policy = {"top_up_below_pct": 0}
    levels = {"tractor_2": 70.0, "tractor_3": 70.0}
    until_min = 8 * 60 + 40.0

    @classmethod
    def the_day(cls):
        farm = cls.farm
        cls.sent = farm.service.charging_command(
            {"tractor": "tractor_1", "action": "charge", "charger": "charger_2"})
        farm.until_farm_min(9 * 60 + 20.0)                   # work has been given out meanwhile
        cls.at_work = dict(farm.service.document()["assignments"])
        cls.held = farm.service.charging_document()["tractors"]["tractor_1"]
        cls.refused = farm.service.charging_command(
            {"tractor": "tractor_1", "action": "charge", "charger": "charger_9"})
        cls.released = farm.service.charging_command(
            {"tractor": "tractor_1", "action": "release"})
        farm.until_farm_min(9 * 60 + 40.0)

    def test_it_charges_at_the_charger_that_was_named(self):
        self.assertTrue(self.sent["accepted"])
        request = self.watch.requests[0]
        self.assertEqual((request["tractor"], request["charger"]), ("tractor_1", "charger_2"))
        docked = self.watch.dockings[0]
        self.assertEqual((docked["tractor"], docked["charger"]), ("tractor_1", "charger_2"))
        self.assertLessEqual(docked["metres"], 2.0)

    def test_it_is_not_given_work_while_the_person_wants_it_charged(self):
        self.assertEqual((self.held["state"], self.held["need"]), ("charging", "operator"))
        self.assertNotIn("tractor_1", self.at_work)
        self.assertEqual(set(self.at_work), {"tractor_2", "tractor_3"})

    def test_a_charger_that_does_not_exist_is_refused(self):
        self.assertFalse(self.refused["accepted"])
        self.assertIn("charger_9", self.refused["reason"])

    def test_released_it_works_again(self):
        self.assertTrue(self.released["accepted"])
        self.assertTrue(self.watch.events("released_by_operator", "tractor_1"))
        self.assertIn("tractor_1", self.farm.service.document()["assignments"])
        self.assertEqual([u["tractor"] for u in self.watch.undockings], ["tractor_1"])


if __name__ == "__main__":
    unittest.main()
