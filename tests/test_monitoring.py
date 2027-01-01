"""Explainable monitoring (Phase 4B): a wait is not a stall, a reading that is
missing is not zero, and what is "unusual" says what it was compared with.

Everything happens on the invented farm of ``tests/support/history.py``: the
faults are injected into made-up readings here, and nowhere else.
"""
import json
import unittest
import uuid
from collections import deque

from harvest_integrations import intent
from harvest_integrations.analytics import baselines, rules, summary
from harvest_integrations.fiware import entities as mapper
from tests.support.history import START_MS, FakeFarm
from tests.test_analytics_rules import RulesCase

PLAN = {str(hour): share for hour, share in {
    8: 0.16, 9: 0.36, 10: 0.6, 11: 0.84, 12: 1.0, 13: 1.0, 14: 0.88, 15: 0.64, 16: 0.4}.items()}


def evidence(alert):
    return json.loads(alert["evidence"])


# --------------------------------------------------------------------------- #
#  What a tractor is meant to be doing
# --------------------------------------------------------------------------- #
class TestIntent(unittest.TestCase):
    """harvest_integrations/intent.py: one place for every engine."""

    def test_the_scheduler_and_the_policy_decide_not_the_engine(self):
        far = {"moving": False, "distance_to_task_m": 40.0, "at_task": False, "task_id": "T1"}
        cases = (
            ("on its way to a task", dict(report=far, task="T1"), ("travel", "none")),
            ("at its work", dict(report={**far, "at_task": True}, task="T1"), ("work", "none")),
            ("nothing to do", dict(report={"moving": False}), ("idle", "none")),
            ("queued, at its waiting place", dict(
                report={"moving": False, "distance_to_task_m": 1.0}, plan={"state": "queued"}),
             ("wait", "charger_queue")),
            ("queued, still on its way there", dict(
                report={"moving": True, "distance_to_task_m": 30.0}, plan={"state": "queued"}),
             ("travel", "none")),
            ("queued, far from its place and not moving", dict(
                report={"moving": False, "distance_to_task_m": 30.0}, plan={"state": "queued"}),
             ("travel", "none")),
            ("returning to its charger", dict(
                report={"moving": True, "distance_to_task_m": 25.0}, plan={"state": "returning"}),
             ("travel", "none")),
            # The policy has just given a queued tractor its charger; the engine
            # still reports the distance to the waiting place it stands at.
            ("given a charger, still at its waiting place", dict(
                report={"moving": False, "distance_to_task_m": 0.3, "pose": [20.0, 10.0]},
                plan={"state": "returning", "asked": False, "target": [35.0, 10.0]}),
             ("travel", "none")),
            ("queued, at the place the policy named", dict(
                report={"moving": False, "distance_to_task_m": 15.0, "pose": [20.5, 10.0]},
                plan={"state": "queued", "target": [20.0, 10.0]}),
             ("wait", "charger_queue")),
            ("queued, still at the charger it has to leave", dict(
                report={"moving": False, "distance_to_task_m": 0.3, "pose": [35.0, 10.0]},
                plan={"state": "queued", "target": [20.0, 10.0]}),
             ("travel", "none")),
            ("no engine: asked for charge at its charger", dict(
                plan={"state": "returning", "asked": True}), ("charge", "charger_power")),
            ("no engine: on its way to the charger", dict(
                plan={"state": "returning", "asked": False}), ("travel", "none")),
            ("at its charger, asked, not served yet", dict(
                report={"moving": False, "docked": True, "distance_to_task_m": 0.4},
                plan={"state": "returning", "asked": True, "left_min": 3.5}),
             ("charge", "charger_power")),
            ("charging", dict(report={"moving": False}, charging=True), ("charge", "charging")),
            ("making room at a charger", dict(
                report={"moving": True, "distance_to_task_m": 8.0}, plan={"state": "leaving"}),
             ("travel", "none")),
            ("battery empty", dict(report=far, task="T1", exhausted=True),
             ("stopped", "battery_empty")),
            ("stranded, says the policy", dict(report=far, plan={"state": "stranded"}),
             ("stopped", "battery_empty")),
            ("a task comes before the policy's errand", dict(
                report=far, task="T1", plan={"state": "returning"}), ("travel", "none")),
            ("no engine: the scheduler's phase", dict(task="T1", working=True),
             ("work", "none")),
            ("no engine: in transit", dict(task="T1"), ("travel", "none")))
        for name, given, expected in cases:
            with self.subTest(name):
                got = intent.derive(**given)
                self.assertEqual((got["intent"], got["wait_reason"]), expected)
                self.assertIn(got["intent"], intent.INTENTS)
                self.assertIn(got["wait_reason"], intent.WAIT_REASONS)

    def test_the_end_of_a_wait_is_given_only_where_harvest_set_one(self):
        served = intent.derive(report={"moving": False, "docked": True},
                               plan={"state": "returning", "asked": True, "left_min": 3.5})
        self.assertEqual(served["wait_left_min"], 3.5)
        for given in (dict(report={"moving": False, "distance_to_task_m": 1.0},
                           plan={"state": "queued"}),
                      dict(report={"moving": False}, charging=True),
                      dict(report={"moving": False, "docked": True},
                           plan={"state": "returning", "asked": True})):
            self.assertNotIn("wait_left_min", intent.derive(**given))

    def test_the_motion_summary_carries_it_only_when_it_is_said(self):
        row = {"distance_m": 5.0, "moving_s": 2.0, "x": 1.0, "y": 2.0, "ts": START_MS / 1000.0}
        plain, = mapper.motion_entities({"engine": "mujoco", "tractors": {"tractor_1": row}}, None)
        self.assertFalse({"intent", "waitReason", "waitUntilMin"} & set(plain))
        waits, = mapper.motion_entities({"engine": "mujoco", "tractors": {"tractor_1": {
            **row, "intent": "wait", "wait_reason": "charger_queue"}}}, None)
        self.assertEqual((waits["intent"]["value"], waits["waitReason"]["value"]),
                         ("wait", "charger_queue"))
        self.assertNotIn("waitUntilMin", waits)              # nobody knows when a charger is free
        due, = mapper.motion_entities({"engine": "mujoco", "tractors": {"tractor_1": {
            **row, "intent": "charge", "wait_reason": "charger_power",
            "wait_until_min": 503.456}}}, None)
        self.assertEqual((due["waitUntilMin"]["value"], due["waitUntilMin"]["unitCode"]),
                         (503.46, "MIN"))


# --------------------------------------------------------------------------- #
#  A wait is not a stall
# --------------------------------------------------------------------------- #
class TestStallOrWait(RulesCase):
    def stand(self, tractor="tractor_2", task="T5", **said):
        """Assigned, away from the task, and not moving -- what a stall looks like."""
        self.farm.drive(tractor, task, speed=0.0)
        if task is None:
            self.farm.tractors[tractor]["task"] = None
            self.farm.motion[tractor].update(task_id=None, activity="idle")
        self.farm.motion[tractor].update(**said)

    def test_one_stall_alert_between_45_and_49_seconds(self):
        self.play(2)
        self.farm.drive("tractor_2", "T5")
        self.farm.motion["tractor_2"]["intent"] = "travel"
        self.play(5)
        stopped = self.farm.ms
        self.farm.motion["tractor_2"]["speed_mps"] = 0.0
        opened = None
        for _ in range(120):                            # four minutes
            self.play(1)
            found = self.alerts("tractor.stalled")
            if found and opened is None:
                opened = self.farm.ms - int(self.farm.period_s * 1000)
        alert, = self.alerts("tractor.stalled")         # one, however long it lasts
        self.assertEqual((alert["state"], alert["occurrences"], alert["rule_version"]),
                         ("open", 1, 2))
        self.assertGreaterEqual(opened - stopped, 45_000)
        self.assertLessEqual(opened - stopped, 49_000)
        self.assertLessEqual(abs(alert["first_ms"] - stopped), 2000)
        context = evidence(alert)["context"]
        self.assertEqual((context["intent"], context["intent_reported"]), ("travel", True))

    def test_standing_still_on_purpose_is_never_a_stall(self):
        waits = (
            ("waits for a charger", dict(intent="wait", wait_reason="charger_queue")),
            ("charges", dict(intent="charge", wait_reason="charging")),
            ("at its charger, not served yet", dict(intent="charge", wait_reason="charger_power",
                                                    wait_until_min=500.0)),
            ("battery empty", dict(intent="stopped", wait_reason="battery_empty")),
            ("at work", dict(intent="work", wait_reason="none")),
            ("nothing to do", dict(intent="idle", wait_reason="none")))
        for name, said in waits:
            with self.subTest(name):
                self.farm = FakeFarm()
                self.engine = self._engine()
                # The engine's own words say "travelling" to a task 50 m away.
                self.stand(**said)
                self.play(150)                          # five minutes
                self.assertEqual(self.alerts("tractor.stalled"), [])
                self.assertEqual(self.history.rows("motion.wait_reason", "tractor_2")[-1][2],
                                 self.history.store.label_id(said["wait_reason"]))

    def test_a_wait_that_ends_starts_the_clock_anew(self):
        self.stand(intent="wait", wait_reason="charger_queue")
        self.play(60)                                   # two minutes in the queue
        self.assertEqual(self.alerts("tractor.stalled"), [])
        told = self.farm.ms
        self.farm.motion["tractor_2"].update(intent="travel", wait_reason="none")
        self.play(22)                                   # 44 s: not yet
        self.assertEqual(self.alerts("tractor.stalled"), [])
        self.play(3)
        alert, = self.alerts("tractor.stalled")
        self.assertLessEqual(abs(alert["first_ms"] - told), 2000)

    def test_stuck_on_the_way_to_a_charger_is_a_stall_too(self):
        """Without a task: the charging policy sent it."""
        self.stand(task=None, intent="travel", distance_to_task_m=40.0)
        self.play(30)
        alert, = self.alerts("tractor.stalled")
        self.assertRegex(alert["title"], r"^Tractor 2 has made no progress for \d+ seconds on its "
                                         r"way to a charger or waiting place$")
        self.assertIn("No task: sent by the charging policy, 40 m from the target.",
                      alert["detail"])
        # Arrived: within the arrival radius nothing is expected of it any more.
        self.farm.motion["tractor_2"].update(intent="wait", wait_reason="charger_queue",
                                             distance_to_task_m=1.0)
        self.play(10)
        self.assertEqual([a["state"] for a in self.alerts("tractor.stalled")], ["resolved"])

    def test_an_intent_that_is_no_longer_said_proves_nothing(self):
        self.stand(intent="wait", wait_reason="charger_queue")
        self.play(10)
        for key in ("intent", "wait_reason"):
            del self.farm.motion["tractor_2"][key]
        self.play(60)                                   # nobody says whether it still waits
        self.assertEqual(self.alerts("tractor.stalled"), [])

    def test_a_source_that_never_says_it_is_judged_as_before(self):
        self.stand()
        self.play(30)
        alert, = self.alerts("tractor.stalled")
        self.assertRegex(alert["title"], r"while assigned to travel$")
        self.assertEqual(evidence(alert)["context"]["intent_reported"], False)


# --------------------------------------------------------------------------- #
#  Charging: what is not reported is not zero
# --------------------------------------------------------------------------- #
class TestChargingReadings(RulesCase):
    def test_a_source_without_the_supply_s_readings_is_told_with_care(self):
        self.farm.unmet_kw = self.farm.unmet_charging_kw = None
        self.farm.plug_in("tractor_1", "charger_1", 0.0)
        self.play(20)
        alert, = self.alerts("charging.no_delivery")
        self.assertEqual((alert["severity"], alert["rule_version"]), ("warning", 2))
        self.assertIn("Whether the supply holds charging back is not reported by this source.",
                      alert["detail"])
        self.assertNotIn("the supply is not limited", alert["detail"])
        context = evidence(alert)["context"]
        self.assertEqual(context["supply_not_reported"],
                         ["grid.unmet_charging_kw", "grid.unmet_kw"])
        self.assertIsNone(context["supply_held_back_kw"])
        self.assertIsNone(context["unserved_kw"])

    def test_with_them_it_is_the_critical_alert_it_was(self):
        self.farm.plug_in("tractor_1", "charger_1", 0.0)
        self.play(20)
        alert, = self.alerts("charging.no_delivery")
        self.assertEqual(alert["severity"], "critical")
        self.assertIn("and the supply is not limited.", alert["detail"])
        self.assertEqual(evidence(alert)["context"]["supply_not_reported"], [])

    def test_readings_of_the_supply_that_went_missing_prove_nothing(self):
        self.play(3)
        self.farm.unmet_kw = self.farm.unmet_charging_kw = None
        self.play(6)                                    # they are old by now
        self.farm.plug_in("tractor_1", "charger_1", 0.0)
        self.play(40)
        self.assertEqual(self.alerts("charging.no_delivery"), [])
        # They come back and say that nothing is held back: now it is a fault.
        self.farm.unmet_kw = self.farm.unmet_charging_kw = 0.0
        self.play(10)
        alert, = self.alerts("charging.no_delivery")
        self.assertEqual(alert["severity"], "critical")

    def test_a_supply_that_holds_charging_back_is_a_note_that_explains_itself(self):
        self.farm.plug_in("tractor_1", "charger_1", 2.0)
        self.farm.plug_in("tractor_2", "charger_2", 0.0)
        self.farm.unmet_charging_kw, self.farm.draw_kw = 8.0, 10.5
        self.play(20)
        self.assertEqual(self.alerts("charging.no_delivery"), [])
        alert, = self.alerts("charging.supply_limited")
        self.assertEqual((alert["asset_id"], alert["severity"], alert["category"]),
                         ("grid", "info", "operational"))
        self.assertEqual(alert["title"], "8 kW of charging is held back by the supply")
        self.assertIn("The grid connection carries 10.5 of the 10.5 kW it may.", alert["detail"])
        self.assertIn("Charger 1 (Tractor 1, 2 kW of 6)", alert["detail"])
        why = {row["charger"]: row["why"] for row in evidence(alert)["context"]["chargers"]}
        self.assertEqual(why, {"charger_1": "reduced_by_supply",
                               "charger_2": "held_back_by_supply"})
        self.assertEqual(rules.destination(alert["rule"], alert["category"]), rules.ANALYTICS)
        self.farm.unmet_charging_kw = 0.0
        self.farm.chargers["charger_2"]["kw"] = 6.0
        self.play(10)
        self.assertEqual([a["state"] for a in self.alerts("charging.supply_limited")],
                         ["resolved"])

    def test_without_the_supply_s_word_nothing_is_said_about_it(self):
        self.farm.unmet_kw = self.farm.unmet_charging_kw = None
        self.farm.plug_in("tractor_1", "charger_1", 2.0)
        self.play(30)
        self.assertEqual(self.alerts("charging.supply_limited"), [])

    def test_every_charger_s_power_has_one_word_of_explanation(self):
        farm = self.farm
        farm.plug_in("tractor_1", "charger_1", 6.0)
        self.play(3)
        view = self.engine.views[farm.run_id]
        self.assertEqual([r["why"] for r in rules.charging_explained(view, 0.05)], ["delivering"])
        for change, expected in (
                (lambda: farm.chargers["charger_1"].update(kw=0.0), "no_delivery"),
                (lambda: farm.tractors["tractor_1"].update(soc=99.8), "battery_full"),
                (lambda: setattr(farm, "unmet_charging_kw", None), "battery_full"),
                (lambda: farm.tractors["tractor_1"].update(soc=50.0), "unknown"),
                (lambda: farm.chargers["charger_1"].update(kw=-3.0), "feeding_the_farm")):
            change()
            self.play(5)
            self.assertEqual([r["why"] for r in rules.charging_explained(view, 0.05)], [expected])


# --------------------------------------------------------------------------- #
#  PV against the plan, and the power balance
# --------------------------------------------------------------------------- #
class TestPv(RulesCase):
    def day(self, farm_min=600.0, **config):
        self.farm = FakeFarm(farm_min=farm_min, pv_peak_kw=5.0, pv_profile=PLAN, **config)
        self.engine = self._engine()

    def test_far_below_the_plan_for_ten_farm_minutes(self):
        self.day()                                      # 10:00: the plan expects 3 kW
        self.farm.pv_kw = 0.4
        self.play(4)                                    # 8 farm minutes: not yet
        self.assertEqual(self.alerts("pv.below_expected"), [])
        self.play(3)
        alert, = self.alerts("pv.below_expected")
        self.assertEqual(alert["title"], "PV gives 0.4 kW where the plan expects 3 kW")
        self.assertIn("13 % of the plan", alert["detail"])
        self.assertIn("The plan does not know the weather.", alert["detail"])
        context = evidence(alert)["context"]
        self.assertEqual((context["expected_kw"], context["share_pct"]), (3.0, 13.3))
        self.farm.pv_kw = 2.8
        self.play(5)
        self.assertEqual([a["state"] for a in self.alerts("pv.below_expected")], ["resolved"])

    def test_a_dull_day_above_a_fifth_of_the_plan_is_no_alert(self):
        self.day()
        self.farm.pv_kw = 0.7                           # 23 %
        self.play(30)
        self.assertEqual(self.alerts("pv.below_expected"), [])

    def test_where_little_is_expected_nothing_is_compared(self):
        self.day(farm_min=480.0)                        # 08:00: 0.8 kW expected
        self.farm.pv_kw = 0.0
        self.play(25)
        self.assertEqual(self.alerts("pv.below_expected"), [])

    def test_a_run_that_does_not_record_its_plan_is_not_judged(self):
        self.farm = FakeFarm(farm_min=600.0, pv_peak_kw=5.0)
        self.engine = self._engine()
        self.farm.pv_kw = 0.0
        self.play(30)
        self.assertEqual(self.alerts("pv.below_expected"), [])


class TestPowerBalance(RulesCase):
    def day(self, **config):
        self.farm = FakeFarm(loads={"house": 4.0}, **config)
        self.engine = self._engine()

    def test_flows_that_add_up_raise_nothing(self):
        self.day()
        self.play(5)
        self.farm.plug_in("tractor_1", "charger_1", 6.0)
        self.farm.draw_kw, self.farm.pv_kw = 8.0, 2.0   # 8 + 2 = 4 + 6
        self.play(30)
        self.assertEqual(self.alerts("power.balance"), [])

    def test_a_difference_that_stays_is_found_and_shown_with_every_flow(self):
        self.day()
        self.farm.draw_kw = 6.0                         # the house takes 4
        self.play(2)
        self.assertEqual(self.alerts("power.balance"), [])      # 4 farm minutes: not yet
        self.play(3)
        alert, = self.alerts("power.balance")
        self.assertEqual((alert["title"], alert["category"], alert["asset_id"]),
                         ("2.00 kW come in that nobody takes", "quality", "grid"))
        self.assertEqual(alert["detail"], "Grid 6 kW + PV 0 kW = 6.00 kW in; loads and chargers "
                                          "take 4.00 kW.")
        self.assertEqual(rules.destination(alert["rule"], alert["category"]), rules.DATA_QUALITY)
        context = evidence(alert)["context"]
        self.assertEqual((context["loads_kw"], context["pv_curtailed_kw"], context["storage_kw"]),
                         ({"house": 4.0}, None, None))
        self.farm.draw_kw = 4.0
        self.play(4)
        self.assertEqual([a["state"] for a in self.alerts("power.balance")], ["resolved"])

    def test_rounding_and_a_small_share_of_a_large_flow_are_no_difference(self):
        self.day()
        self.farm.draw_kw = 4.4                         # 0.4 kW: register rounding
        self.play(20)
        self.farm.draw_kw, self.farm.load_kw = 30.0, 28.8       # 1.2 kW of 30: four per cent
        self.play(20)
        self.assertEqual(self.alerts("power.balance"), [])

    def test_a_flow_the_farm_has_and_does_not_report_leaves_the_sum_unknown(self):
        self.day(storage_kwh=20.0)                      # a stationary battery that says nothing
        self.farm.draw_kw = 9.0
        self.play(20)
        self.assertEqual(self.alerts("power.balance"), [])

    def test_a_reading_that_is_missing_is_not_taken_for_zero(self):
        self.day()
        self.play(3)
        self.farm.silent["house"] = self.farm.ms        # the load stops reporting
        self.farm.draw_kw = 0.0                         # ... and the meter shows nothing
        self.play(30)
        self.assertEqual(self.alerts("power.balance"), [])

    def test_only_a_farm_whose_every_load_is_known_is_judged(self):
        for name, farm in (("loads not recorded", FakeFarm()),
                           ("a real farm", FakeFarm(loads={"house": 4.0}))):
            with self.subTest(name):
                if name == "a real farm":
                    farm.source_kind = "devices"
                self.farm, self.engine = farm, self._engine()
                self.farm.draw_kw = 9.0
                self.play(20)
                self.assertEqual(self.alerts("power.balance"), [])


# --------------------------------------------------------------------------- #
#  Telemetry: delayed, missing, unavailable, frozen, recovered
# --------------------------------------------------------------------------- #
class TestTelemetryClasses(RulesCase):
    def late(self, cycles, by):
        """Every reading arrives ``by`` cycles after it was made."""
        waiting = deque()
        for _ in range(cycles):
            waiting.append(self.farm.entities())
            if len(waiting) > by:
                self.engine.observe(self.history.take(waiting.popleft(), self.farm.ms))
            self.second()
            self.farm.tick()

    def test_a_device_harvest_cannot_reach_is_unavailable(self):
        self.play(5)
        self.farm.silent["charger_1"] = self.farm.ms
        self.play(12)
        alert, = self.alerts("telemetry.stale")
        context = evidence(alert)["context"]
        self.assertEqual((context["class"], context["unreachable"]),
                         ("unavailable", ["charger_1"]))
        self.assertIn("HARVEST reports that it cannot reach it.", alert["detail"])
        # Recovered: the alert ends, and says when.
        del self.farm.silent["charger_1"]
        self.play(6)
        alert, = self.alerts("telemetry.stale")
        self.assertEqual((alert["state"], alert["resolution"]), ("resolved", "cleared"))
        self.assertIsNotNone(alert["resolved_ms"])

    def test_silence_that_nobody_explains_is_missing(self):
        self.play(5)
        self.farm.silent["engine"] = self.farm.ms       # the motion reports stop
        self.play(12)
        found = self.alerts("telemetry.stale")
        self.assertTrue(found)
        for alert in found:
            context = evidence(alert)["context"]
            self.assertEqual((context["class"], context["unreachable"]), ("missing", []))
            self.assertNotIn("cannot reach", alert["detail"])

    def test_readings_that_all_arrive_late_are_one_note_per_source(self):
        self.play(10)                                   # what is usual on this day
        self.late(30, by=6)                             # 12 s late from now on
        found = self.alerts("telemetry.delayed")
        self.assertEqual(sorted(a["asset_id"] for a in found), ["devices", "engine"])
        for alert in found:
            self.assertEqual((alert["severity"], alert["category"], alert["state"]),
                             ("info", "quality", "open"))
            self.assertEqual(evidence(alert)["context"]["class"], "delayed")
            self.assertEqual(evidence(alert)["observed"]["value"], 12.0)
        self.assertEqual(self.alerts("telemetry.stale"), [])    # they do arrive
        self.assertEqual(rules.destination("telemetry.delayed", "quality"), rules.DATA_QUALITY)

    def test_a_little_late_is_usual(self):
        self.play(10)
        self.late(40, by=2)                             # 4 s
        self.assertEqual(self.alerts("telemetry.delayed"), [])

    def test_two_clocks_that_disagree_are_not_lateness(self):
        """The producer's clock is 40 s behind: every reading looks old, always."""
        for _ in range(40):
            self.engine.observe(self.history.take(self.farm.entities(), self.farm.ms + 40_000))
            self.farm.ms += 40_000
            self.second()
            self.farm.ms -= 40_000
            self.farm.tick()
        self.assertEqual(self.alerts("telemetry.delayed"), [])


# --------------------------------------------------------------------------- #
#  What is unusual: baselines of earlier farm days (experimental)
# --------------------------------------------------------------------------- #
class StatisticsCase(RulesCase):
    """Earlier farm days are played into the same history, closed and
    summarised, as the collector does it."""

    def setUp(self):
        super().setUp()
        self.days = 0

    def earlier(self, script, **config):
        """One completed farm day.  ``script(farm, play)`` says what happened."""
        self.days += 1
        farm = FakeFarm(start_ms=START_MS - self.days * 86_400_000, run_id=str(uuid.uuid4()),
                        **config)

        def play(cycles):
            for _ in range(cycles):
                self.history.take(farm.entities(), farm.ms + 50)
                farm.tick()

        script(farm, play)
        self.history.take([farm.close(), *farm.entities()], farm.ms + 50)
        return self.summarise(farm.run_id)

    def summarise(self, run_id, covered=None):
        store = self.history.store
        run = store.run(run_id)
        self.assertEqual(run["state"], "closed")
        body = summary.summarise(store.db, run)
        if covered is not None:
            body["coverage"]["pct"] = covered
        with store.transaction():
            store.db.execute(
                "INSERT OR REPLACE INTO summaries (run_pk, version, computed_ms, body) "
                "VALUES (?, ?, ?, ?)", (run["run_pk"], summary.SUMMARY_VERSION, 0,
                                        json.dumps(body)))
        return run

    def today(self, **config):
        self.farm = FakeFarm(**config)
        self.engine = self._engine()


def charging_day(kw, charges=4):
    def script(farm, play):
        play(2)
        for _ in range(charges):
            farm.plug_in("tractor_1", "charger_1", kw)
            play(8)                                     # 16 farm minutes
            farm.unplug("tractor_1")
            play(2)
    return script


def driving_day(speed=3.0, trips=4):
    def script(farm, play):
        play(2)
        for number in range(trips):
            farm.drive("tractor_1", f"T{number}", speed)
            play(12)                                    # 24 farm minutes, 72 m at 3 m/s
            farm.work("tractor_1", f"T{number}")
            play(3)
            farm.tractors["tractor_1"]["task"] = None
            farm.motion["tractor_1"].update(activity="idle", task_id=None, at_task=False)
            play(2)
    return script


class TestBaselines(StatisticsCase):
    def baseline(self, kind="charger_power", key="charger_1|full"):
        self.today()
        return self.engine.baselines.of(kind, self.history.store.run(self._today()), key)

    def _today(self):
        self.history.take(self.farm.entities(), self.farm.ms)
        return self.farm.run_id

    def test_twenty_episodes_of_five_days_are_a_baseline(self):
        for day in range(5):
            self.earlier(charging_day(6.0 + 0.1 * day))
        usual = self.baseline()
        self.assertTrue(usual.usable)
        self.assertEqual((usual.episodes, usual.runs, usual.excluded), (20, 5, {}))
        self.assertAlmostEqual(usual.median, 6.2, places=6)
        self.assertAlmostEqual(usual.mad, 0.1, places=6)
        # 1.4826 x MAD is less than 5 % of the median here: the tolerance counts.
        self.assertAlmostEqual(usual.spread, 0.31, places=6)
        told = usual.describe(4)
        self.assertEqual((told["episodes"], told["farm_days"], told["experimental"]),
                         (20, 5, True))
        self.assertEqual(told["expected_range"], [4.96, 7.44])
        self.assertLess(told["period"]["from_ms"], told["period"]["to_ms"])
        self.assertIn("median absolute deviation", told["method"])

    def test_with_less_there_is_none_and_the_reason_counts_what_is_missing(self):
        for _ in range(4):
            self.earlier(charging_day(6.0, charges=6))
        usual = self.baseline()
        self.assertFalse(usual.usable)
        self.assertEqual((usual.episodes, usual.runs), (24, 4))
        self.assertEqual(usual.reason, "A baseline needs 20 comparable episodes from 5 completed "
                                       "farm days; there are 24 from 4.")
        self.assertIsNone(usual.deviation(1.0))
        self.earlier(charging_day(6.0, charges=3))
        self.assertFalse(self.baseline(key="charger_2|full").usable)    # another charger
        self.assertFalse(self.baseline(key="charger_1|half").usable)    # another level

    def test_figures_that_were_all_equal_keep_an_engineering_tolerance(self):
        for _ in range(5):
            self.earlier(charging_day(6.0))
        usual = self.baseline()
        self.assertEqual(usual.mad, 0.0)
        self.assertAlmostEqual(usual.spread, 0.3, places=9)      # 5 % of 6 kW
        self.assertAlmostEqual(usual.deviation(5.7), -1.0, places=6)

    def test_days_that_are_no_example_are_left_out_and_counted(self):
        for _ in range(5):
            self.earlier(charging_day(6.0))
        store = self.history.store
        # Observed for four fifths of its time.
        patchy = self.earlier(charging_day(2.0))
        self.summarise(patchy["run_id"], covered=80.0)
        # Never summarised: nobody knows how much of it was observed.
        unknown = self.earlier(charging_day(2.0))
        # A day whose readings are in doubt, and one with a dead charger.
        doubtful, faulty = self.earlier(charging_day(2.0)), self.earlier(charging_day(2.0))
        with store.transaction():
            store.db.execute("DELETE FROM summaries WHERE run_pk = ?", (unknown["run_pk"],))
            for run, rule, category in ((doubtful, "telemetry.stale", "quality"),
                                        (faulty, "charging.no_delivery", "operational")):
                store.db.execute(
                    "INSERT INTO alerts (alert_id, run_id, rule, rule_version, category, "
                    "severity, method, asset_id, state, first_ms, last_ms, title, updated_ms) "
                    "VALUES (?, ?, ?, 1, ?, 'warning', 'rule', 'x', 'resolved', 0, 0, 't', 0)",
                    (str(uuid.uuid4()), run["run_id"], rule, category))
        # Another farm, another engine and another clock speed do not compare.
        self.earlier(charging_day(2.0), farm_minutes_per_s=2.0)
        usual = self.baseline()
        self.assertTrue(usual.usable)
        self.assertEqual((usual.median, usual.episodes, usual.runs), (6.0, 20, 5))
        self.assertEqual(usual.excluded, {
            "coverage_below_90_pct": 1, "coverage_unknown": 1, "doubtful_readings": 1,
            "fault_of_this_kind": 1, "other_clock_speed": 1})

    def test_a_charge_the_supply_held_back_is_no_example(self):
        def script(farm, play):
            charging_day(6.0)(farm, play)
            farm.unmet_charging_kw = 3.0
            farm.plug_in("tractor_1", "charger_1", 2.0)
            play(8)
            farm.unplug("tractor_1")
            farm.unmet_charging_kw = 0.0
            play(2)
        for _ in range(5):
            self.earlier(script)
        usual = self.baseline()
        self.assertEqual((usual.episodes, usual.median), (20, 6.0))

    def test_the_parts_of_a_day(self):
        power = [(i * 2000, float(i * 2), kw) for i, kw in enumerate(
            [0, 0, 3, 6, 6, 6, 6, 4, 0, 0, 6, 6, 0])]
        found = baselines.charges(power, 2000.0)
        self.assertEqual([(a, b, minutes, round(mean, 6)) for a, b, minutes, mean in found],
                         [(4000, 14000, 10.0, 6.0)])     # the ramps are left out; 2 readings are none
        median, mad, spread = baselines.robust([1.0, 1.0, 1.0, 1.0, 50.0],
                                               baselines.KINDS["travel_pace"])
        self.assertEqual((median, mad, spread), (1.0, 0.0, 0.1))


class TestStatisticalRules(StatisticsCase):
    def test_a_charge_well_below_the_usual_is_a_note_that_shows_its_baseline(self):
        for day in range(5):
            self.earlier(charging_day(6.0 + 0.05 * day))
        self.today()
        self.play(2)
        self.farm.plug_in("tractor_1", "charger_1", 3.0)
        self.play(4)                                    # 8 farm minutes: too early
        self.assertEqual(self.alerts("stat.charger_power"), [])
        self.play(8)
        alert, = self.alerts("stat.charger_power")
        self.assertEqual((alert["method"], alert["severity"], alert["asset_id"]),
                         ("statistical", "info", "charger_1"))
        self.assertEqual(alert["title"], "Charger 1 delivers 3.0 kW where 6.1 kW is usual")
        self.assertIn("Compared with 20 charges of 5 earlier farm days", alert["detail"])
        self.assertIn("Statistical and experimental", alert["detail"])
        told = evidence(alert)
        self.assertEqual(told["observed"]["value"], 3.0)
        context = told["context"]
        self.assertEqual((context["baseline"]["episodes"], context["baseline"]["farm_days"]),
                         (20, 5))
        self.assertEqual(context["baseline"]["expected_range"][0], told["threshold"]["value"])
        self.assertLess(context["deviation_spreads"], -4)
        self.assertLess(context["deviation_pct"], -45)
        self.assertTrue(context["experimental"])
        self.assertEqual(self.alerts("charging.no_delivery"), [])
        # The charge ends: so does the note.
        self.farm.unplug("tractor_1")
        self.play(6)
        self.assertEqual([a["state"] for a in self.alerts("stat.charger_power")], ["resolved"])

    def test_a_usual_charge_and_one_the_supply_explains_raise_nothing(self):
        for _ in range(5):
            self.earlier(charging_day(6.0))
        for name, kw, held in (("as usual", 5.8, 0.0), ("held back by the supply", 2.0, 4.0),
                               ("the supply says nothing", 2.0, None)):
            with self.subTest(name):
                self.today()
                self.farm.unmet_charging_kw = held
                self.farm.plug_in("tractor_1", "charger_1", kw)
                self.play(20)
                self.assertEqual(self.alerts("stat.charger_power"), [])

    def test_without_a_baseline_nothing_is_called_unusual(self):
        for _ in range(4):
            self.earlier(charging_day(6.0, charges=6))
        self.today()
        self.farm.plug_in("tractor_1", "charger_1", 1.0)
        self.play(20)
        self.assertEqual(self.alerts("stat.charger_power"), [])

    def test_a_trip_that_took_much_longer_per_metre(self):
        for _ in range(5):
            self.earlier(driving_day())
        self.today()
        usual = self.engine.baselines.of("travel_pace", self.history.store.run(
            self.history.take(self.farm.entities(), self.farm.ms) and self.farm.run_id), "fleet")
        self.assertEqual((usual.usable, usual.episodes, usual.runs), (True, 20, 5))
        self.assertAlmostEqual(usual.median, 100.0 * 24 / 72, places=6)
        self.play(2)
        self.farm.drive("tractor_1", "T9", 1.0)
        self.play(36)                                   # 72 farm minutes for 72 m
        self.assertEqual(self.alerts("stat.travel_pace"), [])    # judged on arrival
        self.farm.work("tractor_1", "T9")
        self.play(3)
        alert, = self.alerts("stat.travel_pace")
        self.assertEqual((alert["method"], alert["severity"], alert["state"]),
                         ("statistical", "info", "open"))
        self.assertEqual(alert["title"], "Tractor 1 took 72 farm minutes for 72 m to T9")
        self.assertIn("Compared with 20 trips of 5 earlier farm days", alert["detail"])
        context = evidence(alert)["context"]
        self.assertEqual((context["baseline"]["unit"], context["metres"]),
                         ("farm min per 100 m", 72.0))
        self.assertGreater(context["deviation_spreads"], 4)
        # The note stays for half an hour of farm time, and then it is over.
        self.play(20)
        self.assertEqual([a["state"] for a in self.alerts("stat.travel_pace")], ["resolved"])

    def test_a_trip_like_the_others_is_no_note(self):
        for _ in range(5):
            self.earlier(driving_day())
        self.today()
        self.farm.drive("tractor_1", "T9", 2.8)
        self.play(12)
        self.farm.work("tractor_1", "T9")
        self.play(10)
        self.assertEqual(self.alerts("stat.travel_pace"), [])

    def test_readings_that_take_longer_than_on_earlier_days(self):
        for _ in range(5):
            self.earlier(lambda farm, play: play(40))   # 50 ms on every earlier day
        self.today()
        waiting = deque()
        for _ in range(40):                             # every reading one cycle (2 s) late
            waiting.append(self.farm.entities())
            if len(waiting) > 1:
                self.engine.observe(self.history.take(waiting.popleft(), self.farm.ms))
            self.second()
            self.farm.tick()
        # Five devices a day make 25 device-days; the engine reports two tractors,
        # which makes ten: for those there is no baseline, and so no verdict.
        alert, = self.alerts("stat.reading_delay")
        self.assertEqual(alert["asset_id"], "devices")
        short = self.engine.baselines.of("reading_delay", self.engine.views[self.farm.run_id].run,
                                         "engine")
        self.assertEqual((short.usable, short.episodes, short.runs), (False, 10, 5))
        self.assertEqual((alert["method"], alert["category"], alert["severity"]),
                         ("statistical", "quality", "info"))
        self.assertEqual(alert["title"], "Readings of the devices take 2.0 s where 0.1 s is "
                                         "usual")
        context = evidence(alert)["context"]
        self.assertEqual((context["class"], context["baseline"]["unit"]), ("delayed", "ms"))
        self.assertGreaterEqual(context["baseline"]["episodes"], 20)

    def test_statistical_rules_are_marked_and_say_what_they_need(self):
        marked = [rule for rule in rules.RULES if rule.method == "statistical"]
        self.assertEqual(sorted(rule.id for rule in marked),
                         ["stat.charger_power", "stat.reading_delay", "stat.travel_pace"])
        for rule in marked:
            with self.subTest(rule.id):
                told = rule.describe()
                self.assertTrue(told["experimental"])
                self.assertEqual(told["severity"], "info")
                self.assertIn("Experimental", told["meaning"])
                self.assertIn("at least 20", told["meaning"])
                self.assertIn(rule.kind, baselines.KINDS)
        self.assertFalse(any(rule.experimental for rule in rules.RULES
                             if rule.method != "statistical"))


if __name__ == "__main__":
    unittest.main()
