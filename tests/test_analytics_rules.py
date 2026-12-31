"""The alert rules and the engine that runs them, on an invented farm.

Faults are injected here, into made-up readings, and nowhere else.
"""
import json
import re
import tempfile
import unittest
from pathlib import Path

from harvest_control.interface import ChargerLevel
from harvest_integrations.analytics import rules
from harvest_integrations.analytics.rules import Engine, Finding, Limit, Rule
from tests.support.history import ENERGY_MODEL, FakeFarm, History


class RulesCase(unittest.TestCase):
    overrides = None

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.history = History(Path(folder.name) / "h.sqlite3")
        self.addCleanup(self.history.close)
        self.farm = FakeFarm()
        self.engine = self._engine()
        self.broker = {"reachable": True, "since_ms": self.farm.ms}
        self.extra = {}

    def _engine(self, **kwargs):
        return Engine(self.history.store, self.overrides, now=lambda: self.farm.ms / 1000.0,
                      **kwargs)

    def second(self):
        with self.history.store.transaction():
            self.engine.evaluate({"updated_ms": self.farm.ms, "broker": self.broker, **self.extra})

    def play(self, cycles, mirror=True):
        """``mirror=False``: time passes, but nothing reaches the broker."""
        for _ in range(cycles):
            if mirror:
                self.engine.observe(self.history.take(self.farm.entities(), self.farm.ms))
            self.second()
            self.farm.tick()

    def alerts(self, rule=None, state=None):
        return [dict(r) for r in self.history.store.db.execute(
            "SELECT * FROM alerts WHERE (? IS NULL OR rule = ?) AND (? IS NULL OR state = ?) "
            "ORDER BY first_ms", (rule, rule, state, state))]

    def rules_seen(self):
        return sorted({a["rule"] for a in self.alerts()})


class TestCharging(RulesCase):
    def test_a_normal_charge_raises_nothing(self):
        self.play(3)
        self.farm.plug_in("tractor_1", "charger_1", 6.0)
        self.play(60)
        self.farm.unplug("tractor_1")
        self.play(10)
        self.assertEqual(self.alerts(), [])

    def test_no_delivery_is_one_alert_with_its_evidence(self):
        self.play(3)
        self.farm.plug_in("tractor_1", "charger_1", 0.0)
        began = self.farm.ms
        self.play(20)
        alert, = self.alerts()
        self.assertEqual((alert["rule"], alert["asset_id"], alert["severity"], alert["state"]),
                         ("charging.no_delivery", "charger_1", "critical", "open"))
        self.assertEqual((alert["first_ms"], alert["run_id"]), (began, self.farm.run_id))
        self.assertEqual(json.loads(alert["related"]), ["charger_1", "tractor_1"])
        evidence = json.loads(alert["evidence"])
        self.assertEqual(evidence["observed"], {"metric": "charger.power_kw", "value": 0.0,
                                                "unit": "kW"})
        self.assertEqual(evidence["threshold"]["unit"], "kW")
        self.assertGreater(evidence["duration"]["value"], 30)
        # The charger works again: resolved once, at the moment it recovered.
        self.farm.chargers["charger_1"]["kw"] = 6.0
        recovered = self.farm.ms
        self.play(10)
        alert, = self.alerts()
        self.assertEqual((alert["state"], alert["resolution"], alert["resolved_ms"]),
                         ("resolved", "cleared", recovered))

    def test_a_short_delay_is_no_alert(self):
        self.play(3)
        self.farm.plug_in("tractor_1", "charger_1", 0.0)
        self.play(2)                                    # 4 farm minutes: it is just starting
        self.farm.chargers["charger_1"]["kw"] = 6.0
        self.play(20)
        self.assertEqual(self.alerts(), [])

    def test_readings_caught_up_device_by_device_are_not_mixed(self):
        """Seen on a real stack: a charge began while the broker was down.  The
        missed readings came one device after the other, and the tractor's new
        state stood beside its charger's old one: a false critical alert."""
        for first in ("ElectricTractor", "ChargingStation"):
            with self.subTest(first=first):
                self.farm = FakeFarm(period_s=1.0)          # as over DDS
                self.engine = self._engine()
                self.farm.plug_in("tractor_1", "charger_1", 0.0)
                self.farm.tractors["tractor_1"]["charging"] = False     # full, and still connected
                self.farm.motion["tractor_1"].update(activity="idle", physical_state="docked")
                self.play(5)
                self.farm.tractors["tractor_1"]["charging"] = True
                missed = []
                for power in (0.0, *[6.0] * 9):                 # the charger begins one cycle later
                    self.farm.chargers["charger_1"]["kw"] = power
                    missed.append(self.farm.entities())
                    self.farm.tick()
                for wanted in (True, False):
                    for entities in missed:
                        self.engine.observe(self.history.take(
                            [e for e in entities if (e["type"] == first) is wanted], self.farm.ms))
                        self.second()
                self.play(10)
                self.assertEqual(self.alerts(), [])

    def test_a_fault_that_began_during_an_outage_is_still_found(self):
        self.play(5)
        self.play(6, mirror=False)
        self.farm.plug_in("tractor_1", "charger_1", 0.0)
        self.play(6, mirror=False)
        self.play(10)
        self.assertEqual([a["rule"] for a in self.alerts("charging.no_delivery")],
                         ["charging.no_delivery"])

    def test_waiting_on_purpose_is_no_fault(self):
        for name, change in (
                ("switched off for the tariff",
                 lambda f: f.chargers["charger_1"].update(level=ChargerLevel.OFF)),
                ("battery full", lambda f: f.tractors["tractor_1"].update(soc=99.8)),
                ("supply limited", lambda f: setattr(f, "unmet_charging_kw", 6.0)),
                ("island without power", lambda f: setattr(f, "unmet_kw", 3.0))):
            with self.subTest(name):
                self.farm = FakeFarm()
                self.engine = self._engine()
                self.farm.plug_in("tractor_1", "charger_1", 0.0)
                change(self.farm)
                self.play(30)
                self.assertEqual(self.alerts("charging.no_delivery"), [])

    def test_a_dead_charger_is_not_healed_by_the_grid_cap(self):
        """Another tractor starts to charge and takes what is left of the supply."""
        self.farm.plug_in("tractor_1", "charger_1", 0.0)
        self.play(10)
        self.farm.plug_in("tractor_2", "charger_2", 5.0)
        self.farm.unmet_charging_kw = 1.6
        self.play(20)
        alert, = self.alerts("charging.no_delivery")
        self.assertEqual(alert["state"], "open")
        self.farm.chargers["charger_1"]["kw"] = 2.5
        self.play(5)
        alert, = self.alerts("charging.no_delivery")
        self.assertEqual((alert["state"], alert["occurrences"]), ("resolved", 1))

    def test_a_charger_that_keeps_a_tractor_which_left(self):
        """A note about the reading, and none while power flows or the tractor
        waits.  Up to Phase 4A the simulated chargers did this after every charge."""
        self.farm.plug_in("tractor_1", "charger_1", 6.0)
        self.play(10)
        self.farm.tractors["tractor_1"]["charging"] = False      # full: released by nobody
        self.farm.chargers["charger_1"]["kw"] = 0.0
        self.farm.motion["tractor_1"].update(activity="idle", physical_state="docked")
        self.play(20)
        self.assertEqual(self.alerts(), [], "it may still stand there")
        self.farm.drive("tractor_1", "T1")
        left = self.farm.ms
        self.play(10)
        alert, = self.alerts()
        self.assertEqual((alert["rule"], alert["severity"], alert["asset_id"], alert["first_ms"]),
                         ("charger.occupancy", "info", "charger_1", left))
        self.assertEqual(json.loads(alert["related"]), ["charger_1", "tractor_1"])
        self.farm.chargers["charger_1"]["by"] = None
        self.play(10)
        self.assertEqual(self.alerts()[0]["state"], "resolved")

    def test_a_flapping_fault_stays_one_alert(self):
        self.play(2)
        self.farm.plug_in("tractor_1", "charger_1", 0.0)
        for _ in range(4):
            self.farm.chargers["charger_1"]["kw"] = 0.0
            self.play(6)
            self.farm.chargers["charger_1"]["kw"] = 6.0
            self.play(5)
        alert, = self.alerts("charging.no_delivery")
        self.assertGreaterEqual(alert["occurrences"], 3)


class TestBattery(RulesCase):
    def test_a_fixed_level_is_a_data_problem_not_a_battery_fault(self):
        self.farm.tractors["tractor_1"]["fixed"] = True
        self.farm.plug_in("tractor_1", "charger_1", 6.0)
        self.play(40)
        alert, = self.alerts("battery.inconsistent")
        self.assertEqual(alert["severity"], "info")
        self.assertIn("did not react", alert["title"])

    def test_a_third_of_the_energy_arriving_is_a_finding(self):
        self.farm.tractors["tractor_1"]["fixed"] = True
        self.farm.plug_in("tractor_1", "charger_1", 6.0)
        for _ in range(40):
            self.farm.tractors["tractor_1"]["soc"] += 0.3 * 6.0 * 2 / 60 / 40 * 100
            self.play(1)
        alert, = self.alerts("battery.inconsistent")
        self.assertEqual(alert["severity"], "warning")
        evidence = json.loads(alert["evidence"])
        self.assertLess(evidence["observed"]["value"], evidence["threshold"]["value"])

    def test_a_battery_swap_is_not_an_inconsistency(self):
        self.farm.plug_in("tractor_1", "charger_1", 6.0)
        self.play(15)
        self.farm.tractors["tractor_1"]["soc"] = 95.0
        self.play(8)
        self.assertEqual(self.alerts("battery.inconsistent"), [])

    def test_a_constant_level_during_work_is_one_note_for_the_whole_run(self):
        self.farm.drive("tractor_1", "T1")
        self.farm.drive("tractor_2", "T2")
        self.play(60)
        alert, = self.alerts("battery.constant")
        self.assertEqual((alert["category"], alert["severity"]), ("quality", "info"))
        self.assertEqual(json.loads(alert["related"]), ["tractor_1", "tractor_2", "tractors"])
        # This farm recorded no model of consumption, like every run from before it:
        # the alert keeps the meaning it had then.
        self.assertEqual(alert["rule_version"], 1)
        self.assertIn("a device model without consumption",
                      rules.BY_ID["battery.constant"].explain(1)["meaning"])


class TestBatteryThatReacts(RulesCase):
    """Runs whose devices take driving and work off the battery, and say so."""

    def setUp(self):
        super().setUp()
        self.farm = FakeFarm(energy_model=ENERGY_MODEL)

    def stuck(self, tractor="tractor_1", soc=50.0):
        self.farm.tractors[tractor].update(fixed=True, soc=soc)

    def test_a_working_day_raises_nothing(self):
        self.farm.drive("tractor_1", "T1")
        self.play(40)
        self.farm.work("tractor_1", "T1")
        self.play(20)
        self.farm.plug_in("tractor_1", "charger_1", 6.0)
        self.play(60)
        self.farm.unplug("tractor_1")
        self.play(20)
        self.assertEqual(self.alerts(), [])
        self.assertLess(self.farm.tractors["tractor_2"]["soc"], 50.0)

    def test_a_level_that_a_drive_does_not_move_is_stuck(self):
        self.stuck()
        self.farm.drive("tractor_1", "T2")
        self.play(14)                                   # 78 m: not due yet
        self.assertEqual(self.alerts(), [])
        self.play(8)                                    # due, and five readings later
        alert, = self.alerts()
        self.assertEqual((alert["rule"], alert["asset_id"], alert["category"], alert["severity"],
                          alert["rule_version"], alert["state"]),
                         ("battery.constant", "tractor_1", "quality", "warning", 2, "open"))
        evidence = json.loads(alert["evidence"])
        self.assertLessEqual(evidence["threshold"]["value"], -0.1)
        self.assertEqual((evidence["observed"]["value"], evidence["context"]["pto_min"]), (0.0, 0))
        self.assertGreaterEqual(evidence["context"]["driven_m"], 80.0)
        self.assertGreaterEqual(evidence["context"]["readings"], 5)
        # The reading follows again: over.
        self.farm.tractors["tractor_1"]["fixed"] = False
        self.play(6)
        alert, = self.alerts()
        self.assertEqual((alert["state"], alert["resolution"]), ("resolved", "cleared"))

    def test_standing_still_with_a_task_is_no_evidence(self):
        """However long: 17 farm hours of standby would be 12 % of this battery."""
        self.stuck()
        self.farm.drive("tractor_1", "T2", speed=0.0)
        self.play(500)
        self.assertEqual(self.rules_seen(), ["tractor.stalled"])

    def test_only_work_with_the_pto_counts(self):
        self.stuck()
        self.farm.work("tractor_1", "T2")
        self.play(200)
        self.assertEqual(self.alerts(), [])
        self.farm.work("tractor_1", "T1")
        self.play(8)
        alert, = self.alerts()
        self.assertEqual(alert["rule"], "battery.constant")
        self.assertIn("with its PTO", alert["detail"])

    def test_use_that_a_charger_makes_up_for_is_no_evidence(self):
        self.farm.config["energy_model"] = {**ENERGY_MODEL, "pto_kw": {"T1": 5.7}}
        self.stuck()
        self.farm.plug_in("tractor_1", "charger_1", 6.0)        # 5.7 kW at the battery
        self.farm.work("tractor_1", "T1")
        self.play(200)
        self.assertEqual(self.alerts(), [])

    def test_a_level_that_a_charge_does_not_move_is_stuck_too(self):
        self.stuck()
        self.farm.plug_in("tractor_1", "charger_1", 6.0)
        self.play(40)
        alert, = self.alerts()                          # one reading, one finding
        self.assertEqual((alert["rule"], alert["category"]), ("battery.constant", "quality"))
        self.assertGreater(json.loads(alert["evidence"])["threshold"]["value"], 0.1)
        self.assertIn("received", alert["detail"])

    def test_at_its_limits_a_level_may_stand_still(self):
        for name, soc, act, expected in (
                ("empty, driving", 0.0, lambda f: f.drive("tractor_1", "T2"), 0),
                ("full, charging", 100.0, lambda f: f.plug_in("tractor_1", "charger_1", 6.0), 0),
                ("full, driving", 100.0, lambda f: f.drive("tractor_1", "T2"), 1)):
            with self.subTest(name):
                self.farm = FakeFarm(energy_model=ENERGY_MODEL)
                self.history.store.db.execute("DELETE FROM alerts")
                self.engine = self._engine()
                self.stuck(soc=soc)
                act(self.farm)
                self.play(60)
                self.assertEqual(len(self.alerts("battery.constant")), expected)

    def test_without_its_inputs_nothing_is_claimed(self):
        for name, silent in (("no motion", "engine"), ("no battery reading", "tractor_1")):
            with self.subTest(name):
                self.farm = FakeFarm(energy_model=ENERGY_MODEL)
                self.engine = self._engine()
                self.stuck()
                self.play(3)
                self.farm.silent[silent] = self.farm.ms
                self.farm.drive("tractor_1", "T2")
                self.play(60)
                self.assertEqual(self.alerts("battery.constant"), [])
                # Back again: what it did unobserved is not held against it.
                self.farm.silent.clear()
                self.farm.drive("tractor_1", "T2", speed=0.0)
                self.play(20)
                self.assertEqual(self.alerts("battery.constant"), [])

    def test_an_empty_battery_is_one_alert_until_it_can_drive_again(self):
        self.farm.tractors["tractor_1"].update(soc=2.4, task="T2")
        self.play(10)
        self.assertEqual(self.alerts(), [])
        self.farm.tractors["tractor_1"]["soc"] = 1.99
        self.play(5)
        alert, = self.alerts()
        self.assertEqual((alert["rule"], alert["asset_id"], alert["category"], alert["state"]),
                         ("battery.empty", "tractor_1", "operational", "open"))
        self.assertIn("Task T2 waits. Nobody has asked for a charge.", alert["detail"])
        self.farm.plug_in("tractor_1", "charger_1", 3.0)
        self.play(4)                                    # 2.7 %: a little, not enough yet
        alert, = self.alerts()
        self.assertEqual((alert["state"], alert["occurrences"]), ("open", 1))
        self.assertIn("It is being charged.", alert["detail"])
        self.play(5)
        self.assertEqual([a["state"] for a in self.alerts()], ["resolved"])

    def test_work_during_a_charge_is_no_inconsistency(self):
        """The charger gives 3 kW, the PTO takes 2.5 kW: an eighth remains."""
        self.farm.config["energy_model"] = {**ENERGY_MODEL, "pto_kw": {"T1": 2.5}}
        self.farm.plug_in("tractor_1", "charger_1", 3.0)
        self.farm.work("tractor_1", "T1")
        self.play(60)
        self.assertEqual(self.alerts(), [])

    def test_a_battery_that_takes_a_third_of_the_charge_still_is(self):
        self.stuck()
        self.farm.plug_in("tractor_1", "charger_1", 6.0)
        for _ in range(40):
            self.farm.tractors["tractor_1"]["soc"] += 0.3 * 6.0 * 2 / 60 / 40 * 100
            self.play(1)
        alert, = self.alerts()
        self.assertEqual((alert["rule"], alert["category"], alert["severity"]),
                         ("battery.inconsistent", "operational", "warning"))


class TestGrid(RulesCase):
    def test_import_above_the_cap(self):
        self.play(3)
        self.farm.draw_kw = 10.6                        # the meter's own rounding
        self.play(10)
        self.assertEqual(self.alerts(), [])
        self.farm.draw_kw = 13.0
        self.play(3)
        self.farm.draw_kw = 15.0
        self.play(3)
        self.farm.draw_kw = 10.6                        # not yet back at the cap
        self.play(5)
        alert, = self.alerts("grid.over_cap", "open")
        self.assertEqual(json.loads(alert["evidence"])["worst"]["observed"]["value"], 15.0)
        self.farm.draw_kw = 9.0
        self.play(5)
        self.assertEqual([a["state"] for a in self.alerts("grid.over_cap")], ["resolved"])

    def test_an_island_must_not_import_and_unserved_demand_is_not_a_fault(self):
        self.farm.off_grid, self.farm.cap_kw, self.farm.draw_kw = True, 0.0, 0.0
        self.farm.unmet_kw = 5.0
        self.play(20)
        self.assertEqual(self.alerts(), [])
        self.farm.draw_kw = 2.0
        self.play(5)
        self.assertEqual(self.rules_seen(), ["grid.offgrid_import"])


class TestStall(RulesCase):
    def test_no_progress_while_travelling(self):
        self.play(2)
        self.farm.drive("tractor_2", "T5")
        self.play(5)
        stopped = self.farm.ms
        self.farm.motion["tractor_2"]["speed_mps"] = 0.0
        self.play(20)                                   # 40 s: not yet
        self.assertEqual(self.alerts("tractor.stalled"), [])
        self.play(6)
        alert, = self.alerts("tractor.stalled")
        self.assertRegex(alert["title"],
                         r"^Tractor 2 has made no progress for \d+ seconds while assigned to travel$")
        self.assertIn("No obstruction was measured", alert["detail"])
        self.assertLessEqual(abs(alert["first_ms"] - stopped), 2000)
        # It drives on: over after it has kept moving for the recovery time.
        self.farm.motion["tractor_2"]["speed_mps"] = 3.0
        self.play(10)
        self.assertEqual([(a["state"], a["resolution"]) for a in self.alerts("tractor.stalled")],
                         [("resolved", "cleared")])

    def test_an_obstruction_is_named_only_when_measured(self):
        self.farm.drive("tractor_2", "T5", speed=0.0)
        self.farm.motion["tractor_2"].update(blocked=True, blocked_reason="obstacle_contact",
                                             contact_with="tractor_1")
        self.play(30)
        alert, = self.alerts("tractor.stalled")
        self.assertIn("In contact with Tractor 1.", alert["detail"])
        self.assertEqual(json.loads(alert["related"]), ["tractor_1", "tractor_2"])

    def test_work_waiting_charging_and_arriving_are_not_stalls(self):
        for name, change in (
                ("working", lambda f: f.work("tractor_1", "T1")),
                ("idle", lambda f: None),
                ("charging", lambda f: f.plug_in("tractor_1", "charger_1", 6.0)),
                ("arriving", lambda f: (f.drive("tractor_1", "T1", 0.0), f.motion[
                    "tractor_1"].update(distance_to_task_m=2.0)))):
            with self.subTest(name):
                self.farm = FakeFarm()
                self.engine = self._engine()
                change(self.farm)
                self.play(60)
                self.assertEqual(self.alerts("tractor.stalled"), [])

    def test_a_paused_day_and_an_old_pose_prove_nothing(self):
        self.farm.drive("tractor_1", "T1", speed=0.0)
        self.play(5)
        self.farm.state = "held"
        self.play(60)
        self.farm.state = "active"
        self.farm.silent["engine"] = self.farm.ms - 2000
        self.play(60)
        self.assertEqual(self.alerts("tractor.stalled"), [])


class TestOutages(RulesCase):
    """An outage is a data problem, once -- never a crowd of equipment alarms."""

    def _busy_farm(self):
        self.farm.plug_in("tractor_1", "charger_1", 6.0)
        self.farm.drive("tractor_2", "T5")
        self.play(12)
        self.assertEqual(self.alerts(), [])

    def test_all_devices_silent_is_one_alert(self):
        self._busy_farm()
        for name in ("grid", *self.farm.tractors, *self.farm.chargers, "house"):
            self.farm.silent[name] = self.farm.ms - 2000
        self.play(40)
        alert, = self.alerts()
        self.assertEqual((alert["rule"], alert["asset_id"], alert["category"]),
                         ("telemetry.stale", "devices", "quality"))
        self.assertEqual(len(json.loads(alert["evidence"])["context"]["silent"]), 5)
        self.farm.silent.clear()
        self.play(8)
        self.assertEqual([a["state"] for a in self.alerts()], ["resolved"])

    def test_devices_that_die_together_are_one_alert_whatever_order_they_were_read_in(self):
        """Their last readings lie a moment apart, so they pass the limit one
        after the other; looked at every 100 ms, somebody is always first."""
        self._busy_farm()
        for step, name in enumerate(("grid", *self.farm.tractors, *self.farm.chargers)):
            self.farm.silent[name] = self.farm.ms - 300 * step
        view = self.engine.views[self.farm.run_id]
        for (metric, asset), at in list(view.received.items()):
            if asset in self.farm.silent and not metric.startswith("motion."):
                view.received[(metric, asset)] = self.farm.silent[asset]
        for _ in range(250):
            for (metric, asset) in list(view.received):         # the engine goes on
                if metric.startswith("motion."):
                    view.received[(metric, asset)] = self.farm.ms
            view.received_any = self.farm.ms
            self.second()
            self.farm.ms += 100
        self.assertEqual([(a["rule"], a["asset_id"]) for a in self.alerts()],
                         [("telemetry.stale", "devices")])

    def test_devices_that_come_back_one_by_one_raise_nothing_more(self):
        """Seen on a real stack: the first to answer after a joint outage left the
        others silent for a second longer, and each of them got its own alert."""
        self.farm = FakeFarm(period_s=1.0)
        self._busy_farm()
        everybody = ("grid", *self.farm.tractors, *self.farm.chargers)
        for name in (*everybody, "house"):
            self.farm.silent[name] = self.farm.ms - 1000
        self.play(40)
        for name in ("grid", "house", "tractor_1", "charger_1", "tractor_2"):
            del self.farm.silent[name]
            self.play(1)
        self.assertEqual([a["asset_id"] for a in self.alerts()], ["devices"])
        # Who stays away is named after the usual time, from its own last reading.
        self.play(20)
        both, one = sorted(self.alerts(), key=lambda a: a["asset_id"], reverse=True)
        self.assertEqual((both["asset_id"], both["state"]), ("devices", "resolved"))
        self.assertEqual((one["asset_id"], one["state"], one["title"]),
                         ("charger_2", "open", "Charger 2 has stopped reporting"))
        self.assertLessEqual(abs(one["first_ms"] - both["first_ms"]), 1000)

    def test_one_silent_tractor_is_named(self):
        self._busy_farm()
        self.farm.silent["tractor_2"] = self.farm.ms - 2000
        self.play(20)
        alert, = self.alerts()
        self.assertEqual((alert["rule"], alert["asset_id"]), ("telemetry.stale", "tractor_2"))

    def test_a_battery_that_is_silent_while_the_tractor_drives(self):
        """Two sources speak about one tractor.  One of them going silent is one
        steady alert, not one that comes and goes with the other's reports."""
        self._busy_farm()
        for silent in (True, False):
            for _ in range(30):
                rows = [e for e in self.farm.entities() if not silent
                        or e["id"] != "urn:ngsi-ld:ElectricTractor:tractor_2"]
                self.engine.observe(self.history.take(rows, self.farm.ms))
                self.second()
                self.farm.tick()
            alert, = self.alerts("telemetry.stale")
            self.assertEqual(
                (alert["asset_id"], alert["title"], alert["state"], alert["occurrences"]),
                ("tractor_2", "Tractor 2 has stopped reporting", "open" if silent else "resolved", 1))

    def test_a_value_that_never_changes_is_not_silence(self):
        self.play(60)
        self.assertEqual(self.alerts(), [])

    def test_a_broker_outage_is_one_service_alert_and_clears(self):
        self._busy_farm()
        self.broker = {"reachable": False, "since_ms": self.farm.ms, "error": "refused"}
        self.play(60, mirror=False)
        alert, = self.alerts()
        self.assertEqual((alert["rule"], alert["category"], alert["asset_id"], alert["run_id"]),
                         ("fiware.degraded", "service", "fiware", self.farm.run_id))
        self.broker = {"reachable": True, "since_ms": self.farm.ms}
        self.play(10)
        self.assertEqual([(a["rule"], a["state"]) for a in self.alerts()],
                         [("fiware.degraded", "resolved")])

    def test_a_mirror_that_stopped_is_the_same_single_alert(self):
        self._busy_farm()
        self.play(60, mirror=False)
        alert, = self.alerts()
        self.assertEqual((alert["rule"], alert["title"]),
                         ("fiware.degraded", "No farm data reach the context broker"))

    def test_the_end_of_the_day_is_no_outage(self):
        self._busy_farm()
        self.engine.observe(self.history.take([self.farm.close()], self.farm.ms))
        self.play(60, mirror=False)
        self.assertEqual(self.alerts(), [])

    def test_a_clock_that_stands_still(self):
        self.play(5)
        self.farm.rate = 0.0
        self.play(30)
        alert, = self.alerts()
        self.assertEqual((alert["rule"], alert["asset_id"]), ("telemetry.frozen", "grid"))

    def test_lost_events_are_reported_after_a_grace_period(self):
        self.play(3)
        self.extra = {"events_lost": 2}
        self.play(10)
        self.assertEqual(self.alerts(), [])
        self.play(10)
        self.assertEqual([a["rule"] for a in self.alerts()], ["events.lost"])


class TestTasksAndConflicts(RulesCase):
    def test_missed_deadlines_are_one_alert_that_counts(self):
        self.play(2)
        for index in range(3):
            self.engine.observe(self.history.take(
                [self.farm.event("task.missed", f"T{index}", "tractor_1")], self.farm.ms))
            self.play(3)
        alert, = self.alerts("task.missed")
        self.assertEqual(alert["title"], "3 tasks missed the deadline")
        self.assertEqual(json.loads(alert["related"]), ["farm", "tractor_1"])

    def test_one_tractor_at_two_chargers(self):
        self.play(2)
        self.farm.plug_in("tractor_1", "charger_1", 6.0)
        self.farm.chargers["charger_2"].update(by="tractor_1", kw=6.0)
        self.play(2)
        self.assertEqual(self.alerts("assignment.conflict"), [])
        self.play(6)
        alert, = self.alerts("assignment.conflict")
        self.assertEqual(json.loads(alert["related"]), ["charger_1", "charger_2", "tractor_1"])

    def test_handing_a_task_over_is_no_conflict(self):
        for turn in range(20):
            self.farm.drive("tractor_1" if turn % 2 else "tractor_2", "T1")
            self.farm.drive("tractor_2" if turn % 2 else "tractor_1", "T2")
            self.play(1)
        self.assertEqual(self.alerts("assignment.conflict"), [])


class TestEngine(RulesCase):
    def _fault(self):
        self.play(3)
        self.farm.plug_in("tractor_1", "charger_1", 0.0)
        self.play(10)

    def test_an_open_alert_survives_a_restart_and_is_not_raised_twice(self):
        self._fault()
        before, = self.alerts()
        self.engine = self._engine()
        self.play(10)
        after, = self.alerts()
        self.assertEqual((after["alert_id"], after["first_ms"], after["state"]),
                         (before["alert_id"], before["first_ms"], "open"))
        self.farm.chargers["charger_1"]["kw"] = 6.0
        self.play(8)
        self.assertEqual([a["state"] for a in self.alerts()], ["resolved"])

    def test_the_same_data_give_the_same_id(self):
        run_id, first = self.farm.run_id, None
        for name in ("a", "b"):
            with self.subTest(name), tempfile.TemporaryDirectory() as folder:
                self.history = History(Path(folder) / "h.sqlite3")
                self.farm = FakeFarm(run_id=run_id)
                self.engine = self._engine()
                self._fault()
                found, = (a["alert_id"] for a in self.alerts())
                self.history.close()
                self.assertEqual(found, first or found)
                first = found

    def test_a_run_that_ends_takes_its_open_alerts_with_it(self):
        self._fault()
        self.engine.observe(self.history.take([self.farm.close()], self.farm.ms))
        self.second()
        alert, = self.alerts()
        self.assertEqual((alert["state"], alert["resolution"]), ("resolved", "run_ended"))

    def test_a_run_that_ended_while_the_collector_was_down(self):
        self._fault()
        self.history.take([self.farm.close()], self.farm.ms)
        self.engine = self._engine()
        self.second()
        self.assertEqual([a["resolution"] for a in self.alerts()], ["run_ended"])

    def test_a_gap_neither_opens_nor_resolves(self):
        self._fault()
        self.farm.silent["charger_1"] = self.farm.ms - 2000
        self.play(30)
        states = {a["rule"]: a["state"] for a in self.alerts()}
        self.assertEqual(states, {"charging.no_delivery": "open", "telemetry.stale": "open"})

    def test_a_broken_rule_harms_nobody(self):
        class Broken(Rule):
            id, limits = "test.broken", {}

            def judge(self, view, limit, status):
                raise RuntimeError("bug")
        self.engine = self._engine(rules=(Broken(), *rules.RULES))
        self._fault()
        self.assertEqual(self.rules_seen(), ["charging.no_delivery"])
        failure = self.engine.status()["failures"]["test.broken"]
        self.assertEqual((failure["error"], failure["title"]), ("RuntimeError: bug", Broken.title))

    def test_a_new_rule_needs_only_a_class(self):
        class Warm(Rule):
            id, title, category, method = "test.load", "Load is high", "quality", "statistical"
            limits = {"kw": Limit(3.0, "kW", 0, 100, "limit"),
                      **rules._timing(4, 2, 10, "farm min")}

            def judge(self, view, limit, status):
                value = view.value("load.power_kw", "house")
                return [Finding("house", None if value is None else value > limit["kw"],
                                "Load is high", score=value or 0.0)]
        self.engine = self._engine(rules=(Warm(),))
        self.play(8)
        alert, = self.alerts()
        self.assertEqual((alert["rule"], alert["method"], alert["asset_id"]),
                         ("test.load", "statistical", "house"))

    def test_every_rule_explains_itself(self):
        self.assertEqual(len(rules.BY_ID), len(rules.RULES))
        for rule in rules.RULES:
            with self.subTest(rule.id):
                text = rule.describe()
                self.assertTrue(text["title"] and text["meaning"] and text["causes"]
                                and text["checks"])
                self.assertIn(rule.severity, rules.SEVERITIES)
                self.assertIn(rule.category, ("operational", "quality", "service"))
                self.assertLessEqual({"hold", "clear", "rejoin"}, set(rule.limits))


class TestConfiguration(RulesCase):
    overrides = {"charging.no_delivery": {"hold": 1, "severity": "warning"},
                 "grid.over_cap": {"enabled": False},
                 "tractor.stalled": {"stalled_s": 1e9, "colour": "red"},
                 "no.such": {"enabled": True}}

    def test_overrides_apply_and_nonsense_is_named_and_ignored(self):
        settings = self.engine.settings
        self.assertEqual(settings["charging.no_delivery"].severity, "warning")
        self.assertEqual(settings["charging.no_delivery"].limits["hold"], 1.0)
        self.assertFalse(settings["grid.over_cap"].enabled)
        self.assertEqual(settings["tractor.stalled"].limits["stalled_s"], 45)
        self.assertEqual(len(self.engine.problems), 3)
        self.farm.draw_kw = 30.0
        self.farm.plug_in("tractor_1", "charger_1", 0.0)
        self.play(5)
        self.assertEqual([(a["rule"], a["severity"]) for a in self.alerts()],
                         [("charging.no_delivery", "warning")])

    def test_the_shipped_configuration_has_no_problems(self):
        from harvest_integrations.analytics import settings
        loaded = settings.load()
        self.assertEqual(loaded.problems, [])
        self.assertEqual(rules.configure(loaded.rules)[1], [])


class TestNothingCanAct(unittest.TestCase):
    def test_the_history_package_has_no_way_to_command_anything(self):
        folder = Path(rules.__file__).parent
        for path in sorted(folder.glob("*.py")):
            text = path.read_text(encoding="utf-8")
            for word in ("fleet/command", "FarmCommand", "harvest_control.interface", "submit(",
                         "api/simulator", "rclpy", "subprocess"):
                with self.subTest(file=path.name, word=word):
                    self.assertNotIn(word, text)



class TestDocumentation(unittest.TestCase):
    """docs/analytics.md names every rule with its severity and its limits."""

    def test_the_catalogue_in_the_manual_is_the_one_in_force(self):
        manual = (Path(__file__).resolve().parents[1] / "docs/analytics.md").read_text("utf-8")
        rows = {line.split("|")[1].strip(" `"): line.split("|") for line in manual.splitlines()
                if line.startswith("| `")}
        for rule in rules.RULES:
            with self.subTest(rule.id):
                row = rows[rule.id]
                self.assertEqual(row[2].strip(), rule.severity)
                named = dict(re.findall(r"`(\w+)` ([\d.]+)", row[4]))
                self.assertTrue(named or rule.id == "task.missed")
                for name, value in named.items():
                    self.assertEqual(float(value), rule.limits[name].default, name)
                own = set(rule.limits) - {"hold", "clear", "rejoin"}
                self.assertEqual(own - set(named), set(), "limits the manual does not name")
        listed = {name for name in rows if re.fullmatch(r"[a-z]+\.[a-z_]+", name)}
        self.assertEqual(listed, {rule.id for rule in rules.RULES})


if __name__ == "__main__":
    unittest.main()
