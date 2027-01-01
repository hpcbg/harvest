"""The calibration of the consumption model (harvest_integrations/energy_calibration.py).

What has to hold:

* as shipped nothing is calibrated, and no number of a simulated day differs
  from what it was before there was such a block;
* a block that is switched on reaches every place that turns the three
  parameters into energy -- the tasks and the tractor model of a simulated day,
  the batteries of the simulated devices, the way back to a charger -- and no
  place keeps the nominal value beside it;
* a block that cannot be read as a whole counts for nothing, and says so;
* wherever a result is shown, a calibration that has a say is named.
"""
from __future__ import annotations

import contextlib
import copy
import io
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import yaml

import main
from harvest_integrations import charging, diagnostics, runs
from harvest_integrations.energy_calibration import (
    LIMITS, NONE, OFF, ON, REFUSED, Calibration, effective_model)
from harvest_integrations.farm import profiles
from harvest_integrations.simulators.battery import EnergyModel
from tests.support.virtual_farm import VirtualFarm

REPO = Path(__file__).resolve().parents[1]
#: config.yaml alone: a computer's own config.local.yaml has no say in a test.
BASE = yaml.safe_load((REPO / "config.yaml").read_text(encoding="utf-8"))
FITTED = {"enabled": True, "pto_load_factor": 0.66, "driving_kwh_per_km": 1.2,
          "idle_kwh_per_h": 0.4, "source": "mission 63, test", "validation": "within_mission",
          "fitted_on": ["AB12"]}


def config(block=None, base=BASE):
    """``base`` with this calibration; ``None`` takes the block out altogether."""
    cfg = copy.deepcopy(base)
    model = cfg["tractors"]["model"]
    model.pop("calibration", None)
    if block is not None:
        model["calibration"] = copy.deepcopy(block)
    return cfg


def built(cfg):
    scenario = main.ScenarioDef(name="test", charging_strategy="smart", tractor_pv_enabled=True,
                                load_shedding=True, use_marl=False)
    with contextlib.redirect_stdout(io.StringIO()):
        return main.build_simulation_config(cfg, scenario)


class TestReading(unittest.TestCase):
    def test_no_block_is_no_calibration(self):
        c = Calibration.from_model({"driving_kwh_per_km": 0.5})
        self.assertEqual((c.state, c.applied, c.changes), (NONE, False, False))
        self.assertEqual((c.pto_kw(10.0), c.driving(0.5), c.idle(0.3)), (10.0, 0.5, 0.3))
        self.assertEqual(Calibration.from_config(None).state, NONE)
        self.assertEqual(Calibration.from_config({"tractors": "nonsense"}).state, NONE)

    def test_a_block_that_is_switched_off_changes_nothing(self):
        c = Calibration.from_model({"calibration": {**FITTED, "enabled": False}})
        self.assertEqual((c.state, c.applied, c.changes), (OFF, False, False))
        self.assertEqual((c.pto_kw(10.0), c.driving(0.5), c.idle(0.3)), (10.0, 0.5, 0.3))
        self.assertIn("switched off", c.label())

    def test_switched_on_it_replaces_what_it_names(self):
        c = Calibration.from_model({"calibration": FITTED})
        self.assertEqual((c.state, c.applied, c.changes, c.problems), (ON, True, True, ()))
        self.assertAlmostEqual(c.pto_kw(10.0), 6.6)
        self.assertEqual((c.driving(0.5), c.idle(0.3)), (1.2, 0.4))
        only_pto = Calibration.from_model({"calibration": {"enabled": True, "pto_load_factor": 0.7}})
        self.assertEqual((only_pto.driving(0.5), only_pto.idle(0.3)), (0.5, 0.3))
        self.assertAlmostEqual(only_pto.pto_kw(7.5), 5.25)

    def test_switched_on_and_empty_changes_nothing(self):
        c = Calibration.from_model({"calibration": {"enabled": True}})
        self.assertEqual((c.state, c.applied, c.changes), (ON, True, False))
        self.assertIn("changes nothing", c.label())

    def test_one_bad_value_refuses_the_whole_block(self):
        """Half a calibration would be a third model that nobody asked for."""
        for name, bad in (("pto_load_factor", 7.0), ("pto_load_factor", 0.0),
                          ("driving_kwh_per_km", -0.1), ("idle_kwh_per_h", 99),
                          ("pto_load_factor", "a lot"), ("idle_kwh_per_h", True),
                          ("driving_kwh_per_km", float("nan"))):
            with self.subTest(name=name, bad=bad):
                c = Calibration.from_model({"calibration": {**FITTED, name: bad}})
                self.assertEqual((c.state, c.applied, c.changes), (REFUSED, False, False))
                self.assertEqual((c.pto_kw(10.0), c.driving(0.5), c.idle(0.3)), (10.0, 0.5, 0.3))
                self.assertTrue(any(p.startswith(name) for p in c.problems), c.problems)
                self.assertIn("NOT applied", c.label())

    def test_a_key_it_does_not_know_refuses_the_block(self):
        """A slip of the pen must not pass for a calibration that counts."""
        c = Calibration.from_model({"calibration": {"enabled": True, "pto_factor": 0.7}})
        self.assertEqual(c.state, REFUSED)
        self.assertIn("pto_factor: not a setting of a calibration", c.problems)
        self.assertEqual(Calibration.from_model({"calibration": [0.7]}).state, REFUSED)

    def test_enabled_is_true_or_false(self):
        c = Calibration.from_model({"calibration": {"enabled": "perhaps", "pto_load_factor": 0.7}})
        self.assertEqual(c.state, REFUSED)
        self.assertEqual(c.pto_kw(10.0), 10.0)

    def test_the_limits_are_inclusive(self):
        for name, (low, high) in LIMITS.items():
            for edge in (low, high):
                c = Calibration.from_model({"calibration": {"enabled": True, name: edge}})
                self.assertEqual(c.state, ON, (name, edge))

    def test_validation_is_one_of_three_words(self):
        for word in ("none", "within_mission", "independent", "Independent "):
            c = Calibration.from_model({"calibration": {"enabled": True, "validation": word}})
            self.assertEqual((c.state, c.validation), (ON, word.strip().lower()))
        c = Calibration.from_model({"calibration": {"enabled": True, "validation": "proven"}})
        self.assertEqual((c.state, c.validation), (REFUSED, "none"))

    def test_what_it_was_fitted_to(self):
        c = Calibration.from_model({"calibration": {**FITTED, "fitted_on": "AB12"}})
        self.assertEqual(c.fitted_on, ("ab12",))
        self.assertTrue(c.fitted_to("Ab12 "))
        self.assertFalse(c.fitted_to("ffff"))
        self.assertFalse(c.fitted_to(None))
        self.assertEqual(Calibration.from_model(
            {"calibration": {**FITTED, "fitted_on": [12]}}).state, REFUSED)

    def test_a_faulty_block_that_is_switched_off_stays_off_and_keeps_its_problems(self):
        c = Calibration.from_model({"calibration": {"enabled": False, "pto_load_factor": 9}})
        self.assertEqual(c.state, OFF)
        self.assertTrue(c.problems)

    def test_the_label_names_the_numbers_the_source_and_the_stated_validation(self):
        label = Calibration.from_model({"calibration": FITTED}).label()
        for part in ("CALIBRATED", "0.66", "1.2 kWh per km", "0.4 kWh per hour",
                     "mission 63, test", "held-out parts of the mission it was fitted to"):
            self.assertIn(part, label)
        bare = Calibration.from_model({"calibration": {"enabled": True, "pto_load_factor": 0.7}})
        self.assertIn("no source stated", bare.label())
        self.assertIn("not validated", bare.label())

    def test_the_document_shows_nominal_values_when_it_does_not_count(self):
        document = Calibration.from_model({"calibration": {**FITTED, "pto_load_factor": 9}}).document()
        self.assertEqual((document["state"], document["applied"], document["pto_load_factor"],
                          document["driving_kwh_per_km"]), (REFUSED, False, 1.0, None))
        self.assertTrue(document["problems"])

    def test_the_effective_model(self):
        model = {"pto_power_kw": 10.0, "driving_kwh_per_km": 0.5, "idle_kwh_per_h": 0.3,
                 "calibration": FITTED}
        out = effective_model(model)
        self.assertEqual((out["driving_kwh_per_km"], out["idle_kwh_per_h"], out["pto_load_factor"]),
                         (1.2, 0.4, 0.66))
        self.assertEqual(out["nominal"], {"driving_kwh_per_km": 0.5, "idle_kwh_per_h": 0.3})
        self.assertEqual(out["pto_power_kw"], 10.0)            # the rating itself is not touched
        plain = effective_model({"driving_kwh_per_km": 0.5, "idle_kwh_per_h": 0.3})
        self.assertEqual((plain["driving_kwh_per_km"], plain["pto_load_factor"]), (0.5, 1.0))


class TestAsShipped(unittest.TestCase):
    """A fitted number is never written into a file of the repository."""

    def test_config_yaml_ships_switched_off_and_neutral(self):
        self.assertEqual(BASE["tractors"]["model"]["calibration"], {
            "enabled": False, "pto_load_factor": 1.0, "driving_kwh_per_km": None,
            "idle_kwh_per_h": None, "source": "", "fitted_on": [], "validation": "none"})
        c = Calibration.from_config(BASE)
        self.assertEqual((c.state, c.problems), (OFF, ()))

    def test_no_profile_example_or_fixture_switches_one_on(self):
        files = [*(REPO / "harvest_integrations" / "farm" / "profiles").glob("*.yaml"),
                 *(REPO / "examples").glob("*.yaml"), *(REPO / "tests" / "fixtures").glob("*.yaml")]
        self.assertTrue(files)
        for path in files:
            overlay = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
            merged = profiles.merge(BASE, overlay)
            self.assertFalse(Calibration.from_config(merged).applied, path.name)
        for entry in profiles.listing():
            applied = profiles.apply(BASE, entry["id"])
            self.assertFalse(Calibration.from_config(applied).applied, entry["id"])


class TestTheSimulatedDay(unittest.TestCase):
    """main.build_simulation_config: Operations and Live Farm take their tasks
    and their tractor model from it."""

    @classmethod
    def setUpClass(cls):
        cls.nominal = built(config(None))

    def test_as_shipped_no_number_changes(self):
        shipped = built(config(BASE["tractors"]["model"]["calibration"]))
        self.assertEqual(shipped.tractors_model, self.nominal.tractors_model)
        self.assertEqual([(t.task_id, t.pto_power_kw) for t in shipped.tasks],
                         [(t.task_id, t.pto_power_kw) for t in self.nominal.tasks])
        self.assertIsNone(self.nominal.energy_calibration)
        self.assertEqual(shipped.energy_calibration["state"], OFF)
        self.assertEqual(self.nominal.tractors_model.pto_load_factor, 1.0)

    def test_switched_on_it_is_in_the_model_and_in_every_task(self):
        fitted = built(config(FITTED))
        model, nominal = fitted.tractors_model, self.nominal.tractors_model
        self.assertEqual((model.driving_kwh_per_km, model.idle_kwh_per_h, model.pto_load_factor),
                         (1.2, 0.4, 0.66))
        self.assertEqual(model.battery_capacity_kwh, nominal.battery_capacity_kwh)
        before = {t.task_id: t.pto_power_kw for t in self.nominal.tasks}
        self.assertTrue(any(t.uses_pto and t.pto_power_kw > 0 for t in fitted.tasks))
        for task in fitted.tasks:
            self.assertAlmostEqual(task.pto_power_kw, before[task.task_id] * 0.66, places=9)
        self.assertTrue(fitted.energy_calibration["changes"])

    def test_the_static_tasks_of_a_profile_are_calibrated_too(self):
        pilot = profiles.apply(BASE, "pilot6_grid")
        nominal, fitted = built(config(None, pilot)), built(config(FITTED, pilot))
        mowing = {t.task_id: t.pto_power_kw for t in nominal.tasks}["task_001"]
        self.assertEqual(mowing, 10.0)
        self.assertAlmostEqual({t.task_id: t.pto_power_kw for t in fitted.tasks}["task_001"], 6.6)

    def test_a_refused_block_counts_for_nothing(self):
        refused = built(config({**FITTED, "pto_load_factor": 9}))
        self.assertEqual(refused.tractors_model, self.nominal.tractors_model)
        self.assertEqual([t.pto_power_kw for t in refused.tasks],
                         [t.pto_power_kw for t in self.nominal.tasks])
        self.assertEqual(refused.energy_calibration["state"], REFUSED)

    def test_a_refusal_and_a_calibration_are_said_when_the_day_is_built(self):
        scenario = main.ScenarioDef(name="test", charging_strategy="smart",
                                    tractor_pv_enabled=True, load_shedding=True, use_marl=False)
        for block, word in ((FITTED, "CALIBRATED"), ({**FITTED, "pto_load_factor": 9}, "NOT applied"),
                            ({**FITTED, "enabled": False}, None), (None, None)):
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                main.build_simulation_config(config(block), scenario)
            if word is None:
                self.assertNotIn("consumption model", out.getvalue())
            else:
                self.assertIn(word, out.getvalue())

    def _run(self, block):
        cfg = config(block)
        cfg["dynamic_events_enabled"] = True
        with contextlib.redirect_stdout(io.StringIO()):
            return main.run_simulation(cfg, selected_scenarios=["smart"])

    def test_a_task_injected_during_the_day_is_calibrated_too(self):
        def injected(result):
            rows = [r for r in result["scenarios"][0]["tasks"] if str(r["task_id"]).startswith("dyn_")]
            self.assertEqual(len(rows), 1)
            return rows[0]["pto_power_kw"]
        self.assertEqual(injected(self._run(None)), 7.5)
        self.assertAlmostEqual(injected(self._run(FITTED)), 7.5 * 0.66)

    def test_results_name_a_calibration_only_when_it_has_a_say(self):
        self.assertNotIn("energy_calibration", self._run(None)["meta"])
        self.assertNotIn("energy_calibration", self._run({**FITTED, "enabled": False})["meta"])
        self.assertEqual(self._run(None)["meta"], self._run({**FITTED, "enabled": False})["meta"])
        named = self._run(FITTED)["meta"]["energy_calibration"]
        self.assertEqual((named["state"], named["pto_load_factor"], named["validation"]),
                         (ON, 0.66, "within_mission"))
        refused = self._run({**FITTED, "pto_load_factor": 9})["meta"]["energy_calibration"]
        self.assertEqual((refused["state"], refused["applied"]), (REFUSED, False))

    def test_a_calibrated_day_uses_less_pto_energy_and_the_nominal_day_is_unchanged(self):
        def pto_energy(result):
            return result["scenarios"][0]["summary"]

        nominal, again = self._run(None), self._run({**FITTED, "enabled": False})
        self.assertEqual(pto_energy(nominal), pto_energy(again))
        self.assertNotEqual(pto_energy(nominal), pto_energy(self._run(FITTED)))


class TestTheSimulatedDevices(unittest.TestCase):
    def test_the_battery_model_follows_the_calibration(self):
        self.assertEqual(EnergyModel.from_config(config(None)), EnergyModel(0.5, 0.3, 0.95))
        self.assertEqual(EnergyModel.from_config(BASE), EnergyModel(0.5, 0.3, 0.95))
        self.assertEqual(EnergyModel.from_config(config(FITTED)), EnergyModel(1.2, 0.4, 0.95))
        self.assertEqual(EnergyModel.from_config(config({**FITTED, "pto_load_factor": 9})),
                         EnergyModel(0.5, 0.3, 0.95))
        only_pto = {"enabled": True, "pto_load_factor": 0.66}
        self.assertEqual(EnergyModel.from_config(config(only_pto)), EnergyModel(0.5, 0.3, 0.95))

    def test_the_way_back_to_a_charger_is_paid_at_the_calibrated_rate(self):
        pilot = profiles.apply(BASE, "pilot6_grid")
        self.assertEqual(charging.ChargePolicy.from_config(config(None, pilot)).driving_kwh_per_km, 0.5)
        self.assertEqual(charging.ChargePolicy.from_config(config(FITTED, pilot)).driving_kwh_per_km, 1.2)


class TestWhatIsRecorded(unittest.TestCase):
    def test_a_run_names_a_calibration_only_when_it_has_a_say(self):
        plain = runs.run_config(config(None))
        self.assertNotIn("energy_calibration", plain)
        self.assertEqual(runs.run_config(BASE), plain)
        self.assertEqual(runs.config_hash(runs.run_config(BASE)), runs.config_hash(plain))
        named = runs.run_config(config(FITTED))
        self.assertEqual(named["energy_calibration"], {
            "state": ON, "pto_load_factor": 0.66, "driving_kwh_per_km": 1.2, "idle_kwh_per_h": 0.4,
            "source": "mission 63, test", "validation": "within_mission", "fitted_on": ["ab12"],
            "problems": []})
        self.assertNotEqual(runs.config_hash(named), runs.config_hash(plain))
        refused = runs.run_config(config({**FITTED, "pto_load_factor": 9}))
        self.assertEqual(refused["energy_calibration"]["state"], REFUSED)

    def test_diagnostics_names_it_with_the_batteries(self):
        document = Calibration.from_model({"calibration": FITTED}).document()
        tasks = SimpleNamespace(energy_calibration=lambda: document)

        def snapshot(driving, idle):
            return SimpleNamespace(tractors=[SimpleNamespace(energy_use={"parameters": {
                "driving_kwh_per_km": driving, "idle_kwh_per_h": idle}})])
        extra = {"facts": ["before"]}
        diagnostics._name_calibration(tasks, snapshot(1.2, 0.4), extra)
        self.assertEqual(extra["facts"][0], "before")
        self.assertIn("CALIBRATED consumption model", extra["facts"][1])
        self.assertEqual(len(extra["facts"]), 2)
        self.assertTrue(extra["energy_calibration"]["devices_follow"])

    def test_diagnostics_says_when_the_devices_do_not_follow_it(self):
        """A device simulator from before the calibration goes on with the
        nominal values: two halves of one model that disagree."""
        document = Calibration.from_model({"calibration": FITTED}).document()
        tasks = SimpleNamespace(energy_calibration=lambda: document)
        stale = SimpleNamespace(tractors=[SimpleNamespace(energy_use={"parameters": {
            "driving_kwh_per_km": 0.5, "idle_kwh_per_h": 0.3}})])
        extra = {"facts": []}
        diagnostics._name_calibration(tasks, stale, extra)
        self.assertIn("THE DEVICES DO NOT FOLLOW THE CALIBRATION", extra["facts"][-1])
        self.assertIn("driving_kwh_per_km 0.5 instead of 1.2", extra["facts"][-1])
        self.assertFalse(extra["energy_calibration"]["devices_follow"])

    def test_diagnostics_says_nothing_for_the_nominal_model(self):
        for tasks in (None, SimpleNamespace(), SimpleNamespace(energy_calibration=lambda: None)):
            extra = {"facts": ["before"]}
            diagnostics._name_calibration(tasks, SimpleNamespace(tractors=[]), extra)
            self.assertEqual(extra, {"facts": ["before"]})


class TestAFarmDay(unittest.TestCase):
    """The same morning of the pilot farm, nominal and calibrated: the tractors
    do the same, and each kind of consumption changes by its own number."""

    @classmethod
    def setUpClass(cls):
        cls.use, cls.docs, cls.tasks = {}, {}, {}
        for name, block in (("nominal", None), ("fitted", FITTED)):
            folder = tempfile.TemporaryDirectory()
            cls.addClassCleanup(folder.cleanup)

            def adjust(cfg, block=block):
                cfg["tractors"]["model"].pop("calibration", None)
                if block is not None:
                    cfg["tractors"]["model"]["calibration"] = dict(block)
            farm = VirtualFarm(folder.name, consumption=True, adjust=adjust)
            cls.addClassCleanup(farm.close)
            farm.start_day()
            farm.until_farm_min(11 * 60)
            cls.use[name] = {t.id: copy.copy(t.use) for t in farm.devices.tractors}
            cls.docs[name] = farm.service.document()
            cls.tasks[name] = {row["id"]: row["state"] for row in cls.docs[name]["tasks"]}
            cls.run_config = getattr(cls, "run_config", {})
            cls.run_config[name] = farm.recorder.current()["config"]

    def test_the_tractors_did_the_same(self):
        self.assertEqual(self.tasks["nominal"], self.tasks["fitted"])
        self.assertEqual(self.tasks["nominal"]["task_001"], "completed")
        for tractor, use in self.use["nominal"].items():
            self.assertAlmostEqual(use.distance_m, self.use["fitted"][tractor].distance_m, places=3)

    def test_pto_work_costs_the_factor(self):
        nominal = sum(u.pto_kwh for u in self.use["nominal"].values())
        fitted = sum(u.pto_kwh for u in self.use["fitted"].values())
        self.assertAlmostEqual(nominal, 10.0 * 12 / 60, delta=0.05)        # 12 minutes at 10 kW
        self.assertAlmostEqual(fitted / nominal, 0.66, places=3)

    def test_driving_and_standing_cost_the_calibrated_rates(self):
        for kind, ratio in (("driving_kwh", 1.2 / 0.5), ("standby_kwh", 0.4 / 0.3)):
            nominal = sum(getattr(u, kind) for u in self.use["nominal"].values())
            fitted = sum(getattr(u, kind) for u in self.use["fitted"].values())
            self.assertGreater(nominal, 0.0)
            self.assertAlmostEqual(fitted / nominal, ratio, places=3, msg=kind)

    def test_the_run_and_the_task_document_name_it(self):
        self.assertNotIn("energy_calibration", self.run_config["nominal"])
        self.assertIsNone(self.docs["nominal"]["energy_calibration"])
        recorded = self.run_config["fitted"]
        self.assertEqual(recorded["energy_calibration"]["pto_load_factor"], 0.66)
        self.assertEqual((recorded["energy_model"]["driving_kwh_per_km"],
                          recorded["energy_model"]["idle_kwh_per_h"]), (1.2, 0.4))
        self.assertAlmostEqual(recorded["energy_model"]["pto_kw"]["task_001"], 6.6)
        self.assertIn("CALIBRATED", self.docs["fitted"]["energy_calibration"]["label"])


if __name__ == "__main__":
    unittest.main()
