"""The arithmetic of Analytics against numbers worked out by hand."""
import math
import random
import tempfile
import unittest
from pathlib import Path

from harvest_integrations.analytics import kpis, summary
from harvest_integrations.analytics.kpis import Timeline
from tests.support.history import ENERGY_MODEL, START_MS, FakeFarm, History


def samples(values, *, step_ms=2000, farm_step=2.0, start_ms=0, farm=0.0):
    return [(start_ms + i * step_ms, farm + i * farm_step, float(v), 0)
            for i, v in enumerate(values)]


class TestIntegrals(unittest.TestCase):
    def test_6_kw_for_30_farm_minutes_is_3_kwh_at_any_speed(self):
        for step_ms, farm_step in ((2000, 2.0), (1000, 1.0), (2000, 0.0333333333), (500, 2.5)):
            with self.subTest(step_ms=step_ms, farm_step=farm_step):
                count = round(30.0 / farm_step)
                line = samples([6.0] * (count + 1), step_ms=step_ms, farm_step=farm_step)
                seen = kpis.integrate(line, Timeline())
                self.assertAlmostEqual(seen.value_hours, 3.0, places=6)
                self.assertAlmostEqual(seen.covered_min, 30.0, places=6)

    def test_a_ramp_is_exact(self):
        # 0 -> 12 kW over 60 farm minutes: 6 kWh.
        line = samples([12.0 * i / 30 for i in range(31)])
        self.assertAlmostEqual(kpis.integrate(line, Timeline()).value_hours, 6.0)

    def test_import_and_export_are_separate_and_exact_across_zero(self):
        # +6 -> -3 kW within 90 farm minutes: 6*60/2 up, 3*30/2 down (kW min).
        line = [(0, 0.0, 6.0, 0), (4000, 90.0, -3.0, 0)]
        self.assertAlmostEqual(
            kpis.integrate(line, Timeline(), kpis.mean_positive).value_hours, 180 / 60)
        self.assertAlmostEqual(
            kpis.integrate(line, Timeline(), kpis.mean_negative).value_hours, 45 / 60)
        self.assertAlmostEqual(kpis.integrate(line, Timeline()).value_hours, (180 - 45) / 60)

    def test_missing_samples_add_no_energy_and_no_coverage(self):
        line = samples([6.0] * 31)
        whole = kpis.integrate(line, Timeline(max_gap_ms=5000))
        one_lost = kpis.integrate(line[:10] + line[11:], Timeline(max_gap_ms=5000))
        self.assertAlmostEqual(one_lost.value_hours, whole.value_hours)     # 4 s: bridged
        hole = kpis.integrate(line[:10] + line[15:], Timeline(max_gap_ms=5000))
        self.assertAlmostEqual(hole.covered_min, 60.0 - 12.0)
        self.assertAlmostEqual(hole.value_hours, 6.0 * 48 / 60)

    def test_held_time_and_clock_jumps_do_not_count(self):
        line = samples([6.0] * 11)
        held = Timeline(held=[(7000, 9500)])
        self.assertAlmostEqual(kpis.integrate(line, held).covered_min, 20.0 - 4.0)
        # The device clock was restarted: 2 s later it is 9 hours further on.
        jumped = [(0, 480.0, 6.0, 0), (2000, 482.0, 6.0, 0), (4000, 1020.0, 6.0, 0),
                  (6000, 1022.0, 6.0, 0)]
        self.assertAlmostEqual(
            kpis.integrate(jumped, Timeline(rate=1.0)).covered_min, 4.0)
        back = [(0, 1438.0, 6.0, 0), (2000, 0.0, 6.0, 0), (4000, 2.0, 6.0, 0)]
        self.assertAlmostEqual(kpis.integrate(back, Timeline()).covered_min, 2.0)

    def test_random_gaps_never_overstate(self):
        rng = random.Random(7)
        line = samples([5.0] * 400)
        for _ in range(20):
            kept = [s for s in line if rng.random() > 0.3] or line[:1]
            seen = kpis.integrate(kept, Timeline())
            self.assertLessEqual(seen.value_hours, 5.0 * 798 / 60 + 1e-9)
            self.assertAlmostEqual(seen.value_hours, 5.0 * seen.covered_min / 60)


class TestCost(unittest.TestCase):
    def test_each_interval_pays_the_price_in_force(self):
        power = samples([6.0] * 31)                     # an hour at 6 kW
        price = samples([0.10] * 15 + [0.30] * 16)      # changes between 28 and 30 min
        cost, bought = kpis.energy_cost(power, price, Timeline())
        self.assertAlmostEqual(cost, 2.9 * 0.10 + 3.1 * 0.30)
        self.assertAlmostEqual(bought[0.10], 2.9)
        self.assertAlmostEqual(bought[0.30], 3.1)

    def test_export_costs_nothing(self):
        cost, bought = kpis.energy_cost(samples([-4.0] * 10), samples([0.2] * 10), Timeline())
        self.assertEqual((cost, bought), (0.0, {}))


class TestCounters(unittest.TestCase):
    def test_a_reset_starts_again_from_zero(self):
        total, resets = kpis.counter_delta(samples([5.0, 5.5, 6.0, 0.2, 0.9]))
        self.assertAlmostEqual(total, 1.0 + 0.2 + 0.7)
        self.assertEqual(resets, 1)

    def test_over_a_gap_only_a_counter_without_a_timeline_goes_on(self):
        line = samples([1.0, 2.0, 3.0]) + samples([9.0, 10.0], start_ms=60_000, farm=60.0)
        self.assertAlmostEqual(kpis.counter_delta(line)[0], 9.0)
        self.assertAlmostEqual(kpis.counter_delta(line, Timeline())[0], 3.0)


class TestStates(unittest.TestCase):
    def test_minutes_add_up_to_what_was_observed(self):
        line = samples([1, 1, 1, 2, 2, 1, 3])
        minutes = kpis.state_minutes(line, Timeline())
        self.assertAlmostEqual(sum(minutes.values()), 12.0)
        self.assertAlmostEqual(minutes[2.0], 4.0)       # 1 + 2 + 1: half way at both ends

    def test_a_span_breaks_where_nothing_was_seen(self):
        line = samples([1, 1, 2]) + samples([2, 2], start_ms=60_000, farm=60.0)
        spans = kpis.state_spans(line, 5000)
        self.assertEqual([(s["value"], s["start_ms"], s["end_ms"]) for s in spans],
                         [(1.0, 0, 4000), (2.0, 4000, 4000), (2.0, 60_000, 62_000)])


class TestDownsampling(unittest.TestCase):
    def test_every_peak_and_dip_survives(self):
        rng = random.Random(3)
        line = samples([5 + math.sin(i / 40) + rng.random() for i in range(8000)])
        for at, value in ((1234, 99.0), (4321, -50.0), (7999, 60.0)):
            line[at] = (*line[at][:2], value, 0)
        thin = kpis.downsample(line, 600)
        self.assertLessEqual(len(thin), 600)
        self.assertEqual(thin, sorted(thin))
        self.assertTrue(set(thin) <= set(line))         # observations, never averages
        self.assertEqual({max(line, key=lambda s: s[2]), min(line, key=lambda s: s[2])} - set(thin),
                         set())
        self.assertIn(line[0], thin)
        self.assertIn(line[-1], thin)

    def test_short_series_are_left_alone(self):
        line = samples(range(100))
        self.assertEqual(kpis.downsample(line, 100), line)


class TestRollups(unittest.TestCase):
    def test_buckets_add_up_to_the_whole(self):
        rng = random.Random(11)
        line = samples([rng.uniform(-2, 10) for _ in range(500)], farm_step=1.7, farm=481.3)
        timeline = Timeline()
        buckets = kpis.rollup(line, timeline, 15.0)
        whole = kpis.integrate(line, timeline)
        self.assertAlmostEqual(sum(b["integral"] for b in buckets) / 60.0, whole.value_hours)
        self.assertAlmostEqual(sum(b["covered_min"] for b in buckets), whole.covered_min)
        self.assertEqual(max(b["vmax"] for b in buckets), max(s[2] for s in line))
        self.assertEqual(min(b["vmin"] for b in buckets), min(s[2] for s in line))
        self.assertEqual(sum(b["n"] for b in buckets), len(line))


class TestTasks(unittest.TestCase):
    def _event(self, seq, kind, task, farm, tractor="tractor_1", **data):
        return {"seq": seq, "ms": seq * 1000, "farm": farm, "kind": kind, "subject": task,
                "tractor_id": tractor, "data": data}

    def test_times_come_from_transitions(self):
        history = kpis.task_history([
            self._event(1, "task.assigned", "T1", 500, earliest_min=480, deadline_min=600,
                        to="assigned"),
            self._event(2, "task.started", "T1", 512, to="active"),
            self._event(3, "task.completed", "T1", 540, to="completed"),
            self._event(4, "task.assigned", "T2", 541, deadline_min=550, to="assigned"),
            self._event(5, "task.reassigned", "T2", 545, "tractor_2", to="assigned"),
            self._event(6, "task.started", "T2", 549, "tractor_2", to="active"),
            self._event(7, "task.completed", "T2", 560, "tractor_2", to="completed"),
            self._event(8, "task.missed", "T3", 600, None, to="missed")])
        stats = kpis.task_statistics(history, 4)
        self.assertEqual({k: stats[k] for k in ("completed", "completed_late", "missed",
                                                "not_started", "reassignments")},
                         {"completed": 2, "completed_late": 1, "missed": 1, "not_started": 1,
                          "reassignments": 1})
        self.assertEqual((stats["to_start_min"], stats["work_min"], stats["waiting_min"]),
                         (12 + 4, 28 + 11, 20))
        # A run that began at 08:15 did not keep the task waiting since 08:00.
        self.assertEqual(kpis.task_statistics(history, 4, 495.0)["waiting_min"], 5)
        yesterday = kpis.task_history([self._event(1, "task.assigned", "T1", 3,
                                                   earliest_min=-900)])
        self.assertEqual(kpis.task_statistics(yesterday, 1, 0.0)["waiting_min"], 3)


class TestSummary(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.history = History(Path(folder.name) / "h.sqlite3")
        self.addCleanup(self.history.close)

    def _summary(self, farm):
        return summary.summarise(self.history.store.db, self.history.store.run(farm.run_id))

    def test_what_a_stationary_battery_kept(self):
        farm = FakeFarm(storage_kwh=20.0)
        farm.storage_soc = 80.0
        self.history.play(farm, 5)
        farm.storage_soc = 30.0
        self.history.play(farm, 5)
        self.history.take([farm.close()], farm.ms)
        self.assertEqual(self._summary(farm)["grid"]["storage_change_kwh"]["value"], -10.0)
        without = FakeFarm(start_ms=START_MS + 3_600_000)
        self.history.play(without, 5)
        self.assertNotIn("storage_change_kwh", self._summary(without)["grid"])

    def test_a_day_with_known_numbers(self):
        farm = FakeFarm()
        self.history.play(farm, 1)
        farm.drive("tractor_1", "T1", speed=3.0)
        self.history.play(farm, 10)                     # 20 farm minutes on the road
        farm.work("tractor_1", "T1")
        farm.plug_in("tractor_2", "charger_1", 6.0)
        farm.draw_kw = 10.0
        self.history.play(farm, 15)                     # 30 farm minutes of 6 kW
        farm.unplug("tractor_2")
        farm.draw_kw = 4.0
        self.history.play(farm, 1)
        self.history.take([farm.close()], farm.ms)
        body = self._summary(farm)
        grid = body["grid"]
        self.assertEqual(body["coverage"]["status"], "ok")
        self.assertAlmostEqual(grid["peak_kw"]["value"], 10.0)
        # Sampled every 2 farm minutes, a switch is known to within one interval.
        self.assertAlmostEqual(grid["imported_kwh"]["value"], (4 * 22 + 10 * 30) / 60, delta=0.11)
        self.assertAlmostEqual(grid["imported_kwh"]["integral_kwh"],
                               grid["imported_kwh"]["value"], delta=0.11)
        self.assertAlmostEqual(grid["cost_eur"]["value"],
                               grid["imported_kwh"]["integral_kwh"] * 0.20, places=2)
        charger = next(c for c in body["chargers"] if c["asset_id"] == "charger_1")
        self.assertAlmostEqual(charger["delivered_kwh"]["value"], 3.0, places=2)
        self.assertAlmostEqual(charger["delivering_min"]["value"], 30.0, places=1)
        self.assertEqual(charger["load_factor_pct"]["status"], "ok")
        one = next(t for t in body["tractors"] if t["asset_id"] == "tractor_1")
        self.assertAlmostEqual(one["activity_min"]["travelling"], 20.0, places=1)
        self.assertAlmostEqual(one["distance_m"]["value"], 3.0 * 20.0, places=1)
        two = next(t for t in body["tractors"] if t["asset_id"] == "tractor_2")
        self.assertAlmostEqual(two["battery_change_kwh"]["value"], 0.95 * 3.0, places=2)
        self.assertAlmostEqual(two["battery_change_by_activity_kwh"]["charging"], 2.85, delta=0.2)

    def test_charging_before_a_task_is_not_travel(self):
        farm = FakeFarm()
        events = [farm.event("task.assigned", "T1", "tractor_1", to="assigned")]
        farm.plug_in("tractor_1", "charger_1", 6.0)
        self.history.play(farm, 10)                     # 20 farm minutes at the charger
        farm.unplug("tractor_1")
        farm.drive("tractor_1", "T1")
        self.history.play(farm, 5)                      # 10 farm minutes on the road
        events.append(farm.event("task.started", "T1", "tractor_1", to="active"))
        farm.work("tractor_1", "T1")
        self.history.play(farm, 4)
        events.append(farm.event("task.completed", "T1", "tractor_1", to="completed"))
        self.history.take(events, farm.ms)
        tasks = self._summary(farm)["tasks"]
        self.assertEqual((tasks["to_start_min"], tasks["work_min"]), (30.0, 8.0))
        self.assertAlmostEqual(tasks["travel_min"]["value"], 10.0, delta=1.0)
        self.assertAlmostEqual(tasks["charging_before_start_min"]["value"], 20.0, delta=1.0)
        self.assertEqual(tasks["travel_min"]["status"], "ok")

    def test_a_run_seen_for_a_third_claims_no_totals(self):
        farm = FakeFarm()
        self.history.play(farm, 10)
        farm.tick(60.0)
        self.history.take([farm.close()], farm.ms)
        body = self._summary(farm)
        self.assertEqual(body["coverage"]["status"], "insufficient")
        imported, peak = body["grid"]["imported_kwh"], body["grid"]["peak_kw"]
        self.assertEqual((imported["value"], imported["status"]), (None, "insufficient"))
        self.assertGreater(imported["observed"], 0)
        # The highest reading of a third of the day is not the day's peak.
        self.assertEqual((peak["value"], peak["observed"]), (None, 4.0))
        self.assertEqual(body["coverage"]["gaps"][-1]["reason"], "after_last_sample")

    def test_stretches_add_up_to_the_same_summary(self):
        farm = FakeFarm()
        for cycle in range(120):
            if cycle == 30:
                farm.plug_in("tractor_1", "charger_1", 5.7)
            if cycle == 80:
                farm.unplug("tractor_1")
                farm.drive("tractor_1", "T9")
            farm.draw_kw = 4.0 + (cycle % 7)
            self.history.take(farm.entities(), farm.ms)
            farm.tick()
        self.history.take([farm.close()], farm.ms)
        run = self.history.store.run(farm.run_id)
        db = self.history.store.db
        whole = summary.build(summary.RunData(db, run))
        cuts = [None, START_MS + 61_000, START_MS + 61_001, START_MS + 160_000, None]
        parts = [summary.measure(summary.RunData(db, run, start_ms=a, end_ms=b))
                 for a, b in zip(cuts, cuts[1:])]
        self.assertEqual(summary.present(summary.RunData(db, run), summary.merge(parts)), whole)

    def test_off_grid_shows_import_apart_and_no_cap(self):
        farm = FakeFarm(off_grid=True, grid_cap_kw=0.0)
        farm.off_grid, farm.cap_kw, farm.draw_kw = True, 0.0, 0.0
        self.history.play(farm, 10)
        grid = self._summary(farm)["grid"]
        self.assertTrue(grid["off_grid"])
        self.assertIsNone(grid["cap_kw"])
        self.assertEqual(grid["minutes_above_cap"]["status"], "unavailable")
        self.assertEqual(grid["offgrid_import_kwh"]["value"], 0.0)

    def test_a_battery_that_never_moves_during_work_is_named(self):
        farm = FakeFarm()
        farm.drive("tractor_1", "T1")
        self.history.play(farm, 20)
        body = self._summary(farm)
        signals = {t["asset_id"]: t["battery_signal"] for t in body["tractors"]}
        self.assertEqual(signals, {"tractor_1": "constant", "tractor_2": "constant_while_idle"})
        self.assertIn("battery_constant", [q["code"] for q in body["data_quality"]])

    def test_what_a_still_level_means_depends_on_the_recorded_model(self):
        """The same readings; what they say follows from what the run recorded."""
        def signals(**config):
            farm = FakeFarm(**config)
            for row in farm.tractors.values():
                row["fixed"] = True
            farm.drive("tractor_1", "T2", speed=1.0)
            self.history.play(farm, 60)                 # 120 m: 0.15 % of the battery
            body = self._summary(farm)
            return ({t["asset_id"]: t["battery_signal"] for t in body["tractors"]},
                    [(q["level"], q["text"]) for q in body["data_quality"]
                     if q["code"] == "battery_constant"])
        for name, config in (("before the model", {}), ("no model", {"energy_model": None})):
            with self.subTest(name):
                seen, notes = signals(**config)
                self.assertEqual(seen, {"tractor_1": "constant",
                                        "tractor_2": "constant_while_idle"})
                self.assertEqual(notes, [("info", (
                    "Battery level did not change while driving and working (tractor_1). The "
                    "simulated devices model no consumption for either, so this says nothing "
                    "about battery health."))])
        seen, ((level, text),) = signals(energy_model=ENERGY_MODEL)
        self.assertEqual(seen, {"tractor_1": "constant", "tractor_2": "constant_while_idle"})
        self.assertEqual(level, "warning")
        self.assertNotIn("no consumption", text)

    def test_a_still_level_after_too_little_use_is_not_judged(self):
        farm = FakeFarm(energy_model=ENERGY_MODEL)
        for row in farm.tractors.values():
            row["fixed"] = True
        farm.drive("tractor_1", "T2", speed=0.5)
        self.history.play(farm, 60)                     # 60 m
        body = self._summary(farm)
        self.assertEqual({t["asset_id"]: t["battery_signal"] for t in body["tractors"]},
                         {"tractor_1": "constant_unjudged", "tractor_2": "constant_while_idle"})
        self.assertNotIn("battery_constant", [q["code"] for q in body["data_quality"]])

    def test_what_a_tractor_used_and_received(self):
        farm = FakeFarm(energy_model=ENERGY_MODEL)
        farm.work("tractor_1", "T1")                    # 10 kW for 12 farm minutes
        self.history.play(farm, 6)
        farm.motion["tractor_1"].update(task_id=None, at_task=False)
        farm.plug_in("tractor_1", "charger_1", 6.0)     # 6 kW for 30 farm minutes
        self.history.play(farm, 15)
        farm.unplug("tractor_1")
        self.history.play(farm, 5)
        one = next(t for t in self._summary(farm)["tractors"] if t["asset_id"] == "tractor_1")
        self.assertEqual(one["battery_signal"], "varies")
        self.assertAlmostEqual(one["pto_work_min"]["value"], 11.0, delta=1.0)
        self.assertAlmostEqual(one["charge_received_kwh"]["value"], 3.0, delta=0.15)
        # Two farm minutes between readings: one interval of either may count to the other.
        change = one["battery_change_by_activity_kwh"]
        self.assertAlmostEqual(change["working"], -2.0, delta=0.55)
        self.assertAlmostEqual(change["charging"], 0.95 * 3.0 - 0.15, delta=0.55)

    def test_what_the_charger_says_after_its_tractor_left_is_counted_apart(self):
        farm = FakeFarm()
        farm.plug_in("tractor_1", "charger_1", 6.0)
        self.history.play(farm, 15)
        farm.chargers["charger_1"]["kw"] = 0.0
        farm.drive("tractor_1", "T1")
        self.history.play(farm, 15)
        body = self._summary(farm)
        charger = next(c for c in body["chargers"] if c["asset_id"] == "charger_1")
        self.assertAlmostEqual(charger["occupied_min"]["value"], 58, delta=1)
        self.assertAlmostEqual(charger["delivering_min"]["value"], 29, delta=1)
        self.assertAlmostEqual(charger["occupied_while_away_min"], 29, delta=1)
        note = next(q for q in body["data_quality"] if q["code"] == "occupied_while_away")
        self.assertEqual(note["level"], "info")

    def test_an_event_that_never_arrived_is_reported(self):
        farm = FakeFarm()
        self.history.play(farm, 2)
        events = [farm.event("task.assigned", "T1", "tractor_1", to="assigned"),
                  farm.event("task.started", "T1", "tractor_1", to="active"),
                  farm.event("task.completed", "T1", "tractor_1", to="completed")]
        self.history.take([events[0], events[2]], farm.ms)
        body = self._summary(farm)
        self.assertEqual(body["tasks"]["events_lost"], 1)
        self.assertEqual(body["tasks"]["completed"], 1)
        self.assertIn("events_lost", [q["code"] for q in body["data_quality"]])


if __name__ == "__main__":
    unittest.main()
