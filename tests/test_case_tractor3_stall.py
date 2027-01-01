"""The Tractor 3 stall of 2026-12-31, played again (docs/case-study-tractor3-stall.md).

Nothing is injected: the real scheduler, engine, layout, recorder, mirror, history
and rules get there by themselves, in virtual time.  What the recorded day did is
in docs/evidence/tractor3-stall.json; the played one has to agree with it.

The engine is the one of that day: a tractor without room to couple its trailer
stood where it was.  Since Phase 4B it pulls out alone and couples where the
trailer fits, so the same days are played once more on the engine as it is --
and are finished.
"""
import json
import unittest
from concurrent.futures import ProcessPoolExecutor

from scripts import reproduce_tractor3_stall as case

EVIDENCE = json.loads((case.REPO / "docs/evidence/tractor3-stall.json").read_text(encoding="utf-8"))
STUCK = case.STUCK
CONTROLS = ("not_charged", "devices_first", "no_trailer")


class TestTractor3(unittest.TestCase):
    maxDiff = None

    @classmethod
    def setUpClass(cls):
        with ProcessPoolExecutor(4) as pool:
            cls.day = dict(zip(case.CASES, pool.map(case.play, case.CASES)))
            cls.today = dict(zip(STUCK, pool.map(case.play_today, STUCK)))

    def test_the_recorded_day_happens_again(self):
        live, played = EVIDENCE["live"], self.day["recorded"]
        self.assertEqual((played["farm_day"], played["farm_start_min"]),
                         (live["farm_day"], live["farm_start_min"]))
        self.assertEqual(played["tractor_3_at_start"]["distance_m"],
                         live["tractor_3_at_start"]["distance_m"])
        # Every task event, in the same order for each tractor, minutes apart at most.
        for tractor in ("tractor_1", "tractor_2", "tractor_3"):
            theirs, ours = ([e for e in day["events"] if e[2] == tractor] for day in (live, played))
            self.assertEqual([e[:2] for e in ours], [e[:2] for e in theirs])
            for a, b in zip(ours, theirs):
                self.assertAlmostEqual(a[3], b[3], delta=3.0, msg=str(b))
        for key in ("completed", "missed"):
            self.assertEqual(played[key], live[key])
        self.assertEqual([a["detail"] for a in played["alerts"]], [live["alert"]["detail"]])
        self.assertAlmostEqual(played["alerts"][0]["first_farm_min"],
                               live["alert"]["first_farm_min"], delta=5.0)

    def test_a_short_stop_is_no_alert_and_a_lasting_one_is_exactly_one(self):
        first, second = self.day["recorded"]["blocked_episodes"]
        self.assertLess(first["lasted_s"], 45)
        self.assertIsNone(second["lasted_s"], "it never frees itself")
        for name in STUCK:
            with self.subTest(name):
                self.assertEqual(len(self.day[name]["alerts"]), 1)

    def test_it_is_noticed_within_the_limit_and_one_reading_or_two(self):
        for name in STUCK:
            delay = self.day[name]["alerts"][0]["seconds_from_blocked"]
            self.assertTrue(45.0 <= delay <= 49.0, (name, delay))

    def test_what_stops_it(self):
        for name in STUCK:
            for episode in self.day[name]["blocked_episodes"]:
                self.assertEqual((episode["reason"], episode["task"]),
                                 ("trailer_no_room_to_couple", case.TASK))
                self.assertLess(episode["clearance_m"], 0.0)
        room = case.clearances()
        self.assertEqual(room["its own place"]["headings_with_room"], 72)
        self.assertGreater(room["its own place"]["worst_clearance_m"], 5.0)

    def test_without_any_one_of_its_conditions_the_day_is_finished(self):
        for name in CONTROLS:
            with self.subTest(name):
                day = self.day[name]
                self.assertEqual((len(day["completed"]), day["blocked_episodes"], day["alerts"]),
                                 (6, [], []))
                self.assertEqual((day["closed"]["closed_reason"], day["closed"]["outcome"]),
                                 ("next_day", "complete"))

    def test_the_day_is_closed_all_the_same_and_says_what_was_left(self):
        for name in STUCK:
            with self.subTest(name):
                day = self.day[name]
                self.assertEqual({k: day["closed"][k] for k in (
                    "closed_reason", "outcome", "farm_min", "work_completed_min")}, {
                        "closed_reason": "work_unfinished", "outcome": "partial",
                        "farm_min": 1440.0, "work_completed_min": None})
                left = day["closed"]["unfinished"]
                self.assertEqual([(t["task_id"], t["state"], t["tractor"], t["blocked_reason"])
                                  for t in left],
                                 [(case.TASK, "assigned", case.TRACTOR, "trailer_no_room_to_couple")])
                self.assertNotIn(case.TASK, day["completed"] + day["missed"])
                self.assertEqual(len(day["completed"]), 5)
                self.assertTrue(day["next_run_continues_it"])
                self.assertEqual((day["headline"]["tasks_done"]["value"],
                                  day["headline"]["tasks_done"]["of"]), (5, 6))

    def test_on_the_engine_as_it_is_now_the_same_days_are_finished(self):
        """Phase 4B: without room to couple where it stands, the tractor pulls
        out of the bay alone and couples where the trailer fits."""
        self.assertEqual({day["engine"] for day in self.day.values()}, {"recorded"})
        for name in STUCK:
            with self.subTest(name):
                day = self.today[name]
                self.assertEqual(day["engine"], "today")
                self.assertEqual((len(day["completed"]), day["missed"], day["alerts"]),
                                 (6, [], []))
                self.assertIn(case.TASK, day["completed"])
                self.assertEqual(day["blocked_episodes"], [])
                self.assertEqual((day["closed"]["closed_reason"], day["closed"]["outcome"]),
                                 ("next_day", "complete"))
                self.assertEqual(day["closed"]["unfinished"], [])
                self.assertEqual((day["headline"]["tasks_done"]["value"],
                                  day["headline"]["tasks_done"]["of"]), (6, 6))


if __name__ == "__main__":
    unittest.main()
