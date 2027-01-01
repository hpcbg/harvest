"""The live stack end to end, on a CPU: the real server, the real controller on
its private socket and the real engine runner (tests/support/live_stack.py puts
a ticking fixture fleet in place of the Docker device simulator -- so this is a
FIXTURE-FLEET test of real control, engine and task code, not a Docker run).

No GPU, ROS 2, Isaac Sim, MuJoCo or browser is used.
"""
import threading
import time
import unittest

from tests.support.live_stack import LiveStack

NO_MUJOCO = {"mujoco": {"available": False, "reason": "mujoco_not_installed"}}


def unthrottled(stack):
    """These tests send more writes in a second than an operator could; the
    rate limiter has its own tests (tests/test_simulator_control.py)."""
    stack.control.access.limiter._buckets.clear()


def counts(stack):
    return (stack.state().get("tasks") or {}).get("counts") or {}


class StoppedStackTests(unittest.TestCase):
    def setUp(self):
        self.stack = LiveStack(self, overrides=NO_MUJOCO)

    def test_opens_stopped_with_the_clock_held_and_reading_starts_nothing(self):
        first = self.stack.status()
        self.assertEqual(first["simulator"]["process"], "stopped")
        self.assertEqual(first["actions"], ["start", "recheck"])
        self.assertTrue(first["tasks"]["held"])
        clock = self.stack.get("/api/tasks")["clock"]
        for _ in range(4):                                  # refreshes, other tabs, polling
            self.stack.status()
            self.stack.state()
            self.stack.get("/api/farm/layout")
            self.stack.get("/api/tasks")
        time.sleep(0.6)
        after = self.stack.status()
        self.assertEqual(after["simulator"]["process"], "stopped")
        self.assertIsNone(after["simulator"]["launch_id"])
        self.assertEqual(self.stack.get("/api/tasks")["clock"], clock)   # held: nothing advanced
        self.assertTrue(after["tasks"]["held"])
        self.assertFalse(self.stack.state().get("entities"))
        self.assertEqual(counts(self.stack).get("completed"), 0)

    def test_the_resolved_engine_and_reason_are_shown_before_launch(self):
        engines = self.stack.status()["engines"]
        self.assertEqual(engines["selected"], "auto")
        self.assertEqual(engines["automatic"]["engine"], "lightweight")
        self.assertIn("Lightweight CPU", engines["automatic"]["reason"])
        by_id = {c["id"]: c for c in engines["choices"]}
        self.assertFalse(by_id["isaac"]["available"])
        self.assertTrue(by_id["isaac"]["message"])           # why it is unavailable
        self.assertFalse(by_id["mujoco"]["available"])
        self.assertTrue(by_id["lightweight"]["available"])

    def test_only_known_engines_and_profiles_and_nothing_else(self):
        for body in ({"backend": "bash"}, {"backend": "isaac; rm -rf /"},
                     {"profile": "../../etc/passwd"}, {"profile": "nope"},
                     {"backend": "lightweight", "executable": "/bin/sh"},
                     {"backend": "lightweight", "argv": ["sh", "-c", "true"]},
                     {"backend": ["lightweight"]}, {"profile": 7}):
            unthrottled(self.stack)
            code, reply = self.stack.post("/api/simulator/start", body)
            self.assertIn(code, (400, 422), body)
            self.assertEqual(self.stack.status()["simulator"]["process"], "stopped", body)
        # An engine that cannot run here is refused -- never swapped for another.
        unthrottled(self.stack)
        self.stack.post("/api/simulator/start", {"backend": "isaac"})
        time.sleep(0.8)
        sim = self.stack.status()["simulator"]
        self.assertIn(sim["process"], ("stopped", "failed"))
        self.assertIsNone(sim["engine"] if sim["process"] == "stopped" else None)
        self.assertFalse(self.stack.state().get("entities"))          # nothing ran instead
        if sim["process"] == "failed":
            self.assertTrue(sim["message"])                             # the cause, in words
            self.assertIn("lightweight", [a["id"] for a in sim["alternatives"]])   # offered, not taken

    def test_a_write_needs_the_page_token(self):
        code, _ = self.stack.post("/api/simulator/start", {}, csrf="not-the-token")
        self.assertEqual(code, 403)
        self.assertEqual(self.stack.status()["simulator"]["process"], "stopped")


class SessionTests(unittest.TestCase):
    def setUp(self):
        self.stack = LiveStack(self, overrides=NO_MUJOCO)

    def start(self, body=None):
        code, reply = self.stack.post("/api/simulator/start", body if body is not None else {})
        self.assertIn(code, (200, 202), reply)
        return self.stack.wait_live()

    def stop(self, launch_id):
        return self.stack.post("/api/simulator/stop", {"session_id": launch_id})

    def test_an_empty_object_starts_automatic_and_a_cpu_farm_day_completes(self):
        live = self.start({})                               # the old request, unchanged
        sim = live["simulator"]
        self.assertEqual((sim["engine"], sim["requested_engine"]), ("lightweight", "auto"))
        self.assertEqual(sim["motion"], "Kinematic simulation")
        self.assertIn("Isaac Sim", sim["selection_reason"])  # why not the first choice
        self.assertIn("stop", live["actions"])
        self.assertNotIn("start", live["actions"])
        self.assertIn("map", [v["id"] if isinstance(v, dict) else v for v in sim["views"]])

        # Travel and work happen with NO browser connected: only this test polls.
        seen = set()

        def done():
            state = self.stack.state()
            for row in (state.get("entities") or {}).values():
                seen.add(row.get("activity"))
            return (state.get("tasks") or {}).get("counts", {}).get("completed", 0) >= 6 and state
        final = self.stack.wait(done, 90.0, "the farm day to complete")
        self.assertLessEqual({"travelling", "working"}, seen)
        self.assertEqual(final["refused"], {})
        self.assertEqual(final["engine"], "lightweight")
        self.assertGreater(final["seq"], 5)
        first_seq = final["seq"]
        self.assertGreater(self.stack.wait(lambda: self.stack.state()["seq"] > first_seq and
                                           self.stack.state()["seq"], 10, "a newer report"), first_seq)
        self.assertEqual(final["tasks"]["counts"]["missed"], 0)

        # Stop: back to the stopped preview, clock held, nothing left moving.
        code, reply = self.stop(sim["launch_id"])
        self.assertEqual(code, 200, reply)
        stopped = self.stack.wait(lambda: (lambda d: d if d["simulator"]["process"] == "stopped"
                                           and d["tasks"]["held"] else None)(self.stack.status()),
                                  15, "stopped with the clock held")
        self.assertEqual(stopped["actions"], ["start", "recheck"])
        self.assertTrue(stopped["tasks"]["held"])
        self.assertFalse(self.stack.state().get("entities"))

        # A second run is a NEW session and a new farm day.
        again = self.start({"backend": "lightweight", "profile": "pilot6_grid"})
        self.assertNotEqual(again["simulator"]["launch_id"], sim["launch_id"])
        self.stack.wait(lambda: 0 < counts(self.stack).get("completed", 0) < 6 or
                        counts(self.stack).get("completed") == 6, 60, "the second day to run")

    def test_two_starts_at_once_make_one_session(self):
        replies = []
        gate = threading.Barrier(6)

        def click():
            gate.wait()
            replies.append(self.stack.post("/api/simulator/start", {}))
        threads = [threading.Thread(target=click) for _ in range(6)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        live = self.stack.wait_live()
        self.assertTrue(all(code in (200, 202) for code, _ in replies), replies)
        launches = {reply["simulator"]["launch_id"] for _, reply in replies
                    if reply.get("simulator", {}).get("launch_id")}
        self.assertEqual(launches, {live["simulator"]["launch_id"]})

    def test_stop_is_scoped_to_the_current_session(self):
        live = self.start()
        launch = live["simulator"]["launch_id"]
        for body in ({"session_id": "some-older-session"}, {}, {"session_id": launch, "pid": 1},
                     {"session_id": launch, "signal": "KILL"}):
            unthrottled(self.stack)
            code, reply = self.stack.post("/api/simulator/stop", body)
            self.assertNotEqual(code, 200, body)
            self.assertEqual(self.stack.status()["simulator"]["process"], "running", body)
        unthrottled(self.stack)
        code, _ = self.stack.post("/api/simulator/stop", {"session_id": launch}, csrf="wrong")
        self.assertEqual(code, 403)
        unthrottled(self.stack)
        # Engine and farm cannot change under a running session.
        code, reply = self.stack.post("/api/simulator/start",
                                      {"backend": "lightweight", "profile": "pilot6_offgrid_solar"})
        self.assertEqual(self.stack.status()["simulator"]["launch_id"], launch)
        self.assertEqual(self.stack.status()["simulator"]["profile"], "pilot6_grid")
        unthrottled(self.stack)
        self.assertEqual(self.stop(launch)[0], 200)

    def test_a_profile_changes_the_layout_and_the_energy_inputs_together(self):
        grid_layout = self.stack.get("/api/farm/layout")
        self.assertEqual(grid_layout["profile"]["id"], "pilot6_grid")
        self.assertFalse([e for e in grid_layout["equipment"] if e["kind"].startswith("pv")])
        live = self.start({"backend": "lightweight", "profile": "pilot6_offgrid_solar"})
        self.assertEqual(live["simulator"]["profile"], "pilot6_offgrid_solar")
        layout = self.stack.wait(lambda: (lambda d: d if d["profile"]["id"] == "pilot6_offgrid_solar"
                                          else None)(self.stack.get("/api/farm/layout")), 10, "layout")
        self.assertTrue([e for e in layout["equipment"] if e["kind"].startswith("pv")])
        self.assertNotEqual(layout["fingerprint"], grid_layout["fingerprint"])
        cfg = self.stack.get("/api/config?profile=active")
        self.assertEqual(cfg["farm"]["profile"]["id"], "pilot6_offgrid_solar")
        self.assertEqual(float(cfg["grid"]["max_power_kw"]), 0.0)      # no grid connection
        self.assertEqual(self.stop(live["simulator"]["launch_id"])[0], 200)

    def test_the_cross_track_study_is_the_launch_farm_with_its_tracks(self):
        """An optional profile of its own: the launch farm stays what it was.
        The launch farm is this computer's (config.local.yaml has its say), so
        nothing here depends on its size: the tracks are placed from the farm."""
        offered = {p["id"]: p for p in self.stack.status()["farm"]["profiles"]}
        self.assertTrue(offered["default_cross_tracks"]["study"])
        self.assertFalse(offered["default"]["study"])
        live = self.start({"backend": "lightweight", "profile": "default_cross_tracks"})
        self.assertEqual(live["simulator"]["profile"], "default_cross_tracks")
        layout = self.stack.wait(lambda: (lambda d: d if d["profile"]["id"] == "default_cross_tracks"
                                          else None)(self.stack.get("/api/farm/layout")), 10, "layout")
        self.assertTrue(layout["profile"]["study"])
        original = self.stack.get("/api/farm/layout?profile=default")
        self.assertEqual(original["profile"]["id"], "default")
        self.assertEqual(original["bounds"], layout["bounds"])
        self.assertEqual(original["yard"], layout["yard"])
        added = [t for t in layout["tracks"] if t not in original["tracks"]]
        self.assertEqual([t["id"] for t in added], ["track_cross_yard", "track_cross_block"])
        for track in added:                                  # across the rows, from edge to edge
            x0, y0, x1, y1 = track["rect"]
            self.assertAlmostEqual(x1 - x0, 10.0)
            self.assertEqual((y0, y1), (layout["bounds"][1], layout["bounds"][3]))
            self.assertTrue(layout["bounds"][0] <= x0 and x1 <= layout["bounds"][2])
        self.assertGreater(len(layout["rows"]), len(original["rows"]))   # a block's rows, cut in two
        self.assertEqual(self.stop(live["simulator"]["launch_id"])[0], 200)


if __name__ == "__main__":
    unittest.main()
