"""Isaac Sim's onboard cameras and towing, without Isaac Sim: the camera
transform and intrinsics, the capture lease, the control path, the towing
decisions.  What only PhysX and RTX can show is not claimed here."""
import json
import math
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from harvest_integrations.control.manager import SimulatorManager
from harvest_integrations.farm import sensors, trailer
from harvest_integrations.farm.vehicle import TRAILER, VEHICLE
from harvest_integrations.simulators.isaac import onboard, towing
from tests.test_simulator_api import ApiCase

MODEL = SimpleNamespace(wheel_radius=0.36, provider="procedural",
                        body={"ground_clearance_m": 0.22, "height_m": 1.0})


class TestCameraGeometry(unittest.TestCase):
    def test_usd_camera_looks_where_the_mount_looks(self):
        scale, hull = onboard.vehicle_scale(MODEL), onboard.hull_z(MODEL)
        self.assertAlmostEqual(scale, 0.36 / VEHICLE["wheel_radius_m"])
        for name, mount in sensors.manifest()["mounts"].items():
            rows, t = onboard.chassis_transform(mount, scale, hull)
            pose = sensors.camera_pose(mount, [0.0, 0.0], 0.0)
            with self.subTest(mount=name):
                for a, b in zip(rows[0], pose["right"]):
                    self.assertAlmostEqual(a, b, places=5)
                for a, b in zip(rows[1], pose["up"]):
                    self.assertAlmostEqual(a, b, places=5)
                for a, b in zip(rows[2], pose["forward"]):       # USD looks along -Z
                    self.assertAlmostEqual(-a, b, places=5)
                self.assertAlmostEqual(t[2] + hull, mount["translation_m"][2] * scale)

    def test_intrinsics_survive_the_conversion_to_usd(self):
        for mount in sensors.manifest()["mounts"].values():
            p = onboard.usd_camera_params(mount)
            self.assertAlmostEqual(mount["width_px"] * p["focal_length"] / p["horizontal_aperture"],
                                   mount["intrinsics"]["fx"], places=3)
            self.assertAlmostEqual(mount["height_px"] * p["focal_length"] / p["vertical_aperture"],
                                   mount["intrinsics"]["fy"], places=3)


class TestObserverAids(unittest.TestCase):
    """A sensor picture holds the farm, not the task discs drawn for people."""

    def test_task_markers_are_hidden_exactly_while_a_mount_is_rendered(self):
        class Attr:
            def __init__(self, prim): self.prim = prim
            def CreateVisibilityAttr(self, value): self.prim["visibility"] = value
        tasks = [{"visibility": "inherited"}, {"visibility": "inherited"}]
        root = SimpleNamespace(GetChildren=lambda: tasks)
        stage = SimpleNamespace(GetPrimAtPath=lambda path: root if path == "/World/Tasks" else None)
        utils = SimpleNamespace(get_current_stage=lambda: stage)
        annotator = SimpleNamespace(attach=lambda p: None, detach=lambda: None)
        rep = SimpleNamespace(
            create=SimpleNamespace(render_product=lambda *a: SimpleNamespace(destroy=lambda: None)),
            AnnotatorRegistry=SimpleNamespace(get_annotator=lambda name: annotator))
        names = {"pxr": SimpleNamespace(UsdGeom=SimpleNamespace(Imageable=Attr)),
                 "omni": SimpleNamespace(replicator=SimpleNamespace(core=rep)), "omni.replicator": SimpleNamespace(core=rep),
                 "omni.replicator.core": rep}
        module, path = utils, "isaacsim.core.experimental.utils.stage"
        while path:                                     # import a.b.c as x walks the attributes
            names[path] = module
            path, _, leaf = path.rpartition(".")
            module = SimpleNamespace(**{leaf: module})
        with mock.patch.dict("sys.modules", names):
            cameras = onboard.OnboardSensors(MODEL)
            cameras.paths = {("tractor_1", "front_rgb"): "/a", ("tractor_1", "rear_rgb"): "/b"}
            look = lambda: {t["visibility"] for t in tasks}          # noqa: E731
            self.assertTrue(cameras.request("tractor_1", ["front_rgb"]), cameras.problems)
            self.assertEqual(look(), {"invisible"})
            self.assertTrue(cameras.request("tractor_1", ["rear_rgb"]))
            self.assertEqual(look(), {"invisible"})
            cameras.release()
            self.assertEqual(look(), {"inherited"})
        self.assertEqual(cameras.problems, [])


class FakeSensors:
    def __init__(self):
        self.paths = {("tractor_1", "front_rgb"): "/a", ("tractor_1", "rear_rgb"): "/b"}
        self.manifest = {"calibration_version": "test"}
        self.requests, self.released = [], 0

    def request(self, tractor, mounts):
        self.requests.append((tractor, tuple(mounts)))
        return True

    def release(self):
        self.released += 1

    def frames(self):
        return {}


class TestCaptureLease(unittest.TestCase):
    def setUp(self):
        self.dir = Path(tempfile.mkdtemp())
        self.sensors = FakeSensors()
        self.feed = onboard.OnboardFeed(self.sensors, lambda: "s1", self.dir, self.dir)

    def ask(self, session="s1", tractor="tractor_1", mount="front_rgb", lease=60.0):
        (self.dir / onboard.COMMAND_FILE).write_text(json.dumps({
            "session_id": session, "tractor": tractor, "mount": mount,
            "expires_unix": time.time() + lease}))
        self.feed._next_poll = 0.0
        self.feed.tick()

    def test_nothing_is_rendered_until_asked(self):
        self.feed.tick()
        self.assertEqual(self.sensors.requests, [])

    def test_request_then_change_then_expiry_releases(self):
        self.ask()
        self.ask(mount="rear_rgb")
        self.assertEqual(self.sensors.requests,
                         [("tractor_1", ("front_rgb",)), ("tractor_1", ("rear_rgb",))])
        self.ask(lease=-1.0)
        self.assertEqual(self.sensors.released, 1)
        self.assertIsNone(self.feed.request)
        self.assertEqual(json.loads((self.dir / onboard.META_FILE).read_text())["state"], "idle")

    def test_other_sessions_and_unknown_cameras_are_ignored(self):
        self.ask(session="old")
        self.ask(tractor="tractor_9")
        self.ask(mount="../etc")
        self.assertEqual(self.sensors.requests, [])

    def test_a_stage_rebuild_and_close_end_the_capture(self):
        self.ask()
        self.feed.on_stage_built()
        self.assertIsNone(self.feed.request)
        self.feed.close()
        self.assertFalse((self.dir / onboard.META_FILE).exists())


class TestManagerOnboard(unittest.TestCase):
    def setUp(self):
        self.dir = Path(tempfile.mkdtemp())
        self.manager = SimulatorManager(Path(__file__).resolve().parents[1], run_dir=self.dir / "run",
                                        preview_dir=self.dir / "preview")
        (self.dir / "run").mkdir(exist_ok=True)
        self.state = {"session_id": "s1", "capabilities": {"tractors": ["tractor_1"]}}
        for name, value in (("record", {"pid": 1}), ("_camera_state", self.state)):
            patcher = mock.patch.object(self.manager, name, return_value=value)
            patcher.start()
            self.addCleanup(patcher.stop)
        self.command = self.dir / "run" / "onboard_cmd.json"

    def test_known_ids_only(self):
        for bad in ({"tractor": "tractor_9", "mount": "front_rgb"},
                    {"tractor": "tractor_1", "mount": "/World/x"},
                    {"tractor": "tractor_1"}, {"tractor": ["a"], "mount": "front_rgb"}):
            self.assertFalse(self.manager.onboard({"session_id": "s1", **bad})["accepted"], bad)
        self.assertEqual(self.manager.onboard({"session_id": "s1", "path": "/x"})["reason"], "bad_request")
        self.assertEqual(self.manager.onboard({"session_id": "s0", "tractor": "tractor_1",
                                               "mount": "front_rgb"})["reason"], "stale_session")
        self.assertFalse(self.command.exists())

    def test_request_renew_release(self):
        ask = {"session_id": "s1", "tractor": "tractor_1", "mount": "front_rgb"}
        self.assertFalse(self.manager.onboard({"session_id": "s1", "renew": True})["accepted"],
                         "a renewal never starts a capture")
        self.assertTrue(self.manager.onboard(ask)["accepted"])
        self.assertGreater(json.loads(self.command.read_text())["expires_unix"], time.time() + 60)
        self.assertTrue(self.manager.onboard({"session_id": "s1", "renew": True})["renewed"])
        self.assertTrue(self.manager.onboard({"session_id": "s1", "release": True})["released"])
        self.assertFalse(self.command.exists())


class TestEndpoint(ApiCase):
    GOOD = {"session_id": "sess0001", "tractor": "tractor_1", "mount": "front_rgb"}

    def test_it_is_a_guarded_mutation_with_a_closed_body(self):
        for body in ({}, {"session_id": "x"}, {**self.GOOD, "extra": 1}, {**self.GOOD, "mount": 3},
                     {"session_id": "sess0001", "renew": True}, {**self.GOOD, "tractor": "t" * 65}):
            self.assertEqual(self.post("onboard", body)[0], 400, body)
        self.assertEqual(self.post("onboard", self.GOOD, headers={
            "Origin": "http://evil.example", "Content-Type": "application/json"})[0], 403)
        self.assertNotIn(self.post("onboard", self.GOOD, headers={
            "Origin": self.base, "Content-Type": "application/json"})[0], (200, 202))
        self.assertEqual(self.controller.sent("onboard"), [])

    def test_reading_never_asks_for_a_capture(self):
        with mock.patch("server._get_preview", return_value=SimpleNamespace(
                directory=tempfile.mkdtemp())):
            code, doc, _ = self.call("/api/simulator/onboard")
            self.assertEqual((code, doc["state"]), (200, "idle"))
            request = self.base + "/api/simulator/onboard.jpg"
            import urllib.error, urllib.request                   # noqa: E401
            with self.assertRaises(urllib.error.HTTPError) as caught:
                urllib.request.urlopen(request, timeout=5)
            self.assertEqual(caught.exception.code, 503)
            caught.exception.close()
        self.assertEqual(self.controller.sent("onboard"), [])

    def test_a_stale_frame_is_never_served(self):
        directory = Path(tempfile.mkdtemp())
        (directory / "onboard.jpg").write_bytes(b"\xff\xd8 old")
        (directory / "onboard.json").write_text(json.dumps({
            "schema": "harvest-onboard-feed/1", "state": "live", "session_id": "sess0001",
            "tractor": "tractor_1", "mount": "front_rgb", "seq": 4, "updated_unix": time.time() - 30}))
        with mock.patch("server._get_preview", return_value=SimpleNamespace(directory=directory)):
            code, doc, _ = self.call("/api/simulator/onboard")
        self.assertEqual((code, doc["state"]), (200, "idle"))
        self.assertNotIn(str(directory), json.dumps(doc))


def straight(start, goal, clearance):
    return {"ok": True, "points": [list(start), list(goal)]}


class TestTowingDecisions(unittest.TestCase):
    def go(self, state, **kw):
        args = dict(implement="trailer", target=[40.0, 0.0], pose=[0.0, 0.0], heading_deg=0.0,
                    speed_mps=0.0, hitch_angle_deg=None, arrive_radius_m=2.0, plan=straight, shapes=[])
        args.update(kw)
        return towing.decide(state, **args)

    def test_faces_the_route_alone_then_couples_then_never_pivots(self):
        state = towing.TowState()
        first = self.go(state, heading_deg=90.0)
        self.assertTrue(first["pivot_only"])
        self.assertFalse(first["couple"])
        second = self.go(state)
        self.assertTrue(second["couple"])
        self.assertTrue(second["towing"])
        self.assertFalse(second.get("pivot_only"))
        self.assertLessEqual(second["max_speed"], TRAILER["tow_speed_mps"])

    def test_mounted_tools_use_the_ordinary_guide(self):
        for implement in (None, "mower", "platform"):
            self.assertEqual(self.go(towing.TowState(), implement=implement)["action"], "drive")

    def test_losing_the_implement_uncouples_once(self):
        state = towing.TowState()
        self.go(state)
        self.assertTrue(self.go(state, implement=None)["uncouple"])
        self.assertFalse(self.go(state, implement=None)["uncouple"])

    def test_a_new_goal_while_coupled_is_replanned_without_uncoupling(self):
        state = towing.TowState()
        self.go(state)
        out = self.go(state, target=[60.0, 0.0], pose=[20.0, 0.0], hitch_angle_deg=0.0)
        self.assertEqual((state.mode, out["couple"], out["uncouple"], out["action"]),
                         ("attached", False, False, "steer"))

    def test_it_stops_and_says_why(self):
        for reason, kw in (("trailer_jackknife", {"hitch_angle_deg": 54.5, "pose": [5.0, 0.0]}),
                           ("trailer_off_path", {"hitch_angle_deg": 0.0, "pose": [5.0, 6.0]})):
            state = towing.TowState()
            self.go(state)
            self.assertEqual(self.go(state, **kw)["action"], "hold")
            self.assertEqual(state.blocked_reason, reason)
            self.assertIn(reason, trailer.REASONS)

    def test_with_no_room_behind_it_pulls_out_alone_and_couples_where_it_fits(self):
        """On a charger's pad: the cabinet is behind.  Holding there for ever was
        the stuck departure with a trailer task."""
        cabinet = [{"id": "cabinet", "type": "box", "pos": [-3.0, 0.0], "size": [1.0, 4.0]}]
        state = towing.TowState()
        out = self.go(state, shapes=cabinet)
        self.assertEqual((out["action"], out["couple"], out["towing"]), ("drive", False, False))
        self.assertIsNone(state.blocked_reason)
        self.assertEqual(state.mode, "aligning", "the word on the wire does not change")
        # rolling out along the ordinary route: still alone, still no pivot
        out = self.go(state, shapes=cabinet, pose=[1.0, 0.0], speed_mps=1.5)
        self.assertEqual((out["action"], out["couple"]), ("drive", False))
        self.assertFalse(out.get("pivot_only"))
        # far enough: it comes to rest first ...
        out = self.go(state, shapes=cabinet, pose=[6.0, 0.0], speed_mps=1.5)
        self.assertEqual((out["action"], out["couple"]), ("steer", False))
        self.assertTrue(out["pivot_only"])
        # ... and then couples, and tows from there
        out = self.go(state, shapes=cabinet, pose=[6.2, 0.0], speed_mps=0.0)
        self.assertTrue(out["couple"] and out["towing"])
        self.assertEqual(state.mode, "attached")

    def test_where_there_is_no_room_at_all_it_holds_and_says_so(self):
        wall = [{"id": "wall", "type": "box", "pos": [50.0, 0.0], "size": [200.0, 1.0]}]
        state = towing.TowState()
        self.assertEqual(self.go(state, shapes=wall)["action"], "drive")
        within = self.go(state, shapes=wall, pose=[trailer.COUPLE_REACH_M - 1.0, 0.0])
        self.assertEqual(within["action"], "drive")
        beyond = self.go(state, shapes=wall, pose=[trailer.COUPLE_REACH_M + 1.0, 0.0])
        self.assertEqual((beyond["action"], state.blocked_reason),
                         ("hold", "trailer_no_room_to_couple"))
        # a new goal is a new try
        again = self.go(state, shapes=wall, pose=[trailer.COUPLE_REACH_M + 1.0, 0.0],
                        target=[80.0, 30.0], heading_deg=45.6)
        self.assertIsNone(state.blocked_reason)
        self.assertIn(again["action"], ("drive", "steer"))

    def test_with_no_reach_it_holds_where_it_stands_as_before(self):
        from unittest import mock
        wall = [{"id": "wall", "type": "box", "pos": [50.0, 0.0], "size": [200.0, 1.0]}]
        state = towing.TowState()
        with mock.patch.object(trailer, "COUPLE_REACH_M", 0.0):
            out = self.go(state, shapes=wall)
        self.assertEqual((out["action"], out["couple"], state.blocked_reason),
                         ("hold", False, "trailer_no_room_to_couple"))
        self.assertFalse(state.clearing)

    def test_no_route_is_not_a_drive(self):
        state = towing.TowState()
        out = self.go(state, plan=lambda *a: {"ok": False, "points": []})
        self.assertEqual((out["action"], out["couple"]), ("hold", False))
        self.assertTrue(state.blocked_reason)


if __name__ == "__main__":
    unittest.main()
