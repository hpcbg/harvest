"""The simulation engines behind the adapter interface, without a GPU.

* Lightweight CPU: kinematic, standard library only.
* MuJoCo CPU: the MJCF export is checked with the standard library; the physics
  scenarios run in an interpreter that has MuJoCo (``HARVEST_MUJOCO_PYTHON``, or
  this one) and are SKIPPED -- visibly -- when none does.
* The engine registry and the one door every engine reports through.
"""
from __future__ import annotations

import copy
import json
import math
import os
import subprocess
import sys
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

from harvest_integrations import simstate
from harvest_integrations.control.engines import AUTO, PREFERENCE, EngineRegistry
from harvest_integrations.farm import build_layout, inventory, profiles
from harvest_integrations.farm.vehicle import VEHICLE
from harvest_integrations.simulators import adapter as adapters
from harvest_integrations.simulators import mujoco_backend
from harvest_integrations.simulators.isaac import contract, farm_scene
from main import load_yaml_with_local

REPO = Path(__file__).resolve().parents[1]
CFG = profiles.apply(load_yaml_with_local("config.yaml"), "pilot6_grid")
LAYOUT = build_layout(CFG)
SCENE = contract.scene_from_config(CFG)
FINGERPRINT = contract.scene_fingerprint(SCENE)
GOAL = [30.0, 62.0]


def task_goal(target, seconds=1.0):
    return {"tractor_1": {"target": list(target), "task_id": "task_x", "activity": "task",
                          "work_radius_m": 6.0, "work_seconds": seconds}}


class LightweightTests(unittest.TestCase):
    def setUp(self):
        self.engine = adapters.create("lightweight")
        self.engine.start(LAYOUT, SCENE, FINGERPRINT)

    def test_it_is_called_what_it_is(self):
        caps = self.engine.capabilities()
        self.assertEqual(self.engine.motion_label, "Kinematic simulation")
        self.assertEqual(caps["motion_model"], "kinematic")
        self.assertFalse(caps["contacts"])
        self.assertNotIn("physics", self.engine.motion_label.lower())
        self.assertTrue(caps["approximations"])

    def test_needs_no_ros_gpu_or_physics_library(self):
        code = ("import sys; from harvest_integrations.simulators import adapter, runner;"
                "adapter.create('lightweight');"
                "bad=[m for m in sys.modules if m.split('.')[0] in "
                "('rclpy','mujoco','pxr','isaacsim','omni','torch','numpy','OpenGL','yaml')];"
                "print(bad)")
        out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                             cwd=REPO, timeout=60)
        self.assertEqual(out.returncode, 0, out.stderr)
        self.assertEqual(out.stdout.strip(), "[]")

    def test_drives_the_route_and_times_the_work(self):
        self.engine.apply_command({"scene_fingerprint": FINGERPRINT, "goals": task_goal(GOAL, 1.0),
                                   "chargers": {}})
        row = None
        for _ in range(2000):
            self.engine.step(0.1)
            row = self.engine.entities()["tractor_1"]
            if row["at_task"]:
                break
        self.assertTrue(row["at_task"])
        self.assertLessEqual(row["distance_to_target_m"], 6.0)
        self.assertFalse(row["task_complete"])                # arriving is not finishing
        route = self.engine.routes()["tractor_1"]
        self.assertTrue(route["ok"])
        import time
        deadline = time.time() + 5
        while time.time() < deadline and not row["task_complete"]:
            time.sleep(0.1)
            self.engine.step(0.1)
            row = self.engine.entities()["tractor_1"]
        self.assertTrue(row["task_complete"])

    def test_idle_means_hold(self):
        before = self.engine.entities()["tractor_2"]["pose"]
        for _ in range(50):
            self.engine.step(0.1)
        self.assertEqual(self.engine.entities()["tractor_2"]["pose"], before)

    def test_unknown_engine_is_refused(self):
        with self.assertRaises(ValueError):
            adapters.create("warp")


class MjcfExportTests(unittest.TestCase):
    """The model text, checked without MuJoCo."""

    @classmethod
    def setUpClass(cls):
        cls.tractors = [{"id": t["id"], "pose": t["home"], "heading_deg": 90.0}
                        for t in LAYOUT["tractors"]]
        cls.text = mujoco_backend.build_mjcf(LAYOUT, cls.tractors)
        cls.root = ET.fromstring(cls.text)

    def test_deterministic(self):
        self.assertEqual(self.text, mujoco_backend.build_mjcf(copy.deepcopy(LAYOUT), self.tractors))

    def test_obstacles_come_from_the_shared_inventory(self):
        shapes = inventory.collision_shapes(LAYOUT)
        names = {g.get("name") for g in self.root.iter("geom")}
        for shape in shapes:
            self.assertIn("obs:" + shape["id"], names)
        obstacles = [g for g in self.root.iter("geom") if (g.get("name") or "").startswith("obs:")]
        self.assertEqual(len(obstacles), len(shapes))
        # coarse collision only: one wall per vine row, never a vine
        self.assertEqual(sum("trellis" in g.get("name") for g in obstacles), len(LAYOUT["rows"]))
        self.assertLess(len(list(self.root.iter("geom"))), 120)
        row = LAYOUT["rows"][0]
        wall = next(g for g in obstacles if g.get("name") == f"obs:{row['id']}/trellis")
        x, y, _z = (float(v) for v in wall.get("pos").split())
        self.assertAlmostEqual(y, row["y"], places=3)
        self.assertAlmostEqual(x, (row["x0"] + row["x1"]) / 2.0, places=3)

    def test_vehicles_are_driven_only_through_bounded_wheel_actuators(self):
        actuators = list(self.root.find("actuator"))
        self.assertEqual(len(actuators), 4 * len(self.tractors))
        for act in actuators:
            self.assertEqual(act.tag, "velocity")
            low, high = (float(v) for v in act.get("ctrlrange").split())
            self.assertEqual(-low, high)
            self.assertLess(high * VEHICLE["wheel_radius_m"], 2.0 * VEHICLE["max_speed_mps"])
            flo, fhi = (float(v) for v in act.get("forcerange").split())
            self.assertEqual(-flo, fhi)
            self.assertGreater(fhi, 0.0)
        # nothing in the model can place a body: no mocap, no keyframes, no equality welds
        self.assertIsNone(self.root.find("keyframe"))
        self.assertIsNone(self.root.find("equality"))
        self.assertNotIn("mocap", self.text)
        for body in self.root.find("worldbody").findall("body"):
            self.assertIsNotNone(body.find("freejoint"))
            self.assertEqual(len(body.findall("body")), 4)            # four wheels

    def test_adapter_never_writes_a_pose(self):
        source = (REPO / "harvest_integrations/simulators/mujoco_backend.py").read_text()
        for forbidden in ("qpos[", "qvel[", "mj_resetData", "xpos["):
            for line in source.splitlines():
                if forbidden in line and "=" in line.split(forbidden, 1)[1].split(")")[0][:6]:
                    self.fail(f"the adapter assigns {forbidden}: {line.strip()}")
        self.assertNotIn("mocap_pos", source)
        self.assertIn("data.ctrl[", source)

    def test_mass_matches_the_vehicle(self):
        body = self.root.find("worldbody").find("body")
        wheel_default = next(d for d in self.root.iter("default") if d.get("class") == "wheel")
        wheel_mass = float(wheel_default.find("geom").get("mass"))
        total = sum(float(g.get("mass")) for g in body.findall("geom")) + 4 * wheel_mass
        self.assertAlmostEqual(total, VEHICLE["mass_kg"], delta=1.0)


def _mujoco_python():
    candidates = [os.environ.get("HARVEST_MUJOCO_PYTHON"), sys.executable]
    for python in candidates:
        if not python:
            continue
        try:
            out = subprocess.run([python, "-c", "import mujoco; print(mujoco.__version__)"],
                                 capture_output=True, text=True, timeout=60,
                                 env={**os.environ, "MUJOCO_GL": "disable"})
        except (OSError, subprocess.SubprocessError):
            continue
        if out.returncode == 0:
            return python
    return None


class MujocoPhysicsTests(unittest.TestCase):
    """Measured in a real headless MuJoCo run (see tests/support/mujoco_checks.py)."""

    @classmethod
    def setUpClass(cls):
        python = _mujoco_python()
        if python is None:
            raise unittest.SkipTest("MuJoCo is not installed (set HARVEST_MUJOCO_PYTHON to an "
                                    "interpreter that has it to run the physics checks)")
        out = subprocess.run([python, "-m", "tests.support.mujoco_checks"], input=json.dumps(CFG, default=str),
                             capture_output=True, text=True, cwd=REPO, timeout=600,
                             env={**os.environ, "MUJOCO_GL": "disable", "DISPLAY": ""})
        if out.returncode != 0:
            raise AssertionError("the MuJoCo checks crashed:\n" + out.stderr[-3000:])
        cls.r = json.loads(out.stdout.strip().splitlines()[-1])

    def test_headless_without_opengl(self):
        self.assertEqual(self.r["gl"], "disable")
        self.assertFalse(self.r["opengl_loaded"])

    def test_arrival_within_tolerance_after_a_row_turn(self):
        a = self.r["arrival"]
        self.assertTrue(a["at_task"])
        self.assertLessEqual(a["distance_m"], 6.0)             # HARVEST's work radius
        self.assertLess(a["stopped_speed"], mujoco_backend.ARRIVE_STOP_MPS)
        self.assertGreater(a["travelled_m"], 60.0)             # it drove there
        self.assertGreater(a["turned_deg"], 150.0)             # round the row end, not through it
        self.assertEqual(a["trellis_contact_samples"], 0)
        self.assertFalse(a["blocked"])
        self.assertAlmostEqual(a["wheel_axle_z"], VEHICLE["wheel_radius_m"], delta=0.03)  # on the ground
        self.assertTrue(a["task_complete"])                    # the timed work ran after arriving

    def test_inputs_and_speed_stay_bounded(self):
        a = self.r["arrival"]
        self.assertLessEqual(a["ctrl_peak"], a["ctrl_limit"] + 1e-6)
        self.assertLessEqual(a["speed_peak"], a["max_speed"])
        self.assertGreater(a["speed_peak"], 1.0)

    def test_braking_takes_time_and_distance(self):
        b = self.r["braking"]
        self.assertIsNotNone(b["stop_s"])
        # not an instant stop (that would be a pose edit), not a runaway
        self.assertGreater(b["stop_distance_m"], 0.3)
        self.assertLess(b["stop_distance_m"], 6.0)
        self.assertGreaterEqual(b["stop_s"], b["from_speed"] / b["brake_limit_mps2"] * 0.8)

    def test_a_blocked_route_cannot_complete(self):
        b = self.r["blocked"]
        self.assertTrue(b["blocked"])
        self.assertEqual(b["contact"], "test/crate")
        self.assertFalse(b["at_task"])
        self.assertFalse(b["task_complete"])
        self.assertEqual(b["task_progress_pct"], 0.0)
        self.assertGreater(b["distance_m"], 6.0)
        self.assertTrue(any("blocked" in p for p in b["problems"]))

    def test_charger_approach(self):
        c = self.r["charger"]
        self.assertTrue(c["docked"])
        self.assertLessEqual(c["offset_m"], c["tolerance_m"])
        self.assertLess(c["heading_error_deg"], 10.0)
        self.assertEqual(c["cabinet_contact_samples"], 0)

    def test_deterministic(self):
        d = self.r["deterministic"]
        self.assertTrue(d["mjcf"] and d["pose"])
        self.assertEqual(d["nu"], 4 * len(LAYOUT["tractors"]))


class RegistryTests(unittest.TestCase):
    def registry(self, **available):
        overrides = {engine: {"available": ok, "reason": None if ok else "isaac_not_installed"
                              if engine == "isaac" else "mujoco_not_installed"}
                     for engine, ok in available.items()}
        return EngineRegistry(REPO, overrides=overrides, dashboard_url="http://127.0.0.1:1")

    def test_preference_order(self):
        self.assertEqual(list(PREFERENCE), ["isaac", "mujoco", "lightweight"])
        self.assertEqual(self.registry(isaac=True, mujoco=True).resolve(AUTO)["engine"], "isaac")
        self.assertEqual(self.registry(isaac=False, mujoco=True).resolve(AUTO)["engine"], "mujoco")
        got = self.registry(isaac=False, mujoco=False).resolve(AUTO)
        self.assertEqual(got["engine"], "lightweight")
        self.assertIn("Automatic selected Lightweight CPU", got["reason"])
        self.assertIn("Isaac Sim is unavailable", got["reason"])
        self.assertIn("MuJoCo CPU is unavailable", got["reason"])

    def test_an_explicit_choice_is_never_substituted(self):
        got = self.registry(isaac=False, mujoco=False).resolve("mujoco")
        self.assertIsNone(got["engine"])
        self.assertFalse(got["available"])
        self.assertTrue(got["reason"])

    def test_command_lines_are_fixed(self):
        registry = self.registry(isaac=False, mujoco=True)
        argv = registry.argv("lightweight", run_dir=Path("/tmp/x"), launch_id="abc", profile="pilot6_grid")
        self.assertEqual(argv[1:5], ["-m", "harvest_integrations.simulators.runner", "--engine", "lightweight"])
        self.assertNotIn("sh", [Path(a).name for a in argv])
        with self.assertRaises(KeyError):
            registry.resolve("../../bin/sh")

    def test_lightweight_is_always_there(self):
        engines = {e["id"]: e for e in self.registry(isaac=False, mujoco=False).capabilities()}
        self.assertTrue(engines["lightweight"]["available"])
        self.assertEqual(engines["lightweight"]["views"], ["browser3d", "map"])
        self.assertIn("isaac_camera", EngineRegistry(REPO).capabilities()[0]["views"])


class OneAuthorityTests(unittest.TestCase):
    """Every engine reports through one door; only the current session's does."""

    def report(self, **extra):
        return {"kind": "lightweight", "launch_id": "L1", "tractors": {"tractor_1": {"pose": [1, 2]}},
                **extra}

    def test_no_session_no_report(self):
        store = simstate.SimStateStore()
        self.assertEqual(store.check(self.report(), None, True), (False, "no_session"))
        self.assertEqual(store.document(None, True)["entities"], {})

    def test_wrong_engine_and_stale_launch_are_refused(self):
        store = simstate.SimStateStore()
        expected = {"engine": "lightweight", "launch_id": "L1", "session": "launch:L1"}
        self.assertEqual(store.check(self.report(kind="mujoco"), expected, True), (False, "wrong_engine"))
        self.assertEqual(store.check(self.report(launch_id="L0"), expected, True), (False, "stale_session"))
        self.assertEqual(store.check(self.report(seq=5), expected, True), (True, None))
        self.assertEqual(store.check(self.report(seq=5), expected, True), (False, "out_of_order"))
        self.assertEqual(store.check(self.report(seq=4), expected, True), (False, "out_of_order"))
        self.assertEqual(store.check(self.report(seq=6), expected, True), (True, None))
        doc = store.document(expected, True)
        self.assertEqual(doc["schema"], "harvest-sim-state/1")
        self.assertEqual(doc["engine"], "lightweight")
        self.assertEqual(doc["seq"], 2)
        self.assertEqual(doc["refused"]["out_of_order"], 2)

    def test_a_new_session_starts_clean(self):
        store = simstate.SimStateStore()
        first = {"engine": "lightweight", "launch_id": "L1", "session": "launch:L1"}
        second = {"engine": "mujoco", "launch_id": "L2", "session": "launch:L2"}
        store.check(self.report(seq=9), first, True)
        self.assertEqual(store.document(second, True)["entities"], {})      # nothing carried over
        self.assertEqual(store.check(self.report(seq=10), second, True), (False, "wrong_engine"))
        ok = store.check({"kind": "mujoco", "launch_id": "L2", "seq": 1,
                          "tractors": {"tractor_1": {"pose": [3, 4]}}}, second, True)
        self.assertEqual(ok, (True, None))
        self.assertEqual(store.document(second, True)["entities"]["tractor_1"]["pose"], [3, 4])

    def test_expectation_follows_the_controller(self):
        self.assertIsNone(simstate.expectation(None))
        self.assertIsNone(simstate.expectation({"process": "stopped"}))
        live = simstate.expectation({"process": "running", "managed": True, "engine": "mujoco",
                                     "launch_id": "L7"})
        self.assertEqual((live["engine"], live["launch_id"]), ("mujoco", "L7"))
        external = simstate.expectation({"process": "external", "session_id": "s"})
        self.assertEqual(external["engine"], "isaac")

    def test_malformed(self):
        store = simstate.SimStateStore()
        self.assertEqual(store.check({"kind": "lightweight"}, None, False), (False, "malformed"))
        self.assertEqual(store.check("nope", None, False), (False, "malformed"))


class IsaacFarmSceneTests(unittest.TestCase):
    """The GPU-free half of the Isaac farm scene."""

    def test_layer_is_written_once_per_layout_and_holds_no_tasks(self):
        import tempfile
        context, detail = farm_scene.load_farm(SCENE, "pilot6_grid")
        self.assertIsNotNone(context, detail)
        with tempfile.TemporaryDirectory() as tmp:
            path = context.write_layer(tmp)
            text = path.read_text()
            self.assertIn(LAYOUT["fingerprint"], path.name)
            self.assertIn(str(context.assets_usd), text)
            self.assertNotIn("task_", text)
            self.assertEqual(context.describe()["rows"], len(LAYOUT["rows"]))

    def test_a_farm_that_is_not_the_scene_is_not_drawn(self):
        other = contract.scene_from_config(load_yaml_with_local("config.yaml"))
        if farm_scene.matches_scene(LAYOUT, other):
            context, detail = farm_scene.load_farm(other, "pilot6_grid")
            self.assertIsNone(context)
            self.assertIn("does not match", detail)
        context, detail = farm_scene.load_farm(SCENE, "no_such_profile")
        self.assertIsNone(context)
        context, detail = farm_scene.load_farm(SCENE, "")
        self.assertIsNone(context)

    @staticmethod
    def _clearance(x, y):
        """Distance from a point to the nearest box collider of the shared inventory."""
        best = 1e9
        for shape in inventory.collision_shapes(LAYOUT):
            if shape["type"] != "box":
                continue
            c, size, yaw = shape["pos"], shape["size"], math.radians(shape.get("yaw_deg", 0.0))
            lx = (x - c[0]) * math.cos(yaw) + (y - c[1]) * math.sin(yaw)
            ly = -(x - c[0]) * math.sin(yaw) + (y - c[1]) * math.cos(yaw)
            best = min(best, math.hypot(max(abs(lx) - size[0] / 2, 0.0), max(abs(ly) - size[1] / 2, 0.0)))
        return best

    def _walk(self, guide, pose, goal, radius=6.0, step=0.25, limit=4000):
        """Step toward whatever the guide hands out; returns the track."""
        track = [tuple(pose)]
        x, y = pose
        for _ in range(limit):
            point, arrive = guide.next_point("tractor_1", (x, y), goal, radius)
            self.assertIsNotNone(point)
            distance = math.hypot(point[0] - x, point[1] - y)
            if distance <= arrive:
                return track, point, arrive
            x += (point[0] - x) / distance * step
            y += (point[1] - y) / distance * step
            track.append((x, y))
        self.fail("the guide never led to the goal")

    def test_waypoints_lead_round_the_rows_and_end_on_the_goal(self):
        context, _ = farm_scene.load_farm(SCENE, "pilot6_grid")
        guide = farm_scene.WaypointGuide(context.routes)
        pose = list(LAYOUT["tractors"][0]["home"])
        point, radius = guide.next_point("tractor_1", pose, GOAL, 6.0)
        self.assertNotEqual(point, tuple(GOAL))                 # a point on the route first
        self.assertLess(radius, 6.0)
        self.assertGreater(math.hypot(point[0] - pose[0], point[1] - pose[1]), radius)  # never "arrived" at it
        self.assertTrue(guide.route("tractor_1")["ok"])
        track, last, arrive = self._walk(guide, pose, GOAL)
        self.assertEqual((last, arrive), (tuple(GOAL), 6.0))    # the end is the goal, with ITS radius
        self.assertLessEqual(math.hypot(track[-1][0] - GOAL[0], track[-1][1] - GOAL[1]), 6.0)
        # ...and the whole way keeps the vehicle's body clear of every trellis and building
        self.assertGreater(min(self._clearance(x, y) for x, y in track), VEHICLE["width_m"] / 2 + 0.3)
        self.assertEqual(guide.next_point("tractor_1", track[-1], None, 6.0), (None, 6.0))
        self.assertIsNone(guide.route("tractor_1"))

    def test_a_vehicle_beside_its_route_is_steered_back_onto_it(self):
        """Measured on the live Isaac farm before this existed: a tractor that
        had cut a corner drove on parallel to its route, 2 m to one side, into
        the end post of a vine row."""
        context, _ = farm_scene.load_farm(SCENE, "pilot6_grid")
        guide = farm_scene.WaypointGuide(context.routes)
        home = list(LAYOUT["tractors"][0]["home"])
        guide.next_point("tractor_1", home, GOAL, 6.0)
        points = guide.route("tractor_1")["points"]
        # the longest leg, entered 2 m to its left
        k = max(range(len(points) - 1), key=lambda i: math.dist(points[i], points[i + 1]))
        (ax, ay), (bx, by) = points[k], points[k + 1]
        length = math.dist((ax, ay), (bx, by))
        ux, uy = (bx - ax) / length, (by - ay) / length
        off = lambda x, y: abs((x - ax) * -uy + (y - ay) * ux)
        for index in range(1, k + 1):                           # get the guide onto that leg
            guide.next_point("tractor_1", points[index], GOAL, 6.0)
        x, y = ax + ux * 1.0 - uy * 2.0, ay + uy * 1.0 + ux * 2.0
        self.assertAlmostEqual(off(x, y), 2.0, places=6)
        for _ in range(int(min(length - 4.0, 14.0) / 0.25)):
            point, _radius = guide.next_point("tractor_1", (x, y), GOAL, 0.5)
            distance = math.hypot(point[0] - x, point[1] - y)
            x += (point[0] - x) / distance * 0.25
            y += (point[1] - y) / distance * 0.25
        self.assertLess(off(x, y), 0.4)

    def test_other_vehicles_are_routed_round(self):
        context, _ = farm_scene.load_farm(SCENE, "pilot6_grid")
        a, b, c = (t["home"] for t in LAYOUT["tractors"][:3])
        direct = context.routes.plan(c, a)
        around = context.routes.plan(c, a, avoid=[(b[0], b[1], VEHICLE["footprint_radius_m"])])
        self.assertTrue(around["ok"])
        self.assertGreater(around["length_m"], direct["length_m"])
        again = context.routes.plan(c, a)                       # the map itself is untouched
        self.assertEqual(direct, again)


if __name__ == "__main__":
    unittest.main()
