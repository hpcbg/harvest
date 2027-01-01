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
from harvest_integrations.farm.routes import RouteMap
from harvest_integrations.farm.vehicle import VEHICLE
from harvest_integrations.simulators import adapter as adapters
from harvest_integrations.simulators import mujoco_backend
from harvest_integrations.simulators.isaac import contract, farm_scene
from harvest_integrations.simulators.isaac.motion import SimEntity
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


class BayGeometryTests(unittest.TestCase):
    """How a charging bay is entered and left -- the parts that need no physics."""

    def adapter(self):
        adapter = mujoco_backend.MujocoAdapter()
        adapter.route_map = RouteMap(LAYOUT)
        adapter._bay = mujoco_backend.bay_geometry(LAYOUT)              # noqa: SLF001
        return adapter

    def tractor(self, pose, heading_deg, bay_id=None, task=False):
        ent = SimEntity(id="tractor_1", kind="tractor", pose=list(pose), heading_deg=heading_deg)
        if task:
            ent.activity_kind, ent.target = "task", [30.0, 62.0]
        elif bay_id:
            ent.activity_kind, ent.docked_charger = "charging", bay_id
            ent.target = list(mujoco_backend.bay_geometry(LAYOUT)[bay_id]["pad"])
        return ent

    def test_the_gate_is_in_front_of_the_pad_on_free_ground(self):
        bays = mujoco_backend.bay_geometry(LAYOUT)
        self.assertEqual(sorted(bays), sorted(b["id"] for b in LAYOUT["depot"]["bays"]))
        route_map = RouteMap(LAYOUT)
        for bay in bays.values():
            pad, gate = bay["pad"], bay["gate"]
            self.assertAlmostEqual(math.hypot(gate[0] - pad[0], gate[1] - pad[1]),
                                   mujoco_backend.BAY_APPROACH_M, places=6)
            # a tractor driving from the gate to the pad faces the way the bay does
            self.assertAlmostEqual(math.degrees(math.atan2(pad[1] - gate[1], pad[0] - gate[0])),
                                   bay["heading_deg"], places=6)
            self.assertTrue(route_map.free(gate) and route_map.free(pad))
            self.assertTrue(route_map.segment_free(gate, pad))

    def test_a_bay_is_measured_out_of_it_and_to_the_side(self):
        bay = mujoco_backend.bay_geometry(LAYOUT)["charger_1"]          # pad (84, 16), facing -90
        frame = mujoco_backend.MujocoAdapter._bay_frame                  # noqa: SLF001
        for pose, want in (((84.0, 16.0), (0.0, 0.0)), ((84.0, 19.0), (3.0, 0.0)),
                           ((84.0, 15.0), (-1.0, 0.0)), ((85.0, 16.0), (0.0, 1.0)),
                           ((83.0, 18.0), (2.0, -1.0))):
            out, side = frame(bay, pose)
            self.assertAlmostEqual(out, want[0], places=6, msg=str(pose))
            self.assertAlmostEqual(side, want[1], places=6, msg=str(pose))

    def test_a_route_to_a_bay_ends_with_the_straight_run_onto_the_pad(self):
        adapter = self.adapter()
        for bay_id, start, heading in (("charger_1", (140.0, 18.0), 180.0), ("charger_2", (78.0, 26.0), 90.0),
                                       ("charger_1", (30.0, 23.0), 0.0), ("charger_2", (98.0, 26.0), 90.0)):
            bay = adapter._bay[bay_id]                                   # noqa: SLF001
            plan = adapter._plan_for(self.tractor(start, heading, bay_id), [])   # noqa: SLF001
            self.assertTrue(plan["ok"], plan)
            self.assertEqual(plan["points"][-1], bay["pad"])
            self.assertEqual(plan["points"][-2], [round(v, 2) for v in bay["gate"]])
            self.assertEqual(plan["points"][0], [float(start[0]), float(start[1])])
            self.assertAlmostEqual(plan["length_m"], sum(
                math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(plan["points"], plan["points"][1:])),
                delta=0.05)

    def test_lined_up_with_its_pad_it_drives_straight_in(self):
        adapter = self.adapter()
        plan = adapter._plan_for(self.tractor((84.2, 18.5), -92.0, "charger_1"), [])   # noqa: SLF001
        self.assertEqual(plan["points"], [[84.2, 18.5], [84.0, 16.0]])
        # ... but beside the run, or facing away from the cabinet, it goes round by the gate
        for pose, heading in (((86.0, 17.0), -90.0), ((84.0, 18.0), 90.0)):
            plan = adapter._plan_for(self.tractor(pose, heading, "charger_1"), [])     # noqa: SLF001
            self.assertEqual(plan["points"][-2:], [[84.0, 20.5], [84.0, 16.0]], plan)

    def test_a_task_is_routed_as_before(self):
        adapter = self.adapter()
        ent = self.tractor((78.0, 26.0), 90.0, task=True)
        self.assertEqual(adapter._plan_for(ent, []),                     # noqa: SLF001
                         adapter.route_map.plan([78.0, 26.0], [30.0, 62.0]))

    def test_which_bay_a_tractor_stands_in(self):
        adapter = self.adapter()
        stood = adapter._bay_stood_in                                    # noqa: SLF001
        self.assertEqual(stood(self.tractor((84.0, 16.3), -90.0))["id"], "charger_1")
        self.assertEqual(stood(self.tractor((90.3, 17.5), -70.0))["id"], "charger_2")
        self.assertIsNone(stood(self.tractor((84.0, 16.3), 90.0)))       # facing the yard: drive out
        self.assertIsNone(stood(self.tractor((84.0, 20.5), -90.0)))      # at the gate: out already
        self.assertIsNone(stood(self.tractor((87.0, 16.0), -90.0)))      # between the bays
        self.assertIsNone(stood(self.tractor((78.0, 26.0), 90.0)))       # its parking place

    def test_speed_changes_within_the_vehicle_limits_and_through_a_stop(self):
        toward, dt = mujoco_backend.MujocoAdapter._toward, 0.005         # noqa: SLF001
        self.assertAlmostEqual(toward(0.0, 1.0, dt), VEHICLE["max_accel_mps2"] * dt)
        self.assertAlmostEqual(toward(1.0, 0.0, dt), 1.0 - VEHICLE["max_brake_mps2"] * dt)
        self.assertAlmostEqual(toward(0.0, -0.6, dt), -VEHICLE["max_accel_mps2"] * dt)
        self.assertAlmostEqual(toward(-0.6, 0.0, dt), -0.6 + VEHICLE["max_brake_mps2"] * dt)
        # forwards to backwards: it brakes to a stand first, it does not jump across
        v = 0.5
        for _ in range(1000):
            before, v = v, toward(v, -0.6, dt)
            self.assertLessEqual(abs(v - before), VEHICLE["max_brake_mps2"] * dt + 1e-12)
        self.assertAlmostEqual(v, -0.6)
        self.assertEqual(toward(0.3, 0.3, dt), 0.3)


class MujocoChargerTests(unittest.TestCase):
    """Approach, stay and departure at the charging bays, measured in a real
    headless MuJoCo run (tests/support/mujoco_charger_checks.py).  The numbers
    in the comments are what the same run measured before Phase 4B."""

    @classmethod
    def setUpClass(cls):
        python = _mujoco_python()
        if python is None:
            raise unittest.SkipTest("MuJoCo is not installed (set HARVEST_MUJOCO_PYTHON to an "
                                    "interpreter that has it to run the physics checks)")
        out = subprocess.run([python, "-m", "tests.support.mujoco_charger_checks"],
                             input=json.dumps(CFG, default=str), capture_output=True, text=True,
                             cwd=REPO, timeout=600,
                             env={**os.environ, "MUJOCO_GL": "disable", "DISPLAY": ""})
        if out.returncode != 0:
            raise AssertionError("the MuJoCo charger checks crashed:\n" + out.stderr[-3000:])
        cls.r = json.loads(out.stdout.strip().splitlines()[-1])

    def test_the_approach_that_ended_against_the_cabinet(self):
        story = self.r["after_trailer"]
        self.assertTrue(story["reached_task"])
        self.assertEqual(story["trailer_at_task"], "attached")
        a = story["approach"]
        self.assertTrue(a["docked"] and a["aligned"], a)
        self.assertLessEqual(a["offset_m"], a["tolerance_m"])
        self.assertLess(a["heading_error_deg"], 10.0)
        self.assertEqual(a["contact_samples"], 0)               # 1, with charger_1/cabinet
        self.assertEqual(a["contact_with"], [])
        self.assertGreater(a["min_gap_m"], 0.5)                 # -0.11: overlapping the cabinet
        self.assertEqual(a["blocked_samples"], 0)

    def test_it_parks_once_and_does_not_wander_about_the_pad(self):
        for name in ("after_trailer", "second_bay"):
            a = self.r[name]["approach"]
            self.assertTrue(a["docked"] and a["aligned"], (name, a))
            self.assertLessEqual(a["strayed_m"], mujoco_backend.CHARGER_HOLD_M, name)    # 1.44 m
            self.assertLess(a["turned_in_zone_deg"], 45.0, name)                          # 573 degrees
            self.assertLess(a["settle_after_arriving_s"], 5.0, name)                      # 33.5 s
            self.assertLess(a["speed_peak_in_zone_mps"], 1.5, name)
            self.assertEqual(a["contact_samples"], 0, name)
            self.assertGreater(a["min_gap_m"], 0.5, name)

    def test_charging_is_standing_still_on_the_pad(self):
        for name in ("after_trailer", "second_bay"):
            s = self.r[name]["stay"]
            self.assertTrue(s["docked"], (name, s))
            self.assertLess(s["moved_m"], 0.05, name)
            self.assertLess(s["speed_mps"], 0.02, name)
            self.assertLessEqual(s["offset_m"], mujoco_backend.CHARGER_TOLERANCE_M, name)

    def test_leaving_with_a_trailer_backs_out_before_it_couples(self):
        d = self.r["after_trailer"]["depart"]
        self.assertEqual(d["implement"], "trailer")
        self.assertTrue(d["left"], d)                           # never: trailer_no_room_to_couple
        self.assertEqual(d["blocked_samples"], 0, d["blocked_reasons"])    # 1343, for good
        self.assertFalse(d["blocked"])
        self.assertTrue(d["route_ok"])
        self.assertEqual(d["trailer"], "attached")
        self.assertEqual(d["contact_samples"], 0)
        self.assertEqual(d["contact_with"], [])
        # coupled out in the yard, with the trailer's length clear behind it ...
        self.assertGreater(d["coupled_at_m"], mujoco_backend.BAY_APPROACH_M - 1.0)
        self.assertGreater(d["coupled_gap_m"], 1.0)
        # ... the pair never nearer to cabinet or shed than the parked tractor was,
        self.assertGreater(d["min_gap_m"], 0.5)
        # ... and it never drove forwards, towards the cabinet, to get out.
        self.assertLessEqual(d["toward_cabinet_m"], 0.1)

    def test_leaving_with_a_mounted_tool(self):
        d = self.r["second_bay"]["depart"]
        self.assertEqual(d["implement"], "mower")
        self.assertTrue(d["left"], d)
        self.assertEqual(d["blocked_samples"], 0)
        self.assertEqual(d["contact_samples"], 0)
        self.assertGreater(d["min_gap_m"], 0.5)
        self.assertLessEqual(d["toward_cabinet_m"], 0.1)
        self.assertIsNone(d["trailer"])

    def test_a_day_that_begins_with_a_long_turn_is_not_called_blocked(self):
        f = self.r["first_turn"]
        self.assertGreater(f["turned_deg"], 90.0)               # longer than BLOCKED_AFTER_S of turning
        self.assertEqual(f["blocked_samples"], 0)               # 25


class MujocoChargingPolicyTests(unittest.TestCase):
    """The charging policy with real MuJoCo physics: the real policy, the real
    docking rules of the simulated devices and the real goal builder, in one
    loop with the engine (tests/support/mujoco_policy_checks.py).  HARVEST's
    scheduler is not in it (the MuJoCo interpreter lacks what it needs): whole
    farm days with it are in tests/test_charging_days.py, on the Lightweight
    engine."""

    @classmethod
    def setUpClass(cls):
        python = _mujoco_python()
        if python is None:
            raise unittest.SkipTest("MuJoCo is not installed (set HARVEST_MUJOCO_PYTHON to an "
                                    "interpreter that has it to run the physics checks)")
        out = subprocess.run([python, "-m", "tests.support.mujoco_policy_checks"],
                             input=json.dumps(CFG, default=str), capture_output=True, text=True,
                             cwd=REPO, timeout=600,
                             env={**os.environ, "MUJOCO_GL": "disable", "DISPLAY": ""})
        if out.returncode != 0:
            raise AssertionError("the MuJoCo policy checks crashed:\n" + out.stderr[-3000:])
        cls.r = json.loads(out.stdout.strip().splitlines()[-1])
        cls.q, cls.w = cls.r["queue"], cls.r["for_work"]

    def test_two_drive_into_their_bays_and_are_charged_where_they_stand(self):
        q = self.q
        self.assertTrue(q["both_docked"], q)
        self.assertEqual({(r["tractor"], r["charger"]) for r in q["requests"]},
                         {("tractor_1", "charger_1"), ("tractor_3", "charger_2")})
        for request in q["requests"]:
            # asked for only once the tractor stands on the pad ...
            self.assertLessEqual(request["metres"], mujoco_backend.CHARGER_HOLD_M, request)
            self.assertFalse(request["moving"], request)
        for docking in q["dockings"]:
            # ... and that is where the devices take it on, facing the cabinet.
            self.assertLessEqual(docking["metres"], self.r["arrive_radius_m"], docking)
            self.assertLess(docking["speed_mps"], 0.05, docking)
            self.assertLess(docking["heading_error_deg"], 10.0, docking)
        for tractor, moved in q["standing_while_charging_m"].items():
            self.assertLess(moved, 0.05, tractor)

    def test_the_third_waits_where_it_is_and_is_not_charged(self):
        w = self.q["waiting"]
        self.assertEqual((w["state"], w["queue"], w["docked"]), ("queued", ["tractor_2"], False))
        self.assertLess(w["moved_m"], 0.5)
        self.assertEqual(w["goal"]["state"], "queued")
        self.assertIsNone(w["goal"]["charger"])

    def test_a_charger_is_handed_over_without_two_tractors_in_one_bay(self):
        h = self.q["hand_over"]
        self.assertTrue(h["done"], h)
        self.assertEqual(h["bay_exits"], 1, "it backed out of the bay")
        self.assertLessEqual(h["toward_cabinet_m"], 0.1)
        # The bay is given to the next tractor only when the first has left it ...
        self.assertGreaterEqual(h["kept_when_1_was_m"], self.r["clear_radius_m"])
        self.assertGreater(h["kept_for_2_s"], h["release_s"])
        docking, = h["docking"]
        self.assertEqual((docking["tractor"], docking["charger"]), ("tractor_2", "charger_1"))
        self.assertLessEqual(docking["metres"], self.r["arrive_radius_m"])
        self.assertLess(docking["heading_error_deg"], 10.0)
        # ... which parks at its place and stays there.
        self.assertLessEqual(h["parked_m"], h["hold_m"])
        for tractor, moved in h["standing_after_m"].items():
            self.assertLess(moved, 0.05, tractor)
        kinds = [(tractor, event) for tractor, event, _charger in h["events"]]
        self.assertLess(kinds.index(("tractor_1", "yields")), kinds.index(("tractor_2", "returning")))

    def test_nobody_touches_anything_on_the_way(self):
        for tractor, m in self.q["all"].items():
            self.assertEqual((m["contact_samples"], m["contact_with"]), (0, []), tractor)
            self.assertEqual((m["blocked_samples"], m["blocked_reasons"]), (0, []), tractor)
            self.assertGreater(m["min_gap_m"], 0.5, tractor)
        apart, first, second, _when = self.q["closest_pair_m"]
        self.assertGreater(apart, 2 * self.q["footprint_radius_m"], (first, second))

    def test_the_policy_ends_a_charge_for_a_trailer_task_and_the_tractor_gets_away(self):
        w = self.w
        self.assertTrue(w["docked"])
        leave = w["leave"]
        self.assertEqual(leave["implement"], "trailer")
        self.assertEqual([r["tractor"] for r in leave["releases"]], ["tractor_3"])
        self.assertEqual(leave["events"][-1][1:], ["released_for_work", "ends its charge for task_003"])
        self.assertLessEqual(leave["undocked_s"], 3.0)
        self.assertTrue(leave["left"], leave)                   # the stuck departure, before 4B
        self.assertEqual((leave["blocked_samples"], leave["blocked"]), (0, False))
        self.assertEqual(leave["trailer"], "attached")
        self.assertGreater(leave["coupled_at_m"], leave["bay_approach_m"] - 1.0)
        self.assertLessEqual(leave["toward_cabinet_m"], 0.1)
        self.assertTrue(leave["route_ok"])
        m = w["tractor"]
        self.assertEqual((m["contact_samples"], m["contact_with"]), (0, []))
        self.assertGreater(m["min_gap_m"], 0.5)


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

    def test_a_launch_of_isaac_sim_is_matched_like_any_other(self):
        """Its bridge hands the launch id on (harvest-sim/1.3)."""
        for process in ("starting", "running"):
            live = simstate.expectation({"process": process, "managed": True, "engine": "isaac",
                                         "launch_id": "L8"})
            self.assertEqual((live["engine"], live["launch_id"], live["session"]),
                             ("isaac", "L8", "launch:L8"))
        self.assertIsNone(simstate.expectation({"process": "external", "session_id": "s"})
                          ["launch_id"], "one started by hand has no launch to name")

    def isaac(self, process, seq, launch=None):
        return {"kind": "isaac", "tractors": {"tractor_1": {"pose": [seq, 0]}}, "seq": seq,
                "session_id": process, **({"launch_id": launch} if launch else {})}

    def test_a_relaunched_isaac_is_another_launch(self):
        store = simstate.SimStateStore()
        first = simstate.expectation({"process": "running", "managed": True, "engine": "isaac",
                                      "launch_id": "L1"})
        second = {**first, "launch_id": "L2", "session": "launch:L2"}
        self.assertEqual(store.check(self.isaac("p1", 40, "L1"), first, True), (True, None))
        self.assertEqual(store.check(self.isaac("p1", 41, "L1"), second, True),
                         (False, "stale_session"))
        self.assertEqual(store.check(self.isaac("p2", 1, "L2"), second, True), (True, None),
                         "the new one counts from its own beginning")
        self.assertEqual(store.check(self.isaac("p1", 42, "L1"), second, True),
                         (False, "stale_session"))
        self.assertEqual(store.document(second, True)["entities"]["tractor_1"]["pose"], [1.0, 0.0])

    def test_a_simulator_started_by_hand_is_told_from_the_one_before_it(self):
        """Nothing names its launch; its process does."""
        store = simstate.SimStateStore()
        external = simstate.expectation({"process": "external", "session_id": "s"})
        self.assertEqual(store.check(self.isaac("p1", 500), external, True), (True, None))
        self.assertEqual(store.check(self.isaac("p2", 1), external, True), (True, None),
                         "restarted: not locked out by the count of the one before")
        self.assertEqual(store.check(self.isaac("p1", 501), external, True),
                         (False, "stale_session"), "what the first still sends was held up")
        self.assertEqual(store.check(self.isaac("p2", 2), external, True), (True, None))
        self.assertEqual(store.check(self.isaac("p2", 2), external, True), (False, "out_of_order"))

    def test_without_a_controller_a_restarted_simulator_is_heard_again(self):
        store = simstate.SimStateStore()
        stub = {"kind": "stub", "tractors": {"tractor_1": {"pose": [0, 0]}}}
        self.assertEqual(store.check({**stub, "session_id": "a", "seq": 900}, None, False),
                         (True, None))
        self.assertEqual(store.check({**stub, "session_id": "b", "seq": 1}, None, False),
                         (True, None))
        self.assertEqual(store.check({**stub, "session_id": "a", "seq": 901}, None, False),
                         (False, "stale_session"))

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
