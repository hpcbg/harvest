"""The towed bin trailer: the constrained single-axle model, tow-path planning,
and what each CPU engine reports.

Sign convention under test: hitch angle = tractor heading - trailer yaw, so it
is POSITIVE in a left turn driven forwards.

Tolerances, by backend:

* constrained model (Lightweight, and Isaac's kinematic vehicles): the model is
  exact up to integration error -- eye-to-axle distance within 2 mm, steady
  angle within 0.5 deg of the closed form, side slip below 1 mm per step;
* MuJoCo physics: a hinge and rolling wheels with soft contacts -- hitch
  separation below 3 cm and side slip below 1 % of the distance travelled.
"""
from __future__ import annotations

import json
import math
import os
import subprocess
import unittest
import xml.etree.ElementTree as ET

from harvest_integrations import simstate
from harvest_integrations.farm import inventory, trailer as T
from harvest_integrations.farm.routes import RouteMap
from harvest_integrations.farm.vehicle import IMPLEMENTS, TRAILER, VEHICLE
from harvest_integrations.simulators import adapter as adapters
from harvest_integrations.simulators import mujoco_backend
from harvest_integrations.simulators.isaac import contract
from tests.test_sim_engines import CFG, FINGERPRINT, LAYOUT, REPO, SCENE, _mujoco_python

LIMIT = float(TRAILER["max_hitch_angle_deg"])
L = float(TRAILER["hitch_to_axle_m"])
DT = 0.05


class Rig:
    """A tractor reference point driven by (speed, yaw rate); the trailer follows."""

    def __init__(self, heading_deg=0.0, pose=(50.0, 50.0)):
        self.x, self.y = pose
        self.h = math.radians(heading_deg)
        self.state = T.attach([self.x, self.y], heading_deg)
        self.angles = []
        self.worst_axle_error = 0.0

    @property
    def heading_deg(self):
        return math.degrees(self.h)                             # unwrapped on purpose

    def drive(self, speed, yaw_rate_dps, seconds, wrap=False):
        for _ in range(int(round(seconds / DT))):
            self.h += math.radians(yaw_rate_dps) * DT
            self.x += speed * math.cos(self.h) * DT
            self.y += speed * math.sin(self.h) * DT
            heading = self.heading_deg
            if wrap:
                heading = (heading + 180.0) % 360.0 - 180.0
            T.step(self.state, [self.x, self.y], heading)
            self.angles.append(self.state.hitch_angle_deg(heading))
            hx, hy = T.hitch_point([self.x, self.y], heading)
            ax, ay = self.state.axle
            self.worst_axle_error = max(self.worst_axle_error, abs(math.hypot(hx - ax, hy - ay) - L),
                                        math.hypot(hx - self.state.hitch[0], hy - self.state.hitch[1]))
        return self.angles[-1]

    @property
    def angle(self):
        return self.state.hitch_angle_deg(self.heading_deg)


def circle_rate(speed, radius):
    return math.degrees(speed / radius)


class TestGeometryIsDeclared(unittest.TestCase):
    def test_trailer_dimensions_are_explicit_and_consistent(self):
        for key in ("tow_pin_local", "drawbar_eye_local", "drawbar_length_m", "hitch_to_axle_m",
                    "axle_local", "wheel_radius_m", "track_m", "width_m", "max_hitch_angle_deg",
                    "min_turn_radius_m", "tractor_hitch_offset_m"):
            self.assertIn(key, TRAILER)
        self.assertEqual((IMPLEMENTS["trailer"]["size"], IMPLEMENTS["trailer"]["mount"]),
                         ([2.45, 1.6, 1.12], "towed"))
        self.assertAlmostEqual(-TRAILER["axle_local"][0], TRAILER["hitch_to_axle_m"])
        self.assertAlmostEqual(TRAILER["axle_local"][2], TRAILER["wheel_radius_m"])
        self.assertAlmostEqual(-TRAILER["tow_pin_local"][0], TRAILER["tractor_hitch_offset_m"])
        self.assertAlmostEqual(TRAILER["tow_pin_local"][0], VEHICLE["hitch_rear_local"][0])
        self.assertLess(TRAILER["track_m"], TRAILER["width_m"])
        self.assertLess(0, TRAILER["max_hitch_angle_deg"])
        self.assertLess(TRAILER["max_hitch_angle_deg"], 90)

    def test_mounted_tools_are_not_towed(self):
        towed = [name for name, spec in IMPLEMENTS.items() if spec.get("mount") == "towed"]
        self.assertEqual(towed, ["trailer"])
        for name in ("mower", "platform"):
            self.assertIn(IMPLEMENTS[name]["mount"], ("rear", "deck"))

    def test_the_minimum_radius_keeps_the_trailer_inside_its_limit(self):
        steady = T.steady_hitch_angle_deg(TRAILER["min_turn_radius_m"])
        self.assertIsNotNone(steady)
        self.assertLess(steady, LIMIT)
        self.assertAlmostEqual(steady, 43.15, delta=0.1)
        self.assertIsNone(T.steady_hitch_angle_deg(0.0))        # a pivot on the spot: no steady state
        self.assertIsNone(T.steady_hitch_angle_deg(0.5))


class TestConstrainedModel(unittest.TestCase):
    def test_attach_is_straight_behind_the_offset_hitch(self):
        state = T.attach([10.0, 20.0], 90.0)
        self.assertAlmostEqual(state.hitch[0], 10.0, places=9)
        self.assertAlmostEqual(state.hitch[1], 20.0 - TRAILER["tractor_hitch_offset_m"], places=9)
        self.assertAlmostEqual(state.axle[1], state.hitch[1] - L, places=9)
        self.assertAlmostEqual(state.hitch_angle_deg(90.0), 0.0, places=9)

    def test_straight_travel_keeps_the_angle_at_zero(self):
        for heading in (0.0, 37.0, 180.0, -135.0):
            rig = Rig(heading)
            rig.drive(1.5, 0.0, 20.0)
            with self.subTest(heading=heading):
                self.assertLess(max(abs(a) for a in rig.angles), 1e-6)
                self.assertLess(rig.worst_axle_error, 0.002)
                self.assertAlmostEqual(rig.state.travelled_m, 30.0, delta=0.01)

    def test_left_is_positive_right_is_negative_and_they_mirror(self):
        left, right = Rig(), Rig()
        rate = circle_rate(1.0, 6.0)
        a = left.drive(1.0, +rate, 8.0)
        b = right.drive(1.0, -rate, 8.0)
        self.assertGreater(a, 5.0)
        self.assertLess(b, -5.0)
        self.assertAlmostEqual(a, -b, delta=1e-6)
        for x, y in zip(left.angles, right.angles):
            self.assertAlmostEqual(x, -y, delta=1e-6)

    def test_steady_circle_matches_the_closed_form(self):
        for radius in (4.0, 6.0, 12.0):
            rig = Rig()
            rig.drive(1.0, circle_rate(1.0, radius), 60.0)
            with self.subTest(radius=radius):
                self.assertAlmostEqual(rig.angle, T.steady_hitch_angle_deg(radius), delta=0.5)
                self.assertFalse(rig.state.at_limit)
                self.assertLess(rig.worst_axle_error, 0.002)
                self.assertLess(rig.state.max_slip_m, 0.001)    # the no-side-slip constraint

    def test_s_turn_changes_sign_and_stays_continuous(self):
        rig = Rig()
        rate = circle_rate(1.2, 6.0)
        rig.drive(1.2, +rate, 6.0)
        first = rig.angle
        rig.drive(1.2, -rate, 12.0)
        second = rig.angle
        self.assertGreater(first, 5.0)
        self.assertLess(second, -5.0)
        steps = [abs(b - a) for a, b in zip(rig.angles, rig.angles[1:])]
        self.assertLess(max(steps), 3.0)                        # deg per 50 ms: no jump
        self.assertLess(rig.worst_axle_error, 0.002)

    def test_straightens_after_forward_travel(self):
        rig = Rig()
        rig.drive(1.0, circle_rate(1.0, 5.0), 10.0)
        self.assertGreater(abs(rig.angle), 20.0)
        rig.drive(1.5, 0.0, 12.0)
        self.assertLess(abs(rig.angle), 0.5)
        later = [abs(a) for a in rig.angles[-200:]]
        self.assertEqual(later, sorted(later, reverse=True))    # decays, never rings

    def test_no_jump_when_the_heading_wraps(self):
        # a full circle to the left starting at 170 deg: the reported heading
        # wraps from +180 to -180 twice; the hitch angle must not notice.
        rig = Rig(170.0)
        rig.drive(1.0, circle_rate(1.0, 6.0), 45.0, wrap=True)
        steps = [abs(b - a) for a, b in zip(rig.angles, rig.angles[1:])]
        self.assertLess(max(steps), 1.0)
        self.assertTrue(all(-LIMIT <= a <= LIMIT for a in rig.angles))
        self.assertAlmostEqual(rig.angles[-1], T.steady_hitch_angle_deg(6.0), delta=0.5)
        self.assertGreater(abs(rig.heading_deg - 170.0), 360.0)  # it really went round
        self.assertTrue(-180.0 <= rig.state.yaw_deg <= 180.0)

    def test_stopping_changes_nothing(self):
        rig = Rig()
        rig.drive(1.0, circle_rate(1.0, 6.0), 5.0)
        before = (list(rig.state.hitch), rig.state.yaw_rad, rig.state.spin_left_rad,
                  rig.state.spin_right_rad, rig.state.travelled_m)
        rig.drive(0.0, 0.0, 5.0)
        after = (list(rig.state.hitch), rig.state.yaw_rad, rig.state.spin_left_rad,
                 rig.state.spin_right_rad, rig.state.travelled_m)
        self.assertEqual(before, after)
        self.assertEqual(rig.state.last_slip_m, 0.0)

    def test_reversing_is_integrated_backwards_without_a_discontinuity(self):
        rig = Rig()
        rig.drive(1.0, 0.0, 3.0)
        start = len(rig.angles)
        rig.drive(-0.5, 2.0, 4.0)                               # backing with a slight turn
        back = rig.angles[start:]
        steps = [abs(b - a) for a, b in zip(rig.angles[start - 1:], back)]
        self.assertLess(max(steps), 1.0)
        self.assertLess(rig.worst_axle_error, 0.002)
        self.assertLess(rig.state.travelled_m, 3.0)             # the axle really rolled back
        self.assertNotEqual(back[-1], 0.0)
        # backing a trailer is unstable: a small angle grows rather than decays
        rig.drive(-0.5, 0.0, 4.0)
        self.assertGreater(abs(rig.angles[-1]), abs(back[-1]))

    def test_reverse_exactly_undoes_forward_on_a_straight(self):
        rig = Rig(30.0)
        rig.drive(1.0, 0.0, 4.0)
        rig.drive(-1.0, 0.0, 4.0)
        self.assertAlmostEqual(rig.state.travelled_m, 0.0, delta=1e-6)
        self.assertAlmostEqual(rig.state.spin_left_rad, 0.0, delta=1e-5)
        self.assertAlmostEqual(rig.angle, 0.0, delta=1e-6)

    def test_wheel_spin_comes_from_travel(self):
        rig = Rig()
        rig.drive(1.0, 0.0, 10.0)
        expected = 10.0 / TRAILER["wheel_radius_m"]
        self.assertAlmostEqual(rig.state.spin_left_rad, expected, delta=0.01)
        self.assertAlmostEqual(rig.state.spin_right_rad, expected, delta=0.01)
        turn = Rig()
        turn.drive(1.0, circle_rate(1.0, 6.0), 20.0)            # left: the right wheel is outside
        self.assertGreater(turn.state.spin_right_rad, turn.state.spin_left_rad)

    def test_fold_limit_clamps_and_says_so(self):
        rig = Rig()
        rig.drive(0.0, 40.0, 3.0)                               # a pivot on the spot: 120 deg
        self.assertTrue(rig.state.at_limit)
        self.assertLessEqual(max(abs(a) for a in rig.angles), LIMIT + 1e-6)
        self.assertAlmostEqual(abs(rig.angle), LIMIT, delta=1e-6)
        self.assertLess(rig.worst_axle_error, 0.002)            # clamped, not torn off
        block = T.telemetry(rig.state, [rig.x, rig.y], rig.heading_deg)
        self.assertTrue(block["at_limit"])

    def test_big_steps_are_substepped_and_bounded(self):
        state = T.attach([0.0, 0.0], 0.0)
        T.step(state, [1.0, 0.0], 0.0)
        self.assertEqual(state.last_substeps, math.ceil(1.0 / T.SUBSTEP_M))
        T.step(state, [500.0, 0.0], 0.0)
        self.assertEqual(state.last_substeps, T.MAX_SUBSTEPS)
        self.assertAlmostEqual(math.hypot(state.hitch[0] - state.axle[0],
                                          state.hitch[1] - state.axle[1]), L, places=9)

    def test_reattach_resets_the_state(self):
        rig = Rig()
        rig.drive(1.0, circle_rate(1.0, 5.0), 10.0)
        fresh = T.attach([rig.x, rig.y], rig.heading_deg)
        self.assertAlmostEqual(fresh.hitch_angle_deg(rig.heading_deg), 0.0, places=6)
        self.assertEqual((fresh.spin_left_rad, fresh.travelled_m, fresh.at_limit, fresh.max_slip_m),
                         (0.0, 0.0, False, 0.0))


class TestTelemetryBlock(unittest.TestCase):
    def test_attached_block(self):
        rig = Rig()
        rig.drive(1.0, circle_rate(1.0, 6.0), 6.0)
        block = T.telemetry(rig.state, [rig.x, rig.y], rig.heading_deg, timestamp=12.5)
        self.assertEqual(block["schema"], "harvest-trailer/1")
        self.assertEqual((block["implement"], block["attachment"], block["source"]),
                         ("trailer", "attached", "constrained_model"))
        self.assertEqual(block["ts"], 12.5)
        self.assertGreater(block["hitch_angle_deg"], 0)
        self.assertAlmostEqual(math.hypot(block["hitch"][0] - block["axle"][0],
                                          block["hitch"][1] - block["axle"][1]), L, delta=0.002)
        self.assertEqual(len(block["wheel_spin_rad"]), 2)
        self.assertEqual(set(block), set(simstate._TRAILER_KEYS))          # noqa: SLF001

    def test_detached_and_aligning_blocks_carry_no_pose(self):
        for attachment in ("detached", "aligning"):
            block = T.telemetry(None, [0, 0], 0.0, attachment=attachment, reason="why")
            self.assertEqual((block["attachment"], block["reason"]), (attachment, "why"))
            self.assertNotIn("hitch_angle_deg", block)
            self.assertNotIn("axle", block)
        self.assertEqual(T.ATTACH_STATES, ("attached", "aligning", "detached"))


class TestTowPathPlanning(unittest.TestCase):
    shapes = inventory.collision_shapes(LAYOUT)

    def test_a_gentle_route_is_drivable_and_never_pivots(self):
        path = T.plan_tow_path([[0, 0], [30, 0], [30, 30]], 0.0)
        self.assertTrue(path.ok)
        self.assertIsNone(path.reason)
        self.assertGreater(path.max_hitch_angle_deg, 10.0)
        self.assertLess(path.max_hitch_angle_deg, LIMIT)
        self.assertEqual(path.min_radius_m, TRAILER["min_turn_radius_m"])
        # heading changes gradually: at most spacing / R per sample
        worst = 0.0
        for a, b in zip(path.points, path.points[1:]):
            turn = abs((b[2] - a[2] + 180.0) % 360.0 - 180.0)
            dist = math.hypot(b[0] - a[0], b[1] - a[1])
            self.assertGreater(dist, 0.0)                       # it moves at every sample
            worst = max(worst, math.radians(turn) / dist)
        self.assertLessEqual(worst, 1.0 / TRAILER["min_turn_radius_m"] + 0.02)
        self.assertLess(math.hypot(path.points[-1][0] - 30, path.points[-1][1] - 30), 0.6)

    def test_mirrored_routes_fold_the_same_amount(self):
        left = T.plan_tow_path([[0, 0], [20, 0], [20, 20]], 0.0)
        right = T.plan_tow_path([[0, 0], [20, 0], [20, -20]], 0.0)
        self.assertTrue(left.ok and right.ok)
        self.assertAlmostEqual(left.max_hitch_angle_deg, right.max_hitch_angle_deg, delta=0.05)

    def test_a_narrow_turn_is_refused_with_a_reason(self):
        # the goal is right beside the start, behind the tractor: no arc of 4 m reaches it
        path = T.plan_tow_path([[0, 0], [0.6, 1.2]], 180.0)
        self.assertFalse(path.ok)
        self.assertIn(path.reason, ("trailer_turn_too_tight", "trailer_fold_limit"))
        self.assertIn(path.reason, T.REASONS)
        # a hairpin between two walls 3 m apart
        walls = [{"id": "wall_a", "type": "box", "pos": [10, 3.0, 1], "size": [30, 0.4, 2]},
                 {"id": "wall_b", "type": "box", "pos": [10, -3.0, 1], "size": [30, 0.4, 2]}]
        hairpin = T.plan_tow_path([[0, 0], [12, 0], [12, 1.0], [0, 1.0]], 0.0, shapes=walls)
        self.assertFalse(hairpin.ok)
        self.assertIn(hairpin.reason, T.REASONS)
        self.assertIsNotNone(hairpin.where)

    def test_an_obstacle_on_the_path_is_no_clearance_and_names_it(self):
        post = [{"id": "row_x/post_3", "type": "cylinder", "pos": [10.0, 0.4, 1.0],
                 "size": [0.1, 2.0], "radius": 0.1}]
        path = T.plan_tow_path([[0, 0], [20, 0]], 0.0, shapes=post)
        self.assertEqual((path.ok, path.reason), (False, "trailer_no_clearance"))
        self.assertEqual(path.nearest_obstacle, "row_x/post_3")
        self.assertLess(path.where[0], 10.0)
        clear = [{**post[0], "pos": [10.0, 2.5, 1.0]}]
        passed = T.plan_tow_path([[0, 0], [20, 0]], 0.0, shapes=clear)
        self.assertTrue(passed.ok)
        self.assertGreater(passed.min_clearance_m, 0.10)
        self.assertLess(passed.min_clearance_m, 2.0)

    def test_arriving_inside_the_work_radius_is_enough(self):
        wall = [{"id": "wall", "type": "box", "pos": [20.5, 0, 1], "size": [0.4, 30, 2]}]
        self.assertFalse(T.plan_tow_path([[0, 0], [20, 0]], 0.0, shapes=wall).ok)
        path = T.plan_tow_path([[0, 0], [20, 0]], 0.0, shapes=wall, goal=[20, 0], arrive_radius_m=6.0)
        self.assertTrue(path.ok)
        self.assertLess(path.points[-1][0], 20.0)
        self.assertLessEqual(math.hypot(path.points[-1][0] - 20, path.points[-1][1]), 6.0)

    def test_clearance_and_footprint(self):
        alone = T.footprint_circles([50, 50], 0.0)
        pair = T.footprint_circles([50, 50], 0.0, trailer_yaw_deg=0.0)
        self.assertEqual(len(pair), len(alone) + 2)
        self.assertLess(min(c[0] for c in pair), min(c[0] for c in alone))     # the trailer is behind
        post = [{"id": "p", "type": "cylinder", "pos": [50.0, 52.0, 1], "size": [0.1, 2], "radius": 0.1}]
        gap, who = T.clearance(alone, post)
        self.assertEqual(who, "p")
        self.assertAlmostEqual(gap, 2.0 - 0.1 - (VEHICLE["width_m"] / 2 + 0.08), places=6)
        inside, _ = T.clearance(alone, [{**post[0], "pos": [50.0, 50.2, 1]}])
        self.assertLess(inside, 0.0)

    def test_tractor_and_trailer_clear_the_vine_posts_in_a_lane(self):
        # along the middle of a lane between two real vine rows
        rows = sorted((r for r in LAYOUT["rows"] if r["parcel"] == LAYOUT["rows"][0]["parcel"]),
                      key=lambda r: r["y"])
        y = (rows[0]["y"] + rows[1]["y"]) / 2.0
        x0, x1 = rows[0]["x0"] + 3.0, rows[0]["x1"] - 3.0
        path = T.plan_tow_path([[x0, y], [x1, y]], 0.0, shapes=self.shapes)
        self.assertTrue(path.ok, path.summary())
        self.assertGreater(path.min_clearance_m, 0.10)
        self.assertLess(path.max_hitch_angle_deg, 1.0)

    def test_real_routes_from_the_depot_are_drivable(self):
        maps = {0.0: RouteMap(LAYOUT)}

        def plan_from(start, goal):
            def plan(clearance):
                if clearance not in maps:
                    maps[clearance] = RouteMap(LAYOUT, clearance_m=clearance)
                return maps[clearance].plan(start, goal)
            return plan

        for goal in ([130.0, 72.0], [145.0, 18.0]):
            route = maps[0.0].plan([78.0, 26.0], goal)["points"]
            heading = math.degrees(math.atan2(route[1][1] - route[0][1], route[1][0] - route[0][0]))
            path, used = T.plan_with_replans(plan_from([78.0, 26.0], goal), heading,
                                             shapes=self.shapes, goal=goal, arrive_radius_m=6.0)
            with self.subTest(goal=goal):
                self.assertTrue(path.ok, path.summary())
                self.assertTrue(used.get("ok"))
                self.assertLess(path.max_hitch_angle_deg, LIMIT)
                self.assertGreaterEqual(path.min_clearance_m, 0.10)

    def test_replanning_tries_wider_routes_and_reports_the_last_failure(self):
        asked = []
        post = [{"id": "post", "type": "cylinder", "pos": [10.0, 0.0, 1], "size": [0.1, 2], "radius": 0.1}]

        def plan(clearance):
            asked.append(clearance)
            if clearance < 3.0:
                return {"ok": True, "points": [[0, 0], [20, 0]]}                 # through the post
            return {"ok": True, "points": [[0, 0], [5, 4], [15, 4], [20, 0]]}    # around it

        path, route = T.plan_with_replans(plan, 0.0, shapes=post)
        self.assertEqual(asked, [0.0, 2.4, 3.2])
        self.assertTrue(path.ok)
        self.assertEqual(len(route["points"]), 4)
        failed, _ = T.plan_with_replans(lambda c: {"ok": True, "points": [[0, 0], [20, 0]]}, 0.0,
                                        shapes=post)
        self.assertEqual((failed.ok, failed.reason), (False, "trailer_no_clearance"))
        none, _ = T.plan_with_replans(lambda c: {"ok": False, "points": []}, 0.0, shapes=post)
        self.assertFalse(none.ok)
        self.assertIn(none.reason, T.REASONS)


def command(target, implement, tid="tractor_1", radius=6.0, seconds=1.0):
    return {"scene_fingerprint": FINGERPRINT, "chargers": {}, "goals": {tid: {
        "target": list(target), "task_id": "task_x", "activity": "task", "work_radius_m": radius,
        "work_seconds": seconds, "implement": implement}}}


class TestLightweightEngine(unittest.TestCase):
    def setUp(self):
        self.engine = adapters.create("lightweight")
        self.engine.start(LAYOUT, SCENE, FINGERPRINT)

    def run_until(self, done, tid="tractor_1", steps=1500):
        rows = []
        for _ in range(steps):
            self.engine.step(0.1)
            rows.append(self.engine.entities()[tid])
            if done(rows[-1]):
                break
        return rows

    def test_a_trailer_task_articulates_and_arrives(self):
        self.engine.apply_command(command([130.0, 72.0], "trailer"))
        rows = self.run_until(lambda r: r["at_task"])
        last = rows[-1]
        self.assertTrue(last["at_task"])
        self.assertFalse(last["blocked"])
        self.assertEqual(last["implement"], "trailer")
        blocks = [r["trailer"] for r in rows if (r.get("trailer") or {}).get("attachment") == "attached"]
        self.assertGreater(len(blocks), 100)
        angles = [b["hitch_angle_deg"] for b in blocks]
        self.assertLess(min(angles), -10.0)                     # a right turn on this route
        self.assertGreater(max(angles), 5.0)                    # and a left one
        self.assertLess(max(abs(a) for a in angles), LIMIT)
        self.assertLess(abs(angles[-1]), abs(min(angles)))      # straightening on the way in
        for row, block in zip(rows[-len(blocks):], blocks):
            self.assertEqual((block["schema"], block["source"]), ("harvest-trailer/1", "constrained_model"))
            self.assertFalse(block["at_limit"])
            self.assertEqual(block["ts"], row["state_ts"])      # same step as the pose
            hitch = T.hitch_point(row["pose"], row["heading_deg"])
            # the published hitch is the tractor's own pin (values are rounded to mm / 0.01 deg)
            self.assertLess(math.hypot(hitch[0] - block["hitch"][0], hitch[1] - block["hitch"][1]), 0.01)
            self.assertAlmostEqual(math.hypot(block["hitch"][0] - block["axle"][0],
                                              block["hitch"][1] - block["axle"][1]), L, delta=0.002)
        # continuity: no teleporting trailer between steps (2.2 m/s * 0.1 s, plus swing)
        for a, b in zip(blocks, blocks[1:]):
            self.assertLess(math.hypot(a["axle"][0] - b["axle"][0], a["axle"][1] - b["axle"][1]), 0.35)
            self.assertLess(abs(a["hitch_angle_deg"] - b["hitch_angle_deg"]), 8.0)
        # wheel rotation is driven by travel
        self.assertGreater(blocks[-1]["wheel_spin_rad"][0], 50.0)
        tow = self.engine.routes()["tractor_1"].get("tow") or {}
        self.assertTrue(tow.get("ok"))
        self.assertIn("trailer", json.dumps(self.engine.capabilities()).lower())

    def test_towing_never_pivots_on_the_spot(self):
        self.engine.apply_command(command([130.0, 72.0], "trailer"))
        rows = self.run_until(lambda r: r["at_task"])
        attached = [r for r in rows if (r.get("trailer") or {}).get("attachment") == "attached"]
        for a, b in zip(attached, attached[1:]):
            turn = abs((b["heading_deg"] - a["heading_deg"] + 180.0) % 360.0 - 180.0)
            moved = math.hypot(b["pose"][0] - a["pose"][0], b["pose"][1] - a["pose"][1])
            if turn > 1.0:
                self.assertGreater(moved, 0.02, "the heading changed while the pair stood still")
        speeds = [r["speed_mps"] for r in attached]
        self.assertLessEqual(max(speeds), TRAILER["tow_speed_mps"] + 0.05)

    def test_mirrored_goals_give_opposite_signs(self):
        # tractor_2 stands at x=88; goals east and west of it along the yard
        home = self.engine.entities()["tractor_2"]["pose"]
        peaks = {}
        for side, dx in (("east", 35.0), ("west", -35.0)):
            engine = adapters.create("lightweight")
            engine.start(LAYOUT, SCENE, FINGERPRINT)
            engine.apply_command(command([home[0] + dx, home[1] + 20.0], "trailer", tid="tractor_2"))
            angles = []
            for _ in range(600):
                engine.step(0.1)
                block = engine.entities()["tractor_2"].get("trailer") or {}
                if block.get("attachment") == "attached":
                    angles.append(block["hitch_angle_deg"])
            peaks[side] = max(angles, key=abs)
        self.assertGreater(abs(peaks["east"]), 3.0)
        self.assertGreater(abs(peaks["west"]), 3.0)
        self.assertLess(peaks["east"] * peaks["west"], 0.0, peaks)

    def test_blocked_is_never_complete_and_says_why(self):
        cases = {"trailer_turn_too_tight": [110.0, 32.0], "trailer_no_clearance": [70.0, 30.0]}
        for reason, target in cases.items():
            engine = adapters.create("lightweight")
            engine.start(LAYOUT, SCENE, FINGERPRINT)
            engine.apply_command(command(target, "trailer", radius=1.0))
            start = engine.entities()["tractor_1"]["pose"]
            row = None
            for _ in range(400):
                engine.step(0.1)
                row = engine.entities()["tractor_1"]
                self.assertFalse(row["at_task"])
                self.assertFalse(row["task_complete"])
            with self.subTest(reason=reason):
                self.assertTrue(row["blocked"])
                self.assertEqual(row["blocked_reason"], reason)
                self.assertIn(row["blocked_reason"], T.REASONS)
                self.assertFalse(row["moving"])
                self.assertEqual(row["task_progress_pct"] or 0, 0)
                self.assertLess(math.hypot(row["pose"][0] - start[0], row["pose"][1] - start[1]), 0.5)
                self.assertEqual(row["trailer"]["reason"], reason)
                # the same goal WITHOUT a trailer is driven to: it is the trailer that blocks
                engine.apply_command(command(target, None, radius=1.0))
                for _ in range(600):
                    engine.step(0.1)
                row = engine.entities()["tractor_1"]
                # (it ends as near as the farm's tracks go, and says that too)
                self.assertEqual(row["blocked_reason"], "goal_out_of_reach")
                self.assertFalse(row["at_task"])
                self.assertIsNone(row["trailer"])
                self.assertLess(row["distance_to_target_m"], 3.0)

    def test_consecutive_trailer_tasks_without_uncoupling(self):
        engine = adapters.create("lightweight")
        engine.start(LAYOUT, SCENE, FINGERPRINT)
        for target in ([130.0, 72.0], [145.0, 18.0], [30.0, 62.0]):
            engine.apply_command(command(target, "trailer", tid="tractor_3"))
            for _ in range(2600):
                engine.step(0.1)
                row = engine.entities()["tractor_3"]
                if row["at_task"] or row["blocked"]:
                    break
            self.assertTrue(row["at_task"], (target, row["blocked_reason"]))
            self.assertEqual(row["trailer"]["attachment"], "attached")

    def test_yaw_guard_keeps_the_pair_inside_the_soft_limit(self):
        for side in (1.0, -1.0):
            state, x, y, h = T.attach([0.0, 0.0], 0.0), 0.0, 0.0, 0.0
            worst, dt, v = 0.0, 1 / 30, 0.75
            for _ in range(1500):
                fold = state.hitch_angle_deg(math.degrees(h))
                h += T.safe_yaw_rate(side * 0.6, v, fold) * dt
                x, y = x + v * math.cos(h) * dt, y + v * math.sin(h) * dt
                T.step(state, [x, y], math.degrees(h))
                worst = max(worst, side * state.hitch_angle_deg(math.degrees(h)))
            self.assertLess(worst, T.SOFT_FOLD_DEG + 1.0)
            self.assertGreater(worst, 40.0, "the guard must still allow the planned arcs")
        # steering that unfolds is never reduced
        self.assertAlmostEqual(T.safe_yaw_rate(-0.4, 0.5, 47.0), -0.4)

    def test_mounted_tools_have_no_towed_trailer(self):
        for implement in ("mower", "platform", None):
            engine = adapters.create("lightweight")
            engine.start(LAYOUT, SCENE, FINGERPRINT)
            engine.apply_command(command([30.0, 62.0], implement))
            for _ in range(60):
                engine.step(0.1)
            row = engine.entities()["tractor_1"]
            with self.subTest(implement=implement):
                self.assertEqual(row["implement"], implement)
                self.assertIsNone(row["trailer"])
                self.assertTrue(row["moving"])

    def test_uncouples_when_the_implement_changes_and_recouples_straight(self):
        self.engine.apply_command(command([130.0, 72.0], "trailer"))
        self.run_until(lambda r: abs((r.get("trailer") or {}).get("hitch_angle_deg") or 0) > 15)
        pose = self.engine.entities()["tractor_1"]["pose"]
        self.engine.apply_command(command([30.0, 62.0], "mower"))
        self.engine.step(0.1)
        row = self.engine.entities()["tractor_1"]
        self.assertEqual(row["implement"], "mower")
        self.assertIsNone(row["trailer"])
        self.assertLess(math.hypot(row["pose"][0] - pose[0], row["pose"][1] - pose[1]), 0.5)
        self.engine.apply_command(command([130.0, 72.0], "trailer"))
        self.engine.step(0.01)       # short: in 0.1 s the pair is already driving into its first curve
        trailer = self.engine.entities()["tractor_1"]["trailer"]
        self.assertEqual(trailer["attachment"], "attached")
        self.assertAlmostEqual(trailer["hitch_angle_deg"], 0.0, delta=1.0)               # a fresh coupling

    def test_restart_starts_clean(self):
        self.engine.apply_command(command([130.0, 72.0], "trailer"))
        self.run_until(lambda r: abs((r.get("trailer") or {}).get("hitch_angle_deg") or 0) > 15)
        self.engine.stop()
        self.engine.start(LAYOUT, SCENE, FINGERPRINT)
        row = self.engine.entities()["tractor_1"]
        self.assertIsNone(row["trailer"])
        self.assertIsNone(row["implement"])
        self.assertFalse(row["blocked"])

    def test_same_run_twice_is_identical(self):
        def trace():
            engine = adapters.create("lightweight")
            engine.start(LAYOUT, SCENE, FINGERPRINT)
            engine.apply_command(command([130.0, 72.0], "trailer"))
            out = []
            for _ in range(300):
                engine.step(0.1)
                row = engine.entities()["tractor_1"]
                out.append((row["pose"], row["heading_deg"], (row.get("trailer") or {}).get("yaw_deg")))
            return out
        self.assertEqual(trace(), trace())

    def test_yaw_rate_is_reported_and_never_absurd(self):
        self.engine.apply_command(command([130.0, 72.0], "trailer"))
        rows = self.run_until(lambda r: r["at_task"])
        rates = [r["yaw_rate_dps"] for r in rows if r["yaw_rate_dps"] is not None]
        self.assertTrue(rates)
        self.assertLessEqual(max(abs(r) for r in rates), 360.0)
        self.assertGreater(max(abs(r) for r in rates), 5.0)


class TestLeavingABayForATrailerTask(unittest.TestCase):
    """On a charger's pad the cabinet and the shed are behind the tractor, so
    the trailer does not fit there.  The tractor used to stand on the pad for
    ever, blocked (found in a whole farm day with automatic charging: the task
    stayed assigned all day).  It pulls out alone and couples where it fits."""

    PAD = (90.0, 16.0)                                      # charger_2

    def setUp(self):
        self.engine = adapters.create("lightweight")
        self.engine.start(LAYOUT, SCENE, FINGERPRINT)
        self.shapes = inventory.collision_shapes(LAYOUT)

    def rows_until(self, done, steps=1500):
        rows = []
        for _ in range(steps):
            self.engine.step(0.1)
            rows.append(self.engine.entities()["tractor_3"])
            if done(rows[-1]):
                break
        return rows

    def park_on_the_pad(self):
        self.engine.apply_command({"scene_fingerprint": FINGERPRINT, "chargers": {}, "goals": {
            "tractor_3": {"target": list(self.PAD), "activity": "charging",
                          "docked_charger": "charger_2", "charging": True}}})
        last = self.rows_until(lambda r: r["docked"] and not r["moving"])[-1]
        self.assertEqual(last["pose"], list(self.PAD))

    def test_there_is_no_room_for_a_trailer_on_the_pad(self):
        """What the engine found, and still finds: this is why it has to move.
        (Facing straight out of the bay; the way to this task begins like that.)"""
        gap, who = T.clearance(T.footprint_circles(self.PAD, 90.0, 90.0), self.shapes)
        self.assertLess(gap, 0.0)
        self.assertTrue(who)
        self.park_on_the_pad()
        self.engine.apply_command(command([130.0, 72.0], "trailer", tid="tractor_3"))
        self.engine.step(0.1)
        row = self.engine.entities()["tractor_3"]
        self.assertEqual(row["pose"], list(self.PAD), "it has turned to its route, not moved")
        gap, _who = T.clearance(T.footprint_circles(row["pose"], row["heading_deg"],
                                                    row["heading_deg"]), self.shapes)
        self.assertLess(gap, 0.0)
        self.assertFalse(row["blocked"])

    def test_it_pulls_out_alone_and_couples_where_the_trailer_fits(self):
        self.park_on_the_pad()
        self.engine.apply_command(command([130.0, 72.0], "trailer", tid="tractor_3"))
        rows = self.rows_until(lambda r: r["at_task"])
        self.assertTrue(rows[-1]["at_task"])
        self.assertEqual([r["blocked_reason"] for r in rows if r["blocked"]], [])
        coupled = next(k for k, r in enumerate(rows) if r["trailer"]["attachment"] == "attached")
        self.assertGreater(coupled, 3, "not on the pad")
        # Until then it is getting ready to couple, and says so in the usual word.
        self.assertEqual({r["trailer"]["attachment"] for r in rows[:coupled]}, {"aligning"})
        self.assertTrue(all(r["moving"] for r in rows[1:coupled - 1]), "it drives, it does not wait")
        row = rows[coupled]
        out = math.hypot(row["pose"][0] - self.PAD[0], row["pose"][1] - self.PAD[1])
        self.assertGreater(out, 2.0)
        self.assertLess(out, 10.0)
        gap, _who = T.clearance(T.footprint_circles(row["pose"], row["heading_deg"],
                                                    row["heading_deg"]), self.shapes)
        self.assertGreaterEqual(gap, T.COUPLE_GAP_M - 0.3)   # one step of 0.4 m later at most
        self.assertGreaterEqual(gap, 0.0)
        # The metres driven alone are on the odometer like any others.
        self.assertGreater(self.engine.entities()["tractor_3"]["pose"][1], 60.0)

    def test_a_mounted_tool_leaves_the_pad_as_before(self):
        self.park_on_the_pad()
        self.engine.apply_command(command([30.0, 62.0], "mower", tid="tractor_3"))
        rows = self.rows_until(lambda r: r["at_task"])
        self.assertTrue(rows[-1]["at_task"])
        self.assertFalse(any(r["blocked"] for r in rows))
        self.assertTrue(all(r["trailer"] is None for r in rows))

    def test_where_there_is_no_room_at_all_it_stops_and_says_so(self):
        """A wall all along the way: after COUPLE_REACH_M it gives up, and the
        reason is the one an operator already knows."""
        from harvest_integrations.simulators.isaac.motion import FieldKinematics

        def straight(start, goal, clearance):
            return {"ok": True, "points": [list(start), list(goal)]}

        wall = [{"id": "wall", "type": "box", "pos": [50.0, 0.0], "size": [200.0, 1.0]}]
        kin = FieldKinematics(speed_mps=4.0, router=lambda a, b: straight(a, b, 0.0),
                              tow={"shapes": wall, "plan": straight})
        kin.apply_command({"scene": {"field": {"width": 200, "height": 20}, "entities": [
            {"id": "tractor_1", "kind": "tractor", "home": [0.0, 0.0]}]},
            "scene_fingerprint": "wall", "goals": {"tractor_1": {
                "target": [100.0, 0.0], "task_id": "t", "activity": "task",
                "work_radius_m": 3.0, "work_seconds": 1.0, "implement": "trailer"}}})
        for _ in range(400):
            kin.step(0.1)
        row = kin.telemetry_entities()["tractor_1"]
        self.assertEqual((row["blocked"], row["blocked_reason"]),
                         (True, "trailer_no_room_to_couple"))
        self.assertFalse(row["at_task"])
        self.assertAlmostEqual(row["pose"][0], T.COUPLE_REACH_M, delta=0.5)
        self.assertEqual(row["trailer"]["attachment"], "aligning")
        self.assertEqual(row["trailer"]["reason"], "trailer_no_room_to_couple")

    def test_with_no_reach_it_stands_on_the_pad_as_the_engines_did_before(self):
        """COUPLE_REACH_M 0 is the engine of the recorded Tractor 3 stall: the
        case study is played with it (scripts/reproduce_tractor3_stall.py)."""
        from unittest import mock
        self.park_on_the_pad()
        with mock.patch.object(T, "COUPLE_REACH_M", 0.0):
            self.engine.apply_command(command([130.0, 72.0], "trailer", tid="tractor_3"))
            rows = self.rows_until(lambda r: r["at_task"], steps=300)
        last = rows[-1]
        self.assertEqual((last["blocked"], last["blocked_reason"], last["at_task"]),
                         (True, "trailer_no_room_to_couple", False))
        self.assertEqual(last["pose"], list(self.PAD))
        self.assertTrue(all(r["blocked"] for r in rows))


class TestContractAndState(unittest.TestCase):
    def test_contract_version_and_goal_implement(self):
        self.assertEqual(contract.SCHEMA_VERSION, "harvest-sim/1.3")       # 1.3: who is speaking
        snapshot = {"schema": "harvest-fleet/1.0", "chargers": [],
                    "tractors": [{"id": "tractor_1", "soc_pct": 80.0, "charging": False},
                                 {"id": "tractor_2", "soc_pct": 80.0, "charging": False}]}
        task_goals = {"work_radius_m": 6.0, "assignments": {"tractor_1": "task_003"},
                      "tasks": {"task_003": {"location": [130.0, 72.0], "work_seconds": 5.0,
                                             "implement": "trailer"}}}
        derived = contract.goals_from_snapshot(SCENE, snapshot, task_goals)
        goals = derived["goals"] if "goals" in derived else derived
        self.assertEqual(goals["tractor_1"]["implement"], "trailer")
        self.assertIsNone(goals["tractor_2"].get("implement"))       # idle: nothing coupled
        # additive: a goals document from before 1.2 still works
        old = contract.goals_from_snapshot(SCENE, snapshot, {
            "assignments": {"tractor_1": "t"}, "tasks": {"t": {"location": [130.0, 72.0]}}})
        old = old["goals"] if "goals" in old else old
        self.assertIsNone(old["tractor_1"].get("implement"))

    def test_the_profile_gives_tasks_their_implements(self):
        by_id = {t["id"]: t.get("implement") for t in CFG["tasks"]}
        self.assertEqual(by_id["task_003"], "trailer")
        self.assertEqual(by_id["task_001"], "mower")
        for implement in by_id.values():
            if implement:
                self.assertIn(implement, IMPLEMENTS)

    def test_state_store_passes_the_trailer_block_and_filters_unknown_keys(self):
        rig = Rig()
        rig.drive(1.0, circle_rate(1.0, 6.0), 5.0)
        block = T.telemetry(rig.state, [rig.x, rig.y], rig.heading_deg, timestamp=3.0)
        store = simstate.SimStateStore()
        expected = {"engine": "lightweight", "launch_id": "L1", "session": "launch:L1"}
        report = {"kind": "lightweight", "launch_id": "L1", "seq": 1, "tractors": {
            "tractor_1": {"pose": [1, 2], "heading_deg": 10.0, "implement": "trailer",
                          "yaw_rate_dps": 4.5, "state_ts": 3.0, "blocked": True,
                          "blocked_reason": "trailer_no_clearance",
                          "trailer": {**block, "evil": "<script>", "path": "/etc/passwd"}},
            "tractor_2": {"pose": [3, 4], "trailer": {"attachment": "welded", "hitch": [0, 0]}},
            "tractor_3": {"pose": [5, 6], "trailer": "attached"}}}
        self.assertEqual(store.check(report, expected, True), (True, None))
        rows = store.document(expected, True)["entities"]
        self.assertEqual(rows["tractor_1"]["trailer"], block)
        self.assertEqual((rows["tractor_1"]["implement"], rows["tractor_1"]["yaw_rate_dps"],
                          rows["tractor_1"]["state_ts"], rows["tractor_1"]["blocked_reason"]),
                         ("trailer", 4.5, 3.0, "trailer_no_clearance"))
        self.assertNotIn("script", json.dumps(rows))
        self.assertIsNone(rows["tractor_2"]["trailer"])         # unknown attachment state
        self.assertIsNone(rows["tractor_3"]["trailer"])         # not an object
        # a report from an engine that knows nothing about trailers is unchanged
        self.assertEqual(store.check({"kind": "lightweight", "launch_id": "L1", "seq": 2,
                                      "tractors": {"tractor_1": {"pose": [1, 2]}}}, expected, True),
                         (True, None))
        self.assertIsNone(store.document(expected, True)["entities"]["tractor_1"]["trailer"])


class TestMjcfTrailer(unittest.TestCase):
    """The MuJoCo model text, checked without MuJoCo."""

    @classmethod
    def setUpClass(cls):
        cls.tractors = [{"id": t["id"], "pose": t["home"], "heading_deg": 90.0,
                         "trailer": t["id"] == "tractor_1"} for t in LAYOUT["tractors"]]
        cls.text = mujoco_backend.build_mjcf(LAYOUT, cls.tractors)
        cls.root = ET.fromstring(cls.text)

    def body(self, name):
        return next(b for b in self.root.iter("body") if b.get("name") == name)

    def test_only_the_towing_tractor_has_a_trailer_body(self):
        names = [b.get("name") for b in self.root.iter("body")]
        self.assertIn("tractor_1:trailer", names)
        self.assertNotIn("tractor_2:trailer", names)
        plain = mujoco_backend.build_mjcf(LAYOUT, [{**t, "trailer": False} for t in self.tractors])
        self.assertNotIn(":trailer", plain)
        self.assertNotIn("<exclude", plain)

    def test_the_trailer_hangs_on_a_passive_limited_yaw_hinge_at_the_tow_pin(self):
        tractor, trailer = self.body("tractor_1"), self.body("tractor_1:trailer")
        self.assertIn(trailer, list(tractor))                   # a child of the chassis
        x = float(trailer.get("pos").split()[0])
        self.assertAlmostEqual(x, TRAILER["tow_pin_local"][0], delta=0.01)
        yaw = next(j for j in trailer.findall("joint") if j.get("name") == "tractor_1:hitch:yaw")
        self.assertEqual((yaw.get("type"), yaw.get("axis")), ("hinge", "0 0 1"))
        low, high = (float(v) for v in yaw.get("range").split())
        compiler = self.root.find("compiler")
        if compiler is not None and compiler.get("angle") == "radian":
            low, high = math.degrees(low), math.degrees(high)
        self.assertAlmostEqual(low, -LIMIT, delta=0.01)
        self.assertAlmostEqual(high, LIMIT, delta=0.01)
        self.assertNotEqual(yaw.get("limited"), "false")
        self.assertGreater(float(yaw.get("damping")), 0.0)
        # passive: no actuator drives the hitch
        driven = {a.get("joint") for a in self.root.iter() if a.tag in ("motor", "velocity", "position")}
        self.assertFalse({j for j in driven if j and ":hitch:" in j})

    def test_wheels_roll_freely_and_the_body_has_mass(self):
        trailer = self.body("tractor_1:trailer")
        spins = [j for j in trailer.iter("joint") if j.get("name", "").endswith(":spin")]
        self.assertEqual(len(spins), 2)
        self.assertTrue(all(j.get("axis") == "0 1 0" for j in spins))
        masses = [float(g.get("mass")) for g in trailer.iter("geom") if g.get("mass")]
        inertial = trailer.find("inertial")
        total = sum(masses) + (float(inertial.get("mass")) if inertial is not None else 0.0)
        self.assertGreater(total, 100.0)
        self.assertLess(total, 1500.0)

    def test_parent_child_collisions_are_filtered(self):
        pairs = {(e.get("body1"), e.get("body2")) for e in self.root.iter("exclude")}
        self.assertIn(("tractor_1", "tractor_1:trailer"), pairs)

    def test_the_backend_does_not_write_the_hitch_angle(self):
        source = (REPO / "harvest_integrations/simulators/mujoco_backend.py").read_text()
        code = "\n".join(line.split("#", 1)[0] for line in source.splitlines())
        start = code.index("def _read_back")
        read_back = code[start:code.index("\n    def ", start + 10)]
        self.assertIn("trailer", read_back)
        for line in read_back.splitlines():                     # reads the state, never assigns it
            self.assertNotRegex(line, r"q(pos|vel)\[[^=]*\]\s*=[^=]")
        self.assertEqual(self.text, mujoco_backend.build_mjcf(LAYOUT, self.tractors))  # deterministic


class TestMujocoTrailerPhysics(unittest.TestCase):
    """Measured in a real headless MuJoCo run (tests/support/mujoco_trailer_checks.py)."""

    @classmethod
    def setUpClass(cls):
        python = _mujoco_python()
        if python is None:
            raise unittest.SkipTest("MuJoCo is not installed (run scripts/setup_mujoco.sh, or set "
                                    "HARVEST_MUJOCO_PYTHON, to run the trailer physics checks)")
        out = subprocess.run([python, "-m", "tests.support.mujoco_trailer_checks"],
                             input=json.dumps(CFG, default=str), capture_output=True, text=True,
                             cwd=REPO, timeout=600,
                             env={**os.environ, "MUJOCO_GL": "disable", "DISPLAY": ""})
        if out.returncode != 0:
            raise AssertionError("the MuJoCo trailer checks crashed:\n" + out.stderr[-3000:])
        cls.r = json.loads(out.stdout.strip().splitlines()[-1])

    def test_the_task_is_reached_without_blocking_or_contact(self):
        self.assertTrue(self.r["reached"], self.r)
        self.assertFalse(self.r["blocked"])
        self.assertEqual(self.r["contact_samples"], 0)
        self.assertEqual(self.r["implement"], "trailer")

    def test_the_pose_comes_from_physics(self):
        self.assertEqual(self.r["sources"], ["physics"])
        self.assertEqual(self.r["capabilities_trailer"], "physics")
        self.assertEqual(self.r["last_trailer"]["schema"], "harvest-trailer/1")
        self.assertIn("attached", self.r["states"])
        # coupling adds the hitch joints and the wheel joints to the compiled model
        self.assertEqual(self.r["joints_towing"] - self.r["joints_before"], 4)

    def test_signed_articulation_within_the_limit(self):
        self.assertLess(self.r["angle_min"], -10.0)             # the right turn on this route
        self.assertGreater(self.r["angle_max"], 3.0)            # the left turn
        self.assertLessEqual(max(abs(self.r["angle_min"]), abs(self.r["angle_max"])), LIMIT + 0.5)
        self.assertAlmostEqual(self.r["tow"]["max_hitch_angle_deg"],
                               max(abs(self.r["angle_min"]), abs(self.r["angle_max"])), delta=1.0)

    def test_hitch_separation_and_wheel_slip_are_small(self):
        tow = self.r["tow"]
        self.assertGreater(tow["axle_travel_m"], 30.0)
        self.assertLess(tow["max_hitch_separation_m"], 0.03)
        self.assertLess(tow["lateral_slip_m"] / tow["axle_travel_m"], 0.01)
        self.assertLess(tow["max_lateral_slip_mps"], 0.5)

    def test_uncoupling_removes_the_body_and_keeps_the_tractor_in_place(self):
        self.assertIsNone(self.r["trailer_after_uncouple"])
        self.assertEqual(self.r["joints_after"], self.r["joints_before"])
        self.assertLess(self.r["moved_on_uncouple"], 0.3)


if __name__ == "__main__":
    unittest.main()
