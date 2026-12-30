"""Camera rig arithmetic and request validation -- CPU only, no USD."""
import json
import math
import re
import unittest
from pathlib import Path

from harvest_integrations.visualization import camera as rig

REPO = Path(__file__).resolve().parents[1]


def scene(**extra):
    base = dict(default_eye=(38.2, -96.4, 171.9), default_target=(50.0, 50.0, 0.0),
                bounds=(-60.0, 160.0, -60.0, 100.0),
                tractors={"tractor_1": (20.0, 30.0), "tractor_2": (70.0, 60.0)},
                chargers={"charger_1": (10.0, 10.0), "charger_2": (16.0, 10.0)},
                tasks={"task_001": (20.0, 80.0)})
    base.update(extra)
    return rig.SceneGeometry(**base)


def op(**fields):
    return rig.validate_operation({"session_id": "s1", **fields})


def project(point, eye, target, up):
    """Normalised screen coordinates (-1..1 inside the frame) of a world point."""
    rows = rig.look_at_rows(eye, target, up)
    d = [point[i] - eye[i] for i in range(3)]
    x = sum(d[i] * rows[0][i] for i in range(3))
    y = sum(d[i] * rows[1][i] for i in range(3))
    depth = -sum(d[i] * rows[2][i] for i in range(3))
    return x / depth / rig.TAN_HALF_H, y / depth / rig.TAN_HALF_V, depth


class TestValidation(unittest.TestCase):
    def test_accepts_each_documented_payload(self):
        self.assertEqual(op(preset="whole_farm")["preset"], "whole_farm")
        self.assertEqual(op(preset="follow_tractor", target_id="tractor_1")["target_id"],
                         "tractor_1")
        self.assertEqual(op(yaw=15)["yaw"], 15.0)
        self.assertEqual(op(pitch=-10)["pitch"], -10.0)
        self.assertEqual(op(zoom=0.85)["zoom"], 0.85)

    def test_rejections(self):
        cases = [
            ("not a dict", "bad_request"),
            ({"preset": "whole_farm"}, "session_required"),
            ({"session_id": "s1"}, "one_operation"),
            ({"session_id": "s1", "yaw": 5, "zoom": 0.9}, "one_operation"),
            ({"session_id": "s1", "yaw": 5, "eye": [0, 0, 0]}, "unknown_field"),
            ({"session_id": "s1", "preset": "orbit_the_moon"}, "unknown_preset"),
            ({"session_id": "s1", "preset": "follow_tractor"}, "target_required"),
            ({"session_id": "s1", "preset": "top_down", "target_id": "x"}, "target_not_allowed"),
            ({"session_id": "s1", "preset": "task_zone", "target_id": "../etc"}, "bad_target"),
            ({"session_id": "s1", "yaw": 5, "target_id": "tractor_1"}, "target_not_allowed"),
            ({"session_id": "s1", "yaw": float("nan")}, "bad_number"),
            ({"session_id": "s1", "yaw": float("inf")}, "bad_number"),
            ({"session_id": "s1", "yaw": "15"}, "bad_number"),
            ({"session_id": "s1", "yaw": True}, "bad_number"),
            ({"session_id": "s1", "yaw": 91}, "out_of_range"),
            ({"session_id": "s1", "yaw": 0}, "out_of_range"),
            ({"session_id": "s1", "pitch": -46}, "out_of_range"),
            ({"session_id": "s1", "zoom": 0.49}, "out_of_range"),
            ({"session_id": "s1", "zoom": 2.01}, "out_of_range"),
            ({"session_id": "s1", "zoom": -1}, "out_of_range"),
            ({"session_id": "bad id!", "yaw": 5}, "session_required"),
        ]
        for payload, reason in cases:
            with self.subTest(payload=payload):
                with self.assertRaises(rig.CameraError) as caught:
                    rig.validate_operation(payload)
                self.assertEqual(caught.exception.reason, reason)
                self.assertIn(reason, rig.REASONS)


class TestPose(unittest.TestCase):
    def test_default_returns_the_original_pose_exactly(self):
        s = scene()
        eye, target, up = rig.pose(rig.RigState(), s)
        self.assertIs(eye, s.default_eye)
        self.assertIs(target, s.default_target)
        self.assertEqual(up, (0.0, 0.0, 1.0))

    def test_reset_after_any_journey_is_exact(self):
        s = scene()
        state = rig.RigState()
        for step in (op(yaw=40), op(pitch=-20), op(zoom=0.6),
                     op(preset="follow_tractor", target_id="tractor_2"), op(yaw=-75)):
            state = rig.apply_operation(state, step, s)
        state = rig.apply_operation(state, op(preset="whole_farm"), s)
        self.assertTrue(state.is_default)
        self.assertEqual(rig.pose(state, s)[0], s.default_eye)

    def test_whole_farm_offsets_are_continuous_with_the_default(self):
        s = scene()
        nudged = rig.apply_operation(rig.RigState(), op(zoom=0.999), s)
        eye, target, _ = rig.pose(nudged, s)
        self.assertEqual(target, s.default_target)
        self.assertLess(math.dist(eye, s.default_eye), 0.5)

    def test_yaw_orbits_at_constant_distance_and_height(self):
        s = scene()
        base = math.dist(s.default_eye, s.default_target)
        state = rig.apply_operation(rig.RigState(), op(yaw=90), s)
        eye, target, _ = rig.pose(state, s)
        self.assertAlmostEqual(math.dist(eye, target), base, places=6)
        self.assertAlmostEqual(eye[2], s.default_eye[2], places=6)
        self.assertGreater(math.dist(eye, s.default_eye), 50.0)

    def test_zoom_and_pitch_are_bounded(self):
        s = scene()
        state = rig.RigState()
        for _ in range(40):
            state = rig.apply_operation(state, op(zoom=0.5), s)
        self.assertEqual(state.zoom, rig.ZOOM_RANGE[0])
        self.assertGreaterEqual(math.dist(*rig.pose(state, s)[:2]), rig.MIN_DISTANCE_M)
        for _ in range(40):
            state = rig.apply_operation(state, op(zoom=2.0), s)
        self.assertEqual(state.zoom, rig.ZOOM_RANGE[1])
        for _ in range(20):
            state = rig.apply_operation(state, op(pitch=45), s)     # tilt up: towards horizon
        eye, target, _ = rig.pose(state, s)
        elevation = math.degrees(math.asin((eye[2] - target[2]) / math.dist(eye, target)))
        self.assertAlmostEqual(elevation, rig.ELEVATION_RANGE_DEG[0], places=4)
        self.assertGreaterEqual(eye[2], rig.MIN_EYE_HEIGHT_M)
        for _ in range(20):
            state = rig.apply_operation(state, op(pitch=-45), s)
        eye, target, _ = rig.pose(state, s)
        self.assertAlmostEqual(eye[0], target[0], places=4)          # straight down
        for value in (*eye, *target):
            self.assertTrue(math.isfinite(value))

    def test_top_down_fits_the_field_with_margin_and_a_stable_up(self):
        for bounds in ((-60.0, 160.0, -60.0, 100.0), (0.0, 80.0, -100.0, 300.0)):
            s = scene(bounds=bounds)
            state = rig.apply_operation(rig.RigState(), op(preset="top_down"), s)
            eye, target, up = rig.pose(state, s)
            self.assertEqual(up[2], 0.0)                 # never the degenerate Z-up
            self.assertAlmostEqual(math.hypot(up[0], up[1]), 1.0)
            x0, x1, y0, y1 = bounds
            for corner in ((x0, y0, 0), (x0, y1, 0), (x1, y0, 0), (x1, y1, 0)):
                sx, sy, depth = project(corner, eye, target, up)
                self.assertGreater(depth, 0)
                self.assertLessEqual(abs(sx), 1 / rig.TOP_DOWN_MARGIN + 1e-6)
                self.assertLessEqual(abs(sy), 1 / rig.TOP_DOWN_MARGIN + 1e-6)
            self.assertEqual(rig.pose(state, s)[2], up)   # same every time

    def test_charging_depot_shows_every_charger(self):
        s = scene()
        state = rig.apply_operation(rig.RigState(), op(preset="charging_depot"), s)
        eye, target, up = rig.pose(state, s)
        for point in s.chargers.values():
            sx, sy, depth = project((point[0], point[1], 0.0), eye, target, up)
            self.assertTrue(depth > 0 and abs(sx) < 0.9 and abs(sy) < 0.9)
        with self.assertRaises(rig.CameraError) as caught:
            rig.apply_operation(rig.RigState(), op(preset="charging_depot"),
                                scene(chargers={}))
        self.assertEqual(caught.exception.reason, "no_chargers")

    def test_follow_keeps_the_tractor_centred_and_the_users_offsets(self):
        s = scene()
        state = rig.apply_operation(rig.RigState(),
                                    op(preset="follow_tractor", target_id="tractor_1"), s)
        state = rig.apply_operation(state, op(zoom=0.7), s)
        state = rig.apply_operation(state, op(yaw=30), s)
        distances = []
        for position in ((20.0, 30.0), (45.0, 31.0), (90.0, 75.0)):
            eye, target, up = rig.pose(state, s, follow_point=position)
            sx, sy, _ = project((position[0], position[1], rig.FOLLOW_TARGET_HEIGHT_M),
                                eye, target, up)
            self.assertAlmostEqual(sx, 0.0, places=6)
            self.assertAlmostEqual(sy, 0.0, places=6)
            distances.append(math.dist(eye, target))
        self.assertAlmostEqual(distances[0], rig.FOLLOW_DISTANCE_M * 0.7, places=6)
        self.assertAlmostEqual(distances[0], distances[2], places=6)
        self.assertEqual((state.zoom, state.yaw_deg), (0.7, 30.0))

    def test_unknown_targets_are_refused(self):
        s = scene()
        for request in (op(preset="follow_tractor", target_id="tractor_9"),
                        op(preset="task_zone", target_id="task_999")):
            with self.assertRaises(rig.CameraError) as caught:
                rig.apply_operation(rig.RigState(), request, s)
            self.assertEqual(caught.exception.reason, "bad_target")

    def test_capabilities_list_only_what_the_scene_has(self):
        caps = scene(tasks={}, chargers={}).capabilities()
        self.assertNotIn("task_zone", caps["presets"])
        self.assertNotIn("charging_depot", caps["presets"])
        self.assertEqual(caps["tractors"], ["tractor_1", "tractor_2"])

    def test_smooth_follow_eases_and_snaps_on_a_teleport(self):
        self.assertEqual(rig.smooth_follow(None, (5.0, 5.0), 0.1), (5.0, 5.0))
        eased = rig.smooth_follow((0.0, 0.0), (1.0, 0.0), 0.1)
        self.assertTrue(0.0 < eased[0] < 1.0)
        point = (0.0, 0.0)
        for _ in range(100):
            point = rig.smooth_follow(point, (1.0, 0.0), 0.05)
        self.assertAlmostEqual(point[0], 1.0, places=3)
        self.assertEqual(rig.smooth_follow((0.0, 0.0), (500.0, 0.0), 0.01), (500.0, 0.0))

    def test_look_at_matrix_is_orthonormal_and_looks_at_the_target(self):
        eye, target = (10.0, -20.0, 30.0), (50.0, 50.0, 0.0)
        rows = rig.look_at_rows(eye, target, (0.0, 0.0, 1.0))
        for i in range(3):
            self.assertAlmostEqual(sum(v * v for v in rows[i][:3]), 1.0)
            for j in range(i):
                self.assertAlmostEqual(sum(rows[i][k] * rows[j][k] for k in range(3)), 0.0)
        self.assertEqual(rows[3], [10.0, -20.0, 30.0, 1.0])
        sx, sy, depth = project(target, eye, target, (0.0, 0.0, 1.0))
        self.assertAlmostEqual(sx, 0.0)
        self.assertAlmostEqual(sy, 0.0)
        self.assertGreater(rows[1][2], 0.0)                # the picture's up is world up


class TestPendingCommand(unittest.TestCase):
    """The queue of one between the controller and the simulation thread."""

    def test_rapid_input_folds_into_one_command(self):
        command = None
        for number in range(1, 41):
            command = rig.merge_command(command, op(yaw=15), number, "e1")
        self.assertEqual((command["id"], command["yaw"]), (40, 600 % 360))
        command = rig.merge_command(command, op(zoom=0.85), 41, "e1")
        command = rig.merge_command(command, op(zoom=0.85), 42, "e1")
        self.assertAlmostEqual(command["zoom"], 0.7225)
        command = rig.merge_command(command, op(preset="top_down"), 43, "e1")
        self.assertEqual((command["yaw"], command["zoom"]), (0.0, 1.0))   # preset clears
        self.assertEqual(command["preset"]["id"], 43)
        self.assertLess(len(json.dumps(command)), 400)                    # always small

    def test_reading_at_any_moment_never_applies_a_step_twice(self):
        s = scene()
        for read_every in (1, 2, 3, 7, 100):
            state, marks, command = rig.RigState(), rig.Applied(), None
            steps = [op(yaw=15)] * 5 + [op(zoom=0.85)] * 3 + [op(pitch=-5)] * 2 + [
                op(preset="follow_tractor", target_id="tractor_1")] + [op(yaw=-15)] * 4
            for number, step in enumerate(steps, 1):
                command = rig.merge_command(command, step, number, "e1")
                if number % read_every == 0:
                    for _ in range(2):                                    # read it twice
                        state, marks, _, _ = rig.apply_command(state, marks, command, s)
            state, marks, _, changed = rig.apply_command(state, marks, command, s)
            self.assertEqual((state.preset, state.target_id, state.yaw_deg, state.zoom),
                             ("follow_tractor", "tractor_1", -60.0, 1.0), read_every)
            self.assertEqual(marks.id, len(steps))
            self.assertFalse(rig.apply_command(state, marks, command, s)[3])

    def test_a_target_that_vanished_is_refused_next_to_the_camera(self):
        command = rig.merge_command(None, op(preset="follow_tractor", target_id="tractor_9"),
                                    5, "e1")
        command = rig.merge_command(command, op(yaw=15), 6, "e1")
        state, marks, notice, changed = rig.apply_command(
            rig.RigState(preset="top_down"), rig.Applied(), command, scene())
        self.assertTrue(changed and state.is_default)
        self.assertEqual((notice, marks.id), ("bad_target", 6))

    def test_a_new_sequence_starts_from_nothing(self):
        s = scene()
        command = rig.merge_command(None, op(yaw=30), 1, "e1")
        state, marks, _, _ = rig.apply_command(rig.RigState(), rig.Applied(), command, s)
        fresh = rig.merge_command(None, op(yaw=15), 2, "e2")       # controller restarted
        state, marks, _, _ = rig.apply_command(state, marks, fresh, s)
        self.assertEqual(state.yaw_deg, 45.0)

    def test_garbage_is_not_a_command(self):
        for bad in ({}, {"epoch": "e", "id": 1}, {"epoch": "e", "id": 1, "yaw": "x",
                    "pitch": 0, "zoom": 1}, {"epoch": "e", "id": 1, "yaw": 0, "pitch": 0,
                    "zoom": 0}, {"epoch": "e", "id": 1, "yaw": float("nan"), "pitch": 0,
                    "zoom": 1}, "text"):
            with self.assertRaises(rig.CameraError):
                rig.apply_command(rig.RigState(), rig.Applied(), bad, scene())


class TestPanAndFocus(unittest.TestCase):
    """Moving the view over the ground without turning it (Phase 2)."""

    def run_ops(self, operations, s=None, follow=None, state=None, marks=None):
        s = s or scene(pan_bounds=(0.0, 180.0, 0.0, 120.0), row=((80.0, 60.0), (10.0, 60.0)))
        state, marks = state or rig.RigState(), marks or rig.Applied()
        command, notice = None, None
        for index, fields in enumerate(operations, start=1):
            command = rig.merge_command(command, op(**fields), index, "e1")
            state, marks, notice, _ = rig.apply_command(state, marks, command, s, follow)
        return state, marks, notice, s

    def test_validation(self):
        self.assertEqual(op(pan=[3, -4])["pan"], [3.0, -4.0])
        self.assertEqual(op(focus=[30, 62])["focus"], [30.0, 62.0])
        self.assertEqual(op(preset="orchard_row")["preset"], "orchard_row")
        for bad, reason in (({"pan": [0, 0]}, "out_of_range"),
                            ({"pan": [rig.MAX_PAN_STEP_M + 1, 0]}, "out_of_range"),
                            ({"pan": [1]}, "bad_point"), ({"pan": "1,2"}, "bad_point"),
                            ({"pan": [float("nan"), 1]}, "bad_point"),
                            ({"focus": ["a", 1]}, "bad_point"), ({"focus": [1, 2, 3]}, "bad_point"),
                            ({"pan": [1, 1], "yaw": 5}, "one_operation"),
                            ({"pan": [1, 1], "target_id": "tractor_1"}, "target_not_allowed")):
            with self.assertRaises(rig.CameraError, msg=bad) as caught:
                op(**bad)
            self.assertEqual(caught.exception.reason, reason, bad)

    def test_pan_moves_eye_and_target_together_and_keeps_the_angle(self):
        before, _, _, s = self.run_ops([{"yaw": 45}, {"yaw": 45}, {"zoom": 0.5}])
        eye0, target0, _ = rig.pose(before, s)
        after, _, _, _ = self.run_ops([{"yaw": 45}, {"yaw": 45}, {"zoom": 0.5}, {"pan": [20, -7]}])
        eye1, target1, _ = rig.pose(after, s)
        for axis, delta in ((0, 20.0), (1, -7.0), (2, 0.0)):
            self.assertAlmostEqual(target1[axis] - target0[axis], delta, places=6)
            self.assertAlmostEqual(eye1[axis] - eye0[axis], delta, places=6)   # no rotation, no zoom
        self.assertEqual((after.yaw_deg, after.zoom), (before.yaw_deg, before.zoom))
        self.assertTrue(after.to_dict()["panned"])

    def test_pans_add_up_and_reading_twice_applies_nothing_twice(self):
        state, marks, _, s = self.run_ops([{"pan": [5, 0]}, {"pan": [5, 2]}])
        command = rig.merge_command(rig.merge_command(None, op(pan=[5, 0]), 1, "e1"),
                                    op(pan=[5, 2]), 2, "e1")
        again, marks2, _, changed = rig.apply_command(state, marks, command, s)
        self.assertFalse(changed)
        self.assertEqual(again.anchor, state.anchor)
        start = rig.pose(rig.RigState(preset="top_down"), s)[1]
        self.assertAlmostEqual(state.anchor[0] - rig.pose(rig.RigState(), s)[1][0], 10.0, places=6)
        self.assertIsNotNone(start)

    def test_the_target_is_clamped_to_the_padded_farm(self):
        state, _, _, s = self.run_ops([{"pan": [400, 400]}] * 3)
        x0, x1, y0, y1 = s.pan_bounds
        self.assertAlmostEqual(state.anchor[0], x1 + rig.PAN_PADDING_M)
        self.assertAlmostEqual(state.anchor[1], y1 + rig.PAN_PADDING_M)
        state, _, _, _ = self.run_ops([{"focus": [-5000 + 4000, -900]}])
        self.assertAlmostEqual(state.anchor[0], x0 - rig.PAN_PADDING_M)
        self.assertAlmostEqual(state.anchor[1], y0 - rig.PAN_PADDING_M)

    def test_focus_centres_there_and_keeps_angle_and_zoom(self):
        state, _, _, s = self.run_ops([{"yaw": 30}, {"zoom": 0.6}, {"pan": [9, 9]}, {"focus": [30, 62]}])
        _, target, _ = rig.pose(state, s)
        self.assertEqual((round(target[0], 6), round(target[1], 6)), (30.0, 62.0))
        self.assertEqual((state.yaw_deg, round(state.zoom, 4)), (30.0, 0.6))
        # the centre of the picture is the focused point
        eye, target, up = rig.pose(state, s)
        x, y, depth = project((30.0, 62.0, 0.0), eye, target, up)
        self.assertAlmostEqual(x, 0.0, places=6)
        self.assertAlmostEqual(y, 0.0, places=6)
        self.assertGreater(depth, 0)

    def test_orbit_and_zoom_keep_following_and_a_pan_leaves_it_where_it_is(self):
        follow = (40.0, 50.0)
        ops = [{"preset": "follow_tractor", "target_id": "tractor_1"}, {"yaw": 30}, {"zoom": 0.7}]
        state, marks, _, s = self.run_ops(ops, follow=follow)
        self.assertTrue(state.following)
        target = rig.pose(state, s, follow)[1]
        self.assertEqual((round(target[0], 6), round(target[1], 6)), follow)
        state, _, _, _ = self.run_ops(ops + [{"pan": [5, 5]}], follow=follow)
        self.assertFalse(state.following)
        self.assertEqual(state.preset, "follow_tractor")           # the look of it stays
        target = rig.pose(state, s, (90.0, 90.0))[1]                # the tractor drives on...
        self.assertEqual((round(target[0], 6), round(target[1], 6)), (45.0, 55.0))   # ...the view stays

    def test_a_preset_clears_pan_focus_and_follow(self):
        state, _, _, s = self.run_ops([{"pan": [30, 30]}, {"focus": [10, 10]}, {"preset": "whole_farm"}])
        self.assertIsNone(state.anchor)
        self.assertTrue(state.is_default)
        self.assertEqual(rig.pose(state, s)[:2], (s.default_eye, s.default_target))

    def test_orchard_row_looks_along_the_lane_and_needs_rows(self):
        state, _, _, s = self.run_ops([{"preset": "orchard_row"}])
        eye, target, _ = rig.pose(state, s)
        self.assertAlmostEqual(eye[1], 60.0, places=6)               # standing in the lane
        self.assertAlmostEqual(target[1], 60.0, places=6)
        self.assertGreater(eye[0], target[0])                         # looking from the entrance in
        self.assertLess(eye[2], 6.0)                                  # at orchard level
        self.assertIn("orchard_row", s.capabilities()["presets"])
        bare = scene()
        self.assertNotIn("orchard_row", bare.capabilities()["presets"])
        state, _, notice, _ = self.run_ops([{"preset": "orchard_row"}], s=bare)
        self.assertEqual(notice, "no_rows")

    def test_the_depot_view_can_be_given_its_direction(self):
        plain, turned = scene(), scene(depot_azimuth=-65.0)
        state = rig.RigState(preset="charging_depot")
        eye_a, target_a, _ = rig.pose(state, plain)
        eye_b, target_b, _ = rig.pose(state, turned)
        self.assertEqual(target_a, target_b)
        self.assertLess(eye_a[1], target_a[1])                        # default: from the south
        self.assertGreater(eye_b[1], target_b[1])                     # layout says: from the north
        self.assertAlmostEqual(math.dist(eye_a, target_a), math.dist(eye_b, target_b), places=6)

    def test_capabilities_name_the_operations_and_the_lens(self):
        caps = scene().capabilities()
        self.assertEqual(caps["operations"], ["preset", "yaw", "pitch", "zoom", "pan", "focus"])
        self.assertEqual(caps["limits"]["pan_step_m"], rig.MAX_PAN_STEP_M)
        self.assertAlmostEqual(caps["lens"]["tan_half_h"], rig.TAN_HALF_H, places=5)


class TestLensMatchesTheScene(unittest.TestCase):
    def test_constants_mirror_scene_py(self):
        text = (REPO / "harvest_integrations/simulators/isaac/scene.py").read_text()
        focal = float(re.search(r"^CAMERA_FOCAL_MM\s*=\s*([0-9.]+)", text, re.M).group(1))
        self.assertEqual(focal, rig.FOCAL_MM)
        aperture = re.search(r"^CAMERA_APERTURE_MM\s*=\s*\(([^)]*)\)", text, re.M).group(1)
        self.assertEqual(float(aperture.split(",")[0]), rig.APERTURE_MM[0])


if __name__ == "__main__":
    unittest.main()
