"""The onboard camera mounts (farm/sensors.py): what the manifest records, and
that the axes point where they say -- checked with asymmetric landmarks and
with left and right turns.  Standard library only.
"""
from __future__ import annotations

import json
import math
import unittest
from pathlib import Path

from harvest_integrations.farm import sensors
from harvest_integrations.farm.vehicle import TRAILER, VEHICLE

ASSETS = Path(__file__).resolve().parents[1] / "harvest_integrations" / "farm" / "assets"
M = sensors.manifest()
MOUNTS = M["mounts"]


def local_to_world(pose, heading_deg, local):
    """A point given in the tractor's frame (+x forward, +y LEFT, +z up)."""
    c, s = math.cos(math.radians(heading_deg)), math.sin(math.radians(heading_deg))
    return [pose[0] + c * local[0] - s * local[1], pose[1] + s * local[0] + c * local[1], local[2]]


def visible(mount, uvz):
    return uvz is not None and 0 <= uvz[0] < mount["width_px"] and 0 <= uvz[1] < mount["height_px"] \
        and mount["near_m"] <= uvz[2] <= mount["far_m"]


class TestManifest(unittest.TestCase):
    def test_schema_and_the_three_mounts(self):
        self.assertEqual(M["schema"], "harvest-sensor-manifest/1")
        self.assertEqual(M["order"], ["front_rgb", "rear_rgb", "hitch_cam"])
        self.assertEqual(set(MOUNTS), set(M["order"]))
        self.assertEqual(M["calibration_version"], sensors.CALIBRATION_VERSION)
        self.assertEqual(M["overridden"], [])

    def test_every_mount_records_what_a_consumer_needs(self):
        for mount_id, mount in MOUNTS.items():
            with self.subTest(mount=mount_id):
                self.assertEqual(mount["id"], mount_id)
                self.assertEqual(len(mount["translation_m"]), 3)
                for key in ("yaw_deg", "pitch_deg", "roll_deg", "hfov_deg", "near_m", "far_m"):
                    self.assertIsInstance(mount[key], float)
                self.assertEqual((mount["width_px"], mount["height_px"]), (640, 480))
                self.assertTrue(0 < mount["near_m"] < mount["far_m"])
                self.assertTrue(40 <= mount["hfov_deg"] <= 120)
                self.assertTrue(mount["label"] and mount["purpose"])
                self.assertIsInstance(mount["training"], bool)
                self.assertEqual(len(mount["rotation_body_from_camera"]), 3)
                self.assertEqual(len(mount["quaternion_body_from_camera"]), 4)
                self.assertEqual(mount["intrinsics"]["model"], "pinhole")
        for frame in ("body", "camera", "angles", "quaternion", "pixels"):
            self.assertTrue(M["frames"][frame])
        self.assertIn("+x forward, +y left, +z up", M["frames"]["body"])
        self.assertIn("OpenCV", M["frames"]["camera"])
        json.dumps(M)                                           # serialisable as it is

    def test_training_mounts_and_the_inspection_only_one(self):
        self.assertTrue(MOUNTS["front_rgb"]["training"])
        self.assertTrue(MOUNTS["rear_rgb"]["training"])
        self.assertFalse(MOUNTS["hitch_cam"]["training"])

    def test_it_says_estimate_and_never_claims_a_calibration(self):
        text = (M["basis"] + " " + M["calibration_version"]).lower()
        self.assertIn("estimate", text)
        self.assertIn("not a measured or factory calibration", M["basis"])
        self.assertTrue(M["calibration_version"].startswith("sim-estimate"))
        everything = json.dumps(M).lower()
        for claim in ("factory-calibrated", "factory calibrated", "calibrated by", "measured on the"):
            self.assertNotIn(claim, everything)

    def test_rotations_are_proper_and_match_the_quaternion(self):
        for mount_id, mount in MOUNTS.items():
            r = mount["rotation_body_from_camera"]
            cols = [[r[row][c] for row in range(3)] for c in range(3)]
            with self.subTest(mount=mount_id):
                for a in range(3):
                    for b in range(3):
                        dot = sum(cols[a][k] * cols[b][k] for k in range(3))
                        self.assertAlmostEqual(dot, 1.0 if a == b else 0.0, places=5)
                cross = [cols[0][1] * cols[1][2] - cols[0][2] * cols[1][1],
                         cols[0][2] * cols[1][0] - cols[0][0] * cols[1][2],
                         cols[0][0] * cols[1][1] - cols[0][1] * cols[1][0]]
                for k in range(3):                              # right x down = forward: det +1
                    self.assertAlmostEqual(cross[k], cols[2][k], places=5)
                w, x, y, z = mount["quaternion_body_from_camera"]
                self.assertAlmostEqual(w * w + x * x + y * y + z * z, 1.0, places=5)
                from_q = [[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                          [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                          [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]]
                for i in range(3):
                    for j in range(3):
                        self.assertAlmostEqual(from_q[i][j], r[i][j], places=4)
                # the image is upright: the camera's "down" has no upward part, "right" is level
                self.assertLess(cols[1][2], 0.0)
                self.assertAlmostEqual(cols[0][2], 0.0, places=6)

    def test_viewing_directions(self):
        forward = {k: [m["rotation_body_from_camera"][row][2] for row in range(3)]
                   for k, m in MOUNTS.items()}
        self.assertGreater(forward["front_rgb"][0], 0.95)       # along +x
        self.assertAlmostEqual(forward["front_rgb"][1], 0.0, places=6)
        self.assertLess(forward["front_rgb"][2], 0.0)           # slightly down
        self.assertLess(forward["rear_rgb"][0], -0.8)           # straight back
        self.assertAlmostEqual(forward["rear_rgb"][1], 0.0, places=6)
        self.assertLess(forward["rear_rgb"][2], -0.3)           # down at the hitch
        self.assertLess(forward["hitch_cam"][0], 0.0)
        self.assertLess(forward["hitch_cam"][2], -0.5)

    def test_intrinsics_follow_from_the_field_of_view(self):
        for mount_id, mount in MOUNTS.items():
            k = mount["intrinsics"]
            want = (mount["width_px"] / 2) / math.tan(math.radians(mount["hfov_deg"]) / 2)
            with self.subTest(mount=mount_id):
                self.assertAlmostEqual(k["fx"], want, places=3)
                self.assertEqual(k["fx"], k["fy"])
                self.assertEqual((k["cx"], k["cy"]), (mount["width_px"] / 2, mount["height_px"] / 2))
                self.assertEqual(k["distortion"], [0.0] * 5)
                self.assertAlmostEqual(math.degrees(2 * math.atan(mount["height_px"] / 2 / k["fx"])),
                                       k["vfov_deg"], places=3)
        self.assertAlmostEqual(MOUNTS["front_rgb"]["intrinsics"]["fx"], 320.0, places=3)   # 90 deg

    def test_mounts_sit_on_the_vehicle_not_inside_the_ground_or_in_the_air(self):
        bounds = json.loads((ASSETS / "manifest.json").read_text())["assets"]["zetrabot"]["bounds"]
        for mount_id, mount in MOUNTS.items():
            x, y, z = mount["translation_m"]
            with self.subTest(mount=mount_id):
                self.assertTrue(bounds[0][0] - 0.05 <= x <= bounds[1][0] + 0.05)
                self.assertTrue(bounds[0][1] - 0.05 <= y <= bounds[1][1] + 0.05)
                self.assertTrue(0.8 <= z <= bounds[1][2] + 0.05)
                self.assertLess(abs(x), VEHICLE["length_m"] / 2 + 0.4)
                # realistic clipping: the near plane is in front of the lens, not beyond the bodywork
                self.assertLessEqual(mount["near_m"], 0.1)

    def test_the_packaged_bundle_carries_the_same_manifest(self):
        packaged = json.loads((ASSETS / "manifest.json").read_text())["sensors"]
        self.assertEqual(packaged, json.loads(json.dumps(sensors.manifest())))


class TestOverrides(unittest.TestCase):
    def test_a_profile_may_move_a_mount_and_the_version_says_so(self):
        cfg = {"integrations": {"sensors": {"mounts": {
            "front_rgb": {"translation_m": [1.0, 0.1, 1.8], "hfov_deg": 70.0, "training": False,
                          "label": "hacked"},
            "no_such_mount": {"hfov_deg": 10.0}}}}}
        changed = sensors.manifest(cfg)
        self.assertEqual(changed["calibration_version"], sensors.CALIBRATION_VERSION + "+profile-overrides")
        self.assertEqual(sorted(changed["overridden"]), ["front_rgb.hfov_deg", "front_rgb.translation_m"])
        front = changed["mounts"]["front_rgb"]
        self.assertEqual(front["translation_m"], [1.0, 0.1, 1.8])
        self.assertAlmostEqual(front["intrinsics"]["fx"], 320 / math.tan(math.radians(35)), places=3)
        self.assertTrue(front["training"])                      # not overridable
        self.assertEqual(front["label"], "Front RGB")
        self.assertNotIn("no_such_mount", changed["mounts"])
        self.assertEqual(changed["mounts"]["rear_rgb"], MOUNTS["rear_rgb"])
        # the defaults are untouched
        self.assertEqual(sensors.manifest()["mounts"]["front_rgb"]["translation_m"], [1.24, 0.0, 1.94])
        self.assertEqual(sensors.manifest({"integrations": {}})["calibration_version"],
                         sensors.CALIBRATION_VERSION)


class TestAxes(unittest.TestCase):
    """Asymmetric landmarks: left must be left, ahead must be ahead."""

    pose = [100.0, 60.0]

    def px(self, mount_id, heading, local):
        mount = MOUNTS[mount_id]
        return mount, sensors.project(mount, self.pose, heading, local_to_world(self.pose, heading, local))

    def test_ahead_left_is_left_in_front_and_right_in_rear(self):
        for heading in (0.0, 90.0, -135.0, 179.0):
            with self.subTest(heading=heading):
                mount, uvz = self.px("front_rgb", heading, [12.0, 3.0, 1.0])      # ahead, to the LEFT
                self.assertTrue(visible(mount, uvz), uvz)
                self.assertLess(uvz[0], mount["width_px"] / 2 - 20)
                mount, uvz = self.px("front_rgb", heading, [12.0, -3.0, 1.0])     # ahead, to the right
                self.assertGreater(uvz[0], mount["width_px"] / 2 + 20)
                # the rear camera looks back: the tractor's LEFT is on the image's RIGHT
                mount, uvz = self.px("rear_rgb", heading, [-8.0, 3.0, 0.5])
                self.assertTrue(visible(mount, uvz), uvz)
                self.assertGreater(uvz[0], mount["width_px"] / 2 + 20)
                mount, uvz = self.px("rear_rgb", heading, [-8.0, -3.0, 0.5])
                self.assertLess(uvz[0], mount["width_px"] / 2 - 20)

    def test_up_is_up(self):
        mount, low = self.px("front_rgb", 30.0, [15.0, 0.0, 0.0])
        _, high = self.px("front_rgb", 30.0, [15.0, 0.0, 4.0])
        self.assertLess(high[1], low[1])                        # v grows downwards
        self.assertAlmostEqual(low[0], mount["width_px"] / 2, places=4)
        _, low = self.px("rear_rgb", 30.0, [-6.0, 0.0, 0.0])
        _, high = self.px("rear_rgb", 30.0, [-6.0, 0.0, 1.5])
        self.assertLess(high[1], low[1])

    def test_what_is_behind_a_camera_is_not_seen(self):
        self.assertIsNone(self.px("front_rgb", 0.0, [-10.0, 0.0, 1.0])[1])
        self.assertIsNone(self.px("rear_rgb", 0.0, [10.0, 0.0, 1.0])[1])
        mount, far = self.px("front_rgb", 0.0, [12.0, 40.0, 1.0])     # far off to the side
        self.assertFalse(visible(mount, far))

    def test_depth_is_the_distance_along_the_view(self):
        mount, uvz = self.px("front_rgb", 0.0, [21.24, 0.0, 1.94])    # 20 m ahead at lens height
        self.assertAlmostEqual(uvz[2], 20.0 * math.cos(math.radians(8.0)), places=3)

    def test_a_left_turn_brings_the_north_landmark_ahead(self):
        north = [self.pose[0], self.pose[1] + 25.0, 1.5]        # a post due north of the tractor
        front = MOUNTS["front_rgb"]
        facing_east = sensors.project(front, self.pose, 0.0, north)
        self.assertFalse(visible(front, facing_east))           # to the left, outside a 90 deg view
        seen = []
        for heading in (30.0, 60.0, 90.0):                      # turning LEFT (counter-clockwise)
            uvz = sensors.project(front, self.pose, heading, north)
            seen.append(uvz[0])
        self.assertLess(seen[0], seen[1])                       # it slides in from the left edge ...
        self.assertLess(seen[1], seen[2])
        self.assertAlmostEqual(seen[2], front["width_px"] / 2, places=3)       # ... to dead ahead
        # a RIGHT turn (to -90) puts it behind, and in the rear camera's centre
        self.assertIsNone(sensors.project(front, self.pose, -90.0, north))
        rear = sensors.project(MOUNTS["rear_rgb"], self.pose, -90.0, north)
        self.assertAlmostEqual(rear[0], MOUNTS["rear_rgb"]["width_px"] / 2, places=3)

    def test_left_and_right_turns_mirror(self):
        front = MOUNTS["front_rgb"]
        ahead = local_to_world(self.pose, 0.0, [20.0, 0.0, 1.0])
        left = sensors.project(front, self.pose, +15.0, ahead)   # after turning left the point is right
        right = sensors.project(front, self.pose, -15.0, ahead)
        self.assertGreater(left[0], front["width_px"] / 2)
        self.assertLess(right[0], front["width_px"] / 2)
        self.assertAlmostEqual(left[0] - front["width_px"] / 2, front["width_px"] / 2 - right[0], places=3)
        self.assertAlmostEqual(left[1], right[1], places=3)

    def test_camera_pose_follows_the_chassis(self):
        cam = sensors.camera_pose(MOUNTS["front_rgb"], self.pose, 90.0)
        self.assertAlmostEqual(cam["position"][0], self.pose[0], places=6)       # 1.24 m ahead = north
        self.assertAlmostEqual(cam["position"][1], self.pose[1] + 1.24, places=6)
        self.assertAlmostEqual(cam["position"][2], 1.94, places=6)
        self.assertGreater(cam["forward"][1], 0.95)
        self.assertGreater(cam["up"][2], 0.95)
        self.assertAlmostEqual(cam["right"][0], 1.0, places=6)  # facing north, right is east
        off = sensors.camera_pose(MOUNTS["hitch_cam"], [0.0, 0.0], 0.0)
        self.assertEqual(off["position"], MOUNTS["hitch_cam"]["translation_m"])

    def test_hitch_and_trailer_are_in_the_rear_views(self):
        pin = TRAILER["tow_pin_local"]
        eye = [pin[0] - 0.05, 0.0, pin[2]]
        axle = [pin[0] + TRAILER["axle_local"][0], 0.0, TRAILER["axle_local"][2]]
        body_centre = [pin[0] - 1.6, 0.0, 0.8]
        for heading in (0.0, 120.0):
            for name, point in (("pin", pin), ("eye", eye)):
                with self.subTest(heading=heading, point=name):
                    mount, uvz = self.px("hitch_cam", heading, point)
                    self.assertTrue(visible(mount, uvz), uvz)
            with self.subTest(heading=heading, point="trailer"):
                mount, uvz = self.px("rear_rgb", heading, body_centre)
                self.assertTrue(visible(mount, uvz), uvz)
                self.assertAlmostEqual(uvz[0], mount["width_px"] / 2, places=3)   # on the centre line
                mount, uvz = self.px("rear_rgb", heading, axle)
                self.assertTrue(visible(mount, uvz), uvz)
        # the pin itself is under the rear deck from the roof camera, but inside its field of view
        mount, uvz = self.px("rear_rgb", 0.0, pin)
        self.assertTrue(visible(mount, uvz), uvz)

    def test_a_swung_trailer_moves_to_the_matching_side_of_the_rear_image(self):
        # hitch angle positive = left turn: the trailer lags on the path already driven, so its
        # tail is on the tractor's LEFT -- which is the RIGHT half of the rear-facing image.
        pin = TRAILER["tow_pin_local"]
        mount = MOUNTS["rear_rgb"]
        heading = 0.0
        for hitch_angle, side in ((+35.0, "left turn"), (-35.0, "right turn")):
            yaw = math.radians(heading - hitch_angle)           # trailer yaw = heading - hitch angle
            hx, hy = self.pose[0] + pin[0], self.pose[1]
            tail = [hx - 2.2 * math.cos(yaw), hy - 2.2 * math.sin(yaw), 0.8]
            uvz = sensors.project(mount, self.pose, heading, tail)
            with self.subTest(side=side):
                self.assertTrue(visible(mount, uvz), uvz)
                local_y = tail[1] - self.pose[1]                # heading 0: world y is the tractor's left
                if hitch_angle > 0:
                    self.assertGreater(local_y, 0.0)
                    self.assertGreater(uvz[0], mount["width_px"] / 2 + 30)   # tractor-left = image-right
                else:
                    self.assertLess(local_y, 0.0)
                    self.assertLess(uvz[0], mount["width_px"] / 2 - 30)


if __name__ == "__main__":
    unittest.main()
