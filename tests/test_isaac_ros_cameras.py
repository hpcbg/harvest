"""Isaac Sim's onboard cameras on ROS 2, without Isaac Sim and without ROS 2.

Held here: the names and frames, the arithmetic between the USD camera and the
ROS frames, how a picture is joined to the step it shows, what is rendered for
whom and for how long, what each engine says about its camera topics and how
HARVEST passes that on, and that no picture's topic can be mapped to the
context broker.

NOT claimed here: that pictures arrive, at which rate, and that the frames
agree with the camera the renderer really used.  That is measured in the
running simulator (``scripts/run_isaac_sim.sh --self-test-ros-cameras``,
docs/evidence/isaac-ros-cameras-4b.json).
"""
import argparse
import json
import math
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "ros2_ws" / "src" / "harvest_ros"))
from harvest_ros import topics  # noqa: E402

from harvest_integrations import diagnostics, sensor_streams, simstate  # noqa: E402
from harvest_integrations.control.engines import EngineRegistry  # noqa: E402
from harvest_integrations.dds import describe, manifest, mapping  # noqa: E402
from harvest_integrations.farm import sensor_frames as frames, sensors  # noqa: E402
from harvest_integrations.simulators import adapter as adapters, runner  # noqa: E402
from harvest_integrations.simulators.isaac import contract, onboard, ros_cameras  # noqa: E402

T0 = 1_798_770_000.0
MODEL = SimpleNamespace(wheel_radius=0.36, provider="procedural",
                        body={"ground_clearance_m": 0.22, "height_m": 1.0})
SCALE, HULL = onboard.vehicle_scale(MODEL), onboard.hull_z(MODEL)
MOUNTS = sensors.manifest()["mounts"]


# --------------------------------------------------------------------------- #
#  A body in the world, written twice: as the quaternion the physics engine
#  hands out, and as the matrix a USD stage composes.  Two textbook formulas of
#  one rotation (yaw about z, then pitch about y, then roll about x).
# --------------------------------------------------------------------------- #
def quaternion_wxyz(yaw, pitch=0.0, roll=0.0):
    cy, sy, cp, sp = math.cos(yaw / 2), math.sin(yaw / 2), math.cos(pitch / 2), math.sin(pitch / 2)
    cr, sr = math.cos(roll / 2), math.sin(roll / 2)
    return (cr * cp * cy + sr * sp * sy, sr * cp * cy - cr * sp * sy,
            cr * sp * cy + sr * cp * sy, cr * cp * sy - sr * sp * cy)


def axes(yaw, pitch=0.0, roll=0.0):
    """Rows: the body's x, y and z axis in the world."""
    cy, sy, cp, sp = math.cos(yaw), math.sin(yaw), math.cos(pitch), math.sin(pitch)
    cr, sr = math.cos(roll), math.sin(roll)
    columns = [[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
               [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
               [-sp, cp * sr, cp * cr]]
    return [[columns[k][axis] for k in range(3)] for axis in range(3)]


def rigid(rows, origin):
    """USD's 4 x 4 of a frame whose axes are ``rows``: p_parent = p_child * M."""
    return [[*rows[0], 0.0], [*rows[1], 0.0], [*rows[2], 0.0], [*origin, 1.0]]


def times(a, b):
    return [[sum(a[i][k] * b[k][j] for k in range(4)) for j in range(4)] for i in range(4)]


def inverse(m):
    """Of an affine 4 x 4, exactly: the manifest's axes are rounded to six
    digits, so the 3 x 3 is not quite a rotation and its transpose not quite
    its inverse.  (Gauss-Jordan; a renderer inverts the matrix it is given.)"""
    a = [[float(m[i][j]) for j in range(3)] + [1.0 if i == j else 0.0 for j in range(3)]
         for i in range(3)]
    for col in range(3):
        pivot = max(range(col, 3), key=lambda row: abs(a[row][col]))
        a[col], a[pivot] = a[pivot], a[col]
        a[col] = [v / a[col][col] for v in a[col]]
        for row in range(3):
            if row != col:
                a[row] = [v - a[row][col] * w for v, w in zip(a[row], a[col])]
    back = [row[3:] for row in a]
    origin = [-sum(m[3][k] * back[k][j] for k in range(3)) for j in range(3)]
    return rigid(back, origin)


def view_of(mount, position, yaw, pitch=0.0, roll=0.0):
    """The view transform a renderer has for the camera prim that ``onboard``
    authors on a chassis standing at ``position``: 16 numbers, as Isaac gives them."""
    rows, origin = onboard.chassis_transform(mount, SCALE, HULL)
    world = times(rigid(rows, origin), rigid(axes(yaw, pitch, roll), position))
    return [value for row in inverse(world) for value in row]


# --------------------------------------------------------------------------- #
class NamesTest(unittest.TestCase):
    """Isaac's interpreter cannot import the colcon package: the names are
    written twice, and held together here."""

    def test_the_topics_are_the_ones_the_ros_package_announces(self):
        built = {}
        for camera in frames.CAMERAS:
            for leaf, kind in ros_cameras.TYPES.items():
                built[f"camera/{camera}/{leaf}"] = kind
        self.assertEqual(built, topics.CAMERA_TOPICS)
        for tractor in ("tractor_1", "9-lives", "köln traktor", ""):
            for suffix in topics.CAMERA_TOPICS:
                _, camera, leaf = suffix.split("/")
                self.assertEqual(ros_cameras.topic(tractor, camera, leaf),
                                 topics.tractor(tractor, suffix))
            self.assertEqual(ros_cameras.frame(tractor, "base_link"),
                             topics.frame(tractor, "base_link"))
        self.assertEqual(ros_cameras.MAP_FRAME, topics.MAP_FRAME)

    def test_the_description_names_the_same_cameras_and_mounts(self):
        self.assertEqual({name.split("/")[1]: mount for name, mount in describe.CAMERAS.items()},
                         frames.CAMERAS)
        # The hitch camera is a mount of the recorder's; it is not on ROS 2.
        self.assertLess(set(frames.CAMERAS.values()), set(MOUNTS))

    def test_a_stamp_is_whole_seconds_and_less_than_a_second_more(self):
        for unix in (T0, T0 + 0.25, T0 + 0.999999999, T0 + 0.9999999999):
            seconds, nanoseconds = ros_cameras.stamp_of(unix)
            self.assertTrue(0 <= nanoseconds < 1_000_000_000, unix)
            self.assertAlmostEqual(seconds + nanoseconds / 1e9, unix, places=6)


class FrameTest(unittest.TestCase):
    def test_the_optical_frame_is_the_manifests_camera(self):
        """(x, y, z, w) here, (w, x, y, z) in farm/sensors.py: one rotation."""
        for name, mount in MOUNTS.items():
            translation, rotation = frames.optical_in_base(mount)
            w, x, y, z = mount["quaternion_body_from_camera"]
            self.assertLess(frames.angle_deg(rotation, (x, y, z, w)), 1e-3, name)
            self.assertEqual(list(translation), [float(v) for v in mount["translation_m"]])

    def test_axes_follow_rep_103(self):
        for name, mount in MOUNTS.items():
            seen = sensors.camera_pose(mount, [0.0, 0.0], 0.0)
            _, link = frames.link_in_base(mount)
            _, optical = frames.optical_in_base(mount)
            up = seen["up"]
            left = [-v for v in seen["right"]]
            for got, want in ((frames.rotate(link, (1, 0, 0)), seen["forward"]),   # x: the view
                              (frames.rotate(link, (0, 1, 0)), left),
                              (frames.rotate(link, (0, 0, 1)), up),
                              (frames.rotate(optical, (0, 0, 1)), seen["forward"]),  # z: the view
                              (frames.rotate(optical, (1, 0, 0)), seen["right"]),
                              (frames.rotate(optical, (0, 1, 0)), [-v for v in up])):
                for a, b in zip(got, want):
                    self.assertAlmostEqual(a, b, places=5, msg=name)

    def test_the_fixed_transforms_chain_to_the_optical_frame(self):
        rows = frames.fixed_transforms(sensors.manifest(), lambda name: f"t1/{name}", SCALE)
        self.assertEqual([(r["parent"], r["child"]) for r in rows], [
            ("t1/base_link", "t1/camera_front_link"),
            ("t1/camera_front_link", "t1/camera_front_optical_frame"),
            ("t1/base_link", "t1/camera_rear_link"),
            ("t1/camera_rear_link", "t1/camera_rear_optical_frame")])
        for (to_link, to_optical), mount_id in zip((rows[:2], rows[2:]), ("front_rgb", "rear_rgb")):
            chained = frames.compose((tuple(to_link["translation"]), tuple(to_link["rotation"])),
                                     (tuple(to_optical["translation"]), tuple(to_optical["rotation"])))
            direct = frames.optical_in_base(MOUNTS[mount_id], SCALE)
            metres, degrees = ros_cameras.pose_error(chained, direct)
            self.assertLess(metres, 1e-9)
            self.assertLess(degrees, 1e-6)
            # A larger vehicle has its cameras further out; they look the same way.
            self.assertAlmostEqual(to_link["translation"][0],
                                   MOUNTS[mount_id]["translation_m"][0] * SCALE)
            self.assertEqual(to_link["rotation"], list(frames.link_in_base(MOUNTS[mount_id])[1]))

    def test_camera_info_is_a_pinhole_without_distortion(self):
        for name, mount in MOUNTS.items():
            info = frames.camera_info(mount)
            fx = (mount["width_px"] / 2.0) / math.tan(math.radians(mount["hfov_deg"]) / 2.0)
            self.assertEqual((info["width"], info["height"]), (mount["width_px"], mount["height_px"]))
            self.assertAlmostEqual(info["k"][0], fx, places=3, msg=name)
            self.assertEqual(info["k"][1:], [0.0, mount["width_px"] / 2.0, 0.0, info["k"][4],
                                             mount["height_px"] / 2.0, 0.0, 0.0, 1.0])
            self.assertEqual(info["d"], [0.0] * 5)
            self.assertEqual(info["r"], [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0])
            self.assertEqual(info["p"], [info["k"][0], 0.0, info["k"][2], 0.0,
                                         0.0, info["k"][4], info["k"][5], 0.0, 0.0, 0.0, 1.0, 0.0])
            self.assertEqual(info["distortion_model"], "plumb_bob")


class RendererPoseTest(unittest.TestCase):
    """The camera prim that ``onboard`` authors, as a renderer would report it,
    against the frames ``ros_cameras`` publishes for the same chassis."""

    def test_the_renderers_camera_is_where_the_transforms_say(self):
        for yaw, pitch, roll in ((0.0, 0.0, 0.0), (0.7, 0.0, 0.0), (-2.4, 0.05, -0.03),
                                 (3.1, -0.08, 0.06)):
            position = (12.5, -40.25, HULL + 0.02)
            base = ros_cameras.base_pose(position, quaternion_wxyz(yaw, pitch, roll), HULL)
            for name, mount in MOUNTS.items():
                seen = ros_cameras.pose_from_view(view_of(mount, position, yaw, pitch, roll))
                told = frames.compose(base, frames.optical_in_base(mount, SCALE))
                metres, degrees = ros_cameras.pose_error(told, seen)
                self.assertLess(metres, 1e-9, (name, yaw))
                # Six digits of the manifest's axes: a millionth of a turn.
                self.assertLess(degrees, 1e-4, (name, yaw))

    def test_base_link_is_on_the_ground_under_a_level_chassis_and_tilts_with_it(self):
        position, rotation = ros_cameras.base_pose((3.0, 4.0, HULL), quaternion_wxyz(1.0), HULL)
        for got, want in zip(position, (3.0, 4.0, 0.0)):
            self.assertAlmostEqual(got, want, places=9)
        self.assertLess(frames.angle_deg(rotation, (0.0, 0.0, math.sin(0.5), math.cos(0.5))), 1e-6)
        pitched, _ = ros_cameras.base_pose((0.0, 0.0, HULL), quaternion_wxyz(0.0, 0.2), HULL)
        self.assertAlmostEqual(pitched[0], -HULL * math.sin(0.2), places=9)   # nothing is flattened
        self.assertAlmostEqual(pitched[2], HULL - HULL * math.cos(0.2), places=9)

    def test_stage_units_other_than_metres(self):
        mount = MOUNTS["front_rgb"]
        view = view_of(mount, (100.0, 200.0, 50.0), 0.3)          # a stage in centimetres
        position, _ = ros_cameras.pose_from_view(view, metres_per_unit=0.01)
        told, _ = ros_cameras.pose_from_view(view)
        for a, b in zip(position, told):
            self.assertAlmostEqual(a, b * 0.01, places=9)

    def test_a_pose_of_another_step_is_seen_as_one(self):
        mount = MOUNTS["front_rgb"]
        seen = ros_cameras.pose_from_view(view_of(mount, (10.0, 0.0, HULL), 0.5))
        earlier = ros_cameras.base_pose((9.95, 0.0, HULL), quaternion_wxyz(0.49), HULL)
        metres, degrees = ros_cameras.pose_error(
            frames.compose(earlier, frames.optical_in_base(mount, SCALE)), seen)
        self.assertGreater(metres, 0.04)
        self.assertAlmostEqual(degrees, math.degrees(0.01), places=3)


# --------------------------------------------------------------------------- #
class SettingsTest(unittest.TestCase):
    def test_defaults_and_what_may_be_set(self):
        self.assertEqual(ros_cameras.Settings.from_env({}),
                         ros_cameras.Settings(enabled=True, rate_hz=5.0, budget=6, tf="full"))
        got = ros_cameras.Settings.from_env({
            ros_cameras.ENV_ENABLED: "0", ros_cameras.ENV_HZ: "10",
            ros_cameras.ENV_BUDGET: "2", ros_cameras.ENV_TF: "cameras"})
        self.assertEqual((got.enabled, got.rate_hz, got.budget, got.tf), (False, 10.0, 2, "cameras"))
        self.assertIn("off", got.describe())
        self.assertIn("5 Hz", ros_cameras.Settings().describe())

    def test_a_wrong_setting_fails_and_names_its_variable(self):
        for name, value in ((ros_cameras.ENV_ENABLED, "maybe"), (ros_cameras.ENV_HZ, "fast"),
                            (ros_cameras.ENV_HZ, "0.1"), (ros_cameras.ENV_HZ, "120"),
                            (ros_cameras.ENV_BUDGET, "0"), (ros_cameras.ENV_BUDGET, "99"),
                            (ros_cameras.ENV_TF, "sometimes")):
            with self.assertRaises(ValueError, msg=(name, value)) as caught:
                ros_cameras.Settings.from_env({name: value})
            self.assertIn(name, str(caught.exception))


class StepHistoryTest(unittest.TestCase):
    def setUp(self):
        self.history = ros_cameras.StepHistory(keep=8)
        for n in range(12):
            self.history.note(n / 60.0, T0 + n / 60.0, {"t1": ((float(n), 0.0, 0.0), frames.IDENTITY)})

    def test_a_frame_finds_its_step_and_how_old_it_is(self):
        step, behind = self.history.at(9 / 60.0)
        self.assertEqual((step.poses["t1"][0][0], behind), (9.0, 2))
        self.assertEqual(step.stamp, ros_cameras.stamp_of(T0 + 9 / 60.0))
        self.assertEqual(self.history.at(11 / 60.0)[1], 0)
        self.assertAlmostEqual(self.history.spacing_s(), 1 / 60.0)

    def test_a_forgotten_or_a_future_step_is_none(self):
        self.assertEqual(len(self.history), 8)
        self.assertIsNone(self.history.at(2 / 60.0))              # before what is remembered
        self.assertIsNone(self.history.at(20 / 60.0))
        self.assertIsNone(self.history.at(9.5 / 60.0))            # between two steps: none of them

    def test_time_standing_still_is_the_same_state_read_again(self):
        self.history.note(11 / 60.0, T0 + 5.0, {"t1": ((99.0, 0.0, 0.0), frames.IDENTITY)})
        self.assertEqual(len(self.history), 8)
        self.assertEqual(self.history.newest().poses["t1"][0][0], 99.0)

    def test_a_clock_that_begins_again_forgets_what_was(self):
        self.history.note(0.0, T0 + 9.0, {})
        self.assertEqual(len(self.history), 1)

    def test_neighbours(self):
        step, _ = self.history.at(9 / 60.0)
        around = self.history.around(step)
        self.assertEqual({offset: other.poses["t1"][0][0] for offset, other in around.items()},
                         {-2: 7.0, -1: 8.0, 0: 9.0, 1: 10.0, 2: 11.0})


class DemandTest(unittest.TestCase):
    A, B, C = ("t1", "front"), ("t1", "rear"), ("t2", "front")

    def test_wanted_while_subscribed_and_a_moment_longer(self):
        demand = ros_cameras.Demand(budget=6, linger_s=2.0)
        self.assertEqual(demand.update(0.0, {self.A: 1, self.B: 0}), ([self.A], []))
        self.assertEqual(demand.update(1.0, {self.A: 1, self.B: 0})[0], [self.A])
        self.assertEqual(demand.update(2.9, {self.A: 0, self.B: 0})[0], [self.A])
        self.assertEqual(demand.update(3.1, {self.A: 0, self.B: 0})[0], [])

    def test_not_more_than_the_budget_and_a_running_one_keeps_its_place(self):
        demand = ros_cameras.Demand(budget=2)
        demand.update(0.0, {self.C: 1})
        demand.update(1.0, {self.C: 1, self.B: 1})
        wanted, refused = demand.update(2.0, {self.A: 1, self.B: 1, self.C: 1})
        self.assertEqual((wanted, refused), ([self.C, self.B], [self.A]))
        wanted, refused = demand.update(5.0, {self.A: 1, self.B: 1, self.C: 0})
        self.assertEqual((wanted, refused), ([self.B, self.A], []))

    def test_a_camera_that_is_gone_is_not_wanted(self):
        demand = ros_cameras.Demand(budget=2)
        demand.update(0.0, {self.A: 1})
        self.assertEqual(demand.update(0.5, {self.B: 0})[0], [])


# --------------------------------------------------------------------------- #
#  The publisher, with a renderer and a ROS 2 of this test's own
# --------------------------------------------------------------------------- #
class FakeSensors:
    """The renderer: grants what it is asked for, and shows what the rig gives it."""

    def __init__(self, tractors):
        self.manifest = sensors.manifest()
        self.paths = {}
        self.stage(tractors)
        self.claims, self.rendered, self.refuse = [], [], set()
        self.pictures, self.frame_reads, self.problems = {}, 0, []

    def stage(self, tractors):
        self.paths = {(t, mount): f"/World/{t}/sensor_{mount}" for t in tractors
                      for mount in frames.CAMERAS.values()}

    def claim(self, consumer, cameras, extras=False):
        cameras = [tuple(key) for key in cameras]
        self.claims.append((consumer, tuple(cameras), extras))
        self.rendered = [key for key in cameras if key in self.paths and key not in self.refuse]
        return list(self.rendered)

    def frame(self, tractor, mount):
        self.frame_reads += 1
        return self.pictures.get((tractor, mount)) if (tractor, mount) in self.rendered else None


class FakeWire:
    """ROS 2: who is subscribed, and everything that was sent, in order."""

    def __init__(self):
        self.advertised, self.withdrawn, self.sent = [], [], []
        self.images, self.infos, self.tf = {}, {}, 0

    def advertise(self, tractor, camera):
        self.advertised.append((tractor, camera))

    def withdraw(self, tractor, camera):
        self.withdrawn.append((tractor, camera))

    def subscribers(self, tractor, camera):
        return self.images.get((tractor, camera), 0), self.infos.get((tractor, camera), 0)

    def tf_listeners(self):
        return self.tf

    def send_image(self, tractor, camera, stamp, frame_id, rgb):
        self.sent.append(("image", tractor, camera, stamp, frame_id, rgb))

    def send_info(self, tractor, camera, stamp, frame_id, info):
        self.sent.append(("info", tractor, camera, stamp, frame_id, info))

    def send_tf(self, transforms):
        self.sent.append(("tf", [dict(t) for t in transforms]))

    def send_static(self, stamp, transforms):
        self.sent.append(("static", stamp, [dict(t) for t in transforms]))

    def of(self, kind, tractor=None, camera=None):
        return [m for m in self.sent if m[0] == kind and (tractor is None or m[1] == tractor)
                and (camera is None or m[2] == camera)]


class Rig:
    """A simulator that steps 60 times a second, with tractors that drive and
    turn, and a renderer whose pictures show the state of ``lag`` steps ago."""
    STEP = 1.0 / 60.0
    WARM_UP = 3                       # steps until a new render product has a picture

    def __init__(self, tractors=("t1",), settings=None, lag=2, sim_clock=True,
                 says_step=None, render_every=1):
        self.tractors = tuple(tractors)
        self.sensors, self.wire = FakeSensors(self.tractors), FakeWire()
        self.mono, self.wall, self.n = 500.0, T0, 0
        self.lag, self.render_every = lag, render_every
        #: Which step a picture SAYS it shows, from the one it shows (None: nothing).
        self.says_step = says_step if says_step is not None else (lambda shown: shown)
        self.with_reference = True
        self.pose_reads = 0
        self.at = {}                  # step -> (wall time, {tractor: chassis pose})
        self.since = {}               # rendered camera -> the step it was granted at
        self.cameras = ros_cameras.RosCameras(
            self.sensors, self.wire, settings or ros_cameras.Settings(), scale=SCALE, hull_m=HULL,
            network={"domain_id": "67", "scope": "loopback", "where": "a test"},
            sim_time_of=(lambda reference: reference[0] / reference[1]) if sim_clock else None,
            clock=lambda: self.wall, monotonic=lambda: self.mono)
        self.cameras.on_stage_built(self.tractors)

    def chassis(self, tractor, n):
        """Where the chassis body is at step ``n``: it drives a curve."""
        turn = 0.004 * n
        offset = 10.0 * self.tractors.index(tractor)
        return ((0.03 * n, offset + 0.01 * n, HULL), turn)

    def _poses(self):
        self.pose_reads += 1
        return {t: (position, quaternion_wxyz(yaw))
                for t, (position, yaw) in ((t, self.chassis(t, self.n)) for t in self.tractors)}

    def _render(self):
        for key in list(self.since):
            if key not in self.sensors.rendered:
                del self.since[key]
                self.sensors.pictures.pop(key, None)
        for key in self.sensors.rendered:
            began = self.since.setdefault(key, self.n)
            if self.n - began < self.WARM_UP or self.n % self.render_every:
                continue
            tractor, mount = key
            shown = self.n - self.lag
            position, yaw = self.chassis(tractor, shown)
            says = self.says_step(shown)
            self.sensors.pictures[key] = {
                "rgb": ("pixels", tractor, mount, shown),
                "reference": (says, 60) if self.with_reference and says is not None else None,
                "view": view_of(MOUNTS[mount], position, yaw), "metres_per_unit": 1.0,
                "aperture_mm": [20.955, 20.955 * MOUNTS[mount]["height_px"] / MOUNTS[mount]["width_px"]],
                "focal_mm": onboard.usd_camera_params(MOUNTS[mount])["focal_length"],
                "resolution": [MOUNTS[mount]["width_px"], MOUNTS[mount]["height_px"]]}

    def run(self, seconds):
        for _ in range(int(round(seconds / self.STEP))):
            self.n += 1
            self.mono += self.STEP
            self.wall += self.STEP
            self.at[self.n] = self.wall
            self._render()
            self.cameras.after_update(self.n / 60.0, self._poses)
        return self

    def listen(self, tractor, camera, count=1):
        self.wire.images[(tractor, camera)] = count
        return self

    def stamp(self, n):
        return ros_cameras.stamp_of(self.at[n])

    def base(self, tractor, n):
        position, yaw = self.chassis(tractor, n)
        return ros_cameras.base_pose(position, quaternion_wxyz(yaw), HULL)

    def moving_transforms(self):
        return [t for message in self.wire.of("tf") for t in message[1]]


class OnDemandTest(unittest.TestCase):
    def test_with_no_subscriber_nothing_is_rendered_read_or_sent(self):
        rig = Rig().run(3.0)
        self.assertEqual(rig.sensors.claims, [])
        self.assertEqual((rig.sensors.frame_reads, rig.pose_reads), (0, 0))
        self.assertEqual([m[0] for m in rig.wire.sent], ["static"])         # the fixed frames, once
        self.assertEqual(rig.wire.advertised, [("t1", "front"), ("t1", "rear")])
        streams = rig.cameras.stats()["streams"]["t1"]
        self.assertEqual({name: s["state"] for name, s in streams.items()},
                         {"front": "idle", "rear": "idle"})

    def test_a_subscriber_gets_that_camera_and_no_other(self):
        rig = Rig().listen("t1", "front").run(2.0)
        self.assertEqual(rig.sensors.claims, [("ros2", (("t1", "front_rgb"),), True)])
        pictures = rig.wire.of("image", "t1", "front")
        self.assertTrue(8 <= len(pictures) <= 10, len(pictures))               # 5 a second
        self.assertEqual(rig.wire.of("image", "t1", "rear"), [])
        self.assertEqual({m[4] for m in pictures}, {"t1/camera_front_optical_frame"})
        stats = rig.cameras.stats()
        self.assertEqual(stats["streams"]["t1"]["front"]["state"], "publishing")
        self.assertEqual(stats["streams"]["t1"]["front"]["subscribers"], 1)
        self.assertEqual(stats["streams"]["t1"]["rear"]["state"], "idle")
        self.assertEqual(stats["rendering"], 1)
        self.assertAlmostEqual(stats["streams"]["t1"]["front"]["rate_hz"], 5.0, delta=0.3)

    def test_rendering_stops_a_moment_after_the_last_subscriber_left(self):
        rig = Rig().listen("t1", "front").run(1.0)
        rig.listen("t1", "front", 0).run(ros_cameras.LINGER_S - 0.5)
        self.assertEqual(rig.sensors.rendered, [("t1", "front_rgb")])          # not yet
        rig.run(1.0)
        self.assertEqual(rig.sensors.claims[-1], ("ros2", (), True))
        self.assertEqual(rig.sensors.rendered, [])
        sent, reads, poses = len(rig.wire.sent), rig.sensors.frame_reads, rig.pose_reads
        rig.run(2.0)
        self.assertEqual((len(rig.wire.sent), rig.sensors.frame_reads, rig.pose_reads),
                         (sent, reads, poses))
        self.assertEqual(rig.cameras.stats()["streams"]["t1"]["front"]["state"], "idle")

    def test_not_more_cameras_than_the_budget(self):
        rig = Rig(("t1", "t2"), ros_cameras.Settings(budget=2))
        rig.listen("t1", "front").run(0.5).listen("t1", "rear").run(0.5).listen("t2", "front").run(1.0)
        self.assertEqual(sorted(rig.sensors.rendered), [("t1", "front_rgb"), ("t1", "rear_rgb")])
        stats = rig.cameras.stats()
        self.assertEqual(stats["streams"]["t2"]["front"]["state"], "refused")
        self.assertEqual(stats["rendering"], 2)
        self.assertEqual(rig.wire.of("image", "t2"), [])
        # A place becomes free: the one that waited gets it, the other keeps its own.
        rig.listen("t1", "front", 0).run(ros_cameras.LINGER_S + 1.0)
        self.assertEqual(sorted(rig.sensors.rendered), [("t1", "rear_rgb"), ("t2", "front_rgb")])
        self.assertTrue(rig.run(1.0).wire.of("image", "t2", "front"))

    def test_the_calibration_alone_costs_no_rendering(self):
        rig = Rig()
        rig.wire.infos[("t1", "front")] = 1
        rig.run(3.0)
        infos = rig.wire.of("info", "t1", "front")
        self.assertTrue(2 <= len(infos) <= 4, len(infos))                      # once a second
        self.assertEqual(infos[0][5], frames.camera_info(MOUNTS["front_rgb"]))
        self.assertEqual(infos[0][4], "t1/camera_front_optical_frame")
        self.assertEqual((rig.sensors.claims, rig.sensors.frame_reads, rig.pose_reads), ([], 0, 0))

    def test_a_camera_that_cannot_be_rendered_is_said_and_tried_again(self):
        rig = Rig()
        rig.sensors.refuse.add(("t1", "front_rgb"))
        rig.listen("t1", "front").run(1.0)
        stats = rig.cameras.stats()
        self.assertEqual(stats["streams"]["t1"]["front"]["state"], "failed")
        self.assertIn("could not be rendered", " ".join(stats["problems"]))
        rig.sensors.refuse.clear()
        rig.run(ros_cameras.RETRY_S + 1.0)
        self.assertEqual(rig.cameras.stats()["streams"]["t1"]["front"]["state"], "publishing")

    def test_switched_off_does_nothing(self):
        rig = Rig(settings=ros_cameras.Settings(enabled=False)).listen("t1", "front").run(1.0)
        self.assertEqual(rig.sensors.claims, [])
        self.assertEqual(rig.cameras.stats()["enabled"], False)
        self.assertEqual(sensor_streams.from_isaac(rig.cameras.stats())["reason"], "switched_off")

    def test_a_new_stage_starts_again(self):
        rig = Rig(("t1", "t2")).listen("t1", "front").run(1.0)
        self.assertTrue(rig.wire.of("image", "t1", "front"))
        rig.tractors = ("t1", "t3")
        rig.sensors.stage(rig.tractors)
        rig.sensors.rendered, rig.sensors.pictures, rig.since = [], {}, {}    # the stage took them
        rig.cameras.on_stage_built(rig.tractors)
        self.assertEqual(rig.wire.withdrawn, [("t2", "front"), ("t2", "rear")])
        self.assertEqual(rig.wire.advertised[-2:], [("t3", "front"), ("t3", "rear")])
        self.assertEqual(len(rig.cameras.history), 0)
        fixed = rig.wire.of("static")[-1][2]
        self.assertIn(("map", "t3/odom"), {(t["parent"], t["child"]) for t in fixed})
        self.assertNotIn("t2/odom", {t["child"] for t in fixed})
        before = len(rig.wire.of("image", "t1", "front"))
        rig.run(1.0)                                                           # still subscribed
        self.assertEqual(rig.sensors.claims[-1], ("ros2", (("t1", "front_rgb"),), True))
        self.assertGreater(len(rig.wire.of("image", "t1", "front")), before)


class SynchronisedTest(unittest.TestCase):
    def test_picture_calibration_and_transform_carry_one_stamp(self):
        rig = Rig().listen("t1", "front").listen("t1", "rear").run(2.0)
        pictures = rig.wire.of("image")
        self.assertTrue(len(pictures) >= 16)
        for index, message in enumerate(rig.wire.sent):
            if message[0] != "image":
                continue
            _, tractor, camera, stamp, frame_id, _ = message
            # its CameraInfo follows it, with the same stamp and frame
            info = rig.wire.sent[index + 1]
            self.assertEqual(info[:5], ("info", tractor, camera, stamp, frame_id))
            # and the transform of that stamp went out BEFORE the picture
            earlier = [t for m in rig.wire.sent[:index] if m[0] == "tf" for t in m[1]]
            self.assertIn((stamp, "t1/odom", "t1/base_link"),
                          {(t["stamp"], t["parent"], t["child"]) for t in earlier})
        # One transform per step, though two cameras show it.  (There are more
        # transforms than pictures: while a camera starts, the pose still goes out.)
        stamps = [t["stamp"] for t in rig.moving_transforms()]
        self.assertEqual(len(stamps), len(set(stamps)))
        self.assertLessEqual({m[3] for m in pictures}, set(stamps))

    def test_the_stamp_and_the_transform_are_those_of_the_step_the_picture_shows(self):
        rig = Rig(lag=2).listen("t1", "front").run(2.0)
        by_stamp = {t["stamp"]: t for t in rig.moving_transforms()}
        for _, tractor, _, stamp, _, (_, _, _, shown) in rig.wire.of("image"):
            self.assertEqual(stamp, rig.stamp(shown))                          # not of "now"
            want_position, want_rotation = rig.base(tractor, shown)
            got = by_stamp[stamp]
            self.assertLess(frames.distance(got["translation"], want_position), 1e-9)
            self.assertLess(frames.angle_deg(got["rotation"], want_rotation), 1e-6)
        stats = rig.cameras.stats()
        self.assertEqual(stats["sync"]["mode"], "reference_time")
        self.assertEqual(stats["sync"]["lag_steps"]["max"], 2)
        self.assertGreater(stats["sync"]["reference_time"], 0)
        self.assertEqual(stats["sync"]["newest_step"], 0)
        # ... and the renderer's own camera agrees, for every picture.
        self.assertEqual(stats["tf_check"]["frames"], len(rig.wire.of("image")))
        self.assertLess(stats["tf_check"]["metres"]["max"], 1e-6)
        self.assertLess(stats["tf_check"]["degrees"]["max"], 1e-4)
        self.assertEqual((stats["tf_check"]["outside"], stats["tf_check"]["recent_outside"]), (0, []))
        self.assertLess(stats["intrinsics_check_px"]["max"], 0.01)

    def test_a_frame_that_names_another_step_is_not_sent(self):
        """Measured in Isaac Sim: about one frame in several thousand names the
        step AFTER the one its camera stands at.  Such a frame is withheld and
        the frame after it is sent at once, so no picture goes out with the
        pose of another moment, and the rate is kept."""
        wrong = lambda shown: shown + 1 if shown % 7 == 0 else shown           # noqa: E731
        rig = Rig(lag=1, says_step=wrong).listen("t1", "front").run(2.0)
        clean = Rig(lag=1).listen("t1", "front").run(2.0)
        pictures = rig.wire.of("image")
        self.assertGreaterEqual(len(pictures), len(clean.wire.of("image")) - 1)
        by_stamp = {t["stamp"]: t for t in rig.moving_transforms()}
        for _, tractor, _, stamp, _, (_, _, _, shown) in pictures:
            self.assertNotEqual(shown % 7, 0)                                  # none of the wrong ones
            self.assertEqual(stamp, rig.stamp(shown))
            self.assertLess(frames.distance(by_stamp[stamp]["translation"],
                                            rig.base(tractor, shown)[0]), 1e-9)
        stats = rig.cameras.stats()
        check = stats["tf_check"]
        self.assertGreaterEqual(check["withheld"], 1)
        self.assertEqual(check["withheld"], stats["skipped"]["disagrees"])
        self.assertEqual((check["outside"], check["frames"]), (0, len(pictures)))
        self.assertLess(check["metres"]["max"], 1e-6)
        for told in check["recent_outside"]:
            self.assertIs(told["sent"], False)
            self.assertLess(told["other_steps_m_deg"][-1][0], 1e-4)            # the step before fits
            self.assertGreater(told["metres"], ros_cameras.CHECK_TOLERANCE_M)
        kept = sensor_streams.from_isaac(stats)["tf_check"]
        self.assertEqual((kept["withheld"], kept["outside"]), (check["withheld"], 0))
        line = diagnostics._camera_fact(sensor_streams.from_isaac(stats))
        self.assertIn(f"{check['withheld']} frame", line)
        self.assertIn("withheld because the renderer's camera did not fit its step", line)
        self.assertNotIn("of them more than", line)

    def test_a_frame_that_is_withheld_does_not_hurry_the_other_cameras(self):
        wrong = lambda shown: shown + 1 if shown % 7 == 0 else shown           # noqa: E731
        rig = Rig(lag=1, says_step=wrong).listen("t1", "front").listen("t1", "rear").run(2.0)
        clean = Rig(lag=1).listen("t1", "front").listen("t1", "rear").run(2.0)
        self.assertGreaterEqual(rig.cameras.stats()["tf_check"]["withheld"], 2)
        self.assertLessEqual(len(rig.wire.of("image")), len(clean.wire.of("image")))
        self.assertGreaterEqual(len(rig.wire.of("image")), len(clean.wire.of("image")) - 2)
        # One transform per stamp still, and the pose of the newest step is not
        # sent more often than once a period because a frame was tried again.
        stamps = [t["stamp"] for t in rig.moving_transforms()]
        self.assertEqual(len(stamps), len(set(stamps)))
        self.assertLessEqual(len(stamps), len(clean.moving_transforms()) + 2)

    def test_the_check_against_the_renderer_sees_a_wrong_step(self):
        """A renderer that ALWAYS claims a later step than it shows: the first
        frames are withheld; then the check itself is in doubt, the pictures go
        out with the stamp of the claim, and every one of them is counted."""
        rig = Rig(lag=3, says_step=lambda shown: shown + 3).listen("t1", "front").run(2.0)
        stats = rig.cameras.stats()
        self.assertTrue(rig.wire.of("image"))
        self.assertEqual(stats["tf_check"]["withheld"], ros_cameras.WITHHOLD_FRAMES)
        self.assertGreater(stats["tf_check"]["metres"]["max"], 0.05)           # 3 steps of driving
        self.assertGreater(stats["tf_check"]["degrees"]["max"], 0.5)
        # Every such picture is counted, and the last ones are told.
        self.assertEqual(stats["tf_check"]["outside"], stats["tf_check"]["frames"])
        self.assertEqual(len(stats["tf_check"]["recent_outside"]), ros_cameras.OUTSIDE_KEPT)
        self.assertEqual(stats["tf_check"]["tolerance"], {"metres": 0.005, "degrees": 0.05})

    def test_a_picture_one_step_off_names_the_step_that_would_have_fitted(self):
        rig = Rig(lag=1, says_step=lambda shown: shown + 1).listen("t1", "front").run(2.0)
        check = rig.cameras.stats()["tf_check"]
        self.assertEqual(check["outside"], check["frames"])
        for told in check["recent_outside"]:
            self.assertEqual((told["tractor"], told["camera"]), ("t1", "front"))
            self.assertGreater(told["metres"], ros_cameras.CHECK_TOLERANCE_M)
            self.assertGreater(told["speed_mps"], 0.5)                         # it was driving
            metres, degrees = told["other_steps_m_deg"][-1]                    # the step before
            self.assertLess(metres, 1e-4)
            self.assertLess(degrees, 1e-3)
            self.assertGreater(told["other_steps_m_deg"][0][0], ros_cameras.CHECK_TOLERANCE_M)
        # HARVEST keeps the count and the tolerance, not the list.
        kept = sensor_streams.from_isaac(rig.cameras.stats())["tf_check"]
        self.assertEqual((kept["outside"], kept["tolerance_m"], kept["tolerance_deg"]),
                         (check["outside"], 0.005, 0.05))
        self.assertEqual(kept["withheld"], ros_cameras.WITHHOLD_FRAMES)
        self.assertNotIn("recent_outside", kept)
        line = diagnostics._camera_fact(sensor_streams.from_isaac(rig.cameras.stats()))
        self.assertIn(f"({check['outside']} of them more than 5 mm or 0.05° off)", line)

    def test_the_same_frame_is_not_sent_twice(self):
        rig = Rig(render_every=30).listen("t1", "front").run(3.0)               # 2 frames a second
        pictures = rig.wire.of("image")
        shown = [m[5][3] for m in pictures]
        self.assertEqual(len(shown), len(set(shown)))
        self.assertTrue(4 <= len(pictures) <= 6, len(pictures))
        self.assertGreater(rig.cameras.stats()["skipped"]["same_frame"], 0)

    def test_a_frame_of_a_step_nobody_remembers_is_not_sent(self):
        """Then, if Isaac goes on naming unknown states, the newest step is
        taken and the report says so: late pictures beat none, unsaid ones do not."""
        rig = Rig(says_step=lambda shown: shown - 100_000).listen("t1", "front")
        rig.run(1.0)
        self.assertEqual(rig.wire.of("image"), [])
        self.assertGreater(rig.cameras.stats()["skipped"]["unknown_step"], 0)
        rig.run(3.0)
        stats = rig.cameras.stats()
        self.assertTrue(rig.wire.of("image"))
        self.assertEqual(stats["sync"]["mode"], "newest_step")
        self.assertEqual(stats["skipped"]["unknown_step"], ros_cameras.UNKNOWN_STEPS)
        self.assertIn("newest step", " ".join(stats["problems"]))
        self.assertEqual(sensor_streams.from_isaac(stats)["sync"], "newest_step")

    def test_without_a_reference_time_the_newest_step_is_taken_and_said(self):
        for rig in (Rig(sim_clock=False), Rig()):
            rig.with_reference = rig.cameras._sim_time_of is None      # the second: Isaac names nothing
            rig.listen("t1", "front").run(2.0)
            stats = rig.cameras.stats()
            self.assertTrue(rig.wire.of("image"))
            self.assertEqual(stats["sync"]["mode"], "newest_step")
            self.assertEqual(stats["sync"]["reference_time"], 0)
            # The stamp is the newest step's; the renderer's camera shows how far off that is.
            self.assertGreater(stats["tf_check"]["metres"]["max"], 0.03)

    def test_a_picture_without_a_pose_of_its_tractor_is_not_sent(self):
        rig = Rig().listen("t1", "front")
        rig._poses = lambda: {}                                          # physics gives nothing
        rig.run(2.0)
        self.assertEqual(rig.wire.of("image"), [])
        self.assertGreater(rig.cameras.stats()["skipped"]["no_pose"], 0)


class TransformModesTest(unittest.TestCase):
    @staticmethod
    def fixed(rig):
        return {(t["parent"], t["child"]) for m in rig.wire.of("static") for t in m[2]}

    def test_full_sends_the_whole_chain_from_map(self):
        rig = Rig().listen("t1", "front").run(1.0)
        self.assertEqual(self.fixed(rig), {
            ("map", "t1/odom"), ("t1/base_link", "t1/camera_front_link"),
            ("t1/camera_front_link", "t1/camera_front_optical_frame"),
            ("t1/base_link", "t1/camera_rear_link"),
            ("t1/camera_rear_link", "t1/camera_rear_optical_frame")})
        self.assertTrue(rig.moving_transforms())

    def test_a_listener_of_transforms_alone_gets_them_without_any_rendering(self):
        rig = Rig(("t1", "t2"))
        rig.wire.tf = 1
        rig.run(2.0)
        moving = rig.moving_transforms()
        self.assertEqual({t["child"] for t in moving}, {"t1/base_link", "t2/base_link"})
        self.assertTrue(16 <= len(moving) <= 22, len(moving))                  # 5 a second, each
        self.assertEqual((rig.sensors.claims, rig.sensors.frame_reads), ([], 0))
        steps = {rig.stamp(n) for n in rig.at}
        for transform in moving:                                               # a step's time, each
            self.assertIn(transform["stamp"], steps)

    def test_cameras_leaves_the_tractors_pose_to_the_other_node(self):
        rig = Rig(settings=ros_cameras.Settings(tf="cameras")).listen("t1", "front")
        rig.wire.tf = 3
        rig.run(2.0)
        self.assertNotIn(("map", "t1/odom"), self.fixed(rig))
        self.assertIn(("t1/base_link", "t1/camera_front_link"), self.fixed(rig))
        self.assertEqual(rig.moving_transforms(), [])
        self.assertTrue(rig.wire.of("image"))
        self.assertEqual(rig.cameras.stats()["tf"], "cameras")

    def test_off_sends_no_transform_at_all(self):
        rig = Rig(settings=ros_cameras.Settings(tf="off")).listen("t1", "front").run(2.0)
        self.assertEqual((rig.wire.of("static"), rig.wire.of("tf")), ([], []))
        self.assertTrue(rig.wire.of("image"))


# --------------------------------------------------------------------------- #
#  What an engine says about its camera topics, and where that goes
# --------------------------------------------------------------------------- #
def isaac_account(**listening):
    """A real account of the publisher above, after two seconds."""
    rig = Rig(("tractor_1", "tractor_2"))
    for camera in listening.get("cameras", ("front",)):
        rig.listen("tractor_1", camera)
    return rig.run(2.0).cameras.stats()


class AccountTest(unittest.TestCase):
    def test_the_publishers_account_is_states_and_counts(self):
        stats = isaac_account()
        text = json.dumps(stats)
        self.assertLess(len(text), 4096)
        for word in ("rgb", "pixels", "data"):
            self.assertNotIn(f'"{word}"', text)
        self.assertEqual((stats["schema"], stats["mode"], stats["encoding"], stats["qos"]),
                         ("harvest-isaac-ros-cameras/1", "on_demand", "rgb8",
                          "reliable, volatile, keep last 1"))

    def test_in_the_form_harvest_keeps(self):
        told = sensor_streams.from_isaac(isaac_account())
        self.assertEqual(sensor_streams.checked(told), told)                  # nothing more to cut
        self.assertEqual((told["schema"], told["available"], told["mode"], told["rate_hz"]),
                         ("harvest-ros-cameras/1", True, "on_demand", 5.0))
        self.assertEqual(told["network"], {"domain_id": "67", "scope": "loopback", "where": "a test"})
        self.assertEqual(told["streams"]["tractor_1"]["front"]["state"], "publishing")
        self.assertEqual(told["streams"]["tractor_2"]["rear"]["state"], "idle")
        self.assertEqual((told["rendering"], told["sync"]), (1, "reference_time"))
        self.assertLess(told["tf_check"]["max_m"], 1e-6)
        summary = sensor_streams.summary(told)
        self.assertEqual((summary["cameras"], summary["publishing"], summary["subscribed"],
                          summary["refused"], summary["failed"]), (4, 1, 1, 0, 0))

    def test_why_there_are_none(self):
        off = sensor_streams.from_isaac({"enabled": False,
                                         "reason": "switched off (HARVEST_ISAAC_ROS_CAMERAS=0)"})
        self.assertEqual((off["available"], off["reason"]), (False, "switched_off"))
        broken = sensor_streams.from_isaac({"enabled": False, "reason": "not started: OSError: x"})
        self.assertEqual(broken["reason"], "not_started")
        self.assertIn("OSError: x", broken["detail"])
        self.assertIsNone(sensor_streams.from_isaac({"kind": "isaac"}))       # an old simulator
        self.assertIsNone(sensor_streams.from_isaac(None))
        self.assertEqual(sensor_streams.summary(None),
                         {"available": None, "reason": None, "detail": None})

    def test_what_arrives_over_http_is_cut_down_to_what_is_known(self):
        told = sensor_streams.from_isaac(isaac_account())
        told["picture"] = "A" * 200_000
        told["network"]["where"] = "B" * 5_000
        told["streams"]["tractor_1"]["front"].update(image="C" * 200_000, rate_hz=float("nan"),
                                                     subscribers=-4)
        told["streams"]["tractor_1"]["rear"]["state"] = "glowing"
        told["streams"].update({f"extra_{n}": {"front": {"state": "idle"}} for n in range(500)})
        told["tf_check"]["max_m"] = float("inf")
        kept = sensor_streams.checked(told)
        text = json.dumps(kept)
        self.assertLess(len(text), 16_000)
        self.assertNotIn("AAAA", text)
        self.assertNotIn("CCCC", text)
        self.assertEqual(len(kept["network"]["where"]), 80)
        self.assertEqual(len(kept["streams"]), 64)
        front = kept["streams"]["tractor_1"]["front"]
        self.assertEqual((front["rate_hz"], front["subscribers"]), (None, None))
        self.assertNotIn("rear", kept["streams"]["tractor_1"])                # no such state
        self.assertIsNone(kept["tf_check"]["max_m"])
        for junk in (None, "x", 3, [], {"available": "yes"}, {"streams": {}}):
            self.assertIsNone(sensor_streams.checked(junk), junk)


class EnginesTest(unittest.TestCase):
    """An engine that renders nothing says so; nobody has to infer it."""

    def test_the_cpu_engines_say_that_they_render_nothing(self):
        for engine in ("lightweight", "mujoco"):
            caps = adapters.create(engine).capabilities()
            self.assertIsNone(caps["renderer"], engine)
            cameras = caps["ros_cameras"]
            self.assertEqual((cameras["available"], cameras["reason"]), (False, "no_renderer"))
            self.assertIn("renders nothing", cameras["detail"])
            self.assertEqual(sensor_streams.checked(cameras), cameras)
        self.assertIn("OpenGL", adapters.create("mujoco").capabilities()["ros_cameras"]["detail"])

    def test_the_choice_of_engines_says_it_before_a_start(self):
        rows = {row["id"]: row for row in EngineRegistry(
            REPO, overrides={"isaac": {"available": True}, "mujoco": {"available": True}},
            dashboard_url="http://127.0.0.1:1").capabilities()}
        self.assertTrue(rows["isaac"]["renders"])
        self.assertIn("on demand", rows["isaac"]["ros_cameras"])
        for engine in ("mujoco", "lightweight"):
            self.assertFalse(rows[engine]["renders"])
            self.assertIn("renders nothing", rows[engine]["ros_cameras"])

    def test_a_cpu_engine_says_it_with_every_report(self):
        with tempfile.TemporaryDirectory() as folder:
            worker = runner.Runner(argparse.Namespace(
                url="http://127.0.0.1:1", run_dir=folder, launch_id="L1", engine="lightweight",
                speed_mps=0.0, profile=""))
            posted = []
            worker.http = lambda method, path, payload=None, timeout=0: posted.append((path, payload))
            with mock.patch.object(worker.adapter, "entities", return_value={
                    "tractor_1": {"kind": "tractor", "pose": [1.0, 2.0]}}), \
                    mock.patch.object(worker.adapter, "routes", return_value={}):
                worker._report()
        path, payload = posted[0]
        self.assertEqual(path, "/api/tasks/progress")
        self.assertEqual(sensor_streams.of_report(payload)["reason"], "no_renderer")

    def test_isaacs_report_carries_its_account_and_the_stand_in_says_it_renders_nothing(self):
        def report(simulator):
            return contract.progress_report(contract.telemetry_message(
                simulator=simulator, fingerprint="f", stats={},
                entities={"tractor_1": {"kind": "tractor", "pose": [0.0, 0.0]}}))
        live = report({"kind": "isaac", "ros_cameras": isaac_account()})
        self.assertEqual(live["sensors"]["ros_cameras"]["streams"]["tractor_1"]["front"]["state"],
                         "publishing")
        self.assertNotIn("sensors", report({"kind": "isaac"}))                # one from before
        stub = (REPO / "harvest_integrations/simulators/isaac/stub.py").read_text(encoding="utf-8")
        self.assertIn('"code": "no_renderer"', stub)
        stand_in = report({"kind": "stub", "ros_cameras": {
            "enabled": False, "available": False, "code": "no_renderer",
            "reason": "the stand-in renders nothing"}})
        self.assertEqual(stand_in["sensors"]["ros_cameras"]["reason"], "no_renderer")


class StateDocumentTest(unittest.TestCase):
    """``GET /api/simulator/state``: what the engine of THIS session says now."""
    EXPECTED = {"engine": "lightweight", "launch_id": "L1", "session": "launch:L1"}

    def setUp(self):
        self.store, self.seq = simstate.SimStateStore(), 0

    def report(self, expected=None, **more):
        self.seq += 1
        payload = {"kind": "lightweight", "launch_id": "L1", "seq": self.seq,
                   "tractors": {"t1": {"pose": [1.0, 2.0]}}, **more}
        return self.store.check(payload, expected or self.EXPECTED, True)

    def cameras(self, expected=None):
        return self.store.document(expected or self.EXPECTED, True)["sensors"]["ros_cameras"]

    def test_it_is_served_as_the_engine_said_it(self):
        none = sensor_streams.unavailable(sensor_streams.NO_RENDERER)
        self.assertEqual(self.report(sensors={"ros_cameras": none}), (True, None))
        self.assertEqual(self.cameras(), none)

    def test_an_engine_that_stops_saying_it_is_not_assumed_to_go_on(self):
        self.report(sensors={"ros_cameras": sensor_streams.from_isaac(isaac_account())})
        self.assertTrue(self.cameras()["available"])
        self.report()
        self.assertIsNone(self.cameras())

    def test_a_refused_report_changes_nothing(self):
        none = sensor_streams.unavailable(sensor_streams.NO_RENDERER)
        self.report(sensors={"ros_cameras": none})
        live = {"ros_cameras": sensor_streams.from_isaac(isaac_account())}
        self.seq -= 5                                                          # an older one
        self.assertEqual(self.report(sensors=live), (False, "out_of_order"))
        self.seq += 10
        self.assertEqual(self.store.check({"kind": "isaac", "tractors": {}, "sensors": live},
                                          self.EXPECTED, True), (False, "wrong_engine"))
        self.assertEqual(self.cameras(), none)

    def test_another_session_starts_with_nothing_said(self):
        self.report(sensors={"ros_cameras": sensor_streams.unavailable(sensor_streams.NO_RENDERER)})
        other = {"engine": "lightweight", "launch_id": "L2", "session": "launch:L2"}
        self.assertIsNone(self.cameras(other))                                 # not its session
        self.store.check({"kind": "lightweight", "launch_id": "L2", "seq": 1,
                          "tractors": {"t1": {"pose": [0.0, 0.0]}}}, other, True)
        self.assertIsNone(self.cameras(other))
        self.store.clear()
        self.assertIsNone(self.cameras())

    def test_only_states_and_counts_are_kept(self):
        told = sensor_streams.from_isaac(isaac_account())
        told["streams"]["tractor_1"]["front"]["image"] = "A" * 300_000
        self.report(sensors={"ros_cameras": told, "lidar": "B" * 300_000})
        text = json.dumps(self.store.document(self.EXPECTED, True))
        self.assertLess(len(text), 8_000)
        self.assertNotIn("AAAA", text)
        self.assertNotIn("BBBB", text)
        for junk in ("x", {"ros_cameras": "x"}, {"ros_cameras": {"available": 1}}, None):
            self.report(sensors=junk)
            self.assertIsNone(self.cameras(), junk)


class DiagnosticsLineTest(unittest.TestCase):
    def test_one_line_about_the_cameras_of_an_isaac_session(self):
        line = diagnostics._camera_fact(sensor_streams.from_isaac(isaac_account()))
        self.assertIn("on demand — 1 of 4 sending at 5 Hz, 1 subscribed", line)
        self.assertIn("ROS domain 67, for programs on this computer", line)
        self.assertIn("each picture carries the time of the step it shows", line)
        self.assertNotIn("more than", line)                      # every frame fitted
        self.assertIn("Pictures stay on ROS 2; FIWARE gets none.", line)

    def test_nobody_subscribed_is_said_as_that(self):
        line = diagnostics._camera_fact(sensor_streams.from_isaac(isaac_account(cameras=())))
        self.assertIn("none of 4 subscribed, so nothing is rendered for ROS 2", line)
        self.assertNotIn("sending", line)

    def test_none_and_why(self):
        line = diagnostics._camera_fact(sensor_streams.unavailable(sensor_streams.SWITCHED_OFF))
        self.assertIn("not published — The camera topics are switched off", line)
        self.assertIsNone(diagnostics._camera_fact(None))
        self.assertIsNone(diagnostics._camera_fact({"kind": "from before"}))


# --------------------------------------------------------------------------- #
#  No picture reaches the context broker
# --------------------------------------------------------------------------- #
class BrokerGuardTest(unittest.TestCase):
    FLEET = manifest.Fleet(("tractor_1", "tractor_2"), ("charger_1",))

    def camera_names(self):
        return {"rt" + ros_cameras.topic(tractor, camera, leaf)
                for tractor in self.FLEET.tractors for camera in frames.CAMERAS
                for leaf in ros_cameras.TYPES}

    def test_no_mapped_topic_is_a_sensor_stream(self):
        for entry in manifest.TOPICS:
            self.assertFalse(manifest.SENSOR_STREAM_PARTS & set(entry.name.split("/")), entry.name)
            self.assertIn(entry.message, manifest.MESSAGES, entry.name)
        for message in ros_cameras.TYPES.values():
            self.assertNotIn(message, manifest.MESSAGES)                      # cannot be bridged at all

    def test_the_broker_is_told_to_listen_to_the_mapped_topics_only(self):
        for sandbox in (False, True):
            document = mapping.document(67, self.FLEET, sandbox=sandbox)["dds"]
            allowed = {row["name"] for row in document["ddsmodule"]["dds"]["allowlist"]}
            self.assertEqual(allowed, set(document["ngsild"]["topics"]))
            self.assertFalse(allowed & self.camera_names())
            for name in allowed:
                self.assertFalse(manifest.SENSOR_STREAM_PARTS & set(name.split("/")), name)
            self.assertFalse({"rt/tf", "rt/tf_static"} & allowed)

    def test_the_installed_fleets_mapping_holds_no_camera(self):
        names = set(mapping.topics_of(mapping.installed_fleet(), sandbox=True))
        self.assertTrue(names)
        self.assertFalse([name for name in names if "/camera/" in name or "image" in name])

    def test_a_pictures_topic_is_refused_whatever_type_it_claims(self):
        """Also as a text, which the broker could bridge: the name decides."""
        for name in ("/harvest/tractors/{tractor}/camera/front/image_raw",
                     "/harvest/tractors/{tractor}/camera/rear/camera_info",
                     "/harvest/tractors/{tractor}/front/image_raw/compressed",
                     "/harvest/tractors/{tractor}/points", "/tf"):
            entry = manifest.Topic(name, manifest.STRING, "RosPicture", "{tractor}", "picture",
                                   "picture", manifest.TELEMETRY_NODE, "must never be mapped")
            with mock.patch.object(manifest, "TOPICS", manifest.TOPICS + (entry,)):
                with self.assertRaises(mapping.MappingError, msg=name) as refused:
                    mapping.topics_of(self.FLEET)
            self.assertIn("raw sensor stream", str(refused.exception))
            self.assertIn("never mapped to the broker", str(refused.exception))

    def test_a_tractor_may_be_called_anything(self):
        fleet = manifest.Fleet(("camera", "image"), ("charger_1",))
        self.assertIn("rt/harvest/tractors/camera/soc_pct", mapping.topics_of(fleet))

    def test_the_description_that_does_go_to_the_broker_holds_no_picture(self):
        report = sensor_streams.from_isaac(isaac_account())
        streams = describe.cameras(lambda name: topics.tractor("tractor_1", name),
                                   "tractor_1/base_link", report=report, tractor="tractor_1")
        text = describe.Descriptions(stream="s", now=lambda: T0).due("tractor_1", streams)
        self.assertLess(len(text), 4096)
        for row in json.loads(text)["streams"]:
            self.assertFalse({"data", "rgb", "pixels", "image_data"} & set(row))
            self.assertEqual(row["topic"], topics.tractor("tractor_1", row["name"] + "/image_raw"))


# --------------------------------------------------------------------------- #
#  One renderer, several users of a camera
# --------------------------------------------------------------------------- #
class Pixels:
    """As much of an array as ``onboard`` looks at."""
    ndim = 3

    def __init__(self, mount):
        self.shape = (MOUNTS[mount]["height_px"], MOUNTS[mount]["width_px"], 4)

    def __getitem__(self, item):
        return self


class Replicator:
    """Render products and annotators, counted."""

    def __init__(self):
        self.products, self.attached = [], []
        self.create = SimpleNamespace(render_product=self.render_product)
        self.AnnotatorRegistry = SimpleNamespace(get_annotator=self.get_annotator)

    def render_product(self, path, size):
        product = SimpleNamespace(path=path, size=size, alive=True)
        product.destroy = lambda: setattr(product, "alive", False)
        self.products.append(product)
        return product

    def get_annotator(self, name):
        annotator = SimpleNamespace(name=name, product=None)
        annotator.attach = lambda products: (setattr(annotator, "product", products[0]),
                                             self.attached.append(annotator))
        annotator.detach = lambda: self.attached.remove(annotator)
        annotator.get_data = lambda: self.data(annotator)
        return annotator

    @staticmethod
    def data(annotator):
        mount = annotator.product.path.rsplit("sensor_", 1)[1]
        if annotator.name == "rgb":
            return Pixels(mount)
        if annotator.name == "ReferenceTime":
            return {"referenceTimeNumerator": 7, "referenceTimeDenominator": 60}
        return {"cameraViewTransform": view_of(MOUNTS[mount], (0.0, 0.0, HULL), 0.0),
                "metersPerSceneUnit": 1.0, "cameraAperture": [20.955, 15.7],
                "cameraFocalLength": 10.4775, "renderProductResolution": [640, 480]}

    def alive(self):
        return sorted(p.path for p in self.products if p.alive)


class SharedCamerasTest(unittest.TestCase):
    """The operator's view, the data-set recorder and ROS 2 want cameras at the
    same time.  A camera is rendered once, for as long as anybody wants it."""
    FRONT, REAR = ("tractor_1", "front_rgb"), ("tractor_1", "rear_rgb")

    def setUp(self):
        self.rep = Replicator()
        self.tasks = [{"visibility": "inherited"}]

        class Imageable:
            def __init__(self, prim):
                self.prim = prim

            def CreateVisibilityAttr(self, value):
                self.prim["visibility"] = value
        root = SimpleNamespace(GetChildren=lambda: self.tasks)
        stage = SimpleNamespace(GetPrimAtPath=lambda path: root if path == "/World/Tasks" else None)
        names = {"pxr": SimpleNamespace(UsdGeom=SimpleNamespace(Imageable=Imageable)),
                 "omni": SimpleNamespace(replicator=SimpleNamespace(core=self.rep)),
                 "omni.replicator": SimpleNamespace(core=self.rep),
                 "omni.replicator.core": self.rep}
        module, path = SimpleNamespace(get_current_stage=lambda: stage), \
            "isaacsim.core.experimental.utils.stage"
        while path:
            names[path] = module
            path, _, leaf = path.rpartition(".")
            module = SimpleNamespace(**{leaf: module})
        patch = mock.patch.dict("sys.modules", names)
        patch.start()
        self.addCleanup(patch.stop)
        self.cameras = onboard.OnboardSensors(MODEL)
        self.cameras.paths = {self.FRONT: "/World/tractor_1/sensor_front_rgb",
                              self.REAR: "/World/tractor_1/sensor_rear_rgb"}

    def test_a_camera_two_users_want_is_rendered_once(self):
        self.assertTrue(self.cameras.request("tractor_1", ["front_rgb"]))
        self.assertEqual(self.cameras.claim("ros2", [self.FRONT, self.REAR], extras=True),
                         [self.FRONT, self.REAR])
        self.assertEqual(len(self.rep.alive()), 2)
        self.assertEqual(self.cameras.stats()["streams"], [
            {"tractor": "tractor_1", "mount": "front_rgb", "for": ["operator", "ros2"]},
            {"tractor": "tractor_1", "mount": "rear_rgb", "for": ["ros2"]}])
        # The operator looks elsewhere: ROS 2 keeps both.
        self.cameras.release()
        self.assertEqual(len(self.rep.alive()), 2)
        self.assertEqual(self.cameras.claimed("ros2"), [self.FRONT, self.REAR])
        self.assertEqual(self.cameras.frames(), {})
        # ROS 2 wants only the rear one now, then nothing.
        self.cameras.claim("ros2", [self.REAR], extras=True)
        self.assertEqual(self.rep.alive(), ["/World/tractor_1/sensor_rear_rgb"])
        self.cameras.claim("ros2", ())
        self.assertEqual((self.rep.alive(), self.rep.attached), ([], []))
        self.assertEqual((self.cameras.allocations, self.cameras.releases), (2, 2))
        self.assertEqual(self.cameras.problems, [])

    def test_the_operators_camera_stays_when_ros_leaves(self):
        self.cameras.claim("ros2", [self.FRONT], extras=True)
        self.assertTrue(self.cameras.request("tractor_1", ["front_rgb"]))
        self.cameras.claim("ros2", ())
        self.assertEqual(len(self.rep.alive()), 1)
        self.assertEqual(list(self.cameras.frames()), ["front_rgb"])
        self.assertEqual(self.cameras.stats()["rendering"],
                         {"tractor": "tractor_1", "mounts": ["front_rgb"]})

    def test_task_markers_are_hidden_while_any_camera_is_rendered(self):
        look = lambda: self.tasks[0]["visibility"]                            # noqa: E731
        self.cameras.claim("ros2", [self.REAR], extras=True)
        self.assertEqual(look(), "invisible")
        self.cameras.request("tractor_1", ["front_rgb"])
        self.cameras.claim("ros2", ())
        self.assertEqual(look(), "invisible")                                  # the operator still looks
        self.cameras.release()
        self.assertEqual(look(), "inherited")

    def test_a_frame_brings_what_isaac_says_about_it(self):
        self.cameras.claim("ros2", [self.FRONT], extras=True)
        frame = self.cameras.frame(*self.FRONT)
        self.assertEqual(frame["reference"], (7, 60))
        self.assertEqual(len(frame["view"]), 16)
        self.assertEqual((frame["metres_per_unit"], frame["focal_mm"], frame["resolution"]),
                         (1.0, 10.4775, [640, 480]))
        self.assertIsNone(self.cameras.frame(*self.REAR))                      # not rendered
        # Asked for without the extras (the operator's view): pixels, and nothing said.
        self.cameras.claim("ros2", ())
        self.cameras.request("tractor_1", ["rear_rgb"])
        plain = self.cameras.frame(*self.REAR)
        self.assertIsNotNone(plain["rgb"])
        self.assertEqual((plain["reference"], plain["view"]), (None, None))

    def test_an_unknown_camera_is_not_rendered(self):
        self.assertEqual(self.cameras.claim("ros2", [("tractor_9", "front_rgb"), self.FRONT]),
                         [self.FRONT])
        self.assertEqual(len(self.rep.alive()), 1)

    def test_a_new_stage_frees_everything_whoever_asked(self):
        self.cameras.request("tractor_1", ["front_rgb"])
        self.cameras.claim("ros2", [self.REAR], extras=True)
        self.cameras.release_all()
        self.assertEqual((self.rep.alive(), self.cameras.claimed("ros2"), self.cameras.active),
                         ([], [], None))


if __name__ == "__main__":
    unittest.main()
