"""The onboard cameras must be able to see the lane they are driving in.

Everything here is measured in world coordinates against the leaf triangles of
the packaged vines, placed as the layout places them.  Leaves are never moved,
hidden or thinned for a camera: if these tests fail, the route, the steering or
the mount is wrong, not the picture.
"""
import math
import unittest
from collections import defaultdict
from pathlib import Path

import yaml

from harvest_integrations.farm import assets, inventory, profiles, sensors
from harvest_integrations.farm.layout import build_layout
from harvest_integrations.farm.routes import RouteMap
from harvest_integrations.simulators import adapter
from harvest_integrations.simulators.isaac import contract

LODS = {0: ("vine", "vine_b", "vine_c"), 1: ("vine_lod1",) * 3, 2: ("vine_lod2",) * 3}
REPO = Path(__file__).resolve().parents[1]
MOUNTS = sensors.manifest()["mounts"]


def _sub(a, b):
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def _dot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def point_triangle(p, a, b, c):
    """Exact distance from a point to a triangle."""
    ab, ac = _sub(b, a), _sub(c, a)
    n = (ab[1] * ac[2] - ab[2] * ac[1], ab[2] * ac[0] - ab[0] * ac[2], ab[0] * ac[1] - ab[1] * ac[0])
    nn = _dot(n, n)
    if nn > 1e-18:
        cross = lambda u, v: (u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0])  # noqa: E731
        if all(_dot(cross(_sub(q, s), _sub(p, s)), n) >= 0 for s, q in ((a, b), (b, c), (c, a))):
            return abs(_dot(_sub(p, a), n)) / math.sqrt(nn)
    best = float("inf")
    for s, q in ((a, b), (b, c), (c, a)):
        e = _sub(q, s)
        k = max(0.0, min(1.0, _dot(_sub(p, s), e) / max(_dot(e, e), 1e-18)))
        best = min(best, math.dist(p, tuple(s[i] + k * e[i] for i in range(3))))
    return best


class Canopy:
    """The leaves of one farm, and the lane middles between its rows."""

    def __init__(self, profile):
        cfg = profiles.apply(yaml.safe_load((REPO / "config.yaml").read_text(encoding="utf-8")), profile)
        self.layout, self.scene = build_layout(cfg), contract.scene_from_config(cfg)
        built, self.leaves, self.cells = assets.build_all(), {}, defaultdict(list)
        for name in {n for names in LODS.values() for n in names}:
            self.leaves[name] = [
                tuple(part["p"][k] for k in face) for material, part in built[name].parts.items()
                if material.startswith("leaf") for face in part["i"]]
        for vine in inventory.instances(self.layout)["vine"]:
            self.cells[(int(vine["pos"][0] // 6), int(vine["pos"][1] // 6))].append(vine)

    def clearance(self, p, lod=0, limit=1.5):
        best = limit
        i, j = int(p[0] // 6), int(p[1] // 6)
        for vine in (v for di in (-1, 0, 1) for dj in (-1, 0, 1) for v in self.cells.get((i + di, j + dj), ())):
            px, py, pz = vine["pos"]
            if abs(px - p[0]) > 3.2 + best or abs(py - p[1]) > 1.7 + best:
                continue
            r = math.radians(vine["yaw_deg"])
            c, s, (sx, sy, sz) = math.cos(r), math.sin(r), vine["scale"]
            for tri in self.leaves[LODS[lod][vine.get("variant", 0)]]:
                t = [(px + c * x * sx - s * y * sy, py + s * x * sx + c * y * sy, pz + z * sz) for x, y, z in tri]
                if any(min(v[k] for v in t) - p[k] > best or p[k] - max(v[k] for v in t) > best for k in range(3)):
                    continue
                best = min(best, point_triangle(p, *t))
        return best

    def lane(self, x, y):
        """The middle of the vine lane (x, y) is in, or None outside the lanes."""
        ys = [r["y"] for r in self.layout["rows"] if r["x0"] <= x <= r["x1"]]
        below, above = max((v for v in ys if v <= y), default=None), min((v for v in ys if v > y), default=None)
        if below is None or above is None or above - below > 8:
            return None
        return (below + above) / 2


def camera(mount, pose, heading):
    return sensors.camera_pose(MOUNTS[mount], pose, heading)["position"]


class CanopyClearanceTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.farm = Canopy("pilot6_grid")

    def lane_middles(self):
        rows = defaultdict(list)
        for row in self.farm.layout["rows"]:
            rows[row["parcel"]].append(row)
        for parcel in rows.values():
            parcel.sort(key=lambda r: r["y"])
            a, b = parcel[len(parcel) // 2 - 1:len(parcel) // 2 + 1]
            yield (a["y"] + b["y"]) / 2, max(a["x0"], b["x0"]), min(a["x1"], b["x1"])

    def test_on_the_lane_middle_every_camera_is_clear_of_the_leaves_at_every_detail(self):
        for y, x0, x1 in self.lane_middles():
            for heading in (0.0, 180.0):
                for mount in MOUNTS:
                    for lod in LODS:
                        near = min(self.farm.clearance(camera(mount, (x, y), heading), lod)
                                   for x in (x0, x0 + 1.5, (x0 + x1) / 2, (x0 + x1) / 2 + 2.0, x1 - 1.5, x1))
                        self.assertGreater(near, 0.55, (y, heading, mount, lod))

    def test_the_forward_view_down_a_lane_middle_is_not_crossed_by_leaves(self):
        """The optical axis of the front camera, as far as the ground."""
        mount = MOUNTS["front_rgb"]
        for y, x0, x1 in self.lane_middles():
            pose = sensors.camera_pose(mount, ((x0 + x1) / 2, y), 0.0)
            reach = pose["position"][2] / -pose["forward"][2]
            for lod in LODS:
                for k in range(1, 14):
                    p = tuple(pose["position"][i] + pose["forward"][i] * reach * k / 14 for i in range(3))
                    self.assertGreater(self.farm.clearance(p, lod), 0.4, (y, lod, k))

    def test_routes_run_on_the_middle_of_the_lanes(self):
        routes = RouteMap(self.farm.layout)
        legs = 0
        for y, x0, x1 in self.lane_middles():
            for off in (-1.0, 0.0, 1.0):                    # wherever the vehicle starts or is sent
                plan = routes.plan([78.0, 26.0], [(x0 + x1) / 2, y + off])
                self.assertTrue(plan["ok"], plan)
                for a, b in zip(plan["points"], plan["points"][1:]):
                    if abs(a[1] - b[1]) < 0.05 and abs(a[0] - b[0]) > 8:
                        middle = self.farm.lane((a[0] + b[0]) / 2, a[1])
                        if middle is not None:
                            legs += 1
                            self.assertLess(abs(a[1] - middle), 0.3, plan["points"])
        self.assertGreater(legs, 0)

    def drive(self, engine_name, seconds):
        """Three tractors into three lanes: offsets and clearances on the way."""
        engine = adapter.create(engine_name)
        engine.start(self.farm.layout, self.farm.scene, contract.scene_fingerprint(self.farm.scene))
        lanes = list(self.lane_middles())
        goals = {f"tractor_{i + 1}": {"target": [(x0 + x1) / 2, y], "activity": "task", "task_id": f"t{i}",
                                     "work_seconds": 1, "work_radius_m": 2.0}
                 for i, (y, x0, x1) in enumerate(lanes[:3])}
        engine.apply_command({"schema": contract.SCHEMA_VERSION, "goals": goals, "chargers": {}})
        offsets, clear = [], {"front_rgb": [], "rear_rgb": []}
        for step in range(int(seconds * 30)):
            engine.step(1 / 30)
            if step % 10:
                continue
            for row in engine.entities().values():
                if row.get("heading_deg") is None or abs(row.get("speed_mps") or 0) < 0.5:
                    continue
                for mount, seen in clear.items():
                    p = camera(mount, row["pose"], row["heading_deg"])
                    middle = self.farm.lane(p[0], p[1])
                    if middle is not None and abs(math.sin(math.radians(row["heading_deg"]))) < 0.17:
                        offsets.append(abs(p[1] - middle))
                        seen.append(self.farm.clearance(p))
        self.assertGreater(len(offsets), 60, "no tractor drove down a lane")
        return sorted(offsets), {k: min(v) for k, v in clear.items()}

    def test_lightweight_tractors_keep_their_cameras_out_of_the_leaves(self):
        offsets, clear = self.drive("lightweight", 90)
        self.assertLess(offsets[len(offsets) // 2], 0.15)
        self.assertGreater(min(clear.values()), 0.3, clear)

    def test_mujoco_tractors_keep_their_cameras_out_of_the_leaves(self):
        try:
            import mujoco  # noqa: F401,PLC0415
        except ImportError:
            self.skipTest("mujoco is not installed in this Python")
        offsets, clear = self.drive("mujoco", 90)
        self.assertLess(offsets[len(offsets) // 2], 0.2)
        self.assertGreater(min(clear.values()), 0.25, clear)


if __name__ == "__main__":
    unittest.main()
