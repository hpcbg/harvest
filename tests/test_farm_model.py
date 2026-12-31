"""The shared farm model: frame conventions, layout, routes, inventory, export.

CPU-only and offline.  The asymmetric-layout tests exist to catch a mirrored
axis: a farm that is symmetric left-right or front-back looks right in every
viewer even when one of them has flipped a sign.
"""
from __future__ import annotations

import copy
import json
import math
import unittest

from harvest_integrations.farm import (build_layout, conventions, export, inventory,
                                       profiles, validate_layout)
from harvest_integrations.farm import assets as asset_lib
from harvest_integrations.farm.routes import RouteMap, route_length
from harvest_integrations.farm.trailer import plan_tow_path
from harvest_integrations.farm.vehicle import VEHICLE
from main import load_yaml_with_local

CFG = load_yaml_with_local("config.yaml")


def layout_for(profile: str):
    return build_layout(profiles.apply(copy.deepcopy(CFG), profile))


class ConventionTests(unittest.TestCase):
    def test_frame_is_declared(self):
        frame = conventions.FRAME
        self.assertEqual((frame["units"], frame["up_axis"], frame["handedness"]), ("m", "Z", "right"))
        self.assertIn("counter-clockwise", frame["heading"])

    def test_heading_is_counter_clockwise_from_east(self):
        self.assertAlmostEqual(conventions.heading_deg(1, 0), 0.0)
        self.assertAlmostEqual(conventions.heading_deg(0, 1), 90.0)
        fx, fy = conventions.forward(90.0)
        self.assertAlmostEqual(fx, 0.0, places=9)
        self.assertAlmostEqual(fy, 1.0)
        # left of "facing north" is west
        self.assertAlmostEqual(conventions.left(90.0)[0], -1.0)

    def test_quaternion_round_trip_and_sign(self):
        for heading in (-170.0, -90.0, 0.0, 33.0, 90.0, 179.0):
            q = conventions.quat_from_heading(heading)
            self.assertAlmostEqual(conventions.heading_from_quat(q), heading, places=6)
        w, x, y, z = conventions.quat_from_heading(90.0)
        self.assertGreater(z, 0.0)                    # +90 about +Z, not -90
        self.assertEqual((x, y), (0.0, 0.0))

    def test_browser_transform_is_a_rotation_not_a_mirror(self):
        east, north, up = (conventions.to_browser(v) for v in ((1, 0, 0), (0, 1, 0), (0, 0, 1)))
        self.assertEqual((east, north, up), ((1, 0, 0), (0, 0, -1), (0, 1, 0)))
        # right-handed: X x Y = Z must still hold after the transform
        cross = (east[1] * north[2] - east[2] * north[1],
                 east[2] * north[0] - east[0] * north[2],
                 east[0] * north[1] - east[1] * north[0])
        self.assertEqual(cross, up)
        self.assertEqual(conventions.from_browser(conventions.to_browser((3.0, -4.0, 5.0))),
                         (3.0, -4.0, 5.0))

    def test_local_to_world(self):
        x, y = conventions.local_to_world((10.0, 20.0), 90.0, (2.0, 1.0))   # 2 ahead, 1 left
        self.assertAlmostEqual(x, 9.0)
        self.assertAlmostEqual(y, 22.0)


class LayoutTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.layout = layout_for("pilot6_grid")

    def test_deterministic_with_stable_ids(self):
        again = layout_for("pilot6_grid")
        self.assertEqual(self.layout["fingerprint"], again["fingerprint"])
        ids = [r["id"] for r in self.layout["rows"]]
        self.assertEqual(len(ids), len(set(ids)))
        self.assertEqual(ids, [r["id"] for r in again["rows"]])
        self.assertEqual(self.layout["schema"], conventions.SCHEMA)

    def test_layout_is_asymmetric(self):
        """Mirroring the farm in x or in y must change it -- otherwise the
        mirrored-axis checks below prove nothing."""
        x0, y0, x1, y1 = self.layout["bounds"]

        def footprint(flip_x=False, flip_y=False):
            def at(x, y):
                return (round(x0 + x1 - x if flip_x else x, 1), round(y0 + y1 - y if flip_y else y, 1))
            marks = set()
            for r in self.layout["rows"]:
                marks |= {("row",) + at(r["x0"], r["y"]), ("row",) + at(r["x1"], r["y"])}
            for bay in self.layout["depot"]["bays"]:
                marks |= {("pad",) + at(*bay["pad"]), ("cabinet",) + at(*bay["cabinet"])}
            for item in self.layout["equipment"]:
                if item.get("pos"):
                    marks.add((item["kind"],) + at(*item["pos"][:2]))
            return marks
        self.assertNotEqual(footprint(), footprint(flip_x=True))
        self.assertNotEqual(footprint(), footprint(flip_y=True))
        self.assertNotEqual(footprint(), footprint(flip_x=True, flip_y=True))
        # ... and a bay is asymmetric in itself: the cabinet is on one side of the pad.
        bay = self.layout["depot"]["bays"][0]
        self.assertGreater(math.hypot(bay["cabinet"][0] - bay["pad"][0],
                                      bay["cabinet"][1] - bay["pad"][1]), 1.0)

    def test_configured_positions_are_kept_exactly(self):
        # The scene HARVEST sends every engine is built from the same config;
        # the layout must put each vehicle and charger exactly there.
        from harvest_integrations.simulators.isaac import contract, farm_scene
        cfg = profiles.apply(copy.deepcopy(CFG), "pilot6_grid")
        scene = contract.scene_from_config(cfg)
        self.assertEqual(farm_scene.matches_scene(self.layout, scene), [])
        self.assertEqual(len(scene["entities"]),
                         len(self.layout["tractors"]) + len(self.layout["chargers"]))
        moved = copy.deepcopy(scene)
        moved["entities"][0]["pose"] = [5.0, 5.0]
        moved["entities"][0]["home"] = [5.0, 5.0]
        self.assertTrue(farm_scene.matches_scene(self.layout, moved))

    def test_no_obstacle_on_a_goal(self):
        cfg = profiles.apply(copy.deepcopy(CFG), "pilot6_grid")
        goals = [[float(t["location"]["x"]), float(t["location"]["y"])] for t in cfg["tasks"]]
        self.assertEqual(validate_layout(self.layout, goals), [])
        half = self.layout["design"]["crossarm_width_m"] / 2.0
        for goal in goals:
            for row in self.layout["rows"]:
                inside = row["x0"] <= goal[0] <= row["x1"] and abs(goal[1] - row["y"]) < half
                self.assertFalse(inside, f"goal {goal} is inside {row['id']}")

    def test_every_profile_builds_and_names_itself(self):
        for profile in profiles.REGISTRY:
            layout = layout_for(profile)
            self.assertEqual(layout["profile"]["id"], profile)
            self.assertTrue(layout["rows"], profile)

    def test_profiles_change_equipment_with_the_energy_inputs(self):
        grid, solar, agri = (layout_for(p) for p in
                             ("pilot6_grid", "pilot6_offgrid_solar", "pilot6_agrivoltaics"))
        kinds = lambda layout: {e["kind"] for e in layout["equipment"]}      # noqa: E731
        # Baseline: 10.5 kW grid, no PV, no stationary storage -- in the numbers AND on the ground.
        self.assertEqual(grid["energy"]["grid_connection_kw"], 10.5)
        self.assertEqual(grid["energy"]["pv_peak_kw"], 0.0)
        self.assertEqual(grid["energy"]["storage_kwh"], 0.0)
        self.assertFalse(kinds(grid) & {"pv_ground", "pv_roof", "battery_storage", "agrivoltaic_canopy"})
        self.assertIsNotNone(grid["depot"]["grid_cabinet"])
        # The grid connection is not the charger power.
        self.assertNotIn(10.5, grid["energy"]["charger_kw"])
        # Off-grid: PV drawn because PV is simulated; no grid connection either way.
        self.assertGreater(solar["energy"]["pv_peak_kw"], 0.0)
        self.assertFalse(solar["energy"]["grid_connected"])
        self.assertTrue(kinds(solar) & {"pv_ground", "pv_roof"})
        self.assertEqual("battery_storage" in kinds(solar), solar["energy"]["storage_kwh"] > 0.0)
        # Agrivoltaics: panels over selected rows only, and labelled a study.
        self.assertIn("agrivoltaic_canopy", kinds(agri))
        flagged = [r for r in agri["rows"] if r["agrivoltaic"]]
        self.assertTrue(0 < len(flagged) < len(agri["rows"]))
        self.assertTrue(agri["profile"]["study"])
        self.assertFalse(grid["profile"]["study"])

    def test_pilot_battery_preset(self):
        energy = self.layout["energy"]
        packs = energy["tractor_battery_packs"]
        self.assertEqual(energy["tractor_battery_kwh"], 44.0)
        self.assertEqual(energy["tractor_battery_voltage_v"], 96)
        self.assertEqual((packs["count"], packs["capacity_kwh"], packs["voltage_v"], packs["wiring"]),
                         (4, 11.0, 24, "series"))
        self.assertEqual(packs["count"] * packs["capacity_kwh"], energy["tractor_battery_kwh"])
        self.assertEqual(packs["count"] * packs["voltage_v"], energy["tractor_battery_voltage_v"])

    def test_default_profile_keeps_the_existing_config(self):
        # Only a label is added (which farm this is); every input is untouched.
        applied = profiles.apply(copy.deepcopy(CFG), "default")
        self.assertEqual(applied["farm"].pop("profile")["id"], "default")
        base = copy.deepcopy(CFG)
        base.setdefault("farm", {})
        self.assertEqual(applied, base)
        self.assertEqual(profiles.DEFAULT_PROFILE, "default")

    def test_equipment_says_whether_it_is_simulated(self):
        for layout in (self.layout, layout_for("pilot6_offgrid_solar")):
            for item in layout["equipment"]:
                self.assertIn(item["role"], ("simulated", "decorative"), item["id"])
                if item["role"] == "simulated":
                    self.assertTrue(item.get("sim_ref"), item["id"])


class RouteTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.layout = layout_for("pilot6_grid")
        cls.routes = RouteMap(cls.layout)
        cfg = profiles.apply(copy.deepcopy(CFG), "pilot6_grid")
        cls.goals = [[float(t["location"]["x"]), float(t["location"]["y"])] for t in cfg["tasks"]]

    def _clear_of_rows(self, points, margin):
        half = self.layout["design"]["crossarm_width_m"] / 2.0
        for a, b in zip(points, points[1:]):
            steps = max(1, int(math.hypot(b[0] - a[0], b[1] - a[1]) / 0.25))
            for k in range(steps + 1):
                x = a[0] + (b[0] - a[0]) * k / steps
                y = a[1] + (b[1] - a[1]) * k / steps
                for row in self.layout["rows"]:
                    if row["x0"] <= x <= row["x1"] and abs(y - row["y"]) < half * margin:
                        return f"({x:.1f}, {y:.1f}) is inside {row['id']}"
        return None

    def test_every_goal_is_reachable_without_crossing_a_vine_row(self):
        for tractor in self.layout["tractors"]:
            for goal in self.goals:
                plan = self.routes.plan(tractor["home"], goal)
                self.assertTrue(plan["ok"], plan.get("reason"))
                self.assertEqual(plan["points"][0], [float(v) for v in tractor["home"]])
                self.assertLessEqual(plan["goal_offset_m"], 6.0)
                self.assertIsNone(self._clear_of_rows(plan["points"], 0.5))
                self.assertAlmostEqual(plan["length_m"], route_length(plan["points"]), delta=0.5)

    def test_chargers_are_reachable_from_every_goal(self):
        for charger in self.layout["chargers"]:
            for goal in self.goals:
                plan = self.routes.plan(goal, charger["pose"])
                self.assertTrue(plan["ok"], plan.get("reason"))
                end = plan["points"][-1]
                self.assertLess(math.hypot(end[0] - charger["pose"][0], end[1] - charger["pose"][1]), 0.6)

    def test_deterministic(self):
        a = self.routes.plan(self.layout["tractors"][0]["home"], self.goals[0])
        b = RouteMap(self.layout).plan(self.layout["tractors"][0]["home"], self.goals[0])
        self.assertEqual(a, b)

    def test_a_route_goes_round_not_through(self):
        row = self.layout["rows"][3]
        mid = (row["x0"] + row["x1"]) / 2.0
        plan = self.routes.plan([mid, row["y"] - 2.5], [mid, row["y"] + 2.5])
        self.assertTrue(plan["ok"])
        self.assertGreater(plan["length_m"], 20.0)       # 5 m as the crow flies
        self.assertIsNone(self._clear_of_rows(plan["points"], 0.5))


class CrossTrackTests(unittest.TestCase):
    """What the farm map draws as a track can be driven; what only looks like
    one is a gap that the anchors of the vine rows close."""

    def tow(self, layout, points):
        """Can tractor and trailer drive this polyline?"""
        heading = math.degrees(math.atan2(points[1][1] - points[0][1], points[1][0] - points[0][0]))
        return plan_tow_path(points, heading, shapes=[
            s for s in inventory.collision_shapes(layout) if s.get("route", True)])

    def test_every_drawn_track_is_free_from_end_to_end_also_with_a_trailer(self):
        drawn = 0
        for profile in profiles.REGISTRY:
            layout = layout_for(profile)
            routes = RouteMap(layout)
            for track in layout["tracks"]:
                x0, y0, x1, y1 = track["rect"]
                x, y = (x0 + x1) / 2, (y0 + y1) / 2
                ends = [(x, y0 + 3), (x, y1 - 3)] if y1 - y0 > x1 - x0 else [(x0 + 3, y), (x1 - 3, y)]
                drawn += 1
                with self.subTest(profile=profile, track=track["id"]):
                    self.assertTrue(routes.segment_free(*ends))
                    self.assertTrue(self.tow(layout, ends).ok)
                    self.assertTrue(self.tow(layout, ends[::-1]).ok)
        self.assertGreaterEqual(drawn, 6)

    def test_a_trailer_can_turn_from_one_drawn_track_into_the_other(self):
        layout = layout_for("pilot6_grid")
        main_track, cross = (next(t["rect"] for t in layout["tracks"] if t["id"] == name)
                             for name in ("track_main", "track_cross"))
        x, y = (main_track[0] + main_track[2]) / 2, (cross[1] + cross[3]) / 2
        for side in (-30, 30):
            for route in ([(x + side, y), (x, y), (x, y + 30)], [(x, y + 30), (x, y), (x + side, y)]):
                with self.subTest(route=route):
                    path = self.tow(layout, route)
                    self.assertTrue(path.ok, path.reason)
                    self.assertGreater(path.min_clearance_m, 2.0)

    def two_blocks(self, tracks):
        """TEST FIXTURE: two blocks of four rows, 4 m from row end to row end
        as between the blocks of the default farm."""
        return build_layout({"farm": {
            "map": {"width_m": 140, "height_m": 60},
            "layout": {"crop": "kiwi", "yard": [2, 2, 14, 10], "tracks": tracks, "parcels": [
                {"id": "west", "rect": [16, 20, 70, 40]}, {"id": "east", "rect": [70, 20, 124, 40]}]}},
            "tractors": {"fleet": [{"id": "tractor_1", "initial_location": {"x": 8, "y": 6}}]}})

    def test_a_cross_track_is_a_shortcut_and_a_gap_between_blocks_is_none(self):
        start, goal = (60.0, 25.0), (60.0, 35.0)               # two lanes further on, same block
        gap = self.two_blocks([])
        ends = sorted({r["x1"] for r in gap["rows"] if r["parcel"] == "west"}
                      | {r["x0"] for r in gap["rows"] if r["parcel"] == "east"})
        self.assertAlmostEqual(ends[1] - ends[0], 4.0)
        self.assertFalse(RouteMap(gap).segment_free((70, 25), (70, 35)))
        round_the_end = RouteMap(gap).plan(start, goal)

        track = self.two_blocks([{"id": "track_cross", "rect": [66, 14, 74, 46]}])
        self.assertTrue(RouteMap(track).segment_free((70, 25), (70, 35)))
        shortcut = RouteMap(track).plan(start, goal)
        self.assertTrue(round_the_end["ok"] and shortcut["ok"])
        self.assertLess(shortcut["length_m"], 45.0)
        self.assertGreater(round_the_end["length_m"], 2 * shortcut["length_m"])
        self.assertTrue(any(66 <= x <= 74 for x, _ in shortcut["points"]))
        path = self.tow(track, shortcut["points"])
        self.assertTrue(path.ok, (path.reason, path.where))     # and there is room for the trailer


class InventoryExportTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.layout = layout_for("pilot6_grid")
        cls.meshes = asset_lib.build_all()

    def test_instances_use_known_assets_and_unique_ids(self):
        placed = inventory.instances(self.layout)
        seen = set()
        for asset, items in placed.items():
            self.assertIn(asset, self.meshes, asset)
            for item in items:
                self.assertNotIn(item["id"], seen)
                seen.add(item["id"])
                self.assertEqual(len(item["pos"]), 3)
        x0, y0, x1, y1 = self.layout["bounds"]
        for item in placed["vine"]:
            self.assertTrue(x0 <= item["pos"][0] <= x1 and y0 <= item["pos"][1] <= y1)

    def test_one_vine_per_station_on_its_row(self):
        rows = {r["id"]: r for r in self.layout["rows"]}
        for item in inventory.instances(self.layout)["vine"]:
            row = rows[item["id"].rsplit("/", 1)[0]]
            self.assertAlmostEqual(item["pos"][1], row["y"], delta=0.35)
            self.assertTrue(row["x0"] - 0.5 <= item["pos"][0] <= row["x1"] + 0.5)

    def test_collision_is_simplified_and_from_the_same_layout(self):
        shapes = inventory.collision_shapes(self.layout)
        trellis = [s for s in shapes if s["kind"] == "trellis"]
        self.assertEqual(len(trellis), len(self.layout["rows"]))       # one wall per row, not per vine
        self.assertLess(len(shapes), 80)
        rows = {r["id"]: r for r in self.layout["rows"]}
        for shape in trellis:
            row = rows[shape["id"].rsplit("/", 1)[0]]
            self.assertAlmostEqual(shape["pos"][1], row["y"])
            self.assertAlmostEqual(shape["pos"][0], (row["x0"] + row["x1"]) / 2.0)
            self.assertGreaterEqual(shape["size"][0], row["x1"] - row["x0"])
        for shape in shapes:
            self.assertIn(shape["type"], ("box", "cylinder"))

    def test_packaged_bundle_matches_the_code(self):
        manifest = export.packaged_manifest()
        self.assertIsNotNone(manifest, "run: python -m harvest_integrations.farm build")
        self.assertEqual(manifest["fingerprint"], export.geometry_fingerprint(self.meshes))
        self.assertEqual(manifest["version"], asset_lib.VERSION)
        self.assertEqual(manifest["frame"]["up_axis"], "Z")
        glb = (export.ASSET_DIR / manifest["glb"]["file"]).read_bytes()
        self.assertEqual(len(glb), manifest["glb"]["bytes"])
        self.assertLess(len(glb), 3 * 1024 * 1024)                    # a compact bundle

    def test_glb_holds_every_asset_at_true_scale(self):
        parsed = export.read_glb(export.build_glb(self.meshes))
        names = {node["name"] for node in parsed["json"]["nodes"]}
        for asset in self.meshes:
            self.assertIn(asset, names)
        # glb_positions undoes the Y-up conversion: x forward, y left, z up, metres
        xs, ys, zs = zip(*export.glb_positions(parsed, "zetrabot"))
        self.assertAlmostEqual(max(zs), VEHICLE["frame_height_m"], delta=0.25)
        self.assertGreaterEqual(min(zs), 0.0)
        self.assertGreater(max(xs) - min(xs), VEHICLE["length_m"] * 0.95)
        self.assertLess(max(ys) - min(ys), VEHICLE["width_m"] * 1.15)
        # ... and the file itself is Y-up, as glTF requires: height is in Y there.
        node = next(n for n in parsed["json"]["nodes"] if n["name"] == "zetrabot")
        tops = [parsed["json"]["accessors"][prim["attributes"]["POSITION"]]["max"][1]
                for prim in parsed["json"]["meshes"][node["mesh"]]["primitives"]]
        self.assertAlmostEqual(max(tops), max(zs), places=3)
        wheel = export.glb_positions(parsed, "zetrabot_wheel")
        self.assertAlmostEqual(max(p[2] for p in wheel), VEHICLE["wheel_radius_m"], delta=0.03)

    def test_asymmetric_asset_is_not_mirrored_between_exports(self):
        """The charger cabinet faces +x.  Its geometry must be on the same side
        of the same axis in the source mesh and in the GLB once the Y-up
        conversion is undone -- a flipped sign would move the centroid."""
        mesh = self.meshes["charger_cabinet"]
        source = [p for part in mesh.parts.values() for p in part["p"]]
        parsed = export.read_glb(export.build_glb(self.meshes))
        from_glb = export.glb_positions(parsed, "charger_cabinet")

        def moments(points):
            n = len(points)
            return tuple(round(sum(p[k] for p in points) / n, 3) for k in range(3))
        a, b = moments(source), moments(from_glb)
        for k in range(3):
            self.assertAlmostEqual(a[k], b[k], delta=0.02)
        self.assertGreater(abs(a[0]), 0.05)                           # genuinely asymmetric in x
        self.assertGreater(a[2], 0.3)                                 # and standing up, not lying down

    def test_usd_layers_agree_with_the_layout(self):
        fingerprint = export.geometry_fingerprint(self.meshes)
        assets = export.build_asset_usda(self.meshes, fingerprint)
        farm = export.build_farm_usda(self.layout, assets_fingerprint=fingerprint)
        for text in (assets, farm):
            self.assertIn('upAxis = "Z"', text)
            self.assertIn("metersPerUnit = 1", text)
        self.assertIn(f'harvest_assets_fingerprint = "{fingerprint}"', assets)
        self.assertIn(f'harvest_layout_fingerprint = "{self.layout["fingerprint"]}"', farm)
        self.assertIn(f'harvest_assets_fingerprint = "{fingerprint}"', farm)
        self.assertIn("PointInstancer", farm)
        self.assertIn("PhysicsCollisionAPI", farm)
        # nothing dynamic and no task in the farm layer
        for word in ("tractor_1", "task_", "zetrabot"):
            self.assertNotIn(word, farm)
        # every instanced id of the inventory is in the layer
        for asset, items in inventory.instances(self.layout).items():
            if items:
                self.assertIn(json.dumps(items[0]["id"]), farm)
        # bindings stay inside each asset, so they survive a reference
        self.assertNotIn("rel material:binding = </FarmAssets/Looks/", assets)

    def test_changing_tasks_does_not_change_the_farm_layer(self):
        cfg = profiles.apply(copy.deepcopy(CFG), "pilot6_grid")
        cfg["tasks"] = cfg["tasks"][:2]
        other = build_layout(cfg)
        self.assertEqual(other["fingerprint"], self.layout["fingerprint"])
        self.assertEqual(export.build_farm_usda(other), export.build_farm_usda(self.layout))

    def test_vehicle_variants_and_provenance(self):
        for name in ("zetrabot", "zetrabot_lod1", "zetrabot_lod2", "zetrabot_wheel"):
            self.assertIn(name, self.meshes)
        tris = [sum(len(p["i"]) for p in self.meshes[n].parts.values())
                for n in ("zetrabot", "zetrabot_lod1", "zetrabot_lod2")]
        self.assertTrue(tris[0] > tris[1] > tris[2], tris)
        for key in ("source", "license", "vehicle"):
            self.assertTrue(asset_lib.PROVENANCE.get(key), key)
        self.assertIn("approximation", asset_lib.PROVENANCE["vehicle"])
        self.assertEqual(len(asset_lib.wheel_positions()), 4)


if __name__ == "__main__":
    unittest.main()
