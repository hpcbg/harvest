"""The simulation-only driving dataset: recorder, reader/validator, scenario
and the CPU software renderer.

Everything here runs offline on the CPU.  The rendered episode is small
(quarter-size images, 1 Hz, 20 s).  Needs numpy and Pillow for the image
parts; those tests are skipped -- visibly -- when either is missing.
"""
from __future__ import annotations

import copy
import json
import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

from harvest_integrations import dataset
from harvest_integrations.dataset import reader, recorder, scenario
from harvest_integrations.farm import sensors
from tests.test_sim_engines import CFG, LAYOUT, REPO, SCENE, _mujoco_python

try:
    import numpy as np
    from PIL import Image
    IMAGES = True
except ImportError:                                             # pragma: no cover
    IMAGES = False
NEEDS_IMAGES = unittest.skipUnless(IMAGES, "numpy and Pillow are not installed "
                                           "(pip install -r requirements-dataset.txt)")


class Workspace(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(tempfile.mkdtemp(prefix="harvest-dataset-"))
        cls.addClassCleanup(lambda: shutil.rmtree(cls.tmp, ignore_errors=True))

    @classmethod
    def record(cls, name, **options):
        options.setdefault("render", False)
        options.setdefault("sample_hz", 1.0)
        return recorder.record_episode(layout=LAYOUT, scene=SCENE, profile="pilot6_grid",
                                       out=str(cls.tmp / name), **options)


def measured(doc):
    return [(f["tick"], f["mount_id"], f["measured"]) for f in reader.load(doc["path"])["frames"]]


class TestScenario(unittest.TestCase):
    def test_the_four_phases_in_order_and_only_supported_manoeuvres(self):
        plan = scenario.build("orchard_tow", LAYOUT, SCENE, "tractor_1", 7)
        self.assertEqual([p["name"] for p in plan["phases"]],
                         ["row_following", "headland_turn", "trailer_maneuver", "depot_approach"])
        tow = plan["phases"][2]["goal"]
        self.assertEqual(tow["implement"], "trailer")
        self.assertIsNone(plan["phases"][0]["goal"]["implement"])
        self.assertEqual(plan["phases"][3]["goal"]["activity"], "charging")
        self.assertIn(plan["phases"][3]["goal"]["docked_charger"],
                      [e["id"] for e in SCENE["entities"] if e["kind"] == "charger"])
        # row following and the headland turn use ADJACENT lanes of one parcel
        a, b = plan["phases"][0]["goal"]["target"], plan["phases"][1]["goal"]["target"]
        self.assertGreater(abs(a[1] - b[1]), 2.0)
        self.assertLess(abs(a[1] - b[1]), 8.0)
        x0, y0, x1, y1 = LAYOUT["bounds"]
        for phase in plan["phases"]:
            x, y = phase["goal"]["target"]
            self.assertTrue(x0 <= x <= x1 and y0 <= y <= y1)
            self.assertGreater(phase["timeout_s"], 0)
        self.assertNotIn("revers", json.dumps(plan).lower())    # no engine reverses

    def test_seeded_and_reproducible(self):
        one = scenario.build("orchard_tow", LAYOUT, SCENE, "tractor_1", 7)
        self.assertEqual(one, scenario.build("orchard_tow", copy.deepcopy(LAYOUT), SCENE, "tractor_1", 7))
        targets = {json.dumps([p["goal"]["target"] for p in
                               scenario.build("orchard_tow", LAYOUT, SCENE, "tractor_1", s)["phases"]])
                   for s in range(6)}
        self.assertGreater(len(targets), 3)

    def test_unknown_scenario(self):
        with self.assertRaises(ValueError):
            scenario.build("moon_landing", LAYOUT, SCENE, "tractor_1", 0)


class TestStatesOnlyEpisode(Workspace):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.doc = cls.record("lw7", engine="lightweight", seed=7)
        cls.episode = reader.load(cls.doc["path"])
        cls.frames = cls.episode["frames"]

    def test_the_whole_scenario_runs_and_ends_for_the_stated_reason(self):
        self.assertEqual(self.doc["termination_reason"], "scenario_completed")
        self.assertEqual([(p["name"], p["outcome"]) for p in self.doc["phases"]],
                         [("row_following", "reached"), ("headland_turn", "reached"),
                          ("trailer_maneuver", "reached"), ("depot_approach", "reached")])
        self.assertEqual(self.doc["counts"]["dropped_frames"], 0)
        self.assertEqual(self.doc["counts"]["gaps"], 0)
        self.assertEqual(self.doc["counts"]["write_errors"], 0)
        self.assertLessEqual(self.doc["counts"]["queue_high_water"], self.doc["limits"]["queue_size"] + 1)
        self.assertEqual(self.doc["counts"]["frames"], len(self.frames))
        self.assertAlmostEqual(self.doc["sim_seconds"], self.doc["counts"]["ticks"] / 30.0, places=2)

    def test_backend_renderer_and_control_source_are_three_separate_things(self):
        self.assertEqual(self.doc["schema"], dataset.SCHEMA)
        self.assertEqual(self.doc["simulation_backend"]["id"], "lightweight")
        self.assertEqual(self.doc["simulation_backend"]["motion_model"], "kinematic")
        self.assertIsNone(self.doc["image_renderer"]["id"])
        self.assertFalse(self.doc["image_renderer"]["available"])
        self.assertTrue(self.doc["image_renderer"]["reason"])
        control = self.doc["control_source"]
        self.assertEqual(control["id"], "scripted_goals+engine_route_follower")
        self.assertFalse(control["human_driver"])
        self.assertFalse(control["real_vehicle"])
        self.assertIn("no actuator", control["low_level"])
        self.assertTrue(self.doc["simulation_only"])

    def test_episode_metadata(self):
        for key in ("session_id", "episode_id", "seed", "profile", "layout_fingerprint", "tractor_id",
                    "mounts", "timing", "units", "not_simulated", "limits", "files", "claims"):
            self.assertIn(key, self.doc)
        self.assertEqual((self.doc["seed"], self.doc["profile"], self.doc["tractor_id"]),
                         (7, "pilot6_grid", "tractor_1"))
        self.assertEqual(self.doc["layout_fingerprint"], LAYOUT["fingerprint"])
        self.assertEqual(self.doc["mounts"], ["front_rgb", "rear_rgb"])
        self.assertEqual(self.doc["timing"]["ticks_per_sample"], 30)
        self.assertIn("END", self.doc["timing"]["measured"])
        self.assertIn("DURING", self.doc["timing"]["commanded"])
        self.assertIn("No trained or validated driver", self.doc["claims"])
        for unit_key in ("pose_m", "heading_deg", "speed_mps", "yaw_rate_dps", "hitch_angle_deg",
                         "wheel_speed_left_rps", "sim_time_s"):
            self.assertTrue(self.doc["units"][unit_key])

    def test_every_record_identifies_itself(self):
        for frame in self.frames[:6] + self.frames[-6:]:
            self.assertEqual(frame["schema"], dataset.SCHEMA)
            self.assertEqual((frame["session_id"], frame["episode_id"]),
                             (self.doc["session_id"], self.doc["episode_id"]))
            self.assertEqual(frame["tractor_id"], "tractor_1")
            self.assertIn(frame["mount_id"], ("front_rgb", "rear_rgb"))
            self.assertEqual(frame["calibration_version"], sensors.CALIBRATION_VERSION)
            self.assertAlmostEqual(frame["sim_time_s"], frame["tick"] / 30.0, places=5)
            self.assertIsNone(frame["image"])                   # states only: no invented path
            self.assertIn(frame["phase"], [p["name"] for p in self.doc["phases"]])
        self.assertEqual([f["seq"] for f in self.frames], list(range(len(self.frames))))

    def test_commanded_measured_and_derived_are_kept_apart(self):
        frame = self.frames[40]
        self.assertEqual(set(frame["measured"]) & set(frame["commanded"]), set())
        for key in ("pose_m", "heading_deg", "speed_mps", "yaw_rate_dps", "hitch_angle_deg",
                    "trailer_attachment", "blocked", "battery_soc_pct"):
            self.assertIn(key, frame["measured"])
        for key in ("goal_xy_m", "activity", "forward_speed_mps", "yaw_rate_rps",
                    "wheel_speed_left_rps", "wheel_speed_right_rps", "steering_angle_deg"):
            self.assertIn(key, frame["commanded"])
        self.assertNotIn("derived", frame)
        self.assertNotIn("planned_route", json.dumps(frame))    # no privileged hints in the records
        note = self.episode["annotations"][frame["tick"]]
        self.assertEqual(set(note["derived"]), {"curvature_1pm", "distance_to_goal_m", "at_goal"})
        self.assertIn("planned_route", note["privileged"])
        self.assertEqual(len(self.episode["annotations"]), len(self.frames) // 2)

    def test_what_is_not_simulated_is_null_and_listed_never_zero(self):
        for frame in self.frames:
            self.assertIsNone(frame["measured"]["battery_soc_pct"])
            self.assertIsNone(frame["commanded"]["steering_angle_deg"])
            for key in ("forward_speed_mps", "yaw_rate_rps", "wheel_speed_left_rps",
                        "wheel_speed_right_rps"):
                self.assertIsNone(frame["commanded"][key])      # a kinematic engine commands nothing
                self.assertIn(f"commanded.{key}", frame["missing"])
            self.assertIn("measured.battery_soc_pct", frame["missing"])
            for name in frame["missing"]:
                group, key = name.split(".", 1)
                self.assertIsNone(frame[group][key])
            for group in ("measured", "commanded"):
                for key, value in frame[group].items():
                    if value is None:
                        self.assertIn(f"{group}.{key}", frame["missing"])
        for name in ("measured.battery_soc_pct", "commanded.steering_angle_deg"):
            self.assertIn(name, self.doc["not_simulated"])

    def test_the_hitch_angle_exists_only_while_a_trailer_is_coupled(self):
        towing = [f for f in self.frames if f["phase"] == "trailer_maneuver"
                  and f["measured"]["trailer_attachment"] == "attached"]
        self.assertGreater(len(towing), 20)
        angles = [f["measured"]["hitch_angle_deg"] for f in towing]
        self.assertTrue(all(a is not None for a in angles))
        self.assertGreater(max(abs(a) for a in angles), 5.0)
        self.assertEqual({f["measured"]["trailer_source"] for f in towing}, {"constrained_model"})
        for frame in self.frames:
            if frame["phase"] == "row_following":
                self.assertIsNone(frame["measured"]["hitch_angle_deg"])
                self.assertEqual(frame["measured"]["trailer_attachment"], "none")

    def test_camera_pairs_share_a_tick_with_zero_offset(self):
        groups = {}
        for frame in self.frames:
            groups.setdefault(frame["sync_group"], []).append(frame)
            self.assertEqual(frame["sync_group"], frame["tick"])
            self.assertEqual(frame["sync_offset_s"], 0.0)
        for rows in groups.values():
            self.assertEqual([r["mount_id"] for r in rows], ["front_rgb", "rear_rgb"])
            self.assertEqual(rows[0]["measured"], rows[1]["measured"])
            self.assertEqual(rows[0]["sim_time_s"], rows[1]["sim_time_s"])

    def test_validator_passes_and_summarises(self):
        report = reader.validate(self.episode)
        self.assertTrue(report["ok"], report["problems"])
        self.assertEqual(report["frames"], len(self.frames))
        self.assertEqual(report["samples"], len(self.frames) // 2)
        self.assertEqual((report["synchronised_samples"], report["rejected_samples"]),
                         (report["samples"], 0))
        self.assertEqual((report["gaps"], report["dropped_frames"], report["max_sync_offset_s"]),
                         (0, 0, 0.0))
        self.assertEqual((report["backend"], report["renderer"]), ("lightweight", None))
        self.assertEqual(report["labels_present"]["measured.battery_soc_pct"], 0)
        self.assertEqual(report["labels_present"]["commanded.forward_speed_mps"], 0)
        self.assertEqual(report["labels_present"]["measured.pose_m"], report["samples"])
        self.assertIn("measured.battery_soc_pct", report["never_simulated"])
        self.assertTrue(any("no images" in w for w in report["warnings"]))
        self.assertEqual(report["termination_reason"], "scenario_completed")

    def test_actions_are_aligned_with_the_observation_before_them(self):
        pairs = reader.aligned_pairs(self.episode)
        front = [f for f in self.frames if f["mount_id"] == "front_rgb"]
        self.assertEqual(len(pairs), len(front) - 1)
        for i in (0, 5, len(pairs) - 1):
            self.assertEqual(pairs[i]["tick"], front[i]["tick"])
            self.assertIs(pairs[i]["observation"], front[i]["measured"])
            self.assertIs(pairs[i]["action"], front[i + 1]["commanded"])
            self.assertIs(pairs[i]["next_state"], front[i + 1]["measured"])
            self.assertAlmostEqual(pairs[i]["dt_s"], 1.0, places=5)
            self.assertFalse(pairs[i]["action_available"])      # Lightweight: no control inputs
        # a pair is never formed across a gap
        holed = dict(self.episode)
        holed["frames"] = [f for f in self.frames if f["tick"] != front[10]["tick"]]
        gapped = reader.aligned_pairs(holed)
        self.assertEqual(len(gapped), len(pairs) - 2)
        self.assertNotIn(front[9]["tick"], [p["tick"] for p in gapped])
        self.assertTrue(any("gap" in w for w in reader.validate(holed)["warnings"]))
        self.assertEqual(len(reader.aligned_pairs(self.episode, "rear_rgb")), len(pairs))

    def test_the_validator_catches_broken_time_identity_and_calibration(self):
        def broken(change):
            copy_ = copy.deepcopy({k: v for k, v in self.episode.items() if k != "path"})
            copy_["path"] = self.episode["path"]
            change(copy_)
            return reader.validate(copy_)

        def swap_time(e):
            e["frames"][20]["sim_time_s"] = e["frames"][10]["sim_time_s"]
        report = broken(swap_time)
        self.assertFalse(report["ok"])
        self.assertTrue(any("strictly increasing" in p for p in report["problems"]))

        def spoil_rotation(e):
            e["calibration"]["mounts"]["front_rgb"]["rotation_body_from_camera"][0][0] += 0.2
        self.assertTrue(any("orthonormal" in p for p in broken(spoil_rotation)["problems"]))

        def mirror(e):
            r = e["calibration"]["mounts"]["rear_rgb"]["rotation_body_from_camera"]
            for row in r:
                row[0] = -row[0]
        self.assertTrue(any("right-handed" in p for p in broken(mirror)["problems"]))

        def wrong_focal(e):
            e["calibration"]["mounts"]["front_rgb"]["intrinsics"]["fx"] = 500.0
        self.assertTrue(any("field of view" in p for p in broken(wrong_focal)["problems"]))

        def off_centre(e):
            e["calibration"]["mounts"]["front_rgb"]["intrinsics"]["cx"] = 300.0
        self.assertTrue(any("principal point" in p for p in broken(off_centre)["problems"]))

        def other_episode(e):
            e["frames"][3]["episode_id"] = "ep-someone-else"
        self.assertTrue(any("another episode" in p for p in broken(other_episode)["problems"]))

        def renumber(e):
            e["frames"][3]["seq"] = 99
        self.assertFalse(broken(renumber)["ok"])

        def schema(e):
            e["episode"]["schema"] = "something/9"
        self.assertFalse(broken(schema)["ok"])

        def lone_camera(e):
            e["frames"] = [f for f in e["frames"] if not (f["tick"] == 300 and f["mount_id"] == "rear_rgb")]
            for seq, frame in enumerate(e["frames"]):
                frame["seq"] = seq
        report = broken(lone_camera)
        self.assertEqual(report["rejected_samples"], 1)
        self.assertTrue(any("must not be used as camera pairs" in w for w in report["warnings"]))

        def constant(e):
            for frame in e["frames"]:
                frame["measured"]["battery_soc_pct"] = 80.0
        report = broken(constant)
        self.assertIn("measured.battery_soc_pct", report["static_labels"])
        self.assertTrue(any("do not use as a label" in w for w in report["warnings"]))

    def test_calibration_file_is_the_manifest_of_the_recorded_mounts(self):
        calibration = self.episode["calibration"]
        self.assertEqual(calibration["schema"], sensors.SCHEMA)
        self.assertEqual(list(calibration["mounts"]), ["front_rgb", "rear_rgb"])
        self.assertEqual(calibration["mounts"]["front_rgb"]["translation_m"],
                         sensors.MOUNTS["front_rgb"]["translation_m"])
        self.assertIn("estimate", calibration["basis"])
        self.assertIsNone(calibration["image_scale"])           # no images were made

    def test_same_seed_same_states_other_seed_other_drive(self):
        again = self.record("lw7-again", engine="lightweight", seed=7)
        self.assertEqual(measured(again), measured(self.doc))
        self.assertNotEqual(again["episode_id"], self.doc["episode_id"])
        self.assertNotEqual(again["session_id"], self.doc["session_id"])
        other = self.record("lw8", engine="lightweight", seed=8)
        self.assertNotEqual([p["goal"] for p in other["phases"]], [p["goal"] for p in self.doc["phases"]])
        self.assertNotEqual(measured(other), measured(self.doc))


class TestLimitsAndRefusals(Workspace):
    def test_max_seconds_and_max_frames_end_the_episode_and_say_so(self):
        short = self.record("short", max_seconds=12.0)
        self.assertEqual(short["termination_reason"], "max_seconds")
        self.assertEqual(short["sim_seconds"], 12.0)
        self.assertEqual(short["counts"]["frames"], 24)
        self.assertEqual(short["phases"][-1]["outcome"], "max_seconds")
        self.assertEqual(len(short["phases"]), 1)
        few = self.record("few", max_frames=10)
        self.assertEqual(few["termination_reason"], "max_frames")
        self.assertEqual(few["counts"]["frames"], 10)
        self.assertTrue(reader.validate(reader.load(few["path"]))["ok"])
        tiny = self.record("tiny", max_bytes=2000)
        self.assertEqual(tiny["termination_reason"], "max_bytes")
        self.assertLess(tiny["bytes"], 20000)

    def test_sampling_is_configurable(self):
        fast = self.record("fast", sample_hz=5.0, max_seconds=4.0, mounts=["front_rgb"])
        self.assertEqual(fast["counts"]["frames"], 20)
        self.assertEqual(fast["timing"]["ticks_per_sample"], 6)
        self.assertEqual(fast["mounts"], ["front_rgb"])

    def test_refusals(self):
        cases = {
            "unknown mount": dict(mounts=["front_rgb", "periscope"]),
            "no mounts": dict(mounts=[]),
            "isaac records natively, not here": dict(engine="isaac"),
            "unknown engine": dict(engine="/usr/bin/python3"),
            "sample rate that does not divide": dict(sample_hz=7.0),
            "sample rate above the simulation rate": dict(sample_hz=60.0),
            "unknown tractor": dict(tractor="tractor_99"),
        }
        for name, options in cases.items():
            with self.subTest(case=name):
                with self.assertRaises(recorder.RecordingError):
                    self.record("refused-" + name.split()[0], **options)
        with self.assertRaises(ValueError):
            self.record("refused-scenario", scenario="moon_landing")

    def test_a_recording_never_writes_into_something_that_exists(self):
        occupied = self.tmp / "occupied"
        occupied.mkdir()
        (occupied / "thesis.txt").write_text("mine")
        with self.assertRaises(recorder.RecordingError):
            self.record("occupied")
        self.assertEqual(sorted(p.name for p in occupied.iterdir()), ["thesis.txt"])
        (self.tmp / "a-file").write_text("x")
        with self.assertRaises(recorder.RecordingError):
            self.record("a-file")
        empty = self.tmp / "empty"
        empty.mkdir()
        self.assertEqual(recorder.safe_output_dir(str(empty), "ep-x"), empty.resolve())
        self.assertEqual(recorder.safe_output_dir(None, "ep-x"), recorder.DEFAULT_ROOT / "ep-x")
        self.assertEqual(recorder.DEFAULT_ROOT, REPO / "datasets")


class TestSplit(Workspace):
    def test_split_is_by_episode_and_stable(self):
        paths = []
        for k in range(40):
            folder = self.tmp / f"split-{k:02d}"
            folder.mkdir()
            (folder / "episode.json").write_text(json.dumps({"episode_id": f"ep-{k:04d}"}))
            paths.append(str(folder))
        split = reader.split(paths, validation_fraction=0.25)
        self.assertEqual(sorted(split["train"] + split["validation"]), sorted(paths))
        self.assertFalse(set(split["train"]) & set(split["validation"]))
        self.assertTrue(4 <= len(split["validation"]) <= 18)
        self.assertEqual(split, reader.split(reversed(paths), validation_fraction=0.25))
        # adding episodes later never moves one that was already placed
        fewer = reader.split(paths[:15], validation_fraction=0.25)
        for side in ("train", "validation"):
            self.assertTrue(set(fewer[side]) <= set(split[side]))
        self.assertEqual(reader.split(paths, 0.0)["validation"], [])

    def test_the_same_drive_on_two_engines_stays_on_one_side(self):
        paths = []
        for seed in range(12):
            for engine in ("lightweight", "mujoco"):
                folder = self.tmp / f"twin-{seed}-{engine}"
                folder.mkdir()
                (folder / "episode.json").write_text(json.dumps({
                    "episode_id": f"ep-{seed}-{engine}", "seed": seed, "profile": "pilot6_grid",
                    "scenario": {"name": "orchard_tow"}}))
                paths.append(str(folder))
        split = reader.split(paths, validation_fraction=0.4)
        self.assertTrue(split["train"] and split["validation"])
        for side in split.values():
            names = [Path(p).name.rsplit("-", 1)[0] for p in side]
            self.assertTrue(all(names.count(n) == 2 for n in names))

    def test_one_tick_of_jitter_is_not_a_gap_but_a_lost_sample_is(self):
        self.assertFalse(reader.is_gap(60, 61))
        self.assertTrue(reader.is_gap(122, 61))
        self.assertTrue(reader.is_gap(7, 6))


@NEEDS_IMAGES
class TestRenderedEpisode(Workspace):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.doc = cls.record("rendered", engine="lightweight", seed=7, render=True, scale=0.25,
                             max_seconds=20.0)
        cls.episode = reader.load(cls.doc["path"])
        cls.root = Path(cls.doc["path"])

    def image(self, frame):
        return np.asarray(Image.open(self.root / frame["image"]["path"]).convert("RGB"))

    def test_renderer_is_named_and_needs_no_gpu(self):
        renderer = self.doc["image_renderer"]
        self.assertEqual(renderer["id"], "harvest-software-rasterizer/1")
        self.assertEqual((renderer["available"], renderer["gpu"], renderer["opengl"]), (True, False, False))
        self.assertIn("recorded authoritative engine states", renderer["driven_by"])
        self.assertIn("not photorealistic", renderer["limits"])
        self.assertEqual(self.doc["simulation_backend"]["id"], "lightweight")
        import sys
        self.assertFalse([m for m in sys.modules if m.split(".")[0] in ("OpenGL", "glfw", "moderngl")])

    def test_frames_are_timestamped_files_of_the_calibrated_size(self):
        frames = self.episode["frames"]
        self.assertEqual(len(frames), 40)
        self.assertEqual(self.episode["calibration"]["image_scale"], 0.25)
        for frame in frames:
            info = frame["image"]
            self.assertEqual(info["path"], f"frames/{frame['mount_id']}/{frame['seq']:06d}.png")
            self.assertEqual((info["width_px"], info["height_px"]), (160, 120))
            path = self.root / info["path"]
            self.assertEqual(path.stat().st_size, info["bytes"])
        picture = self.image(frames[0])
        self.assertEqual(picture.shape, (120, 160, 3))

    def test_pictures_show_a_scene_not_a_flat_colour(self):
        frames = self.episode["frames"]
        for frame in (frames[0], frames[1], frames[-2], frames[-1]):
            picture = self.image(frame).astype(float)
            with self.subTest(seq=frame["seq"]):
                self.assertGreater(picture.std(), 12.0)
                self.assertGreater(len(np.unique(picture.reshape(-1, 3), axis=0)), 12)
        front, rear = self.image(frames[20]), self.image(frames[21])
        self.assertEqual((frames[20]["mount_id"], frames[21]["mount_id"]), ("front_rgb", "rear_rgb"))
        self.assertGreater(np.abs(front.astype(float) - rear.astype(float)).mean(), 5.0)
        # sky above, ground below, in the forward view
        self.assertGreater(front[:8, :, 2].mean(), front[:8, :, 0].mean())      # blue at the top
        self.assertGreater(front[-8:, :, 1].mean(), front[-8:, :, 2].mean())    # not at the bottom
        # the tractor moves, so the view changes
        self.assertGreater(np.abs(self.image(frames[10]).astype(float)
                                  - self.image(frames[30]).astype(float)).mean(), 2.0)

    def test_validate_checks_the_files(self):
        report = reader.validate(self.episode, hash_images=True)
        self.assertTrue(report["ok"], report["problems"])
        self.assertEqual(report["renderer"], "harvest-software-rasterizer/1")
        self.assertEqual(report["termination_reason"], "max_seconds")
        self.assertEqual(report["image_bytes"], sum(f["image"]["bytes"] for f in self.episode["frames"]))
        self.assertFalse(any("no images" in w for w in report["warnings"]))

    def test_a_missing_or_altered_image_is_caught(self):
        copy_root = self.tmp / "damaged"
        shutil.copytree(self.root, copy_root)
        frames = reader.load(copy_root)["frames"]
        (copy_root / frames[4]["image"]["path"]).unlink()
        report = reader.validate(reader.load(copy_root))
        self.assertFalse(report["ok"])
        self.assertTrue(any("1 image file(s) are missing" in p for p in report["problems"]))
        Image.new("RGB", (160, 120), (255, 0, 0)).save(copy_root / frames[6]["image"]["path"])
        report = reader.validate(reader.load(copy_root), hash_images=True)
        self.assertTrue(any("checksum" in p for p in report["problems"]))
        Image.new("RGB", (64, 48)).save(copy_root / frames[0]["image"]["path"])     # seq 0 is opened
        report = reader.validate(reader.load(copy_root))
        self.assertTrue(any("calibrated size" in p for p in report["problems"]))

    def test_contact_sheet_keeps_the_labels_beside_the_pictures(self):
        out = reader.contact_sheet(self.episode, self.tmp / "sheets" / "sheet.jpg", rows=4)
        self.assertTrue(out.is_file())
        sheet = np.asarray(Image.open(out).convert("RGB")).astype(int)
        thumb_w, thumb_h = 320, 240
        self.assertGreater(sheet.shape[1], 2 * thumb_w + 300)   # a margin as wide as a thumbnail
        self.assertGreater(sheet.shape[0], 4 * thumb_h)
        margin = sheet[60:, :330, :]
        paper = (np.abs(margin - np.array([250, 250, 248])).sum(axis=2) < 40).mean()
        self.assertGreater(paper, 0.80)                         # text on paper, no picture under it
        self.assertLess(paper, 0.999)                           # ... and there IS text
        pictures = sheet[60:, 345:, :]
        self.assertLess((np.abs(pictures - np.array([250, 250, 248])).sum(axis=2) < 40).mean(), 0.2)
        # the recorded frames themselves carry no text: the sheet was drawn elsewhere
        first = self.episode["frames"][0]
        self.assertEqual(self.image(first).shape, (120, 160, 3))

    def test_images_are_only_under_the_episode_folder(self):
        files = sorted(str(p.relative_to(self.root)) for p in self.root.rglob("*") if p.is_file())
        self.assertEqual([f for f in files if not f.startswith("frames/")],
                         ["annotations.jsonl", "calibration.json", "episode.json", "frames.jsonl"])
        self.assertEqual(len([f for f in files if f.startswith("frames/")]), 40)


@NEEDS_IMAGES
class TestSoftwareRenderer(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from harvest_integrations.dataset.software_renderer import SoftwareRenderer
        cls.renderer = SoftwareRenderer(LAYOUT, scale=0.5)
        cls.mounts = sensors.manifest()["mounts"]
        # tractor_1 on the main track, heading north; a lane of open ground ahead
        cls.me = {"pose": [90.0, 40.0], "heading_deg": 90.0, "implement": None, "trailer": None}

    def state(self, **others):
        return {"tractors": {"tractor_1": dict(self.me), **others}}

    def test_size_follows_the_mount_and_the_scale(self):
        picture = self.renderer.render(self.mounts["front_rgb"], self.state(), "tractor_1")
        self.assertEqual(picture.shape, (240, 320, 3))
        self.assertEqual(picture.dtype, np.uint8)

    def test_deterministic(self):
        a = self.renderer.render(self.mounts["rear_rgb"], self.state(), "tractor_1")
        b = self.renderer.render(self.mounts["rear_rgb"], self.state(), "tractor_1")
        self.assertTrue(np.array_equal(a, b))

    def changed_columns(self, mount_id, other_local, **row):
        """Where the picture changes when a second tractor is put at a point
        given in tractor_1's frame (+x ahead, +y LEFT)."""
        x, y = self.me["pose"]
        # heading 90: ahead is +y (north), left is -x (west)
        other = {"pose": [x - other_local[1], y + other_local[0]], "heading_deg": 90.0,
                 "implement": None, "trailer": None, **row}
        base = self.renderer.render(self.mounts[mount_id], self.state(), "tractor_1").astype(int)
        with_other = self.renderer.render(self.mounts[mount_id], self.state(tractor_2=other),
                                          "tractor_1").astype(int)
        diff = np.abs(base - with_other).sum(axis=2) > 30
        self.assertGreater(diff.sum(), 40, "the second tractor is not in the picture")
        columns = np.nonzero(diff.any(axis=0))[0]
        return columns, base.shape[1]

    def test_a_tractor_ahead_left_is_in_the_left_half_of_the_front_view(self):
        columns, width = self.changed_columns("front_rgb", [9.0, 2.5])
        self.assertLess(columns.max(), width / 2)
        columns, width = self.changed_columns("front_rgb", [9.0, -2.5])
        self.assertGreater(columns.min(), width / 2)

    def test_a_tractor_behind_left_is_in_the_right_half_of_the_rear_view(self):
        columns, width = self.changed_columns("rear_rgb", [-9.0, 2.5])
        self.assertGreater(columns.min(), width / 2)
        columns, width = self.changed_columns("rear_rgb", [-9.0, -2.5])
        self.assertLess(columns.max(), width / 2)

    def test_what_is_behind_does_not_appear_in_front(self):
        x, y = self.me["pose"]
        base = self.renderer.render(self.mounts["front_rgb"], self.state(), "tractor_1")
        behind = {"pose": [x, y - 9.0], "heading_deg": 90.0, "implement": None, "trailer": None}
        again = self.renderer.render(self.mounts["front_rgb"], self.state(tractor_2=behind), "tractor_1")
        self.assertTrue(np.array_equal(base, again))

    def test_the_trailer_is_drawn_from_its_reported_yaw(self):
        rear = self.mounts["rear_rgb"]
        def view(yaw):
            me = dict(self.me, implement="trailer",
                      trailer={"attachment": "attached", "yaw_deg": yaw})
            return self.renderer.render(rear, {"tractors": {"tractor_1": me}}, "tractor_1").astype(int)
        none = self.renderer.render(rear, self.state(), "tractor_1").astype(int)
        straight, swung_a, swung_b = view(90.0), view(90.0 - 35.0), view(90.0 + 35.0)
        def columns(picture):
            diff = np.abs(picture - none).sum(axis=2) > 30
            cols = np.nonzero(diff.any(axis=0))[0]
            weights = diff.sum(axis=0)
            return float((np.arange(diff.shape[1]) * weights).sum() / weights.sum()), cols
        centre, cols = columns(straight)
        self.assertGreater(len(cols), 30)                       # the trailer is in view
        self.assertAlmostEqual(centre, straight.shape[1] / 2, delta=12)
        a, _ = columns(swung_a)                                 # hitch angle +35: a left turn
        b, _ = columns(swung_b)
        self.assertGreater(a, centre + 8)                       # tractor-left = image-right, looking back
        self.assertLess(b, centre - 8)
        # a detached or aligning trailer is not drawn at all
        me = dict(self.me, implement="trailer", trailer={"attachment": "aligning"})
        aligning = self.renderer.render(rear, {"tractors": {"tractor_1": me}}, "tractor_1")
        self.assertTrue(np.array_equal(aligning, none.astype(np.uint8)))

    def test_no_observer_aids_exist_in_the_renderer(self):
        source = (REPO / "harvest_integrations/dataset/software_renderer.py").read_text()
        for aid in ("ImageDraw", "ImageFont", ".text(", "label", "ring", "route"):
            self.assertNotIn(aid, source.split('"""', 2)[2], aid)


RECORD_WITH_MUJOCO = """
import json, sys
from harvest_integrations.dataset import recorder
from harvest_integrations.farm import build_layout
from harvest_integrations.simulators.isaac import contract
cfg = json.loads(sys.stdin.read())
doc = recorder.record_episode(layout=build_layout(cfg), scene=contract.scene_from_config(cfg),
                              profile="pilot6_grid", engine="mujoco", seed=7, out=sys.argv[1],
                              render=False, max_seconds=25.0, sample_hz=2.0)
print(json.dumps({"backend": doc["simulation_backend"], "control": doc["control_source"]}))
"""


class TestMujocoEpisode(Workspace):
    """Recorded by the interpreter that has MuJoCo (as tests/test_sim_engines.py
    finds it); read and checked here.  Skipped -- visibly -- without MuJoCo."""

    def test_physics_episode_records_the_wheel_commands(self):
        python = _mujoco_python()
        if python is None:
            self.skipTest("MuJoCo is not installed (run scripts/setup_mujoco.sh, or set "
                          "HARVEST_MUJOCO_PYTHON)")
        target = self.tmp / "mj"
        out = subprocess.run([python, "-c", RECORD_WITH_MUJOCO, str(target)],
                             input=json.dumps(CFG, default=str), capture_output=True, text=True,
                             cwd=REPO, timeout=600, env={**os.environ, "MUJOCO_GL": "disable"})
        self.assertEqual(out.returncode, 0, out.stderr[-2000:])
        doc = json.loads(out.stdout.strip().splitlines()[-1])
        self.assertEqual(doc["backend"]["id"], "mujoco")
        self.assertIn("wheel-speed commands are recorded", doc["control"]["low_level"])
        episode = reader.load(target)
        moving = [f for f in episode["frames"] if f["measured"]["speed_mps"] > 0.3]
        self.assertGreater(len(moving), 10)
        for frame in moving:
            commanded = frame["commanded"]
            for key in ("forward_speed_mps", "yaw_rate_rps", "wheel_speed_left_rps",
                        "wheel_speed_right_rps"):
                self.assertIsInstance(commanded[key], float)
                self.assertNotIn(f"commanded.{key}", frame["missing"])
            self.assertIsNone(commanded["steering_angle_deg"])  # skid steering: there is none
            self.assertIsNone(frame["measured"]["battery_soc_pct"])
        self.assertGreater(max(abs(f["commanded"]["wheel_speed_left_rps"]) for f in moving), 0.5)
        report = reader.validate(episode)
        self.assertTrue(report["ok"], report["problems"])
        self.assertGreater(report["labels_present"]["commanded.forward_speed_mps"], 10)
        pairs = reader.aligned_pairs(episode)
        self.assertTrue(all(p["action_available"] for p in pairs))


class TestKeptOutOfTheWayOfEverythingElse(unittest.TestCase):
    def test_datasets_and_the_mujoco_environment_are_not_tracked(self):
        ignored = [line.strip() for line in (REPO / ".gitignore").read_text().splitlines()]
        self.assertIn("/datasets/", ignored)
        self.assertIn(".venv-mujoco/", ignored)

    def test_no_web_entry_point_reaches_the_recorder(self):
        for name in ("server.py", "harvest_integrations/control/service.py",
                     "harvest_integrations/control/controller.py",
                     "harvest_integrations/control/manager.py"):
            text = (REPO / name).read_text()
            with self.subTest(file=name):
                self.assertNotIn("harvest_integrations.dataset", text)
                self.assertNotIn("record_episode", text)
                self.assertNotIn("from .dataset", text)
                self.assertNotIn("import dataset", text)

    def test_recording_is_opt_in(self):
        # importing the package records nothing and pulls in no renderer
        import subprocess
        import sys
        code = ("import sys, harvest_integrations.dataset, harvest_integrations.dataset.recorder;"
                "print([m for m in sys.modules if m.split('.')[0] in ('numpy', 'PIL', 'mujoco')])")
        out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=REPO,
                             timeout=60)
        self.assertEqual(out.returncode, 0, out.stderr)
        self.assertEqual(out.stdout.strip(), "[]")
        self.assertFalse((REPO / "datasets").exists() and any(
            p.suffix == ".png" for p in (REPO / "datasets").rglob("*") if ".git" in str(p)))

    def test_the_command_line_lists_the_four_commands(self):
        import subprocess
        import sys
        out = subprocess.run([sys.executable, "-m", "harvest_integrations.dataset", "--help"],
                             capture_output=True, text=True, cwd=REPO, timeout=60)
        self.assertEqual(out.returncode, 0, out.stderr)
        for command in ("record", "validate", "sheet", "split"):
            self.assertIn(command, out.stdout)


if __name__ == "__main__":
    unittest.main()
