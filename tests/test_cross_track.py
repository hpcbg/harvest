"""The optional cross-tracks of the large farm (farm profile ``default_cross_tracks``).

The large farm is the launch configuration: 800 x 500 m, rows east-west, no way
from one lane to another but the headlands.  The profile draws two tracks across
the rows and changes nothing else; ``default`` stays what was launched.

What is asserted here is what ``scripts/evaluate_cross_track.py`` writes down
(docs/evidence/cross-track-evaluation-4b.json), with its own functions:

* the original farm is untouched, and the profile differs from it by its tracks;
* both tracks are ways for the route planner, also for a tractor with the bin
  trailer turning in from a lane and out into another -- and WHY they are 10 m
  wide;
* the ways of the generated day become shorter, none becomes longer;
* a whole farm day (Lightweight, virtual time) completes more tasks on less road;
* MuJoCo drives the shortened way and the trailer way without touching anything
  (skipped without an interpreter that has MuJoCo).

Everything is computed from config.yaml alone -- no stack, no network.
"""
from __future__ import annotations

import copy
import json
import os
import subprocess
import sys
import unittest
from pathlib import Path

import yaml

from harvest_integrations.control import __main__ as controller
from harvest_integrations.farm import build_layout, profiles
from scripts import evaluate_cross_track as study

REPO = Path(__file__).resolve().parents[1]
CFG = yaml.safe_load((REPO / "config.yaml").read_text(encoding="utf-8"))
PROFILE = "default_cross_tracks"


def layout_for(profile: str):
    return build_layout(profiles.apply(copy.deepcopy(CFG), profile))


class Farms:
    """The two farms and what the planner makes of them, built once."""
    _made = None

    @classmethod
    def get(cls):
        if cls._made is None:
            cfgs = {"none": study.with_tracks(CFG, []),
                    "all": profiles.apply(copy.deepcopy(CFG), PROFILE)}
            layouts = {name: build_layout(cfg) for name, cfg in cfgs.items()}
            cls._made = {
                "cfgs": cfgs, "layouts": layouts,
                "maps": {name: study.Maps(layout) for name, layout in layouts.items()},
                "shapes": {name: study.route_shapes(layout) for name, layout in layouts.items()},
                "tasks": study.day_tasks(cfgs["none"]),
                "home": tuple(layouts["none"]["tractors"][0]["home"]),
            }
        return cls._made


class TestTheOriginalFarm(unittest.TestCase):
    def test_default_is_still_the_launch_configuration(self):
        default, bare = layout_for("default"), build_layout(copy.deepcopy(CFG))
        for key in default:
            if key not in ("profile", "fingerprint"):
                self.assertEqual(default[key], bare[key], key)
        self.assertEqual(default["tracks"], [])
        self.assertEqual(len(default["rows"]), 284)
        self.assertAlmostEqual(study.row_length(default), 74721.0, places=1)
        self.assertEqual(default["profile"]["id"], "default")
        self.assertFalse(default["profile"]["study"])

    def test_the_profile_is_the_launch_configuration_with_two_tracks(self):
        overlay = profiles.overlay(PROFILE)
        # The overlay names itself and asks for cross-tracks.  Nothing else.
        self.assertEqual(set(overlay), {"farm"})
        self.assertEqual(set(overlay["farm"]), {"profile", "layout"})
        self.assertEqual(set(overlay["farm"]["layout"]), {"cross_tracks"})
        applied, launched = profiles.apply(copy.deepcopy(CFG), PROFILE), copy.deepcopy(CFG)
        for section in launched:
            if section != "farm":
                self.assertEqual(applied[section], launched[section], section)
        self.assertEqual(applied["farm"]["map"], launched["farm"]["map"])

        default, crossed = layout_for("default"), layout_for(PROFILE)
        for key in ("bounds", "yard", "depot", "chargers", "tractors", "energy", "design"):
            self.assertEqual(crossed[key], default[key], key)
        self.assertEqual([p["rect"] for p in crossed["parcels"]], [p["rect"] for p in default["parcels"]])
        self.assertEqual([(t["id"], t["rect"]) for t in crossed["tracks"]], [
            ("track_cross_yard", [77.5, 0.0, 87.5, 500.0]),
            ("track_cross_block", [432.75, 0.0, 442.75, 500.0])])
        self.assertNotEqual(crossed["fingerprint"], default["fingerprint"])
        # the same tasks of the day, at the same places
        self.assertEqual(study.day_tasks(applied), study.day_tasks(launched))

    def test_it_is_offered_as_a_study_and_the_controller_knows_it(self):
        listed = {row["id"]: row for row in profiles.listing()}
        self.assertTrue(listed[PROFILE]["study"])
        self.assertIn("2.3 %", listed[PROFILE]["summary"])
        crossed = layout_for(PROFILE)
        self.assertEqual(crossed["profile"]["id"], PROFILE)
        self.assertTrue(crossed["profile"]["study"])
        # The host controller keeps its own literal list (it starts without the
        # farm model): it has to name every profile the page can offer.
        self.assertEqual(set(controller.KNOWN_PROFILES), set(profiles.REGISTRY))
        self.assertEqual(profiles.PREFERRED_PROFILE, "pilot6_grid")       # not what starts by itself

    def test_what_it_costs_is_what_it_says(self):
        default, crossed = layout_for("default"), layout_for(PROFILE)
        facts = study.layout_facts(crossed, default)
        self.assertAlmostEqual(facts["row_length_given_up_m"], 1721.5, delta=0.5)
        self.assertAlmostEqual(facts["row_length_given_up_pct"], 2.30, delta=0.01)
        self.assertEqual([t["width_m"] for t in facts["tracks"]], [10.0, 10.0])
        # the block track cuts every row of the big block in two
        self.assertEqual(facts["rows"], 284 + 97)


class TestPlacedFromTheFarm(unittest.TestCase):
    """``farm.layout.cross_tracks`` says WHERE a track belongs, not its metres:
    "default" is whatever farm was launched, and a computer's own
    config.local.yaml may make that another farm than the shipped one."""

    @staticmethod
    def farm(width, height, cross=None, tracks=None):
        cfg = copy.deepcopy(CFG)
        cfg["farm"]["map"] = {"width_m": width, "height_m": height}
        layout = cfg["farm"].setdefault("layout", {})
        if cross is not None:
            layout["cross_tracks"] = cross
        if tracks is not None:
            layout["tracks"] = tracks
        return build_layout(cfg)

    def test_on_a_smaller_launch_farm_the_tracks_lie_where_they_belong(self):
        cfg = copy.deepcopy(CFG)
        cfg["farm"]["map"] = {"width_m": 300, "height_m": 200}
        plain = build_layout(profiles.apply(copy.deepcopy(cfg), "default"))
        crossed = build_layout(profiles.apply(copy.deepcopy(cfg), PROFILE))
        self.assertEqual(plain["tracks"], [])
        block = max(crossed["parcels"], key=lambda p: p["area_ha"])["rect"]
        middle = (block[0] + block[2]) / 2.0
        self.assertEqual([(t["id"], t["rect"]) for t in crossed["tracks"]], [
            ("track_cross_yard", [77.5, 0.0, 87.5, 200.0]),
            ("track_cross_block", [middle - 5.0, 0.0, middle + 5.0, 200.0])])
        routes = study.Maps(crossed).ordinary
        for track in crossed["tracks"]:
            x = (track["rect"][0] + track["rect"][2]) / 2.0
            self.assertTrue(routes.segment_free((x, 3.0), (x, 197.0)), track["id"])
            for row in crossed["rows"]:                       # every row ends outside the track
                self.assertTrue(row["x1"] <= track["rect"][0] - 0.5 + 1e-6
                                or row["x0"] >= track["rect"][2] + 0.5 - 1e-6, (row["id"], track["id"]))
        self.assertGreater(len(crossed["rows"]), len(plain["rows"]))      # the big block's, cut in two

    def test_a_block_can_be_named_and_the_width_chosen(self):
        layout = self.farm(800, 500, cross=[{"id": "t", "at": "block_middle", "block": "parcel_a",
                                             "width_m": 12}])
        block = next(p["rect"] for p in layout["parcels"] if p["id"] == "parcel_a")
        middle = (block[0] + block[2]) / 2.0
        self.assertEqual(layout["tracks"][0]["rect"], [middle - 6.0, 0.0, middle + 6.0, 500.0])
        # ten metres when nothing is said, and a name of its own
        layout = self.farm(800, 500, cross=[{"at": "yard_east"}])
        self.assertEqual((layout["tracks"][0]["id"], layout["tracks"][0]["rect"]),
                         ("track_cross_1", [77.5, 0.0, 87.5, 500.0]))
        self.assertEqual(layout["tracks"][0]["surface"], "gravel")

    def test_a_track_that_cannot_be_placed_is_not_drawn(self):
        for entry in ({"at": "yard_east", "width_m": 2000},          # wider than the farm
                      {"at": "somewhere"},                           # no such place
                      {"at": "block_middle", "block": "parcel_z"},   # no such block
                      {"at": "block_middle", "width_m": -3}):
            with self.subTest(entry=entry):
                self.assertEqual(self.farm(800, 500, cross=[entry])["tracks"], [])
        # ... and the farm is the farm without it
        self.assertEqual(self.farm(800, 500, cross=[{"at": "somewhere"}])["rows"],
                         self.farm(800, 500)["rows"])

    def test_a_rectangle_outside_the_farm_is_no_track(self):
        """Before, it was kept as a rectangle with its sides the wrong way round."""
        layout = self.farm(300, 200, tracks=[{"id": "far", "rect": [435, 0, 445, 500]},
                                             {"id": "near", "rect": [150, 0, 160, 500]}])
        self.assertEqual([(t["id"], t["rect"]) for t in layout["tracks"]],
                         [("near", [150.0, 0.0, 160.0, 200.0])])

    def test_farms_that_ask_for_none_are_what_they_were(self):
        """The packaged assets are built for these layouts: their fingerprints
        say that nothing moved (tests/test_farm_model.py checks the bundle)."""
        for profile in ("default", "pilot6_grid", "pilot6_offgrid_solar", "pilot6_agrivoltaics"):
            layout = layout_for(profile)
            self.assertFalse(any(t["id"].startswith("track_cross_") for t in layout["tracks"]), profile)
        self.assertEqual([t["id"] for t in layout_for("pilot6_grid")["tracks"]],
                         ["track_main", "track_cross"])


class TestTheTracks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        farms = Farms.get()
        cls.facts = {row["id"]: row for row in study.track_facts(
            farms["layouts"]["all"], farms["maps"]["all"], farms["shapes"]["all"])}

    def test_both_are_free_from_end_to_end_also_with_the_trailer(self):
        self.assertEqual(set(self.facts), {"track_cross_yard", "track_cross_block"})
        for name, row in self.facts.items():
            with self.subTest(track=name):
                self.assertTrue(row["free_end_to_end"])
                for way in ("trailer_one_way", "trailer_back"):
                    self.assertTrue(row[way]["ok"], row[way])
                    self.assertGreater(row[way]["min_clearance_m"], 2.0)

    def test_a_trailer_turns_in_from_a_lane_and_out_into_another(self):
        turns = self.facts["track_cross_block"]["turns_with_trailer"]
        self.assertEqual(len(turns), 6)                      # three from each side
        self.assertEqual({t["turn"] for t in turns}, {"ten_rows_north", "ten_rows_south", "across"})
        for turn in turns:
            with self.subTest(turn=(turn["from_side"], turn["turn"])):
                self.assertTrue(turn["ok"], turn)
                self.assertTrue(turn["uses_the_track"])
                self.assertLess(turn["length_m"], 150.0)     # 40 m in, 50 m along, 40 m out
                self.assertLess(turn["max_hitch_angle_deg"], 55.0)
        self.assertEqual(self.facts["track_cross_block"]["sides_without_lanes_to_drive"], [])

    def test_beside_the_yard_the_turns_are_those_of_the_big_block(self):
        row = self.facts["track_cross_yard"]
        self.assertEqual([t["from_side"] for t in row["turns_with_trailer"]], ["east", "east"])
        for turn in row["turns_with_trailer"]:
            self.assertTrue(turn["ok"] and turn["uses_the_track"], turn)
        # West of it lies the block whose lanes the planner does not drive --
        # with or without a track (TestTheLanes).
        self.assertEqual(row["sides_without_lanes_to_drive"], ["west"])

    def test_why_ten_metres(self):
        """A track through rows has to be 10 m wide before the planner uses it
        wherever it lies: an 8 m one leaves a strip narrower than a cell."""
        found = {row["width_m"]: row for row in study.width_study(CFG, 440.0, 500.0)["widths"]}
        self.assertEqual(found[10.0]["usable_at_positions"], found[10.0]["positions_tried"])
        self.assertEqual(found[12.0]["usable_at_positions"], found[12.0]["positions_tried"])
        self.assertEqual(found[10.0]["strip_left_to_the_planner_m"], 2.8)
        self.assertEqual(found[8.0]["strip_left_to_the_planner_m"], 0.8)
        self.assertLess(found[8.0]["usable_at_positions"], found[8.0]["positions_tried"])
        self.assertIn(0.0, found[8.0]["not_usable_at_offsets_m"])         # centred on a whole metre
        self.assertEqual(found[6.0]["usable_at_positions"], 0)


class TestTheLanes(unittest.TestCase):
    """A finding of the evaluation, written down so that it is not mistaken for
    an effect of the tracks: on the large farm the planner's cells are 1 m, and
    the rows of the block north of the yard lie half a cell out of step."""

    def test_one_block_has_no_lane_the_planner_drives_with_or_without_tracks(self):
        farms = Farms.get()
        for name in ("none", "all"):
            lanes = study.lane_facts(farms["layouts"][name], farms["maps"][name].ordinary)
            with self.subTest(farm=name):
                self.assertEqual(lanes["parcel_c"]["lanes_the_planner_drives"], 0)
                for parcel in ("parcel_a", "parcel_b", "parcel_d"):
                    self.assertEqual(lanes[parcel]["lanes_the_planner_drives"], lanes[parcel]["lanes"])
        # None of the day's tasks lies in that block.
        block = next(p["rect"] for p in farms["layouts"]["none"]["parcels"] if p["id"] == "parcel_c")
        inside = [task for task, (x, y) in farms["tasks"]
                  if block[0] <= x <= block[2] and block[1] <= y <= block[3]]
        self.assertEqual(inside, [])

    def test_the_pilot_farm_has_no_such_block(self):
        layout = layout_for("pilot6_grid")
        for parcel, row in study.lane_facts(layout, study.Maps(layout).ordinary).items():
            self.assertEqual(row["lanes_the_planner_drives"], row["lanes"], parcel)


class TestTheWays(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        farms = Farms.get()
        cls.farms = farms
        cls.ways = {name: study.way_facts(farms["maps"][name], farms["tasks"], farms["home"])
                    for name in ("none", "all")}

    def test_twenty_tasks_all_reachable_on_both_farms(self):
        self.assertEqual(len(self.farms["tasks"]), 20)
        for name, facts in self.ways.items():
            self.assertEqual(facts["tasks_not_reachable"], [], name)
            self.assertEqual(facts["between_tasks_not_connected"], 0, name)
            self.assertEqual(facts["between_tasks_pairs"], 190, name)

    def test_the_depot_is_half_as_far(self):
        before, after = self.ways["none"], self.ways["all"]
        self.assertAlmostEqual(before["depot_to_tasks_km"], 23.13, delta=0.05)
        self.assertAlmostEqual(after["depot_to_tasks_km"], 11.37, delta=0.05)
        self.assertGreater(before["depot_to_task_longest_m"], 1800.0)
        self.assertLess(after["depot_to_task_longest_m"], 1000.0)
        # 2.46 times the straight line without a track, 1.21 times with
        self.assertGreater(before["depot_to_task_detour"], 2.4)
        self.assertLess(after["depot_to_task_detour"], 1.25)

    def test_no_way_becomes_longer(self):
        before, after = self.ways["none"]["depot_to_task_m"], self.ways["all"]["depot_to_task_m"]
        self.assertEqual(set(before), set(after))
        for task in before:
            self.assertLessEqual(after[task], before[task] + 2.0, task)
        self.assertGreater(sum(1 for task in before if after[task] < before[task] - 100.0), 10)

    def test_from_task_to_task_it_is_half_as_far_too(self):
        before, after = self.ways["none"], self.ways["all"]
        self.assertAlmostEqual(before["between_tasks_mean_m"], 807.6, delta=2.0)
        self.assertAlmostEqual(after["between_tasks_mean_m"], 411.8, delta=2.0)
        self.assertLess(after["between_tasks_detour"], 1.6)

    def test_the_task_a_trailer_could_not_reach_is_reached(self):
        """Without a track the way round to task_004 ends in a turn on the east
        headland that tractor and trailer cannot make; over the tracks it is
        500 m of lanes and tracks."""
        farms, where = self.farms, dict(self.farms["tasks"])
        blocked, _ = study._tow(farms["maps"]["none"], farms["shapes"]["none"], farms["home"],
                                where["task_004"], study.HOME_HEADING_DEG)
        self.assertFalse(blocked.ok)
        self.assertEqual(blocked.reason, "trailer_no_clearance")
        path, _ = study._tow(farms["maps"]["all"], farms["shapes"]["all"], farms["home"],
                             where["task_004"], study.HOME_HEADING_DEG)
        self.assertTrue(path.ok, (path.reason, path.where))
        self.assertLess(path.length_m, 520.0)
        self.assertLess(path.max_hitch_angle_deg, 55.0)


class TestAFarmDay(unittest.TestCase):
    """A day of the live farm in virtual time (Lightweight engine), the
    charging policy off as it is shipped.  On this farm the clock runs sixty
    times as fast as a tractor drives, so a kilometre of road is six farm
    hours: what the tracks save is time the tasks get."""

    @classmethod
    def setUpClass(cls):
        farms = Farms.get()
        cls.days = {name: study.play_day(farms["cfgs"][name], None) for name in ("none", "all")}

    def test_more_tasks_are_completed_on_less_road(self):
        before, after = self.days["none"], self.days["all"]
        self.assertEqual((before["tasks"], after["tasks"]), (20, 20))
        self.assertEqual((before["completed"], after["completed"]), (9, 15))
        self.assertLess(after["fleet_km"], 0.75 * before["fleet_km"])
        self.assertLess(after["km_per_completed_task"], 0.5 * before["km_per_completed_task"])
        self.assertLessEqual(len(after["missed"]), len(before["missed"]))
        self.assertEqual(before["ran_empty"], [])
        self.assertEqual(after["ran_empty"], [])

    def test_the_work_done_is_paid_from_the_batteries(self):
        """More PTO work, less driving -- and, with nothing charging the
        tractors (the policy is off), emptier batteries at night.  Said so that
        nobody reads the low batteries as a fault of the tracks."""
        before, after = self.days["none"], self.days["all"]
        self.assertLess(after["driving_kwh"], before["driving_kwh"])
        self.assertGreater(after["pto_kwh"], 2.0 * before["pto_kwh"])
        self.assertLess(max(after["battery_at_end_pct"].values()), 15.0)
        self.assertEqual(after["charges_asked_for"], 0)


def _mujoco_python():
    for python in (os.environ.get("HARVEST_MUJOCO_PYTHON"), sys.executable):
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


class TestInMuJoCo(unittest.TestCase):
    """The ways driven with physics (tests/support/mujoco_track_checks.py):
    everything below is measured from the simulation."""

    @classmethod
    def setUpClass(cls):
        python = _mujoco_python()
        if python is None:
            raise unittest.SkipTest("MuJoCo is not installed (set HARVEST_MUJOCO_PYTHON to an "
                                    "interpreter that has it to drive the tracks with physics)")
        farms, where = Farms.get(), dict(Farms.get()["tasks"])
        shortened = {"name": "most_shortened", "tractor": "tractor_1", "target": list(where["task_019"]),
                     "implement": None, "seconds": 1900}
        towed = {"name": "with_trailer", "tractor": "tractor_1", "target": list(where["task_004"]),
                 "implement": "trailer", "seconds": 600}
        cls.measured = {}
        for name, trips in (("none", [shortened]), ("all", [shortened, towed])):
            got = study.mujoco_trips(python, farms["cfgs"][name], trips)
            if "error" in got:
                raise AssertionError("the MuJoCo drives crashed:\n" + got["error"])
            cls.measured[name] = got["trips"]

    def test_the_way_round_and_the_way_over_the_track(self):
        round_, over = self.measured["none"]["most_shortened"], self.measured["all"]["most_shortened"]
        for row in (round_, over):
            self.assertTrue(row["arrived"], row)
            self.assertEqual((row["blocked_samples"], row["contact_samples"]), (0, 0), row)
            self.assertLess(abs(row["driven_m"] - row["planned_m"]), 15.0)   # it drove what was planned
        self.assertGreater(round_["driven_m"], 1800.0)
        self.assertLess(over["driven_m"], 450.0)
        self.assertLess(over["sim_s"], 0.3 * round_["sim_s"])

    def test_the_trailer_gets_there_over_the_tracks(self):
        row = self.measured["all"]["with_trailer"]
        self.assertTrue(row["arrived"], row)
        self.assertEqual(row["trailer"], "attached")
        self.assertEqual((row["blocked_samples"], row["contact_samples"]), (0, 0), row)
        self.assertEqual(row["contact_with"], [])
        self.assertLess(row["driven_m"], 520.0)


class TestTheCommand(unittest.TestCase):
    def test_it_writes_a_report_and_never_a_configuration(self):
        out = subprocess.run([sys.executable, str(REPO / "scripts" / "evaluate_cross_track.py"),
                              "--report", "config.local.yaml"], capture_output=True, text=True,
                             cwd=REPO, timeout=120, env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"})
        self.assertEqual(out.returncode, 2)
        self.assertIn("never writes a configuration", out.stderr)

    def test_a_rectangle_of_ones_own_can_be_tried(self):
        out = subprocess.run([sys.executable, str(REPO / "scripts" / "evaluate_cross_track.py"),
                              "--track", "255,0,265,500", "--no-trailer", "--no-days", "--no-mujoco",
                              "--report", "-"], capture_output=True, text=True, cwd=REPO, timeout=300,
                             env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"})
        self.assertEqual(out.returncode, 0, out.stderr[-2000:])
        report = json.loads(out.stdout[out.stdout.index("{"):])
        self.assertEqual(report["schema"], study.SCHEMA)
        self.assertEqual(report["variants"], ["none", "track_1"])
        self.assertTrue(report["original_profile_unchanged"])
        self.assertEqual(report["tracks"][0]["free_end_to_end"], True)
        self.assertLess(report["ways"]["track_1"]["between_tasks_mean_m"],
                        report["ways"]["none"]["between_tasks_mean_m"])
        self.assertEqual(report["tracks_from"], "the command line")
        self.assertEqual(report["tracks_evaluated"], [{"id": "track_1", "rect": [255.0, 0.0, 265.0, 500.0]}])

    def test_the_evidence_in_the_repository_is_this_evaluation(self):
        evidence = json.loads((REPO / "docs" / "evidence" / "cross-track-evaluation-4b.json")
                              .read_text(encoding="utf-8"))
        self.assertEqual(evidence["schema"], study.SCHEMA)
        self.assertTrue(evidence["original_profile_unchanged"])
        self.assertEqual(evidence["variants"], ["none", "track_cross_yard", "track_cross_block", "all"])
        self.assertEqual(evidence["tracks_evaluated"], [
            {"id": "track_cross_yard", "rect": [77.5, 0.0, 87.5, 500.0]},
            {"id": "track_cross_block", "rect": [432.75, 0.0, 442.75, 500.0]}])
        self.assertEqual(evidence["layout"]["all"]["row_length_given_up_pct"], 2.3)
        self.assertEqual(evidence["ways"]["none"]["depot_to_tasks_km"], 23.13)
        self.assertEqual(evidence["ways"]["all"]["depot_to_tasks_km"], 11.37)
        self.assertEqual(evidence["days"]["none"]["policy_off"]["completed"], 9)
        self.assertEqual(evidence["days"]["all"]["policy_off"]["completed"], 15)
        self.assertEqual(evidence["trailer"]["none"]["reachable"], 19)
        self.assertEqual(evidence["trailer"]["all"]["reachable"], 20)


if __name__ == "__main__":
    unittest.main()
