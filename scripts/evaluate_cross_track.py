#!/usr/bin/env python3
"""Evaluate farm tracks drawn across the vine rows of the large (launch) farm.

Evidence for docs/live-farm-simulation.md ("Cross-tracks on the large farm").
On the shipped 800 x 500 m farm the rows run east-west and the only ways from
one lane to another are the headlands, so a tractor drives up to 1.8 km to a
point a few hundred metres away.  This program says what a track across the
rows is worth, for the tracks of the optional ``default_cross_tracks`` profile
or for rectangles given on the command line:

  layout    the rows and the row length given up
  lanes     which lanes the route planner can drive at all, block by block
  tracks    is each track free from end to end -- also for a tractor with the
            bin trailer, turning in from a lane and out into another
  widths    how wide a track through rows has to be before the route planner
            can use it wherever it lies (the reason for 10 m)
  ways      routed ways from the depot to each task of the day and between the
            tasks, against the farm without tracks
  trailer   the same ways for a tractor with the trailer, planned as the
            simulators plan them (replans included)
  days      whole farm days in virtual time on the Lightweight engine
            (tests/support/virtual_farm.py), with the charging policy off, as
            it is shipped, and on
  mujoco    a few of the ways driven with physics, where an interpreter with
            MuJoCo is at hand (tests/support/mujoco_track_checks.py)

    .venv/bin/python scripts/evaluate_cross_track.py [--report FILE | -]
        [--track X0,Y0,X1,Y1 ...] [--no-trailer] [--no-days] [--no-mujoco]

No Docker, no network, no running stack; config.yaml alone (a computer's own
config.local.yaml has no say) and nothing is written but the report.  About
five minutes, most of it the trailer plans.

WHAT IT IS NOT.  One generated day (the configuration's seed) on one farm; the
days are played on the Lightweight engine; nothing about yield, the cost of a
track or two tractors meeting on one is modelled.  The numbers compare layouts
under HARVEST's own planner and scheduler -- they are not a field result.
"""
from __future__ import annotations

import argparse
import contextlib
import copy
import io
import json
import math
import os
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

import yaml                                                    # noqa: E402

import main as harvest_main                                    # noqa: E402
from harvest_integrations.farm import build_layout, inventory, profiles   # noqa: E402
from harvest_integrations.farm import trailer as trailer_model            # noqa: E402
from harvest_integrations.farm.routes import RouteMap          # noqa: E402

SCHEMA = "harvest-cross-track-evaluation/1"
#: The optional profile whose tracks are evaluated when none are given.
PROFILE = "default_cross_tracks"
#: The farm they are drawn on: the launch configuration.
ORIGINAL = "default"
#: How a tractor stands at its parking place (the simulators start it so).
HOME_HEADING_DEG = 90.0
#: Track widths and positions tried for "widths" (metres; the offsets move the
#: track across the planner's cells, a tenth of a metre at a time).
WIDTHS_M = (6.0, 8.0, 10.0, 12.0)
OFFSETS_M = tuple(round(0.1 * k, 1) for k in range(10))
#: The end of the farm day that is played.
DAY_END_MIN = 23 * 60 + 50.0


# --------------------------------------------------------------------------- farms
def launch_config() -> Dict[str, Any]:
    return yaml.safe_load((REPO / "config.yaml").read_text(encoding="utf-8"))


def with_tracks(base: Dict[str, Any], tracks: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """The launch configuration with these tracks drawn as well, and nothing
    else changed (rectangles in metres, beside any track it has already)."""
    cfg = profiles.apply(copy.deepcopy(base), ORIGINAL)
    if tracks:
        spec = cfg.setdefault("farm", {}).setdefault("layout", {})
        spec["tracks"] = list(spec.get("tracks") or []) + copy.deepcopy(list(tracks))
    return cfg


def profile_tracks(base: Dict[str, Any]) -> List[Dict[str, Any]]:
    """The tracks the optional profile draws on this farm, as rectangles.  The
    profile places them from the farm (farm.layout.cross_tracks); here they are
    read from the layout it makes, so that each can be tried alone."""
    before = {t["id"] for t in build_layout(with_tracks(base, []))["tracks"]}
    drawn = build_layout(profiles.apply(copy.deepcopy(base), PROFILE))["tracks"]
    return [{"id": t["id"], "name": t["name"], "rect": list(t["rect"]), "surface": t["surface"]}
            for t in drawn if t["id"] not in before]


def day_tasks(cfg: Dict[str, Any]) -> List[Tuple[str, Tuple[float, float]]]:
    """The tasks of the day and where they are, made the way the live farm makes
    them (harvest_integrations/tasks.py): HARVEST's own task creation."""
    scenario = harvest_main.ScenarioDef(name="live", charging_strategy="smart",
                                        tractor_pv_enabled=True, load_shedding=True, use_marl=False)
    with contextlib.redirect_stdout(io.StringIO()):
        sim = harvest_main.build_simulation_config(copy.deepcopy(cfg), scenario)
    return sorted((str(t.task_id), (float(t.location[0]), float(t.location[1]))) for t in sim.tasks)


def _same_farm(a: Dict[str, Any], b: Dict[str, Any]) -> bool:
    """The same plantation (whatever the profile is called)."""
    skip = ("profile", "fingerprint")
    return all(a[key] == b[key] for key in a if key not in skip) and set(a) == set(b)


def row_length(layout: Dict[str, Any]) -> float:
    return sum(r["x1"] - r["x0"] for r in layout["rows"])


def route_shapes(layout: Dict[str, Any]) -> List[Dict[str, Any]]:
    return [s for s in inventory.collision_shapes(layout) if s.get("route", True)]


class Maps:
    """The route maps of one layout, by clearance (0 = the ordinary map)."""

    def __init__(self, layout: Dict[str, Any]):
        self.layout, self._maps = layout, {0.0: RouteMap(layout)}

    def plan(self, start: Sequence[float], goal: Sequence[float], clearance: float = 0.0):
        if clearance not in self._maps:
            self._maps[clearance] = RouteMap(self.layout, clearance_m=clearance)
        return self._maps[clearance].plan(start, goal)

    @property
    def ordinary(self) -> RouteMap:
        return self._maps[0.0]


# --------------------------------------------------------------------------- layout
def layout_facts(layout: Dict[str, Any], original: Dict[str, Any]) -> Dict[str, Any]:
    length, before = row_length(layout), row_length(original)
    return {"rows": len(layout["rows"]), "row_length_m": round(length, 1),
            "row_length_given_up_m": round(before - length, 1),
            "row_length_given_up_pct": round(100.0 * (before - length) / before, 2) if before else 0.0,
            "tracks": [{"id": t["id"], "rect": t["rect"],
                        "width_m": round(min(t["rect"][2] - t["rect"][0],
                                             t["rect"][3] - t["rect"][1]), 2)}
                       for t in layout["tracks"]]}


# --------------------------------------------------------------------------- lanes
def lane_facts(layout: Dict[str, Any], routes: RouteMap) -> Dict[str, Any]:
    """Which lanes the planner can drive at all.  It drives the MIDDLE of a
    lane (0.37 m to each side is all the canopies leave), on cells of 1 m on a
    farm above 6 ha -- so a block whose rows lie half a cell out of step with
    the others has no lane the planner can use; a goal in it is approached from
    the nearest free point.  Nothing a track changes: it is reported so that
    the ways below are read for what they are."""
    spacing = {p["id"]: float(p["row_spacing_m"]) for p in layout["parcels"]}
    by_parcel: Dict[str, List[Dict[str, Any]]] = {}
    for row in layout["rows"]:
        by_parcel.setdefault(row["parcel"], []).append(row)
    out = {}
    for parcel, rows in sorted(by_parcel.items()):
        rows = sorted(rows, key=lambda r: (r["x0"], r["y"]))
        lanes = drivable = 0
        for a, b in zip(rows, rows[1:]):
            if abs(a["x0"] - b["x0"]) > 0.01 or abs((b["y"] - a["y"]) - spacing[parcel]) > 0.01:
                continue
            lanes += 1
            middle = ((max(a["x0"], b["x0"]) + min(a["x1"], b["x1"])) / 2.0, (a["y"] + b["y"]) / 2.0)
            drivable += 1 if routes.free(middle) else 0
        out[parcel] = {"rows": len(rows), "lanes": lanes, "lanes_the_planner_drives": drivable,
                       "row_length_m": round(sum(r["x1"] - r["x0"] for r in rows), 1)}
    return out


# --------------------------------------------------------------------------- tracks
def _lanes_beside(layout: Dict[str, Any], rect: Sequence[float], side: str) -> List[float]:
    """Centres of the lanes that open onto a north-south track from one side."""
    x0, _y0, x1, _y1 = rect
    if side == "east":
        ys = sorted(r["y"] for r in layout["rows"] if abs(r["x0"] - (x1 + 0.5)) < 0.01)
    else:
        ys = sorted(r["y"] for r in layout["rows"] if abs(r["x1"] - (x0 - 0.5)) < 0.01)
    spacing = float(layout["design"]["row_spacing_m"])
    return [(a + b) / 2.0 for a, b in zip(ys, ys[1:]) if abs((b - a) - spacing) < 0.01]


def _tow(maps: Maps, shapes: Sequence[Dict[str, Any]], start: Sequence[float],
         goal: Sequence[float], heading_deg: float, arrive_m: float = 3.0):
    """A way for a tractor with the trailer, planned as the simulators plan it."""
    return trailer_model.plan_with_replans(
        lambda c: maps.plan(start, goal, c), heading_deg, shapes=shapes, goal=list(goal),
        arrive_radius_m=arrive_m, pose=list(start),
        plan_from=lambda via, c: maps.plan(via, goal, c))


def track_facts(layout: Dict[str, Any], maps: Maps, shapes: Sequence[Dict[str, Any]],
                trailer: bool = True) -> List[Dict[str, Any]]:
    out = []
    for track in layout["tracks"]:
        x0, y0, x1, y1 = track["rect"]
        upright = (y1 - y0) > (x1 - x0)
        x, y = (x0 + x1) / 2.0, (y0 + y1) / 2.0
        ends = [(x, y0 + 3.0), (x, y1 - 3.0)] if upright else [(x0 + 3.0, y), (x1 - 3.0, y)]
        row: Dict[str, Any] = {"id": track["id"], "rect": track["rect"],
                               "free_end_to_end": bool(maps.ordinary.segment_free(*ends))}
        if trailer:
            for name, way in (("trailer_one_way", ends), ("trailer_back", ends[::-1])):
                heading = math.degrees(math.atan2(way[1][1] - way[0][1], way[1][0] - way[0][0]))
                path = trailer_model.plan_tow_path(way, heading, shapes=shapes)
                row[name] = {"ok": path.ok, "reason": path.reason,
                             "min_clearance_m": (None if path.min_clearance_m is None
                                                 else round(path.min_clearance_m, 2))}
        if upright and trailer:
            row["turns_with_trailer"] = turns = []
            row["sides_without_lanes_to_drive"] = off_grid = []
            beside = {side: _lanes_beside(layout, track["rect"], side) for side in ("east", "west")}
            depth = {"east": x1 + 40.0, "west": x0 - 40.0}
            # A side whose lanes the planner cannot drive (see lane_facts) has
            # no turn to try: that is so with or without the track.
            driven = {side: len(lanes) >= 12 and maps.ordinary.free((depth[side], lanes[len(lanes) // 3]))
                      for side, lanes in beside.items()}
            for side, sign, heading in (("east", 1.0, 180.0), ("west", -1.0, 0.0)):
                lanes, inside = beside[side], depth[side]
                if not driven[side]:
                    if len(lanes) >= 12:
                        off_grid.append(side)
                    continue
                third = len(lanes) // 3
                # along the track to a lane ten rows on, on the same side; and across it
                opposite = "west" if side == "east" else "east"
                goals = [("ten_rows_north", (inside, lanes[third + 10])),
                         ("ten_rows_south", (inside, lanes[2 * third - 10]))]
                if driven[opposite]:
                    across = min(beside[opposite], key=lambda v: abs(v - lanes[third] - 25.0))
                    goals.append(("across", (depth[opposite], across)))
                for name, goal in goals:
                    start = (inside, lanes[third] if name != "ten_rows_south" else lanes[2 * third])
                    path, used = _tow(maps, shapes, start, goal, heading)
                    points = used.get("points") or []
                    turns.append({
                        "from_side": side, "turn": name,
                        "start": [round(v, 1) for v in start], "goal": [round(v, 1) for v in goal],
                        "ok": path.ok, "reason": path.reason,
                        "uses_the_track": any(x0 <= p[0] <= x1 for p in points),
                        "length_m": round(path.length_m, 1),
                        "max_hitch_angle_deg": round(path.max_hitch_angle_deg, 1),
                        "min_clearance_m": (None if path.min_clearance_m is None
                                            else round(path.min_clearance_m, 2))})
        out.append(row)
    return out


# --------------------------------------------------------------------------- widths
def width_study(base: Dict[str, Any], centre_x: float, height: float) -> Dict[str, Any]:
    """Is a track of this width, cut through the rows at this place, a way for
    the planner?  Tried at positions a tenth of a metre apart, because the
    planner works on cells (1 m on a farm above 6 ha, 0.5 m below) and a strip
    narrower than a cell is only found where a cell centre happens to lie in it."""
    rows = []
    for width in WIDTHS_M:
        used = []
        for offset in OFFSETS_M:
            c = centre_x + offset
            layout = build_layout(with_tracks(base, [
                {"id": "track_try", "name": "Track", "rect": [c - width / 2, 0, c + width / 2, height]}]))
            routes = RouteMap(layout)
            lanes = _lanes_beside(layout, layout["tracks"][0]["rect"], "east")
            k = len(lanes) // 3
            start, goal = (c + width / 2 + 40.0, lanes[k]), (c + width / 2 + 40.0, lanes[k + 10])
            plan = routes.plan(start, goal)
            straight = abs(goal[1] - start[1]) + 2 * (40.0 + width / 2)
            used.append(bool(plan["ok"] and plan["length_m"] <= 1.5 * straight))
        rows.append({"width_m": width, "row_end_to_row_end_m": width + 1.0,
                     # a row ends 0.5 m outside the track; its end needs 4.1 m of room
                     "strip_left_to_the_planner_m": round(max(0.0, width + 1.0 - 8.2), 2),
                     "usable_at_positions": sum(used), "positions_tried": len(used),
                     "not_usable_at_offsets_m": [o for o, ok in zip(OFFSETS_M, used) if not ok]})
    return {"at_x_m": centre_x, "offsets_m": list(OFFSETS_M), "cell_m": RouteMap(build_layout(
        with_tracks(base, []))).cell, "widths": rows,
        "how": "a route between two lanes ten rows apart, 40 m from the track: usable when it is "
               "not longer than 1.5 times the way over the track"}


# --------------------------------------------------------------------------- ways
def way_facts(maps: Maps, tasks: Sequence[Tuple[str, Tuple[float, float]]],
              home: Sequence[float]) -> Dict[str, Any]:
    per_task, crow, unreachable = {}, 0.0, []
    for task_id, loc in tasks:
        plan = maps.plan(home, loc)
        if not plan["ok"]:
            unreachable.append(task_id)
            continue
        per_task[task_id] = round(plan["length_m"], 1)
        crow += math.hypot(loc[0] - home[0], loc[1] - home[1])
    between, between_crow, cut_off = [], 0.0, 0
    for index, (_a, la) in enumerate(tasks):
        for _b, lb in tasks[index + 1:]:
            plan = maps.plan(la, lb)
            if not plan["ok"]:
                cut_off += 1
                continue
            between.append(plan["length_m"])
            between_crow += math.hypot(lb[0] - la[0], lb[1] - la[1])
    total = sum(per_task.values())
    return {
        "depot_to_tasks_km": round(total / 1000.0, 2),
        "depot_to_task_longest_m": round(max(per_task.values()), 1) if per_task else None,
        "depot_to_task_detour": round(total / crow, 2) if crow else None,
        "tasks_not_reachable": unreachable,
        "between_tasks_pairs": len(between), "between_tasks_not_connected": cut_off,
        "between_tasks_mean_m": round(sum(between) / len(between), 1) if between else None,
        "between_tasks_longest_m": round(max(between), 1) if between else None,
        "between_tasks_detour": round(sum(between) / between_crow, 2) if between_crow else None,
        "depot_to_task_m": per_task,
    }


def trailer_ways(maps: Maps, shapes: Sequence[Dict[str, Any]],
                 tasks: Sequence[Tuple[str, Tuple[float, float]]],
                 home: Sequence[float]) -> Dict[str, Any]:
    per_task, blocked, tightest = {}, [], None
    for task_id, loc in tasks:
        path, _used = _tow(maps, shapes, home, loc, HOME_HEADING_DEG)
        if not path.ok:
            blocked.append({"task": task_id, "reason": path.reason,
                            "where": None if path.where is None else [round(v, 1) for v in path.where]})
            continue
        per_task[task_id] = round(path.length_m, 1)
        if path.min_clearance_m is not None:
            tightest = path.min_clearance_m if tightest is None else min(tightest, path.min_clearance_m)
    return {"reachable": len(per_task), "of": len(tasks), "blocked": blocked,
            "depot_to_tasks_km": round(sum(per_task.values()) / 1000.0, 2),
            "longest_m": round(max(per_task.values()), 1) if per_task else None,
            "tightest_clearance_m": None if tightest is None else round(tightest, 2),
            "depot_to_task_m": per_task}


# --------------------------------------------------------------------------- days
def hhmm(minute: Optional[float]) -> Optional[str]:
    if minute is None:
        return None
    minute = int(round(minute)) % 1440
    return f"{minute // 60:02d}:{minute % 60:02d}"


def play_day(cfg: Dict[str, Any], policy: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """One farm day in virtual time.  ``policy`` None: the charging policy off,
    as it is shipped; a dict: switched on with these settings over the shipped ones."""
    from tests.support.charging_watch import Watch              # noqa: PLC0415
    from tests.support.virtual_farm import VirtualFarm          # noqa: PLC0415

    began = time.perf_counter()
    with tempfile.TemporaryDirectory() as folder, contextlib.redirect_stdout(io.StringIO()):
        farm = VirtualFarm(folder, profile=ORIGINAL, config=copy.deepcopy(cfg), consumption=True,
                           charging=policy)
        try:
            farm.start_day()
            started = farm.farm_min()
            watch = Watch(farm)
            farm.until_farm_min(DAY_END_MIN)
            document = farm.service.document()
            use = {t.id: t.use for t in farm.devices.tractors}
            done = sum(1 for r in document["tasks"] if r["state"] == "completed")
            metres = sum(u.distance_m for u in use.values())
            return {
                "charging_policy": "off (as shipped)" if policy is None else "on",
                "from": hhmm(started), "until": hhmm(DAY_END_MIN),
                "tasks": len(document["tasks"]), "completed": done,
                "missed": sorted(r["id"] for r in document["tasks"] if r["state"] == "missed"),
                "not_finished": sorted(f"{r['id']} ({r['state']})" for r in document["tasks"]
                                       if r["state"] not in ("completed", "missed")),
                "fleet_km": round(metres / 1000.0, 2),
                "km_per_completed_task": round(metres / 1000.0 / done, 2) if done else None,
                "driving_kwh": round(sum(u.driving_kwh for u in use.values()), 2),
                "pto_kwh": round(sum(u.pto_kwh for u in use.values()), 2),
                "standby_kwh": round(sum(u.standby_kwh for u in use.values()), 2),
                "battery_at_end_pct": {t.id: round(t.soc_pct, 1) for t in farm.devices.tractors},
                "lowest_battery_pct": {k: round(v, 1) for k, v in sorted(watch.lowest.items())},
                "ran_empty": sorted(watch.exhausted),
                "charges_asked_for": len(watch.requests),
                "wall_s": round(time.perf_counter() - began, 1),
            }
        finally:
            farm.close()


# --------------------------------------------------------------------------- MuJoCo
def mujoco_python() -> Optional[str]:
    """An interpreter that has MuJoCo: the one named, else the project's own."""
    named = os.environ.get("HARVEST_MUJOCO_PYTHON")
    for candidate in (named, str(REPO / ".venv-mujoco" / "bin" / "python")):
        if candidate and Path(candidate).exists():
            return candidate
    return None


def mujoco_trips(python: str, cfg: Dict[str, Any], trips: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    run = subprocess.run([python, "-m", "tests.support.mujoco_track_checks"],
                         input=json.dumps({"config": cfg, "trips": list(trips)}, default=str),
                         capture_output=True, text=True, cwd=REPO, timeout=1800,
                         env={**os.environ, "MUJOCO_GL": "disable", "DISPLAY": "",
                              "PYTHONDONTWRITEBYTECODE": "1"})
    if run.returncode != 0:
        return {"error": run.stderr[-2000:]}
    return json.loads(run.stdout.strip().splitlines()[-1])


def choose_trips(ways: Dict[str, Dict[str, Any]], trailer: Dict[str, Dict[str, Any]],
                 tasks: Sequence[Tuple[str, Tuple[float, float]]], best: str) -> List[Dict[str, Any]]:
    """Three ways worth driving: the one the tracks shorten most, the longest
    one that is left, and one with the trailer."""
    where = dict(tasks)
    before, after = ways["none"]["depot_to_task_m"], ways[best]["depot_to_task_m"]
    both = [t for t in before if t in after]
    most = max(both, key=lambda t: before[t] - after[t])
    longest = max((t for t in both if t != most), key=lambda t: after[t])
    blocked = [b["task"] for b in (trailer.get("none") or {}).get("blocked", [])]
    towed = blocked[0] if blocked else next(t for t in sorted(both) if t not in (most, longest))
    out = []
    for name, task, implement in (("most_shortened", most, None), ("longest_left", longest, None),
                                  ("with_trailer", towed, "trailer")):
        # time for the way round at towing speed, and as much again
        seconds = 2.0 * before.get(task, 2000.0) / 2.2 + 240.0
        out.append({"name": name, "task": task, "tractor": "tractor_1",
                    "target": list(where[task]), "implement": implement, "seconds": round(seconds)})
    return out


# --------------------------------------------------------------------------- the program
def parse_track(text: str, index: int) -> Dict[str, Any]:
    try:
        x0, y0, x1, y1 = (float(v) for v in text.split(","))
    except ValueError:
        raise argparse.ArgumentTypeError(f"--track wants X0,Y0,X1,Y1 in metres, not {text!r}") from None
    return {"id": f"track_{index + 1}", "name": f"Track {index + 1}", "rect": [x0, y0, x1, y1]}


def evaluate(tracks: Optional[Sequence[Dict[str, Any]]] = None, *, trailer: bool = True,
             days: bool = True, mujoco: bool = True, say=print) -> Dict[str, Any]:
    base = launch_config()
    from_profile = tracks is None
    if from_profile:
        tracks = profile_tracks(base)
    tracks = list(tracks)
    variants: Dict[str, Dict[str, Any]] = {"none": with_tracks(base, [])}
    for track in tracks:
        variants[str(track["id"])] = with_tracks(base, [track])
    best = str(tracks[0]["id"]) if len(tracks) == 1 else "all"
    if len(tracks) > 1:
        # The profile itself when it is the profile that is evaluated.
        variants["all"] = profiles.apply(copy.deepcopy(base), PROFILE) if from_profile \
            else with_tracks(base, tracks)

    layouts = {name: build_layout(cfg) for name, cfg in variants.items()}
    original = layouts["none"]
    tasks = day_tasks(variants["none"])
    home = tuple(original["tractors"][0]["home"])
    report: Dict[str, Any] = {
        "schema": SCHEMA,
        "measured_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "how": ".venv/bin/python scripts/evaluate_cross_track.py --report <this file>",
        "farm": {"profile": ORIGINAL, "bounds": original["bounds"], "yard": original["yard"]["rect"],
                 "rows": len(original["rows"]), "row_length_m": round(row_length(original), 1),
                 "row_direction": original["design"]["row_direction"],
                 "parked_at": [round(v, 1) for v in home],
                 "tasks_of_the_day": len(tasks)},
        "tracks_from": f"profile {PROFILE}" if from_profile else "the command line",
        "tracks_evaluated": [{"id": t["id"], "rect": t["rect"]} for t in tracks],
        "variants": list(variants),
        # "default" is still the bare launch configuration: the same farm, no track.
        "original_profile_unchanged": _same_farm(original, build_layout(copy.deepcopy(base)))
        and not original["tracks"],
        "limits": [
            "One generated day (the configuration's seed) on one farm.",
            "Ways are those of HARVEST's route planner; the days are played on the Lightweight "
            "engine in virtual time, a few ways are driven in MuJoCo, none in Isaac Sim.",
            "The planner's strip on a 10 m track is 2.8 m: one vehicle. Two tractors meeting on "
            "a track is not modelled (no traffic coordination).",
            "Lanes the planner cannot drive (see 'lanes') stay so with a track: a goal in such a "
            "block is approached from the nearest free point.",
            "The cost is row length only: no yield, no cost of building a track, no survey.",
        ],
        "layout": {}, "lanes": {}, "tracks": {}, "ways": {}, "trailer": {}, "days": {}, "mujoco": {},
    }
    maps = {name: Maps(layout) for name, layout in layouts.items()}
    shapes = {name: route_shapes(layout) for name, layout in layouts.items()}

    for name, layout in layouts.items():
        facts = report["layout"][name] = layout_facts(layout, original)
        say(f"{name}: {facts['rows']} rows, {facts['row_length_m']:.0f} m of rows, "
            f"{facts['row_length_given_up_m']:.0f} m ({facts['row_length_given_up_pct']:.2f} %) given up")

    for name, layout in layouts.items():
        facts = report["lanes"][name] = lane_facts(layout, maps[name].ordinary)
        say(f"{name}, lanes the planner drives: " + ", ".join(
            f"{parcel} {row['lanes_the_planner_drives']} of {row['lanes']}"
            for parcel, row in facts.items()))

    final = layouts[best] if tracks else original
    report["tracks"] = track_facts(final, maps[best] if tracks else maps["none"],
                                   shapes[best] if tracks else shapes["none"], trailer=trailer)
    for row in report["tracks"]:
        turns = row.get("turns_with_trailer") or []
        say(f"track {row['id']}: free end to end {row['free_end_to_end']}"
            + (f", with the trailer {row['trailer_one_way']['ok']} and back {row['trailer_back']['ok']}"
               f" (clearance {row['trailer_one_way']['min_clearance_m']} m)" if trailer else "")
            + (f", {sum(1 for t in turns if t['ok'] and t['uses_the_track'])} of {len(turns)} "
               f"turns in and out with the trailer" if turns else "")
            + (f" (no lanes to drive on its {' and '.join(row['sides_without_lanes_to_drive'])} side)"
               if row.get("sides_without_lanes_to_drive") else ""))

    if tracks:
        first = final["tracks"][-1]["rect"]
        report["widths"] = study = width_study(base, (first[0] + first[2]) / 2.0,
                                               float(original["bounds"][3]))
        for row in study["widths"]:
            say(f"a {row['width_m']:.0f} m track through rows: the planner uses it at "
                f"{row['usable_at_positions']} of {row['positions_tried']} positions "
                f"(strip left: {row['strip_left_to_the_planner_m']} m, cells {study['cell_m']} m)")

    for name in variants:
        facts = report["ways"][name] = way_facts(maps[name], tasks, home)
        say(f"{name}: depot to the {len(tasks)} tasks {facts['depot_to_tasks_km']} km "
            f"(longest {facts['depot_to_task_longest_m']} m, {facts['depot_to_task_detour']} times "
            f"the straight line); between tasks {facts['between_tasks_mean_m']} m on average "
            f"({facts['between_tasks_detour']} times)")

    if trailer:
        for name in variants:
            facts = report["trailer"][name] = trailer_ways(maps[name], shapes[name], tasks, home)
            say(f"{name}, with the trailer: {facts['reachable']} of {facts['of']} tasks reachable, "
                f"{facts['depot_to_tasks_km']} km"
                + (f"; blocked: {', '.join(b['task'] + ' (' + str(b['reason']) + ')' for b in facts['blocked'])}"
                   if facts["blocked"] else ""))

    if days:
        for name, cfg in variants.items():
            report["days"][name] = {}
            for label, policy in (("policy_off", None), ("policy_on", {})):
                day = report["days"][name][label] = play_day(cfg, policy)
                say(f"{name}, day with the charging policy {day['charging_policy']}: "
                    f"{day['completed']} of {day['tasks']} tasks completed, {len(day['missed'])} missed, "
                    f"{day['fleet_km']} km, driving {day['driving_kwh']} kWh, "
                    f"lowest battery {min(day['lowest_battery_pct'].values()) if day['lowest_battery_pct'] else None} %"
                    + (f", ran empty: {', '.join(day['ran_empty'])}" if day["ran_empty"] else ""))

    python = mujoco_python() if (mujoco and tracks) else None
    if python is None:
        report["mujoco"] = {"skipped": "not asked for" if not (mujoco and tracks)
                            else "no interpreter with MuJoCo (HARVEST_MUJOCO_PYTHON)"}
        say("MuJoCo: skipped")
    else:
        trips = choose_trips(report["ways"], report["trailer"], tasks, best)
        report["mujoco"]["trips"] = trips
        for name in ("none", best):
            measured = report["mujoco"][name] = mujoco_trips(python, variants[name], trips)
            if "error" in measured:
                say(f"MuJoCo {name}: FAILED")
                continue
            for trip, row in measured["trips"].items():
                say(f"MuJoCo {name}, {trip}: " + ("arrived" if row["arrived"] else "NOT arrived")
                    + f" after {row['sim_s']} s and {row['driven_m']} m"
                    + (f", blocked ({', '.join(row['blocked_reasons'])})" if row["blocked_reasons"] else "")
                    + (f", touched {', '.join(row['contact_with'])}" if row["contact_with"] else ""))
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--report", help="write everything that was measured to this JSON file "
                                         "(- prints it instead)")
    parser.add_argument("--track", action="append", default=[], metavar="X0,Y0,X1,Y1",
                        help="evaluate this rectangle instead of the profile's tracks (repeatable)")
    parser.add_argument("--no-trailer", action="store_true", help="skip the ways with the trailer")
    parser.add_argument("--no-days", action="store_true", help="skip the farm days")
    parser.add_argument("--no-mujoco", action="store_true", help="skip the drives with physics")
    args = parser.parse_args()
    if args.report and Path(args.report).suffix.lower() in (".yaml", ".yml"):
        parser.error("--report writes a JSON report; it never writes a configuration")
    try:
        tracks = [parse_track(text, index) for index, text in enumerate(args.track)] or None
    except argparse.ArgumentTypeError as exc:
        parser.error(str(exc))

    to_stdout = args.report == "-"
    # With "--report -" the report is what is printed; the lines for a reader go to stderr.
    say = (lambda line: print(line, file=sys.stderr)) if to_stdout else print
    report = evaluate(tracks, trailer=not args.no_trailer, days=not args.no_days,
                      mujoco=not args.no_mujoco, say=say)
    if to_stdout:
        print(json.dumps(report, indent=1))
    elif args.report:
        Path(args.report).write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
        print(f"report written to {args.report}")
    failed = any("error" in (report["mujoco"].get(name) or {}) for name in report["variants"])
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
