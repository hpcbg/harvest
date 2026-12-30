"""Seeded driving scenarios for dataset episodes.

A scenario is a short list of PHASES for one tractor.  Each phase is a goal of
exactly the kind HARVEST gives a simulator (a ``harvest-sim`` goal: a target,
an activity, optionally an implement) -- the engines are driven the way a farm
day drives them, only with goals chosen here instead of by the scheduler.

``orchard_tow`` covers, in order: following a vine row, a headland turn into
the next lane, a manoeuvre with the bin trailer coupled, and the approach to a
charging bay.  The seed picks the parcel and the lanes; the same seed, layout
and engine give the same goals.  Only what the engines actually do is in it:
there is no reversing, because no engine's controller reverses.
"""
from __future__ import annotations

import random
from typing import Any, Dict, List

SCENARIOS = ("orchard_tow",)
#: How close to a phase's goal counts as there (m).  HARVEST's task radius is
#: 6 m; scenarios drive closer so a lane is followed along most of its length.
ARRIVE_M = 2.0


def _lanes(layout: Dict[str, Any]) -> Dict[str, List[Dict[str, float]]]:
    """parcel id -> lanes (the strips between adjacent vine rows), south to north."""
    by_parcel: Dict[str, List[Dict[str, Any]]] = {}
    for row in layout["rows"]:
        by_parcel.setdefault(row["parcel"], []).append(row)
    out: Dict[str, List[Dict[str, float]]] = {}
    for parcel, rows in by_parcel.items():
        rows = sorted(rows, key=lambda r: r["y"])
        out[parcel] = [{"y": (a["y"] + b["y"]) / 2.0, "x0": max(a["x0"], b["x0"]),
                        "x1": min(a["x1"], b["x1"]), "width": b["y"] - a["y"]}
                       for a, b in zip(rows, rows[1:])]
    return {k: v for k, v in out.items() if len(v) >= 3}


def build(name: str, layout: Dict[str, Any], scene: Dict[str, Any], tractor_id: str,
          seed: int) -> Dict[str, Any]:
    """``{"name", "seed", "tractor", "phases": [{"name", "goal", "timeout_s"}], "choices"}``."""
    if name not in SCENARIOS:
        raise ValueError(f"unknown scenario {name!r}; known: {', '.join(SCENARIOS)}")
    rng = random.Random(f"{name}:{seed}:{layout.get('fingerprint', '')}")
    lanes = _lanes(layout)
    if not lanes:
        raise ValueError("this farm has no parcel with three adjacent vine rows")
    parcels = sorted(lanes)
    parcel = rng.choice(parcels)
    index = rng.randrange(0, len(lanes[parcel]) - 1)
    first, second = lanes[parcel][index], lanes[parcel][index + 1]
    # Which end of the lane is nearer the farm's main track decides the far end.
    tracks = [t["rect"] for t in layout["tracks"]]
    main_x = (tracks[0][0] + tracks[0][2]) / 2.0 if tracks else (layout["bounds"][0] + layout["bounds"][2]) / 2.0
    near_end_is_x1 = abs(first["x1"] - main_x) < abs(first["x0"] - main_x)
    inset = 6.0 + rng.uniform(0.0, 4.0)
    far_x = (first["x0"] + inset) if near_end_is_x1 else (first["x1"] - inset)
    back_x = (second["x1"] - 14.0) if near_end_is_x1 else (second["x0"] + 14.0)
    other = rng.choice([p for p in parcels if p != parcel] or [parcel])
    tow_lane = lanes[other][rng.randrange(0, len(lanes[other]))]
    tow_x = (tow_lane["x0"] + tow_lane["x1"]) / 2.0 + rng.uniform(-8.0, 8.0)
    chargers = [e for e in scene["entities"] if e["kind"] == "charger"]
    charger = chargers[rng.randrange(len(chargers))] if chargers else None

    def task(phase: str, target: List[float], implement: Any = None, timeout: float = 240.0) -> Dict[str, Any]:
        return {"name": phase, "timeout_s": timeout, "goal": {
            "target": [round(target[0], 2), round(target[1], 2)], "activity": "task",
            "task_id": f"episode:{phase}", "work_seconds": 0.0, "work_radius_m": ARRIVE_M,
            "implement": implement, "charging": False, "docked_charger": None}}

    phases = [
        task("row_following", [far_x, first["y"]]),
        task("headland_turn", [back_x, second["y"]]),
        task("trailer_maneuver", [tow_x, tow_lane["y"]], implement="trailer", timeout=360.0),
    ]
    if charger is not None:
        phases.append({"name": "depot_approach", "timeout_s": 300.0, "goal": {
            "target": [float(charger["pose"][0]), float(charger["pose"][1])],
            "activity": "charging", "task_id": None, "work_seconds": 0.0,
            "work_radius_m": ARRIVE_M, "implement": None, "charging": False,
            "docked_charger": charger["id"]}})
    return {"name": name, "seed": seed, "tractor": tractor_id, "phases": phases,
            "choices": {"parcel": parcel, "lane_index": index, "tow_parcel": other,
                        "charger": charger["id"] if charger else None}}


__all__ = ["ARRIVE_M", "SCENARIOS", "build"]
