"""Headless MuJoCo drives across a farm, run in the interpreter that has MuJoCo.

    python -m tests.support.mujoco_track_checks < request.json  -> one JSON line

``request``: ``{"config": <applied configuration>, "trips": [{"name", "tractor",
"target": [x, y], "implement": null | "trailer", "seconds": 900}]}``.

Every trip starts a new simulation with the tractors at their places, gives ONE
tractor a goal and steps the physics until it is at the goal or the time is up.
Like tests/support/mujoco_checks.py: everything reported is MEASURED from the
simulation -- the time, the metres driven, what was touched.  Nothing here sets
a pose, a heading or a speed.  It is how a farm track is tried out with physics
(scripts/evaluate_cross_track.py, tests/test_cross_track.py).
"""
from __future__ import annotations

import json
import math
import os
import sys
import time

os.environ.setdefault("MUJOCO_GL", "disable")

STEP_S = 0.1


def main() -> int:
    from harvest_integrations.farm import build_layout
    from harvest_integrations.simulators import mujoco_backend as mb
    from harvest_integrations.simulators.isaac import contract

    request = json.loads(sys.stdin.read())
    cfg = request["config"]
    layout = build_layout(cfg)
    scene = contract.scene_from_config(cfg)
    fingerprint = contract.scene_fingerprint(scene)
    out = {"profile": layout["profile"]["id"], "tracks": [t["id"] for t in layout["tracks"]],
           "rows": len(layout["rows"]), "trips": {}}

    for trip in request["trips"]:
        who, target = str(trip["tractor"]), [float(v) for v in trip["target"]]
        began_wall = time.perf_counter()
        adapter = mb.MujocoAdapter()
        adapter.start(layout, scene, fingerprint)
        state = adapter._state[who]                                   # noqa: SLF001
        row = adapter.entities()[who]
        start = list(row["pose"])
        adapter.apply_command({"scene_fingerprint": fingerprint, "chargers": {}, "goals": {who: {
            "target": target, "task_id": str(trip["name"]), "activity": "task",
            "work_radius_m": 6.0, "work_seconds": 1.0, "implement": trip.get("implement")}}})
        began, contacts_before = adapter.kin.sim_time_s, state["contacts"]
        driven, last, blocked, reasons, touched, peak = 0.0, start, 0, [], [], 0.0
        planned = None
        for _ in range(int(float(trip.get("seconds", 900.0)) / STEP_S)):
            adapter.step(STEP_S)
            row = adapter.entities()[who]
            driven += math.hypot(row["pose"][0] - last[0], row["pose"][1] - last[1])
            last = list(row["pose"])
            peak = max(peak, float(row["speed_mps"]))
            if planned is None:
                route = adapter.routes().get(who) or {}
                if route.get("ok") and route.get("remaining_m") is not None:
                    planned = route["remaining_m"]         # the engine's own route, at the start
            if row.get("blocked"):
                blocked += 1
                if row.get("blocked_reason") and row["blocked_reason"] not in reasons:
                    reasons.append(row["blocked_reason"])
            if row.get("contact") and row["contact"] not in touched:
                touched.append(row["contact"])
            if row["at_task"]:
                break
        seconds = adapter.kin.sim_time_s - began
        out["trips"][str(trip["name"])] = {
            "tractor": who, "from": [round(v, 1) for v in start], "target": target,
            "implement": trip.get("implement"),
            "crow_flies_m": round(math.hypot(target[0] - start[0], target[1] - start[1]), 1),
            "planned_m": None if planned is None else round(float(planned), 1),
            "arrived": bool(row["at_task"]), "sim_s": round(seconds, 1), "driven_m": round(driven, 1),
            "mean_speed_mps": round(driven / seconds, 2) if seconds > 0 else None,
            "peak_speed_mps": round(peak, 2),
            "short_of_goal_m": round(math.hypot(row["pose"][0] - target[0], row["pose"][1] - target[1]), 1),
            "blocked_samples": blocked, "blocked_reasons": reasons,
            "contact_samples": state["contacts"] - contacts_before, "contact_with": touched,
            "trailer": (row.get("trailer") or {}).get("attachment"),
            "wall_s": round(time.perf_counter() - began_wall, 1)}
    print(json.dumps(out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
