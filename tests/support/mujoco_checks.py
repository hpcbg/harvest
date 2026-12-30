"""Headless MuJoCo scenarios, run in the interpreter that has MuJoCo.

    python -m tests.support.mujoco_checks < applied-config.json   -> one JSON document on stdout

Kept apart from the unittest file because MuJoCo is optional: the test suite
runs this module with ``HARVEST_MUJOCO_PYTHON`` (or the current interpreter if
it has the package) and skips when neither does.  Everything asserted about the
physics engine is a number MEASURED here from the simulation -- nothing in this
file sets a pose.
"""
from __future__ import annotations

import copy
import json
import math
import os
import sys
import time

os.environ.setdefault("MUJOCO_GL", "disable")


def main() -> int:
    import mujoco                                                   # noqa: PLC0415
    from harvest_integrations.farm import build_layout
    from harvest_integrations.farm.vehicle import VEHICLE
    from harvest_integrations.simulators import mujoco_backend as mb
    from harvest_integrations.simulators.isaac import contract

    # The profile is applied by the caller (which has PyYAML); this interpreter
    # needs nothing but MuJoCo and the standard library.
    cfg = json.loads(sys.stdin.read())
    layout = build_layout(cfg)
    scene = contract.scene_from_config(cfg)
    fingerprint = contract.scene_fingerprint(scene)
    out = {"mujoco": mujoco.__version__, "gl": os.environ.get("MUJOCO_GL"),
           "opengl_loaded": any(m.startswith(("OpenGL", "glfw")) for m in sys.modules)}

    def run(goals, seconds, extra=(), until=None, watch="tractor_1"):
        adapter = mb.MujocoAdapter(extra_obstacles=extra)
        adapter.start(layout, scene, fingerprint)
        adapter.apply_command({"scene_fingerprint": fingerprint, "goals": goals, "chargers": {}})
        trace, limit = [], adapter._wheel_limit                      # noqa: SLF001
        ctrl_peak = speed_peak = 0.0
        wall = time.time()
        for _ in range(int(seconds / 0.1)):
            adapter.step(0.1)
            row = adapter.entities()[watch]
            ctrl_peak = max(ctrl_peak, float(abs(adapter.data.ctrl).max()))
            speed_peak = max(speed_peak, row["speed_mps"])
            trace.append((round(adapter.kin.sim_time_s, 1), row["pose"], row["heading_deg"],
                          row["speed_mps"], row["contact"]))
            if until and until(row, adapter):
                break
        row = adapter.entities()[watch]
        return {"row": row, "sim_s": round(adapter.kin.sim_time_s, 1), "wall_s": round(time.time() - wall, 2),
                "ctrl_peak": round(ctrl_peak, 3), "ctrl_limit": round(limit, 3),
                "speed_peak": round(speed_peak, 2), "trace": trace,
                "health": adapter.health(), "z": round(adapter._state[watch]["z"], 3),   # noqa: SLF001
                "routes": adapter.routes(), "adapter": adapter}

    def task(x, y, seconds=2.0):
        return {"tractor_1": {"target": [x, y], "task_id": "task_x", "activity": "task",
                              "work_radius_m": 6.0, "work_seconds": seconds}}

    goal = [30.0, 62.0]

    # 1. Arrival: drive from the yard into Block A, round a row end, stop in the zone.
    r = run(task(*goal), 150, until=lambda row, a: row["at_task"])
    headings = [t[2] for t in r["trace"]]
    trellis = sum(1 for t in r["trace"] if t[4] and "trellis" in str(t[4]))
    out["arrival"] = {
        "at_task": r["row"]["at_task"], "distance_m": r["row"]["distance_to_target_m"],
        "sim_s": r["sim_s"], "wall_s": r["wall_s"], "speed_peak": r["speed_peak"],
        "max_speed": VEHICLE["max_speed_mps"], "ctrl_peak": r["ctrl_peak"], "ctrl_limit": r["ctrl_limit"],
        "turned_deg": round(sum(abs((b - a + 180.0) % 360.0 - 180.0)
                                for a, b in zip(headings, headings[1:])), 1),
        "trellis_contact_samples": trellis,
        "wheel_axle_z": r["z"], "stopped_speed": r["row"]["speed_mps"], "blocked": r["row"]["blocked"],
        "start": r["trace"][0][1], "travelled_m": round(sum(
            math.hypot(b[1][0] - a[1][0], b[1][1] - a[1][1]) for a, b in zip(r["trace"], r["trace"][1:])), 1)}
    # ... and the work is then timed, and completes only after arriving.
    adapter = r["adapter"]
    for _ in range(40):
        adapter.step(0.1)
        time.sleep(0.06)
    out["arrival"]["task_complete"] = adapter.entities()["tractor_1"]["task_complete"]

    # 2. Braking: at speed on the track, the goal is withdrawn; measure the stop.
    adapter = mb.MujocoAdapter()
    adapter.start(layout, scene, fingerprint)
    adapter.apply_command({"scene_fingerprint": fingerprint, "goals": task(*goal), "chargers": {}})
    fast = None
    for _ in range(400):
        adapter.step(0.05)
        row = adapter.entities()["tractor_1"]
        if row["speed_mps"] >= 2.2:
            fast = row
            break
    adapter.apply_command({"scene_fingerprint": fingerprint,
                           "goals": {"tractor_1": {"activity": "idle"}}, "chargers": {}})
    stop_s = None
    for k in range(200):
        adapter.step(0.05)
        row = adapter.entities()["tractor_1"]
        if row["speed_mps"] < 0.05:
            stop_s = round((k + 1) * 0.05, 2)
            break
    out["braking"] = {"from_speed": fast and fast["speed_mps"], "stop_s": stop_s,
                      "stop_distance_m": fast and round(math.hypot(row["pose"][0] - fast["pose"][0],
                                                                 row["pose"][1] - fast["pose"][1]), 2),
                      "brake_limit_mps2": VEHICLE["max_brake_mps2"]}

    # 3. Obstacle contact: a crate the planner does not know about, across the route.
    first = run(task(*goal), 12)
    path = first["routes"]["tractor_1"]["points"]
    ax, ay = first["trace"][0][1]
    bx, by = path[1] if len(path) > 1 else goal
    for wx, wy in path[1:]:
        if math.hypot(wx - ax, wy - ay) > 9.0:
            bx, by = wx, wy
            break
    d = math.hypot(bx - ax, by - ay)
    cx, cy = ax + (bx - ax) / d * 8.0, ay + (by - ay) / d * 8.0
    crate = [{"id": "test/crate", "type": "box", "kind": "test", "pos": [cx, cy, 0.5],
              "size": [1.0, 6.0, 1.0], "yaw_deg": math.degrees(math.atan2(by - ay, bx - ax))}]
    r = run(task(*goal, seconds=1.0), 60, extra=crate)
    out["blocked"] = {"blocked": r["row"]["blocked"], "contact": r["row"]["contact"],
                      "at_task": r["row"]["at_task"], "task_complete": r["row"]["task_complete"],
                      "task_progress_pct": r["row"]["task_progress_pct"],
                      "distance_m": r["row"]["distance_to_target_m"], "sim_s": r["sim_s"],
                      "problems": r["health"]["problems"], "crate": [round(cx, 1), round(cy, 1)]}

    # 4. Charger approach: park on the pad, facing the cabinet, without hitting it.
    bay = layout["depot"]["bays"][0]
    charge = {"tractor_1": {"target": list(bay["pad"]), "activity": "charging",
                            "docked_charger": bay["id"], "charging": True}}
    r = run(charge, 90, until=lambda row, a: row["docked"] and not row["moving"] and a._state["tractor_1"]["aligned"])  # noqa: SLF001
    out["charger"] = {"docked": r["row"]["docked"], "offset_m": round(math.hypot(
        r["row"]["pose"][0] - bay["pad"][0], r["row"]["pose"][1] - bay["pad"][1]), 2),
        "heading_error_deg": round(abs((r["row"]["heading_deg"] - bay["heading_deg"] + 180) % 360 - 180), 1),
        "cabinet_contact_samples": sum(1 for t in r["trace"] if t[4]), "sim_s": r["sim_s"],
        "tolerance_m": mb.CHARGER_TOLERANCE_M}

    # 5. Determinism: the same inputs give the same model and the same motion.
    a = run(task(*goal), 6)
    b = run(task(*goal), 6)
    out["deterministic"] = {"mjcf": a["adapter"].mjcf == b["adapter"].mjcf,
                            "pose": a["row"]["pose"] == b["row"]["pose"], "nbody": int(a["adapter"].model.nbody),
                            "ngeom": int(a["adapter"].model.ngeom), "nu": int(a["adapter"].model.nu)}
    print(json.dumps(out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
