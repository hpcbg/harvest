"""Headless MuJoCo trailer scenario, run in the interpreter that has MuJoCo.

    python -m tests.support.mujoco_trailer_checks < applied-config.json  -> one JSON line

Like tests/support/mujoco_checks.py: everything reported is MEASURED from the
simulation.  Nothing here sets a pose or a hitch angle.
"""
from __future__ import annotations

import json
import os
import sys

os.environ.setdefault("MUJOCO_GL", "disable")


def main() -> int:
    from harvest_integrations.farm import build_layout
    from harvest_integrations.simulators import mujoco_backend as mb
    from harvest_integrations.simulators.isaac import contract

    cfg = json.loads(sys.stdin.read())
    layout = build_layout(cfg)
    scene = contract.scene_from_config(cfg)
    fingerprint = contract.scene_fingerprint(scene)

    def goal(target, implement):
        return {"scene_fingerprint": fingerprint, "chargers": {}, "goals": {"tractor_1": {
            "target": target, "task_id": "task_tow", "activity": "task", "work_radius_m": 6.0,
            "work_seconds": 1.0, "implement": implement}}}

    adapter = mb.MujocoAdapter()
    adapter.start(layout, scene, fingerprint)
    out = {"joints_before": int(adapter.model.njnt)}
    adapter.apply_command(goal([130.0, 72.0], "trailer"))
    angles, sources, states, overwritten = [], set(), [], 0
    row = None
    for _ in range(2400):
        adapter.step(0.1)
        row = adapter.entities()["tractor_1"]
        trailer = row.get("trailer") or {}
        states.append(trailer.get("attachment"))
        if trailer.get("attachment") == "attached":
            angles.append(trailer["hitch_angle_deg"])
            sources.add(trailer.get("source"))
        if row["at_task"]:
            break
    out.update(
        reached=bool(row["at_task"]), blocked=bool(row.get("blocked")),
        blocked_reason=row.get("blocked_reason"), sim_s=round(adapter.kin.sim_time_s, 1),
        angle_min=min(angles) if angles else None, angle_max=max(angles) if angles else None,
        sources=sorted(s for s in sources if s), states=sorted({s for s in states if s}),
        joints_towing=int(adapter.model.njnt),
        tow=adapter.health()["physics"]["tractor_1"]["trailer"],
        contact_samples=adapter.health()["physics"]["tractor_1"]["contact_samples"],
        capabilities_trailer=adapter.capabilities().get("trailer"),
        last_trailer=row.get("trailer"), implement=row.get("implement"))
    # uncouple: a task with no towed implement; the tractor must stay where it is
    pose_before = list(row["pose"])
    adapter.apply_command(goal(list(row["pose"]), None))
    for _ in range(5):
        adapter.step(0.1)
    after = adapter.entities()["tractor_1"]
    out.update(trailer_after_uncouple=after.get("trailer"), joints_after=int(adapter.model.njnt),
               moved_on_uncouple=round(((after["pose"][0] - pose_before[0]) ** 2
                                        + (after["pose"][1] - pose_before[1]) ** 2) ** 0.5, 3))
    print(json.dumps(out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
