"""Headless MuJoCo scenarios at the charging bays, run in the interpreter that has MuJoCo.

    python -m tests.support.mujoco_charger_checks < applied-config.json  -> one JSON line

Like tests/support/mujoco_checks.py: everything reported is MEASURED from the
simulation.  Nothing here sets a pose, a heading or a speed.

Three farm stories, each driven by goals alone:

``after_trailer``  tractor 3 tows the bin trailer to the far east task, is sent
                   to charger 1 (the approach that ended behind the cabinet on a
                   recorded farm day), charges, and is then sent away again with
                   the trailer -- approach, stay and departure next to a cabinet.
``second_bay``     tractor 1 goes from its parking place to charger 2 and leaves
                   for a task with a mounted tool.
``first_turn``     tractor 2 is given a goal behind it before the first physics
                   step, so its day begins with a long turn on the spot.
"""
from __future__ import annotations

import json
import math
import os
import sys

os.environ.setdefault("MUJOCO_GL", "disable")

#: Inside this distance of the pad the tractor counts as "at the bay" for the
#: measurements (the dock radius HARVEST uses to call a tractor connected).
BAY_ZONE_M = 1.5
#: A departure is measured until the tractor is this far from the pad.
LEFT_M = 16.0


def main() -> int:
    from harvest_integrations.farm import build_layout, inventory
    from harvest_integrations.farm import trailer as trailer_model
    from harvest_integrations.simulators import mujoco_backend as mb
    from harvest_integrations.simulators.isaac import contract

    cfg = json.loads(sys.stdin.read())
    layout = build_layout(cfg)
    scene = contract.scene_from_config(cfg)
    fingerprint = contract.scene_fingerprint(scene)
    bays = {b["id"]: b for b in layout["depot"]["bays"]}
    tasks = {t["id"]: t for t in cfg["tasks"]}
    # What stands at the depot: the cabinets and the shed a tractor must not touch.
    depot = [s for s in inventory.collision_shapes(layout)
             if s.get("kind") in ("charger", "building", "cabinet")]

    def command(who, goal):
        return {"scene_fingerprint": fingerprint, "chargers": {}, "goals": {who: goal}}

    def to_task(task_id, seconds=1.0):
        t = tasks[task_id]
        return {"target": [float(t["location"]["x"]), float(t["location"]["y"])], "task_id": task_id,
                "activity": "task", "work_radius_m": 6.0, "work_seconds": seconds,
                "implement": t.get("implement")}

    def to_bay(bay_id):
        return {"target": list(bays[bay_id]["pad"]), "activity": "charging",
                "docked_charger": bay_id, "charging": True}

    def outline_gap(row):
        """Smallest gap between the tractor (and its trailer, when coupled) and
        anything standing at the depot, from the measured poses."""
        trailer = row.get("trailer") or {}
        yaw = trailer.get("yaw_deg") if trailer.get("attachment") == "attached" else None
        gap, who = trailer_model.clearance(
            trailer_model.footprint_circles(row["pose"], row["heading_deg"], yaw), depot)
        return gap, who

    def drive(adapter, who, seconds, until):
        row = adapter.entities()[who]
        for _ in range(int(seconds / 0.1)):
            adapter.step(0.1)
            row = adapter.entities()[who]
            if until(row):
                break
        return row

    def approach(adapter, who, bay_id, seconds=150.0):
        """Send ``who`` to a bay and measure how it gets onto the pad."""
        bay = bays[bay_id]
        pad, state = bay["pad"], adapter._state[who]                 # noqa: SLF001
        adapter.apply_command(command(who, to_bay(bay_id)))
        began = adapter.kin.sim_time_s
        contacts_before = state["contacts"]
        m = {"bay": bay_id, "arrived_s": None, "settled_s": None, "strayed_m": 0.0,
             "speed_entering_zone_mps": None, "speed_peak_in_zone_mps": 0.0,
             "blocked_samples": 0, "contact_with": [], "min_gap_m": None, "nearest": None,
             "turned_in_zone_deg": 0.0}
        last_heading = None
        row = adapter.entities()[who]
        for _ in range(int(seconds / 0.1)):
            adapter.step(0.1)
            row = adapter.entities()[who]
            now = adapter.kin.sim_time_s - began
            d = math.hypot(row["pose"][0] - pad[0], row["pose"][1] - pad[1])
            if row.get("blocked"):
                m["blocked_samples"] += 1
            if row.get("contact") and row["contact"] not in m["contact_with"]:
                m["contact_with"].append(row["contact"])
            gap, who_near = outline_gap(row)
            if m["min_gap_m"] is None or gap < m["min_gap_m"]:
                m["min_gap_m"], m["nearest"] = round(gap, 3), who_near
            if d <= BAY_ZONE_M:
                if m["speed_entering_zone_mps"] is None:
                    m["speed_entering_zone_mps"] = round(row["speed_mps"], 2)
                m["speed_peak_in_zone_mps"] = max(m["speed_peak_in_zone_mps"], round(row["speed_mps"], 2))
                if last_heading is not None:
                    m["turned_in_zone_deg"] += abs((row["heading_deg"] - last_heading + 180.0) % 360.0 - 180.0)
                last_heading = row["heading_deg"]
            else:
                last_heading = None
            if m["arrived_s"] is None and d <= mb.CHARGER_TOLERANCE_M:
                m["arrived_s"] = round(now, 1)
            if m["arrived_s"] is not None:
                m["strayed_m"] = max(m["strayed_m"], round(d, 2))
            if row["docked"] and not row["moving"] and state["aligned"]:
                m["settled_s"] = round(now, 1)
                break
        m.update(
            docked=bool(row["docked"]), aligned=bool(state["aligned"]),
            offset_m=round(math.hypot(row["pose"][0] - pad[0], row["pose"][1] - pad[1]), 2),
            heading_error_deg=round(abs((row["heading_deg"] - bay["heading_deg"] + 180.0) % 360.0 - 180.0), 1),
            contact_samples=state["contacts"] - contacts_before,
            turned_in_zone_deg=round(m["turned_in_zone_deg"], 1),
            settle_after_arriving_s=(None if m["arrived_s"] is None or m["settled_s"] is None
                                     else round(m["settled_s"] - m["arrived_s"], 1)),
            tolerance_m=mb.CHARGER_TOLERANCE_M, pose=[round(v, 2) for v in row["pose"]])
        return m

    def stay(adapter, who, bay_id, seconds=20.0):
        """Charging is timed, not simulated: the tractor has only to stand still."""
        pad = bays[bay_id]["pad"]
        before = adapter.entities()[who]
        worst = 0.0
        for _ in range(int(seconds / 0.1)):
            adapter.step(0.1)
            row = adapter.entities()[who]
            worst = max(worst, math.hypot(row["pose"][0] - before["pose"][0],
                                          row["pose"][1] - before["pose"][1]))
        row = adapter.entities()[who]
        return {"moved_m": round(worst, 3), "docked": bool(row["docked"]),
                "offset_m": round(math.hypot(row["pose"][0] - pad[0], row["pose"][1] - pad[1]), 2),
                "speed_mps": round(row["speed_mps"], 3)}

    def depart(adapter, who, bay_id, task_id, seconds=150.0):
        """Send ``who`` from the pad to a task and measure how it gets away."""
        bay = bays[bay_id]
        pad, state = bay["pad"], adapter._state[who]                 # noqa: SLF001
        ux, uy = math.cos(math.radians(bay["heading_deg"])), math.sin(math.radians(bay["heading_deg"]))
        adapter.apply_command(command(who, to_task(task_id)))
        began = adapter.kin.sim_time_s
        contacts_before = state["contacts"]
        m = {"bay": bay_id, "task": task_id, "implement": tasks[task_id].get("implement"),
             "blocked_samples": 0, "blocked_reasons": [], "contact_with": [], "min_gap_m": None,
             "nearest": None, "coupled_at_m": None, "coupled_gap_m": None,
             "toward_cabinet_m": 0.0, "left_s": None}
        row = adapter.entities()[who]
        for _ in range(int(seconds / 0.1)):
            adapter.step(0.1)
            row = adapter.entities()[who]
            now = adapter.kin.sim_time_s - began
            d = math.hypot(row["pose"][0] - pad[0], row["pose"][1] - pad[1])
            if row.get("blocked"):
                m["blocked_samples"] += 1
                if row.get("blocked_reason") and row["blocked_reason"] not in m["blocked_reasons"]:
                    m["blocked_reasons"].append(row["blocked_reason"])
            if row.get("contact") and row["contact"] not in m["contact_with"]:
                m["contact_with"].append(row["contact"])
            gap, who_near = outline_gap(row)
            if m["min_gap_m"] is None or gap < m["min_gap_m"]:
                m["min_gap_m"], m["nearest"] = round(gap, 3), who_near
            # how far the tractor went TOWARDS the cabinet, measured along the bay
            m["toward_cabinet_m"] = max(m["toward_cabinet_m"], round(
                (row["pose"][0] - pad[0]) * ux + (row["pose"][1] - pad[1]) * uy, 2))
            trailer = row.get("trailer") or {}
            if m["coupled_at_m"] is None and trailer.get("attachment") == "attached":
                m["coupled_at_m"], m["coupled_gap_m"] = round(d, 2), round(gap, 3)
            if d >= LEFT_M:
                m["left_s"] = round(now, 1)
                break
        m.update(left=m["left_s"] is not None, contact_samples=state["contacts"] - contacts_before,
                 away_m=round(math.hypot(row["pose"][0] - pad[0], row["pose"][1] - pad[1]), 1),
                 trailer=(row.get("trailer") or {}).get("attachment"),
                 route_ok=bool((adapter.routes().get(who) or {}).get("ok")),
                 blocked=bool(row.get("blocked")), blocked_reason=row.get("blocked_reason"))
        return m

    out = {}

    # 1. The recorded failure: from the east task with the trailer to charger 1,
    #    then away again with the trailer.
    adapter = mb.MujocoAdapter()
    adapter.start(layout, scene, fingerprint)
    adapter.apply_command(command("tractor_3", to_task("task_006")))
    row = drive(adapter, "tractor_3", 200.0, lambda r: r["at_task"])
    story = {"reached_task": bool(row["at_task"]),
             "trailer_at_task": (row.get("trailer") or {}).get("attachment")}
    story["approach"] = approach(adapter, "tractor_3", "charger_1")
    story["stay"] = stay(adapter, "tractor_3", "charger_1")
    story["depart"] = depart(adapter, "tractor_3", "charger_1", "task_003")
    story["sim_s"] = round(adapter.kin.sim_time_s, 1)
    out["after_trailer"] = story

    # 2. The other bay, from a parking place, and away with a mounted tool.
    adapter = mb.MujocoAdapter()
    adapter.start(layout, scene, fingerprint)
    story = {"approach": approach(adapter, "tractor_1", "charger_2")}
    story["stay"] = stay(adapter, "tractor_1", "charger_2", seconds=5.0)
    story["depart"] = depart(adapter, "tractor_1", "charger_2", "task_001")
    story["sim_s"] = round(adapter.kin.sim_time_s, 1)
    out["second_bay"] = story

    # 3. A day that begins with a long turn: the goal is there before the first step.
    adapter = mb.MujocoAdapter()
    adapter.start(layout, scene, fingerprint)
    start = adapter.entities()["tractor_2"]
    adapter.apply_command(command("tractor_2", to_bay("charger_1")))
    blocked, turned, moved, last = 0, 0.0, 0.0, start["heading_deg"]
    for _ in range(120):                                       # the first 12 s
        adapter.step(0.1)
        row = adapter.entities()["tractor_2"]
        blocked += 1 if row.get("blocked") else 0
        turned += abs((row["heading_deg"] - last + 180.0) % 360.0 - 180.0)
        last = row["heading_deg"]
        moved = max(moved, math.hypot(row["pose"][0] - start["pose"][0], row["pose"][1] - start["pose"][1]))
    out["first_turn"] = {"blocked_samples": blocked, "turned_deg": round(turned, 1),
                         "moved_m": round(moved, 2), "after_s": 12.0,
                         "blocked_after_s": mb.BLOCKED_AFTER_S}
    print(json.dumps(out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
