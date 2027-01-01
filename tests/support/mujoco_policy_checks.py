"""The charging policy with real MuJoCo physics, run in the interpreter that has MuJoCo.

    python -m tests.support.mujoco_policy_checks < applied-config.json  -> one JSON line

THE PARTS ARE THE REAL ONES: the policy (charging.py), the simulated devices
with their docking rules (simulators/farm_state.py), the goal builder through
which every engine is commanded (contract.goals_from_snapshot) and the MuJoCo
engine.  Each farm minute (one simulated second) the devices tick, the policy
looks, its commands go to the devices and the goals to the engine -- the loop of
the running stack, with function calls for wires.

WHAT IS NOT HERE is HARVEST's scheduler and its task service: they need packages
the MuJoCo interpreter does not have.  They are tested on whole farm days with
the Lightweight engine (tests/test_charging_days.py).  Where a story needs a
task to be given, this module gives it, and says so.

BATTERIES are charged by the devices as always.  Nothing drains them here (no
activity documents are delivered), and where a story needs another level it is
set in the device and the story says so.  Everything about MOTION is measured:
no pose, heading or speed is ever set.

``queue``     All three tractors have to charge and there are two chargers.  Two
              drive into their bays; the third waits at its place.  Then one
              battery is set to 85 %: that tractor gives its charger up, backs
              out and parks, and the one that waited drives in.
``for_work``  A charging tractor is given the bin-trailer task: the policy ends
              its charge, and it backs out of the bay, couples the trailer in
              the yard and drives off.
"""
from __future__ import annotations

import copy
import json
import math
import os
import sys

os.environ.setdefault("MUJOCO_GL", "disable")

#: Engine steps per simulated second, as the engines' runner.
HZ = 30
#: A departure is measured until the tractor is this far from the pad.
LEFT_M = 16.0


def main() -> int:
    from harvest_control.interface import (ChargerLevel, ChargerState, CommandType,
                                           FleetSnapshot, GridState, TractorState)
    from harvest_integrations import charging, codec
    from harvest_integrations.farm import build_layout, inventory
    from harvest_integrations.farm import trailer as trailer_model
    from harvest_integrations.simulators import mujoco_backend as mb
    from harvest_integrations.simulators.farm_state import FarmState
    from harvest_integrations.simulators.isaac import contract

    base = json.loads(sys.stdin.read())

    class Farm:
        """Devices, policy, goal builder and engine, stepped together."""

        def __init__(self, levels, settings):
            cfg = copy.deepcopy(base)
            for entry in cfg["tractors"]["fleet"]:
                if entry["id"] in levels:
                    entry["initial_soc_percent"] = levels[entry["id"]]
            cfg.setdefault("integrations", {})["charging_policy"] = {"enabled": True, **settings}
            self.cfg = cfg
            self.layout = build_layout(cfg)
            self.scene = contract.scene_from_config(cfg)
            self.bays = {b["id"]: b for b in self.layout["depot"]["bays"]}
            self.tasks = {t["id"]: t for t in cfg["tasks"]}
            self.depot = [s for s in inventory.collision_shapes(self.layout)
                          if s.get("kind") in ("charger", "building", "cabinet")]
            self.devices = FarmState.from_config(cfg)
            self.policy = charging.ChargePolicy.from_config(cfg, simulated=True)
            self.engine = mb.MujocoAdapter()
            self.engine.start(self.layout, self.scene, contract.scene_fingerprint(self.scene))
            self.ids = [t.id for t in self.devices.tractors]
            self.given = {}                       # tractor -> the task this story gave it
            self.steps = 0
            self.requests, self.releases, self.dockings = [], [], []
            self.docked = {c.id: None for c in self.devices.chargers}
            self.m = {t: {"contact_with": [], "blocked_samples": 0, "blocked_reasons": [],
                          "min_gap_m": None, "nearest": None} for t in self.ids}
            self.contacts0 = {t: self.engine._state[t]["contacts"] for t in self.ids}  # noqa: SLF001
            self.closest_pair_m = None
            self.states = {t: [] for t in self.ids}
            self.second()

        # -- what is measured -----------------------------------------------------
        def row(self, tractor):
            return self.engine.entities()[tractor]

        def seconds(self):
            return round(self.steps / HZ, 1)

        def metres(self, tractor, place):
            pose = self.row(tractor)["pose"]
            return math.hypot(pose[0] - place[0], pose[1] - place[1])

        def device(self, tractor):
            return next(t for t in self.devices.tractors if t.id == tractor)

        def state(self, tractor):
            return self.policy.plan(tractor).state

        def measure(self):
            rows = {t: self.row(t) for t in self.ids}
            for tractor, row in rows.items():
                m = self.m[tractor]
                if row.get("blocked"):
                    m["blocked_samples"] += 1
                    reason = row.get("blocked_reason")
                    if reason and reason not in m["blocked_reasons"]:
                        m["blocked_reasons"].append(reason)
                if row.get("contact") and row["contact"] not in m["contact_with"]:
                    m["contact_with"].append(row["contact"])
                trailer = row.get("trailer") or {}
                yaw = trailer.get("yaw_deg") if trailer.get("attachment") == "attached" else None
                gap, who = trailer_model.clearance(trailer_model.footprint_circles(
                    row["pose"], row["heading_deg"], yaw), self.depot)
                if m["min_gap_m"] is None or gap < m["min_gap_m"]:
                    m["min_gap_m"], m["nearest"] = round(gap, 3), who
            for i, a in enumerate(self.ids):
                for b in self.ids[i + 1:]:
                    apart = math.hypot(rows[a]["pose"][0] - rows[b]["pose"][0],
                                       rows[a]["pose"][1] - rows[b]["pose"][1])
                    if self.closest_pair_m is None or apart < self.closest_pair_m[0]:
                        self.closest_pair_m = (round(apart, 2), a, b, self.seconds())

        def report(self, tractor):
            m = dict(self.m[tractor])
            m["contact_samples"] = (self.engine._state[tractor]["contacts"]          # noqa: SLF001
                                    - self.contacts0[tractor])
            return m

        # -- one farm minute ----------------------------------------------------------
        def snapshot(self):
            d = self.devices
            return FleetSnapshot(
                grid=GridState(int(d.clock_min), d.grid_draw_kw, d.grid_cap_kw, d.pv_kw,
                               "llano", d.price_eur_per_kwh),
                tractors=[TractorState(t.id, t.soc_pct, t.energy_kwh, t.available, t.charging,
                                       self.given.get(t.id), t.pos,
                                       energy_use={"exhausted": t.exhausted})
                          for t in d.tractors],
                chargers=[ChargerState(c.id, ChargerLevel.FULL, c.power_kw, c.docked)
                          for c in d.chargers],
                loads=[])

        def second(self):
            d = self.devices
            for t in d.tractors:
                t.request_over = False
            d.tick(60.0)
            for charger in d.chargers:
                if charger.docked != self.docked[charger.id]:
                    if charger.docked:
                        pad = self.bays[charger.id]["pad"]
                        row = self.row(charger.docked)
                        self.dockings.append({
                            "s": self.seconds(), "tractor": charger.docked, "charger": charger.id,
                            "metres": round(self.metres(charger.docked, pad), 2),
                            "speed_mps": round(row["speed_mps"], 3),
                            "heading_error_deg": round(abs((
                                row["heading_deg"] - self.bays[charger.id]["heading_deg"]
                                + 180.0) % 360.0 - 180.0), 1)})
                    self.docked[charger.id] = charger.docked
            seen = []
            for t in d.tractors:
                row = self.row(t.id)
                seen.append(charging.seen_from(
                    t.id, t.soc_pct, position=t.pos, report=row, task=self.given.get(t.id),
                    exhausted=t.exhausted))
            decision = self.policy.decide(d.clock_min, seen, {c.id: c.docked for c in d.chargers})
            for tractor in decision.interrupt:
                self.given.pop(tractor, None)
            for command in decision.commands:
                t = self.device(command.target_id)
                if command.type == CommandType.REQUEST_CHARGE:
                    pad = self.bays[command.value]["pad"] if command.value in self.bays else None
                    self.requests.append({
                        "s": self.seconds(), "tractor": t.id, "charger": command.value,
                        "metres": None if pad is None else round(self.metres(t.id, pad), 2),
                        "moving": bool(self.row(t.id).get("moving"))})
                    t.charge_target, t.charge_request = command.value, True
                elif command.type == CommandType.RELEASE_CHARGE:
                    self.releases.append({"s": self.seconds(), "tractor": t.id})
                    t.charge_request = False
            for tractor in self.ids:
                history = self.states[tractor]
                if not history or history[-1][1] != self.state(tractor):
                    history.append((self.seconds(), self.state(tractor)))
            tasks = {}
            for tractor, task_id in self.given.items():
                task = self.tasks[task_id]
                tasks[task_id] = {
                    "name": task.get("name"), "state": "assigned", "assigned_tractor": tractor,
                    "location": [float(task["location"]["x"]), float(task["location"]["y"])],
                    "work_radius_m": 6.0, "priority": task.get("priority"), "progress_pct": 0.0,
                    "work_seconds": 30.0, "emphasis": True, "implement": task.get("implement")}
            derived = contract.goals_from_snapshot(
                self.scene, codec.snapshot_to_dict(self.snapshot()),
                {"tasks": tasks, "assignments": dict(self.given), "work_radius_m": 6.0,
                 "charging": self.policy.goals()})
            self.engine.apply_command(contract.command_message(self.scene, derived, False))

        def run(self, seconds, until=None):
            """Up to ``seconds``; True when ``until`` came true."""
            for _ in range(int(seconds * HZ)):
                self.steps += 1
                self.engine.step(1.0 / HZ)
                if self.steps % 3 == 0:
                    self.measure()
                if self.steps % HZ == 0:
                    self.second()
                    if until is not None and until():
                        return True
            return False

        def stood_still(self, tractors, seconds):
            before = {t: list(self.row(t)["pose"]) for t in tractors}
            moved = {t: 0.0 for t in tractors}
            for _ in range(int(seconds * HZ)):
                self.steps += 1
                self.engine.step(1.0 / HZ)
                if self.steps % HZ == 0:
                    self.second()
                for t in tractors:
                    pose = self.row(t)["pose"]
                    moved[t] = max(moved[t], math.hypot(pose[0] - before[t][0],
                                                        pose[1] - before[t][1]))
            return {t: round(v, 3) for t, v in moved.items()}

    out = {"hz": HZ, "arrive_radius_m": None, "clear_radius_m": None}

    # 1. Three tractors, two chargers -----------------------------------------------------
    farm = Farm({"tractor_1": 14.0, "tractor_2": 18.0, "tractor_3": 12.0},
                {"top_up_below_pct": 0})
    out["arrive_radius_m"] = farm.policy.settings.arrive_radius_m
    out["clear_radius_m"] = farm.policy.settings.clear_radius_m
    home_2 = farm.policy.waiting["tractor_2"]
    start_2 = list(farm.row("tractor_2")["pose"])
    away = {"m": 0.0}

    def both_charge():
        away["m"] = max(away["m"], farm.metres("tractor_2", start_2))
        return (farm.docked["charger_1"] == "tractor_1" and farm.docked["charger_2"] == "tractor_3"
                and not farm.row("tractor_1")["moving"] and not farm.row("tractor_3")["moving"])
    story = {"both_docked": farm.run(150.0, both_charge), "docked_after_s": farm.seconds()}
    story["requests"] = list(farm.requests)
    story["dockings"] = list(farm.dockings)
    story["waiting"] = {
        "state": farm.state("tractor_2"), "states": list(farm.states["tractor_2"]),
        "queue": farm.policy.document()["queue"],
        "moved_m": round(away["m"], 3), "home_m": round(farm.metres("tractor_2", home_2), 3),
        "docked": "tractor_2" in farm.docked.values(),
        "goal": farm.policy.goals().get("tractor_2")}
    story["approach"] = {t: farm.report(t) for t in ("tractor_1", "tractor_3")}
    story["standing_while_charging_m"] = farm.stood_still(farm.ids, 8.0)

    # The hand-over.  SET BY THIS STORY: tractor 1's battery, to 85 %.
    farm.device("tractor_1").soc_pct = 85.0
    handed = {"release_s": None, "kept_for_2_s": None, "kept_when_1_was_m": None,
              "toward_cabinet_m": 0.0}
    pad_1, bay_1 = farm.bays["charger_1"]["pad"], farm.bays["charger_1"]
    ux, uy = (math.cos(math.radians(bay_1["heading_deg"])),
              math.sin(math.radians(bay_1["heading_deg"])))
    toward_before = ((farm.row("tractor_1")["pose"][0] - pad_1[0]) * ux
                     + (farm.row("tractor_1")["pose"][1] - pad_1[1]) * uy)
    releases_before, dockings_before = len(farm.releases), len(farm.dockings)
    home_1 = farm.policy.waiting["tractor_1"]

    def swapped():
        pose = farm.row("tractor_1")["pose"]
        handed["toward_cabinet_m"] = max(handed["toward_cabinet_m"], round(
            (pose[0] - pad_1[0]) * ux + (pose[1] - pad_1[1]) * uy - toward_before, 2))
        if handed["release_s"] is None and len(farm.releases) > releases_before:
            handed["release_s"] = farm.releases[-1]["s"]
        if handed["kept_for_2_s"] is None and farm.policy.plan("tractor_2").charger == "charger_1":
            handed["kept_for_2_s"] = farm.seconds()
            handed["kept_when_1_was_m"] = round(farm.metres("tractor_1", pad_1), 2)
        return (farm.docked["charger_1"] == "tractor_2" and farm.state("tractor_1") == "ready"
                and not farm.row("tractor_1")["moving"] and not farm.row("tractor_2")["moving"])
    handed["done"] = farm.run(240.0, swapped)
    handed["done_s"] = farm.seconds()
    handed["docking"] = farm.dockings[dockings_before:]
    handed["states"] = {t: farm.states[t] for t in ("tractor_1", "tractor_2")}
    handed["parked_m"] = round(farm.metres("tractor_1", home_1), 2)
    handed["hold_m"] = mb.CHARGER_HOLD_M
    handed["events"] = [(e["tractor"], e["event"], e["charger"])
                        for e in farm.policy.document()["events"]]
    handed["bay_exits"] = farm.engine._state["tractor_1"].get("bay_exits", 0)      # noqa: SLF001
    handed["standing_after_m"] = farm.stood_still(farm.ids, 10.0)
    story["hand_over"] = handed
    story["all"] = {t: farm.report(t) for t in farm.ids}
    story["closest_pair_m"] = farm.closest_pair_m
    story["footprint_radius_m"] = mb.VEHICLE["footprint_radius_m"]
    story["sim_s"] = farm.seconds()
    out["queue"] = story

    # 2. Off the charger for a trailer task --------------------------------------------------
    farm = Farm({"tractor_3": 12.0}, {"top_up_below_pct": 0})
    story = {"docked": farm.run(150.0, lambda: farm.docked["charger_2"] == "tractor_3"
                                and not farm.row("tractor_3")["moving"])}
    story["docking"] = list(farm.dockings)
    farm.stood_still(["tractor_3"], 3.0)
    # SET BY THIS STORY: the battery (60 %), and the task, as the scheduler gives one.
    farm.device("tractor_3").soc_pct = 60.0
    farm.run(2.0)
    farm.given["tractor_3"] = "task_003"
    pad_2, bay_2 = farm.bays["charger_2"]["pad"], farm.bays["charger_2"]
    ux, uy = (math.cos(math.radians(bay_2["heading_deg"])),
              math.sin(math.radians(bay_2["heading_deg"])))
    began = farm.seconds()
    leave = {"implement": farm.tasks["task_003"].get("implement"), "coupled_at_m": None,
             "toward_cabinet_m": 0.0, "left_s": None, "undocked_s": None}
    before = {"blocked": farm.m["tractor_3"]["blocked_samples"]}
    toward_before = ((farm.row("tractor_3")["pose"][0] - pad_2[0]) * ux
                     + (farm.row("tractor_3")["pose"][1] - pad_2[1]) * uy)

    def left():
        row = farm.row("tractor_3")
        d = farm.metres("tractor_3", pad_2)
        leave["toward_cabinet_m"] = max(leave["toward_cabinet_m"], round(
            (row["pose"][0] - pad_2[0]) * ux + (row["pose"][1] - pad_2[1]) * uy - toward_before, 2))
        if leave["undocked_s"] is None and farm.docked["charger_2"] is None:
            leave["undocked_s"] = round(farm.seconds() - began, 1)
        if leave["coupled_at_m"] is None and (row.get("trailer") or {}).get(
                "attachment") == "attached":
            leave["coupled_at_m"] = round(d, 2)
        return d >= LEFT_M
    leave["left"] = farm.run(150.0, left)
    leave["left_s"] = round(farm.seconds() - began, 1) if leave["left"] else None
    row = farm.row("tractor_3")
    leave.update(
        releases=farm.releases, states=farm.states["tractor_3"],
        events=[(e["tractor"], e["event"], e["reason"]) for e in farm.policy.document()["events"]
                if e["tractor"] == "tractor_3"],
        trailer=(row.get("trailer") or {}).get("attachment"),
        blocked=bool(row.get("blocked")), blocked_reason=row.get("blocked_reason"),
        blocked_samples=farm.m["tractor_3"]["blocked_samples"] - before["blocked"],
        route_ok=bool((farm.engine.routes().get("tractor_3") or {}).get("ok")),
        bay_approach_m=mb.BAY_APPROACH_M)
    story["leave"] = leave
    story["tractor"] = farm.report("tractor_3")
    story["sim_s"] = farm.seconds()
    out["for_work"] = story

    print(json.dumps(out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
