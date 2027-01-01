#!/usr/bin/env python3
"""Measure the charging policy on whole farm days, and the charging bays in MuJoCo.

Evidence for docs/live-farm-simulation.md ("Return to charge" and "Charging
bays in MuJoCo").  Three farm days are played in virtual time on the Lightweight
engine (tests/support/virtual_farm.py: the simulated devices with their battery
model, HARVEST's scheduler and task service, the recorder) -- and, where an
interpreter with MuJoCo is at hand, the approach, the charge and the departure
at the bays with real physics (tests/support/mujoco_*_checks.py).  No Docker, no
network, no running stack; about a quarter of a minute.

    .venv/bin/python scripts/measure_charging.py [--report FILE] [--no-mujoco]

The numbers are those the tests assert (tests/test_charging_days.py,
tests/test_sim_engines.py): this program only writes them down.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

import yaml                                                    # noqa: E402

from harvest_integrations import charging                      # noqa: E402
from harvest_integrations.farm import profiles                 # noqa: E402
from tests.support.charging_watch import Watch                 # noqa: E402
from tests.support.virtual_farm import VirtualFarm             # noqa: E402

#: The farm of every measurement here (the launcher's default profile).
PROFILE = "pilot6_grid"
#: name -> what it shows, the policy's settings, the batteries at the start,
#: the tasks of the day (None: all), tractors a person set to manual, the end.
DAYS: Dict[str, Dict[str, Any]] = {
    "pilot_day": {
        "shows": "The pilot farm and the policy as they are shipped (80, 55 and 30 %)",
        "policy": {}, "levels": {}, "tasks": None, "manual": (), "until_min": 23 * 60 + 50.0},
    "back_in_the_middle_of_a_task": {
        "shows": "One tractor with 13.5 % and twelve minutes of mowing at 10 kW: out, back "
                 "before the reserve, a charge, and the rest of the task",
        "policy": {"top_up_below_pct": 0, "no_new_work_below_pct": 0, "resume_at_pct": 20},
        "levels": {"tractor_1": 13.5, "tractor_2": 9.0, "tractor_3": 9.0},
        "tasks": ("task_001",), "manual": ("tractor_2", "tractor_3"), "until_min": 14 * 60.0},
    "three_tractors_two_chargers": {
        "shows": "All three have to charge at the start of the day (14, 18 and 12 %)",
        "policy": {"top_up_below_pct": 0, "resume_at_pct": 30, "yield_at_pct": 30},
        "levels": {"tractor_1": 14.0, "tractor_2": 18.0, "tractor_3": 12.0},
        "tasks": None, "manual": (), "until_min": 23 * 60 + 50.0},
}

#: What the same MuJoCo scenario measured on d94fb3a, before the bays were
#: approached through a gate and left backwards (the comments of
#: tests/test_sim_engines.py, MujocoChargerTests).
MUJOCO_BEFORE = {
    "approach_after_trailer_task": {"contact_samples": 1, "contact_with": "charger_1/cabinet",
                                    "min_gap_m": -0.11, "strayed_m": 1.44,
                                    "turned_in_zone_deg": 573, "settle_after_arriving_s": 33.5},
    "departure_with_trailer": {"left": False, "blocked_reason": "trailer_no_room_to_couple",
                               "blocked_samples": 1343},
    "first_turn_of_a_day": {"blocked_samples": 25},
}


def hhmm(minute: Optional[float]) -> Optional[str]:
    if minute is None:
        return None
    minute = int(round(minute)) % 1440
    return f"{minute // 60:02d}:{minute % 60:02d}"


def play(name: str) -> Dict[str, Any]:
    """One farm day, and what the probe measured of it."""
    case = DAYS[name]

    def adjust(cfg):
        for entry in cfg["tractors"]["fleet"]:
            if entry["id"] in case["levels"]:
                entry["initial_soc_percent"] = case["levels"][entry["id"]]
        if case["tasks"] is not None:
            cfg["tasks"] = [t for t in cfg["tasks"] if t["id"] in case["tasks"]]

    with tempfile.TemporaryDirectory() as folder:
        farm = VirtualFarm(folder, consumption=True, charging=dict(case["policy"]), adjust=adjust)
        try:
            for tractor in case["manual"]:
                farm.service.charging_command({"tractor": tractor, "action": "manual"})
            farm.start_day()
            watch = Watch(farm)
            farm.until_farm_min(case["until_min"])
            tasks = {row["id"]: row for row in farm.service.document()["tasks"]}
            settings = farm.service.charging.settings
            return {
                "shows": case["shows"],
                "settings": {k: v for k, v in settings.public().items() if k != "problems"},
                "batteries_at_start_pct": {
                    t["id"]: t["initial_soc_percent"] for t in farm.cfg["tractors"]["fleet"]},
                "set_to_manual": list(case["manual"]),
                "until": hhmm(case["until_min"]),
                "requests": [{"at": hhmm(r["min"]), "tractor": r["tractor"],
                              "charger": r["charger"], "battery_pct": round(r["soc"], 2),
                              "metres_from_pad": round(r["metres"], 2), "moving": r["moving"]}
                             for r in watch.requests],
                "taken_on_by_the_devices": [
                    {"at": hhmm(d["min"]), "tractor": d["tractor"], "charger": d["charger"],
                     "battery_pct": round(d["soc"], 2), "metres_from_pad": round(d["metres"], 2)}
                    for d in watch.dockings],
                "releases": [{"at": hhmm(r["min"]), "tractor": r["tractor"],
                              "battery_pct": round(r["soc"], 2)} for r in watch.releases],
                "two_on_one_pad": len(watch.crowded),
                "charged_while_queued": len(watch.docked_in_queue),
                "lowest_battery_pct": {k: round(v, 2) for k, v in sorted(watch.lowest.items())},
                "ran_empty": sorted(watch.exhausted),
                "battery_at_end_pct": {t.id: round(t.soc_pct, 2) for t in farm.devices.tractors},
                "policy_states": {tractor: [[hhmm(minute), state] for minute, state in rows]
                                  for tractor, rows in sorted(watch.states.items())},
                "tasks": {task_id: {"state": row["state"], "by": row["assigned_tractor"],
                                    "interruptions": row["interruptions"],
                                    "history": [[hhmm(minute), state, tractor, progress]
                                                for minute, state, tractor, progress
                                                in watch.tasks.get(task_id, [])]}
                          for task_id, row in sorted(tasks.items())},
                "events": [{"at": hhmm(e["clock_min"]), "tractor": e["tractor"],
                            "event": e["event"], "charger": e["charger"], "reason": e["reason"]}
                           for e in farm.service.charging.document()["events"]],
            }
        finally:
            farm.close()


def mujoco_python() -> Optional[str]:
    """An interpreter that has MuJoCo: the one named, else the project's own."""
    named = os.environ.get("HARVEST_MUJOCO_PYTHON")
    for candidate in (named, str(REPO / ".venv-mujoco" / "bin" / "python")):
        if candidate and Path(candidate).exists():
            return candidate
    return None


def mujoco(python: str) -> Dict[str, Any]:
    cfg = profiles.apply(
        yaml.safe_load((REPO / "config.yaml").read_text(encoding="utf-8")), PROFILE)
    out: Dict[str, Any] = {"profile": PROFILE, "before_phase_4b": MUJOCO_BEFORE}
    for name, module in (("bays", "tests.support.mujoco_charger_checks"),
                         ("policy", "tests.support.mujoco_policy_checks")):
        run = subprocess.run([python, "-m", module], input=json.dumps(cfg, default=str),
                             capture_output=True, text=True, cwd=REPO, timeout=900,
                             env={**os.environ, "MUJOCO_GL": "disable", "DISPLAY": "",
                                  "PYTHONDONTWRITEBYTECODE": "1"})
        if run.returncode != 0:
            out[name] = {"error": run.stderr[-2000:]}
        else:
            out[name] = json.loads(run.stdout.strip().splitlines()[-1])
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--report", help="write everything that was measured to this JSON file")
    parser.add_argument("--no-mujoco", action="store_true", help="the Lightweight days only")
    args = parser.parse_args()

    report: Dict[str, Any] = {
        "schema": "harvest-charging-evidence/1",
        "measured_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "how": ".venv/bin/python scripts/measure_charging.py --report <this file>",
        "policy": {"schema": charging.SCHEMA, "reaction_min": charging.REACTION_MIN},
        "profile": PROFILE,
        "engine_of_the_days": "lightweight, in virtual time (tests/support/virtual_farm.py)",
        "days": {},
    }
    for name in DAYS:
        day = report["days"][name] = play(name)
        done = sum(1 for t in day["tasks"].values() if t["state"] == "completed")
        lowest = ", ".join(f"{tractor} {level:.2f} %" + (" (manual)" if tractor in
                           day["set_to_manual"] else "")
                           for tractor, level in day["lowest_battery_pct"].items())
        print(f"{name} (until {day['until']}): {done} of {len(day['tasks'])} tasks completed, "
              f"{len(day['requests'])} charges asked for, ran empty: "
              f"{', '.join(day['ran_empty']) or 'nobody'}; lowest batteries: {lowest}")
        for request in day["requests"]:
            print(f"    {request['at']} {request['tractor']} -> {request['charger']} at "
                  f"{request['battery_pct']:.2f} %, {request['metres_from_pad']:.2f} m from the pad")

    python = None if args.no_mujoco else mujoco_python()
    if python is None:
        report["mujoco"] = {"skipped": "no interpreter with MuJoCo (HARVEST_MUJOCO_PYTHON)"}
        print("MuJoCo: skipped, no interpreter with MuJoCo")
    else:
        report["mujoco"] = measured = mujoco(python)
        for name in ("bays", "policy"):
            print(f"MuJoCo {name}: " + ("FAILED" if "error" in measured[name] else "measured"))
    if args.report:
        Path(args.report).write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
        print(f"report written to {args.report}")
    failed = any("error" in report["mujoco"].get(name, {}) for name in ("bays", "policy"))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
