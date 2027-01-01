#!/usr/bin/env python3
"""Reproduce the "Tractor 3" stall, and show what causes it.

A case study of anomaly detection (docs/case-study-tractor3-stall.md): on
2026-12-31 a simulated tractor stopped during a farm day by itself -- no fault
was injected -- and kept that day from ending.  This program plays the same day
again in virtual time (tests/support/virtual_farm.py), with the real devices'
model, scheduler, engine, history and alert rules, and then the same day with
one condition removed at a time.  It needs no Docker, no network and no running
stack, takes about half a minute, and gives the same numbers every time.

THE ENGINE AS IT WAS.  What stopped the tractor was a property of every engine
of that day: a tractor that had no room to couple its trailer where it stood,
stood.  Since Phase 4B it pulls out alone and couples where the trailer fits
(harvest_integrations/farm/trailer.py, ``COUPLE_REACH_M``), so the cause is
gone.  The recorded day is therefore played on the engine as it was -- which is
one number, how far a tractor may pull out to couple: none -- and then once
more on the engine as it is, where the same days are finished.

    .venv/bin/python scripts/reproduce_tractor3_stall.py [--report FILE] [--case NAME ...]
"""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

import yaml                                                    # noqa: E402

from harvest_integrations.analytics.summary import summarise   # noqa: E402
from harvest_integrations.farm import build_layout, inventory, profiles   # noqa: E402
from harvest_integrations.farm import trailer as trailer_model            # noqa: E402
from tests.support.virtual_farm import HZ, VirtualFarm         # noqa: E402

TRACTOR, TASK, PROFILE = "tractor_3", "task_003", "pilot6_grid"
#: The engines of the recorded day: no pulling out to couple a trailer.
RECORDED_REACH_M = 0.0
#: The cases in which the tractor stood, which today's engine finishes.
STUCK = ("recorded", "shortest", "first_day", "one_day", "other_farm")
#: How long the engine reads the old devices while a new day is prepared.
#: Anything above the 4.3 s that the drive to the charger takes ends the same.
PREPARING_S = 8.0

#: name -> (what it shows, the conditions that differ from the recorded day)
CASES: Dict[str, Any] = {
    "recorded": ("The day as it was recorded, with the operator's two charges", {}),
    "shortest": ("Without a charge on the second day: it stands from the first minute", {
        "second_day": ()}),
    "first_day": ("Not the next day but the same one again: it stops when the work is due", {
        "second_day": (), "same_day": True}),
    "one_day": ("One day, no restart: it charged, and then was given the trailer task", {
        "first_day": ((500, TRACTOR), (535, TRACTOR, "release")), "one_day": True}),
    "other_farm": ("Another farm (agrivoltaics), one day: two tractors charge in the morning", {
        "first_day": ((500, "tractor_2"), (500, TRACTOR)), "one_day": True,
        "profile": "pilot6_agrivoltaics"}),
    "not_charged": ("Tractor 3 did not charge the day before", {
        "first_day": ((500, "tractor_2"),), "second_day": ()}),
    "devices_first": ("The devices were reset before the engine started", {
        "preparing_s": 0.0, "second_day": ()}),
    "no_trailer": ("The same task without its trailer", {
        "towed": False, "second_day": ()}),
}


def farm_config() -> Dict[str, Any]:
    """The packaged configuration, without this computer's own changes."""
    return yaml.safe_load((REPO / "config.yaml").read_text(encoding="utf-8"))


def play(case: str, *, mirror_s: float = 2.0, mirror_phase: int = 0, stalled_s: Optional[int] = None,
         stop_after_alert: bool = False, engine: str = "recorded") -> Dict[str, Any]:
    """One case from the first day's start to the end of the second day.

    ``engine``: ``recorded`` plays it on the engine as it was that day (no
    pulling out to couple), ``today`` on the engine as it is."""
    reach = trailer_model.COUPLE_REACH_M
    if engine == "recorded":
        trailer_model.COUPLE_REACH_M = RECORDED_REACH_M
    try:
        return {"engine": engine, **_play(case, mirror_s, mirror_phase, stalled_s,
                                          stop_after_alert)}
    finally:
        trailer_model.COUPLE_REACH_M = reach


def play_today(case: str) -> Dict[str, Any]:
    """The same case on the engine as it is now."""
    return play(case, engine="today")


def _play(case: str, mirror_s: float, mirror_phase: int, stalled_s: Optional[int],
          stop_after_alert: bool) -> Dict[str, Any]:
    shows, changed = CASES[case]
    how = {"first_day": ((500, "tractor_2"), (500, TRACTOR)),
           "second_day": ((500, TRACTOR), (900, "tractor_2")),
           "preparing_s": PREPARING_S, "same_day": False, "one_day": False, "towed": True,
           "profile": PROFILE, **changed}
    rules = {"tractor.stalled": {"stalled_s": stalled_s}} if stalled_s else None
    with tempfile.TemporaryDirectory(prefix="harvest-tractor3-") as folder:
        farm = VirtualFarm(folder, how["profile"], mirror_s=mirror_s, mirror_phase=mirror_phase,
                           rules=rules)
        try:
            if not how["towed"]:
                farm.service._implements = {}                  # no task names an implement
            blocked: List[Dict[str, Any]] = []
            if how["one_day"]:
                farm.probes.append(lambda f: _watch(f, blocked))
                run = farm.start_day()
                at_start, how["second_day"] = farm.motion.document()["tractors"][TRACTOR], ()
                _operator(farm, how["first_day"])
            else:
                first = farm.start_day()["run_id"]
                _operator(farm, how["first_day"])
                if how["same_day"]:
                    farm.until_farm_min(950)
                else:
                    farm.until(lambda: farm.recorder.current()["run_id"] != first)
                    farm.run(15)
                farm.probes.append(lambda f: _watch(f, blocked))
                run = farm.start_day(preparing_s=how["preparing_s"])
                at_start = farm.motion.document()["tractors"][TRACTOR]
            if stop_after_alert:
                farm.until(lambda: farm.alerts("tractor.stalled"), 200)
            else:
                _operator(farm, how["second_day"])
                farm.until(lambda: farm.recorder.current()["run_id"] != run["run_id"])
                farm.run(4)                                    # the mirror's last word on it
            return {"case": case, "shows": shows, "profile": how["profile"],
                    **_result(farm, run, at_start, blocked)}
        finally:
            farm.close()


def _operator(farm: VirtualFarm, plan: Any) -> None:
    for minute, tractor, *what in plan:
        farm.until_farm_min(minute)
        (farm.release_charge if what else farm.request_charge)(tractor)


def _watch(farm: VirtualFarm, blocked: List[Dict[str, Any]]) -> None:
    """The truth, from the engine itself: when does the tractor stand blocked?"""
    row = farm.engine.entities()[TRACTOR]
    standing = bool(row["blocked"] and row["task_id"])
    if standing and (not blocked or "until_s" in blocked[-1]):
        blocked.append({"since_s": farm.clock.unix, "farm_min": farm.farm_min(),
                        "reason": row["blocked_reason"], "task": row["task_id"],
                        "pose": row["pose"], "heading_deg": row["heading_deg"],
                        "distance_to_task_m": row["distance_to_target_m"]})
    elif not standing and blocked and "until_s" not in blocked[-1]:
        blocked[-1]["until_s"] = farm.clock.unix


def _result(farm: VirtualFarm, run: Dict[str, Any], at_start: Dict[str, Any],
            blocked: List[Dict[str, Any]]) -> Dict[str, Any]:
    closed = farm.recorder.last_closed() or {}
    if closed.get("run_id") != run["run_id"]:
        closed = {}
    alerts = []
    for alert in farm.alerts("tractor.stalled"):
        if alert["run_id"] != run["run_id"]:
            continue
        episode = next((b for b in reversed(blocked) if b["since_s"] * 1000 <= alert["detected_ms"]), None)
        alerts.append({
            "title": alert["title"], "detail": alert["detail"], "resolution": alert["resolution"],
            "first_farm_min": alert["first_farm"], "detected_farm_min": alert["detected_farm"],
            "seconds_to_detect": round((alert["detected_ms"] - alert["first_ms"]) / 1000.0, 2),
            "seconds_from_blocked": round(alert["detected_ms"] / 1000.0 - episode["since_s"], 2)
            if episode else None})
    origin, shapes = blocked[0]["since_s"] if blocked else 0.0, inventory.collision_shapes(farm.layout)
    for b in blocked:
        gap, against = trailer_model.clearance(trailer_model.footprint_circles(
            b["pose"], b["heading_deg"], b["heading_deg"]), shapes)
        b.update(clearance_m=round(gap, 2), against=against)
    episodes = [{**{k: v for k, v in b.items() if not k.endswith("_s")},
                 "at_s": round(b["since_s"] - origin, 2),
                 "lasted_s": round(b["until_s"] - b["since_s"], 2) if "until_s" in b else None}
                for b in blocked]
    events = farm.events(run["run_id"])
    done = [e[1] for e in events if e[0] == "task.completed"]
    out = {
        "farm_day": run["day"], "farm_start_min": run["farm_start_min"],
        "tractor_3_at_start": {k: at_start[k] for k in ("x", "y", "distance_m", "task_id")},
        "blocked_episodes": episodes, "alerts": alerts,
        "tasks_total": run["config"]["tasks_total"], "completed": sorted(done),
        "missed": sorted(e[1] for e in events if e[0] == "task.missed"),
        "events": [list(e) for e in events],
        "closed": {k: closed.get(k) for k in ("closed_reason", "outcome", "farm_min",
                                              "work_completed_min", "unfinished")} if closed else None,
        "next_run": {k: (farm.recorder.current() or {}).get(k) for k in ("reason", "day")},
        "next_run_continues_it": (farm.recorder.current() or {}).get("continues") == run["run_id"]}
    if closed:
        out["headline"] = summarise(
            farm.history.store.db, farm.history.store.run(run["run_id"]))["headline"]
    return out


def clearances() -> Dict[str, Any]:
    """Room to couple the trailer: at the tractor's own place, and at a charger."""
    cfg = profiles.apply(farm_config(), PROFILE)
    layout, places = build_layout(cfg), {}
    shapes = inventory.collision_shapes(layout)
    spots = {"its own place": next(t["home"] for t in layout["tractors"] if t["id"] == TRACTOR),
             **{c["id"]: c["pose"] for c in layout["chargers"]}}
    for name, at in spots.items():
        gaps = [trailer_model.clearance(trailer_model.footprint_circles(list(at), h, h), shapes)
                for h in range(0, 360, 5)]
        best, worst = max(gaps, key=lambda g: g[0]), min(gaps, key=lambda g: g[0])
        places[name] = {"at": [round(float(v), 2) for v in at[:2]], "headings_with_room": sum(
            g[0] >= 0 for g in gaps), "headings_tried": len(gaps),
            "best_clearance_m": round(best[0], 2), "worst_clearance_m": round(worst[0], 2),
            "worst_against": worst[1]}
    return places


def _delay(job: Any) -> Dict[str, Any]:
    mirror_s, phase, stalled_s = job
    found = play("shortest", mirror_s=mirror_s, mirror_phase=phase, stalled_s=stalled_s,
                 stop_after_alert=True)["alerts"][0]
    return {"mirror_s": mirror_s, "phase_s": round(phase / HZ, 2), "limit_s": stalled_s or 45,
            "seconds_from_blocked": found["seconds_from_blocked"]}


def delays(pool: Any) -> Dict[str, Any]:
    """Time to notice, for every phase between the engine and the mirror and for
    other limits: what part of it is the limit, and what part is sampling."""
    jobs = [(period, phase, None) for period in (1.0, 2.0) for phase in range(0, int(period * HZ), 6)]
    jobs += [(2.0, phase, limit) for limit in (15, 30, 60, 90) for phase in (0, 20, 40)]
    rows: Dict[Any, List[float]] = {}
    for row in pool.map(_delay, jobs):
        rows.setdefault((row["mirror_s"], row["limit_s"]), []).append(row["seconds_from_blocked"])
    return {"rows": [{"mirror_s": k[0], "limit_s": k[1], "n": len(v), "min_s": min(v),
                      "mean_s": round(sum(v) / len(v), 2), "max_s": max(v)}
                     for k, v in sorted(rows.items())]}


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--case", action="append", choices=list(CASES), help="only this case")
    parser.add_argument("--report", help="write everything found to this JSON file")
    parser.add_argument("--no-delays", action="store_true", help="skip the study of detection times")
    parser.add_argument("--jobs", type=int, default=6, help="processes at once")
    args = parser.parse_args(argv)
    names = args.case or list(CASES)
    report: Dict[str, Any] = {"schema": "harvest-case-tractor3/1", "clearances": clearances()}
    print("Room to couple the trailer:")
    for name, row in report["clearances"].items():
        print(f"  {name:14} {row['headings_with_room']:3} of {row['headings_tried']} headings; "
              f"worst {row['worst_clearance_m']:+.2f} m against {row['worst_against']}")
    with ProcessPoolExecutor(args.jobs) as pool:
        futures = {name: pool.submit(play, name) for name in names}
        report["cases"] = {}
        for name, future in futures.items():
            row = report["cases"][name] = future.result()
            print(f"\n{name}: {row['shows']}")
            print(f"  tasks completed {len(row['completed'])} of {row['tasks_total']}; day closed as "
                  f"{row['closed']['closed_reason']} ({row['closed']['outcome']}) at farm minute "
                  f"{row['closed']['farm_min']:.0f}")
            for episode in row["blocked_episodes"]:
                print(f"  blocked at farm minute {episode['farm_min'] or 0:.0f} ({episode['reason']}, "
                      f"{episode['clearance_m']:+.2f} m against {episode['against']}), "
                      + (f"for {episode['lasted_s']:.0f} s" if episode["lasted_s"] else "to the end"))
            for alert in row["alerts"]:
                print(f"  ALERT {alert['seconds_from_blocked']:.1f} s after it was blocked: "
                      f"{alert['detail']}")
            if not row["alerts"]:
                print("  no alert")
        if not args.case:
            print("\nThe same days on the engine as it is now (it pulls out alone to couple):")
            report["today"] = dict(zip(STUCK, pool.map(play_today, STUCK)))
            for name, row in report["today"].items():
                lasting = [e for e in row["blocked_episodes"]
                           if e["lasted_s"] is None or e["lasted_s"] >= 45]
                print(f"  {name:10} tasks completed {len(row['completed'])} of {row['tasks_total']}; "
                      f"day closed as {row['closed']['closed_reason']} "
                      f"({row['closed']['outcome']}); lasting stops {len(lasting)}; "
                      f"alerts {len(row['alerts'])}")
        if not args.no_delays:
            report["delays"] = delays(pool)
            print("\nTime from standing blocked to the alert:")
            for row in report["delays"]["rows"]:
                print(f"  reading every {row['mirror_s']:.0f} s, limit {row['limit_s']:3} s: "
                      f"{row['min_s']:.1f} to {row['max_s']:.1f} s, mean {row['mean_s']:.1f} (n={row['n']})")
    if args.report:
        Path(args.report).write_text(json.dumps(report, indent=1, default=str) + "\n", encoding="utf-8")
        print(f"\nWritten to {args.report}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
