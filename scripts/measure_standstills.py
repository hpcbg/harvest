#!/usr/bin/env python3
"""How long does a tractor stand still on a normal day?

The alert rule "Tractor makes no progress" waits 45 s before it speaks.  That is
right only if tractors that are fine never stand that long, and stuck ones do.
This program plays whole farm days in virtual time (tests/support/virtual_farm.py),
on every farm profile, and lists each time a tractor stood for 5 s or longer
while it was assigned to travel, as the rule itself counts it.

    .venv/bin/python scripts/measure_standstills.py [--engine mujoco] [--report FILE]

No Docker, no network, no running stack.  About half a minute for the Lightweight
engine, two minutes for MuJoCo.
"""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from unittest import mock

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from harvest_integrations.analytics.rules import TractorStalled    # noqa: E402
from tests.support.virtual_farm import VirtualFarm                 # noqa: E402

PROFILES = ("pilot6_grid", "pilot6_offgrid_solar", "pilot6_agrivoltaics", "default")
#: What a person does on that day: (farm minute, tractor sent to charge).
PLANS: Dict[str, Tuple[Tuple[int, str], ...]] = {
    "nobody charges": (),
    "tractors 2 and 3 charge at 08:20": ((500, "tractor_2"), (500, "tractor_3")),
    "tractor 1 charges at 11:40": ((700, "tractor_1"),)}
FROM_S = 5


def find_mujoco() -> None:
    """MuJoCo has a Python environment of its own; its packages are only added
    at the end of the search path, everything else stays as it is."""
    try:
        import mujoco                                          # noqa: F401, PLC0415
    except ImportError:
        found = sorted((REPO / ".venv-mujoco/lib").glob("python3.*/site-packages"))
        if not found or found[-1].parent.name != f"python3.{sys.version_info[1]}":
            sys.exit("MuJoCo is not installed: python3 -m harvest_integrations.control mujoco-setup")
        sys.path.append(str(found[-1]))


def day(job: Tuple[str, str, str]) -> Dict[str, Any]:
    engine, profile, plan = job
    if engine == "mujoco":
        find_mujoco()
    stood: Dict[Any, Dict[str, Any]] = {}
    judge = TractorStalled.judge

    def listen(self, view, limit, status):
        for finding in judge(self, view, limit, status):
            if finding.active:
                stood[(finding.asset_id, finding.since[0])] = {
                    "tractor": finding.asset_id, "farm_min": finding.since[1],
                    "seconds": round(finding.score, 1), "detail": finding.detail}
            yield finding

    with tempfile.TemporaryDirectory(prefix="harvest-standstill-") as folder, \
            mock.patch.object(TractorStalled, "judge", listen):
        farm = VirtualFarm(folder, profile, engine=engine,
                           rules={"tractor.stalled": {"stalled_s": FROM_S}})
        try:
            run = farm.start_day()["run_id"]
            for minute, tractor in PLANS[plan]:
                farm.until_farm_min(minute)
                farm.request_charge(tractor)
            farm.until(lambda: (farm.recorder.last_closed() or {}).get("run_id") == run)
            if farm.alarms.failures:
                raise RuntimeError(f"an alert rule failed: {farm.alarms.failures}")
            kinds = [event[0] for event in farm.events(run)]
            return {"engine": engine, "profile": profile, "plan": plan,
                    "closed": farm.recorder.last_closed()["closed_reason"],
                    "completed": kinds.count("task.completed"),
                    "standstills": sorted(stood.values(), key=lambda s: -s["seconds"])}
        finally:
            farm.close()


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--engine", choices=("lightweight", "mujoco"), default="lightweight")
    parser.add_argument("--profile", action="append", choices=PROFILES, help="only this farm")
    parser.add_argument("--report", help="write every standstill to this JSON file")
    parser.add_argument("--jobs", type=int, default=8, help="processes at once")
    args = parser.parse_args(argv)
    jobs = [(args.engine, profile, plan) for profile in args.profile or PROFILES for plan in PLANS]
    with ProcessPoolExecutor(args.jobs) as pool:
        days = []
        for found in pool.map(day, jobs):
            days.append(found)
            print(f"{found['profile']:21} {found['plan']:33} {found['completed']:2} tasks done, "
                  f"{found['closed']:15} longest standstill "
                  + (f"{found['standstills'][0]['seconds']:.0f} s: {found['standstills'][0]['detail']}"
                     if found["standstills"] else f"below {FROM_S} s"))
    if args.report:
        Path(args.report).write_text(json.dumps({
            "schema": "harvest-standstills/1", "engine": args.engine, "from_s": FROM_S,
            "days": days}, indent=1) + "\n", encoding="utf-8")
        print(f"Written to {args.report}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
