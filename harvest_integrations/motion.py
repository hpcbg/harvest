"""Low-rate motion summaries from the engines' own pose reports.

The engines report five times a second; the FIWARE mirror samples every couple
of seconds.  Speed can be sampled, distance cannot -- corners are cut between
two samples -- so distance is accumulated HERE, from every accepted report, and
the mirror carries the running total.  It is an odometer of what the tractor
actually did: the planned route is never used, a jump that no vehicle could
make (a new session, a model rebuilt) adds nothing and is counted, and neither
the jitter of a tractor that is standing still nor the rocking of one that is
blocked is a drive.

The same reports say what the time between them was spent on: driving, standing,
working on a task.  Together with the metres that is what a simulated battery has
to pay for (activity.py).

Standard library only.
"""
from __future__ import annotations

import math
import threading
import time
from typing import Any, Dict, Optional

from .activity import DRIVING, STILL

#: Faster than any engine drives (the vehicle's published maximum is 5 m/s;
#: tests and demonstrations may go faster).  Anything beyond is not driving.
MAX_PLAUSIBLE_MPS = 40.0
#: Displacement per report below this, while the engine says "not moving", is
#: contact jitter of a physics engine, not travel.  Positions come in whole
#: centimetres: this is the last digit of both of them, with room for rounding.
JITTER_M = 0.015
#: A blocked tractor pushes against what is in its way and rocks.  Only what
#: takes it further than this from where it got stuck is travel (the engines call
#: it blocked no longer after 0.25 m).
ROCKING_M = 0.5
#: A summary older than this is not current any more.
STALE_AFTER_S = 5.0
#: One report may overtake another.  This many in a row that are all older than
#: the newest one mean that the engine's clock was set back.
CLOCK_SET_BACK_AFTER = 3


class MotionTracker:
    """Per-tractor odometer and newest motion facts for one simulator session."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._session: Optional[str] = None
        self._engine: Optional[str] = None
        self._received = 0.0
        self._rows: Dict[str, Dict[str, Any]] = {}
        self._time: Dict[str, Dict[str, Any]] = {}      # what each one's time was spent on

    def update(self, payload: Dict[str, Any], session: Optional[str]) -> None:
        """Take one ACCEPTED report (see simstate.SimStateStore.check)."""
        now = time.time()
        report_ts = _float(payload.get("ts")) or now
        seq = payload.get("seq") if isinstance(payload.get("seq"), int) else None
        with self._lock:
            if session != self._session:
                self._session, self._rows, self._time = session, {}, {}
            self._engine = str(payload.get("kind") or "unknown")
            self._received = now
            for tid, row in (payload.get("tractors") or {}).items():
                if not isinstance(row, dict):
                    continue
                pose = row.get("pose")
                if not (isinstance(pose, (list, tuple)) and len(pose) >= 2):
                    continue
                x, y = _float(pose[0]), _float(pose[1])
                if x is None or y is None:
                    continue
                ts = _float(row.get("state_ts")) or report_ts
                self._advance(str(tid), row, x, y, ts, seq)

    def _advance(self, tid: str, row: Dict[str, Any], x: float, y: float, ts: float,
                 seq: Optional[int]) -> None:
        state = self._rows.get(tid)
        if state is None:
            state = self._rows[tid] = {
                "distance_m": 0.0, "moving_s": 0.0, "jumps_ignored": 0, "reports": 0,
                "x": x, "y": y, "ts": ts}
            self._time[tid] = {"unobserved_s": 0.0, "spent_s": {}, "overtaken": 0,
                               "counted_to": (x, y)}
        dt = ts - state["ts"]
        spent = self._time[tid]
        spent["overtaken"] = spent["overtaken"] + 1 if dt < 0.0 else 0
        if 0 < spent["overtaken"] < CLOCK_SET_BACK_AFTER:
            return              # it was overtaken: its stretch has been counted already
        step = math.hypot(x - spent["counted_to"][0], y - spent["counted_to"][1])
        moving = bool(row.get("moving"))
        rocking = bool(row.get("blocked")) and step <= ROCKING_M
        if dt > 0.0:
            before = state["distance_m"]
            if step > MAX_PLAUSIBLE_MPS * dt + 0.5:
                state["jumps_ignored"] += 1
            elif not rocking and (moving or step > JITTER_M):
                state["distance_m"] += step
            if moving and dt <= STALE_AFTER_S:
                state["moving_s"] += dt
            self._spend(spent, row, state["distance_m"] - before > JITTER_M, dt)
        if not rocking:
            spent["counted_to"] = (x, y)        # else: the place where it got stuck
        state.update(
            x=x, y=y, ts=ts, seq=seq, reports=state["reports"] + 1,
            moving=moving, heading_deg=_float(row.get("heading_deg")),
            speed_mps=_float(row.get("speed_mps")), activity=_text(row.get("activity")),
            physical_state=_text(row.get("physical_state")), task_id=_text(row.get("task_id")),
            at_task=bool(row.get("at_task")), docked=bool(row.get("docked")),
            blocked=bool(row.get("blocked")), blocked_reason=_text(row.get("blocked_reason")),
            distance_to_task_m=_float(row.get("distance_to_task_m")),
            contact_with=_text(row.get("contact_with")),
            contacts=row.get("contacts") if isinstance(row.get("contacts"), (list, int)) else None)

    @staticmethod
    def _spend(spent: Dict[str, Any], row: Dict[str, Any], drove: bool, dt: float) -> None:
        """The time since the last report, by what this one says.  Wheels that turn
        without getting anywhere are not driving.  A silence too long to say
        anything about is unobserved."""
        if dt > STALE_AFTER_S:
            spent["unobserved_s"] += dt
            return
        working = row.get("at_task") and not row.get("task_complete") and not row.get("blocked")
        key = (DRIVING if drove else STILL, (_text(row.get("task_id")) or "") if working else "")
        spent["spent_s"][key] = spent["spent_s"].get(key, 0.0) + dt

    def totals(self) -> Dict[str, Any]:
        """The unrounded sums of the current session, for activity.py: metres, and
        seconds by (driving or still, the task being worked on or "")."""
        with self._lock:
            return {"session": self._session, "tractors": {
                tid: {"distance_m": row["distance_m"],
                      "unobserved_s": self._time[tid]["unobserved_s"],
                      "spent_s": dict(self._time[tid]["spent_s"])}
                for tid, row in self._rows.items()}}

    def document(self, session: Optional[str] = None) -> Dict[str, Any]:
        """The newest summaries, or an empty document once they are stale or
        belong to a session that is no longer the current one."""
        now = time.time()
        with self._lock:
            age = now - self._received if self._received else None
            current = age is not None and age <= STALE_AFTER_S and (
                session is None or session == self._session)
            return {
                "engine": self._engine if current else None,
                "session": self._session if current else None,
                "age_s": round(age, 3) if age is not None else None,
                "tractors": {tid: {**row, "distance_m": round(row["distance_m"], 2),
                                   "moving_s": round(row["moving_s"], 2)}
                             for tid, row in self._rows.items()} if current else {},
            }


def _float(value: Any) -> Optional[float]:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value) if math.isfinite(value) else None


def _text(value: Any) -> Optional[str]:
    return str(value) if value not in (None, "") else None


__all__ = ["JITTER_M", "MAX_PLAUSIBLE_MPS", "MotionTracker", "ROCKING_M", "STALE_AFTER_S"]
