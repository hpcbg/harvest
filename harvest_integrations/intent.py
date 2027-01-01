"""What a tractor is meant to be doing, and why it stands still when it does.

An engine reports what a tractor's body does: where it is, how fast it goes,
whether it has reached its work.  Whether standing still is ON PURPOSE an engine
cannot know -- that follows from what HARVEST decided: the scheduler's
assignment and the charging policy's plan.  It is worked out here, in one place
for every engine, and travels with the motion summary (``TractorMotion``:
``intent``, ``waitReason``, ``waitUntilMin``), so that the history can tell a
tractor that waits from one that is stuck.

==========  ================================================================
intent      meaning
==========  ================================================================
idle        nothing to do
travel      has somewhere to go: its task, a charger, a waiting place
work        at its task's work area
charge      at a charger: charging, or connected and about to be served
wait        stands still on purpose; ``wait_reason`` says why
stopped     cannot go on by itself; ``wait_reason`` says why
==========  ================================================================

==============  ============================================================
wait_reason     meaning
==============  ============================================================
none            it does not wait
charger_queue   needs a charge, no charger can be had: at its waiting place
charging        on a charger
charger_power   at the charger kept for it; asked for charge, none delivered yet
battery_empty   the battery is exhausted
==============  ============================================================

``wait_left_min`` is given ONLY where HARVEST itself has set an end to the wait
(the charging policy asks again after its patience has run out).  No end is
ever estimated: a tractor in the queue waits until a charger is free, and
nobody knows when that is.

A tractor that is meant to travel and does not is exactly what the history's
rule ``tractor.stalled`` looks for; every other intent is no stall.

Standard library only; no clock, no state.
"""
from __future__ import annotations

import math
from typing import Any, Dict, Mapping, Optional

IDLE, TRAVEL, WORK, CHARGE, WAIT, STOPPED = "idle", "travel", "work", "charge", "wait", "stopped"
INTENTS = (IDLE, TRAVEL, WORK, CHARGE, WAIT, STOPPED)

NO_WAIT = "none"
CHARGER_QUEUE, CHARGING, CHARGER_POWER, BATTERY_EMPTY = (
    "charger_queue", "charging", "charger_power", "battery_empty")
WAIT_REASONS = (NO_WAIT, CHARGER_QUEUE, CHARGING, CHARGER_POWER, BATTERY_EMPTY)

#: Closer than this to where it was sent, a tractor has arrived (the engines'
#: own arrival radii are between 1.5 m and 3 m).
ARRIVED_M = 3.0

# The charging policy's words (charging.py), spelled out here so that this
# module needs nothing but the standard library.
_RETURNING, _QUEUED, _CHARGING, _LEAVING, _STRANDED = (
    "returning", "queued", "charging", "leaving", "stranded")


def derive(*, report: Optional[Mapping[str, Any]] = None, task: Optional[str] = None,
           working: bool = False, plan: Optional[Mapping[str, Any]] = None,
           charging: bool = False, exhausted: bool = False,
           arrived_m: float = ARRIVED_M) -> Dict[str, Any]:
    """One tractor's intent.

    ``report``    the engine's newest row for it, or None without an engine
    ``task``      the task the scheduler has assigned to it, if any
    ``working``   the scheduler's own phase says the work has begun (used only
                  where no engine reports)
    ``plan``      the charging policy's plan: ``state``, the place it sent the
                  tractor to (``target``) and, where the policy has set an end
                  to a wait, ``left_min``; None while it is off
    ``charging``  the devices have it charging
    ``exhausted`` its battery is empty
    """
    row = report or {}
    state = str((plan or {}).get("state") or "")
    if exhausted or state == _STRANDED:
        return _of(STOPPED, BATTERY_EMPTY)
    if charging or state == _CHARGING or bool(row.get("charging")):
        return _of(CHARGE, CHARGING)
    # A task the scheduler has assigned comes before the policy's own errands
    # (simulators/isaac/contract.py: the goal builder decides the same way).
    if task:
        at_work = bool(row.get("at_task")) if report else bool(working)
        return _of(WORK if at_work else TRAVEL)
    if state == _QUEUED:
        there = not row.get("moving") and _within(row, plan or {}, arrived_m)
        return _of(WAIT, CHARGER_QUEUE) if there else _of(TRAVEL)
    if state == _RETURNING:
        # At its charger when the engine says so, or when the policy has asked
        # for the charge (it asks only for a tractor that stands there).
        if bool(row.get("docked")) or (plan or {}).get("asked"):
            return _of(CHARGE, CHARGER_POWER, _number((plan or {}).get("left_min")))
        return _of(TRAVEL)
    if state == _LEAVING:
        return _of(TRAVEL)
    if row.get("task_id"):
        # The engine still drives an errand HARVEST has just taken back.
        return _of(WORK if row.get("at_task") else TRAVEL)
    return _of(IDLE)


def _of(intent: str, reason: str = NO_WAIT, left_min: Optional[float] = None) -> Dict[str, Any]:
    out: Dict[str, Any] = {"intent": intent, "wait_reason": reason}
    if left_min is not None and left_min >= 0.0:
        out["wait_left_min"] = round(left_min, 2)
    return out


def _within(row: Mapping[str, Any], plan: Mapping[str, Any], arrived_m: float) -> bool:
    """Whether the tractor is where it was sent.  By the plan's own place where
    the plan names one: an engine that has not taken a new goal yet still
    reports the distance to its old one, and for that moment a tractor at its
    waiting place would be taken for one at its charger."""
    target, pose = plan.get("target"), row.get("pose")
    if _pair(target) and _pair(pose):
        return math.hypot(float(pose[0]) - float(target[0]),
                          float(pose[1]) - float(target[1])) <= arrived_m
    left = _number(row.get("distance_to_task_m"))
    return left is None or left <= arrived_m


def _pair(value: Any) -> bool:
    return isinstance(value, (list, tuple)) and len(value) >= 2 and all(
        _number(v) is not None for v in value[:2])


def _number(value: Any) -> Optional[float]:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value) if math.isfinite(value) else None


__all__ = ["ARRIVED_M", "BATTERY_EMPTY", "CHARGE", "CHARGER_POWER", "CHARGER_QUEUE", "CHARGING",
           "IDLE", "INTENTS", "NO_WAIT", "STOPPED", "TRAVEL", "WAIT", "WAIT_REASONS", "WORK",
           "derive"]
