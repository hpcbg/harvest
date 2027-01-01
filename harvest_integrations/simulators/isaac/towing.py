"""When to couple the bin trailer in Isaac Sim, and where to steer with it.

Pure Python (no Kit): the decisions, tested without a GPU.  The trailer itself
is a PhysX body on a joint (``trailer_unit.py``); this module never computes
its pose.  It decides, per tractor and per loop iteration:

* ``aligning``  the goal carries a towed implement and the trailer is not
  coupled yet: the tractor, still alone, may turn on the spot to face its
  route.  Once it faces it, is at rest and has room behind, couple.  With no
  room behind where it stands (on a charger's pad the cabinet and the shed are
  there) it pulls out along its ordinary route, still alone, and couples where
  the trailer fits.  Standing on the pad for ever instead was the stuck
  departure with a trailer task.
* ``attached``  follow a path a tractor WITH a trailer can drive (the shared
  planner, ``farm/trailer.py``): bounded curvature, swept clearance checked,
  never a turn on the spot.  The steering point is a look-ahead on that path.
* ``blocked``   no such path, or the hitch reached its limit: stop and say why.
  A blocked tractor is not at its task and completes nothing.

The planner works in the modelled vehicle's metres.  Isaac's proxy vehicle is
slightly smaller (see ``onboard.vehicle_scale``), so clearances are
conservative here.
"""
from __future__ import annotations

import math
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from harvest_integrations.farm import trailer as trailer_model
from harvest_integrations.farm.vehicle import IMPLEMENTS, TRAILER

ALIGN_DEG = 6.0
LOOKAHEAD_M = 3.0
TOW_SPEED_MPS = float(TRAILER["tow_speed_mps"])
BEND_SPEED_MPS = 0.9
OFF_PATH_M = 3.0                   # further than this from the checked path: stop
MIN_RADIUS_M = float(TRAILER["min_turn_radius_m"])


def towed(implement: Optional[str]) -> bool:
    return (IMPLEMENTS.get(implement or "") or {}).get("mount") == "towed"


class TowState:
    def __init__(self) -> None:
        self.mode = "none"                 # none | aligning | attached
        self.goal: Optional[Tuple[float, float]] = None
        self.path: List[List[float]] = []
        self.index = 0
        self.blocked_reason: Optional[str] = None
        self.plan: Optional[Dict[str, Any]] = None
        self.stalled = 0                   # updates spent pushing without moving
        self.clearing = False              # pulling out, alone, to find room to couple
        self.cleared_from: Optional[Tuple[float, float]] = None   # where that began


def decide(state: TowState, *, implement: Optional[str], target: Optional[Sequence[float]],
           pose: Sequence[float], heading_deg: float, speed_mps: float,
           hitch_angle_deg: Optional[float], arrive_radius_m: float,
           plan: Callable[[Sequence[float], Sequence[float], float], Dict[str, Any]],
           shapes: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """One decision.  Returns ``{"action", "target", "arrival", "towing",
    "max_speed", "couple", "uncouple"}`` where ``action`` is ``drive`` (use the
    ordinary route guide), ``steer`` (drive at ``target``) or ``hold``."""
    out = {"action": "drive", "target": None, "arrival": arrive_radius_m, "towing": False,
           "max_speed": None, "couple": False, "uncouple": False}
    if not towed(implement) or target is None:
        if state.mode == "attached":
            out["uncouple"] = True
        state.__init__()
        return out
    goal = (float(target[0]), float(target[1]))
    if state.goal != goal and state.mode != "attached":
        state.__init__()
    if state.goal != goal:
        state.goal, state.path, state.index, state.blocked_reason = goal, [], 0, None
    distance = math.hypot(goal[0] - pose[0], goal[1] - pose[1])
    if state.mode != "attached":
        state.mode = "aligning"
        if distance <= arrive_radius_m:
            out.update(action="hold")
            return out
        route = plan(pose, goal, 0.0)
        points = route.get("points") or []
        if not route.get("ok") or len(points) < 2:
            state.blocked_reason = "trailer_no_clearance"
            out.update(action="hold")
            return out
        behind = trailer_model.footprint_circles(pose, heading_deg, heading_deg)
        room = trailer_model.clearance(behind, shapes)[0] if shapes else math.inf
        if state.clearing:
            if room >= trailer_model.COUPLE_GAP_M:
                state.clearing = False             # here: come to rest, face the route, couple
            elif math.hypot(pose[0] - state.cleared_from[0], pose[1] - state.cleared_from[1]) \
                    >= trailer_model.COUPLE_REACH_M:
                state.blocked_reason = "trailer_no_room_to_couple"
                out.update(action="hold")
                return out
            else:
                return out                         # the ordinary route, alone
        first = math.degrees(math.atan2(points[1][1] - points[0][1], points[1][0] - points[0][0]))
        error = (first - heading_deg + 180.0) % 360.0 - 180.0
        if abs(error) > ALIGN_DEG or speed_mps > 0.15:
            # alone: turn on the spot towards the first leg (a point far along it)
            out.update(action="steer", arrival=0.0, max_speed=0.0 if abs(error) > ALIGN_DEG else None,
                       target=(pose[0] + 30.0 * math.cos(math.radians(first)),
                               pose[1] + 30.0 * math.sin(math.radians(first))),
                       pivot_only=True)
            return out
        if room < 0.0:
            if trailer_model.COUPLE_REACH_M <= 0.0:
                state.blocked_reason = "trailer_no_room_to_couple"    # pulling out is off
                out.update(action="hold")
                return out
            if state.cleared_from is None:
                state.cleared_from = (float(pose[0]), float(pose[1]))
            state.clearing, state.blocked_reason = True, None
            return out                             # pull out along the ordinary route
        if not _plan_tow(state, pose, heading_deg, goal, arrive_radius_m, plan, shapes):
            out.update(action="hold")
            return out
        state.mode = "attached"
        out["couple"] = True
    elif not state.path and not state.blocked_reason and distance > arrive_radius_m:
        # Already coupled and sent somewhere new (the next trailer task): plan
        # from where the pair stands.  No uncoupling, no turning on the spot.
        _plan_tow(state, pose, heading_deg, goal, arrive_radius_m, plan, shapes)
    # ---- attached: follow the tow path, no pivots ---------------------------
    out["towing"] = True
    if hitch_angle_deg is not None and abs(hitch_angle_deg) >= float(TRAILER["max_hitch_angle_deg"]) - 1.0:
        state.blocked_reason = "trailer_jackknife"
    if state.blocked_reason or distance <= arrive_radius_m or not state.path:
        out.update(action="hold")
        return out
    pts = state.path
    best, best_d = state.index, float("inf")
    for k in range(state.index, min(len(pts), state.index + 40)):
        d = math.hypot(pts[k][0] - pose[0], pts[k][1] - pose[1])
        if d < best_d:
            best, best_d = k, d
    state.index = best
    if best_d > OFF_PATH_M:
        # Not where the clearance was checked any more: stop, do not wander.
        state.blocked_reason = "trailer_off_path"
        out.update(action="hold")
        return out
    ahead, travelled = best, 0.0
    while ahead < len(pts) - 1 and travelled < LOOKAHEAD_M:
        travelled += math.hypot(pts[ahead + 1][0] - pts[ahead][0], pts[ahead + 1][1] - pts[ahead][1])
        ahead += 1
    here = math.atan2(pts[min(best + 1, len(pts) - 1)][1] - pts[best][1],
                      pts[min(best + 1, len(pts) - 1)][0] - pts[best][0]) if best < len(pts) - 1 else 0.0
    there = math.atan2(pts[ahead][1] - pts[max(ahead - 1, 0)][1], pts[ahead][0] - pts[max(ahead - 1, 0)][0])
    bend = abs((math.degrees(there - here) + 180.0) % 360.0 - 180.0)
    last = ahead >= len(pts) - 1
    # At the end of the checked path the goal itself is the target, with the
    # caller's own arrival radius -- "arrived" means what it means without a trailer.
    out.update(action="steer", target=goal if last else (pts[ahead][0], pts[ahead][1]),
               arrival=arrive_radius_m if last else 0.0,
               max_speed=BEND_SPEED_MPS if bend > 8.0 else TOW_SPEED_MPS)
    return out


def _plan_tow(state: TowState, pose: Sequence[float], heading_deg: float,
              goal: Tuple[float, float], arrive_radius_m: float, plan: Any, shapes: Any) -> bool:
    path, _used = trailer_model.plan_with_replans(
        lambda c: plan(pose, goal, c), heading_deg, shapes=shapes, goal=list(goal),
        arrive_radius_m=arrive_radius_m, pose=list(pose),
        plan_from=lambda start, c: plan(start, goal, c))
    state.plan = path.summary()
    if not path.ok:
        state.blocked_reason = path.reason or "trailer_turn_too_tight"
        return False
    state.path, state.index, state.blocked_reason = path.points, 0, None
    return True


__all__ = ["ALIGN_DEG", "MIN_RADIUS_M", "TOW_SPEED_MPS", "TowState", "decide", "towed"]
