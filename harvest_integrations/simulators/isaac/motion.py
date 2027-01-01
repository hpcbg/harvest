"""
Field kinematics for the GPU-free stand-in simulator (``isaac-demo``).

Pure stdlib, no ROS, no Isaac, no GPU: this is what lets the whole
HARVEST -> ROS 2 -> simulator -> HARVEST loop be exercised on any machine.

IT IS NOT WHAT ISAAC RUNS, and the difference is deliberate.  Here a tractor
INTERPOLATES toward its goal: it slides in a straight line at a constant speed
and counts as *docked* when a charger is assigned and it is within the dock
radius.  In Isaac the same tractor is a PhysX articulation that has to turn its
wheels, accelerate, steer and brake (see ``robots.py``), so it takes a curved
path, overshoots slightly and settles.  Both report the same wire contract and
the same physical-state vocabulary, and Diagnostics always says which one is
connected -- ``simulated`` for this, ``healthy`` for Isaac -- because a
stand-in must never read as the real thing.

What this module is good for: the contract, the goal handling, the docking
predicate and the whole bridge round-trip, none of which need a GPU.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

from harvest_integrations.farm import trailer as trailer_model
from harvest_integrations.farm.vehicle import IMPLEMENTS, TRAILER

from .contract import (DEFAULT_DOCK_RADIUS_M, DEFAULT_SPEED_MPS, activity,
                       physical_state)


def towed(implement: Optional[str]) -> bool:
    """True for an implement that hangs on the tow pin and articulates."""
    return bool(implement) and (IMPLEMENTS.get(str(implement)) or {}).get("mount") == "towed"


#: Steps a tractor may stand still short of its goal before it is reported as
#: blocked ("goal_out_of_reach"): two seconds at the engines' 30 Hz.
STALL_STEPS = 60


@dataclass
class SimEntity:
    id: str
    kind: str                                    # "tractor" | "charger"
    pose: list                                   # [x, y]
    heading_deg: float = 0.0
    target: Optional[list] = None
    docked_charger: Optional[str] = None
    charging: bool = False
    active: bool = False                         # chargers only
    power_kw: float = 0.0
    moving: bool = False
    extras: Dict[str, Any] = field(default_factory=dict)
    # ---- HARVEST task execution (goals in, progress out) --------------------
    # None of this is a decision: the task id, the work radius and the number of
    # seconds all arrive from HARVEST in the command message.  What lives here is
    # a stopwatch and a distance test.
    activity_kind: str = "idle"                  # "task" | "charging" | "idle"
    task_id: Optional[str] = None
    work_seconds: float = 0.0
    work_radius_m: float = 6.0
    at_task: bool = False
    work_started: Optional[float] = None         # time.monotonic()
    task_progress_pct: float = 0.0
    transit_progress_pct: float = 0.0
    task_complete: bool = False
    start_distance_m: Optional[float] = None
    # ---- route following (only when the kinematics were given a router) ------
    route: Optional[List[List[float]]] = None    # planned polyline, pose first
    route_index: int = 0                         # next waypoint to reach
    route_goal: Optional[List[float]] = None     # the target the route was planned for
    route_ok: bool = True
    route_reason: Optional[str] = None
    speed_mps: float = 0.0
    travelled_m: float = 0.0
    yaw_rate_dps: Optional[float] = 0.0          # None: undefined this step
    # ---- the implement of the current task (farm/vehicle.py IMPLEMENTS) ------
    implement: Optional[str] = None
    #: "none" (nothing towed), "aligning" (turning to face the route before
    #: coupling), "clearing" (pulling out, alone, to where the trailer fits
    #: behind it; "aligning" on the wire) or "attached".
    tow_state: str = "none"
    #: Metres driven alone to find room to couple, for the goal in hand.
    tow_clear_m: float = 0.0
    trailer: Optional[Any] = None                # farm.trailer.TrailerState
    tow_path: Optional[List[List[float]]] = None  # [[x, y, heading_deg], ...]
    tow_plan: Optional[Dict[str, Any]] = None    # what the path was checked for
    blocked: bool = False
    blocked_reason: Optional[str] = None
    #: Steps spent standing still short of the goal, and the goal it was for.
    stalled_steps: int = 0
    stalled_goal: Optional[Tuple[float, float]] = None
    state_ts: float = 0.0                        # when this state was computed


class FieldKinematics:
    """Applies contract messages and advances entity motion."""

    def __init__(self, speed_mps: float = DEFAULT_SPEED_MPS,
                 dock_radius_m: float = DEFAULT_DOCK_RADIUS_M,
                 router: Optional[Callable[[List[float], List[float]], Dict[str, Any]]] = None,
                 tow: Optional[Dict[str, Any]] = None):
        #: Towing support, when the engine can plan for it:
        #: ``{"shapes": [collision shapes], "plan": f(start, goal, clearance_m)}``
        #: (``clearance_m`` 0 = the normal route map).  Without it a towed
        #: implement is reported as not coupled -- never faked.
        self.tow = tow
        self.speed_mps = speed_mps
        self.dock_radius_m = dock_radius_m
        #: ``router(start, goal) -> {"ok", "points", ...}`` (farm.routes.RouteMap.plan).
        #: Without one a tractor slides straight at its goal, as it always did.
        self.router = router
        self.entities: Dict[str, SimEntity] = {}
        self.scene_fingerprint = ""
        self.field: Dict[str, float] = {"width": 100.0, "height": 100.0}
        self.sim_time_s = 0.0
        self._started = time.time()

    # -- command intake -------------------------------------------------------
    def apply_command(self, cmd: Dict[str, Any]) -> bool:
        """Apply one command message; returns True if a scene was (re)built."""
        rebuilt = False
        scene = cmd.get("scene")
        fingerprint = str(cmd.get("scene_fingerprint") or "")
        if scene and fingerprint != self.scene_fingerprint:
            self._build_scene(scene, fingerprint)
            rebuilt = True

        for tid, goal in (cmd.get("goals") or {}).items():
            ent = self.entities.get(str(tid))
            if ent is None or ent.kind != "tractor":
                continue
            ent.docked_charger = goal.get("docked_charger")
            ent.charging = bool(goal.get("charging"))
            ent.extras["soc_pct"] = goal.get("soc_pct")
            ent.activity_kind = str(goal.get("activity") or "idle")
            implement = goal.get("implement") if ent.activity_kind == "task" else None
            if implement != ent.implement:
                # The implement belongs to the task.  Uncoupling is immediate
                # (fetching and returning a trailer is not simulated).
                ent.implement = implement
                self._uncouple(ent)
            task_id = goal.get("task_id")
            if task_id != ent.task_id:
                # A new assignment (or none): the stopwatch restarts.  Driven
                # entirely by HARVEST -- nothing here ever decides that a task
                # is over and moves on to another.
                ent.task_id = task_id
                ent.at_task = False
                ent.work_started = None
                ent.task_progress_pct = 0.0
                ent.transit_progress_pct = 0.0
                ent.task_complete = False
                ent.start_distance_m = None
            ent.work_seconds = float(goal.get("work_seconds", 0.0) or 0.0)
            ent.work_radius_m = float(
                goal.get("work_radius_m", self.dock_radius_m) or self.dock_radius_m)
            target = goal.get("target")
            # Idle means HOLD, matching the Isaac backend: after finishing a task
            # the tractor is physically at it, and driving back to HARVEST's
            # stale semantic position would be motion nobody asked for.
            if ent.activity_kind == "idle":
                ent.target = None
            else:
                ent.target = ([float(target[0]), float(target[1])]
                              if target else None)

        for cid, state in (cmd.get("chargers") or {}).items():
            ent = self.entities.get(str(cid))
            if ent is None or ent.kind != "charger":
                continue
            ent.active = bool(state.get("active"))
            ent.power_kw = float(state.get("power_kw", 0.0))
        return rebuilt

    def _build_scene(self, scene: Dict[str, Any], fingerprint: str) -> None:
        previous = self.entities
        self.entities = {}
        self.field = dict(scene.get("field") or self.field)
        for spec in scene.get("entities", []):
            eid, kind = str(spec["id"]), str(spec.get("kind", "tractor"))
            pose = spec.get("home") or spec.get("pose") or [50.0, 50.0]
            ent = SimEntity(id=eid, kind=kind,
                            pose=[float(pose[0]), float(pose[1])])
            # A same-id entity keeps its physical pose across additive scene
            # updates -- a scene refresh must not teleport a moving tractor.
            if eid in previous and previous[eid].kind == kind:
                ent.pose = list(previous[eid].pose)
                ent.heading_deg = previous[eid].heading_deg
            self.entities[eid] = ent
        self.scene_fingerprint = fingerprint

    # -- physics --------------------------------------------------------------
    def step(self, dt_s: float) -> None:
        self.sim_time_s += max(0.0, dt_s)
        now = time.time()
        for ent in self.entities.values():
            if ent.kind != "tractor":
                continue
            before = ent.heading_deg
            self._advance_motion(ent, dt_s)
            if dt_s > 1e-9:
                rate = ((ent.heading_deg - before + 180.0) % 360.0 - 180.0) / dt_s
                # A kinematic corner turns the heading at once: that is not a
                # yaw rate anything could have, so it is reported as missing.
                ent.yaw_rate_dps = rate if abs(rate) <= 360.0 else None
            self.advance_trailer(ent)
            ent.state_ts = now
            self._advance_work(ent)

    # -- towing ---------------------------------------------------------------
    def _uncouple(self, ent: SimEntity) -> None:
        ent.tow_state, ent.trailer, ent.tow_path, ent.tow_plan = "none", None, None, None
        ent.tow_clear_m = 0.0
        if ent.blocked_reason and ent.blocked_reason.startswith("trailer_"):
            ent.blocked, ent.blocked_reason = False, None
            ent.route, ent.route_goal = None, None            # plan again, untowed

    def advance_trailer(self, ent: SimEntity) -> None:
        """Carry the coupled trailer to the tractor's new pose: once per step,
        from the pose this step produced (the constrained single-axle model)."""
        if ent.tow_state != "attached" or ent.trailer is None:
            return
        trailer_model.step(ent.trailer, ent.pose, ent.heading_deg)
        if ent.trailer.at_limit and not ent.blocked:
            # Folded to the limit: stop, say so, and never count it as arrived.
            ent.blocked, ent.blocked_reason = True, "trailer_jackknife"
            ent.moving, ent.speed_mps = False, 0.0

    def _couple(self, ent: SimEntity) -> bool:
        """Face the first leg of the route, couple the trailer and plan a path
        the pair can drive.  Returns False when the tractor has to stay put."""
        shapes = self.tow["shapes"]
        route = self.tow["plan"](list(ent.pose), list(ent.target), 0.0)
        if ent.route_goal != ent.target:
            ent.tow_clear_m = 0.0
        ent.route_goal = list(ent.target)
        points = route.get("points") or [list(ent.pose)]
        if ent.tow_state != "attached":
            # Not coupled yet, so the tractor may still turn where it stands
            # (kinematic: at once, like every corner of this engine).
            if len(points) > 1 and math.hypot(points[1][0] - points[0][0],
                                              points[1][1] - points[0][1]) > 1e-6:
                ent.heading_deg = math.degrees(math.atan2(points[1][1] - points[0][1],
                                                          points[1][0] - points[0][0]))
            gap, _who = trailer_model.clearance(trailer_model.footprint_circles(
                ent.pose, ent.heading_deg, ent.heading_deg), shapes)
            if gap < 0.0:
                # No room behind for the trailer where the tractor stands: on a
                # charger's pad the cabinet and the shed are there.  Standing
                # there for ever was the stuck departure with a trailer task
                # (measured).  Alone, it pulls out along its route until the
                # trailer fits, and couples there.
                if len(points) < 2 or ent.tow_clear_m >= trailer_model.COUPLE_REACH_M:
                    ent.tow_state = "aligning"
                    return self._tow_blocked(ent, "trailer_no_room_to_couple", points)
                ent.tow_state, ent.tow_path = "clearing", None
                ent.route = [list(p[:2]) for p in points]
                ent.route_index, ent.route_ok, ent.route_reason = 1, True, None
                ent.blocked, ent.blocked_reason = False, None
                return False
            ent.trailer = trailer_model.attach(ent.pose, ent.heading_deg)
            ent.tow_state = "attached"
        path, used = trailer_model.plan_with_replans(
            lambda clearance: self.tow["plan"](list(ent.pose), list(ent.target), clearance),
            ent.heading_deg, shapes=shapes, goal=list(ent.target),
            arrive_radius_m=ent.work_radius_m if ent.activity_kind == "task" else 0.0,
            pose=list(ent.pose),
            plan_from=lambda start, clearance: self.tow["plan"](
                list(start), list(ent.target), clearance))
        ent.tow_plan = path.summary()
        if not path.ok:
            return self._tow_blocked(ent, path.reason or "trailer_turn_too_tight",
                                     (used.get("points") or points))
        ent.tow_path = path.points
        ent.route = [[p[0], p[1]] for p in path.points]
        ent.route_index, ent.route_ok, ent.route_reason = 1, True, None
        ent.blocked, ent.blocked_reason = False, None
        return True

    def _clear_to_couple(self, ent: SimEntity, dt_s: float) -> None:
        """Alone along the route, as any tractor without a trailer, until the
        trailer fits behind it; then couple there (:meth:`_couple`)."""
        budget, moved = self.speed_mps * dt_s, 0.0
        while budget > 1e-9 and ent.route_index < len(ent.route):
            wp = ent.route[ent.route_index]
            dx, dy = wp[0] - ent.pose[0], wp[1] - ent.pose[1]
            seg = math.hypot(dx, dy)
            if seg <= 1e-6:
                ent.route_index += 1
                continue
            step = min(budget, seg)
            ent.pose[0] += dx / seg * step
            ent.pose[1] += dy / seg * step
            ent.heading_deg = math.degrees(math.atan2(dy, dx))
            moved += step
            budget -= step
            if step >= seg - 1e-9:
                ent.route_index += 1
        ent.travelled_m += moved
        ent.tow_clear_m += moved
        ent.speed_mps = moved / dt_s if dt_s > 1e-9 else 0.0
        ent.moving = moved > 1e-6
        gap, _who = trailer_model.clearance(trailer_model.footprint_circles(
            ent.pose, ent.heading_deg, ent.heading_deg), self.tow["shapes"])
        if gap >= trailer_model.COUPLE_GAP_M:
            ent.tow_state, ent.route_goal = "aligning", None    # couple here, next step
        elif (ent.tow_clear_m >= trailer_model.COUPLE_REACH_M
              or ent.route_index >= len(ent.route)):
            ent.tow_state = "aligning"
            self._tow_blocked(ent, "trailer_no_room_to_couple", ent.route)

    def _tow_blocked(self, ent: SimEntity, reason: str, points: List[List[float]]) -> bool:
        ent.blocked, ent.blocked_reason = True, reason
        ent.route_ok, ent.route_reason = False, trailer_model.REASONS.get(reason, reason)
        ent.route = [list(p[:2]) for p in points]
        ent.route_index, ent.tow_path = 1, None
        ent.moving, ent.speed_mps = False, 0.0
        return False

    def _follow_tow(self, ent: SimEntity, dt_s: float) -> None:
        """Drive the checked tow path: arcs no tighter than the trailer allows,
        the heading turning continuously along them (nothing pivots)."""
        if ent.tow_state == "clearing" and ent.route_goal == ent.target and ent.route:
            self._clear_to_couple(ent, dt_s)
            return
        if ent.route_goal != ent.target or (ent.tow_path is None and not ent.blocked):
            if not self._couple(ent):
                return
        if ent.blocked or ent.tow_path is None:
            ent.moving, ent.speed_mps = False, 0.0
            return
        path = ent.tow_path
        arrival = ent.work_radius_m if ent.activity_kind == "task" else 0.0
        dist_goal = math.hypot(ent.target[0] - ent.pose[0], ent.target[1] - ent.pose[1])
        if ent.route_index >= len(path) or (
                arrival > 0.0 and dist_goal <= arrival and self.route_remaining(ent) <= arrival):
            ent.moving, ent.speed_mps = False, 0.0
            return
        budget = min(self.speed_mps, float(TRAILER["tow_speed_mps"])) * dt_s
        moved = 0.0
        while budget > 1e-9 and ent.route_index < len(path):
            a, b = path[ent.route_index - 1], path[ent.route_index]
            dx, dy = b[0] - ent.pose[0], b[1] - ent.pose[1]
            seg = math.hypot(dx, dy)
            if seg <= 1e-6:
                ent.route_index += 1
                continue
            step = min(budget, seg)
            ent.pose[0] += dx / seg * step
            ent.pose[1] += dy / seg * step
            # heading: blended between the two samples the tractor is between
            whole = math.hypot(b[0] - a[0], b[1] - a[1]) or 1.0
            k = 1.0 - (seg - step) / whole
            ent.heading_deg = a[2] + ((b[2] - a[2] + 180.0) % 360.0 - 180.0) * max(0.0, min(1.0, k))
            moved += step
            budget -= step
            if step >= seg - 1e-9:
                ent.route_index += 1
            if arrival > 0.0 and self.route_remaining(ent) <= arrival and math.hypot(
                    ent.target[0] - ent.pose[0], ent.target[1] - ent.pose[1]) <= arrival:
                break
        ent.travelled_m += moved
        ent.speed_mps = moved / dt_s if dt_s > 1e-9 else 0.0
        ent.moving = moved > 1e-6

    def _advance_motion(self, ent: SimEntity, dt_s: float) -> None:
        if not ent.target:
            ent.moving = False
            ent.speed_mps = 0.0
            ent.route, ent.route_goal = None, None
            return
        if self.tow is not None and towed(ent.implement):
            self._follow_tow(ent, dt_s)
            return
        if self.router is not None:
            self._follow_route(ent, dt_s)
            return
        before = (ent.pose[0], ent.pose[1])
        self._advance_straight(ent, dt_s)
        moved = math.hypot(ent.pose[0] - before[0], ent.pose[1] - before[1])
        ent.travelled_m += moved
        ent.speed_mps = moved / dt_s if dt_s > 1e-9 else 0.0

    def _follow_route(self, ent: SimEntity, dt_s: float) -> None:
        """Drive the planned polyline at constant speed.  Kinematic: no inertia,
        no slip -- the route is what keeps the tractor out of the vine rows."""
        if ent.route is None or ent.route_goal != ent.target:
            plan = self.router(list(ent.pose), list(ent.target))
            ent.route_goal = list(ent.target)
            ent.route_ok = bool(plan.get("ok"))
            ent.route_reason = plan.get("reason")
            ent.route = [list(p) for p in plan.get("points") or [list(ent.pose)]]
            ent.route_index = 1
        arrival = ent.work_radius_m if ent.activity_kind == "task" else 0.0
        dist_goal = math.hypot(ent.target[0] - ent.pose[0], ent.target[1] - ent.pose[1])
        remaining = self.route_remaining(ent)
        # "There" for a task is HARVEST's work radius; do not stop a lane short
        # of it just because the far side of a vine row is already in range.
        if not ent.route_ok or ent.route_index >= len(ent.route) or (
                arrival > 0.0 and dist_goal <= arrival and remaining <= arrival):
            ent.moving = False
            ent.speed_mps = 0.0
            return
        budget = self.speed_mps * dt_s
        moved = 0.0
        while budget > 1e-9 and ent.route_index < len(ent.route):
            wp = ent.route[ent.route_index]
            dx, dy = wp[0] - ent.pose[0], wp[1] - ent.pose[1]
            seg = math.hypot(dx, dy)
            if seg <= 1e-6:
                ent.route_index += 1
                continue
            step = min(budget, seg)
            ent.pose[0] += dx / seg * step
            ent.pose[1] += dy / seg * step
            ent.heading_deg = math.degrees(math.atan2(dy, dx))
            moved += step
            budget -= step
            if step >= seg - 1e-9:
                ent.route_index += 1
            if arrival > 0.0 and self.route_remaining(ent) <= arrival and math.hypot(
                    ent.target[0] - ent.pose[0], ent.target[1] - ent.pose[1]) <= arrival:
                break
        ent.travelled_m += moved
        ent.speed_mps = moved / dt_s if dt_s > 1e-9 else 0.0
        ent.moving = moved > 1e-6

    def route_remaining(self, ent: SimEntity) -> float:
        """Metres of planned route still ahead of the tractor."""
        if not ent.route or ent.route_index >= len(ent.route):
            return 0.0
        wp = ent.route[ent.route_index]
        total = math.hypot(wp[0] - ent.pose[0], wp[1] - ent.pose[1])
        for k in range(ent.route_index, len(ent.route) - 1):
            total += math.hypot(ent.route[k + 1][0] - ent.route[k][0],
                                ent.route[k + 1][1] - ent.route[k][1])
        return total

    def _advance_straight(self, ent: SimEntity, dt_s: float) -> None:
        # Stop at the work radius when driving to a TASK, not at its exact
        # centre: the radius is HARVEST's definition of "there", and the Isaac
        # backend arrives on the same number.  A charger is still approached
        # exactly -- the tractor parks on the pad, and `_docked` already has the
        # dock radius for deciding whether it counts as connected.
        arrival = ent.work_radius_m if ent.activity_kind == "task" else 0.0
        dx = ent.target[0] - ent.pose[0]
        dy = ent.target[1] - ent.pose[1]
        dist = math.hypot(dx, dy)
        if dist <= max(arrival, 1e-6):
            ent.moving = False
            return
        step = self.speed_mps * dt_s
        if dist <= max(step, 1e-6):
            ent.pose = [float(ent.target[0]), float(ent.target[1])]
            ent.moving = False
        else:
            ent.pose[0] += dx / dist * step
            ent.pose[1] += dy / dist * step
            ent.heading_deg = math.degrees(math.atan2(dy, dx))
            ent.moving = True

    def _advance_work(self, ent: SimEntity) -> None:
        """Execute the work HARVEST assigned: a distance test and a stopwatch."""
        if ent.activity_kind != "task" or not ent.task_id or not ent.target:
            ent.at_task = False
            return
        goal = (float(ent.target[0]), float(ent.target[1]))
        if ent.stalled_goal != goal:
            # A new goal: whatever stopped the last one no longer applies.
            ent.stalled_goal, ent.stalled_steps = goal, 0
            if ent.blocked_reason == "goal_out_of_reach":
                ent.blocked, ent.blocked_reason = False, None
        if ent.blocked:
            # Stopped short and saying why: that is not arriving, and the work
            # stopwatch does not run -- a blocked task is never completed.
            ent.at_task = False
            return
        dist = math.hypot(ent.target[0] - ent.pose[0], ent.target[1] - ent.pose[1])
        # The route ended outside the work radius (the goal is inside an
        # obstacle, or beyond what the route network reaches): standing there
        # is not arriving.  Say so instead of waiting silently for ever.
        waiting = ent.tow_state in ("aligning", "clearing")
        if dist > ent.work_radius_m and not ent.moving and not waiting:
            ent.stalled_steps += 1
            if ent.stalled_steps >= STALL_STEPS:
                ent.blocked, ent.blocked_reason = True, "goal_out_of_reach"
                ent.at_task = False
                return
        else:
            ent.stalled_steps = 0
        if ent.start_distance_m is None:
            ent.start_distance_m = max(dist, ent.work_radius_m)
        span = max(1e-6, ent.start_distance_m - ent.work_radius_m)
        ent.transit_progress_pct = max(0.0, min(
            100.0, (1.0 - (dist - ent.work_radius_m) / span) * 100.0))
        if dist <= ent.work_radius_m and not ent.moving:
            ent.at_task = True
            if ent.work_started is None:
                ent.work_started = time.monotonic()
        if ent.work_started is not None:
            seconds = max(1.0, ent.work_seconds or 30.0)
            elapsed = time.monotonic() - ent.work_started
            ent.task_progress_pct = min(100.0, elapsed / seconds * 100.0)
            ent.task_complete = ent.task_progress_pct >= 100.0

    # -- reporting ------------------------------------------------------------
    def _docked(self, ent: SimEntity) -> bool:
        if ent.kind != "tractor" or not ent.docked_charger:
            return False
        charger = self.entities.get(ent.docked_charger)
        if charger is None:
            return False
        return (math.hypot(charger.pose[0] - ent.pose[0],
                           charger.pose[1] - ent.pose[1]) <= self.dock_radius_m)

    def distance_to_target(self, ent: SimEntity) -> float:
        if not ent.target:
            return 0.0
        return math.hypot(ent.target[0] - ent.pose[0], ent.target[1] - ent.pose[1])

    def telemetry_entities(self) -> Dict[str, Any]:
        """Per-entity physical state, from the *simulated* poses (measured,
        never echoed from the goals -- the WISEPACK acknowledgement rule)."""
        out: Dict[str, Any] = {}
        for ent in self.entities.values():
            row: Dict[str, Any] = {
                "kind": ent.kind,
                "pose": [round(ent.pose[0], 2), round(ent.pose[1], 2)],
            }
            if ent.kind == "tractor":
                docked = self._docked(ent)
                row.update({
                    "heading_deg": round(ent.heading_deg, 1),
                    "moving": ent.moving,
                    "docked": docked,
                    "docked_charger": ent.docked_charger,
                    "charging": ent.charging,
                    # The same vocabulary the Isaac backend reports, from the
                    # one definition in contract.py, so Diagnostics reads a
                    # stand-in run and a real one the same way.
                    "physical_state": physical_state(
                        moving=ent.moving, docked=docked, charging=ent.charging),
                    "distance_to_target_m": round(self.distance_to_target(ent), 2),
                    "speed_mps": round(ent.speed_mps, 2),
                    # ---- the task half, reported the same way Isaac does -----
                    "activity": activity(
                        task_id=ent.task_id, at_task=ent.at_task,
                        charging=ent.charging, moving=ent.moving),
                    "task_id": ent.task_id,
                    "at_task": ent.at_task,
                    "transit_progress_pct": round(ent.transit_progress_pct, 1),
                    "task_progress_pct": round(ent.task_progress_pct, 1),
                    "task_complete": ent.task_complete,
                    # ---- harvest-sim/1.2 (additive) --------------------------
                    "yaw_rate_dps": (None if ent.yaw_rate_dps is None
                                     else round(ent.yaw_rate_dps, 2)),
                    "implement": ent.implement,
                    "blocked": ent.blocked,
                    "blocked_reason": ent.blocked_reason,
                    "state_ts": round(ent.state_ts, 3),
                    "trailer": self.trailer_telemetry(ent),
                })
            else:
                row.update({"active": ent.active,
                            "power_kw": round(ent.power_kw, 3)})
            out[ent.id] = row
        return out

    def trailer_telemetry(self, ent: SimEntity) -> Optional[Dict[str, Any]]:
        """The ``trailer`` block for one tractor (None: nothing towed)."""
        if not towed(ent.implement):
            return None
        if self.tow is None and ent.trailer is None:
            return trailer_model.telemetry(None, ent.pose, ent.heading_deg, attachment="detached",
                                           implement=str(ent.implement), timestamp=ent.state_ts,
                                           reason="towing_not_simulated")
        # Pulling out to find room is still getting ready to couple.
        state = "aligning" if ent.tow_state == "clearing" else ent.tow_state
        attachment = state if state in trailer_model.ATTACH_STATES else "detached"
        return trailer_model.telemetry(
            ent.trailer, ent.pose, ent.heading_deg, attachment=attachment,
            implement=str(ent.implement), timestamp=round(ent.state_ts, 3),
            reason=ent.blocked_reason if (ent.blocked_reason or "").startswith("trailer_") else None)

    def stats(self) -> Dict[str, Any]:
        return {
            "entities_synced": len(self.entities),
            "sim_time_s": round(self.sim_time_s, 1),
            "uptime_s": round(time.time() - self._started, 1),
        }
