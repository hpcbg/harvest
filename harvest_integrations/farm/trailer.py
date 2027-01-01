"""The towed bin trailer: one constrained model for every simulator and view.

A trailer on a pin does not turn WITH the tractor.  Its drawbar eye is carried
by the tractor's tow pin, and its axle can only roll -- it cannot slide
sideways.  Those two facts are the whole model:

* the EYE is where the tractor's pin is (``hitch_point``): the pin sits behind
  the tractor's rear axle, so it swings outwards when the tractor turns;
* the AXLE midpoint moves only along the trailer's own length (no side slip).

With the eye-to-axle distance ``L`` fixed, a hitch displacement ``d`` turns
the trailer by ``d . n / L``, ``n`` being the trailer's left-pointing unit
vector.  That is integrated in bounded substeps (``step``), after which the
axle is put back exactly ``L`` behind the eye, so the hitch point and the
axle distance are preserved to rounding error whatever the step size.

It holds driving forwards and in reverse; in reverse the same equation is
unstable (the trailer jack-knifes), which is what a real one does.  The yaw is
kept UNWRAPPED internally so nothing jumps when a heading passes +-180.

Who uses it: the Lightweight CPU engine (it IS that engine's trailer), Isaac
Sim's trailer body (kinematically driven from the measured chassis pose), the
tow-path planner and the swept-clearance check below, and the offline dataset
renderer.  The MuJoCo engine does not: there the trailer is a rigid body on a
hinge and this module only supplies its dimensions.

Signed hitch angle, everywhere: ``tractor heading - trailer yaw``, degrees,
wrapped to (-180, 180].  POSITIVE in a LEFT (counter-clockwise) turn driven
forwards, negative in a right turn, zero when the trailer is straight behind.

Pure standard library.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from .conventions import wrap_deg
from .vehicle import TRAILER, VEHICLE

SCHEMA = "harvest-trailer/1"
#: Longest hitch displacement integrated in one substep, and the most substeps
#: one call may take (a larger jump is integrated in equal, longer pieces).
SUBSTEP_M = 0.04
MAX_SUBSTEPS = 64
ATTACH_STATES = ("attached", "aligning", "detached")
#: A tractor that has no room behind it for the trailer where it stands -- on a
#: charger's pad, with the cabinet and the shed behind -- pulls out along its
#: route, alone, and couples where the trailer fits with this much to spare ...
COUPLE_GAP_M = 0.3
#: ... and gives up after this many metres: then there really is no room.
#: 0: it never pulls out and stands where it is, as every engine did until
#: Phase 4B -- the recorded Tractor 3 stall is played again with that
#: (scripts/reproduce_tractor3_stall.py).
COUPLE_REACH_M = 25.0

Point = Tuple[float, float]


def hitch_point(pose: Sequence[float], heading_deg: float,
                offset_m: Optional[float] = None) -> Point:
    """Where the tractor's tow pin is, in the world (x, y)."""
    a = float(TRAILER["tractor_hitch_offset_m"] if offset_m is None else offset_m)
    rad = math.radians(heading_deg)
    return (float(pose[0]) - a * math.cos(rad), float(pose[1]) - a * math.sin(rad))


def steady_hitch_angle_deg(radius_m: float, *, hitch_offset_m: Optional[float] = None,
                           length_m: Optional[float] = None) -> Optional[float]:
    """The hitch angle a trailer settles at on a steady circle of
    ``radius_m`` (of the tractor's reference point), or None when no steady
    state exists -- the turn is too tight and the trailer keeps folding."""
    a = float(TRAILER["tractor_hitch_offset_m"] if hitch_offset_m is None else hitch_offset_m)
    length = float(TRAILER["hitch_to_axle_m"] if length_m is None else length_m)
    reach = math.hypot(radius_m, a)             # radius of the pin's own circle
    if length >= reach:
        return None
    return math.degrees(math.atan2(a, abs(radius_m)) + math.asin(length / reach))


@dataclass
class TrailerState:
    """One trailer, in the world.  ``yaw_rad`` is unwrapped."""
    hitch: List[float]
    yaw_rad: float
    length_m: float = float(TRAILER["hitch_to_axle_m"])
    track_m: float = float(TRAILER["track_m"])
    wheel_radius_m: float = float(TRAILER["wheel_radius_m"])
    spin_left_rad: float = 0.0
    spin_right_rad: float = 0.0
    travelled_m: float = 0.0                    # signed: negative when reversing
    at_limit: bool = False
    #: Diagnostics of the last ``step``: how far the axle moved sideways
    #: (numerical residue of the no-slip constraint) and the substeps used.
    last_slip_m: float = 0.0
    last_substeps: int = 0
    max_slip_m: float = 0.0

    @property
    def axle(self) -> Point:
        return (self.hitch[0] - self.length_m * math.cos(self.yaw_rad),
                self.hitch[1] - self.length_m * math.sin(self.yaw_rad))

    @property
    def yaw_deg(self) -> float:
        return wrap_deg(math.degrees(self.yaw_rad))

    def hitch_angle_deg(self, tractor_heading_deg: float) -> float:
        return wrap_deg(tractor_heading_deg - math.degrees(self.yaw_rad))


def attach(pose: Sequence[float], heading_deg: float) -> TrailerState:
    """Couple a trailer straight behind a tractor standing at ``pose``."""
    return TrailerState(hitch=list(hitch_point(pose, heading_deg)),
                        yaw_rad=math.radians(heading_deg))


def step(state: TrailerState, pose: Sequence[float], heading_deg: float, *,
         limit_deg: Optional[float] = None) -> TrailerState:
    """Advance ``state`` to the tractor's new pose (in place; also returned).

    Call once per simulation step with the pose the step produced.  The hitch
    travels the straight line between its old and new positions, cut into
    substeps of at most ``SUBSTEP_M``; each turns the trailer by the midpoint
    rule.  When the fold would exceed ``limit_deg`` the yaw is held at the
    limit and ``at_limit`` is set -- the caller must stop the vehicle, a real
    one would be bending its drawbar.
    """
    limit = float(TRAILER["max_hitch_angle_deg"] if limit_deg is None else limit_deg)
    target = hitch_point(pose, heading_deg)
    dx, dy = target[0] - state.hitch[0], target[1] - state.hitch[1]
    dist = math.hypot(dx, dy)
    axle_before = state.axle
    yaw_before = state.yaw_rad
    n = max(1, min(MAX_SUBSTEPS, int(math.ceil(dist / SUBSTEP_M))))
    sx, sy = dx / n, dy / n
    L = state.length_m
    psi = state.yaw_rad
    for _ in range(n):
        lateral = -sx * math.sin(psi) + sy * math.cos(psi)
        mid = psi + 0.5 * lateral / L
        psi += (-sx * math.sin(mid) + sy * math.cos(mid)) / L
    state.yaw_rad = psi
    state.hitch = [target[0], target[1]]
    # the fold limit, measured against the tractor as it is NOW
    fold = wrap_deg(heading_deg - math.degrees(psi))
    state.at_limit = abs(fold) >= limit - 1e-9
    if abs(fold) > limit:
        state.yaw_rad = psi + math.radians(fold - math.copysign(limit, fold))
    # how the axle actually moved: along the trailer (rolling) and across it
    axle = state.axle
    ax, ay = axle[0] - axle_before[0], axle[1] - axle_before[1]
    mid_yaw = 0.5 * (yaw_before + state.yaw_rad)
    along = ax * math.cos(mid_yaw) + ay * math.sin(mid_yaw)
    across = -ax * math.sin(mid_yaw) + ay * math.cos(mid_yaw)
    dyaw = state.yaw_rad - yaw_before
    state.travelled_m += along
    state.spin_left_rad += (along - dyaw * state.track_m / 2.0) / state.wheel_radius_m
    state.spin_right_rad += (along + dyaw * state.track_m / 2.0) / state.wheel_radius_m
    state.last_slip_m, state.last_substeps = abs(across), n
    state.max_slip_m = max(state.max_slip_m, abs(across))
    return state


#: The hitch angle controllers steer to stay inside (deg): the steady angle of
#: the tightest planned arc is 43, the hinge's stop is at 55.
SOFT_FOLD_DEG = 48.0


def safe_yaw_rate(yaw_rate_rps: float, speed_mps: float, hitch_angle_deg: float, *,
                  soft_limit_deg: float = SOFT_FOLD_DEG, gain_per_s: float = 1.2,
                  scale: float = 1.0) -> float:
    """``yaw_rate_rps``, reduced where it would fold the trailer too far.

    The hitch angle p of a pair rolling at speed v and turning at w changes at
    ``w (1 + a cos p / L) - v sin p / L``.  The turn is bounded so that p
    approaches the soft limit no faster than ``gain_per_s`` times what is
    left; steering that UNFOLDS the pair is never touched.  ``scale`` is the
    size of the simulated vehicle against ``farm/vehicle.py``.
    """
    side = 1.0 if yaw_rate_rps >= 0.0 else -1.0
    p = side * math.radians(hitch_angle_deg)            # > 0: turning folds it further
    a = float(TRAILER["tractor_hitch_offset_m"]) * scale
    length = float(TRAILER["hitch_to_axle_m"]) * scale
    room = gain_per_s * (math.radians(soft_limit_deg) - p)
    most = (max(0.0, speed_mps) * math.sin(p) / length + room) / (1.0 + a * math.cos(p) / length)
    return side * max(0.0, min(abs(yaw_rate_rps), most))


def telemetry(state: Optional[TrailerState], pose: Sequence[float], heading_deg: float, *,
              attachment: str = "attached", implement: str = "trailer",
              timestamp: Optional[float] = None, source: str = "constrained_model",
              reason: Optional[str] = None) -> Dict[str, Any]:
    """The ``trailer`` block of a tractor's reported state (additive field).

    Metres and degrees in the world frame; ``hitch_angle_deg`` is signed as
    this module's docstring says.  ``source`` names what produced the pose:
    ``constrained_model`` (this module) or ``physics`` (a simulated body).
    """
    if state is None or attachment != "attached":
        return {"schema": SCHEMA, "implement": implement, "attachment": attachment,
                "reason": reason, "ts": timestamp}
    axle = state.axle
    return {
        "schema": SCHEMA, "implement": implement, "attachment": "attached", "source": source,
        "hitch": [round(state.hitch[0], 3), round(state.hitch[1], 3)],
        "axle": [round(axle[0], 3), round(axle[1], 3)],
        "yaw_deg": round(state.yaw_deg, 2),
        "hitch_angle_deg": round(state.hitch_angle_deg(heading_deg), 2),
        "wheel_spin_rad": [round(state.spin_left_rad, 3), round(state.spin_right_rad, 3)],
        "at_limit": bool(state.at_limit),
        "reason": reason, "ts": timestamp,
    }


# --------------------------------------------------------------------------- #
#  What the pair sweeps, and a path it can actually drive
# --------------------------------------------------------------------------- #
def footprint_circles(pose: Sequence[float], heading_deg: float,
                      trailer_yaw_deg: Optional[float] = None) -> List[Tuple[float, float, float]]:
    """``[(x, y, radius)]`` covering the tractor and, when a yaw is given, the
    trailer -- a conservative outline for clearance checks."""
    rad = math.radians(heading_deg)
    c, s = math.cos(rad), math.sin(rad)
    half_w = VEHICLE["width_m"] / 2.0
    out = [(pose[0] + c * x, pose[1] + s * x, half_w + 0.08) for x in (-0.85, 0.0, 0.85)]
    if trailer_yaw_deg is not None:
        hx, hy = hitch_point(pose, heading_deg)
        tr = math.radians(trailer_yaw_deg)
        tc, ts = math.cos(tr), math.sin(tr)
        half_t = TRAILER["width_m"] / 2.0
        for x in (-1.15, -1.95):
            out.append((hx + tc * x, hy + ts * x, half_t + 0.05))
    return out


def _shape_distance(shape: Dict[str, Any], x: float, y: float) -> float:
    """Distance from (x, y) to a collision shape's footprint (<= 0 inside)."""
    cx, cy = shape["pos"][0], shape["pos"][1]
    if shape["type"] == "cylinder":
        return math.hypot(x - cx, y - cy) - float(shape.get("radius", shape["size"][0]))
    rad = math.radians(float(shape.get("yaw_deg", 0.0)))
    c, s = math.cos(rad), math.sin(rad)
    px, py = x - cx, y - cy
    lx, ly = abs(px * c + py * s) - shape["size"][0] / 2.0, abs(-px * s + py * c) - shape["size"][1] / 2.0
    if lx <= 0.0 and ly <= 0.0:
        return max(lx, ly)
    return math.hypot(max(lx, 0.0), max(ly, 0.0))


def clearance(circles: Sequence[Tuple[float, float, float]],
              shapes: Sequence[Dict[str, Any]]) -> Tuple[float, Optional[str]]:
    """The smallest gap between the outline and any shape, and that shape's id
    (negative gap = overlap)."""
    best, who = float("inf"), None
    for x, y, r in circles:
        for shape in shapes:
            gap = _shape_distance(shape, x, y) - r
            if gap < best:
                best, who = gap, str(shape.get("id"))
    return best, who


@dataclass
class TowPath:
    """A path a tractor with a trailer can drive, and what it was checked for."""
    ok: bool
    points: List[List[float]] = field(default_factory=list)      # [x, y, heading_deg]
    reason: Optional[str] = None
    where: Optional[List[float]] = None
    length_m: float = 0.0
    max_hitch_angle_deg: float = 0.0
    min_clearance_m: Optional[float] = None
    nearest_obstacle: Optional[str] = None
    min_radius_m: float = 0.0

    def summary(self) -> Dict[str, Any]:
        return {"ok": self.ok, "reason": self.reason, "where": self.where,
                "length_m": round(self.length_m, 1),
                "max_hitch_angle_deg": round(self.max_hitch_angle_deg, 1),
                "min_clearance_m": (None if self.min_clearance_m is None
                                    else round(self.min_clearance_m, 2)),
                "nearest_obstacle": self.nearest_obstacle,
                "min_radius_m": self.min_radius_m}


def _target_on(route: Sequence[Sequence[float]], index: int, pos: Point,
               look: float) -> Tuple[Point, int]:
    """The point ``look`` metres along ``route`` from where ``pos`` is level
    with it, and the (possibly advanced) index of the leg being driven."""
    k = index
    while True:
        ax, ay = route[k - 1][0], route[k - 1][1]
        bx, by = route[k][0], route[k][1]
        seg = math.hypot(bx - ax, by - ay)
        along = ((pos[0] - ax) * (bx - ax) + (pos[1] - ay) * (by - ay)) / seg if seg > 1e-9 else seg
        if along >= seg - 1e-6 and k < len(route) - 1:
            k += 1
            continue
        break
    along = max(0.0, min(seg, along))
    budget, base, start, j = look, along, (ax, ay), k
    target = (route[-1][0], route[-1][1])
    while j < len(route):
        wx, wy = route[j][0], route[j][1]
        length = math.hypot(wx - start[0], wy - start[1])
        if length > 1e-9 and budget <= length - base:
            f = (base + budget) / length
            target = (start[0] + (wx - start[0]) * f, start[1] + (wy - start[1]) * f)
            break
        budget -= max(0.0, length - base)
        base, start, j = 0.0, (wx, wy), j + 1
    return target, k


def plan_tow_path(route: Sequence[Sequence[float]], heading_deg: float, *,
                  shapes: Sequence[Dict[str, Any]] = (),
                  min_radius_m: Optional[float] = None, lookahead_m: float = 3.2,
                  spacing_m: float = 0.25, margin_m: float = 0.10,
                  stop_within_m: float = 0.35,
                  limit_deg: Optional[float] = None,
                  goal: Optional[Sequence[float]] = None,
                  arrive_radius_m: float = 0.0) -> TowPath:
    """Turn a planned polyline into a path the tractor-and-trailer can drive.

    ``route`` starts at the tractor.  The path is what a vehicle that cannot
    turn tighter than ``min_radius_m`` actually traces while steering at a
    point ``lookahead_m`` ahead on the route (pure pursuit) -- so a square
    corner becomes an arc, and nothing pivots on the spot.  The trailer is
    carried along it with ``step`` and the pair's outline is checked against
    ``shapes`` (inventory collision shapes) at every sample.

    ``goal`` and ``arrive_radius_m`` say what counts as being there (a task's
    location and HARVEST's work radius): a path that gets inside that radius
    before it meets an obstacle is cut there and is ``ok`` -- the pair has
    arrived and need not squeeze any further.

    The result is not ``ok`` -- with the reason and the place -- when the
    trailer would fold past its limit, when the pair would touch something, or
    when the route cannot be reached without a tighter turn than allowed.
    """
    radius = float(TRAILER["min_turn_radius_m"] if min_radius_m is None else min_radius_m)
    limit = float(TRAILER["max_hitch_angle_deg"] if limit_deg is None else limit_deg)
    out = TowPath(ok=False, min_radius_m=radius)
    if len(route) < 2:
        out.ok, out.points = True, [[float(route[0][0]), float(route[0][1]), float(heading_deg)]]
        return out
    x, y, th = float(route[0][0]), float(route[0][1]), math.radians(heading_deg)
    total = sum(math.hypot(route[k + 1][0] - route[k][0], route[k + 1][1] - route[k][1])
                for k in range(len(route) - 1))
    trailer = attach((x, y), heading_deg)
    out.points.append([round(x, 3), round(y, 3), round(wrap_deg(math.degrees(th)), 2)])
    goal = (float(route[-1][0]), float(route[-1][1]))
    index, travelled, kappa_max = 1, 0.0, 1.0 / radius
    best_gap, best_who = float("inf"), None
    # A generous bound: a path that needs more than this is circling.
    budget = total * 2.5 + 8.0 * radius + 10.0
    while travelled < budget:
        to_goal = math.hypot(goal[0] - x, goal[1] - y)
        if to_goal <= stop_within_m:
            out.ok = True
            break
        look = min(lookahead_m, max(0.6, to_goal))
        (tx, ty), index = _target_on(route, index, (x, y), look)
        alpha = math.atan2(ty - y, tx - x) - th
        alpha = math.atan2(math.sin(alpha), math.cos(alpha))
        reach = max(0.3, math.hypot(tx - x, ty - y))
        kappa = max(-kappa_max, min(kappa_max, 2.0 * math.sin(alpha) / reach))
        if abs(alpha) > math.pi / 2:            # the target is behind: turn as hard as allowed
            kappa = math.copysign(kappa_max, alpha if abs(alpha) < math.pi - 1e-6 else 1.0)
        ds = min(spacing_m, max(0.02, to_goal - stop_within_m * 0.5))
        dth = kappa * ds
        x += ds * math.cos(th + dth / 2.0)
        y += ds * math.sin(th + dth / 2.0)
        th += dth
        travelled += ds
        heading = wrap_deg(math.degrees(th))
        step(trailer, (x, y), heading, limit_deg=limit)
        fold = abs(trailer.hitch_angle_deg(heading))
        out.max_hitch_angle_deg = max(out.max_hitch_angle_deg, fold)
        out.points.append([round(x, 3), round(y, 3), round(heading, 2)])
        if trailer.at_limit:
            out.reason, out.where = "trailer_fold_limit", [round(x, 1), round(y, 1)]
            break
        if shapes:
            gap, who = clearance(footprint_circles((x, y), heading, trailer.yaw_deg), shapes)
            if gap < best_gap:
                best_gap, best_who = gap, who
            if gap < margin_m:
                out.reason, out.where = "trailer_no_clearance", [round(x, 1), round(y, 1)]
                break
    else:
        out.reason, out.where = "trailer_turn_too_tight", [round(x, 1), round(y, 1)]
    if not out.ok and goal is not None and arrive_radius_m > 0.0 and len(out.points) > 1:
        # Stopped short of the route's end, but already at the work: keep the
        # checked part (never the sample that failed the check).
        keep = out.points[:-1] if out.reason in ("trailer_fold_limit", "trailer_no_clearance") \
            else out.points
        inside = [k for k, p in enumerate(keep)
                  if math.hypot(p[0] - goal[0], p[1] - goal[1]) <= arrive_radius_m - 0.5]
        if inside:
            out.points = keep[:inside[0] + 1] if out.reason == "trailer_turn_too_tight" else keep
            out.ok, out.reason, out.where = True, None, None
    out.length_m = travelled
    if shapes and best_gap < float("inf"):
        out.min_clearance_m, out.nearest_obstacle = best_gap, best_who
    return out


#: reason code -> sentence for an operator (no coordinates: ``where`` has them).
REASONS = {
    "trailer_fold_limit": "The turn would fold the bin trailer past its hitch limit.",
    "trailer_no_clearance": "There is not enough room for the tractor and its bin trailer to pass.",
    "trailer_turn_too_tight": "The route needs a tighter turn than a tractor with a bin trailer can make.",
    "trailer_no_room_to_couple": "There is no room behind the tractor to couple the bin trailer.",
    "trailer_jackknife": "The bin trailer reached its hitch limit; the tractor stopped.",
    "trailer_off_path": "The pair left the path that was checked for clearance; the tractor stopped.",
}


def plan_with_replans(plan: Callable[[float], Dict[str, Any]], heading_deg: float, *,
                      shapes: Sequence[Dict[str, Any]],
                      clearances_m: Sequence[float] = (0.0, 2.4, 3.2),
                      pose: Optional[Sequence[float]] = None,
                      plan_from: Optional[Callable[[Sequence[float], float], Dict[str, Any]]] = None,
                      **options: Any) -> Tuple[TowPath, Dict[str, Any]]:
    """Try the normal route, then routes planned with wider clearance, then
    -- for a pair already standing somewhere it cannot turn round, such as in
    a lane after the previous trailer task -- routes that first RUN STRAIGHT
    ON for a while (``FORWARD_RUNS_M``) and are planned from there.

    ``plan(clearance_m)`` returns a ``RouteMap.plan`` result (0 = the default
    map); ``plan_from(start, clearance_m)`` the same from another start, and
    is only used together with ``pose``.  The first route that yields a
    drivable tow path wins; when none does, the FIRST failure is returned so
    the caller can stop and say why.
    """
    first: Optional[Tuple[TowPath, Dict[str, Any]]] = None
    for value in clearances_m:
        route = plan(value)
        if not route.get("ok") or len(route.get("points") or []) < 2:
            continue
        path = _reaching(plan_tow_path(route["points"], heading_deg, shapes=shapes, **options),
                         options)
        if path.ok:
            return path, route
        first = first or (path, route)
    if pose is not None and plan_from is not None:
        ux, uy = math.cos(math.radians(heading_deg)), math.sin(math.radians(heading_deg))
        for run in FORWARD_RUNS_M:
            via = [pose[0] + run * ux, pose[1] + run * uy]
            for value in clearances_m:
                route = plan_from(via, value)
                points = route.get("points") or []
                if not route.get("ok") or len(points) < 2:
                    continue
                joined = [[float(pose[0]), float(pose[1])], via] + [list(p) for p in points[1:]]
                path = _reaching(plan_tow_path(joined, heading_deg, shapes=shapes, **options),
                                 options)
                if path.ok:
                    return path, {**route, "points": joined, "forward_run_m": run}
    return first or (TowPath(ok=False, reason="trailer_turn_too_tight"), {})


def _reaching(path: TowPath, options: Dict[str, Any]) -> TowPath:
    """A drivable path that does not END at the goal is not a way there (a
    route planned with a wide clearance can stop at the mouth of a lane it
    cannot enter)."""
    goal = options.get("goal")
    if path.ok and goal is not None and path.points:
        reach = max(float(options.get("arrive_radius_m") or 0.0), 1.5)
        end = path.points[-1]
        if math.hypot(end[0] - goal[0], end[1] - goal[1]) > reach:
            path.ok, path.reason, path.where = False, "trailer_no_clearance", [end[0], end[1]]
    return path


#: How far to run straight on before turning, when the direct route cannot be
#: towed from where the pair stands (m).
FORWARD_RUNS_M = (6.0, 10.0, 15.0, 22.0, 30.0, 40.0, 55.0)

__all__ = ["ATTACH_STATES", "COUPLE_GAP_M", "COUPLE_REACH_M", "FORWARD_RUNS_M", "REASONS",
           "SCHEMA", "TowPath", "TrailerState", "attach",
           "clearance", "footprint_circles", "hitch_point", "plan_tow_path",
           "plan_with_replans", "safe_yaw_rate", "steady_hitch_angle_deg", "step", "telemetry"]
