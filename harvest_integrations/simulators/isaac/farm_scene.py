"""The shared farm model, as the Isaac backend uses it.  No Isaac imports.

Three jobs, all of them plain Python so they are tested without a GPU:

* :func:`load_farm` builds the layout of the running farm profile and checks
  that it is the farm HARVEST's scene message describes (same tractors and
  chargers in the same places).  When it is not -- a custom config, a profile
  this checkout does not know -- the answer is ``None`` and the backend keeps
  its plain field: an orchard drawn around vehicles that are somewhere else
  would be a lie about the farm.
* :meth:`FarmContext.write_layer` writes the generated OpenUSD farm layer
  (ground, instanced scenery, coarse colliders) into the run directory.  It
  REFERENCES the packaged asset layer; tasks, vehicles and poses are not in it,
  so a new task list never rebuilds USD.
* :class:`WaypointGuide` turns "drive to the goal" into "drive to the next
  point of the planned route", so a physics-driven tractor goes round the vine
  rows instead of through them.  It only chooses WHICH point is handed to the
  existing drive controller; steering, speed and arrival are unchanged.
"""
from __future__ import annotations

import math
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

MATCH_TOLERANCE_M = 1.0
WAYPOINT_RADIUS_M = 1.6
#: How far ahead of its own position on the route a vehicle steers (metres).
#: Short enough that a right-angle corner is rounded by well under the route
#: planner's clearance; long enough not to hunt across the line.
LOOKAHEAD_M = 2.5
#: Arrival radius handed over with a look-ahead point (never reached: the point
#: is always at least LOOKAHEAD_M away).
FOLLOW_RADIUS_M = 0.3
REPLAN_OFF_ROUTE_M = 6.0


class FarmContext:
    def __init__(self, layout: Dict[str, Any], profile: str) -> None:
        from harvest_integrations.farm import export                 # noqa: PLC0415
        from harvest_integrations.farm.routes import RouteMap        # noqa: PLC0415
        self.layout = layout
        self.profile = profile
        self.routes = RouteMap(layout)
        self.assets_usd = export.ASSET_DIR / export.USD_NAME
        manifest = export.packaged_manifest() or {}
        self.assets_fingerprint = str(manifest.get("fingerprint") or "")
        self.layer_path: Optional[Path] = None

    @property
    def bounds(self) -> Tuple[float, float, float, float]:
        x0, y0, x1, y1 = self.layout["bounds"]
        return float(x0), float(y0), float(x1), float(y1)

    def bay(self, charger_id: str) -> Optional[Dict[str, Any]]:
        for bay in self.layout["depot"]["bays"]:
            if bay["id"] == charger_id:
                return bay
        return None

    def write_layer(self, directory: Path | str) -> Path:
        """Write ``farm_<fingerprint>.usda`` (atomically) and return its path."""
        from harvest_integrations.farm import export                 # noqa: PLC0415
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / f"farm_{self.layout['fingerprint']}.usda"
        text = export.build_farm_usda(self.layout, assets_path=str(self.assets_usd),
                                      assets_fingerprint=self.assets_fingerprint)
        tmp = path.with_suffix(".usda.tmp")
        tmp.write_text(text, encoding="utf-8")
        os.replace(tmp, path)
        self.layer_path = path
        return path

    def describe(self) -> Dict[str, Any]:
        return {"profile": self.profile, "layout_fingerprint": self.layout["fingerprint"],
                "assets_fingerprint": self.assets_fingerprint, "rows": len(self.layout["rows"]),
                "layer": self.layer_path.name if self.layer_path else None}


def _xy(value: Any) -> Tuple[float, float]:
    if isinstance(value, dict):
        return float(value.get("x", 0.0)), float(value.get("y", 0.0))
    return float(value[0]), float(value[1])


def matches_scene(layout: Dict[str, Any], scene: Dict[str, Any]) -> List[str]:
    """Why this layout is NOT the farm of this scene message (empty = it is)."""
    problems: List[str] = []
    known = {str(t["id"]): _xy(t["home"]) for t in layout["tractors"]}
    known.update({str(c["id"]): _xy(c["pose"]) for c in layout["chargers"]})
    entities = list(scene.get("entities") or [])
    if not entities:
        problems.append("the scene has no entities")
    for entity in entities:
        eid = str(entity.get("id"))
        if eid not in known:
            problems.append(f"{eid} is not in the farm layout")
            continue
        x, y = _xy(entity.get("home") or entity.get("pose"))
        if math.hypot(x - known[eid][0], y - known[eid][1]) > MATCH_TOLERANCE_M:
            problems.append(f"{eid} is not where the farm layout puts it")
    return problems


def load_farm(scene: Dict[str, Any], profile: Optional[str] = None,
              config_path: Optional[Path | str] = None) -> Tuple[Optional[FarmContext], str]:
    """``(context, detail)`` -- the context is ``None`` when the plain field
    should be used, and ``detail`` says why in one line."""
    profile = (profile or os.environ.get("HARVEST_FARM_PROFILE") or "").strip()
    if not profile:
        return None, "no farm profile was given (HARVEST_FARM_PROFILE is unset)"
    try:
        from main import load_yaml_with_local                        # noqa: PLC0415
        from harvest_integrations.farm import build_layout, export, profiles  # noqa: PLC0415
        if profile not in profiles.REGISTRY:
            return None, f"farm profile {profile!r} is not known to this checkout"
        repo = Path(__file__).resolve().parents[3]
        cfg = profiles.apply(load_yaml_with_local(Path(config_path or repo / "config.yaml")), profile)
        layout = build_layout(cfg)
        if not (export.ASSET_DIR / export.USD_NAME).is_file():
            return None, "the packaged farm asset layer is missing"
    except Exception as exc:                                         # noqa: BLE001
        return None, f"the farm layout could not be built ({type(exc).__name__})"
    problems = matches_scene(layout, scene)
    if problems:
        return None, "the farm layout does not match the scene: " + "; ".join(problems[:3])
    return FarmContext(layout, profile), f"farm profile {profile}, layout {layout['fingerprint']}"


class WaypointGuide:
    """Per-vehicle route state: which point to drive at next."""

    def __init__(self, routes: Any) -> None:
        self.routes = routes
        self._state: Dict[str, Dict[str, Any]] = {}

    def clear(self, vehicle_id: Optional[str] = None) -> None:
        if vehicle_id is None:
            self._state.clear()
        else:
            self._state.pop(vehicle_id, None)

    def route(self, vehicle_id: str) -> Optional[Dict[str, Any]]:
        st = self._state.get(vehicle_id)
        if not st:
            return None
        return {"ok": st["ok"], "reason": st["reason"],
                "points": st["points"][max(0, st["index"] - 1):]}

    def next_point(self, vehicle_id: str, pose: Sequence[float],
                   target: Optional[Sequence[float]], arrival_radius_m: float,
                   others: Sequence[Sequence[float]] = ()
                   ) -> Tuple[Optional[Tuple[float, float]], float]:
        """The point and arrival radius to hand the drive controller now.

        Intermediate waypoints get a small pass-by radius; the LAST point is the
        real target with the caller's own arrival radius, so "arrived" means
        exactly what it meant without a route.  No route -> no motion: a goal
        the planner cannot reach is reported, never driven at blindly.
        """
        if target is None:
            self._state.pop(vehicle_id, None)
            return None, arrival_radius_m
        goal = (round(float(target[0]), 2), round(float(target[1]), 2))
        px, py = float(pose[0]), float(pose[1])
        st = self._state.get(vehicle_id)
        if st is None or st["goal"] != goal or self._off_route(st, px, py):
            # ``others``: (x, y, radius) of the other vehicles, where they are
            # now -- kept clear of when this route is planned.
            plan = self.routes.plan([px, py], [goal[0], goal[1]], avoid=others)
            st = {"goal": goal, "ok": bool(plan.get("ok")), "reason": plan.get("reason"),
                  "points": [list(p) for p in plan.get("points") or [[px, py]]], "index": 1}
            self._state[vehicle_id] = st
        if not st["ok"]:
            return None, arrival_radius_m
        tx, ty = float(target[0]), float(target[1])
        if math.hypot(tx - px, ty - py) <= arrival_radius_m:
            return (tx, ty), arrival_radius_m          # there: the controller stops
        points = st["points"]
        if len(points) < 2:
            return (tx, ty), arrival_radius_m
        # FOLLOW THE LINE, not just the next corner.  Aiming straight at the next
        # waypoint from wherever the vehicle happens to be lets it run parallel
        # to its route a couple of metres to one side -- measured on the live
        # farm: a tractor that had cut the corner onto the main track drove up
        # it 2 m off its route and stopped against the end post of a vine row.
        # So: project the vehicle onto its current leg, and steer at the point
        # LOOKAHEAD_M further along the route from there, which pulls it back
        # onto the line and rounds corners by less than the planning clearance.
        k = max(1, min(st["index"], len(points) - 1))
        while True:
            ax, ay = points[k - 1]
            bx, by = points[k]
            dx, dy = bx - ax, by - ay
            length2 = dx * dx + dy * dy
            f = 1.0 if length2 < 1e-9 else ((px - ax) * dx + (py - ay) * dy) / length2
            if k < len(points) - 1 and f >= 1.0:
                k += 1
                continue
            break
        st["index"] = k
        f = max(0.0, min(1.0, f))
        qx, qy = ax + dx * f, ay + dy * f
        legs = [(qx, qy)] + [tuple(pt) for pt in points[k:]]
        remaining = sum(math.hypot(legs[i + 1][0] - legs[i][0], legs[i + 1][1] - legs[i][1])
                        for i in range(len(legs) - 1))
        if remaining <= LOOKAHEAD_M:
            return (tx, ty), arrival_radius_m          # final approach: the goal itself
        left, cx, cy = LOOKAHEAD_M, qx, qy
        for i in range(len(legs) - 1):
            seg = math.hypot(legs[i + 1][0] - legs[i][0], legs[i + 1][1] - legs[i][1])
            if seg >= left:
                t = left / seg if seg > 1e-9 else 0.0
                cx = legs[i][0] + (legs[i + 1][0] - legs[i][0]) * t
                cy = legs[i][1] + (legs[i + 1][1] - legs[i][1]) * t
                break
            left -= seg
            cx, cy = legs[i + 1]
        # The drive controller steers by BEARING and eases its speed by the
        # DISTANCE to what it is given.  Hand it the bearing of the look-ahead
        # point at the distance still to drive, so it slows for the goal and not
        # for every look-ahead point.  It can never "arrive" at this point.
        reach = math.hypot(cx - px, cy - py)
        if reach < 1e-6:
            return (cx, cy), FOLLOW_RADIUS_M
        scale = max(remaining, reach) / reach
        return (px + (cx - px) * scale, py + (cy - py) * scale), FOLLOW_RADIUS_M

    @staticmethod
    def _off_route(st: Dict[str, Any], px: float, py: float) -> bool:
        points, k = st["points"], st["index"]
        if not st["ok"] or k >= len(points) or k < 1:
            return False
        ax, ay = points[k - 1]
        bx, by = points[k]
        dx, dy = bx - ax, by - ay
        length2 = dx * dx + dy * dy
        f = 0.0 if length2 < 1e-9 else max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / length2))
        return math.hypot(px - (ax + dx * f), py - (ay + dy * f)) > REPLAN_OFF_ROUTE_M


__all__ = ["FarmContext", "WaypointGuide", "load_farm", "matches_scene"]
