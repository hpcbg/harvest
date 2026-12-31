"""Where a vehicle may drive on the farm, and how to get from A to B.

HARVEST decides WHERE a tractor goes; it does not say how to get there.  On a
bare field a straight line was fine.  Through a trellised orchard it is not: a
vine row is a line of posts and wires that a vehicle goes AROUND, by the lane
it is in, a headland and the lane it wants.  All three simulators need the same
answer, so the planner lives here and is pure standard library.

It is deliberately simple: the farm's collision footprints are rasterised onto
a grid, inflated by the vehicle's clearance radius, searched with A* and the
result is pulled taut.  Deterministic for a given layout, start and goal.
"""
from __future__ import annotations

import heapq
import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .vehicle import VEHICLE

Point = Tuple[float, float]

#: How far a tractor's ORIGIN keeps from the line of a vine row, to the side.
#: The row's trunks are thin, but its canopy reaches 1.42 m to each side at the
#: height of the sensor bar, and the tractor is 0.71 m wide to each side: 2.13 m
#: is where leaves would start to touch.  In a 5 m lane that leaves its middle,
#: which is where a tractor drives (and what its front camera needs).
ROW_SIDE_M = 2.13
#: ... and from the row's end stays, when it turns there: a mounted mower
#: reaches 2.56 m behind the origin and swings through the lane's mouth.
ROW_END_M = 2.7
#: The end stays reach this far past the last post (inventory.ROW_END_STAY_M).
ROW_STAY_M = 1.4
#: Off the middle of a lane, a route joins it within this distance.
JOIN_M = 3.0
#: Half the body and a hand's width: closer than this is touching.
HARD_CLEARANCE_M = 0.95


class RouteMap:
    """An occupancy grid of a layout's obstacles, inflated for one vehicle."""

    def __init__(self, layout: Dict[str, Any], *, clearance_m: Optional[float] = None,
                 cell_m: Optional[float] = None,
                 extra_obstacles: Sequence[Dict[str, Any]] = ()) -> None:
        from .inventory import collision_shapes                 # noqa: PLC0415
        x0, y0, x1, y1 = layout["bounds"]
        self.origin = (x0, y0)
        area = (x1 - x0) * (y1 - y0)
        self.cell = float(cell_m or (0.5 if area <= 60000.0 else 1.0))
        # Put the middle of the vine lanes on cell centres, so a route follows
        # the middle and not the nearest cell beside it.
        rows = layout.get("rows") or []
        if len(rows) > 1 and rows[0]["parcel"] == rows[1]["parcel"]:
            middle = (rows[0]["y"] + rows[1]["y"]) / 2.0
            shift = (middle - self.cell / 2.0 - y0) % self.cell
            self.origin = (x0, y0 + shift - (self.cell if shift > 1e-9 else 0.0))
            y0 = self.origin[1]
        self.size = (x1 - x0, y1 - y0)
        self.nx = max(1, int(math.ceil(self.size[0] / self.cell)))
        self.ny = max(1, int(math.ceil(self.size[1] / self.cell)))
        self.clearance = float(VEHICLE["clearance_radius_m"] if clearance_m is None
                               else clearance_m)
        self.blocked = bytearray(self.nx * self.ny)
        #: Cells where the body itself would touch something.
        self.hard = bytearray(self.nx * self.ny)
        self.fingerprint = layout.get("fingerprint", "")
        for shape in list(collision_shapes(layout)) + list(extra_obstacles):
            if shape.get("route", True):
                self._stamp(shape)
        # outside the farm (the grid may start half a cell before it)
        for j in range(self.ny):
            if not layout["bounds"][1] <= self.origin[1] + (j + 0.5) * self.cell <= layout["bounds"][3]:
                for i in range(self.nx):
                    self.blocked[j * self.nx + i] = self.hard[j * self.nx + i] = 1

    # ------------------------------------------------------------ building --
    def _stamp(self, shape: Dict[str, Any]) -> None:
        cx, cy = shape["pos"][0], shape["pos"][1]
        for grid, grow in ((self.blocked, self.clearance), (self.hard, HARD_CLEARANCE_M)):
            if shape["type"] == "cylinder":
                radius = shape["size"][0] + grow
                self._stamp_box(cx, cy, radius, radius, 0.0, round_corners=radius, grid=grid)
            elif shape.get("kind") == "trellis" and grid is self.blocked:
                # Beside the canopy, measured from the row's LINE; past the
                # canopy (the end stays and the turning room) the ordinary
                # clearance, so two blocks half a metre out of line still join.
                yaw, side = float(shape.get("yaw_deg", 0.0)), grow + shape["size"][1] / 2.0
                self._stamp_box(cx, cy, shape["size"][0] / 2.0 - ROW_STAY_M + 0.5,
                                max(side, ROW_SIDE_M), yaw)
                self._stamp_box(cx, cy, shape["size"][0] / 2.0 + max(grow, ROW_END_M), side, yaw)
            else:
                hx, hy = shape["size"][0] / 2.0, shape["size"][1] / 2.0
                self._stamp_box(cx, cy, hx + grow, hy + grow, float(shape.get("yaw_deg", 0.0)),
                                grid=grid)

    def _stamp_box(self, cx: float, cy: float, hx: float, hy: float, yaw_deg: float,
                   round_corners: float = 0.0, grid: Optional[bytearray] = None) -> None:
        grid = self.blocked if grid is None else grid
        rad = math.radians(yaw_deg)
        c, s = math.cos(rad), math.sin(rad)
        reach = abs(hx * c) + abs(hy * s), abs(hx * s) + abs(hy * c)
        i0 = max(0, int((cx - reach[0] - self.origin[0]) / self.cell))
        i1 = min(self.nx - 1, int((cx + reach[0] - self.origin[0]) / self.cell))
        j0 = max(0, int((cy - reach[1] - self.origin[1]) / self.cell))
        j1 = min(self.ny - 1, int((cy + reach[1] - self.origin[1]) / self.cell))
        for j in range(j0, j1 + 1):
            py = self.origin[1] + (j + 0.5) * self.cell - cy
            for i in range(i0, i1 + 1):
                px = self.origin[0] + (i + 0.5) * self.cell - cx
                lx, ly = px * c + py * s, -px * s + py * c
                if round_corners:
                    if lx * lx + ly * ly <= round_corners * round_corners:
                        grid[j * self.nx + i] = 1
                elif abs(lx) <= hx and abs(ly) <= hy:
                    grid[j * self.nx + i] = 1

    # -------------------------------------------------------------- lookup --
    def cell_of(self, point: Sequence[float]) -> Tuple[int, int]:
        i = int((point[0] - self.origin[0]) / self.cell)
        j = int((point[1] - self.origin[1]) / self.cell)
        return (min(self.nx - 1, max(0, i)), min(self.ny - 1, max(0, j)))

    def centre(self, cell: Tuple[int, int]) -> Point:
        return (self.origin[0] + (cell[0] + 0.5) * self.cell,
                self.origin[1] + (cell[1] + 0.5) * self.cell)

    def free(self, point: Sequence[float]) -> bool:
        i, j = self.cell_of(point)
        return not self.blocked[j * self.nx + i]

    def nearest_free(self, point: Sequence[float], limit_m: float = 12.0
                     ) -> Optional[Tuple[int, int]]:
        """The free cell closest to ``point`` (ring search), or None."""
        ci, cj = self.cell_of(point)
        if not self.blocked[cj * self.nx + ci]:
            return (ci, cj)
        best, best_d = None, float("inf")
        rings = int(limit_m / self.cell) + 1
        for ring in range(1, rings + 1):
            for dj in range(-ring, ring + 1):
                for di in range(-ring, ring + 1):
                    if max(abs(di), abs(dj)) != ring:
                        continue
                    i, j = ci + di, cj + dj
                    if 0 <= i < self.nx and 0 <= j < self.ny and not self.blocked[j * self.nx + i]:
                        d = di * di + dj * dj
                        if d < best_d:
                            best, best_d = (i, j), d
            if best is not None and ring * ring >= best_d:
                return best
        return best

    def segment_free(self, a: Sequence[float], b: Sequence[float],
                     hard: bool = False) -> bool:
        """True when the straight segment a-b crosses no blocked cell
        (``hard``: no cell where the body itself would touch something)."""
        if hard:
            length = math.hypot(b[0] - a[0], b[1] - a[1])
            steps = max(1, int(length / (self.cell * 0.5)))
            for k in range(steps + 1):
                t = k / steps
                i, j = self.cell_of((a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t))
                if self.hard[j * self.nx + i]:
                    return False
            return True
        length = math.hypot(b[0] - a[0], b[1] - a[1])
        steps = max(1, int(length / (self.cell * 0.5)))
        for k in range(steps + 1):
            t = k / steps
            if not self.free((a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t)):
                return False
        return True

    # ---------------------------------------------------------------- plan --
    def plan(self, start: Sequence[float], goal: Sequence[float],
             avoid: Sequence[Sequence[float]] = ()) -> Dict[str, Any]:
        """A drivable polyline from ``start`` to (as near as possible to) ``goal``.

        ``avoid`` is ``[(x, y, radius_m), ...]``: things that are in the way NOW
        but are not part of the farm -- other vehicles where they stand.  They
        are kept clear of for this one plan and leave the map untouched.

        ``{"ok": bool, "points": [[x, y], ...], "length_m": float,
           "goal_offset_m": float, "reason": str|None}``.  ``points`` begins at
        ``start`` itself.  When the goal lies inside an obstacle's clearance the
        route ends at the nearest free spot and ``goal_offset_m`` says how far
        short that is; the caller decides whether that counts as arriving.
        """
        if avoid:
            import copy                                         # noqa: PLC0415
            clone = copy.copy(self)
            clone.blocked = bytearray(self.blocked)
            for x, y, radius in avoid:
                reach = float(radius) + self.clearance
                clone._stamp_box(float(x), float(y), reach, reach, 0.0, round_corners=reach)
            return clone.plan(start, goal)
        start = (float(start[0]), float(start[1]))
        goal = (float(goal[0]), float(goal[1]))
        if self.segment_free(start, goal):
            return {"ok": True, "points": [list(start), list(goal)],
                    "length_m": round(math.hypot(goal[0] - start[0], goal[1] - start[1]), 2),
                    "goal_offset_m": 0.0, "reason": None}
        a = self.nearest_free(start)
        b = self.nearest_free(goal)
        if a is None or b is None:
            return {"ok": False, "points": [list(start)], "length_m": 0.0,
                    "goal_offset_m": None, "reason": "no free ground near the start or the goal"}
        cells = self._astar(a, b)
        if cells is None:
            return {"ok": False, "points": [list(start)], "length_m": 0.0,
                    "goal_offset_m": None, "reason": "no route: the goal is enclosed"}
        end = goal if self.free(goal) else self.centre(b)
        middle = [self.centre(c) for c in cells]
        if not self.free(start):
            # Standing a little off the middle of a lane: join it over a few
            # metres instead of turning sideways onto it.  And never "join" a
            # lane through the vines that are in between.
            join = [k for k, p in enumerate(middle)
                    if math.hypot(p[0] - start[0], p[1] - start[1]) <= JOIN_M
                    and self.segment_free(start, p, hard=True)]
            if join:
                middle = middle[join[-1]:]
        raw = [start] + middle + [end]
        points = self._taut(raw)
        length = sum(math.hypot(points[k + 1][0] - points[k][0], points[k + 1][1] - points[k][1])
                     for k in range(len(points) - 1))
        return {"ok": True, "points": [[round(p[0], 2), round(p[1], 2)] for p in points],
                "length_m": round(length, 2),
                "goal_offset_m": round(math.hypot(goal[0] - end[0], goal[1] - end[1]), 2),
                "reason": None}

    def _astar(self, a: Tuple[int, int], b: Tuple[int, int]) -> Optional[List[Tuple[int, int]]]:
        nx, ny, blocked = self.nx, self.ny, self.blocked
        start, goal = a[1] * nx + a[0], b[1] * nx + b[0]
        if start == goal:
            return [a]
        gi, gj = b
        sqrt2 = math.sqrt(2.0)

        def h(i: int, j: int) -> float:
            dx, dy = abs(i - gi), abs(j - gj)
            return (dx + dy) + (sqrt2 - 2.0) * min(dx, dy)

        open_heap: List[Tuple[float, int, int]] = [(h(*a), 0, start)]
        cost = {start: 0.0}
        came: Dict[int, int] = {}
        closed = set()
        counter = 0
        moves = ((1, 0, 1.0), (-1, 0, 1.0), (0, 1, 1.0), (0, -1, 1.0),
                 (1, 1, sqrt2), (1, -1, sqrt2), (-1, 1, sqrt2), (-1, -1, sqrt2))
        while open_heap:
            _f, _n, node = heapq.heappop(open_heap)
            if node == goal:
                out = [node]
                while node in came:
                    node = came[node]
                    out.append(node)
                out.reverse()
                return [(n % nx, n // nx) for n in out]
            if node in closed:
                continue
            closed.add(node)
            i, j = node % nx, node // nx
            base = cost[node]
            for di, dj, step in moves:
                ni, nj = i + di, j + dj
                if not (0 <= ni < nx and 0 <= nj < ny):
                    continue
                nxt = nj * nx + ni
                if blocked[nxt] or nxt in closed:
                    continue
                if di and dj and (blocked[j * nx + ni] or blocked[nj * nx + i]):
                    continue                      # never cut a corner
                g = base + step
                if g < cost.get(nxt, float("inf")):
                    cost[nxt] = g
                    came[nxt] = node
                    counter += 1
                    heapq.heappush(open_heap, (g + h(ni, nj), counter, nxt))
        return None

    def _taut(self, points: List[Point]) -> List[Point]:
        """Drop every waypoint the vehicle can see past."""
        out = [points[0]]
        anchor = 0
        while anchor < len(points) - 1:
            reach = anchor + 1
            lo, hi = anchor + 1, len(points) - 1
            # The furthest visible point: visibility along a grid path is not
            # strictly monotonic, so probe from the far end but give up early.
            probe = hi
            while probe > lo:
                if self.segment_free(points[anchor], points[probe]):
                    reach = probe
                    break
                probe = lo + (probe - lo) // 2 if probe - lo > 8 else probe - 1
            else:
                reach = lo
            # Extend greedily from the found reach.
            while reach < hi and self.segment_free(points[anchor], points[reach + 1]):
                reach += 1
            out.append(points[reach])
            anchor = reach
        return out


def route_length(points: Sequence[Sequence[float]]) -> float:
    return sum(math.hypot(points[k + 1][0] - points[k][0], points[k + 1][1] - points[k][1])
               for k in range(len(points) - 1))


__all__ = ["RouteMap", "route_length"]
