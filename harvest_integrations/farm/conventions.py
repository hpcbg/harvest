"""Units, axes and angles for the HARVEST farm model -- the one definition.

World frame (HARVEST config, every simulator, OpenUSD, MJCF):

* metres, kilograms, seconds;
* right-handed, **Z up**; ``x`` grows east, ``y`` grows north, origin at the
  south-west corner of the configured field (HARVEST's ``location: {x, y}``);
* **heading** is degrees counter-clockwise from +x, seen from above
  (0 = east, 90 = north), range (-180, 180];
* quaternions are ``(w, x, y, z)``, a heading being a rotation about +z.

Browser frame (WebGL, Y up, right-handed): ``(X, Y, Z) = (x, z, -y)``.  A
heading ``h`` becomes a rotation of ``+h`` about the browser's +Y.  A naive
``(x, z, y)`` mapping mirrors the farm, which is why this lives in one module
and ``tests/test_farm_layout.py`` checks it on an asymmetric layout.

2D map (canvas, y down): ``(u, v) = (x, -y)`` scaled; north stays up.
"""
from __future__ import annotations

import math
from typing import Sequence, Tuple

SCHEMA = "harvest-farm-layout/1"

FRAME = {
    "units": "m",
    "handedness": "right",
    "up_axis": "Z",
    "x": "east", "y": "north",
    "origin": "south-west corner of the configured field",
    "heading": "degrees counter-clockwise from +x, seen from above",
    "quaternion": "(w, x, y, z)",
    "browser": "(X, Y, Z) = (x, z, -y); heading h is a rotation of +h about +Y",
    "map2d": "(u, v) = (x, -y); north up",
}


def wrap_deg(angle: float) -> float:
    """Wrap to (-180, 180]."""
    wrapped = (float(angle) + 180.0) % 360.0 - 180.0
    return 180.0 if wrapped == -180.0 else wrapped


def heading_deg(dx: float, dy: float) -> float:
    return math.degrees(math.atan2(dy, dx))


def quat_from_heading(heading: float) -> Tuple[float, float, float, float]:
    half = math.radians(heading) / 2.0
    return (math.cos(half), 0.0, 0.0, math.sin(half))


def heading_from_quat(q: Sequence[float]) -> float:
    w, x, y, z = (float(v) for v in q)
    return math.degrees(math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z)))


def to_browser(point: Sequence[float]) -> Tuple[float, float, float]:
    """World (x, y[, z]) -> browser (X, Y, Z)."""
    z = float(point[2]) if len(point) > 2 else 0.0
    return (float(point[0]), z, -float(point[1]))


def from_browser(point: Sequence[float]) -> Tuple[float, float, float]:
    return (float(point[0]), -float(point[2]), float(point[1]))


def forward(heading: float) -> Tuple[float, float]:
    rad = math.radians(heading)
    return (math.cos(rad), math.sin(rad))


def left(heading: float) -> Tuple[float, float]:
    rad = math.radians(heading)
    return (-math.sin(rad), math.cos(rad))


def local_to_world(origin: Sequence[float], heading: float,
                   local: Sequence[float]) -> Tuple[float, float]:
    """A point given as (forward, left) of a posed body, in world x, y."""
    fx, fy = forward(heading)
    lx, ly = left(heading)
    return (origin[0] + fx * local[0] + lx * local[1],
            origin[1] + fy * local[0] + ly * local[1])
