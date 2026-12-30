"""Small procedural-mesh toolkit for the farm assets.

Pure Python on purpose: the assets are original geometry generated from code
(no downloaded models, no textures to license), and building them needs
nothing beyond the standard library.

Frame: the HARVEST frame (metres, Z up; a vehicle faces +x, +y is its left).
The exporters convert to each consumer's own axes.

A :class:`Mesh` is a set of parts keyed by material name.  Every part is a
plain triangle soup with per-vertex normals -- flat-shaded unless the
primitive asks for smooth normals.
"""
from __future__ import annotations

import math
import random
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

Vec = Tuple[float, float, float]


# --------------------------------------------------------------------------- #
#  Vectors and transforms
# --------------------------------------------------------------------------- #
def v_add(a: Vec, b: Vec) -> Vec:
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])


def v_sub(a: Vec, b: Vec) -> Vec:
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def v_scale(a: Vec, k: float) -> Vec:
    return (a[0] * k, a[1] * k, a[2] * k)


def v_cross(a: Vec, b: Vec) -> Vec:
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])


def v_len(a: Vec) -> float:
    return math.sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2])


def v_norm(a: Vec) -> Vec:
    n = v_len(a)
    return (0.0, 0.0, 1.0) if n < 1e-12 else (a[0] / n, a[1] / n, a[2] / n)


class Xf:
    """Rotation (3x3, row-major) + translation."""

    __slots__ = ("r", "t")

    def __init__(self, r=None, t: Vec = (0.0, 0.0, 0.0)):
        self.r = r or ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))
        self.t = t

    @staticmethod
    def move(x: float = 0.0, y: float = 0.0, z: float = 0.0) -> "Xf":
        return Xf(t=(x, y, z))

    @staticmethod
    def rot(axis: str, deg: float) -> "Xf":
        c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
        if axis == "x":
            return Xf(((1, 0, 0), (0, c, -s), (0, s, c)))
        if axis == "y":
            return Xf(((c, 0, s), (0, 1, 0), (-s, 0, c)))
        return Xf(((c, -s, 0), (s, c, 0), (0, 0, 1)))

    def apply(self, p: Vec) -> Vec:
        r = self.r
        return (r[0][0] * p[0] + r[0][1] * p[1] + r[0][2] * p[2] + self.t[0],
                r[1][0] * p[0] + r[1][1] * p[1] + r[1][2] * p[2] + self.t[1],
                r[2][0] * p[0] + r[2][1] * p[1] + r[2][2] * p[2] + self.t[2])

    def __mul__(self, other: "Xf") -> "Xf":
        """``(a * b).apply(p) == a.apply(b.apply(p))``."""
        a, b = self.r, other.r
        r = tuple(tuple(sum(a[i][k] * b[k][j] for k in range(3)) for j in range(3))
                  for i in range(3))
        return Xf(r, self.apply(other.t))


IDENT = Xf()


def at(x: float = 0.0, y: float = 0.0, z: float = 0.0, *, rx: float = 0.0, ry: float = 0.0,
       rz: float = 0.0) -> Xf:
    """Translate, after rotating about x, then y, then z (degrees)."""
    xf = Xf.move(x, y, z)
    if rz:
        xf = xf * Xf.rot("z", rz)
    if ry:
        xf = xf * Xf.rot("y", ry)
    if rx:
        xf = xf * Xf.rot("x", rx)
    return xf


# --------------------------------------------------------------------------- #
#  Mesh
# --------------------------------------------------------------------------- #
class Mesh:
    def __init__(self) -> None:
        self.parts: Dict[str, Dict[str, list]] = {}

    def _part(self, material: str) -> Dict[str, list]:
        return self.parts.setdefault(material, {"p": [], "n": [], "i": []})

    def add(self, material: str, verts: Sequence[Vec], tris: Sequence[Tuple[int, int, int]],
            xf: Xf = IDENT, smooth: bool = False) -> "Mesh":
        part = self._part(material)
        pts = [xf.apply(v) for v in verts]
        if smooth:
            normals = [[0.0, 0.0, 0.0] for _ in pts]
            for a, b, c in tris:
                n = v_cross(v_sub(pts[b], pts[a]), v_sub(pts[c], pts[a]))
                for k in (a, b, c):
                    normals[k][0] += n[0]
                    normals[k][1] += n[1]
                    normals[k][2] += n[2]
            base = len(part["p"])
            part["p"].extend(pts)
            part["n"].extend(v_norm(tuple(n)) for n in normals)
            part["i"].extend((base + a, base + b, base + c) for a, b, c in tris)
        else:
            for a, b, c in tris:
                n = v_norm(v_cross(v_sub(pts[b], pts[a]), v_sub(pts[c], pts[a])))
                base = len(part["p"])
                part["p"].extend((pts[a], pts[b], pts[c]))
                part["n"].extend((n, n, n))
                part["i"].append((base, base + 1, base + 2))
        return self

    def merge(self, other: "Mesh", xf: Xf = IDENT) -> "Mesh":
        for material, src in other.parts.items():
            part = self._part(material)
            base = len(part["p"])
            part["p"].extend(xf.apply(p) for p in src["p"])
            rot = Xf(xf.r)
            part["n"].extend(v_norm(rot.apply(n)) for n in src["n"])
            part["i"].extend((base + a, base + b, base + c) for a, b, c in src["i"])
        return self

    def triangles(self) -> int:
        return sum(len(p["i"]) for p in self.parts.values())

    def vertices(self) -> int:
        return sum(len(p["p"]) for p in self.parts.values())

    def bounds(self) -> Tuple[Vec, Vec]:
        pts = [p for part in self.parts.values() for p in part["p"]]
        if not pts:
            return (0.0, 0.0, 0.0), (0.0, 0.0, 0.0)
        return (tuple(min(p[k] for p in pts) for k in range(3)),
                tuple(max(p[k] for p in pts) for k in range(3)))

    # ---- primitives ---------------------------------------------------------
    def box(self, material: str, size: Vec, xf: Xf = IDENT, taper: float = 1.0) -> "Mesh":
        """Box centred on its transform; ``taper`` scales the top face in x/y."""
        hx, hy, hz = size[0] / 2, size[1] / 2, size[2] / 2
        t = taper
        v = [(-hx, -hy, -hz), (hx, -hy, -hz), (hx, hy, -hz), (-hx, hy, -hz),
             (-hx * t, -hy * t, hz), (hx * t, -hy * t, hz), (hx * t, hy * t, hz),
             (-hx * t, hy * t, hz)]
        q = [(0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)]
        tris = [t3 for a, b, c, d in q for t3 in ((a, b, c), (a, c, d))]
        return self.add(material, v, tris, xf)

    def cyl(self, material: str, radius: float, height: float, xf: Xf = IDENT, seg: int = 12,
            top: Optional[float] = None, caps: bool = True, smooth: bool = True) -> "Mesh":
        """Cylinder (or frustum) along local z, centred on its transform."""
        r1 = radius if top is None else top
        h = height / 2
        ring0 = [(radius * math.cos(2 * math.pi * k / seg), radius * math.sin(2 * math.pi * k / seg), -h)
                 for k in range(seg)]
        ring1 = [(r1 * math.cos(2 * math.pi * k / seg), r1 * math.sin(2 * math.pi * k / seg), h)
                 for k in range(seg)]
        verts = ring0 + ring1
        tris = []
        for k in range(seg):
            a, b = k, (k + 1) % seg
            tris += [(a, b, seg + b), (a, seg + b, seg + a)]
        self.add(material, verts, tris, xf, smooth=smooth)
        if caps:
            cap = [(0.0, 0.0, -h)] + ring0
            self.add(material, cap, [(0, (k + 1) % seg + 1, k + 1) for k in range(seg)], xf)
            cap = [(0.0, 0.0, h)] + ring1
            self.add(material, cap, [(0, k + 1, (k + 1) % seg + 1) for k in range(seg)], xf)
        return self

    def tube(self, material: str, path: Sequence[Vec], radius, xf: Xf = IDENT, seg: int = 6,
             smooth: bool = True) -> "Mesh":
        """A tube along a polyline; ``radius`` is a number or one per point."""
        radii = list(radius) if isinstance(radius, (list, tuple)) else [radius] * len(path)
        rings: List[List[Vec]] = []
        for k, p in enumerate(path):
            a = path[max(0, k - 1)]
            b = path[min(len(path) - 1, k + 1)]
            d = v_norm(v_sub(b, a))
            ref = (0.0, 0.0, 1.0) if abs(d[2]) < 0.9 else (1.0, 0.0, 0.0)
            u = v_norm(v_cross(d, ref))
            w = v_cross(d, u)
            rings.append([v_add(p, v_add(v_scale(u, radii[k] * math.cos(2 * math.pi * s / seg)),
                                         v_scale(w, radii[k] * math.sin(2 * math.pi * s / seg))))
                          for s in range(seg)])
        verts = [p for ring in rings for p in ring]
        tris = []
        for k in range(len(rings) - 1):
            for s in range(seg):
                a, b = k * seg + s, k * seg + (s + 1) % seg
                tris += [(a, b, b + seg), (a, b + seg, a + seg)]
        return self.add(material, verts, tris, xf, smooth=smooth)

    def blob(self, material: str, radii: Vec, xf: Xf = IDENT, detail: int = 1,
             noise: float = 0.0, rng: Optional[random.Random] = None,
             smooth: bool = False) -> "Mesh":
        """A lumpy ellipsoid (subdivided icosahedron): foliage, domes, fruit."""
        t = (1 + math.sqrt(5)) / 2
        verts = [v_norm(v) for v in ((-1, t, 0), (1, t, 0), (-1, -t, 0), (1, -t, 0), (0, -1, t),
                                     (0, 1, t), (0, -1, -t), (0, 1, -t), (t, 0, -1), (t, 0, 1),
                                     (-t, 0, -1), (-t, 0, 1))]
        tris = [(0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11), (1, 5, 9), (5, 11, 4),
                (11, 10, 2), (10, 7, 6), (7, 1, 8), (3, 9, 4), (3, 4, 2), (3, 2, 6), (3, 6, 8),
                (3, 8, 9), (4, 9, 5), (2, 4, 11), (6, 2, 10), (8, 6, 7), (9, 8, 1)]
        for _ in range(detail):
            cache: Dict[Tuple[int, int], int] = {}

            def mid(a: int, b: int) -> int:
                key = (min(a, b), max(a, b))
                if key not in cache:
                    verts.append(v_norm(v_scale(v_add(verts[a], verts[b]), 0.5)))
                    cache[key] = len(verts) - 1
                return cache[key]
            nxt = []
            for a, b, c in tris:
                ab, bc, ca = mid(a, b), mid(b, c), mid(c, a)
                nxt += [(a, ab, ca), (b, bc, ab), (c, ca, bc), (ab, bc, ca)]
            tris = nxt
        out = []
        for v in verts:
            k = 1.0 + (rng.uniform(-noise, noise) if (rng and noise) else 0.0)
            out.append((v[0] * radii[0] * k, v[1] * radii[1] * k, v[2] * radii[2] * k))
        return self.add(material, out, tris, xf, smooth=smooth)

    def quad(self, material: str, a: Vec, b: Vec, c: Vec, d: Vec, xf: Xf = IDENT,
             double: bool = False) -> "Mesh":
        tris = [(0, 1, 2), (0, 2, 3)] + ([(0, 2, 1), (0, 3, 2)] if double else [])
        return self.add(material, [a, b, c, d], tris, xf)

    def prism(self, material: str, outline: Sequence[Tuple[float, float]], length: float,
              xf: Xf = IDENT) -> "Mesh":
        """Extrude a convex (y, z) outline along local x, centred in x."""
        n = len(outline)
        h = length / 2
        verts = [(-h, y, z) for y, z in outline] + [(h, y, z) for y, z in outline]
        tris = []
        for k in range(n):
            a, b = k, (k + 1) % n
            tris += [(a, n + a, n + b), (a, n + b, b)]
        for k in range(1, n - 1):
            tris += [(0, k, k + 1), (n, n + k + 1, n + k)]
        return self.add(material, verts, tris, xf)


def frange(start: float, stop: float, count: int) -> Iterable[float]:
    if count <= 1:
        yield (start + stop) / 2
        return
    for k in range(count):
        yield start + (stop - start) * k / (count - 1)


__all__ = ["IDENT", "Mesh", "Xf", "at", "frange", "v_add", "v_cross", "v_len", "v_norm",
           "v_scale", "v_sub"]
