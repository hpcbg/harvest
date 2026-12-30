"""A small software rasteriser: onboard camera frames with no GPU and no OpenGL.

It draws the SAME packaged farm (``farm/assets/farm_assets.glb``, the layout's
instances and ground surfaces) through the SAME pinhole mounts
(``farm/sensors.py``) as the other renderers, from recorded engine states.
Everything is numpy on the CPU: triangles are projected with the mount's
intrinsics, clipped at the near plane, filled with a z-buffer and shaded with
one sun and an ambient term.

What it is: a deterministic, dependency-light renderer for research data and
tests.  What it is not: photorealistic.  There are no shadows, no textures
(ground surfaces are flat colours), no anti-aliasing beyond optional
supersampling, no lens model.  A recording names this renderer explicitly so
its frames are never mistaken for Isaac Sim's RTX output or for the browser's
WebGL view.

Frames contain the scene only: no labels, rings, routes, task discs or other
observer aids exist in this renderer at all.
"""
from __future__ import annotations

import json
import math
import struct
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from harvest_integrations.farm import inventory, sensors
from harvest_integrations.farm.vehicle import IMPLEMENTS, TRAILER, VEHICLE

RENDERER_ID = "harvest-software-rasterizer/1"
ASSET_DIR = Path(__file__).resolve().parents[1] / "farm" / "assets"
SUN = np.array([-0.45, 0.35, 0.82])                # towards the sun, world (Z up)
SUN = SUN / np.linalg.norm(SUN)
AMBIENT, DIFFUSE = 0.52, 0.58
SKY_TOP, SKY_HORIZON = np.array([111, 163, 216.0]), np.array([230, 238, 230.0])
FOG_COLOUR, FOG_START, FOG_END = np.array([207, 223, 230.0]), 220.0, 1400.0
GROUND = {"meadow": (85, 121, 63), "lane": (98, 139, 72), "vine_strip": (106, 86, 56),
          "track": (179, 166, 140), "yard": (165, 160, 146), "bay": (139, 135, 123),
          "drain": (72, 101, 77)}
APRON = (88, 122, 69)
#: Level of detail by distance from the camera (m): full, medium, far.
LOD_NEAR_M, LOD_MID_M = 28.0, 75.0
CULL_BEYOND_M = 260.0                              # small scenery is dropped past this


def load_assets(directory: Path = ASSET_DIR) -> Dict[str, Any]:
    """``{"manifest": {...}, "parts": {name: (verts Nx3, tris Mx3, colours Mx3)}}``
    in HARVEST's frame (Z up); the GLB stores (X, Y, Z) = (x, z, -y)."""
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    raw = (directory / manifest["glb"]["file"]).read_bytes()
    if struct.unpack_from("<I", raw, 0)[0] != 0x46546C67:
        raise ValueError("not a GLB file")
    json_len = struct.unpack_from("<I", raw, 12)[0]
    doc = json.loads(raw[20:20 + json_len].decode("utf-8"))
    base = 20 + json_len + 8
    materials = manifest.get("materials") or {}

    def view(index: int, dtype: Any, width: int) -> np.ndarray:
        acc = doc["accessors"][index]
        bv = doc["bufferViews"][acc["bufferView"]]
        start = base + bv.get("byteOffset", 0) + acc.get("byteOffset", 0)
        return np.frombuffer(raw, dtype=dtype, count=acc["count"] * width, offset=start).reshape(-1, width)

    parts: Dict[str, Any] = {}
    for node in doc["nodes"]:
        verts, tris, colours, offset = [], [], [], 0
        for prim in doc["meshes"][node["mesh"]]["primitives"]:
            p = view(prim["attributes"]["POSITION"], np.float32, 3).astype(np.float64)
            acc = doc["accessors"][prim["indices"]]
            idx = view(prim["indices"], np.uint16 if acc["componentType"] == 5123 else np.uint32, 1)
            idx = idx.reshape(-1, 3).astype(np.int64)
            name = doc["materials"][prim["material"]]["name"]
            colour = np.array((materials.get(name) or {}).get("color", (0.6, 0.6, 0.6))) * 255.0
            verts.append(np.stack([p[:, 0], -p[:, 2], p[:, 1]], axis=1))
            tris.append(idx + offset)
            colours.append(np.repeat(colour[None, :], len(idx), axis=0))
            offset += len(p)
        if verts:
            parts[node["name"]] = (np.concatenate(verts), np.concatenate(tris), np.concatenate(colours))
    return {"manifest": manifest, "parts": parts}


def _rot_z(deg: float) -> np.ndarray:
    r = math.radians(deg)
    c, s = math.cos(r), math.sin(r)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


class SoftwareRenderer:
    """Renders mounts for one farm layout.  Build once, call ``render`` per frame."""

    def __init__(self, layout: Dict[str, Any], *, assets: Optional[Dict[str, Any]] = None,
                 scale: float = 1.0, supersample: int = 1) -> None:
        self.assets = assets or load_assets()
        self.layout = layout
        self.scale = float(scale)
        self.supersample = max(1, int(supersample))
        self.manifest = self.assets["manifest"]
        self._static = self._collect_static(layout)
        self._ground = self._collect_ground(layout)

    # ------------------------------------------------------------- the scene --
    def _collect_static(self, layout: Dict[str, Any]) -> List[Dict[str, Any]]:
        lods = self.manifest.get("lods") or {}
        variants = self.manifest.get("variants") or {}
        out = []
        for asset, items in inventory.instances(layout).items():
            if not items:
                continue
            levels = lods.get(asset) or [asset]
            first = variants.get(asset) or [levels[0]]
            pos = np.array([i["pos"] for i in items], dtype=np.float64)
            out.append({"asset": asset, "pos": pos,
                        "yaw": np.array([i["yaw_deg"] for i in items], dtype=np.float64),
                        "scale": np.array([i["scale"] for i in items], dtype=np.float64),
                        "variant": np.array([i.get("variant", 0) for i in items], dtype=np.int64),
                        "levels": levels, "first": first, "lod": asset in lods})
        return out

    def _collect_ground(self, layout: Dict[str, Any]) -> Tuple[np.ndarray, np.ndarray]:
        tris, colours = [], []

        def quad(x0: float, y0: float, x1: float, y1: float, z: float, colour: Sequence[float],
                 cell: float) -> None:
            nx = max(1, int(math.ceil((x1 - x0) / cell)))
            ny = max(1, int(math.ceil((y1 - y0) / cell)))
            xs, ys = np.linspace(x0, x1, nx + 1), np.linspace(y0, y1, ny + 1)
            for i in range(nx):
                for j in range(ny):
                    a, b = (xs[i], ys[j], z), (xs[i + 1], ys[j], z)
                    c, d = (xs[i + 1], ys[j + 1], z), (xs[i], ys[j + 1], z)
                    tris.extend([(a, b, c), (a, c, d)])
                    colours.extend([colour, colour])

        x0, y0, x1, y1 = layout["bounds"]
        quad(x0 - 600, y0 - 600, x1 + 600, y1 + 600, -0.03, APRON, 150.0)
        for surface in sorted(inventory.surfaces(layout), key=lambda s: s["z"]):
            rect = surface["rect"]
            quad(rect[0], rect[1], rect[2], rect[3], surface["z"],
                 GROUND.get(surface["kind"], (120, 120, 120)), 12.0)
        return np.array(tris, dtype=np.float64), np.array(colours, dtype=np.float64)

    def _part(self, name: str) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
        return self.assets["parts"].get(name)

    def _dynamic(self, state: Dict[str, Any]) -> List[Tuple[np.ndarray, np.ndarray]]:
        """World triangles of every vehicle in ``state`` (``{"tractors": {id:
        {"pose", "heading_deg", "implement", "trailer"}}}``)."""
        out = []
        V = self.manifest["vehicle"]
        for row in (state.get("tractors") or {}).values():
            pose, heading = row["pose"], float(row.get("heading_deg") or 0.0)
            rot = _rot_z(heading)
            origin = np.array([pose[0], pose[1], 0.0])

            def add(name: str, local: Sequence[float] = (0.0, 0.0, 0.0), rot_=rot, origin_=origin) -> None:
                part = self._part(name)
                if part is None:
                    return
                verts, tris, colours = part
                world = (verts + np.asarray(local)) @ rot_.T + origin_
                out.append((world[tris], colours))

            add("zetrabot")
            for wheel in V["wheels"]:
                add("zetrabot_wheel_lod1", wheel["pos"])
            implement = row.get("implement")
            mount = (IMPLEMENTS.get(implement or "") or {}).get("mount")
            if mount == "deck":
                add(f"implement_{implement}", (-0.1, 0.0, V["deck_height_m"]))
            elif mount == "rear":
                add(f"implement_{implement}", (V["hitch_rear_local"][0], 0.0, V["hitch_rear_local"][2]))
            trailer = row.get("trailer") or {}
            if mount == "towed" and trailer.get("attachment") == "attached" \
                    and trailer.get("yaw_deg") is not None:
                add("hitch_pin", TRAILER["tow_pin_local"])
                pin = np.array([pose[0], pose[1], 0.0]) + rot @ np.array(
                    [TRAILER["tow_pin_local"][0], TRAILER["tow_pin_local"][1], 0.0])
                trot = _rot_z(float(trailer["yaw_deg"]))
                add("implement_trailer", (0.0, 0.0, V["hitch_rear_local"][2]), trot, pin)
                for side in (1, -1):
                    add("trailer_wheel", (TRAILER["axle_local"][0], side * TRAILER["track_m"] / 2,
                                          TRAILER["axle_local"][2]), trot, pin)
        return out

    def _static_tris(self, eye: np.ndarray, forward: np.ndarray, cos_half: float
                     ) -> List[Tuple[np.ndarray, np.ndarray]]:
        out = []
        for group in self._static:
            delta = group["pos"] - eye
            dist = np.linalg.norm(delta, axis=1)
            # in front of the camera (with a wide margin for big assets), not too far
            ahead = (delta @ forward) > -12.0
            near = dist < (CULL_BEYOND_M if group["lod"] else 900.0)
            cone = (delta @ forward) >= dist * cos_half - 14.0
            keep = ahead & near & cone
            if not keep.any():
                continue
            if group["lod"]:
                level = np.where(dist < LOD_NEAR_M, 0, np.where(dist < LOD_MID_M, 1, 2))
                level = np.minimum(level, len(group["levels"]) - 1)
            else:
                level = np.zeros(len(dist), dtype=np.int64)
            names = np.empty(len(dist), dtype=object)
            for k in range(len(group["levels"])):
                names[level == k] = group["levels"][k]
            if group["lod"] and len(group["first"]) > 1:
                first = level == 0
                for v, name in enumerate(group["first"]):
                    names[first & (group["variant"] % len(group["first"]) == v)] = name
            for name in set(names[keep]):
                part = self._part(name)
                if part is None:
                    continue
                verts, tris, colours = part
                chosen = np.nonzero(keep & (names == name))[0]
                yaw = np.radians(group["yaw"][chosen])
                c, s = np.cos(yaw), np.sin(yaw)
                scaled = verts[None, :, :] * group["scale"][chosen][:, None, :]
                world = np.empty_like(scaled)
                world[:, :, 0] = scaled[:, :, 0] * c[:, None] - scaled[:, :, 1] * s[:, None]
                world[:, :, 1] = scaled[:, :, 0] * s[:, None] + scaled[:, :, 1] * c[:, None]
                world[:, :, 2] = scaled[:, :, 2]
                world += group["pos"][chosen][:, None, :]
                out.append((world[:, tris, :].reshape(-1, 3, 3),
                            np.tile(colours, (len(chosen), 1))))
        return out

    # --------------------------------------------------------------- render --
    def render(self, mount: Dict[str, Any], state: Dict[str, Any], tractor_id: str) -> np.ndarray:
        """One RGB frame (``uint8``, H x W x 3) through ``mount`` of ``tractor_id``."""
        row = state["tractors"][tractor_id]
        cam = sensors.camera_pose(mount, row["pose"], float(row.get("heading_deg") or 0.0))
        k = mount["intrinsics"]
        ss = self.supersample
        width = max(8, int(round(mount["width_px"] * self.scale)))
        height = max(8, int(round(mount["height_px"] * self.scale)))
        W, H = width * ss, height * ss
        f = k["fx"] * self.scale * ss
        cx, cy = k["cx"] * self.scale * ss, k["cy"] * self.scale * ss
        eye = np.array(cam["position"])
        right, up, forward = (np.array(cam[key]) for key in ("right", "up", "forward"))
        basis = np.stack([right, -up, forward])                 # world -> camera (x right, y down, z fwd)
        half_diag = math.atan(math.hypot(W / 2.0, H / 2.0) / f)
        batches = [self._ground] + self._static_tris(eye, forward, math.cos(half_diag)) \
            + self._dynamic(state)
        tris = np.concatenate([b[0] for b in batches])
        colours = np.concatenate([b[1] for b in batches])
        # shade per triangle, in the world
        normal = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
        length = np.linalg.norm(normal, axis=1)
        ok = length > 1e-12
        tris, colours, normal = tris[ok], colours[ok], normal[ok] / length[ok][:, None]
        lit = AMBIENT + DIFFUSE * np.abs(normal @ SUN)           # two-sided: leaves and thin panels
        colours = np.clip(colours * lit[:, None], 0, 255)
        cam_tris = (tris - eye) @ basis.T
        cam_tris, colours = _clip_near(cam_tris, colours, float(mount["near_m"]))
        far = cam_tris[:, :, 2].min(axis=1) < float(mount["far_m"])
        cam_tris, colours = cam_tris[far], colours[far]
        z = cam_tris[:, :, 2]
        u = cx + f * cam_tris[:, :, 0] / z
        v = cy + f * cam_tris[:, :, 1] / z
        image = _rasterise(u, v, z, colours, W, H)
        if ss > 1:
            image = image.reshape(height, ss, width, ss, 3).mean(axis=(1, 3))
        return np.clip(image, 0, 255).astype(np.uint8)


def _clip_near(tris: np.ndarray, colours: np.ndarray, near: float) -> Tuple[np.ndarray, np.ndarray]:
    """Clip camera-space triangles against z = near."""
    inside = tris[:, :, 2] >= near
    count = inside.sum(axis=1)
    out_t, out_c = [tris[count == 3]], [colours[count == 3]]
    for want in (1, 2):
        sel = np.nonzero(count == want)[0]
        if not len(sel):
            continue
        t, ins = tris[sel], inside[sel]
        # rotate each triangle so the odd vertex (the one inside / the one outside) comes first
        odd = np.argmax(ins if want == 1 else ~ins, axis=1)
        order = (odd[:, None] + np.arange(3)[None, :]) % 3
        t = np.take_along_axis(t, order[:, :, None], axis=1)
        a, b, c = t[:, 0], t[:, 1], t[:, 2]

        def cut(p: np.ndarray, q: np.ndarray) -> np.ndarray:
            w = ((near - p[:, 2]) / (q[:, 2] - p[:, 2]))[:, None]
            return p + (q - p) * w

        ab, ac = cut(a, b), cut(a, c)
        if want == 1:                                   # a inside: one smaller triangle
            out_t.append(np.stack([a, ab, ac], axis=1))
            out_c.append(colours[sel])
        else:                                           # a outside: a quad b, c, ac, ab
            out_t.append(np.stack([ab, b, c], axis=1))
            out_t.append(np.stack([ab, c, ac], axis=1))
            out_c.extend([colours[sel], colours[sel]])
    return np.concatenate(out_t), np.concatenate(out_c)


def _rasterise(u: np.ndarray, v: np.ndarray, z: np.ndarray, colours: np.ndarray,
               W: int, H: int) -> np.ndarray:
    """Fill triangles with a z-buffer.  Small triangles are processed in
    batches of equal padded size; the few large ones one at a time."""
    x0 = np.clip(np.floor(u.min(axis=1)).astype(np.int64), 0, W - 1)
    x1 = np.clip(np.ceil(u.max(axis=1)).astype(np.int64), 0, W - 1)
    y0 = np.clip(np.floor(v.min(axis=1)).astype(np.int64), 0, H - 1)
    y1 = np.clip(np.ceil(v.max(axis=1)).astype(np.int64), 0, H - 1)
    seen = (u.max(axis=1) >= 0) & (u.min(axis=1) <= W - 1) & (v.max(axis=1) >= 0) & (v.min(axis=1) <= H - 1)
    area = (u[:, 1] - u[:, 0]) * (v[:, 2] - v[:, 0]) - (u[:, 2] - u[:, 0]) * (v[:, 1] - v[:, 0])
    seen &= np.abs(area) > 1e-9
    idx = np.nonzero(seen)[0]
    depth = np.full(W * H, np.inf)
    owner = np.full(W * H, -1, dtype=np.int64)
    inv_z = 1.0 / z
    size = np.maximum(x1 - x0, y1 - y0)[idx] + 1
    for lo, hi in ((0, 4), (4, 8), (8, 16), (16, 32), (32, 64)):
        group = idx[(size > lo) & (size <= hi)]
        for start in range(0, len(group), 20000):
            _fill(group[start:start + 20000], hi, u, v, inv_z, area, x0, y0, x1, y1, W, H, depth, owner)
    for t in idx[size > 64]:
        _fill(np.array([t]), int(max(x1[t] - x0[t], y1[t] - y0[t]) + 1), u, v, inv_z, area,
              x0, y0, x1, y1, W, H, depth, owner)
    image = np.empty((H, W, 3))
    rows = np.linspace(0.0, 1.0, H)[:, None]
    image[:] = (SKY_TOP * (1 - np.clip(rows * 1.8, 0, 1)) + SKY_HORIZON * np.clip(rows * 1.8, 0, 1))[:, None, :]
    flat = image.reshape(-1, 3)
    hit = owner >= 0
    fog = np.clip((depth[hit] - FOG_START) / (FOG_END - FOG_START), 0.0, 0.85)[:, None]
    flat[hit] = colours[owner[hit]] * (1 - fog) + FOG_COLOUR * fog
    return image


def _fill(group: np.ndarray, pad: int, u, v, inv_z, area, x0, y0, x1, y1, W: int, H: int,
          depth: np.ndarray, owner: np.ndarray) -> None:
    if not len(group):
        return
    px = x0[group][:, None, None] + np.arange(pad)[None, None, :]
    py = y0[group][:, None, None] + np.arange(pad)[None, :, None]
    fx, fy = px + 0.5, py + 0.5
    ua, ub, uc = (u[group, k][:, None, None] for k in range(3))
    va, vb, vc = (v[group, k][:, None, None] for k in range(3))
    ar = area[group][:, None, None]
    w0 = ((ub - fx) * (vc - fy) - (uc - fx) * (vb - fy)) / ar
    w1 = ((uc - fx) * (va - fy) - (ua - fx) * (vc - fy)) / ar
    w2 = 1.0 - w0 - w1
    inside = (w0 >= 0) & (w1 >= 0) & (w2 >= 0) & (px <= x1[group][:, None, None]) \
        & (py <= y1[group][:, None, None]) & (px < W) & (py < H)
    if not inside.any():
        return
    iz = w0 * inv_z[group, 0][:, None, None] + w1 * inv_z[group, 1][:, None, None] \
        + w2 * inv_z[group, 2][:, None, None]
    which = np.broadcast_to(group[:, None, None], inside.shape)[inside]
    pixel = (py * W + px)[inside] if px.shape == inside.shape else \
        (np.broadcast_to(py, inside.shape) * W + np.broadcast_to(px, inside.shape))[inside]
    z = 1.0 / iz[inside]
    order = np.lexsort((z, pixel))                       # nearest fragment first, per pixel
    pixel, z, which = pixel[order], z[order], which[order]
    first = np.ones(len(pixel), dtype=bool)
    first[1:] = pixel[1:] != pixel[:-1]
    pixel, z, which = pixel[first], z[first], which[first]
    closer = z < depth[pixel]
    depth[pixel[closer]] = z[closer]
    owner[pixel[closer]] = which[closer]


__all__ = ["RENDERER_ID", "SoftwareRenderer", "load_assets"]
