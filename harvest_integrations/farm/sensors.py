"""Onboard camera mounts of the simulated orchard vehicle: one manifest.

Every renderer -- Browser 3D, the offline dataset renderer, Isaac Sim -- reads
its camera poses and intrinsics from here, so "front_rgb" is the same camera
in all of them.

THESE ARE SIMULATION ESTIMATES, NOT A CALIBRATION.  No measured or factory
calibration of a real ZETRABOT camera exists in this repository.  The mounts
were placed on HARVEST's own approximate vehicle mesh (``farm/assets.py``):
the front camera where the mesh has its stereo pair on the low hoop, the rear
camera on the sensor bar of the tall hoop, the hitch camera on the rear deck
rail.  They can be overridden per profile (``integrations.sensors.mounts``),
and a recording stores the manifest it was made with.

Conventions
-----------
* Vehicle (body) frame: metres, +x forward, +y left, +z up, origin on the
  ground under the centre of the wheelbase (``farm/vehicle.py``).
* ``translation_m``: the camera's optical centre in the body frame.
* ``yaw_deg``: viewing direction about +z, 0 = forward, positive to the left
  (180 = straight back).  ``pitch_deg``: positive up, negative down.
  ``roll_deg``: about the viewing axis; 0 keeps the image upright.
* Camera (optical) frame, OpenCV style: +x right, +y down, +z along the view.
  ``rotation_body_from_camera`` is the 3x3 matrix whose columns are those axes
  in the body frame; ``quaternion_body_from_camera`` is the same, (w, x, y, z).
* Pinhole intrinsics, no distortion: ``fx = fy = (width / 2) / tan(hfov / 2)``,
  principal point at the image centre, pixel (0, 0) top-left.
"""
from __future__ import annotations

import copy
import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

SCHEMA = "harvest-sensor-manifest/1"
#: Changes whenever a default mount below changes.
CALIBRATION_VERSION = "sim-estimate-2026.12-1"
CALIBRATION_BASIS = ("Nominal mounts on the approximate vehicle mesh. Simulation estimate; "
                     "not a measured or factory calibration.")

#: id -> mount.  ``training`` mounts are fixed: viewers may not move them.
MOUNTS: Dict[str, Dict[str, Any]] = {
    "front_rgb": {
        "label": "Front RGB", "purpose": "Looks along the forward axis, down the vine row.",
        "translation_m": [1.24, 0.0, 1.94], "yaw_deg": 0.0, "pitch_deg": -8.0, "roll_deg": 0.0,
        "width_px": 640, "height_px": 480, "hfov_deg": 90.0,
        "near_m": 0.05, "far_m": 400.0, "training": True,
    },
    "rear_rgb": {
        "label": "Rear RGB", "purpose": "Looks back over the deck at the drawbar, hitch and trailer.",
        "translation_m": [0.16, 0.0, 2.22], "yaw_deg": 180.0, "pitch_deg": -32.0, "roll_deg": 0.0,
        "width_px": 640, "height_px": 480, "hfov_deg": 100.0,
        "near_m": 0.05, "far_m": 400.0, "training": True,
    },
    "hitch_cam": {
        "label": "Hitch close-up", "purpose": "Inspection view of the tow pin and drawbar eye.",
        "translation_m": [-1.27, 0.32, 1.24], "yaw_deg": 205.0, "pitch_deg": -47.0, "roll_deg": 0.0,
        "width_px": 640, "height_px": 480, "hfov_deg": 100.0,
        "near_m": 0.05, "far_m": 150.0, "training": False,
    },
}
_OVERRIDABLE = ("translation_m", "yaw_deg", "pitch_deg", "roll_deg", "width_px", "height_px",
                "hfov_deg", "near_m", "far_m")

Matrix = List[List[float]]


def rotation_body_from_camera(yaw_deg: float, pitch_deg: float, roll_deg: float = 0.0) -> Matrix:
    """Columns: the camera's right, down and forward axes in the body frame."""
    yaw, pitch, roll = (math.radians(v) for v in (yaw_deg, pitch_deg, roll_deg))
    forward = (math.cos(pitch) * math.cos(yaw), math.cos(pitch) * math.sin(yaw), math.sin(pitch))
    right0 = (math.sin(yaw), -math.cos(yaw), 0.0)
    down0 = (forward[1] * right0[2] - forward[2] * right0[1],
             forward[2] * right0[0] - forward[0] * right0[2],
             forward[0] * right0[1] - forward[1] * right0[0])
    c, s = math.cos(roll), math.sin(roll)
    right = tuple(c * right0[k] + s * down0[k] for k in range(3))
    down = tuple(-s * right0[k] + c * down0[k] for k in range(3))
    return [[right[k], down[k], forward[k]] for k in range(3)]


def quaternion_from_matrix(m: Matrix) -> Tuple[float, float, float, float]:
    """(w, x, y, z) of a rotation matrix."""
    trace = m[0][0] + m[1][1] + m[2][2]
    if trace > 0.0:
        s = math.sqrt(trace + 1.0) * 2.0
        return (0.25 * s, (m[2][1] - m[1][2]) / s, (m[0][2] - m[2][0]) / s, (m[1][0] - m[0][1]) / s)
    i = max(range(3), key=lambda k: m[k][k])
    j, k = (i + 1) % 3, (i + 2) % 3
    s = math.sqrt(1.0 + m[i][i] - m[j][j] - m[k][k]) * 2.0
    q = [0.0, 0.0, 0.0, 0.0]
    q[0] = (m[k][j] - m[j][k]) / s
    q[1 + i] = 0.25 * s
    q[1 + j] = (m[j][i] + m[i][j]) / s
    q[1 + k] = (m[k][i] + m[i][k]) / s
    return (q[0], q[1], q[2], q[3])


def intrinsics(width_px: int, height_px: int, hfov_deg: float) -> Dict[str, float]:
    fx = (width_px / 2.0) / math.tan(math.radians(hfov_deg) / 2.0)
    return {"fx": round(fx, 4), "fy": round(fx, 4), "cx": width_px / 2.0, "cy": height_px / 2.0,
            "vfov_deg": round(math.degrees(2.0 * math.atan((height_px / 2.0) / fx)), 4),
            "model": "pinhole", "distortion": [0.0, 0.0, 0.0, 0.0, 0.0]}


def manifest(cfg: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """The mounts with everything derived from them.  ``cfg`` is a HARVEST
    config; ``integrations.sensors.mounts.<id>`` may override a mount's pose,
    image size, field of view or clipping planes (the result then says so)."""
    overrides = (((cfg or {}).get("integrations") or {}).get("sensors") or {}).get("mounts") or {}
    mounts: Dict[str, Any] = {}
    changed: List[str] = []
    for mount_id, base in MOUNTS.items():
        mount = copy.deepcopy(base)
        extra = overrides.get(mount_id) if isinstance(overrides, dict) else None
        if isinstance(extra, dict):
            for key in _OVERRIDABLE:
                if key in extra:
                    mount[key] = extra[key]
                    changed.append(f"{mount_id}.{key}")
        rotation = rotation_body_from_camera(mount["yaw_deg"], mount["pitch_deg"], mount["roll_deg"])
        mount["rotation_body_from_camera"] = [[round(v, 6) for v in row] for row in rotation]
        mount["quaternion_body_from_camera"] = [round(v, 6) for v in quaternion_from_matrix(rotation)]
        mount["intrinsics"] = intrinsics(mount["width_px"], mount["height_px"], mount["hfov_deg"])
        mount["id"] = mount_id
        mounts[mount_id] = mount
    version = CALIBRATION_VERSION + ("+profile-overrides" if changed else "")
    return {
        "schema": SCHEMA, "calibration_version": version, "basis": CALIBRATION_BASIS,
        "overridden": changed,
        "frames": {
            "body": "metres; +x forward, +y left, +z up; origin on the ground under the "
                    "centre of the wheelbase",
            "camera": "OpenCV optical frame: +x right, +y down, +z along the view",
            "angles": "yaw about +z from forward, positive left; pitch positive up; degrees",
            "quaternion": "(w, x, y, z), body from camera",
            "pixels": "origin top-left, u right, v down",
        },
        "mounts": mounts,
        "order": list(MOUNTS),
    }


def camera_pose(mount: Dict[str, Any], pose: Sequence[float], heading_deg: float
                ) -> Dict[str, Any]:
    """World pose of a mounted camera for a chassis at ``pose`` (x, y) with
    ``heading_deg``: ``{"position": [x, y, z], "forward": [...], "up": [...],
    "right": [...]}`` in the world frame (Z up)."""
    rad = math.radians(heading_deg)
    c, s = math.cos(rad), math.sin(rad)

    def world(v: Sequence[float]) -> List[float]:
        return [c * v[0] - s * v[1], s * v[0] + c * v[1], v[2]]

    t = world(mount["translation_m"])
    r = mount.get("rotation_body_from_camera") or rotation_body_from_camera(
        mount["yaw_deg"], mount["pitch_deg"], mount.get("roll_deg", 0.0))
    right, down, forward = ([r[k][axis] for k in range(3)] for axis in range(3))
    return {"position": [pose[0] + t[0], pose[1] + t[1], t[2]],
            "forward": world(forward), "right": world(right),
            "up": [-v for v in world(down)]}


def project(mount: Dict[str, Any], pose: Sequence[float], heading_deg: float,
            point: Sequence[float]) -> Optional[Tuple[float, float, float]]:
    """Pixel (u, v) and depth of a world point, or None when it is behind the
    camera.  Used by tests and by the dataset validator's calibration check."""
    cam = camera_pose(mount, pose, heading_deg)
    d = [point[k] - cam["position"][k] for k in range(3)]
    z = sum(d[k] * cam["forward"][k] for k in range(3))
    if z <= 1e-6:
        return None
    x = sum(d[k] * cam["right"][k] for k in range(3))
    y = -sum(d[k] * cam["up"][k] for k in range(3))
    k = mount.get("intrinsics") or intrinsics(mount["width_px"], mount["height_px"], mount["hfov_deg"])
    return (k["cx"] + k["fx"] * x / z, k["cy"] + k["fy"] * y / z, z)


__all__ = ["CALIBRATION_BASIS", "CALIBRATION_VERSION", "MOUNTS", "SCHEMA", "camera_pose",
           "intrinsics", "manifest", "project", "quaternion_from_matrix",
           "rotation_body_from_camera"]
