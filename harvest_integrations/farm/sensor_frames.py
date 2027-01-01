"""The onboard cameras as ROS 2 knows them: frame names, fixed transforms, CameraInfo.

One place, read by Isaac Sim's publisher (``simulators/isaac/ros_cameras.py``),
by the description of a tractor's sensors (``dds/describe.py``) and by the
tests.  The numbers are those of ``farm/sensors.py``: simulation estimates, not
a calibration.  Nothing is measured here.

Frames (REP 103 and REP 105).  On ROS 2 every one of them carries the tractor's
name in front (``tractor_1/base_link``):

* ``base_link`` -- on the ground under the centre of the wheelbase; x forward,
  y left, z up.  The body frame of ``farm/vehicle.py`` and of the mounts.
* ``camera_<name>_link`` -- at the optical centre; x along the view, y to the
  left of the picture, z up in the picture.
* ``camera_<name>_optical_frame`` -- the same point; z along the view, x to the
  right of the picture, y down.  Images and CameraInfo are given in this frame.

Quaternions are (x, y, z, w), as ROS 2 messages write them.  ``farm/sensors.py``
writes (w, x, y, z); ``optical_in_base`` is the same rotation in the other
order, and a test holds the two together.

Standard library only.
"""
from __future__ import annotations

import math
from typing import Any, Callable, Dict, List, Sequence, Tuple

from . import sensors

Vector = Tuple[float, float, float]
Quaternion = Tuple[float, float, float, float]          # (x, y, z, w)
Pose = Tuple[Vector, Quaternion]

#: name on ROS 2 (``camera/<name>/image_raw``) -> mount in ``farm/sensors.py``.
CAMERAS: Dict[str, str] = {"front": "front_rgb", "rear": "rear_rgb"}
BASE_FRAME = "base_link"
IDENTITY: Quaternion = (0.0, 0.0, 0.0, 1.0)
#: The optical frame in its camera link: the fixed turn every ROS camera has.
OPTICAL_IN_LINK: Quaternion = (-0.5, 0.5, -0.5, 0.5)
DISTORTION_MODEL = "plumb_bob"


def link_frame(camera: str) -> str:
    return f"camera_{camera}_link"


def optical_frame(camera: str) -> str:
    return f"camera_{camera}_optical_frame"


# --------------------------------------------------------------------------- #
#  Rotations
# --------------------------------------------------------------------------- #
def multiply(a: Sequence[float], b: Sequence[float]) -> Quaternion:
    """``a`` then, inside it, ``b``: the rotation of a child's child."""
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return (aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
            aw * bw - ax * bx - ay * by - az * bz)


def conjugate(q: Sequence[float]) -> Quaternion:
    return (-q[0], -q[1], -q[2], q[3])


def normalised(q: Sequence[float]) -> Quaternion:
    length = math.sqrt(sum(v * v for v in q)) or 1.0
    return (q[0] / length, q[1] / length, q[2] / length, q[3] / length)


def rotate(q: Sequence[float], v: Sequence[float]) -> Vector:
    """``v``, given in the frame ``q`` describes, in that frame's parent."""
    x, y, z, w = q
    # v + 2 w (u x v) + 2 u x (u x v), u = (x, y, z)
    cx, cy, cz = y * v[2] - z * v[1], z * v[0] - x * v[2], x * v[1] - y * v[0]
    return (v[0] + 2.0 * (w * cx + y * cz - z * cy),
            v[1] + 2.0 * (w * cy + z * cx - x * cz),
            v[2] + 2.0 * (w * cz + x * cy - y * cx))


def from_matrix(m: Sequence[Sequence[float]]) -> Quaternion:
    """(x, y, z, w) of a rotation matrix whose COLUMNS are the child's axes."""
    w, x, y, z = sensors.quaternion_from_matrix([list(row) for row in m])
    return normalised((x, y, z, w))


def from_wxyz(q: Sequence[float]) -> Quaternion:
    return normalised((q[1], q[2], q[3], q[0]))


def angle_deg(a: Sequence[float], b: Sequence[float]) -> float:
    """How far two orientations are apart, 0 to 180 degrees."""
    dot = abs(sum(x * y for x, y in zip(normalised(a), normalised(b))))
    return math.degrees(2.0 * math.acos(max(-1.0, min(1.0, dot))))


def compose(parent: Pose, child: Pose) -> Pose:
    """The pose of a child's child in the parent's parent."""
    moved = rotate(parent[1], child[0])
    return ((parent[0][0] + moved[0], parent[0][1] + moved[1], parent[0][2] + moved[2]),
            normalised(multiply(parent[1], child[1])))


def distance(a: Sequence[float], b: Sequence[float]) -> float:
    return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))


# --------------------------------------------------------------------------- #
#  The mounts
# --------------------------------------------------------------------------- #
def link_in_base(mount: Dict[str, Any], scale: float = 1.0) -> Pose:
    """``base_link`` -> ``camera_<name>_link``.

    ``scale``: a simulator whose vehicle is the modelled one made larger or
    smaller (Isaac Sim's proxy) has its cameras further out or further in by
    the same factor.  Directions are not scaled.
    """
    r = mount.get("rotation_body_from_camera") or sensors.rotation_body_from_camera(
        mount["yaw_deg"], mount["pitch_deg"], mount.get("roll_deg", 0.0))
    # Columns of r: the picture's right, down and the view, in the body frame.
    # The link's axes are the view, the picture's left and its up.
    axes = [[r[k][2], -r[k][0], -r[k][1]] for k in range(3)]
    t = mount["translation_m"]
    return ((t[0] * scale, t[1] * scale, t[2] * scale), from_matrix(axes))


def optical_in_base(mount: Dict[str, Any], scale: float = 1.0) -> Pose:
    """``base_link`` -> ``camera_<name>_optical_frame``, through the link."""
    return compose(link_in_base(mount, scale), ((0.0, 0.0, 0.0), OPTICAL_IN_LINK))


def camera_info(mount: Dict[str, Any]) -> Dict[str, Any]:
    """The fields of ``sensor_msgs/CameraInfo`` for a mount: a pinhole without
    distortion, so the rectified picture is the picture (R = 1, P = [K 0])."""
    k = mount.get("intrinsics") or sensors.intrinsics(
        mount["width_px"], mount["height_px"], mount["hfov_deg"])
    fx, fy, cx, cy = float(k["fx"]), float(k["fy"]), float(k["cx"]), float(k["cy"])
    return {"width": int(mount["width_px"]), "height": int(mount["height_px"]),
            "distortion_model": DISTORTION_MODEL, "d": [0.0, 0.0, 0.0, 0.0, 0.0],
            "k": [fx, 0.0, cx, 0.0, fy, cy, 0.0, 0.0, 1.0],
            "r": [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
            "p": [fx, 0.0, cx, 0.0, 0.0, fy, cy, 0.0, 0.0, 0.0, 1.0, 0.0]}


def fixed_transforms(manifest: Dict[str, Any], frame: Callable[[str], str],
                     scale: float = 1.0) -> List[Dict[str, Any]]:
    """The transforms of one tractor's cameras that never change:
    ``[{"parent", "child", "translation", "rotation"}, ...]``.
    ``frame`` puts the tractor's name in front of a frame."""
    out: List[Dict[str, Any]] = []
    for camera, mount_id in CAMERAS.items():
        mount = manifest["mounts"].get(mount_id)
        if mount is None:
            continue
        translation, rotation = link_in_base(mount, scale)
        out.append({"parent": frame(BASE_FRAME), "child": frame(link_frame(camera)),
                    "translation": list(translation), "rotation": list(rotation)})
        out.append({"parent": frame(link_frame(camera)), "child": frame(optical_frame(camera)),
                    "translation": [0.0, 0.0, 0.0], "rotation": list(OPTICAL_IN_LINK)})
    return out


__all__ = ["BASE_FRAME", "CAMERAS", "DISTORTION_MODEL", "IDENTITY", "OPTICAL_IN_LINK", "Pose",
           "Quaternion", "Vector", "angle_deg", "camera_info", "compose", "conjugate", "distance",
           "fixed_transforms", "from_matrix", "from_wxyz", "link_frame", "link_in_base",
           "multiply", "normalised", "optical_frame", "optical_in_base", "rotate"]
