"""What a tractor has on ROS 2, told to the broker in one short text.

Images, poses and joint angles stay on ROS 2: they are many and large, and a
context broker is not made for them.  What belongs in the broker is that they
EXIST: which topic carries them, of which type, in which frame, how often, and
whether anything is being sent now.  A program that finds the tractor in Orion-LD
then knows where to subscribe.

    {"schema": "harvest-sensors/1", "stream": "...", "seq": 3, "sent_at": ...,
     "asset": "tractor_1", "domain_id": 42, "rmw": "rmw_fastrtps_cpp",
     "streams": [
       {"name": "odom", "topic": "/harvest/tractors/tractor_1/odom",
        "type": "nav_msgs/msg/Odometry", "frame": "tractor_1/odom",
        "child_frame": "tractor_1/base_link", "expected_hz": 5.0,
        "qos": "reliable, volatile", "state": "publishing"}, ...]}

``state`` is ``publishing``, ``idle`` (nothing to say now: no simulation, no
plan, no trailer) or ``not_published`` with the reason.  A camera that no engine
publishes on ROS 2 yet is described as exactly that, with its mount and optics.

A description is sent when it changes and every ``EVERY_S`` seconds.
Standard library only.
"""
from __future__ import annotations

import time
import uuid
from typing import Any, Callable, Dict, List, Optional, Tuple

from ..farm import sensors
from . import manifest
from .observations import dump, wire_bytes

SCHEMA = "harvest-sensors/1"
EVERY_S = 30.0
PUBLISHING, IDLE, NOT_PUBLISHED = "publishing", "idle", "not_published"
NO_CAMERA_TOPIC = ("The browser view and the data-set recorder render this camera. "
                   "No engine publishes its images on ROS 2 in this release.")
#: part of the topic name -> mount in farm/sensors.py
CAMERAS = {"camera/front": "front_rgb", "camera/rear": "rear_rgb"}


def cameras(topic: Callable[[str], str], base_frame: str,
            config: Optional[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
    """The onboard cameras: where they sit and what they see."""
    calibration = sensors.manifest(config)
    out = []
    for name, mount_id in CAMERAS.items():
        mount = calibration["mounts"][mount_id]
        out.append({
            "name": name, "kind": "rgb_camera", "topic": topic(f"{name}/image_raw"),
            "type": "sensor_msgs/msg/Image", "info_topic": topic(f"{name}/camera_info"),
            "state": NOT_PUBLISHED, "reason": NO_CAMERA_TOPIC,
            "image": {"width_px": mount["width_px"], "height_px": mount["height_px"],
                      "hfov_deg": mount["hfov_deg"], "model": mount["intrinsics"]["model"]},
            "mount": {"parent": base_frame, "translation_m": list(mount["translation_m"]),
                      "rotation_wxyz": mount["quaternion_body_from_camera"]},
            "calibration": calibration["calibration_version"]})
    return out


class Descriptions:
    """One per publishing node: numbers the texts and says when one is due."""

    def __init__(self, stream: Optional[str] = None, now: Callable[[], float] = time.time,
                 **facts: Any):
        self.stream, self._now, self.facts = stream or uuid.uuid4().hex, now, facts
        self.sent = 0
        self._seq: Dict[str, int] = {}
        self._last: Dict[str, Tuple[List[Dict[str, Any]], float]] = {}

    def due(self, tractor: str, streams: List[Dict[str, Any]]) -> Optional[str]:
        now = self._now()
        before, at = self._last.get(tractor, (None, float("-inf")))
        if streams == before and now - at < EVERY_S:
            return None
        self._last[tractor] = (streams, now)
        seq = self._seq[tractor] = self._seq.get(tractor, 0) + 1
        text = dump({"schema": SCHEMA, "stream": self.stream, "seq": seq,
                     "sent_at": round(now, 3), "asset": tractor, **self.facts,
                     "streams": streams})
        if wire_bytes(text) > manifest.MAX_TEXT:
            return None
        self.sent += 1
        return text


__all__ = ["CAMERAS", "Descriptions", "EVERY_S", "IDLE", "NOT_PUBLISHED", "NO_CAMERA_TOPIC",
           "PUBLISHING", "SCHEMA", "cameras"]
