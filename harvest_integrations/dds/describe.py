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
plan, no trailer, or a camera nobody subscribes to) or ``not_published`` with
the reason.

CAMERAS are described from what the running engine SAYS about them
(``sensor_streams``), never from what an engine could do.  Isaac Sim publishes
them on demand from its own ROS 2 node: ``idle`` until a program subscribes,
then ``publishing``, with the frame the picture is given in and the network the
topic is on -- which is Isaac Sim's, not necessarily this description's.  An
engine without a renderer has no picture: ``not_published``, and why.  The
mount and the optics are the configured ones in every case.

A description is sent when it changes and every ``EVERY_S`` seconds.
Standard library only.
"""
from __future__ import annotations

import time
import uuid
from typing import Any, Callable, Dict, List, Optional, Tuple

from .. import sensor_streams
from ..farm import sensor_frames, sensors
from . import manifest
from .observations import dump, wire_bytes

SCHEMA = "harvest-sensors/1"
EVERY_S = 30.0
PUBLISHING, IDLE, NOT_PUBLISHED = "publishing", "idle", "not_published"
#: part of the topic name -> mount in farm/sensors.py
CAMERAS = {"camera/front": "front_rgb", "camera/rear": "rear_rgb"}
ON_DEMAND = ("On demand: the simulator renders this camera, and sends pictures, only while a "
             "program subscribes to the image topic.")
NO_SUCH_CAMERA = "The running simulator has no such camera on this tractor."
_WHY_NOT = {
    sensor_streams.REFUSED: "More cameras are subscribed than this simulator renders at a time "
                            "(HARVEST_ISAAC_ROS_CAMERA_STREAMS).",
    sensor_streams.FAILED: "The simulator could not render this camera.",
}
#: HARVEST_DDS_SCOPE of the publishing process -> who can subscribe.
_REACH = {"loopback": "programs on the computer that runs the simulator",
          "lan": "every machine on the network with this ROS domain",
          "project": "containers on HARVEST's own Docker network"}


def camera_state(report: Optional[Dict[str, Any]], tractor: Optional[str], camera: str,
                 base_frame: str) -> Dict[str, Any]:
    """Whether one camera is on ROS 2 now, from the engine's own account
    (``report``, in the form of ``sensor_streams``; None: no engine says
    anything).  Only what stays the same from one second to the next: a
    description is sent again whenever it changes."""
    if not report:
        return {"state": NOT_PUBLISHED,
                "reason": sensor_streams.REASONS[sensor_streams.NOT_SAID]}
    if not report.get("available"):
        return {"state": NOT_PUBLISHED,
                "reason": report.get("detail") or sensor_streams.REASONS[sensor_streams.NOT_SAID]}
    stream = ((report.get("streams") or {}).get(tractor or "") or {}).get(camera)
    if stream is None:
        return {"state": NOT_PUBLISHED, "reason": NO_SUCH_CAMERA}
    if stream["state"] in _WHY_NOT:
        return {"state": NOT_PUBLISHED, "reason": _WHY_NOT[stream["state"]]}
    network = report.get("network") or {}
    prefix = base_frame.rsplit("/", 1)[0] + "/" if "/" in base_frame else ""
    return {
        "state": PUBLISHING if stream["state"] == sensor_streams.PUBLISHING else IDLE,
        "mode": report.get("mode"), "note": ON_DEMAND,
        "frame": prefix + sensor_frames.optical_frame(camera),
        "expected_hz": report.get("rate_hz"), "encoding": report.get("encoding"),
        "qos": report.get("qos"),
        "stamp": "the engine's step the picture shows (the same as its CameraInfo and TF)",
        # The topic is on the SIMULATOR's ROS 2 network, which need not be the
        # one this description travels on.
        "published_by": network.get("where"),
        "network": {"domain_id": network.get("domain_id"), "scope": network.get("scope"),
                    "reach": _REACH.get(network.get("scope") or "")}}


def cameras(topic: Callable[[str], str], base_frame: str,
            config: Optional[Dict[str, Any]] = None,
            report: Optional[Dict[str, Any]] = None,
            tractor: Optional[str] = None) -> List[Dict[str, Any]]:
    """The onboard cameras: where they sit, what they see, and whether the
    running engine has them on ROS 2 (:func:`camera_state`)."""
    calibration = sensors.manifest(config)
    out = []
    for name, mount_id in CAMERAS.items():
        mount = calibration["mounts"][mount_id]
        out.append({
            "name": name, "kind": "rgb_camera", "topic": topic(f"{name}/image_raw"),
            "type": "sensor_msgs/msg/Image", "info_topic": topic(f"{name}/camera_info"),
            **camera_state(report, tractor, name.rsplit("/", 1)[-1], base_frame),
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


__all__ = ["CAMERAS", "Descriptions", "EVERY_S", "IDLE", "NOT_PUBLISHED", "NO_SUCH_CAMERA",
           "ON_DEMAND", "PUBLISHING", "SCHEMA", "camera_state", "cameras"]
