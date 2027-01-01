"""What a simulation engine says about its camera topics on ROS 2.

One short document, in the one form every side passes on: the engine's report
of its progress (``POST /api/tasks/progress``, key ``sensors``), the state the
dashboard serves (``GET /api/simulator/state``), the description of a tractor's
sensors that goes to the broker (``dds/describe.py``) and Diagnostics::

    {"schema": "harvest-ros-cameras/1",
     "available": true,                 # does this engine publish camera images at all?
     "reason": null, "detail": "...",   # if it does not: a code and a sentence
     "mode": "on_demand", "rate_hz": 5.0, "encoding": "rgb8",
     "qos": "reliable, volatile, keep last 1", "tf": "full",
     "network": {"domain_id": "42", "scope": "loopback", "where": "..."},
     "streams": {"tractor_1": {"front": {"state": "publishing", "subscribers": 1,
                                         "rate_hz": 5.0, "last_stamp_unix": 1798771946.1},
                               "rear": {"state": "idle", ...}}},
     "rendering": 1, "sync": "reference_time",
     "tf_check": {"frames": 120, "max_m": 0.00001, "max_deg": 0.0002, "outside": 0,
                  "withheld": 0, "tolerance_m": 0.005, "tolerance_deg": 0.05}}

``tf_check`` is the engine's own comparison of every picture's frame with the
camera its renderer used: the largest difference among the pictures it sent,
how many frames it ``withheld`` because they were outside the tolerance (a frame
joined to the step before or after its own is far outside it; rounding is far
inside), and how many it sent ``outside`` the tolerance all the same.

It holds states and counts.  Never a picture: those stay on ROS 2.

AN ENGINE THAT RENDERS NOTHING SAYS SO.  Lightweight and MuJoCo compute motion
on the processor; there is no camera image in them to publish, and their
capabilities state that (``available: false``, ``reason: "no_renderer"``)
instead of leaving a reader to guess from a missing topic.

What arrives over HTTP is cut down to the known keys, to bounded sizes and to
finite numbers (``checked``) before it is kept or served again.

Standard library only.
"""
from __future__ import annotations

import math
from typing import Any, Dict, Optional

SCHEMA = "harvest-ros-cameras/1"
KEY = "ros_cameras"                      # under "sensors" in a progress report

# Why an engine publishes no camera images.
NO_RENDERER, SWITCHED_OFF, NOT_STARTED, NOT_SAID = (
    "no_renderer", "switched_off", "not_started", "not_said")
REASONS = {
    NO_RENDERER: "This engine computes motion on the processor and renders nothing: there is "
                 "no camera image to publish. Isaac Sim publishes camera images on ROS 2.",
    SWITCHED_OFF: "The camera topics are switched off in this simulator "
                  "(HARVEST_ISAAC_ROS_CAMERAS=0).",
    NOT_STARTED: "The simulator could not start its camera topics.",
    NOT_SAID: "The running simulator says nothing about camera topics.",
}
# The states of one camera of one tractor.
PUBLISHING, STARTING, IDLE, REFUSED, FAILED = (
    "publishing", "starting", "idle", "refused", "failed")
STATES = (PUBLISHING, STARTING, IDLE, REFUSED, FAILED)
SYNC = ("reference_time", "newest_step", "mixed")

_MAX_TRACTORS, _MAX_CAMERAS, _MAX_TEXT = 64, 4, 240


def unavailable(reason: str, detail: Optional[str] = None) -> Dict[str, Any]:
    return {"schema": SCHEMA, "available": False, "reason": reason,
            "detail": (detail or REASONS.get(reason) or reason)[:_MAX_TEXT]}


def _text(value: Any, limit: int = _MAX_TEXT) -> Optional[str]:
    return value[:limit] if isinstance(value, str) and value else None


def _number(value: Any, low: float = 0.0, high: float = 1e12) -> Optional[float]:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    value = float(value)
    return value if math.isfinite(value) and low <= value <= high else None


def _count(value: Any, high: int = 10 ** 9) -> Optional[int]:
    number = _number(value, 0.0, float(high))
    return None if number is None else int(number)


def checked(value: Any) -> Optional[Dict[str, Any]]:
    """A document of the form above, reduced to what is known and bounded.
    None when it is no such document."""
    if not isinstance(value, dict) or not isinstance(value.get("available"), bool):
        return None
    if not value["available"]:
        reason = _text(value.get("reason"), 40) or NOT_SAID
        return unavailable(reason, _text(value.get("detail")))
    out: Dict[str, Any] = {"schema": SCHEMA, "available": True, "reason": None, "detail": None}
    for key in ("mode", "encoding", "qos", "tf"):
        out[key] = _text(value.get(key), 60)
    out["rate_hz"] = _number(value.get("rate_hz"), 0.0, 1000.0)
    network = value.get("network") if isinstance(value.get("network"), dict) else {}
    out["network"] = {key: _text(str(network[key]), 80) for key in ("domain_id", "scope", "rmw",
                                                                    "where") if key in network}
    streams: Dict[str, Dict[str, Any]] = {}
    given = value.get("streams") if isinstance(value.get("streams"), dict) else {}
    for tractor in list(given)[:_MAX_TRACTORS]:
        cameras = given[tractor]
        if not isinstance(tractor, str) or not isinstance(cameras, dict):
            continue
        row: Dict[str, Any] = {}
        for camera in list(cameras)[:_MAX_CAMERAS]:
            stream = cameras[camera]
            if not isinstance(camera, str) or not isinstance(stream, dict) \
                    or stream.get("state") not in STATES:
                continue
            row[camera[:40]] = {"state": stream["state"],
                                "subscribers": _count(stream.get("subscribers"), 10 ** 6),
                                "rate_hz": _number(stream.get("rate_hz"), 0.0, 1000.0),
                                "last_stamp_unix": _number(stream.get("last_stamp_unix"))}
        if row:
            streams[tractor[:120]] = row
    out["streams"] = streams
    out["rendering"] = _count(value.get("rendering"), 10 ** 4)
    out["sync"] = value.get("sync") if value.get("sync") in SYNC else None
    check = value.get("tf_check") if isinstance(value.get("tf_check"), dict) else {}
    out["tf_check"] = {"frames": _count(check.get("frames")),
                       "max_m": _number(check.get("max_m"), 0.0, 1e6),
                       "max_deg": _number(check.get("max_deg"), 0.0, 360.0),
                       "outside": _count(check.get("outside")),
                       "withheld": _count(check.get("withheld")),
                       "tolerance_m": _number(check.get("tolerance_m"), 0.0, 1e6),
                       "tolerance_deg": _number(check.get("tolerance_deg"), 0.0, 360.0)}
    return out


def from_isaac(report: Any) -> Optional[Dict[str, Any]]:
    """Isaac Sim's own account (``simulators/isaac/ros_cameras.py`` ``stats``)
    in the form above.  None when the simulator gave none."""
    if not isinstance(report, dict) or "enabled" not in report:
        return None
    if not report.get("enabled"):
        reason = _text(report.get("reason")) or ""
        code = NOT_STARTED if reason.startswith("not started") else SWITCHED_OFF
        if report.get("available") is False and report.get("code") == NO_RENDERER:
            code = NO_RENDERER                      # the stand-in: it moves points
        detail = REASONS[code] if code != NOT_STARTED else f"{REASONS[code]} ({reason})"
        return unavailable(code, detail)
    sync = report.get("sync") if isinstance(report.get("sync"), dict) else {}
    check = report.get("tf_check") if isinstance(report.get("tf_check"), dict) else {}
    return checked({
        "available": True, "mode": report.get("mode"), "rate_hz": report.get("rate_hz"),
        "encoding": report.get("encoding"), "qos": report.get("qos"), "tf": report.get("tf"),
        "network": report.get("network"), "streams": report.get("streams"),
        "rendering": report.get("rendering"), "sync": sync.get("mode"),
        "tf_check": {"frames": check.get("frames"),
                     "max_m": (check.get("metres") or {}).get("max"),
                     "max_deg": (check.get("degrees") or {}).get("max"),
                     "outside": check.get("outside"), "withheld": check.get("withheld"),
                     "tolerance_m": (check.get("tolerance") or {}).get("metres"),
                     "tolerance_deg": (check.get("tolerance") or {}).get("degrees")}})


def of_report(payload: Any) -> Optional[Dict[str, Any]]:
    """The camera part of an engine's progress report, checked."""
    sensors = payload.get("sensors") if isinstance(payload, dict) else None
    return checked(sensors.get(KEY)) if isinstance(sensors, dict) else None


def summary(document: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """For Diagnostics: how many cameras there are, are subscribed and sent."""
    if not document or not document.get("available"):
        return {"available": False if document else None,
                "reason": (document or {}).get("reason"),
                "detail": (document or {}).get("detail") or None}
    streams = [stream for cameras in (document.get("streams") or {}).values()
               for stream in cameras.values()]
    return {"available": True, "reason": None, "detail": None,
            "mode": document.get("mode"), "rate_hz": document.get("rate_hz"),
            "network": document.get("network") or {},
            "cameras": len(streams),
            "publishing": sum(1 for s in streams if s["state"] == PUBLISHING),
            "subscribed": sum(1 for s in streams if (s.get("subscribers") or 0) > 0),
            "refused": sum(1 for s in streams if s["state"] == REFUSED),
            "failed": sum(1 for s in streams if s["state"] == FAILED),
            "sync": document.get("sync"), "tf_check": document.get("tf_check") or {}}


__all__ = ["FAILED", "IDLE", "KEY", "NOT_SAID", "NOT_STARTED", "NO_RENDERER", "PUBLISHING",
           "REASONS", "REFUSED", "SCHEMA", "STARTING", "STATES", "SWITCHED_OFF", "SYNC", "checked",
           "from_isaac", "of_report", "summary", "unavailable"]
