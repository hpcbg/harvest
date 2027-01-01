"""What the telemetry node publishes, worked out without ROS.

Plain functions and small classes over HARVEST's own documents, so that signs,
units, frames, time stamps and the counting of missed samples are tested on any
computer (``tests/test_ros_telemetry.py``); ``telemetry.py`` only copies the
results into messages.

TIME.  Three clocks exist and are never mixed:

* the ENGINE steps in real time and stamps each state with UTC (``state_ts``);
  that stamp goes into the header, not the moment a message was sent;
* the FARM clock runs up to 60 times faster.  It schedules work and energy, it
  is no sensor's clock, and it appears only as a named value in the diagnostics;
* nothing here publishes ``/clock``: subscribers keep ``use_sim_time`` false.

FRAMES (REP 103 / REP 105).  ``map`` (x east, y north, z up) -> ``<id>/odom``
(fixed, identical to map: a simulator has no drift) -> ``<id>/base_link`` (on
the ground under the centre of the wheelbase, x forward, y left) and, while one
exists, ``<id>/odom`` -> ``<id>/trailer_link`` (at the drawbar eye, x towards
the tractor).  The trailer hangs on ``odom`` and not on ``base_link`` because it
can stand uncoupled: a frame keeps ONE parent for its whole life.
"""
from __future__ import annotations

import math
from collections import deque
from typing import Any, Deque, Dict, Iterable, List, Optional, Sequence, Tuple

SCHEMA = "harvest-ros/1"

#: sensor_msgs/BatteryState constants (used without importing the message).
STATUS_UNKNOWN, STATUS_CHARGING, STATUS_DISCHARGING, STATUS_NOT_CHARGING, STATUS_FULL = range(5)
#: diagnostic_msgs/DiagnosticStatus levels.
OK, WARN, ERROR, STALE = 0, 1, 2, 3

#: A battery reading older than this is reported, not published.
BATTERY_MAX_AGE_S = 10.0

HITCH_JOINT = "trailer_hitch_joint"
WHEEL_JOINTS = ("trailer_left_wheel_joint", "trailer_right_wheel_joint")

#: Why there is nothing to publish.
REASONS = {
    "starting": "The node has just started.",
    "api_unreachable": "The HARVEST server does not answer.",
    "no_session": "No simulation is running, so there is no motion to publish.",
    "stale": "The simulator has stopped reporting.",
}


def number(value: Any) -> Optional[float]:
    """A finite number, or None.  True and False are no measurements."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value) if math.isfinite(value) else None


def quaternion(yaw_rad: float) -> Tuple[float, float, float, float]:
    """(x, y, z, w) of a rotation about +z."""
    return (0.0, 0.0, math.sin(yaw_rad / 2.0), math.cos(yaw_rad / 2.0))


def wrap(angle_rad: float) -> float:
    """To (-pi, pi]."""
    wrapped = math.remainder(angle_rad, 2.0 * math.pi)
    return math.pi if wrapped == -math.pi else wrapped


class Rate:
    """Events per second over the last ``window_s`` seconds."""

    def __init__(self, window_s: float = 10.0):
        self.window_s, self.total, self.last = window_s, 0, None
        self._times: Deque[float] = deque()

    def tick(self, now: float) -> None:
        self.total, self.last = self.total + 1, now
        self._times.append(now)
        self._trim(now)

    def _trim(self, now: float) -> None:
        while self._times and now - self._times[0] > self.window_s:
            self._times.popleft()

    def hz(self, now: float) -> float:
        self._trim(now)
        if len(self._times) < 2:
            return 0.0
        return (len(self._times) - 1) / max(1e-6, now - self._times[0])


# --------------------------------------------------------------------------- #
#  Following the simulator's state
# --------------------------------------------------------------------------- #
class StateFollower:
    """Decides which state documents are new, and counts those never seen.

    HARVEST numbers every report it accepts from the engine.  A number that was
    skipped is a sample this node did not see; a repeated one is not published
    again, because a second message would claim a second measurement.
    """

    def __init__(self) -> None:
        self.session: Optional[str] = None
        self.engine: Optional[str] = None
        self.seq: Optional[int] = None
        self.accepted = self.missed = 0
        self.reason: Optional[str] = "starting"
        self.stamp: Optional[float] = None
        self.sessions = 0
        self._reported: Optional[float] = None
        self._poses: Dict[str, Tuple[float, float]] = {}

    def feed(self, document: Optional[Dict[str, Any]]) -> Optional[Dict[str, Dict[str, Any]]]:
        """The tractors' new states, or None when there is nothing new.

        ``self.session`` changing between two calls marks a new farm day: poses
        may jump, and nothing carries over.
        """
        if not isinstance(document, dict):
            self.reason = "api_unreachable"
            return None
        session, seq = document.get("session"), document.get("seq")
        if not session or not isinstance(seq, int):
            self.reason = "no_session"
            self._forget(None, None)
            return None
        if session != self.session:
            self._forget(session, document.get("engine"))
            self.sessions += 1
        if document.get("stale"):
            self.reason = "stale"
            return None
        self.reason = None
        reported = number(document.get("sim_time_unix")) or number(document.get("received_unix"))
        if self.seq is not None and seq <= self.seq:
            if seq == self.seq or not (reported and self._reported and reported > self._reported):
                return None
            # HARVEST was restarted and counts from one again, while the engine
            # went on: a lower number with a later time is new.
            self.seq = None
        if self.seq is not None:
            self.missed += seq - self.seq - 1
        self.seq, self.accepted, self._reported = seq, self.accepted + 1, reported
        out = {}
        for tractor, row in (document.get("entities") or {}).items():
            state = tractor_state(row, reported, self._poses.get(tractor))
            if state is not None:
                out[tractor] = state
                self._poses[tractor] = (state["x"], state["y"])
        self.stamp = max((s["stamp"] for s in out.values()), default=reported)
        return out

    def _forget(self, session: Optional[str], engine: Optional[str]) -> None:
        self.session, self.engine, self.seq, self._reported = session, engine, None, None
        self._poses = {}


def tractor_state(row: Any, reported: Optional[float],
                  before: Optional[Tuple[float, float]] = None) -> Optional[Dict[str, Any]]:
    """One tractor's state in SI units and radians, or None without a pose.

    The engines report the SIZE of the velocity.  Its direction is taken from
    the distance covered since the last state: backwards is negative.
    """
    if not isinstance(row, dict) or len(row.get("pose") or ()) < 2:
        return None
    x, y, heading = number(row["pose"][0]), number(row["pose"][1]), number(row.get("heading_deg"))
    stamp = number(row.get("state_ts")) or reported
    if x is None or y is None or heading is None or stamp is None:
        return None
    yaw = wrap(math.radians(heading))
    speed = number(row.get("speed_mps"))
    if speed is not None and before is not None:
        ahead = (x - before[0]) * math.cos(yaw) + (y - before[1]) * math.sin(yaw)
        if ahead < -1e-3:
            speed = -abs(speed)
    turn = number(row.get("yaw_rate_dps"))
    return {"x": x, "y": y, "yaw": yaw, "stamp": stamp, "speed": speed,
            "yaw_rate": None if turn is None else math.radians(turn),
            "trailer": trailer_state(row.get("trailer"), yaw, stamp)}


def trailer_state(block: Any, tractor_yaw: float, stamp: float) -> Optional[Dict[str, Any]]:
    """The trailer at the same step: its eye, its yaw and its joints.

    ``hitch`` follows ROS: the rotation of the trailer relative to the tractor
    about +z.  HARVEST's ``hitch_angle_deg`` is measured the other way round
    (tractor minus trailer), so in a left turn driven forwards it is positive
    and the joint is negative.  An uncoupled trailer has no hitch angle.
    """
    if not isinstance(block, dict):
        return None
    eye, yaw_deg = block.get("hitch"), number(block.get("yaw_deg"))
    if yaw_deg is None or not isinstance(eye, (list, tuple)) or len(eye) < 2:
        return None
    x, y = number(eye[0]), number(eye[1])
    if x is None or y is None:
        return None
    yaw = wrap(math.radians(yaw_deg))
    joints: List[Tuple[str, float]] = []
    if block.get("attachment") == "attached":
        joints.append((HITCH_JOINT, wrap(yaw - tractor_yaw)))
        spins = block.get("wheel_spin_rad")
        if isinstance(spins, (list, tuple)) and len(spins) == 2:
            joints += [(name, float(spin)) for name, spin in zip(WHEEL_JOINTS, spins)
                       if number(spin) is not None]
    return {"x": x, "y": y, "yaw": yaw, "stamp": number(block.get("ts")) or stamp,
            "attachment": block.get("attachment"), "joints": joints}


def path_points(route: Any) -> List[Tuple[float, float, float]]:
    """A planned route as (x, y, yaw): each point faces the next one."""
    if not isinstance(route, dict) or not route.get("ok"):
        return []
    points = [(number(p[0]), number(p[1])) for p in route.get("points") or ()
              if isinstance(p, (list, tuple)) and len(p) >= 2]
    points = [p for p in points if None not in p]
    if len(points) < 2:                              # standing at its goal: no route
        return []
    out, yaw = [], 0.0
    for index, (x, y) in enumerate(points):
        if index + 1 < len(points):
            nx, ny = points[index + 1]
            if math.hypot(nx - x, ny - y) > 1e-6:
                yaw = math.atan2(ny - y, nx - x)
        out.append((x, y, yaw))
    return out


# --------------------------------------------------------------------------- #
#  Batteries: from the fleet snapshot
# --------------------------------------------------------------------------- #
def battery_states(snapshot: Any, now: float, only: Optional[Sequence[str]] = None
                   ) -> Dict[str, Dict[str, Any]]:
    """Each tractor's battery as reported by its device.

    ``stamp`` is when the device was read; a device that does not answer keeps
    its old stamp and is not ``fresh``.  Voltage and current are not measured by
    the simulated devices, so they stay unknown.
    """
    out: Dict[str, Dict[str, Any]] = {}
    if not isinstance(snapshot, dict):
        return out
    observed = snapshot.get("observed") or {}
    for row in snapshot.get("tractors") or ():
        tractor, soc = row.get("id"), number(row.get("soc_pct"))
        if not tractor or (only is not None and tractor not in only):
            continue
        seen = observed.get(tractor) or {}
        stamp = number(seen.get("ts"))
        fresh = bool(seen.get("reachable")) and stamp is not None \
            and now - stamp <= BATTERY_MAX_AGE_S
        if row.get("charging"):
            status = STATUS_FULL if soc is not None and soc >= 99.95 else STATUS_CHARGING
        elif row.get("discharging"):
            status = STATUS_DISCHARGING
        else:
            status = STATUS_NOT_CHARGING
        out[tractor] = {"stamp": stamp, "fresh": fresh,
                        "percentage": None if soc is None else min(1.0, max(0.0, soc / 100.0)),
                        "status": status if fresh else STATUS_UNKNOWN,
                        "age_s": None if stamp is None else max(0.0, now - stamp)}
    return out


# --------------------------------------------------------------------------- #
#  Diagnostics
# --------------------------------------------------------------------------- #
def camera_status(tractor: str, report: Optional[Dict[str, Any]]) -> Tuple[int, str, Dict[str, Any]]:
    """(level, sentence, values) for one tractor's cameras, from what the
    running engine says about its camera topics (``sensor_streams``; None when
    no engine says anything).

    Not publishing is no fault where nothing could be published (an engine
    without a renderer) or nobody asked (on demand, no subscriber).  A camera
    that somebody subscribed to and that is not rendered is one.
    """
    if not report:
        return OK, "Not published: no running simulator reports camera topics.", {}
    if not report.get("available"):
        return OK, f"Not published: {report.get('detail') or report.get('reason')}", {
            "reason": report.get("reason")}
    streams = (report.get("streams") or {}).get(tractor) or {}
    network = report.get("network") or {}
    values = {"mode": report.get("mode"), "rate_hz": report.get("rate_hz"),
              "domain_id": network.get("domain_id"), "scope": network.get("scope"),
              "published_by": network.get("where"), "stamped_with": report.get("sync")}
    if not streams:
        return OK, "Not published: the simulator has no camera on this tractor.", values
    words, level = [], OK
    for camera, stream in sorted(streams.items()):
        state, listeners = stream.get("state"), stream.get("subscribers") or 0
        values[f"{camera}_subscribers"] = listeners
        if state == "publishing":
            rate = stream.get("rate_hz")
            words.append(f"{camera} publishing" + (f" at {rate:.1f} Hz" if rate else ""))
        elif state == "starting":
            words.append(f"{camera} starting")
        elif state == "refused":
            level = max(level, WARN)
            words.append(f"{camera} not rendered: more cameras are subscribed than the "
                         "simulator renders at a time")
        elif state == "failed":
            level = max(level, WARN)
            words.append(f"{camera} could not be rendered")
        else:
            words.append(f"{camera} on demand, nobody subscribes")
    return level, "; ".join(words) + ".", values


def diagnostics(tractor: str, *, reason: Optional[str], state: Optional[Dict[str, Any]],
                battery: Optional[Dict[str, Any]], missed: int, session: Optional[str],
                engine: Optional[str], farm_time: Optional[str], now: float,
                camera_topics: Sequence[str] = (),
                cameras: Optional[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
    """The statuses of one tractor's DiagnosticArray.  ``camera_topics``: the
    names the cameras have; ``cameras``: what the running engine says about
    them (:func:`camera_status`)."""
    def status(name: str, level: int, message: str, **values: Any) -> Dict[str, Any]:
        return {"name": f"harvest/{tractor}/{name}", "level": level, "message": message,
                "hardware_id": tractor,
                "values": {k: str(v) for k, v in values.items() if v is not None}}
    age = None if state is None else max(0.0, now - state["stamp"])
    if reason:
        level = STALE if reason in ("no_session", "starting") else ERROR
        pose = status("motion", level, REASONS.get(reason, reason), engine=engine, session=session)
    elif state is None:
        pose = status("motion", STALE, "This tractor has not been reported.", engine=engine)
    else:
        pose = status("motion", WARN if missed else OK,
                      f"{missed} samples were missed." if missed else "Every sample arrived.",
                      age_s=round(age, 3), missed=missed, engine=engine, session=session,
                      farm_time=farm_time)
    if battery is None or battery["percentage"] is None:
        cell = status("battery", STALE, "No reading.")
    elif not battery["fresh"]:
        cell = status("battery", ERROR, "The device does not answer.",
                      age_s=None if battery["age_s"] is None else round(battery["age_s"], 1))
    else:
        cell = status("battery", OK, "Reported by the device; voltage and current are not measured.",
                      age_s=round(battery["age_s"], 1))
    out = [pose, cell]
    if camera_topics:
        level, message, values = camera_status(tractor, cameras)
        out.append(status("cameras", level, message, topics=", ".join(camera_topics), **values))
    return out


#: What ROS 2 calls a DDS participant that is no ROS node.
BARE = "_CREATED_BY_BARE_DDS_APP_"


def without_broker(writers: Sequence[Tuple[str, bytes]], readers: Sequence[Tuple[str, bytes]]
                   ) -> Tuple[List[Tuple[str, bytes]], List[Tuple[str, bytes]]]:
    """The endpoints of one topic, as (node name, participant), minus those of
    the context broker.

    Orion-LD announces a reader AND a writer for every topic it maps: the writer
    sends what NGSI-LD clients write into the attribute, and is silent otherwise.
    It is not a second source of the farm's data.  It is known by exactly that:
    a participant outside ROS 2 that is on both ends of the same topic.
    """
    both = {p for name, p in writers if name == BARE} & {p for name, p in readers if name == BARE}
    return [e for e in writers if e[1] not in both], [e for e in readers if e[1] not in both]


class Rivals:
    """Which topics really have more than one publisher.

    A node that crashed cannot say goodbye.  DDS goes on announcing it for its
    lease, 20 s, beside the one that was started in its place.
    """
    LEASE_S = 25.0

    def __init__(self) -> None:
        self._since: Dict[str, float] = {}

    def feed(self, crowded: Iterable[str], now: float) -> List[str]:
        self._since = {topic: self._since.get(topic, now) for topic in crowded}
        return sorted(t for t, since in self._since.items() if now - since >= self.LEASE_S)


__all__ = ["BARE", "BATTERY_MAX_AGE_S", "HITCH_JOINT", "REASONS", "Rate", "Rivals", "SCHEMA",
           "StateFollower", "WHEEL_JOINTS", "battery_states", "camera_status", "diagnostics",
           "number", "path_points",
           "quaternion", "tractor_state", "trailer_state", "without_broker", "wrap"]
