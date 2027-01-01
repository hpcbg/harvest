"""
harvest_ros.telemetry -- per-tractor measurements as standard ROS messages.

    ros2 run harvest_ros telemetry --ros-args -p harvest_url:=http://host:8765

READ-ONLY.  The node fetches two documents HARVEST already offers and publishes
what they contain; it subscribes to nothing and sends HARVEST nothing but its
own health.  Every simulator engine (Lightweight, MuJoCo, Isaac Sim) reports its
state to HARVEST in the same form, so one node serves them all:

* ``/api/simulator/state`` -> ``odom``, ``joint_states``, ``path`` and the
  transforms, stamped with the time of the engine's own step;
* ``/api/fleet/snapshot`` -> ``battery_state``, stamped with the time the
  device was read.

These streams stay on ROS 2.  For Orion-LD the node only DESCRIBES them, in one
short text per tractor (``/harvest/tractors/<id>/sensors``): which topics there
are, of which type, in which frame, and whether anything is being sent.

CAMERAS are not published here.  A picture comes from the engine that renders
it (Isaac Sim's own node, on demand); the state document carries what the
running engine says about its camera topics, and this node passes that on in
the description and in ``diagnostics``.  An engine without a renderer says so.

A state is published once.  When the simulator stops, publishing stops: nothing
is repeated to look alive.  The decisions (what is new, signs, units, frames)
are in ``telemetry_core.py``, the topic list in ``topics.py``.
"""
from __future__ import annotations

import json
import math
import os
import threading
import time
import urllib.request

import rclpy
from builtin_interfaces.msg import Time
from diagnostic_msgs.msg import DiagnosticArray, DiagnosticStatus, KeyValue
from geometry_msgs.msg import PoseStamped, TransformStamped
from nav_msgs.msg import Odometry, Path
from rclpy.node import Node
from sensor_msgs.msg import BatteryState, JointState
from std_msgs.msg import String
from tf2_ros import StaticTransformBroadcaster, TransformBroadcaster

from . import repo  # noqa: F401 -- before the next imports
from harvest_integrations import sensor_streams  # noqa: E402
from harvest_integrations.dds import describe  # noqa: E402

from . import telemetry_core as core
from . import topics
from .qos import mapped_qos, measurement_qos, state_qos

CLIENT = "ros2-telemetry"
_DESCRIBED = {suffix: {"type": kind, "expected_hz": rate, "stamp": stamp}
              for suffix, (kind, rate, stamp, _) in topics.PER_TRACTOR.items()}
_TF = {"type": "tf2_msgs/msg/TFMessage", "expected_hz": 5.0, "stamp": "the engine's step"}
NAN = float("nan")


def ros_time(unix: float) -> Time:
    seconds = math.floor(unix)
    return Time(sec=int(seconds), nanosec=int((unix - seconds) * 1e9))


def dds_facts(node: Node) -> dict:
    """The settings that decide who can see these topics."""
    return {"domain_id": node.context.get_domain_id(),
            "rmw": rclpy.get_rmw_implementation_identifier(),
            "transport": os.environ.get("FASTDDS_BUILTIN_TRANSPORTS", "default"),
            # project: HARVEST's own Docker network; loopback: this computer;
            # lan: ROS 2's own network-wide discovery.
            "scope": os.environ.get("HARVEST_DDS_SCOPE", "lan")}


class Http:
    """HARVEST's API, for reading; and one POST: this process's own health."""

    def __init__(self, url: str, client: str) -> None:
        self.url, self.headers = url, {"X-Harvest-Client": client}

    def get(self, path: str, timeout: float = 5.0):
        """The JSON document, or None (unreachable, refused, not JSON)."""
        try:
            request = urllib.request.Request(self.url + path, headers=self.headers)
            with urllib.request.urlopen(request, timeout=timeout) as reply:
                return json.loads(reply.read().decode())
        except Exception:                                      # noqa: BLE001
            return None

    def report(self, status: dict) -> bool:
        body = json.dumps({"client": self.headers["X-Harvest-Client"], "status": status}).encode()
        try:
            urllib.request.urlopen(urllib.request.Request(
                self.url + "/api/integrations/status", data=body, method="POST",
                headers={**self.headers, "Content-Type": "application/json"}), timeout=5).read()
            return True
        except Exception:                                      # noqa: BLE001
            return False


class HarvestTelemetry(Node):
    def __init__(self) -> None:
        super().__init__("harvest_telemetry")
        self.declare_parameter("harvest_url", "http://127.0.0.1:8765")
        # The engines report five times a second; asking twice as often sees
        # every report.  With no simulation running once a second is plenty.
        self.declare_parameter("state_period_s", 0.1)
        self.declare_parameter("idle_period_s", 1.0)
        self.declare_parameter("battery_period_s", 1.0)
        self._period = float(self.get_parameter("state_period_s").value)
        self._idle = float(self.get_parameter("idle_period_s").value)
        self._battery_period = float(self.get_parameter("battery_period_s").value)
        self._http = Http(str(self.get_parameter("harvest_url").value).rstrip("/"), CLIENT)

        self._lock = threading.Lock()                  # everything below
        self._follow = core.StateFollower()
        self._rates = {suffix: core.Rate() for suffix in topics.PER_TRACTOR}
        self._rates["tf"] = core.Rate()
        self._stamps: dict = {}                        # suffix -> newest header stamp
        self._sent: dict = {}                          # (tractor, suffix) -> when last sent
        self._pubs: dict = {}                          # (tractor, suffix) -> publisher
        self._routes: dict = {}                        # tractor -> the plan last published
        self._states: dict = {}                        # tractor -> newest state
        self._battery: dict = {}                       # tractor -> newest battery reading
        self._battery_sent: dict = {}                  # tractor -> stamp last published
        self._farm_time = None
        self._cameras = None                           # the engine's account of its camera topics
        self._framed: list = []                        # tractors whose odom frame is announced
        self._known: list = []                         # tractors of the current or last session
        self._started = time.time()
        self._described = describe.Descriptions(
            domain_id=self.context.get_domain_id(),
            rmw=rclpy.get_rmw_implementation_identifier())
        self._config, self._config_of = None, ""       # the farm of that session

        self._tf = TransformBroadcaster(self)
        self._tf_static = StaticTransformBroadcaster(self)
        self._running = True
        for loop in (self._state_loop, self._battery_loop, self._report_loop):
            threading.Thread(target=loop, daemon=True).start()
        self.create_timer(1.0, self._diagnose)
        self.get_logger().info(f"reading {self._http.url}, publishing {topics.tractor('<id>', '*')} "
                               "(read-only)")

    # -- loops ------------------------------------------------------------------
    # HTTP waits happen here, never in a ROS callback.
    def _loop(self, period: float, work) -> None:
        while self._running and rclpy.ok():
            began = time.monotonic()
            try:
                pause = work() or period
            except Exception as exc:                           # noqa: BLE001
                if not rclpy.ok():
                    return
                self.get_logger().warning(f"{type(exc).__name__}: {exc}",
                                          throttle_duration_sec=30.0)
                pause = max(1.0, period)
            time.sleep(max(0.0, pause - (time.monotonic() - began)))

    def _state_loop(self) -> None:
        self._loop(self._period, self._poll_state)

    def _battery_loop(self) -> None:
        self._loop(self._battery_period, self._poll_battery)

    def _report_loop(self) -> None:
        self._loop(2.0, lambda: self._http.report(self.status()) and None)

    # -- motion -----------------------------------------------------------------
    def _poll_state(self):
        document = self._http.get("/api/simulator/state")
        with self._lock:
            session = self._follow.session
            rows = self._follow.feed(document)
            if self._follow.session != session:                # a new farm day, or none
                self._states, self._battery_sent = {}, {}
                self._known = [] if self._follow.session else self._known
                self._clear_routes()
            # What the engine of THIS session says now; an engine that has
            # stopped reporting is not assumed to go on publishing pictures.
            self._cameras = (sensor_streams.of_report(document)
                             if self._follow.session and self._follow.reason is None else None)
            if rows is not None:
                for tractor, state in rows.items():
                    self._publish_motion(tractor, state)
                self._publish_routes(document.get("routes") or {}, rows)
            return self._idle if self._follow.reason in ("no_session", "api_unreachable") else None

    def _publisher(self, tractor: str, suffix: str, kind):
        key = (tractor, suffix)
        if key not in self._pubs:
            self._pubs[key] = self.create_publisher(
                kind, topics.tractor(tractor, suffix),
                state_qos() if suffix == "path" else measurement_qos())
        return self._pubs[key]

    def _count(self, suffix: str, stamp: float, tractor: str = "") -> None:
        now = time.time()
        self._rates[suffix].tick(now)
        self._stamps[suffix] = max(stamp, self._stamps.get(suffix, 0.0))
        self._sent[(tractor, suffix)] = now

    def _transform(self, parent: str, child: str, stamp: float, x: float = 0.0, y: float = 0.0,
                   yaw: float = 0.0) -> TransformStamped:
        out = TransformStamped()
        out.header.stamp, out.header.frame_id, out.child_frame_id = ros_time(stamp), parent, child
        out.transform.translation.x, out.transform.translation.y = x, y
        q = out.transform.rotation
        q.x, q.y, q.z, q.w = core.quaternion(yaw)
        return out

    def _publish_motion(self, tractor: str, state: dict) -> None:
        self._states[tractor] = state
        if tractor not in self._known:
            self._known.append(tractor)
        odom, base = topics.frame(tractor, "odom"), topics.frame(tractor, "base_link")
        if tractor not in self._framed:
            # map and odom coincide: a simulator's odometry does not drift.  All of
            # them each time: a late subscriber receives only the last message.
            self._framed.append(tractor)
            self._tf_static.sendTransform([
                self._transform(topics.MAP_FRAME, topics.frame(t, "odom"), state["stamp"])
                for t in self._framed])
        moves = [self._transform(odom, base, state["stamp"], state["x"], state["y"], state["yaw"])]
        trailer = state["trailer"]
        if trailer is not None:
            moves.append(self._transform(odom, topics.frame(tractor, "trailer_link"),
                                         trailer["stamp"], trailer["x"], trailer["y"],
                                         trailer["yaw"]))
            if trailer["joints"]:
                joints = JointState()
                joints.header.stamp = ros_time(trailer["stamp"])
                joints.name = [name for name, _ in trailer["joints"]]
                joints.position = [angle for _, angle in trailer["joints"]]
                self._publisher(tractor, "joint_states", JointState).publish(joints)
                self._count("joint_states", trailer["stamp"], tractor)
        self._tf.sendTransform(moves)
        self._count("tf", state["stamp"])
        if state["speed"] is None:                     # a pose without a velocity is no odometry
            return
        message = Odometry()
        message.header.stamp, message.header.frame_id = ros_time(state["stamp"]), odom
        message.child_frame_id = base
        message.pose.pose.position.x, message.pose.pose.position.y = state["x"], state["y"]
        q = message.pose.pose.orientation
        q.x, q.y, q.z, q.w = core.quaternion(state["yaw"])
        message.twist.twist.linear.x = state["speed"]
        message.twist.twist.angular.z = NAN if state["yaw_rate"] is None else state["yaw_rate"]
        self._publisher(tractor, "odom", Odometry).publish(message)
        self._count("odom", state["stamp"], tractor)

    def _publish_routes(self, routes: dict, tractors) -> None:
        for tractor in tractors:
            points = core.path_points(routes.get(tractor))
            if points == self._routes.get(tractor, []):
                continue
            self._routes[tractor] = points
            self._publish_path(tractor, points)

    def _clear_routes(self) -> None:
        for tractor, points in self._routes.items():
            if points:                                 # latched: a plan must not outlive its day
                self._publish_path(tractor, [])
        self._routes = {}

    def _publish_path(self, tractor: str, points) -> None:
        now = time.time()
        path = Path()
        path.header.stamp, path.header.frame_id = ros_time(now), topics.MAP_FRAME
        for x, y, yaw in points:
            pose = PoseStamped()
            pose.header = path.header
            pose.pose.position.x, pose.pose.position.y = x, y
            q = pose.pose.orientation
            q.x, q.y, q.z, q.w = core.quaternion(yaw)
            path.poses.append(pose)
        self._publisher(tractor, "path", Path).publish(path)
        self._count("path", now, tractor)

    # -- batteries --------------------------------------------------------------
    def _poll_battery(self) -> None:
        with self._lock:
            wanted, session = list(self._states), self._follow.session
        if session and session != self._config_of:     # camera mounts may differ per farm
            config = self._http.get("/api/config?profile=active")
            if isinstance(config, dict):
                self._config, self._config_of = config, session
        if not wanted:                                 # no simulation: nothing is read
            return
        snapshot = self._http.get("/api/fleet/snapshot", timeout=10.0)
        batteries = core.battery_states(snapshot, time.time(), wanted)
        with self._lock:
            self._battery = batteries
            minute = ((snapshot or {}).get("grid") or {}).get("clock_min")
            if core.number(minute) is not None:
                self._farm_time = f"{int(minute) // 60 % 24:02d}:{int(minute) % 60:02d}"
            for tractor, battery in batteries.items():
                if not battery["fresh"] or battery["percentage"] is None \
                        or battery["stamp"] == self._battery_sent.get(tractor):
                    continue                           # the same reading is not measured twice
                self._battery_sent[tractor] = battery["stamp"]
                message = BatteryState()
                message.header.stamp = ros_time(battery["stamp"])
                message.header.frame_id = topics.frame(tractor, "base_link")
                message.percentage = battery["percentage"]
                message.voltage = message.current = message.temperature = NAN
                message.charge = message.capacity = message.design_capacity = NAN
                message.power_supply_status = battery["status"]
                message.power_supply_health = BatteryState.POWER_SUPPLY_HEALTH_UNKNOWN
                message.power_supply_technology = BatteryState.POWER_SUPPLY_TECHNOLOGY_UNKNOWN
                message.present = True
                message.location = tractor
                self._publisher(tractor, "battery_state", BatteryState).publish(message)
                self._count("battery_state", battery["stamp"], tractor)

    # -- health -----------------------------------------------------------------
    def _diagnose(self) -> None:
        now = time.time()
        with self._lock:
            follow = self._follow
            for tractor in self._known:
                array = DiagnosticArray()
                array.header.stamp = ros_time(now)
                for row in core.diagnostics(
                        tractor, reason=follow.reason, state=self._states.get(tractor),
                        battery=self._battery.get(tractor) if self._states else None,
                        missed=follow.missed, session=follow.session, engine=follow.engine,
                        farm_time=self._farm_time, now=now,
                        camera_topics=sorted(topics.CAMERA_TOPICS), cameras=self._cameras):
                    array.status.append(DiagnosticStatus(
                        level=bytes([row["level"]]), name=row["name"], message=row["message"],
                        hardware_id=row["hardware_id"],
                        values=[KeyValue(key=k, value=v) for k, v in row["values"].items()]))
                self._publisher(tractor, "diagnostics", DiagnosticArray).publish(array)
                self._count("diagnostics", now, tractor)

                self._describe(tractor, now)

    def _describe(self, tractor: str, now: float) -> None:
        """For the broker: what this tractor has on ROS 2.  Not the data."""
        streams = []
        for suffix, (kind, rate, stamp, _) in topics.PER_TRACTOR.items():
            sent = self._sent.get((tractor, suffix))
            if suffix == "path":                       # latched: published while there is a plan
                live = bool(self._routes.get(tractor))
            else:
                live = sent is not None and now - sent <= max(5.0, 5.0 / rate)
            parent, child = topics.FRAMES.get(suffix, (None, None))
            frames = {key: topics.frame(tractor, name) if name != topics.MAP_FRAME else name
                      for key, name in (("frame", parent), ("child_frame", child)) if name}
            streams.append({
                "name": suffix, "topic": topics.tractor(tractor, suffix), "type": kind, **frames,
                "expected_hz": rate, "stamp": stamp,
                "qos": "reliable, " + ("transient local" if suffix == "path" else "volatile"),
                "state": describe.PUBLISHING if live else describe.IDLE})
        streams.extend(describe.cameras(lambda name: topics.tractor(tractor, name),
                                        topics.frame(tractor, "base_link"), self._config,
                                        report=self._cameras, tractor=tractor))
        text = self._described.due(tractor, streams)
        if text is not None:
            key = (tractor, "sensors")
            if key not in self._pubs:
                self._pubs[key] = self.create_publisher(
                    String, topics.tractor(tractor, "sensors"), mapped_qos(1))
            self._pubs[key].publish(String(data=text))

    def status(self) -> dict:
        """This process's own account.  What ARRIVES is the probe's to say."""
        now = time.time()
        with self._lock:
            follow = self._follow
            names = sorted({topics.tractor(t, s) for t, s in self._pubs})
            return {
                "schema": core.SCHEMA, "started_unix": round(self._started, 3), "read_only": True,
                "ros": dds_facts(self), "reason": follow.reason,
                "message": core.REASONS.get(follow.reason or ""),
                "session": follow.session, "engine": follow.engine, "sessions": follow.sessions,
                "source": {"accepted": follow.accepted, "missed": follow.missed,
                           "last_stamp_unix": follow.stamp},
                "tractors": sorted(self._states),
                "topics": {suffix: {"published": rate.total, "rate_hz": round(rate.hz(now), 2),
                                    "last_stamp_unix": self._stamps.get(suffix),
                                    **_DESCRIBED.get(suffix, _TF)}
                           for suffix, rate in self._rates.items()},
                "publishers": {name: self.count_publishers(name) for name in names[:64]},
                "descriptions": self._described.sent,
                # Not this node's topics: the engine's own account of them.
                "cameras": {"topics": sorted(topics.CAMERA_TOPICS),
                            **sensor_streams.summary(self._cameras)},
            }

    def close(self) -> None:
        self._running = False


def main() -> None:
    rclpy.init()
    node = HarvestTelemetry()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        node.close()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
