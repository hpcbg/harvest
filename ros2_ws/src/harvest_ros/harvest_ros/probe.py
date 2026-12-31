"""
harvest_ros.probe -- a subscriber of its own, to say what really arrives.

    ros2 run harvest_ros probe --ros-args -p harvest_url:=http://host:8765

A bridge that runs, and a topic that is listed, prove nothing about delivery:
Fast DDS can match two programs and pass no sample between them.  So this
separate process subscribes to HARVEST's topics over DDS like any other program
in the same domain and reports, per topic, how much has been received, when,
and how old it was.  HARVEST calls a topic delivered only on this evidence.

It publishes nothing and sends HARVEST only that report.
"""
from __future__ import annotations

import re
import threading
import time

import rclpy
from diagnostic_msgs.msg import DiagnosticArray
from nav_msgs.msg import Odometry, Path
from rclpy.node import Node
from sensor_msgs.msg import BatteryState, JointState
from std_msgs.msg import Float32, String

from tf2_msgs.msg import TFMessage

from . import repo  # noqa: F401 -- before the next import
from harvest_integrations.dds import manifest  # noqa: E402

from . import topics
from .qos import measurement_qos, state_qos, telemetry_qos
from .telemetry import Http, dds_facts
from .telemetry_core import Rate, Rivals, SCHEMA, without_broker

CLIENT = "ros2-probe"
#: name in the report -> (message class, QoS).  Exactly these are sampled.  The
#: QoS must suit the publisher's: a reader that asks for more than is offered is
#: listed, matched with nothing and receives nothing.
SAMPLED = {
    "odom": (Odometry, measurement_qos), "battery_state": (BatteryState, measurement_qos),
    "joint_states": (JointState, measurement_qos), "path": (Path, state_qos),
    "diagnostics": (DiagnosticArray, measurement_qos), "soc_pct": (Float32, telemetry_qos),
}
_TRACTOR_TOPIC = re.compile(r"^/harvest/tractors/([A-Za-z0-9_]+)/([a-z_]+)$")
#: Every topic that becomes an attribute of the context broker.  Each may have
#: ONE publisher; who else announces one is found without subscribing to it.
_MAPPED = re.compile("|".join(
    "^" + re.sub(r"\{\w+\}", "[A-Za-z0-9_]+", t.name) + "$" for t in manifest.TOPICS))
_MAX_TOPICS = 200


class HarvestProbe(Node):
    def __init__(self) -> None:
        super().__init__("harvest_ros_probe")
        self.declare_parameter("harvest_url", "http://127.0.0.1:8765")
        self._http = Http(str(self.get_parameter("harvest_url").value).rstrip("/"), CLIENT)
        self._lock = threading.Lock()
        self._subs: dict = {}                          # topic -> subscription
        self._seen: dict = {}                          # topic -> facts about what arrived
        self._started = time.time()
        self._rivals = Rivals()
        self._discover()
        self.create_timer(2.0, self._discover)
        self._running = True
        threading.Thread(target=self._report_loop, daemon=True).start()
        self.get_logger().info(f"sampling /harvest topics, reporting to {self._http.url}")

    def _discover(self) -> None:
        """Subscribe to what is announced.  A topic nobody announces is not
        waited for, and none is created by asking for it."""
        for name, types in self.get_topic_names_and_types():
            if name in self._subs or len(self._subs) >= _MAX_TOPICS:
                continue
            match = _TRACTOR_TOPIC.match(name)
            if name == topics.FLEET_SNAPSHOT:
                kind, qos, label = String, state_qos, "fleet_snapshot"
            elif name == "/tf":
                kind, qos, label = TFMessage, measurement_qos, "tf"
            elif match and match.group(2) in SAMPLED:
                (kind, qos), label = SAMPLED[match.group(2)], match.group(2)
            else:
                continue
            type_name = f"{kind.__module__.split('.')[0]}/msg/{kind.__name__}"
            if type_name not in types:
                continue
            with self._lock:
                self._seen[name] = {"label": label, "type": type_name, "rate": Rate(), "first": None,
                                    "stamp": None, "latency": None}
            self._subs[name] = self.create_subscription(
                kind, name, lambda message, topic=name: self._on_sample(topic, message),
                qos())

    def _on_sample(self, topic: str, message) -> None:
        now = time.time()
        with self._lock:
            seen = self._seen[topic]
            seen["rate"].tick(now)
            seen["first"] = seen["first"] or now
            if isinstance(message, TFMessage):
                header = message.transforms[0].header if message.transforms else None
            else:
                header = getattr(message, "header", None)
            if header is not None:
                seen["stamp"] = header.stamp.sec + header.stamp.nanosec * 1e-9
                seen["latency"] = now - seen["stamp"]

    def _report_loop(self) -> None:
        while self._running and rclpy.ok():
            try:
                self._http.report(self.status())
            except Exception:                                  # noqa: BLE001 -- shutting down
                pass
            time.sleep(2.0)

    def _others(self, topic: str) -> tuple:
        """(publishers, subscribers besides this one), the broker not counted."""
        def ends(infos) -> list:
            return [(i.node_name, bytes(i.endpoint_gid[:12])) for i in infos]
        writers, readers = without_broker(ends(self.get_publishers_info_by_topic(topic)),
                                          ends(self.get_subscriptions_info_by_topic(topic)))
        return len(writers), sum(1 for name, _ in readers if name != self.get_name())

    def status(self) -> dict:
        now = time.time()
        groups: dict = {}
        with self._lock:
            rows = [(topic, dict(seen), seen["rate"].hz(now)) for topic, seen in self._seen.items()]
        sampled = {topic for topic, _, _ in rows}
        mapped = [name for name, _ in self.get_topic_names_and_types() if _MAPPED.match(name)]
        duplicates = [name for name in mapped
                      if name not in sampled and self._others(name)[0] > 1]
        for topic, seen, rate in rows:
            publishers, listeners = self._others(topic)
            if publishers > 1 and topic != "/tf":      # others may well own other frames
                duplicates.append(topic)
            group = groups.setdefault(seen["label"], {
                "type": seen["type"], "topics": 0, "sampled": 0, "received": 0, "rate_hz": 0.0, "publishers": 0,
                "other_subscribers": 0, "first_received_unix": None, "last_received_unix": None,
                "last_stamp_unix": None, "latency_ms": None})
            group["topics"] += 1
            group["received"] += seen["rate"].total
            group["rate_hz"] = round(group["rate_hz"] + rate, 2)
            group["publishers"] += publishers
            group["other_subscribers"] += listeners
            if seen["first"] is None:
                continue
            group["sampled"] += 1
            first, last = group["first_received_unix"], group["last_received_unix"]
            group["first_received_unix"] = round(min(first or seen["first"], seen["first"]), 3)
            if last is None or seen["rate"].last >= last:
                group["last_received_unix"] = round(seen["rate"].last, 3)
                if seen["stamp"] is not None:
                    group["last_stamp_unix"] = round(seen["stamp"], 3)
                    group["latency_ms"] = round(1000.0 * seen["latency"], 1)
        return {"schema": SCHEMA, "started_unix": round(self._started, 3), "ros": dds_facts(self),
                "groups": groups, "duplicate_publishers": self._rivals.feed(duplicates, now)[:16],
                "mapped_topics": len(mapped)}

    def close(self) -> None:
        self._running = False


def main() -> None:
    rclpy.init()
    node = HarvestProbe()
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
