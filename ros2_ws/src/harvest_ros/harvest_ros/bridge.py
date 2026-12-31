"""
harvest_ros.bridge -- HARVEST's fleet, grid and farm day on ROS 2.

    ros2 run harvest_ros fleet_bridge --ros-args -p harvest_url:=http://host:8765

Once every ``poll_period_s`` the node reads what HARVEST knows and publishes

* the fleet as one JSON snapshot and the grid's numbers one by one, as it always
  has (``topics.py``);
* numbered documents that say what was measured, when and on which farm day, the
  farm day itself, and every task transition (``observations:=true``).

Orion-LD subscribes to these over DDS, through its own DDS Enabler, and stores
them as NGSI-LD attributes: nothing here writes to the broker, and no HTTP
service stands between a published sample and its attribute.  What is published,
and under which number, is worked out in ``harvest_integrations/dds/farm.py``.

Messages on ``/harvest/fleet/command`` are forwarded verbatim to
``POST /api/fleet/command`` and each response is published on
``/harvest/fleet/ack``.  With ``accept_commands:=false`` the node neither
subscribes to the first nor announces the second: nothing on the ROS side can
then change the farm.
"""
from __future__ import annotations

import json
import threading
import time
import urllib.error
import urllib.request

import rclpy
from rclpy.node import Node
from std_msgs.msg import Float32, String

from . import repo  # noqa: F401 -- before the next import
from harvest_integrations.dds import manifest  # noqa: E402
from harvest_integrations.dds.farm import FLOAT32, FarmReader  # noqa: E402

from . import topics
from .qos import command_qos, mapped_qos, state_qos
from .telemetry import Http, dds_facts

#: How this node signs its requests: as the farm's publisher, or as the part of
#: Isaac Sim's channel that runs beside it on the host's network.
CLIENT, ISAAC_CLIENT = "ros2-bridge", "ros2-bridge-isaac"
#: How many messages a writer keeps for a broker that was away: two minutes of
#: observations, and more events than a farm day has.
KEPT = {manifest.OBSERVATION: 120, manifest.EVENT: 500, manifest.RUN: 10}
REPORT_EVERY_S = 5.0


class HarvestFleetBridge(Node):
    def __init__(self) -> None:
        super().__init__("harvest_fleet_bridge")
        self.declare_parameter("harvest_url", "http://127.0.0.1:8765")
        self.declare_parameter("poll_period_s", 1.0)
        self.declare_parameter("accept_commands", True)
        self.declare_parameter("observations", True)
        self._url = str(self.get_parameter("harvest_url").value).rstrip("/")
        self._period = max(0.1, float(self.get_parameter("poll_period_s").value))
        documents = bool(self.get_parameter("observations").value)
        self._client = CLIENT if documents else ISAAC_CLIENT
        self._http = Http(self._url, self._client)
        self._farm = FarmReader(self._url, period_s=self._period, client=self._client,
                                documents=documents)

        self._pub_snapshot = self.create_publisher(
            String, topics.FLEET_SNAPSHOT, state_qos())
        self._pubs: dict = {}                      # topic -> publisher, on first use
        self._pub_ack = None
        commands = bool(self.get_parameter("accept_commands").value)
        if commands:
            self._pub_ack = self.create_publisher(String, topics.FLEET_ACK, state_qos())
            self.create_subscription(
                String, topics.FLEET_COMMAND, self._on_command, command_qos())

        self._started, self._reported = time.time(), 0.0
        self._running = True
        # HTTP waits happen on a thread, never in a ROS callback.
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
        self.get_logger().info(
            f"publishing {self._url} every {self._period}s, "
            + ("numbered observations included, " if documents else "")
            + ("commands accepted" if commands else "read-only"))

    # -- HARVEST -> ROS -------------------------------------------------------
    def _loop(self) -> None:
        silent, due = False, time.monotonic()
        while self._running and rclpy.ok():
            try:
                out = self._farm.cycle()
                if (self._farm.snapshot is None) != silent:
                    silent = not silent
                    self.get_logger().info(
                        f"HARVEST at {self._url} " + ("does not answer" if silent else "answers"))
                if not silent:
                    self._publish(out)
                self._report()
            except Exception as exc:                           # noqa: BLE001
                if not rclpy.ok():
                    return
                self.get_logger().warning(f"{type(exc).__name__}: {exc}",
                                          throttle_duration_sec=30.0)
            due = max(due + self._period, time.monotonic())
            time.sleep(max(0.0, due - time.monotonic()))

    def _publish(self, out) -> None:
        self._pub_snapshot.publish(String(data=json.dumps(self._farm.snapshot)))
        for row in out:
            kind = Float32 if row.message == FLOAT32 else String
            if row.topic not in self._pubs:
                depth = KEPT.get(row.content)
                self._pubs[row.topic] = self.create_publisher(
                    kind, row.topic, mapped_qos(depth) if depth else state_qos())
            self._pubs[row.topic].publish(kind(data=row.data))

    def _report(self) -> None:
        """What was handed to ROS 2.  What the broker made of it is read from
        the broker (``harvest_integrations/dds/health.py``)."""
        if time.monotonic() - self._reported >= REPORT_EVERY_S:
            self._reported = time.monotonic()
            self._http.report({"started_unix": round(self._started, 3), "ros": dds_facts(self),
                               "accepts_commands": self._pub_ack is not None,
                               **self._farm.status()})

    # -- ROS -> HARVEST -------------------------------------------------------
    def _on_command(self, msg: String) -> None:
        try:
            payload = json.loads(msg.data)
        except json.JSONDecodeError as exc:
            self._publish_ack({"error": f"invalid command JSON: {exc}"})
            return
        result = self._send(payload)
        self._publish_ack(result if result is not None
                          else {"error": "HARVEST API unreachable"})

    def _publish_ack(self, payload: dict) -> None:
        self._pub_ack.publish(String(data=json.dumps(payload)))

    def _send(self, payload: dict):
        req = urllib.request.Request(
            f"{self._url}/api/fleet/command", data=json.dumps(payload).encode(), method="POST",
            headers={"Content-Type": "application/json", "X-Harvest-Client": self._client})
        try:
            with urllib.request.urlopen(req, timeout=5.0) as resp:
                return json.loads(resp.read().decode())
        except urllib.error.HTTPError as exc:
            try:
                return json.loads(exc.read().decode())
            except Exception:
                return {"error": f"HTTP {exc.code}"}
        except Exception:
            return None

    def close(self) -> None:
        self._running = False
        self._thread.join(timeout=3.0)


def main() -> None:
    rclpy.init()
    node = HarvestFleetBridge()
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
