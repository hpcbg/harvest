"""
harvest_ros.sandbox -- the reverse direction, broker to ROS 2, in the test stack.

    HARVEST_DDS_SANDBOX_KEY=... ros2 run harvest_ros sandbox

Takes signed commands that a client wrote into Orion-LD and Orion-LD published
over DDS, carries each one out at most once and answers every delivery.  All it
can switch is a lamp that exists only in this process: the node knows neither
HARVEST nor any device, and no mapping but the test stack's has these topics
(``harvest_integrations/dds/sandbox.py`` says how a command is judged).
"""
from __future__ import annotations

import json
import os

import rclpy
from rclpy.node import Node
from std_msgs.msg import String

from . import repo  # noqa: F401 -- before the next import
from harvest_integrations.dds.sandbox import KEY_ENV, Desk  # noqa: E402

from .qos import command_qos, mapped_qos

COMMAND, ACK = "/harvest/sandbox/command", "/harvest/sandbox/ack"


class HarvestSandbox(Node):
    def __init__(self, key: str) -> None:
        super().__init__("harvest_sandbox")
        self._desk = Desk(key)
        self._ack = self.create_publisher(String, ACK, mapped_qos(10))
        # Orion-LD's writer keeps nothing for late subscribers, so none is asked for.
        self.create_subscription(String, COMMAND, self._on_command, command_qos())
        self.get_logger().info(f"answering signed commands on {COMMAND} (test stack only)")

    def _on_command(self, message: String) -> None:
        answer = self._desk.receive(message.data)
        if answer is None:
            return
        self._ack.publish(String(data=json.dumps(answer, separators=(",", ":"))))
        self.get_logger().info(f"{answer['command_id']}: {answer['result']}"
                               + (f" ({answer['reason']})" if "reason" in answer else "")
                               + f", lamp {answer['lamp']}")


def main() -> None:
    key = os.environ.get(KEY_ENV, "")
    if not key:
        raise SystemExit(f"{KEY_ENV} is not set: this node belongs to the test stack")
    rclpy.init()
    node = HarvestSandbox(key)
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
