#!/usr/bin/env python3
"""A ROS 2 program that is not part of HARVEST: where are the tractors, and how
old is that when it arrives?

It needs ROS 2 but nothing of HARVEST.  Run it in a container on the network of
the running stack (docs/ros2-integration.md, "Your own program"):

    docker run --rm --network harvest_default -e ROS_DOMAIN_ID=42 \
        -e FASTDDS_BUILTIN_TRANSPORTS=UDPv4 -v "$PWD/examples:/examples:ro" \
        eprosima/vulcanexus:jazzy-desktop bash -c \
        'source /opt/vulcanexus/jazzy/setup.bash && python3 /examples/ros2_subscriber.py'

It listens for ten seconds (--seconds N) and sends nothing.
"""
import argparse
import math
import sys
import time

import rclpy
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import BatteryState


class Watch(Node):
    def __init__(self, tractors):
        super().__init__("example_subscriber")
        self.motion, self.charge = {}, {}
        for tractor in tractors:
            base = f"/harvest/tractors/{tractor}"
            self.create_subscription(
                Odometry, f"{base}/odom", lambda m, t=tractor: self.on_motion(t, m),
                qos_profile_sensor_data)
            self.create_subscription(
                BatteryState, f"{base}/battery_state",
                lambda m, t=tractor: self.charge.update({t: m.percentage}), qos_profile_sensor_data)

    def on_motion(self, tractor, message):
        stamp = message.header.stamp.sec + message.header.stamp.nanosec / 1e9
        row = self.motion.setdefault(tractor, {"count": 0, "ages": []})
        row["count"] += 1
        row["ages"].append(time.time() - stamp)     # from the engine's step to here
        row["at"], row["speed"] = message.pose.pose, message.twist.twist.linear.x


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--seconds", type=float, default=10.0)
    parser.add_argument("--tractor", action="append", help="default: tractor_1, _2 and _3")
    args = parser.parse_args()
    rclpy.init()
    node = Watch(args.tractor or ["tractor_1", "tractor_2", "tractor_3"])
    end = time.monotonic() + args.seconds
    while time.monotonic() < end:
        rclpy.spin_once(node, timeout_sec=0.2)
    for tractor, row in sorted(node.motion.items()):
        q, ages = row["at"].orientation, sorted(row["ages"])
        print(f"{tractor}: {row['count']} messages, {row['count'] / args.seconds:.1f} per second; "
              f"now at x {row['at'].position.x:.1f} m, y {row['at'].position.y:.1f} m, "
              f"heading {round(math.degrees(2 * math.atan2(q.z, q.w))) % 360} deg, "
              f"{row['speed']:.1f} m/s, battery {100 * node.charge.get(tractor, math.nan):.0f} %; "
              f"{1000 * ages[len(ages) // 2]:.0f} ms old on arrival (median)")
    if not node.motion:
        print("Nothing arrived. Is a simulation running, ROS 2 enabled, and the domain the same?")
    return 0 if node.motion else 1


if __name__ == "__main__":
    sys.exit(main())
