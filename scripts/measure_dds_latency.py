#!/usr/bin/env python3
"""How long a message takes between ROS 2 and FIWARE, both ways, and does each arrive?

    python3 scripts/validate_dds.py latency

starts this inside a Vulcanexus container of an isolated test stack.  It uses the
sandbox's two topics only, and refuses a broker that does not map them: no broker
of a normal HARVEST launch does.

One process publishes, asks the broker, writes to it and receives, so every time
below is read from ONE monotonic clock and no two clocks have to agree:

    t0   published on /harvest/sandbox/ack
    tn   Orion-LD's notification about it received      what the history gets
    t1   the attribute read by GET holds it             polled every --poll ms
    t2   the PATCH of the command attribute begins
    t2b  its answer is here
    t3   received on /harvest/sandbox/command

    ROS 2 to FIWARE = tn - t0 (notified), t1 - t0 (readable; a poll late)
    FIWARE to ROS 2 = t3 - t2, from the START of the PATCH: Orion-LD publishes
                      while it still answers, so t3 can come before t2b

Then a numbered burst: how many of its messages were notified, how many twice,
and were they in order.

The method (t0 to t3, one monotonic clock, the PATCH measured from its start) is
HARMONY's, as adapted by WISEPACK; see harvest_integrations/dds/NOTICE.md.
Standard library, rclpy and std_msgs only.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import platform
import re
import socket
import statistics
import sys
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Dict, List, Optional

import rclpy
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from std_msgs.msg import String

OUT_TOPIC, OUT_ENTITY, OUT_TYPE, OUT_ATTR = (
    "/harvest/sandbox/ack", "urn:ngsi-ld:RosSandboxAck:main", "RosSandboxAck", "ack")
IN_TOPIC, IN_ENTITY, IN_ATTR = (
    "/harvest/sandbox/command", "urn:ngsi-ld:RosSandboxCommand:main", "command")
SUBSCRIPTION = "urn:ngsi-ld:Subscription:harvest-latency-test"
#: Found in the text of a message, however often it was escaped on the way.
_MARK = re.compile(r"mark-[0-9a-f]+-\d+")


def request(method: str, url: str, body: Any = None, timeout: float = 5.0) -> Any:
    data = None if body is None else json.dumps(body).encode()
    headers = {"Content-Type": "application/json"} if data is not None else {}
    with urllib.request.urlopen(urllib.request.Request(
            url, data=data, headers=headers, method=method), timeout=timeout) as answer:
        text = answer.read()
        return json.loads(text) if text.strip() else None


class Heard:
    """When which mark was first seen, and how often."""

    def __init__(self) -> None:
        self._lock, self.first, self.count = threading.Condition(), {}, {}
        self.order: List[str] = []

    def add(self, text: str, at: int) -> None:
        with self._lock:
            for mark in dict.fromkeys(_MARK.findall(text)):
                self.first.setdefault(mark, at)
                self.count[mark] = self.count.get(mark, 0) + 1
                self.order.append(mark)
            self._lock.notify_all()

    def wait(self, mark: str, timeout: float) -> Optional[int]:
        with self._lock:
            self._lock.wait_for(lambda: mark in self.first, timeout)
            return self.first.get(mark)


def listen(heard: Heard) -> ThreadingHTTPServer:
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *_args: Any) -> None:
            pass

        def do_POST(self) -> None:
            body = self.rfile.read(int(self.headers.get("Content-Length") or 0))
            heard.add(body.decode("utf-8", "replace"), time.monotonic_ns())
            self.send_response(204)
            self.end_headers()
    server = ThreadingHTTPServer(("0.0.0.0", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


class Probe(Node):
    def __init__(self, heard: Heard) -> None:
        super().__init__("harvest_latency_probe")
        qos = QoSProfile(depth=1000, reliability=ReliabilityPolicy.RELIABLE,
                         durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.out = self.create_publisher(String, OUT_TOPIC, qos)
        self.back = self.create_subscription(
            String, IN_TOPIC, lambda m: heard.add(m.data, time.monotonic_ns()),
            QoSProfile(depth=100, reliability=ReliabilityPolicy.RELIABLE))


def summary(values_ns: List[Optional[int]]) -> Dict[str, Any]:
    ms = sorted(v / 1e6 for v in values_ns if v is not None)
    if not ms:
        return {"n": 0}

    def at(share: float) -> float:
        place = (len(ms) - 1) * share
        low, high = math.floor(place), math.ceil(place)
        return ms[low] + (ms[high] - ms[low]) * (place - low)
    return {"n": len(ms), "min_ms": round(ms[0], 2), "median_ms": round(statistics.median(ms), 2),
            "mean_ms": round(statistics.fmean(ms), 2), "p95_ms": round(at(0.95), 2),
            "max_ms": round(ms[-1], 2)}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--broker", default=os.environ.get("ORION_URL", "http://orion:1026"))
    parser.add_argument("--samples", type=int, default=100)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--bytes", type=int, default=1000, help="size of a message's text")
    parser.add_argument("--poll", type=float, default=5.0, help="ms between two GETs")
    parser.add_argument("--timeout", type=float, default=5.0)
    parser.add_argument("--burst", type=int, default=500)
    parser.add_argument("--rate", type=float, default=50.0, help="messages per second of the burst")
    args = parser.parse_args()
    base = args.broker.rstrip("/") + "/ngsi-ld"

    topics = request("GET", f"{base}/ex/v1/dds/topics") or {}
    if not {"rt" + OUT_TOPIC, "rt" + IN_TOPIC} <= set(topics):
        print("This broker does not map the sandbox's topics: it is not a test stack.",
              file=sys.stderr)
        return 2

    notified, received = Heard(), Heard()
    server = listen(notified)
    here = socket.gethostbyname(socket.gethostname())
    rclpy.init()
    node = Probe(received)
    threading.Thread(target=rclpy.spin, args=(node,), daemon=True).start()
    try:
        request("DELETE", f"{base}/v1/subscriptions/{SUBSCRIPTION}")
    except urllib.error.HTTPError:
        pass
    request("POST", f"{base}/v1/subscriptions/", {
        "id": SUBSCRIPTION, "type": "Subscription", "entities": [{"id": OUT_ENTITY, "type": OUT_TYPE}],
        "watchedAttributes": [OUT_ATTR], "notification": {"attributes": [OUT_ATTR], "endpoint": {
            "uri": f"http://{here}:{server.server_address[1]}/n", "accept": "application/json"}}})
    end = time.monotonic() + 15.0
    while (node.out.get_subscription_count() < 1 or node.back.get_publisher_count() < 1) \
            and time.monotonic() < end:
        time.sleep(0.05)

    tag = f"mark-{os.urandom(4).hex()}"
    number = 0

    def text(mark: str) -> str:
        body = json.dumps({"schema": "harvest-latency-test/1", "mark": mark})
        return body[:-1] + ', "pad": "' + "x" * max(0, args.bytes - len(body) - 11) + '"}'

    def value() -> str:
        found = request("GET", f"{base}/v1/entities/{OUT_ENTITY}?attrs={OUT_ATTR}")
        return json.dumps((found or {}).get(OUT_ATTR))

    samples, lost = [], {"notification": 0, "attribute": 0, "command": 0}
    for index in range(args.warmup + args.samples):
        number += 1
        mark = f"{tag}-{number}"
        t0 = time.monotonic_ns()
        node.out.publish(String(data=text(mark)))
        t1, limit = None, time.monotonic() + args.timeout
        while t1 is None and time.monotonic() < limit:
            if mark in _MARK.findall(value()):
                t1 = time.monotonic_ns()
            else:
                time.sleep(args.poll / 1000.0)
        tn = notified.wait(mark, args.timeout)
        t2 = time.monotonic_ns()
        request("PATCH", f"{base}/v1/entities/{IN_ENTITY}/attrs/{IN_ATTR}",
                {"type": "Property", "value": {"data": text(mark)}})
        t2b = time.monotonic_ns()
        t3 = received.wait(mark, args.timeout)
        if index >= args.warmup:
            for name, at in (("notification", tn), ("attribute", t1), ("command", t3)):
                lost[name] += at is None
            samples.append({"notified": tn and tn - t0, "readable": t1 and t1 - t0,
                            "command": t3 and t3 - t2, "patch": t2b - t2,
                            "loop": t3 and t1 and (t1 - t0) + (t3 - t2)})
        time.sleep(0.02)

    # The burst: numbered, at a rate, and counted at the other end.
    began, marks = time.monotonic(), []
    for index in range(args.burst):
        number += 1
        marks.append(f"{tag}-{number}")
        node.out.publish(String(data=text(marks[-1])))
        time.sleep(max(0.0, began + (index + 1) / args.rate - time.monotonic()))
    took = time.monotonic() - began
    if marks:
        notified.wait(marks[-1], args.timeout)
        time.sleep(0.5)
    wanted = set(marks)
    came = [m for m in notified.order if m in wanted]
    first = list(dict.fromkeys(came))
    numbers = [int(m.rpartition("-")[2]) for m in first]
    request("DELETE", f"{base}/v1/subscriptions/{SUBSCRIPTION}")

    columns = {name: summary([s[name] for s in samples])
               for name in ("notified", "readable", "command", "patch", "loop")}
    print(json.dumps({
        "schema": "harvest-dds-latency/1",
        "clock": "time.monotonic_ns in one process: no clocks are compared",
        "message_bytes": args.bytes, "poll_ms": args.poll, "warmup": args.warmup,
        "ros_to_fiware_notified": columns["notified"],
        "ros_to_fiware_readable": columns["readable"],
        "fiware_to_ros": columns["command"], "patch_answered": columns["patch"],
        "there_and_back": columns["loop"], "lost": lost,
        "burst": {"sent": len(marks), "rate_hz": round(len(marks) / took, 1) if took else None,
                  "notified": len(first), "missing": len(marks) - len(first),
                  "twice": len(came) - len(first), "in_order": numbers == sorted(numbers)},
        "environment": {"rmw": rclpy.get_rmw_implementation_identifier(),
                        "ros_distro": os.environ.get("ROS_DISTRO"), "cpus": os.cpu_count(),
                        "kernel": platform.release(), "machine": platform.machine(),
                        "domain": os.environ.get("ROS_DOMAIN_ID"),
                        "transport": os.environ.get("FASTDDS_BUILTIN_TRANSPORTS", "default")}}),
          flush=True)
    # Leave at once: tearing rclpy down can crash after everything is done.
    os._exit(0)


if __name__ == "__main__":
    sys.exit(main())
