"""A ROS 2 program that has nothing to do with HARVEST.  For validate_dds.py.

It runs in a plain Vulcanexus container, imports nothing of this repository,
publishes what it is told on standard input and says what it hears, one JSON
object per line:

    {"do": "publish", "topic": "/a", "kind": "Float32", "data": 1.5, "keep": 10}   (or "weak": true)
    {"do": "stream", "topic": "/a", "kind": "String", "data": ["..."], "period_s": 0.1}
    {"do": "withdraw", "topic": "/a"}     no publisher there -> {"withdrawn": "/a"}
    {"do": "listen", "topic": "/a", "kind": "String"}        -> {"heard": "/a", ...}
    {"do": "matched", "topic": "/a"}                         -> {"matched": 1}
    {"do": "writers", "topics": ["/a"]}                      -> {"writers": {"/a": [...]}}
    {"do": "receive", "port": 9000}       notifications      -> {"heard": "notification", "bytes": 512}
    {"do": "insist", "url": "http://...", "body": {...}}     PATCH until it is accepted
                              -> {"insisted": {"accepted": true, "unanswered": 1, "took_s": 0.8}}

In a text, "@now" becomes the moment it is sent.  End of input ends the program.
"""
import json
import os
import sys
import threading
import time
from http.client import HTTPConnection, HTTPException
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlsplit

import rclpy
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from std_msgs.msg import Float32, Float64, String

KINDS = {"Float32": Float32, "Float64": Float64, "String": String}
BARE = "_CREATED_BY_BARE_DDS_APP_"


def say(**facts):
    sys.stdout.write(json.dumps(facts) + "\n")
    sys.stdout.flush()


class Notified(BaseHTTPRequestHandler):
    """The other end of a subscription: how long is the body?"""

    def do_POST(self):
        body = self.rfile.read(int(self.headers.get("Content-Length") or 0))
        self.send_response(204)
        self.end_headers()
        say(heard="notification", bytes=len(body))

    def log_message(self, *args):
        pass


def insist(url, body, limit_s=25.0):
    """From the first moment in which somebody listens there."""
    where, began, unanswered, accepted = urlsplit(url), time.monotonic(), 0, False
    while not accepted and time.monotonic() - began < limit_s:
        link = HTTPConnection(where.hostname, where.port, timeout=2.0)
        try:
            link.connect()
        except OSError:                     # nobody there yet
            time.sleep(0.0005)
            continue
        try:
            link.request("PATCH", where.path, json.dumps(body), {"Content-Type": "application/json"})
            accepted = link.getresponse().status < 300
        except (OSError, HTTPException):
            unanswered += 1
        finally:
            link.close()
    return {"accepted": accepted, "unanswered": unanswered,
            "took_s": round(time.monotonic() - began, 2)}


class Independent(Node):
    def __init__(self):
        super().__init__("independent_node")
        self.pubs, self.subs = {}, {}

    def publisher(self, order):
        topic = order["topic"]
        if topic not in self.pubs:
            weak = order.get("weak")
            self.pubs[topic] = self.create_publisher(KINDS[order["kind"]], topic, QoSProfile(
                depth=int(order.get("keep", 10)),
                reliability=ReliabilityPolicy.BEST_EFFORT if weak else ReliabilityPolicy.RELIABLE,
                durability=DurabilityPolicy.VOLATILE if weak else DurabilityPolicy.TRANSIENT_LOCAL))
        return self.pubs[topic]

    def send(self, publisher, kind, data):
        now = time.time()
        if isinstance(data, str):
            data = data.replace('"@now"', f"{now:.3f}")
        publisher.publish(KINDS[kind](data=data))
        return now

    def obey(self, order):
        what = order["do"]
        if what == "publish":
            publisher = self.publisher(order)
            end = time.monotonic() + float(order.get("wait_s", 5.0))
            while publisher.get_subscription_count() == 0 and time.monotonic() < end:
                time.sleep(0.02)
            at = self.send(publisher, order["kind"], order["data"])
            say(published=order["topic"], at=at, matched=publisher.get_subscription_count())
        elif what == "stream":
            publisher = self.publisher(order)

            def play():
                due = time.monotonic()
                for data in order["data"]:
                    self.send(publisher, order["kind"], data)
                    due += order["period_s"]
                    time.sleep(max(0.0, due - time.monotonic()))
                say(streamed=order["topic"], count=len(order["data"]))
            threading.Thread(target=play, daemon=True).start()
        elif what == "listen":
            topic = order["topic"]
            self.subs[topic] = self.create_subscription(
                KINDS[order["kind"]], topic,
                lambda m, t=topic: say(heard=t, data=m.data, at=time.time()),
                QoSProfile(depth=100, reliability=ReliabilityPolicy.RELIABLE))
            say(listening=topic)
        elif what == "withdraw":
            self.destroy_publisher(self.pubs.pop(order["topic"]))
            say(withdrawn=order["topic"])
        elif what == "insist":
            say(insisted=insist(order["url"], order["body"]))
        elif what == "receive":
            web = ThreadingHTTPServer(("", int(order["port"])), Notified)
            threading.Thread(target=web.serve_forever, daemon=True).start()
            say(receiving=order["port"])
        elif what == "matched":
            say(matched=self.publisher(order).get_subscription_count())
        elif what == "writers":
            def ends(infos):
                return [[i.node_name, bytes(i.endpoint_gid[:12]).hex()] for i in infos]
            say(writers={t: ends(self.get_publishers_info_by_topic(t)) for t in order["topics"]},
                readers={t: ends(self.get_subscriptions_info_by_topic(t)) for t in order["topics"]})


def main():
    rclpy.init()
    node = Independent()
    threading.Thread(target=rclpy.spin, args=(node,), daemon=True).start()
    say(ready=True, domain=os.environ.get("ROS_DOMAIN_ID"), rmw=rclpy.get_rmw_implementation_identifier())
    for line in sys.stdin:
        try:
            node.obey(json.loads(line))
        except Exception as exc:                               # noqa: BLE001
            say(error=f"{type(exc).__name__}: {exc}")
    # Leave at once: tearing rclpy down can crash after everything is done.
    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
