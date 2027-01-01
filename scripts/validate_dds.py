#!/usr/bin/env python3
"""Prove that ROS 2 and FIWARE talk over DDS, directly, in a stack made for it.

    python3 scripts/validate_dds.py                     every part, about 5 minutes
    python3 scripts/validate_dds.py --parallel          the same in about 2: a stack
                                                        for each part, 3 GB of memory
    python3 scripts/validate_dds.py native faults       only these parts
    python3 scripts/validate_dds.py --report out.json   and write the evidence down

Parts, in this order:

  types     a publisher that does not announce its message types is not taken for data
  native    HARVEST's HTTP mirror is STOPPED.  A ROS 2 program that has nothing to
            do with HARVEST publishes known values; they are read from Orion-LD
            itself, then from the history and its API, with where they came from
  faults    the publisher stops, comes back, uses a wrong domain, repeats itself,
            sends something the broker cannot take
  outage    broker and collector are restarted while numbered messages flow: what
            was redelivered, and what was lost and is reported as lost
  command   the way back: a signed, harmless command written into the broker
            reaches ROS 2, is carried out once, and is answered; sent again until
            it is, through a lost delivery and a restart of its receiver
  harvest   HARVEST's own ROS 2 node in place of the test program: one writer per
            attribute, and nothing twice in the history when the mirror runs too
  latency   scripts/measure_dds_latency.py
  pictures  a camera beside the broker (Image, CameraInfo and a transform, as a
            ROS 2 driver sends them): the broker asks for none of it and no entity
            grows.  A picture of a few bytes first, the real size only after that
  limits    what a message, and what an entity, that is too large does to the
            broker, and what helps.  Ends the test stack's broker, on purpose
  sizes     where exactly these two limits are, found by halving, and once without
            any DDS.  Ends that broker several times
  reach     from when on a receiver hears what is written into the broker, after the
            broker was started again
  early     a client that writes from the first moment in which the broker accepts a
            connection.  Now and then that ends the broker

ISOLATED.  Every run is a Compose project of its own with a random name: its own
network, volumes, DDS domain and ports on 127.0.0.1 that Docker picks.  It
never touches another project, contacts no device but the farm simulator of that
project, and starts no simulation engine.  At the end it removes what it created,
and nothing else (``--keep`` leaves it and says how to remove it).

Needs Docker with Compose and the images of a HARVEST launch with ROS 2
(``--build`` builds them).  Standard library only.
"""
from __future__ import annotations

import argparse
import contextlib
import csv
import datetime as _dt
import io
import itertools
import json
import os
import queue
import random
import secrets
import shutil
import statistics
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Optional, Tuple

REPO = Path(__file__).resolve().parents[1]
PARTS = ("types", "native", "faults", "outage", "command", "harvest", "latency", "pictures", "limits",
         "sizes", "reach", "early")
PROFILES = ("devices", "fiware", "ros2-telemetry")
VULCANEXUS = os.environ.get("VULCANEXUS_IMAGE") or "eprosima/vulcanexus:jazzy-desktop"
#: Two of them zero, two of them the same: both must arrive as readings.
KNOWN = [3.5, 0.0, 7.25, 7.25, 12.0, 0.0, 0.1]
RUN = "dds-test-run-{}"


# --------------------------------------------------------------------------- #
#  Small things
# --------------------------------------------------------------------------- #
def ask(url: str, method: str = "GET", body: Any = None, timeout: float = 5.0) -> Any:
    data = None if body is None else json.dumps(body).encode()
    headers = {"Content-Type": "application/json"} if data is not None else {}
    with urllib.request.urlopen(urllib.request.Request(
            url, data=data, headers=headers, method=method), timeout=timeout) as answer:
        text = answer.read()
        return json.loads(text) if text.strip() else None


class StackError(RuntimeError):
    """Something of the test stack does not work; the message says what."""


def until(check: Callable[[], Any], limit_s: float, every_s: float = 0.05) -> Any:
    """The first true answer, or the last false one."""
    end = time.monotonic() + limit_s
    while True:
        try:
            found = check()
        except (OSError, ValueError, KeyError, StackError):
            found = None
        if found or time.monotonic() > end:
            return found
        time.sleep(every_s)


class Report:
    def __init__(self) -> None:
        self.parts: Dict[str, Dict[str, Any]] = {}
        self._part: Dict[str, Any] = {}

    def part(self, name: str) -> None:
        print(f"\n{name}", flush=True)
        self._part = self.parts[name] = {"checks": [], "facts": {}, "began": time.time()}

    def check(self, what: str, ok: Any, detail: Any = "") -> bool:
        ok = bool(ok)
        self._part["checks"].append({"what": what, "ok": ok, "detail": detail})
        self._part["took_s"] = round(time.time() - self._part["began"], 1)
        print(f"  {'ok  ' if ok else 'FAIL'}  {what}" + (f"  [{detail}]" if detail != "" else ""),
              flush=True)
        return ok

    def fact(self, name: str, value: Any) -> None:
        self._part["facts"][name] = value

    @property
    def failed(self) -> List[str]:
        return [f"{name}: {c['what']}" for name, p in self.parts.items() for c in p["checks"]
                if not c["ok"]]


# --------------------------------------------------------------------------- #
#  The stack
# --------------------------------------------------------------------------- #
class Stack:
    def __init__(self, domain: int, build: bool):
        self.name, self.domain = f"harvest-ddstest-{secrets.token_hex(4)}", domain
        self.folder = Path(tempfile.mkdtemp(prefix=f"{self.name}-"))
        for name in ("control", "preview"):
            (self.folder / name).mkdir(mode=0o700)
        self.key = secrets.token_hex(24)
        #: Nothing of a running launch reaches this one, whatever is exported.
        env = {k: v for k, v in os.environ.items() if not k.startswith(
            ("HARVEST_", "ORION_", "COMPOSE_", "ROS_", "FASTDDS_", "FASTRTPS_"))}
        images = {k: os.environ[k] for k in ("HARVEST_APP_IMAGE", "HARVEST_ROS_IMAGE")
                  if os.environ.get(k)}
        self.env = {
            **env, **images, "COMPOSE_PROJECT_NAME": self.name, "ROS_DOMAIN_ID": str(domain),
            "HARVEST_BIND_ADDRESS": "127.0.0.1", "ORION_BIND_ADDRESS": "127.0.0.1",
            "HARVEST_PORT": "0", "ORION_PORT": "0", "HARVEST_FLEET_BACKEND": "devices",
            "HARVEST_FARM_PROFILE": "pilot6_grid", "HARVEST_SIMULATOR_CONTROL": "0",
            "HARVEST_CONTROL_DIR": str(self.folder / "control"),
            "HARVEST_ISAAC_PREVIEW_DIR": str(self.folder / "preview"),
            "HARVEST_DDS_SANDBOX": "1"}
        # Containers must leave nothing in the checkout they mount.
        overlay = self.folder / "overlay.json"
        overlay.write_text(json.dumps({"services": {
            name: {"environment": {"PYTHONDONTWRITEBYTECODE": "1"}}
            for name in ("harvest", "farm-sim", "fiware-sync")}}))
        self.files = ["-f", str(REPO / "docker-compose.yml"), "-f", str(overlay)]
        self.ros_image = images.get("HARVEST_ROS_IMAGE", "harvest:ros2-vulcanexus")
        self.build, self.nodes, self._numbers = build, [], itertools.count(1)
        self.harvest = self.orion = ""

    def compose(self, *args: str, check: bool = True, timeout: float = 180.0) -> str:
        command = ["docker", "compose", *self.files]
        for profile in PROFILES:
            command += ["--profile", profile]
        done = subprocess.run([*command, *args], cwd=REPO, env=self.env, text=True,
                              capture_output=True, timeout=timeout)
        if check and done.returncode:
            raise StackError(f"docker compose {' '.join(args)} failed:\n{done.stderr[-2000:]}")
        return done.stdout.strip()

    def up(self) -> None:
        if self.build:
            self.compose("build", timeout=1800.0)
        services = ["mongodb", "dds-mapping", "orion", "farm-sim", "harvest", "history",
                    "fiware-sync"]
        self.compose("up", "-d", "--no-build", "--quiet-pull", *services, timeout=300.0)
        self.locate()
        if not until(lambda: ask(f"{self.harvest}/health") and ask(f"{self.orion}/version")
                     and self.api("health")["collector"]["running"], 60.0, 0.5):
            raise StackError("The test stack did not come up:\n" + self.compose("ps", "-a"))

    def locate(self) -> None:
        """Docker chose the ports, and chooses again when a container restarts."""
        self.harvest = "http://" + self.compose("port", "harvest", "8765")
        self.orion = "http://" + self.compose("port", "orion", "1026")

    def broker_back(self, limit_s: float = 40.0) -> Optional[float]:
        """After a crash Docker starts it again (restart: on-failure).  Returns the
        time of its first answer."""
        def answers() -> Any:
            self.locate()
            return ask(f"{self.orion}/version") and time.monotonic()
        first = until(answers, limit_s, 0.25)
        time.sleep(0.2)                 # its DDS module is ready a little later: part ``early``
        return first

    def down(self) -> None:
        for node in self.nodes:
            node.stop()
        # When a part fails, a node may still be starting, which nobody knows of yet.
        left = subprocess.run(["docker", "ps", "-aq", "--filter", f"name={self.name}-node-"],
                              capture_output=True, text=True, timeout=30.0).stdout.split()
        if left:
            subprocess.run(["docker", "rm", "-f", *left], capture_output=True, timeout=30.0)
        self.compose("down", "--volumes", "--timeout", "3", check=False)
        shutil.rmtree(self.folder, ignore_errors=True)

    # -- reading ------------------------------------------------------------------
    def entity(self, name: str) -> Dict[str, Any]:
        return ask(f"{self.orion}/ngsi-ld/v1/entities/urn:ngsi-ld:{name}") or {}

    def data(self, name: str, attribute: str) -> Any:
        """The message in a mapped attribute, or None before the first one."""
        value = self.entity(name).get(attribute, {}).get("value")
        return value.get("data") if isinstance(value, dict) else None

    def api(self, path: str) -> Dict[str, Any]:
        return ask(f"{self.harvest}/api/analytics/{path}")

    def chain(self) -> Dict[str, Any]:
        """The Diagnostics tab's account of the way over DDS."""
        return ask(f"{self.harvest}/api/diagnostics", timeout=15.0)["dds"]

    def rows(self, run_id: str, metric: str = "") -> List[Dict[str, str]]:
        """What the history has, as the Export button gives it."""
        url = (f"{self.harvest}/api/analytics/export?run_id={run_id}&what=samples&format=csv"
               + (f"&metric={metric}" if metric else ""))
        try:
            with urllib.request.urlopen(url, timeout=20.0) as answer:
                return list(csv.DictReader(io.StringIO(answer.read().decode("utf-8-sig"))))
        except urllib.error.HTTPError as exc:
            if exc.code == 404:
                return []
            raise

    def sources(self, stream: str) -> Dict[str, Dict[str, Any]]:
        return {s["topic"]: s for s in self.api("health")["dds_sources"] if s["stream"] == stream}

    def node(self, domain: Optional[int] = None, untyped: bool = False) -> "Node":
        node = Node(self, next(self._numbers), self.domain if domain is None else domain, untyped)
        self.nodes.append(node)
        return node


class Node:
    """The independent ROS 2 program (tests/support/dds_node.py) in a container
    of the plain Vulcanexus image, on this stack's network."""

    def __init__(self, stack: Stack, number: int, domain: int, untyped: bool):
        self.name = f"{stack.name}-node-{number}"
        extra: List[str] = []
        if untyped:
            # Fast DDS then no longer announces what its messages look like,
            # as with the ROS 2 Jazzy that ships Fast DDS 2.
            profile = stack.folder / "untyped.xml"
            profile.write_text(UNTYPED)
            extra = ["-v", f"{profile}:/untyped.xml:ro",
                     "-e", "FASTDDS_DEFAULT_PROFILES_FILE=/untyped.xml"]
        self._process = subprocess.Popen(
            ["docker", "run", "--rm", "-i", "--name", self.name, "--network",
             f"{stack.name}_default", "--cap-drop", "ALL", "-e", f"ROS_DOMAIN_ID={domain}",
             "-e", "RMW_IMPLEMENTATION=rmw_fastrtps_cpp", "-e", "FASTDDS_BUILTIN_TRANSPORTS=UDPv4",
             "-e", "PYTHONDONTWRITEBYTECODE=1", *extra,
             "-v", f"{REPO / 'tests' / 'support' / 'dds_node.py'}:/node.py:ro",
             VULCANEXUS, "python3", "/node.py"],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
        self._lines: "queue.Queue[Dict[str, Any]]" = queue.Queue()
        self.heard: List[Dict[str, Any]] = []
        threading.Thread(target=self._read, daemon=True).start()
        self.facts = self._expect("ready", 40.0)

    def _read(self) -> None:
        for line in self._process.stdout:
            if line.startswith("{"):
                said = json.loads(line)
                (self.heard.append if "heard" in said else self._lines.put)(said)

    def _expect(self, key: str, limit_s: float = 10.0) -> Dict[str, Any]:
        end = time.monotonic() + limit_s
        while time.monotonic() < end:
            try:
                said = self._lines.get(timeout=max(0.05, end - time.monotonic()))
            except queue.Empty:
                break
            if key in said:
                return said
            if "error" in said:
                raise StackError(f"the test node reported: {said['error']}")
        raise StackError(f"the test node did not answer ({key})")

    def _say(self, **order: Any) -> None:
        self._process.stdin.write(json.dumps(order) + "\n")
        self._process.stdin.flush()

    def publish(self, topic: str, data: Any, kind: str = "String", keep: int = 10,
                wait_s: float = 8.0, weak: bool = False) -> Dict[str, Any]:
        """``weak``: best effort and volatile, not reliable and transient local."""
        self._say(do="publish", topic=topic, kind=kind, data=data, keep=keep, wait_s=wait_s, weak=weak)
        return self._expect("published", wait_s + 5.0)

    def stream(self, topic: str, texts: List[str], period_s: float, keep: int) -> None:
        self._say(do="stream", topic=topic, kind="String", data=texts, period_s=period_s, keep=keep)

    def withdraw(self, topic: str) -> None:
        self._say(do="withdraw", topic=topic)
        self._expect("withdrawn")

    def streamed(self, limit_s: float) -> int:
        return self._expect("streamed", limit_s)["count"]

    def listen(self, topic: str) -> None:
        self._say(do="listen", topic=topic, kind="String")
        self._expect("listening")

    def receive(self, port: int) -> str:
        """Take the broker's notifications.  Returns where to."""
        self._say(do="receive", port=port)
        self._expect("receiving")
        return f"http://{self.name}:{port}/"

    def insist(self, url: str, value: Any) -> None:
        """PATCH an attribute until the broker accepts it.  ``insisted`` tells the rest."""
        self._say(do="insist", url=url, body={"type": "Property", "value": value})

    def insisted(self) -> Dict[str, Any]:
        return self._expect("insisted", 30.0)["insisted"]

    def ends(self, topics: List[str]) -> Dict[str, Any]:
        self._say(do="writers", topics=topics)
        return self._expect("writers")

    def pictures(self, base: str, width: int, height: int, count: int,
                 period_s: float = 0.2) -> Dict[str, Any]:
        """A camera under ``base``: who asked for its pictures while they were sent."""
        self._say(do="pictures", base=base, width=width, height=height, count=count,
                  period_s=period_s)
        return self._expect("pictured", count * period_s + 20.0)

    def stop(self) -> None:
        if self._process.poll() is None:
            subprocess.run(["docker", "rm", "-f", self.name], capture_output=True, timeout=30.0)
            self._process.wait(timeout=10.0)


UNTYPED = """<?xml version="1.0" encoding="UTF-8" ?>
<dds xmlns="http://www.eprosima.com"><profiles>
  <participant profile_name="untyped" is_default_profile="true"><rtps><propertiesPolicy>
    <properties><property><name>fastdds.type_propagation</name><value>disabled</value>
    </property></properties></propertiesPolicy></rtps></participant>
</profiles></dds>
"""


class Speaker:
    """Writes the numbered documents of HARVEST's contract by hand, as any other
    program would have to: nothing here comes from HARVEST's own producer."""

    TOPIC, RUN_TOPIC = "/harvest/grid/observation", "/harvest/farm/run"

    def __init__(self, run_id: str):
        self.run_id, self.stream, self.sent = run_id, secrets.token_hex(12), {}

    def _head(self, topic: str, schema: str) -> Dict[str, Any]:
        self.sent[topic] = self.sent.get(topic, 0) + 1
        return {"schema": schema, "stream": self.stream, "seq": self.sent[topic], "sent_at": "@now"}

    def run(self, state: str = "active") -> str:
        now = time.time()
        body = {"run_id": self.run_id, "state": state, "farm_name": "DDS validation",
                "engine": "none", "backend": "test", "source_kind": "simulation",
                "time_base": "utc", "started_unix": now - 1.0}
        if state == "closed":
            body.update(ended_unix=now, closed_reason="service_stopped", outcome="complete")
        return json.dumps({**self._head(self.RUN_TOPIC, "harvest-farm-run/1"), "period_s": 1.0,
                           "run": body})

    def reading(self, kw: float) -> str:
        return json.dumps({**self._head(self.TOPIC, "harvest-observation/1"),
                           "run_id": self.run_id, "readings": [{
                               "asset": "grid", "observed_at": "@now", "reachable": True,
                               "metrics": {"grid.draw_kw": kw}}]})


# --------------------------------------------------------------------------- #
#  The parts
# --------------------------------------------------------------------------- #
def types(stack: Stack, out: Report) -> None:
    """Must come first: once the broker knows a type, it recognises it by name."""
    row = lambda: next(t for t in stack.chain()["topics"] if t["topic"] == "/harvest/grid/pv_kw")
    held = stack.entity("RosGridTelemetry:main")["pvKw"]["value"]
    out.check("Before any message, the mapped attribute exists and says so",
              held == "uninitialized", held)
    chain = stack.chain()
    out.check("An attribute that merely exists is not reported as data",
              chain["state"] == "no_sample", chain["state"])
    node = stack.node(untyped=True)
    said = node.publish("/harvest/grid/pv_kw", 4.5, "Float32")
    state = until(lambda: row()["state"] == "untyped" and stack.chain(), 12.0, 0.5)
    raw = stack.entity("RosGridTelemetry:main")["pvKw"]
    out.check("A publisher without type information is found and matched", said["matched"] >= 1,
              f"{said['matched']} matched")
    out.check("Its message never becomes a value", raw["value"] == "uninitialized", raw["value"])
    out.check("Diagnostics names the missing type information, not a healthy link",
              state and state["state"] == "no_type_information", (state or chain)["state"])
    out.fact("broker_attribute", raw)
    node.stop()


def native(stack: Stack, out: Report) -> None:
    running = stack.compose("ps", "--services", "--status", "running").split()
    out.check("HARVEST's HTTP mirror is stopped, and no ROS 2 node of HARVEST runs",
              not {"fiware-sync", "ros2-telemetry", "ros2-bridge"} & set(running),
              "running: " + ", ".join(sorted(running)))
    topics = ask(f"{stack.orion}/ngsi-ld/ex/v1/dds/topics")
    out.check("The broker loaded a mapping", len(topics) > 0, f"{len(topics)} topics")
    out.fact("mapping", topics)
    node = stack.node()
    out.fact("publisher", node.facts)

    seen, raw = [], {}
    before = stack.entity("RosGridTelemetry:main")["drawKw"].get("publishedAt")
    for value in KNOWN:
        node.publish("/harvest/grid/draw_kw", value, "Float32", keep=1)
        found = until(lambda: (lambda a: a.get("publishedAt") not in (None, before) and a)(
            stack.entity("RosGridTelemetry:main")["drawKw"]), 4.0, 0.01)
        if found:
            seen.append(round(found["value"]["data"], 4))
            before, raw = found["publishedAt"], found
    out.check("Seven values published on ROS 2 were read from Orion-LD, in order, zeros included",
              seen == KNOWN, seen)
    out.fact("broker_json", {"drawKw": raw})
    # A number without a document beside it belongs to no farm day.
    recording = until(lambda: next((r["run_id"] for r in stack.api("runs?source=ros")["runs"]), None),
                      15.0, 0.3)
    plain = until(lambda: (lambda r: len(r) >= len(KNOWN) and r)(
        stack.rows(recording, "grid.draw_kw")), 5.0, 0.3) or []
    out.check("They are in the history as a recording of their own, not mixed into a farm day",
              [round(float(r["value"]), 4) for r in plain] == KNOWN
              and all(r["origin"] == "dds" for r in plain), [r["value"] for r in plain])
    for word in ("valle", "punta"):
        node.publish("/harvest/grid/tariff", word, keep=1)
        got = until(lambda: stack.data("RosGridTelemetry:main", "tariff") == word, 4.0)
        out.check(f"Text too: tariff {word!r}", got)
    mirror = ask(f"{stack.orion}/ngsi-ld/v1/entities?type=FarmEnergySystem") or []
    stamps = [e["gridDrawKw"]["observedAt"] for e in mirror]
    time.sleep(2.5)
    again = ask(f"{stack.orion}/ngsi-ld/v1/entities?type=FarmEnergySystem") or []
    out.check("No HTTP writer touched the mirror's own entity meanwhile",
              stamps == [e["gridDrawKw"]["observedAt"] for e in again], stamps)

    speaker = Speaker(RUN.format(secrets.token_hex(4)))
    node.publish(speaker.RUN_TOPIC, speaker.run())
    for value in KNOWN:
        node.publish(speaker.TOPIC, speaker.reading(value), keep=50)
        time.sleep(0.1)
    rows = until(lambda: (lambda r: len(r) >= len(KNOWN) and r)(
        stack.rows(speaker.run_id, "grid.draw_kw")), 10.0, 0.3) or []
    out.check("The same values, sent as numbered observations, are in the history",
              [float(r["value"]) for r in rows] == KNOWN, [r["value"] for r in rows])
    out.check("Each with where it came from: DDS, this publisher, its number",
              [(r["origin"], r["dds_stream"], int(r["dds_seq"] or 0)) for r in rows]
              == [("dds", speaker.stream, n + 1) for n in range(len(KNOWN))],
              f"{rows[0]['origin']}, {rows[0]['dds_stream'][:8]}..., 1 to {len(rows)}" if rows else "")
    series = stack.api(f"series?run_id={speaker.run_id}&metric=grid.draw_kw&clock=utc&max_points=100")
    line = (series.get("series") or [{}])[0]
    out.check("The chart's own request returns them, unchanged, and says how they came",
              line.get("value") == KNOWN and line.get("origins") == {"dds": len(KNOWN)},
              f"{line.get('value')}, {line.get('origins')}")
    state = until(lambda: stack.chain()["state"] == "recorded", 8.0, 0.5)
    out.check("Diagnostics follows it to the end: recorded", state)
    runs = {r["run_id"]: r for r in stack.api("runs?limit=20")["runs"]}
    out.check("Analytics names the way these data came: dds",
              runs.get(speaker.run_id, {}).get("data_path") == "dds")
    out.fact("known_values", KNOWN)
    node.publish(speaker.RUN_TOPIC, speaker.run("closed"))
    node.stop()


def faults(stack: Stack, out: Report) -> None:
    speaker = Speaker(RUN.format(secrets.token_hex(4)))
    first = stack.node()
    first.publish(speaker.RUN_TOPIC, speaker.run())
    for value in (4.0, 5.0, 6.0):
        first.publish(speaker.TOPIC, speaker.reading(value), keep=50)
        time.sleep(0.2)
    message = speaker.reading(7.0)
    for _ in range(3):
        first.publish(speaker.TOPIC, message, keep=50)
        time.sleep(0.2)
    source = until(lambda: (lambda s: s.get("duplicates") == 2 and s)(
        stack.sources(speaker.stream).get(speaker.TOPIC, {})), 8.0, 0.3) or {}
    out.check("A message delivered three times is stored once",
              source and len(stack.rows(speaker.run_id, "grid.draw_kw")) == 4,
              {k: source.get(k) for k in ("received", "duplicates", "missing")})

    first.stop()
    stopped, stored = time.monotonic(), len(stack.rows(speaker.run_id, "grid.draw_kw"))
    state = until(lambda: (lambda c: c["state"] == "stale" and c)(stack.chain()), 25.0, 0.5)
    after = time.monotonic() - stopped
    out.check("The publisher is stopped, the broker is up: reported as stale", state,
              f"after {after:.0f} s: {state['message'] if state else stack.chain()['state']}")
    held = json.loads(stack.data("RosGridTelemetry:main", "observation"))
    out.check("The broker still holds the last value", held["seq"] == 4)
    out.check("The history got nothing new from it",
              len(stack.rows(speaker.run_id, "grid.draw_kw")) == stored, f"{stored} readings")
    out.fact("stale_after_s", round(after, 1))

    stray = stack.node(domain=stack.domain + 1)
    said = stray.publish(speaker.TOPIC, speaker.reading(99.0), wait_s=4.0)
    time.sleep(1.0)
    out.check("A publisher in the wrong domain reaches nobody, and nothing calls it healthy",
              said["matched"] == 0 and stack.chain()["state"] == "stale"
              and len(stack.rows(speaker.run_id, "grid.draw_kw")) == stored,
              f"{said['matched']} matched, {stack.chain()['state']}")
    stray.stop()
    speaker.sent[speaker.TOPIC] -= 1                # that number was never heard

    second, began = stack.node(), time.monotonic()
    second.publish(speaker.RUN_TOPIC, speaker.run())
    second.publish(speaker.TOPIC, speaker.reading(8.0), keep=50)
    state = until(lambda: stack.chain()["state"] == "recorded", 12.0, 0.3)
    out.check("It comes back: recorded again, without a restart of anything else", state,
              f"{time.monotonic() - began:.1f} s after its first message")

    huge = json.loads(speaker.reading(9.0))
    huge["padding"] = "x" * 70_000
    second.publish(speaker.TOPIC, json.dumps(huge), keep=50)
    held = until(lambda: stack.data("RosGridTelemetry:main", "observation") == "too big string", 5.0)
    out.check("The broker survives a message of 70 kB and stores a remark in its place", held,
              "too big string")
    gaps = until(lambda: [g for g in stack.api("health")["gaps"] if g["reason"] == "too_large"],
                 8.0, 0.3)
    out.check("The loss is reported, with its reason", gaps, gaps[0]["detail"] if gaps else "")
    second.publish(speaker.TOPIC, speaker.reading(10.0), keep=50)
    rows = until(lambda: (lambda r: r and float(r[-1]["value"]) == 10.0 and r)(
        stack.rows(speaker.run_id, "grid.draw_kw")), 8.0, 0.3)
    out.check("And the next message arrives as usual", rows)

    solar = "/harvest/grid/pv_kw"
    second.publish(solar, 1.0, "Float32", keep=1)
    until(lambda: stack.data("RosGridTelemetry:main", "pvKw") == 1.0, 5.0)
    weak = stack.node()
    said = weak.publish(solar, 2.0, "Float32", wait_s=4.0, weak=True)
    time.sleep(1.0)
    held = stack.data("RosGridTelemetry:main", "pvKw")
    out.check("The broker asks for the QoS of the first publisher on a topic: a weaker one is not heard",
              said["matched"] == 0 and held == 1.0, f"best effort after reliable: {said['matched']} matched")
    weak.stop()
    _withheld(stack, out, second, speaker.run_id)
    second.publish(speaker.RUN_TOPIC, speaker.run("closed"))
    second.stop()


def _withheld(stack: Stack, out: Report, node: Node, run_id: str) -> None:
    """HARVEST's own publisher does not let it come that far."""
    sys.path.insert(0, str(REPO))
    from harvest_integrations.dds.observations import Producer      # noqa: PLC0415
    producer, topic = Producer(), "/harvest/tractors/tractor_1/observation"
    for doing in ("working", "x" * 20_000, "idle"):
        stamp = _dt.datetime.now(_dt.timezone.utc).isoformat().replace("+00:00", "Z")
        for to, text in producer.observations([{
                "id": "urn:ngsi-ld:TractorMotion:tractor_1", "type": "TractorMotion",
                "activity": {"type": "Property", "value": doing, "observedAt": stamp}}],
                {"run_id": run_id, "state": "active"}):
            node.publish(to, text, keep=50)
        time.sleep(0.2)
    source = until(lambda: (lambda s: s.get("received") == 3 and s)(
        stack.sources(producer.stream).get(topic, {})), 8.0, 0.3) or {}
    seen = {k: source.get(k) for k in ("received", "missing", "withheld")}
    values = [row["value"] for row in stack.rows(run_id, "motion.activity")]
    out.check("HARVEST's own publisher withholds a reading that is too large, under a number of its "
              "own: nothing is missing, one is named as withheld, the others are stored",
              seen == {"received": 3, "missing": 0, "withheld": 1} and values == ["working", "idle"],
              f"{seen}, stored {values}")
    gaps = [g for g in stack.api("health")["gaps"]
            if g["reason"] == "too_large" and g["asset_id"] == "tractor_1"]
    out.check("The history says of which tractor, how large and why", gaps,
              gaps[0]["detail"] if gaps else "")


def outage(stack: Stack, out: Report) -> None:
    def play(title: str, service: str, keep: int, down_s: float, seconds: float = 12.0,
             hz: float = 10.0, hangs: Optional[Callable[[], Any]] = None) -> Dict[str, Any]:
        """``hangs``: the service is not stopped but frozen, and this is asked meanwhile."""
        speaker, node = Speaker(RUN.format(secrets.token_hex(4))), stack.node()
        node.publish(speaker.RUN_TOPIC, speaker.run())
        texts = [speaker.reading(float(n)) for n in range(1, int(seconds * hz) + 1)]
        node.publish(speaker.TOPIC, texts[0], keep=keep)
        node.stream(speaker.TOPIC, texts[1:], 1.0 / hz, keep)
        time.sleep(3.0)
        began, end = time.monotonic(), time.monotonic() + down_s
        stack.compose(*(("pause", service) if hangs else ("stop", "--timeout", "2", service)))
        if hangs:
            hangs()
            time.sleep(max(0.0, end - time.monotonic()))
        else:
            time.sleep(down_s)
        stack.compose("unpause" if hangs else "start", service)
        away = time.monotonic() - began
        if service == "orion":
            stack.locate()
        node.streamed(seconds + 20.0)

        def settled() -> Any:
            s = stack.sources(speaker.stream).get(speaker.TOPIC)
            return s and s["last_seq"] == len(texts) and s
        source = until(settled, 15.0, 0.5) or {}
        time.sleep(1.0)
        source = settled() or source
        rows = stack.rows(speaker.run_id, "grid.draw_kw")
        numbers = [int(r["dds_seq"]) for r in rows]
        gaps = [g["detail"] for g in stack.api("health")["gaps"]
                if g["reason"] == "messages_lost" and g["run_id"] == speaker.run_id]
        node.publish(speaker.RUN_TOPIC, speaker.run("closed"))
        node.stop()
        result = {"what": title, "sent": len(texts), "rate_hz": hz, "kept_by_publisher": keep,
                  "away_s": round(away, 1), "stored": len(rows), "missing": source.get("missing"),
                  "redelivered": source.get("duplicates"), "gaps": gaps}
        out.fact(title, result)
        out.check(f"{title}: every message is either stored or named as lost, none twice",
                  len(set(numbers)) == len(numbers)
                  and len(numbers) + int(source.get("missing") or 0) == len(texts),
                  f"{len(texts)} sent, {len(rows)} stored, {source.get('missing')} missing, "
                  f"{source.get('duplicates')} redelivered, away {away:.1f} s")
        return result
    short = play("Broker away, publisher keeps enough", "orion", keep=120, down_s=1.0)
    out.check("Nothing was lost: Fast DDS delivered what was sent meanwhile",
              short["missing"] == 0)
    long = play("Broker away for longer than the publisher keeps", "orion", keep=10, down_s=3.0)
    out.check("What it no longer had is lost, and the history says which numbers",
              long["missing"] and long["gaps"], (long["gaps"] or [""])[0])
    blind = play("Collector away", "history", keep=120, down_s=3.0)
    out.check("The broker keeps only the newest value for a collector that is away: reported",
              blind["missing"] and blind["gaps"], (blind["gaps"] or [""])[0])

    # A topic to which nobody has subscribed, and the newest number the broker has of it.
    count = stack.node()
    count.stream("/harvest/tractors/tractor_1/sensors", [str(n) for n in range(300)], 0.1, 300)
    still: List[int] = []

    def ask_twice() -> None:
        time.sleep(1.5)
        for _ in range(2):
            still.append(int(stack.data("RosSensorSet:tractor_1", "sensors") or -1))
            time.sleep(2.0)
    hung = play("Collector hangs", "history", keep=120, down_s=8.0, hangs=ask_twice)
    out.check("One subscriber that hangs holds up everything the broker takes in over DDS, also what "
              "nobody has subscribed to, while the broker goes on answering HTTP",
              still[0] == still[1] >= 0, f"number {still[0]}, two seconds later {still[1]}; 20 were sent")
    out.check("For eight seconds that costs nothing: it is all delivered afterwards", hung["missing"] == 0)
    count.stop()


def command(stack: Stack, out: Report) -> None:
    sys.path.insert(0, str(REPO))
    from harvest_integrations.dds import sandbox                    # noqa: PLC0415
    lamp, state = f"{stack.name}-lamp", f"{stack.name}-lamp-state"
    topic, answer_topic = "/harvest/sandbox/command", "/harvest/sandbox/ack"
    environment = {**os.environ, sandbox.KEY_ENV: stack.key}

    def start(ledger: bool = True) -> None:
        """``ledger``: what became of each command is kept in a volume, which
        outlives the container; without it, in the node's memory."""
        kept = ["-e", f"{sandbox.LEDGER_ENV}=/state/ledger.sqlite3", "-v", f"{state}:/state"] \
            if ledger else []
        subprocess.run(
            ["docker", "run", "-d", "--name", lamp, "--network", f"{stack.name}_default",
             "--cap-drop", "ALL", "-e", f"ROS_DOMAIN_ID={stack.domain}",
             "-e", "RMW_IMPLEMENTATION=rmw_fastrtps_cpp", "-e", "FASTDDS_BUILTIN_TRANSPORTS=UDPv4",
             "-e", "PYTHONDONTWRITEBYTECODE=1", "-e", "HARVEST_REPO_ROOT=/harvest",
             "-e", "PYTHONPATH=/harvest/ros2_ws/src/harvest_ros", "-e", sandbox.KEY_ENV, *kept,
             "-v", f"{REPO}:/harvest:ro", VULCANEXUS, "python3", "-m", "harvest_ros.sandbox"],
            check=True, capture_output=True, env=environment, timeout=60.0)

    def stop() -> None:
        subprocess.run(["docker", "rm", "-f", lamp], capture_output=True, timeout=30.0)

    def answers() -> List[Dict[str, Any]]:
        return [json.loads(h["data"]) for h in witness.heard if h["heard"] == answer_topic]

    def answered(order: Dict[str, Any]) -> List[Dict[str, Any]]:
        return [a for a in answers() if a["command_id"] == order["command_id"]]

    def orders(order: Dict[str, Any]) -> int:
        return sum(h["heard"] == topic and order["command_id"] in h["data"] for h in witness.heard)

    def write(order: Dict[str, Any]) -> None:
        ask(f"{stack.orion}/ngsi-ld/v1/entities/urn:ngsi-ld:RosSandboxCommand:main/attrs/command",
            "PATCH", {"type": "Property", "value": {"data": json.dumps(order)}})

    def held() -> Optional[Dict[str, Any]]:
        """The answer the broker holds, as a client without ROS 2 reads it."""
        text = stack.data("RosSandboxAck:main", "ack")
        return json.loads(text) if isinstance(text, str) and text.startswith("{") else None

    def send(order: Dict[str, Any], limit_s: float = 5.0) -> Dict[str, Any]:
        had, began = len(answered(order)), time.monotonic()
        write(order)
        got = until(lambda: len(answered(order)) > had and answered(order)[-1], limit_s, 0.005) or {}
        return {**got, "ms": round(1000 * (time.monotonic() - began), 1)}

    def knock() -> bool:
        """Something nobody signed: it changes nothing, and it is answered."""
        order = {**sandbox.command(stack.key, "lamp_off"), "signature": "0" * 64}
        write(order)
        return bool(until(lambda: answered(order) and orders(order), 0.5, 0.01))

    def vouching() -> float:
        """Wait until the node vouches for new commands: one whose record has
        only just begun cannot say what was carried out before it.  Returns for
        how long that was."""
        began = time.monotonic()
        moment = (answers()[-1] if answers() else {}).get("vouches_from")
        if isinstance(moment, (int, float)):
            time.sleep(max(0.0, moment + 0.3 - time.time()))
        return round(time.monotonic() - began, 1)
    try:
        start()
        witness = stack.node()
        witness.listen(topic)
        witness.listen(answer_topic)
        # To be visible is not enough.  A receiver that starts together with the
        # broker may hear it only three seconds later, and nothing is kept for it.
        began = time.monotonic()
        ready = until(knock, 20.0)
        reached = round(time.monotonic() - began, 1)
        out.check("A node with nothing but a lamp to switch hears the broker, and is heard", ready,
                  f"after {reached} s")
        out.fact("new_ledger_vouches_after_s", vouching())
        order = sandbox.command(stack.key, "lamp_on")
        got = send(order)
        out.check("Written into the broker, carried out on ROS 2, answered under its id",
                  (got.get("result"), got.get("command_id"), got.get("lamp"), got.get("lamp_switched"))
                  == ("executed", order["command_id"], "on", 1), f"{got.get('result')}, {got['ms']} ms")
        out.check("Its answer says that the record of it outlives the node", got.get("durable") is True)
        time.sleep(0.5)
        out.check("ROS 2 received exactly one message for it", orders(order) == 1, orders(order))
        stored = until(lambda: (held() or {}).get("command_id") == order["command_id"], 3.0)
        out.check("The answer is an attribute of the broker, on an entity of its own", stored)
        again = [send(order) for _ in range(3)]
        out.check("The same command delivered three times more is not carried out again",
                  [a.get("result") for a in again] == ["duplicate"] * 3
                  and again[-1].get("lamp_switched") == 1, f"switched {again[-1].get('lamp_switched')} time")
        retry = send(sandbox.command(stack.key, "lamp_on", command_id=order["command_id"]))
        out.check("Nor when it is signed anew under the same id: the id decides, not the time",
                  retry.get("result") == "duplicate" and retry.get("lamp_switched") == 1)
        other = send(sandbox.command(stack.key, "lamp_off", command_id=order["command_id"]))
        out.check("The same id with another action is refused", other.get("result") == "refused",
                  other.get("reason"))
        forged = send({**sandbox.command(stack.key, "lamp_off"), "signature": "0" * 64})
        out.check("A command without a valid signature is refused",
                  (forged.get("result"), forged.get("reason")) == ("refused", "not_authorized"))
        late = send(sandbox.command(stack.key, "lamp_off", now=time.time() - 60))
        out.check("An old command is refused", late.get("result") == "refused", late.get("reason"))
        count = len(answers())
        stack.compose("restart", "--timeout", "2", "orion")
        stack.broker_back()
        time.sleep(4.0)
        out.check("After a restart of the broker nothing is carried out again",
                  answers()[-1]["lamp_switched"] == 1 and all(
                      a["result"] != "executed" for a in answers()[count:]),
                  f"{len(answers()) - count} deliveries, switched {answers()[-1]['lamp_switched']} time")
        # Nobody there: what the broker publishes now is lost for the receiver.
        stop()
        missed = sandbox.command(stack.key, "lamp_on")
        write(missed)
        published = until(lambda: orders(missed) == 1, 5.0)
        start()
        until(knock, 20.0)
        out.check("A command written while its receiver is away is not delivered to it later",
                  published and not answered(missed), "published once, never answered")
        # The node is another process now, with the ledger of the one before it.
        before = send(order)
        anew = send(sandbox.command(stack.key, "lamp_on", command_id=order["command_id"]))
        out.check("What was carried out before the node was restarted is answered as done and "
                  "left alone: the old envelope, and the same id signed anew",
                  (before.get("result"), anew.get("result"), anew.get("lamp_switched"),
                   before.get("executed_at")) == ("duplicate", "duplicate", 0, got.get("executed_at")),
                  f"{before.get('result')}, {anew.get('result')}, lamp of the new node switched "
                  f"{anew.get('lamp_switched')} times")
        repeated = send(missed)
        renewed = send(sandbox.command(stack.key, "lamp_on", command_id=missed["command_id"]))
        out.check("The command it missed, written again unchanged, is carried out once: a node "
                  "that knows what it did knows what it did not",
                  (repeated.get("result"), renewed.get("result"), renewed.get("lamp_switched"))
                  == ("executed", "duplicate", 1),
                  f"{repeated.get('result')}, then {renewed.get('result')}")
        # A sender that goes on writing the same envelope gets through a
        # receiver that is away for the first seconds.
        stop()
        lost = sandbox.command(stack.key, "lamp_off")
        delivery: Dict[str, Any] = {}
        sender = threading.Thread(target=lambda: delivery.update(sandbox.deliver(
            lost, write, held, wait_s=25.0, every_s=1.0)), daemon=True)
        sender.start()
        time.sleep(2.0)
        start()
        sender.join(30.0)
        ack = delivery.get("ack") or {}
        out.check("A first delivery that is lost costs a repetition: the same envelope is written "
                  "until it is answered, and carried out once",
                  (delivery.get("outcome"), ack.get("lamp_switched")) == ("executed", 1)
                  and delivery.get("writes", 0) >= 2 and len(
                      [a for a in answered(lost) if a["result"] == "executed"]) == 1,
                  f"{delivery.get('outcome')} after {delivery.get('writes')} writes and "
                  f"{delivery.get('waited_s')} s")
        out.fact("retried_delivery", {k: delivery.get(k) for k in ("outcome", "writes", "waited_s")})
        # And a node WITHOUT a ledger file, restarted: it cannot know, and says so.
        stop()
        start(ledger=False)
        until(knock, 20.0)
        blind = send(lost)
        out.check("Without a ledger file a restarted node does not guess: the command of before "
                  "is neither carried out nor called new",
                  (blind.get("result"), blind.get("reason"), blind.get("durable"),
                   blind.get("lamp_switched")) == ("indeterminate", "issued_before_start", False, 0),
                  f"{blind.get('result')} ({blind.get('reason')})")
        fleet = stack.entity("FarmCommand:main")
        nonce = (fleet.get("lastNonce") or {}).get("value")
        out.check("The farm's own command entity was never used", not nonce, nonce or "no command")
        out.fact("answer", got)
        out.fact("path_open_after_s", reached)
        witness.stop()
    finally:
        stop()
        subprocess.run(["docker", "volume", "rm", "-f", state], capture_output=True, timeout=30.0)


def harvest(stack: Stack, out: Report) -> None:
    def heard() -> set:
        return {s["stream"] for s in stack.api("health")["dds_sources"] if s["kind"] == "observation"}
    # Somebody else was first on this topic, and the broker now asks for that QoS.
    stranger = stack.node()
    stranger.publish("/harvest/grid/draw_kw", 77.0, "Float32", keep=1)
    until(lambda: stack.data("RosGridTelemetry:main", "drawKw") == 77.0, 5.0)
    stranger.stop()
    others = heard()                    # the test programs of the parts before
    stack.compose("up", "-d", "--no-build", "--no-deps", "ros2-telemetry")
    began = time.monotonic()
    chain = until(lambda: stack.chain()["state"] == "recorded" and heard() - others, 60.0, 1.0)
    out.check("HARVEST's own node takes the place of the test program", chain,
              f"recorded {time.monotonic() - began:.0f} s after its start")

    def day() -> Dict[str, Any]:
        return next((r for r in stack.api("runs?limit=5")["runs"]
                     if r["state"] == "active" and r["source_kind"] != "ros"), {})
    live = until(day, 20.0, 0.5) or {}
    # The mirror told how that day began.  The next one begins with ROS 2 alone.
    stack.compose("restart", "--timeout", "3", "harvest")
    stack.locate()
    fresh = until(lambda: (lambda r: r and r["run_id"] != live.get("run_id") and r)(day()), 40.0, 0.5) or {}
    run_id = fresh.get("run_id", "")
    time.sleep(12.0)
    fresh = day()
    out.check("A farm day without the mirror is in the history, told over DDS alone",
              fresh.get("run_id") == run_id and fresh.get("data_path") == "dds", fresh.get("data_path"))
    draw = ask(f"{stack.harvest}/api/fleet/snapshot")["grid"]["grid_draw_kw"]
    held = stack.data("RosGridTelemetry:main", "drawKw")
    out.check("The broker holds what the farm's meter says, although another program was first on "
              "that topic", abs(held - draw) < 2.0,
              f"broker {held:.2f} kW, meter {draw:.2f} kW")
    out.fact("day_that_began_with_the_mirror", {
        k: v for k, v in live.items() if k in ("data_path", "farm_start", "farm_end")})

    witness = stack.node()
    names = ["/" + n[3:] for n in ask(f"{stack.orion}/ngsi-ld/ex/v1/dds/topics") if "/sandbox/" not in n]
    time.sleep(2.0)
    ends = witness.ends(names)
    broker = {p for t in names for name, p in ends["readers"][t] if name.startswith("_CREATED_BY")}
    writers = {t: [name for name, p in ends["writers"][t] if p not in broker] for t in names}
    odd = {t: w for t, w in writers.items() if len(w) > 1}
    # Without a simulation no sensor exists that could be described.
    silent = [t for t, w in writers.items() if not w and not t.endswith("/sensors")]
    out.check("Every mapped topic has exactly one publisher", not odd and not silent,
              odd or silent or f"{sum(map(len, writers.values()))} topics, " + ", ".join(
                  sorted({n for w in writers.values() for n in w})))
    out.fact("writers", writers)
    witness.stop()

    def counted() -> Dict[str, Any]:
        newest = max((s["stream"] for s in stack.api("health")["dds_sources"]
                      if s["topic"] == "/harvest/grid/observation" and s["kind"] != "value"),
                     key=lambda name: stack.sources(name)["/harvest/grid/observation"]["last_ms"])
        rows = stack.sources(newest).values()
        return {k: sum(int(r[k] or 0) for r in rows) for k in ("received", "duplicates", "missing")}
    alone = counted()
    stack.compose("up", "-d", "--no-build", "--no-deps", "fiware-sync")
    time.sleep(12.0)
    both = counted()
    rows = stack.rows(run_id)
    # Whether ROS 2 is switched on is HARVEST's own statement, not a reading.
    rows = [r for r in rows if not r["metric"].startswith("integration.")]
    by_http = sorted({r["metric"] for r in rows if r["origin"] != "dds"})
    keys = {(r["asset_id"], r["metric"], r["dds_stream"], r["dds_seq"]) for r in rows}
    out.check("With the mirror running too, no reading of the day is taken from it", not by_http,
              f"{len(rows)} readings" + (f", over HTTP: {by_http}" if by_http else ""))
    out.check("And none is there twice", len(keys) == len(rows))
    out.check("No message was lost", both["missing"] == 0, both)
    out.fact("messages", {"without_mirror": alone, "with_mirror": both})
    relation = stack.entity("ElectricTractor:tractor_1").get("rosTelemetry", {}).get("object")
    out.check("The mirror's entity names the one DDS writes",
              relation == "urn:ngsi-ld:RosTractorTelemetry:tractor_1", relation)
    delays = stack.compose("exec", "-T", "history", "python", "-c", (
        "import json, sqlite3; db = sqlite3.connect('file:/var/lib/harvest-history/history.sqlite3"
        "?mode=ro', uri=True); print(json.dumps([r[0] for r in db.execute('SELECT delay_ms FROM "
        "samples JOIN series USING (series_id) JOIN runs USING (run_pk) WHERE run_id = ? AND "
        "source > 0 AND delay_ms IS NOT NULL', (%r,))]))" % run_id), check=False)
    if delays.startswith("["):
        values = sorted(json.loads(delays))
        if values:
            out.fact("reading_to_history_ms", {
                "n": len(values), "median": statistics.median(values),
                "p95": values[int(0.95 * (len(values) - 1))], "max": values[-1],
                "clock": "from the device being read to the collector's receipt; both read the "
                         "clock of this computer"})
    stack.compose("stop", "--timeout", "3", "fiware-sync", "ros2-telemetry")


def latency(stack: Stack, out: Report) -> None:
    done = subprocess.run(
        ["docker", "run", "--rm", "--name", f"{stack.name}-latency", "--network",
         f"{stack.name}_default", "--cap-drop", "ALL", "-e", f"ROS_DOMAIN_ID={stack.domain}",
         "-e", "RMW_IMPLEMENTATION=rmw_fastrtps_cpp", "-e", "FASTDDS_BUILTIN_TRANSPORTS=UDPv4",
         "-v", f"{REPO / 'scripts' / 'measure_dds_latency.py'}:/measure.py:ro",
         VULCANEXUS, "python3", "/measure.py", "--broker", "http://orion:1026"],
        text=True, capture_output=True, timeout=240.0)
    if not out.check("The measurement ran", done.returncode == 0, done.stderr[-300:]):
        return
    result = json.loads(done.stdout[done.stdout.index("{"):])
    out.fact("latency", result)
    for name, title in (("ros_to_fiware_notified", "ROS 2 to FIWARE, notified"),
                        ("ros_to_fiware_readable", "ROS 2 to FIWARE, readable by GET"),
                        ("fiware_to_ros", "FIWARE to ROS 2")):
        row = result[name]
        out.check(title, row["n"] > 0 and not any(result["lost"].values()),
                  f"median {row.get('median_ms')} ms, p95 {row.get('p95_ms')} ms, "
                  f"max {row.get('max_ms')} ms, n {row['n']}")
    burst = result["burst"]
    out.check("A numbered burst arrives complete, once and in order",
              burst["missing"] == 0 and burst["twice"] == 0 and burst["in_order"],
              f"{burst['notified']} of {burst['sent']} at {burst['rate_hz']}/s")


#: Parts of a topic name that mean a raw sensor stream.  HARVEST's generator
#: refuses to map such a name (harvest_integrations/dds/manifest.py); this list
#: is written down again here because this script trusts nothing of HARVEST.
SENSOR_PARTS = frozenset({"camera", "camera_info", "image", "image_raw", "image_rect", "image_color",
                          "compressed", "depth", "points", "scan", "tf", "tf_static"})


def pictures(stack: Stack, out: Report) -> None:
    """A camera beside the broker, on the topic names Isaac Sim's cameras have.

    The broker takes what its list of DDS topics names and nothing else.  That
    is checked from the other side: does it ASK for a picture?  A picture of
    144 bytes comes first, and pictures of the real size only when nobody
    asked for that one, so this part cannot be what ends a broker."""
    camera = "/harvest/tractors/tractor_1/camera/front"

    def loaded() -> List[str]:
        return sorted(ask(f"{stack.orion}/ngsi-ld/ex/v1/dds/topics") or [])

    def weight() -> Dict[str, int]:
        found = ask(f"{stack.orion}/ngsi-ld/v1/entities?local=true&limit=1000", timeout=15.0) or []
        return {entity["id"]: len(json.dumps(entity)) for entity in found}
    topics = loaded()
    named = [name for name in topics if SENSOR_PARTS & set(name.split("/"))]
    out.check("The broker's DDS topics name no picture, CameraInfo or transform",
              topics and not named, named or f"{len(topics)} topics")
    before = weight()
    with broker_deaths(stack) as died:
        node = stack.node()
        # The control: the very same program IS asked for a topic that is mapped.
        control = node.publish("/harvest/grid/pv_kw", 1.5, "Float32", keep=1)
        out.check("Control: the broker asks this program for a topic that is mapped",
                  control["matched"] >= 1, f"{control['matched']} subscriber on /harvest/grid/pv_kw")

        def nobody(told: Dict[str, Any]) -> bool:
            return not any(told["asked_for"].values()) and not any(told["readers"].values())
        small = node.pictures(camera, 8, 6, count=40)
        alone = nobody(small)
        out.check("Nobody asks for a picture of 144 bytes, its CameraInfo or its transform, sent "
                  "for 8 s beside the broker", alone, small["asked_for"])
        real: Dict[str, Any] = {}
        if alone:
            real = node.pictures(camera, 640, 480, count=40)
            out.check("Nor for 40 pictures of the real size, 921 600 bytes each", nobody(real),
                      real["asked_for"])
        node.stop()
        time.sleep(1.0)
        after = weight()
        grown = {name: size - before.get(name, 0) for name, size in after.items()
                 if size - before.get(name, 0) > 4096}
        out.check("No entity of the broker grew by as much as 4 kB meanwhile", not grown,
                  grown or f"{len(after)} entities, {sum(after.values())} bytes in all")
        out.check("The broker's DDS topics are the same afterwards", loaded() == topics)
        out.check("The broker kept running", not died and bool(ask(f"{stack.orion}/version")), died)
    out.fact("pictures", {
        "camera": camera, "small": small, "real_size": real or "not sent: somebody asked for the small one",
        "entities": {"before": {"count": len(before), "bytes": sum(before.values())},
                     "after": {"count": len(after), "bytes": sum(after.values())}},
        "how": "the publisher counts its subscribers (get_subscription_count) after every message "
               "and lists the readers of each topic at the end"})


@contextlib.contextmanager
def broker_deaths(stack: Stack) -> Iterator[List[str]]:
    """The exit codes of the broker, one for each time it ended by itself.

    Watched as it happens.  Asked afterwards, Docker knows the last 256 events
    of ALL containers: with several stacks a crash is forgotten in seconds."""
    watch = subprocess.Popen(
        ["docker", "events", "--filter", f"container={stack.name}-orion-1", "--filter", "event=die",
         "--format", "{{.Actor.Attributes.exitCode}}"],
        text=True, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    died: List[str] = []

    def listen() -> None:
        for line in watch.stdout:
            died.append(line.strip())
    threading.Thread(target=listen, daemon=True).start()
    try:
        yield died
    finally:
        watch.terminate()
        watch.wait(5.0)


def limits(stack: Stack, out: Report) -> None:
    """Two limits that are easily taken for one: what fits into ONE message, and
    how large a notification may get, which holds every attribute it names."""
    with broker_deaths(stack) as died:
        _limits(stack, out, died)


def _limits(stack: Stack, out: Report, died: List[str]) -> None:
    entity, back = "RosGridTelemetry:main", stack.broker_back
    speaker = Speaker(RUN.format(secrets.token_hex(4)))

    def text(size: int) -> str:
        document = {**json.loads(speaker.reading(1.0)), "pad": ""}
        document["pad"] = "x" * (size - len(json.dumps(document)))
        return json.dumps(document)
    node = stack.node()
    node.publish(speaker.RUN_TOPIC, speaker.run())
    node.publish(speaker.TOPIC, text(60_000), keep=1)
    held = until(lambda: len(stack.data(entity, "observation") or "") > 59_000
                 and stack.data(entity, "observation"), 5.0)
    stored = until(lambda: stack.rows(speaker.run_id, "grid.draw_kw"), 10.0, 0.3)
    out.check("One message of 60,000 characters is stored whole and reaches the history",
              held and stored, f"{len(held or '')} characters")
    node.publish("/harvest/grid/tariff", "x" * 40_000, keep=1)
    until(lambda: len(stack.data(entity, "tariff") or "") == 40_000, 5.0)
    size = len(json.dumps(stack.entity(entity)))
    node.publish("/harvest/grid/draw_kw", 1.0, "Float32", keep=1)
    alive = until(lambda: stack.data(entity, "drawKw") == 1.0, 5.0)
    time.sleep(1.0)
    out.check("An entity of 100 kB is no problem while each subscription names single attributes, "
              "as the history's do", alive and not died, f"{size} bytes in one entity")

    ask(f"{stack.orion}/ngsi-ld/v1/subscriptions/", "POST", {
        "id": "urn:ngsi-ld:Subscription:whole-entity", "type": "Subscription",
        "entities": [{"id": f"urn:ngsi-ld:{entity}", "type": "RosGridTelemetry"}],
        "notification": {"endpoint": {"uri": "http://history:8767/nobody", "accept": "application/json"}}})
    node.publish("/harvest/grid/draw_kw", 2.0, "Float32", keep=1)
    until(lambda: died, 8.0, 0.5)
    out.check("One subscription to the WHOLE entity, and the next change of 4 bytes ends the broker",
              died == ["139"], f"exit code {died[0] if died else 'none'}: a crash of Orion-LD, "
              "not of HARVEST")
    node.stop()
    returned = back()
    out.check("It is started again by itself", returned)

    def forget() -> bool:
        ask(f"{stack.orion}/ngsi-ld/v1/subscriptions/urn:ngsi-ld:Subscription:whole-entity", "DELETE")
        return True
    until(forget, 10.0, 0.3)
    count = len(died)

    other = stack.node()
    other.publish(speaker.TOPIC, text(62_600), keep=1)
    until(lambda: len(died) > count, 8.0, 0.5)
    out.check("One MESSAGE of 62,600 characters does the same as soon as anybody subscribes to it",
              died[count:] == ["139"], f"exit code {died[-1] if len(died) > count else 'none'}")
    other.stop()                        # it would deliver that message again
    back()
    count = len(died)
    silent = stack.node()
    silent.stream(speaker.TOPIC, [], 1.0, keep=1)
    until(lambda: len(died) > count, 8.0, 0.5)
    out.check("It was stored first, and so the broker ends again as soon as it finds a publisher on "
              "that topic, even one that sends nothing", len(died) > count)
    silent.stop()
    back()

    def remove() -> bool:
        ask(f"{stack.orion}/ngsi-ld/v1/entities/urn:ngsi-ld:{entity}", "DELETE")
        return True
    until(remove, 15.0, 0.3)
    count = len(died)
    last = stack.node()
    last.publish(speaker.RUN_TOPIC, speaker.run())
    last.publish(speaker.TOPIC, speaker.reading(3.0), keep=1)
    last.publish("/harvest/grid/draw_kw", 3.5, "Float32", keep=1)
    rows = until(lambda: (lambda r: r and float(r[-1]["value"]) == 3.0 and r)(
        stack.rows(speaker.run_id, "grid.draw_kw")), 15.0, 0.3)
    out.check("Without a publisher it stays up.  Once the entity is deleted, everything works again: "
              "broker, both kinds of value, history",
              rows and until(lambda: stack.data(entity, "drawKw") == 3.5, 5.0) and len(died) == count)
    sys.path.insert(0, str(REPO))
    from harvest_integrations.dds import manifest                   # noqa: PLC0415
    from harvest_integrations.fiware import client                  # noqa: PLC0415
    out.fact("limits", {
        "harvest_message_limit_bytes": manifest.MAX_TEXT,
        "harvest_entity_limit_bytes": manifest.MAX_ENTITY,
        "harvest_http_batch_limit_bytes": client.BATCH_BYTES, "entity_bytes_here": size})
    out.check("HARVEST's own limit for a message is far below both",
              manifest.MAX_TEXT < client.MAX_NOTIFICATION_BYTES // 3,
              f"{manifest.MAX_TEXT} bytes; the part 'faults' shows what happens to a larger one")


def sizes(stack: Stack, out: Report) -> None:
    """Where the two limits are."""
    with broker_deaths(stack) as died:
        _sizes(stack, out, died)


def reach(stack: Stack, out: Report) -> None:
    """Orion-LD keeps nothing for a receiver it has not found yet.  So how long
    does that take, for one that was there before the broker was started again,
    and for one that starts at the same time?"""
    topic, attribute = "/harvest/sandbox/command", "urn:ngsi-ld:RosSandboxCommand:main/attrs/command"
    waits: Dict[str, List[Optional[float]]] = {"there_before": [], "started_with_it": []}
    before: List[Node] = []
    number = holes = 0
    for _ in range(3):
        stack.compose("restart", "--timeout", "2", "orion")
        answered = stack.broker_back() or time.monotonic()
        ready = {node: answered for node in before}
        new: List[Node] = []

        def start() -> None:
            node = stack.node()
            node.listen(topic)
            ready[node] = time.monotonic()
            new.append(node)
        starts = [threading.Thread(target=start) for _ in range(3)]
        for thread in starts:
            thread.start()
        written: Dict[int, float] = {}
        try:
            while not written or time.monotonic() < min(written.values()) + 7.5:
                number += 1
                written[number] = time.monotonic()
                ask(f"{stack.orion}/ngsi-ld/v1/entities/{attribute}", "PATCH",
                    {"type": "Property", "value": {"data": json.dumps({"number": number})}})
                time.sleep(0.045)
        finally:
            for thread in starts:
                thread.join()
        time.sleep(0.5)
        for kind, nodes in (("there_before", before), ("started_with_it", new)):
            for node in nodes:
                got = [n for n in (json.loads(h["data"])["number"] for h in node.heard) if n in written]
                waits[kind].append(max(0.0, written[got[0]] - ready[node]) if got else None)
                holes += got[-1] - got[0] + 1 - len(got) if got else 0
        for node in before:
            node.stop()
        before = new
    for node in before:
        node.stop()
    every = [w for found in waits.values() for w in found]
    out.fact("reached_after_s", {kind: sorted(round(w, 2) for w in found if w is not None)
                                 for kind, found in waits.items()})
    out.check("After a restart of the broker every receiver is reached again within five seconds",
              len(every) == 15 and all(w is not None and w < 5.0 for w in every),
              ", ".join(f"{kind.replace('_', ' ')}: {sum(w is not None and w < 0.5 for w in found)} of "
                        f"{len(found)} at once, the last after {max((w or 0.0) for w in found):.1f} s"
                        for kind, found in waits.items()))
    out.check("From the first message it hears, it misses none", holes == 0, f"{holes} missing")


def early(stack: Stack, out: Report) -> None:
    """The broker accepts HTTP some milliseconds before its DDS module is ready.
    A write to a mapped attribute in between ends it.  Whether one hits that
    moment is chance: so it is counted, and what is checked is what follows."""
    probe = "urn:ngsi-ld:SizeProbe:1"
    ask(f"{stack.orion}/ngsi-ld/v1/entityOperations/upsert", "POST", [
        {"id": probe, "type": "SizeProbe", "pad": {"type": "Property", "value": 0}}])
    node, starts, found = stack.node(), 6, {}
    for name, attribute in (("mapped", "urn:ngsi-ld:RosSandboxCommand:main/attrs/command"),
                            ("not_mapped", f"{probe}/attrs/pad")):
        got = []
        with broker_deaths(stack) as died:
            for number in range(starts):
                stack.compose("kill", "orion")
                node.insist(f"http://orion:1026/ngsi-ld/v1/entities/{attribute}",
                            {"data": json.dumps({"number": number})})
                stack.compose("start", "orion")
                got.append(node.insisted())
            time.sleep(1.0)
            found[name] = {"starts": starts, "crashes": died.count("139"),
                           "accepted": sum(bool(g["accepted"]) for g in got),
                           "longest_s": max(g["took_s"] for g in got)}
        stack.broker_back()
    out.fact("written_at_once", found)
    mapped, other = found["mapped"], found["not_mapped"]
    out.check("Written to a mapped attribute from the first moment on and repeated: it gets through, "
              "even when the first try ended the broker", mapped["accepted"] == starts,
              f"{starts} starts, {mapped['crashes']} times the broker ended (exit code 139) and came "
              f"back; accepted after {mapped['longest_s']:.1f} s at the latest")
    out.check("The same with an attribute that is not mapped never ends it",
              other["accepted"] == starts and other["crashes"] == 0,
              f"{starts} starts, {other['crashes']} crashes")


def _halve(passes: Callable[[int], bool], low: int, high: int, step: int) -> Tuple[int, int]:
    """The largest size that passed and the smallest that did not, ``step`` apart."""
    if not passes(low) or passes(high):
        raise StackError(f"no limit between {low} and {high}")
    while high - low > step:
        middle = (low + high) // 2
        low, high = (middle, high) if passes(middle) else (low, middle)
    return low, high


def _sizes(stack: Stack, out: Report, died: List[str]) -> None:
    # Nobody subscribes to the descriptions of a tractor's sensors, so a large
    # one is stored without any notification.
    topic, entity = "/harvest/tractors/{}/sensors", "RosSensorSet:{}"
    node = stack.node()

    def stored_whole(size: int) -> bool:
        def attribute() -> Dict[str, Any]:
            return stack.entity(entity.format("tractor_1")).get("sensors", {})
        before = attribute().get("publishedAt")
        node.publish(topic.format("tractor_1"), "x" * size, keep=1)
        now = until(lambda: (lambda a: a.get("publishedAt") != before and a)(attribute()), 8.0, 0.02)
        if not now:
            raise StackError(f"a message of {size} characters did not arrive")
        said.add(now["value"]["data"] if len(now["value"]["data"]) != size else "")
        return len(now["value"]["data"]) == size
    said: set = set()
    whole, replaced = _halve(stored_whole, 60_000, 70_000, 1)
    out.check("ONE MESSAGE: up to a certain length the text is stored whole, one character more and "
              "the broker puts a remark in its place.  It does not end",
              said == {"", "too big string"} and not died,
              f"{whole} characters are stored, {replaced} become 'too big string'")

    uri, beside, codes = node.receive(9000), {}, []

    def forget(urn: str) -> None:
        def gone() -> bool:
            try:
                ask(f"{stack.orion}/ngsi-ld/v1/entities/{urn}", "DELETE")
            except urllib.error.HTTPError as exc:
                return exc.code == 404
            return True
        if not until(gone, 15.0, 0.3):
            raise StackError("the text that ended the broker could not be deleted")

    def restart() -> None:
        # Docker waits twice as long after every crash in a row, up to a minute.
        stack.compose("restart", "--timeout", "1", "orion")
        stack.broker_back()

    def delivered(size: int, urn: str, write: Callable[[int], Any], withdraw: Callable[[], Any]) -> bool:
        """Does the notification arrive, or does it end the broker?"""
        heard, deaths = len(node.heard), len(died)

        def arrived() -> List[int]:                     # deleting an entity notifies, too
            return [n["bytes"] for n in node.heard[heard:] if n["bytes"] > size]
        for _ in range(6):                              # best effort: one may get lost
            with contextlib.suppress(OSError):          # it may die before it answers
                write(size)
            if until(lambda: arrived() or len(died) > deaths, 2.0, 0.02):
                break
        if len(died) > deaths:
            codes.append(died[deaths])                  # what follows is the restart below
            # What ended it is stored, and ends it again if a publisher is there.
            withdraw()
            restart()
            forget(urn)
            return False
        if not arrived():
            raise StackError(f"{size} characters: neither a notification nor a crash")
        beside[urn] = arrived()[-1] - size              # what the body holds besides the text
        return True

    def limit(urn: str, attribute: str, write: Callable[[int], Any],
              withdraw: Callable[[], Any] = lambda: None) -> Dict[str, Any]:
        kind = urn.split(":")[2]
        ask(f"{stack.orion}/ngsi-ld/v1/subscriptions/", "POST", {
            "id": f"urn:ngsi-ld:Subscription:size-of-{kind}", "type": "Subscription",
            "entities": [{"id": urn, "type": kind}],
            "notification": {"attributes": [attribute],
                             "endpoint": {"uri": uri, "accept": "application/json"}}})
        codes.clear()
        low, high = _halve(lambda size: delivered(size, urn, write, withdraw), 60_000, 63_000, 1)
        if not delivered(low, urn, write, withdraw):
            raise StackError(f"{low} characters passed once, but not again")
        return {"passed_bytes": low + beside[urn], "ended_broker_bytes": high + beside[urn],
                "crashes": len(codes), "exit_codes": sorted(set(codes))}

    probe = "urn:ngsi-ld:SizeProbe:1"

    def over_plain_http(size: int) -> Any:
        return ask(f"{stack.orion}/ngsi-ld/v1/entityOperations/upsert", "POST", [
            {"id": probe, "type": "SizeProbe", "pad": {"type": "Property", "value": "x" * size}}])
    over_http = limit(probe, "pad", over_plain_http)
    # Best effort and volatile, so that nothing is delivered a second time.
    of_tractor_2 = f"urn:ngsi-ld:{entity.format('tractor_2')}"
    writing = (of_tractor_2, lambda size: node.publish(topic.format("tractor_2"), "x" * size, weak=True),
               lambda: node.withdraw(topic.format("tractor_2")))
    over_dds = limit(of_tractor_2, "sensors", *writing[1:])
    for way, found in (("written over HTTP, no DDS involved", over_http), ("written over DDS", over_dds)):
        out.check(f"ONE NOTIFICATION, {way}: up to a certain size it is delivered, a little more "
                  "and the broker ends", found["exit_codes"] == ["139"],
                  f"{found['passed_bytes']} bytes pass, {found['ended_broker_bytes']} end it")

    def found_again(size: int) -> Tuple[int, int]:
        """The broker starts again and finds the publisher of the text it holds.
        Returns how often that ended it, and how large the notification was."""
        heard, crashes = len(node.heard), died.count("139")     # the restart itself is another code

        def arrived() -> List[int]:
            return [n["bytes"] for n in node.heard[heard:] if n["bytes"] > size]
        restart()
        until(lambda: died.count("139") > crashes or arrived(), 10.0, 0.1)
        return died.count("139") - crashes, (arrived() or [0])[0]
    crashes, _ = found_again(over_dds["passed_bytes"] - beside[of_tractor_2])
    out.check("The largest that passed over DDS ends the broker at its next start, if its publisher is "
              "still there", crashes > 0, f"{over_dds['passed_bytes']} bytes had passed; then exit code 139")
    writing[2]()
    restart()
    forget(of_tractor_2)
    if not delivered(1000, *writing):
        raise StackError("a text of 1000 characters ended the broker")
    crashes, size = found_again(1000)
    longer = size - 1000 - beside[of_tractor_2]
    over_dds["longer_after_a_start_by_bytes"] = longer
    out.check("Because the notification it then sends is longer for the same text; a short one is harmless",
              0 < longer < 200 and crashes == 0, f"{longer} bytes: one field more, `ddsTypeName`")

    heard, deaths = len(node.heard), len(died)
    over_plain_http(replaced)
    until(lambda: len(node.heard) > heard, 5.0)
    time.sleep(1.0)
    held = ask(f"{stack.orion}/ngsi-ld/v1/entities/{probe}")["pad"]["value"]
    out.check("A single text above the first limit does not reach the second: the notification "
              "carries the remark, and the broker lives", len(died) == deaths and len(node.heard) > heard
              and node.heard[-1]["bytes"] < 1000,
              f"{replaced} characters over HTTP: {node.heard[-1]['bytes']} bytes notified, "
              f"{len(held)} characters stored")
    sys.path.insert(0, str(REPO))
    from harvest_integrations.dds import manifest                   # noqa: PLC0415
    from harvest_integrations.fiware import client                  # noqa: PLC0415
    least = min(over_http["passed_bytes"], over_dds["passed_bytes"])
    out.check("What HARVEST puts into one entity stays below all of this",
              max(manifest.MAX_ENTITY, client.MAX_ENTITY_BYTES, client.BATCH_BYTES) + longer < least,
              f"at most {max(manifest.MAX_ENTITY, client.MAX_ENTITY_BYTES)} bytes")
    out.fact("message_characters", {"stored": whole, "replaced": replaced, "by": "too big string"})
    out.fact("notification_bytes", {"http": over_http, "dds": over_dds})
    # Leave nothing behind that a later part of the same stack would find.
    node.stop()
    for kind in ("SizeProbe", "RosSensorSet"):
        ask(f"{stack.orion}/ngsi-ld/v1/subscriptions/urn:ngsi-ld:Subscription:size-of-{kind}", "DELETE")
    for urn in (probe, of_tractor_2, f"urn:ngsi-ld:{entity.format('tractor_1')}"):
        forget(urn)


# --------------------------------------------------------------------------- #
def side_by_side(chosen: List[str], args: argparse.Namespace) -> int:
    """Each part in a stack of its own, all at once.  The parts do not need each
    other; ``types`` even needs a broker that has seen nothing.  Only ``latency``
    waits until the rest has gone: it would measure their load."""
    merged: Dict[str, Any] = {}
    failed = 0
    with tempfile.TemporaryDirectory(prefix="harvest-ddstest-reports-") as folder:
        for group in ([n for n in chosen if n != "latency"], [n for n in chosen if n == "latency"]):
            running = []
            for name in group:
                report = Path(folder) / f"{name}.json"
                domain = 60 + (args.domain - 60 + 4 * chosen.index(name)) % 40
                running.append((report, subprocess.Popen(
                    [sys.executable, __file__, name, "--domain", str(domain), "--report", str(report)],
                    text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)))
            for report, process in running:
                print(process.communicate()[0].strip().rpartition("\nEvidence:")[0], flush=True)
                failed += process.returncode != 0
                if not report.exists():
                    continue
                found = json.loads(report.read_text(encoding="utf-8"))
                for part in found["parts"].values():
                    part["domain"] = found["domain"]
                merged = {**found, "parts": {**merged.get("parts", {}), **found["parts"]},
                          "passed": merged.get("passed", True) and found["passed"]}
        merged.pop("domain", None)
    checks = [c["ok"] for p in merged.get("parts", {}).values() for c in p["checks"]]
    print(f"\nTogether: {sum(checks)} of {len(checks)} checks passed in {len(chosen)} stacks.")
    if args.report and merged:
        args.report.write_text(json.dumps(merged, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"Evidence: {args.report}")
    return 1 if failed else 0


def facts_of(stack: Stack) -> Dict[str, Any]:
    def tell(*command: str) -> str:
        done = subprocess.run(command, text=True, capture_output=True, timeout=30.0)
        return done.stdout.strip() if done.returncode == 0 else "unknown"
    images = {}
    for name in ("fiware/orion-ld:1.13.0-PRE-1835", VULCANEXUS, stack.ros_image, "mongo:7.0"):
        images[name] = tell("docker", "image", "inspect", name, "--format",
                            "{{if .RepoDigests}}{{index .RepoDigests 0}}{{else}}{{.Id}}{{end}}")
    version = ask(f"{stack.orion}/version")
    return {"images": images, "broker": {k: version.get(k) for k in (
                "orionld version", "orion version", "branch", "Next File Descriptor") if version.get(k)},
            "broker_command": tell("docker", "inspect", f"{stack.name}-orion-1", "--format",
                                   "{{json .Config.Cmd}}"),
            "network": "a private Docker bridge network, UDP only; no host network, no host IPC, "
                       "no privileges",
            "domain": stack.domain, "docker": tell("docker", "version", "--format", "{{.Server.Version}}"),
            "revision": tell("git", "-C", str(REPO), "rev-parse", "--short", "HEAD")
            + (" with local changes" if tell("git", "-C", str(REPO), "status", "--porcelain") else "")}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("parts", nargs="*", metavar="part", help=", ".join(PARTS))
    parser.add_argument("--report", type=Path, help="write the evidence as JSON")
    parser.add_argument("--keep", action="store_true", help="leave the test stack running")
    parser.add_argument("--build", action="store_true", help="build HARVEST's images first")
    parser.add_argument("--parallel", action="store_true",
                        help="a stack for each part, all at once; latency alone at the end")
    parser.add_argument("--domain", type=int, default=random.randrange(60, 100),
                        help="DDS domain of the test stack")
    args = parser.parse_args()
    unknown = [p for p in args.parts if p not in PARTS]
    if unknown:
        parser.error(f"no such part: {unknown[0]} (there are: {', '.join(PARTS)})")
    chosen = [p for p in PARTS if not args.parts or p in args.parts]

    if args.parallel and len(chosen) > 1:
        return side_by_side(chosen, args)

    out, stack = Report(), Stack(args.domain, args.build)
    print(f"Test stack {stack.name}, DDS domain {stack.domain}", flush=True)
    facts: Dict[str, Any] = {}
    out.part("stack")
    try:
        try:
            stack.up()
        except StackError as exc:
            out.check("The test stack starts", False, str(exc))
            return 1
        out.check("The test stack starts", True, "project " + stack.name)
        facts = facts_of(stack)
        # Once: the mirror also creates the entity commands of the farm go
        # through, which must turn out unused at the end.
        until(lambda: stack.entity("FarmCommand:main"), 20.0, 0.5)
        stack.compose("stop", "--timeout", "3", "fiware-sync")
        for name in chosen:
            out.part(name)
            try:
                globals()[name](stack, out)
            except Exception as exc:                        # noqa: BLE001 -- said, not hidden
                out.check("The part ran to its end", False, f"{type(exc).__name__}: {exc}"[:400])
    finally:
        if args.keep and stack.harvest:
            print(f"\nLeft running at {stack.harvest} (broker {stack.orion}).  Remove it with:\n"
                  f"  docker compose -p {stack.name} --profile '*' down --volumes\n"
                  f"  rm -r {stack.folder}")
        else:
            stack.down()
    failed = out.failed
    total = sum(len(p["checks"]) for p in out.parts.values())
    print(f"\n{total - len(failed)} of {total} checks passed."
          + "".join(f"\n  FAILED  {name}" for name in failed))
    if args.report:
        for part in out.parts.values():
            part.pop("began", None)
        args.report.write_text(json.dumps({
            "schema": "harvest-dds-validation/1", "at": _dt.datetime.now(_dt.timezone.utc)
            .isoformat(timespec="seconds"), "passed": not failed, **facts, "parts": out.parts},
            indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"Evidence: {args.report}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
