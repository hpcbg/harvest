"""One honest answer to "is ROS 2 working?", from three independent accounts.

* the CONTROLLER says what was asked for (switched on or off), whether
  starting it failed, and whether stopping it was CONFIRMED;
* the NODES say what they published (processes that run and answer);
* the PROBE, a subscriber in a process of its own, says what ARRIVED over DDS.

Only the last one is evidence of delivery.  A running container, a heartbeat or
a listed topic never counts as "delivering", and a topic that nobody has
sampled is shown as not verified.  What the CONTEXT BROKER took in over DDS is a
fourth account of its own (``dds/health.py``): it is read from the broker, and
nothing here is ever sent there.

This is about HARVEST's own publisher, ``ros2-telemetry`` (``ros2-bridge`` in
the launcher's `full` mode), which can be switched with every engine.  Isaac Sim
additionally exchanges its goals and poses through a bridge of its own on the
host's network; that one follows the simulation, and is only mentioned here.

Three things are kept apart, because the history decides by them where a farm
day's readings come from (analytics/origins.py):

``desired``        what an operator asked for: ``on``, ``off``, or ``unknown``
                   when nothing here controls the service (no controller, or it
                   does not answer)
``disabled_unix``  since when it is CONFIRMED off: switched off, and Docker
                   stopped the service then.  None in every other case -- also
                   when it was switched off and the stop failed
``expected``       it is in use as far as anybody can tell: asked for, or
                   running without a controller.  False does NOT mean it was
                   switched off: a publisher that died without a controller
                   looks the same.

States (``STATES``): ``unavailable`` this launch cannot switch it | ``disabled``
switched off, which is no fault | ``starting`` | ``failed`` it could not be
started, could not be stopped, or does not report | ``unverified`` it runs, and nothing says whether
its messages arrive | ``silent`` it publishes and nothing was ever received |
``interrupted`` it was received before and is not now | ``waiting`` it works; no
simulation is running, so there is no motion to send | ``delivering`` everything
that is due arrives.

Pure functions, standard library only.
"""
from __future__ import annotations

import time
from typing import Any, Dict, List, Optional

SCHEMA = "harvest-ros-health/1"
STATES = ("unavailable", "disabled", "starting", "failed", "unverified", "silent",
          "interrupted", "waiting", "delivering")

#: The nodes report every 2 s, the fleet snapshot is published every second and
#: motion five times a second.
REPORT_MAX_AGE_S, ARRIVAL_MAX_AGE_S = 8.0, 6.0
#: The fleet bridge reports every 5 s.
BRIDGE_MAX_AGE_S = 15.0
#: How long a service may take from the command to its first report (it compiles
#: its small package first), and a node to find its counterparts.
START_GRACE_S, FIRST_SAMPLE_S = 60.0, 12.0
ISAAC_BRIDGE_MAX_AGE_S = 20.0

MESSAGES = {
    "unavailable": "This launch has no control of the ROS 2 services.",
    "disabled": "Switched off. The simulation, FIWARE and Analytics go on without it.",
    "starting": "ROS 2 is starting.",
    "failed": "ROS 2 was switched on but does not report.",
    "unverified": "A bridge is running, but nothing confirms that its messages arrive.",
    "silent": "Topics are published, but not one message has arrived at a subscriber.",
    "interrupted": "Messages arrived before and do not arrive now.",
    "waiting": "Connected. No simulation is running, so there is no motion to publish.",
    "delivering": "Messages arrive at a subscriber.",
}


def _number(value: Any) -> Optional[float]:
    return float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else None


def _mapping(value: Any) -> Dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _fresh(info: Optional[Dict[str, Any]], limit_s: float) -> Optional[Dict[str, Any]]:
    """A client's status document, unless it is missing or old."""
    if info is None or info["age_s"] > limit_s:
        return None
    return _mapping(info.get("status"))


def document(clients: Any, controller: Optional[Dict[str, Any]] = None,
             motion: Optional[Dict[str, Any]] = None, now: Optional[float] = None
             ) -> Dict[str, Any]:
    """``clients``: the :class:`~harvest_integrations.diagnostics.ClientRegistry`.
    ``controller``: ``SimulatorControl.controller_status()``.  ``motion``: the
    ``/api/simulator/state`` document."""
    now = time.time() if now is None else now
    status = _mapping(_mapping(controller).get("status"))
    switch = _mapping(status.get("ros"))
    telemetry = _fresh(clients.latest("ros2-telemetry"), REPORT_MAX_AGE_S)
    probe = _fresh(clients.latest("ros2-probe"), REPORT_MAX_AGE_S)
    bridge = _fresh(clients.latest("ros2-bridge"), BRIDGE_MAX_AGE_S)
    isaac_fleet = _fresh(clients.latest("ros2-bridge-isaac"), BRIDGE_MAX_AGE_S)
    isaac = _fresh(clients.latest("isaac-bridge"), ISAAC_BRIDGE_MAX_AGE_S)
    bridge_age = clients.age_s("ros2-bridge")

    running = telemetry is not None or (bridge_age is not None and bridge_age < BRIDGE_MAX_AGE_S)
    # Without a controller a bridge that runs was started on purpose.
    expected = bool(switch.get("wanted")) or (running and not switch.get("supported"))
    desired = "unknown" if not switch.get("supported") else "on" if switch.get("wanted") else "off"
    stopped = _stopped(switch) if desired == "off" else None
    session = _mapping(motion)
    active = bool(session.get("session")) and not session.get("stale")

    topics = _topics(telemetry, probe, now)
    state, detail = _state(expected, switch, telemetry, probe, running, active, topics, now)
    ros = _mapping((telemetry or probe or bridge or {}).get("ros"))
    received = round(sum(row["received_hz"] or 0.0 for row in topics), 1)
    return {
        "schema": SCHEMA, "state": state, "expected": expected,
        "desired": desired, "disabled_unix": stopped,
        "required": bool(switch.get("required")) or (not switch and isaac is not None),
        "wanted": bool(switch.get("wanted")), "supported": bool(switch.get("supported")),
        "message": detail or MESSAGES[state], "next_action": _next_action(state, switch),
        "since_unix": _number(switch.get("since_unix")),
        # Docker confirmed the stop then: older messages are not from now.
        "stopped_unix": stopped,
        "engine": status.get("engine") or session.get("engine"),
        "service": (switch.get("service") if switch.get("supported") else
                    "ros2-bridge" if running else None),
        "read_only": not _mapping(bridge).get("accepts_commands"),
        "isaac_connected": isaac is not None,
        # Isaac Sim's own bridge: another service, on another network, and not
        # what the switch is about.  It takes fleet commands, as it always has.
        "isaac_channel": None if isaac_fleet is None else {
            "accepts_commands": bool(isaac_fleet.get("accepts_commands")),
            "scope": _mapping(isaac_fleet.get("ros")).get("scope")},
        "domain_id": ros.get("domain_id"), "rmw": ros.get("rmw"),
        "transport": ros.get("transport"), "scope": ros.get("scope"),
        "reports": {f"{name}_age_s": _age(clients, label) for name, label in (
            ("telemetry", "ros2-telemetry"), ("probe", "ros2-probe"),
            ("fleet_bridge", "ros2-bridge"), ("isaac_bridge", "isaac-bridge"))},
        "documents": _documents(bridge),
        "received_hz": received if probe is not None else None,
        "last_received_unix": max((row["last_received_unix"] for row in topics
                                   if row["last_received_unix"]), default=None),
        "missed_samples": _mapping(_mapping(telemetry).get("source")).get("missed"),
        "duplicate_publishers": [str(t) for t in (probe or {}).get("duplicate_publishers") or ()],
        "topics": topics,
        "cameras": _cameras(telemetry),
    }


def _cameras(telemetry: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """The camera topics, as the telemetry node passes on the ENGINE's account
    of them.  They are not that node's topics, the probe does not subscribe to
    them (a subscriber would make the simulator render), and so nothing here
    says that a picture ARRIVED: ``available`` is what the engine says it can
    do, ``publishing`` how many cameras it says it sends now."""
    told = _mapping(_mapping(telemetry).get("cameras"))
    network, check = _mapping(told.get("network")), _mapping(told.get("tf_check"))
    names = told.get("topics") if isinstance(told.get("topics"), (list, tuple)) else ()

    def count(value: Any) -> Optional[int]:
        number = _number(value)
        return int(number) if number is not None and 0 <= number < 1e9 and number == int(number) \
            else None
    return {
        "topics": [str(t) for t in names][:16],
        "available": told.get("available") if isinstance(told.get("available"), bool) else None,
        "reason": told.get("reason"), "detail": told.get("detail"),
        "mode": told.get("mode"), "rate_hz": _number(told.get("rate_hz")),
        "cameras": count(told.get("cameras")), "publishing": count(told.get("publishing")),
        "subscribed": count(told.get("subscribed")), "refused": count(told.get("refused")),
        "failed": count(told.get("failed")), "sync": told.get("sync"),
        "network": {key: network.get(key) for key in ("domain_id", "scope", "where")},
        "tf_check": {"frames": count(check.get("frames")), "max_m": _number(check.get("max_m")),
                     "max_deg": _number(check.get("max_deg")),
                     "outside": count(check.get("outside")),
                     "withheld": count(check.get("withheld")),
                     "tolerance_m": _number(check.get("tolerance_m")),
                     "tolerance_deg": _number(check.get("tolerance_deg"))},
    }


def _stopped(switch: Dict[str, Any]) -> Optional[float]:
    """Since when the service is known to be stopped, by Docker's own word."""
    if "stopped_unix" in switch:
        return _number(switch.get("stopped_unix"))
    # A controller from before it said so (it runs on until the launcher is
    # stopped): its "off" is the best there is.
    return _number(switch.get("since_unix")) if switch.get("phase") == "off" else None


def _documents(bridge: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """What the fleet bridge handed to ROS 2 for the context broker."""
    if bridge is None:
        return None
    def total(counts: Any) -> int:
        return sum(n for n in _mapping(counts).values() if isinstance(n, int))
    return {"stream": bridge.get("stream"), "topics": len(_mapping(bridge.get("documents"))),
            "published": total(bridge.get("published")), "errors": total(bridge.get("errors")),
            "too_large": bridge.get("too_large")}


def _age(clients: Any, label: str) -> Optional[float]:
    info = clients.latest(label)
    return None if info is None else round(info["age_s"], 1)


def _topics(telemetry: Optional[Dict[str, Any]], probe: Optional[Dict[str, Any]],
            now: float) -> List[Dict[str, Any]]:
    """Per kind of topic: what was sent, beside what arrived."""
    sent = _mapping(_mapping(telemetry).get("topics"))
    arrived = _mapping(_mapping(probe).get("groups"))
    rows = []
    for name in dict.fromkeys([*sent, *arrived]):
        out, came = _mapping(sent.get(name)), _mapping(arrived.get(name))
        last = _number(came.get("last_received_unix"))
        rows.append({
            "name": str(name), "type": out.get("type") or came.get("type"),
            "stamp": out.get("stamp"), "expected_hz": _number(out.get("expected_hz")),
            "sent": out.get("published"), "sent_hz": _number(out.get("rate_hz")),
            "sampled": name in arrived, "received": came.get("received"),
            "received_hz": _number(came.get("rate_hz")),
            "last_received_unix": last,
            "arriving": last is not None and now - last <= ARRIVAL_MAX_AGE_S,
            "latency_ms": _number(came.get("latency_ms")),
            "publishers": came.get("publishers"), "topics": came.get("topics"),
            "other_subscribers": came.get("other_subscribers")})
    return rows


def _state(expected, switch, telemetry, probe, running, active, topics, now):
    phase = switch.get("phase")
    since = _number(switch.get("since_unix"))
    if not expected:
        if phase == "stopping":
            return "disabled", "Switching off."
        if phase == "failed":
            # Asked to stop, and Docker did not confirm it: it may still publish.
            return "failed", switch.get("message") or "The ROS 2 service could not be stopped."
        if running and since is not None and now - since > BRIDGE_MAX_AGE_S:
            return "disabled", ("Switched off here, but a HARVEST node that was started in "
                                "another way still reports.")
        return ("disabled", None) if switch.get("supported") else ("unavailable", None)
    if phase == "preparing_image":
        return "starting", ("Preparing the ROS 2 image. This happens once and downloads "
                            "about 1.5 GB.")
    if phase == "failed":
        return "failed", switch.get("message")
    if phase == "starting" and telemetry is None:
        return "starting", None
    if telemetry is None or probe is None:
        # Asked for, and silent.  Right after the start that is normal.
        if since is not None and now - since < START_GRACE_S:
            return "starting", None
        if not running:
            return "failed", None
        return "unverified", (None if telemetry is None else
                              "Topics are published, but the subscriber that checks their "
                              "arrival does not report.")
    due = [row for row in topics if row["name"] == "fleet_snapshot"
           or (active and row["name"] == "odom")]
    names = {row["name"] for row in due}
    complete = "fleet_snapshot" in names and (not active or "odom" in names)
    if complete and all(row["arriving"] for row in due):
        return ("delivering", None) if active else ("waiting", None)
    began = _number(probe.get("started_unix"))
    if began is not None and now - began < FIRST_SAMPLE_S:
        return "starting", None
    if not any(row["received"] for row in topics):
        return "silent", None
    late = [row["name"] for row in due if not row["arriving"]] or (
        ["odom"] if active and "odom" not in names else ["fleet_snapshot"])
    return "interrupted", f"Not arriving now: {', '.join(late)}."


def _next_action(state: str, switch: Dict[str, Any]) -> Optional[str]:
    if state == "unavailable":
        return ("ROS 2 can be switched on here when HARVEST is started with "
                "./run_harvest_dashboard.sh.")
    if state in ("failed", "unverified"):
        return switch.get("next_action") or (
            "Read the service's log: ./run_harvest_dashboard.sh logs ros2-telemetry")
    if state in ("silent", "interrupted"):
        return ("Programs on both sides must use the same ROS_DOMAIN_ID and a UDP transport "
                "(docs/ros2-integration.md).")
    return None


__all__ = ["MESSAGES", "SCHEMA", "STATES", "document"]
