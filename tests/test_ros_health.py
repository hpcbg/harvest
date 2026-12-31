"""The ROS 2 verdict: a heartbeat is no delivery, and "off" is no fault."""
import time
import unittest

from harvest_integrations import diagnostics, ros_health
from harvest_integrations.dds import health as dds_health
from harvest_integrations.fiware.entities import integration_entity, iso_from_epoch
from tests.test_analytics_rules import RulesCase

SWITCH = {"supported": True, "wanted": True, "required": False, "service": "ros2-telemetry",
          "phase": "on", "since_unix": None, "reason": None, "message": None, "next_action": None}
MOVING = {"session": "launch:a", "engine": "mujoco", "stale": False}


class HealthCase(unittest.TestCase):
    def setUp(self):
        self.clients = diagnostics.ClientRegistry()
        self.switch, self.motion = dict(SWITCH), dict(MOVING)

    def report(self, telemetry=True, probe=True, arrived=1.0, started=100.0, **groups):
        """``arrived``: seconds since the last message, None = never one."""
        now = time.time()
        if telemetry:
            self.clients.report("ros2-telemetry", {
                "ros": {"domain_id": 42, "rmw": "rmw_fastrtps_cpp", "transport": "UDPv4",
                        "scope": "project"}, "source": {"missed": 3},
                "unsupported": [f"camera/{place}/{name}" for place in ("front", "rear")
                                for name in ("camera_info", "image_raw")],
                "topics": {"odom": {"published": 100, "rate_hz": 15.0, "type": "nav_msgs/msg/Odometry",
                                    "expected_hz": 5.0, "stamp": "the engine's step"}}})
        if probe:
            def group(age):
                return {"received": 0 if age is None else 90, "rate_hz": 0.0 if age is None else 14.9,
                        "last_received_unix": None if age is None else now - age,
                        "publishers": 3, "topics": 3, "other_subscribers": 1, "latency_ms": 12.0}
            ages = {"fleet_snapshot": arrived, "odom": arrived, **groups}
            self.clients.report("ros2-probe", {
                "started_unix": now - started, "duplicate_publishers": [],
                "groups": {name: group(age) for name, age in ages.items() if age != "absent"}})

    def health(self):
        controller = {"reachable": True, "status": {"engine": "mujoco", "ros": self.switch}} \
            if self.switch is not None else None
        return ros_health.document(self.clients, controller, self.motion)


class StateTest(HealthCase):
    def test_off_is_off_and_no_fault(self):
        self.switch.update(wanted=False, phase="off")
        got = self.health()
        self.assertEqual((got["state"], got["expected"]), ("disabled", False))

    def test_the_last_reports_of_a_node_that_was_stopped_do_not_count(self):
        """They stay fresh for some seconds after Docker confirmed the stop."""
        self.report()
        self.switch.update(wanted=False, phase="stopping", since_unix=time.time())
        got = self.health()
        self.assertEqual((got["message"], got["stopped_unix"]), ("Switching off.", None))
        self.switch.update(phase="off", since_unix=time.time())
        got = self.health()
        self.assertEqual((got["state"], got["stopped_unix"]), ("disabled", self.switch["since_unix"]))
        self.assertTrue(got["message"].startswith("Switched off."), got["message"])
        self.switch["since_unix"] -= 60                     # and somebody still reports
        self.assertIn("started in another way", self.health()["message"])

    def test_a_launch_without_control_names_the_prerequisite(self):
        self.switch = None
        got = self.health()
        self.assertEqual(got["state"], "unavailable")
        self.assertIn("./run_harvest_dashboard.sh", got["next_action"])

    def test_delivery_needs_a_subscriber_that_received(self):
        self.report()
        got = self.health()
        self.assertEqual(got["state"], "delivering")
        row = next(t for t in got["topics"] if t["name"] == "odom")
        self.assertEqual((row["sent_hz"], row["received_hz"], row["arriving"]), (15.0, 14.9, True))
        self.assertEqual((got["domain_id"], got["scope"], got["missed_samples"]), (42, "project", 3))

    def test_a_running_bridge_is_not_delivery(self):
        self.report(probe=False)
        self.assertEqual(self.health()["state"], "unverified")
        self.switch = None
        self.clients = diagnostics.ClientRegistry()
        self.clients.mark("ros2-bridge")                          # a heartbeat and nothing else
        got = self.health()
        self.assertEqual((got["state"], got["expected"]), ("unverified", True))

    def test_a_topic_nobody_received_is_not_verified(self):
        """Discovery without data: Fast DDS's shared-memory trap."""
        self.report(arrived=None)
        got = self.health()
        self.assertEqual(got["state"], "silent")
        self.assertFalse(any(t["arriving"] for t in got["topics"]))

    def test_messages_that_stop(self):
        self.report(arrived=30.0)
        self.assertEqual(self.health()["state"], "interrupted")
        self.report(odom=30.0)
        got = self.health()
        self.assertEqual(got["state"], "interrupted")
        self.assertIn("odom", got["message"])

    def test_without_a_simulation_no_motion_is_due(self):
        self.motion.update(session=None)
        self.report(odom=500.0)
        self.assertEqual(self.health()["state"], "waiting")

    def test_starting_has_an_end(self):
        self.switch.update(phase="starting", since_unix=time.time())
        self.assertEqual(self.health()["state"], "starting")
        self.switch.update(phase="on")
        self.assertEqual(self.health()["state"], "starting", "it compiles before it reports")
        self.switch.update(since_unix=time.time() - 300)
        self.assertEqual(self.health()["state"], "failed")

    def test_a_failed_start_says_why(self):
        self.switch.update(phase="failed", message="The image could not be prepared.",
                           next_action="Run this command.")
        got = self.health()
        self.assertEqual((got["state"], got["message"], got["next_action"]),
                         ("failed", "The image could not be prepared.", "Run this command."))

    def test_isaacs_own_channel_is_not_what_the_switch_is_about(self):
        """The bridge of the simulator reports, and HARVEST publishes nothing:
        to the history that means that readings come over HTTP."""
        self.switch.update(wanted=False, phase="off", required=True)
        self.clients.report("isaac-bridge", {"ros": {"domain_id": 42}})
        self.clients.report("ros2-bridge-isaac", {"accepts_commands": True,
                                                  "ros": {"scope": "loopback"}})
        got = self.health()
        self.assertEqual((got["state"], got["expected"], got["required"], got["service"]),
                         ("disabled", False, True, "ros2-telemetry"))
        # The service behind the switch never takes commands; Isaac's channel does.
        self.assertEqual((got["isaac_connected"], got["read_only"], got["isaac_channel"]),
                         (True, True, {"accepts_commands": True, "scope": "loopback"}))
        self.switch.update(wanted=True, phase="on")
        self.report()
        got = self.health()
        self.assertEqual((got["state"], got["expected"]), ("delivering", True))

    def test_what_was_handed_to_ros_for_the_broker(self):
        self.report()
        self.assertIsNone(self.health()["documents"])
        self.clients.report("ros2-bridge", {
            "accepts_commands": False, "stream": "s1", "documents": {"/a": 7, "/b": 9},
            "published": {"/a": 7, "/b": 9}, "too_large": 1, "errors": {}})
        got = self.health()
        self.assertEqual(got["documents"], {"stream": "s1", "topics": 2, "published": 16,
                                            "too_large": 1, "errors": 0})
        self.assertTrue(got["read_only"])
        self.assertIsNone(got["isaac_channel"])
        self.clients.report("ros2-bridge", {"accepts_commands": True})      # the `full` mode
        self.assertFalse(self.health()["read_only"])

    def test_unusable_reports_do_not_break_the_page(self):
        for junk in (None, [], "x", {"topics": 3, "groups": [1], "ros": "y", "source": 7,
                                     "documents": 4}):
            for client in ("ros2-telemetry", "ros2-probe", "ros2-bridge", "ros2-bridge-isaac"):
                self.clients.report(client, junk)
            self.assertIn(self.health()["state"], ros_health.STATES)


class RowTest(HealthCase):
    def row(self):
        document = diagnostics.collect(None, self.clients, ros=self.health())
        return next(s for s in document["services"] if s["name"] == "ROS 2 bridge")

    def test_every_state_has_a_word_on_the_page(self):
        self.assertEqual(set(diagnostics._ROS_ROW), set(ros_health.STATES))     # noqa: SLF001
        self.assertEqual(set(ros_health.MESSAGES), set(ros_health.STATES))
        self.assertEqual(set(diagnostics._DDS_ROW), set(dds_health.STATES))     # noqa: SLF001

    def test_healthy_only_when_messages_arrive(self):
        self.report(probe=False)
        self.assertEqual(self.row()["state"], diagnostics.UNKNOWN)
        self.report()
        self.assertEqual(self.row()["state"], diagnostics.HEALTHY)

    def test_nobody_is_told_to_relaunch_in_another_mode(self):
        self.switch.update(wanted=False, phase="off")
        document = diagnostics.collect(None, self.clients, ros=self.health())
        for service in document["services"]:
            if service["name"] in ("ROS 2 bridge", "Isaac Sim"):
                self.assertNotIn("run_harvest_dashboard.sh ", service["detail"], service["name"])


class EntityTest(HealthCase):
    def test_the_verdict_as_the_context_broker_gets_it(self):
        self.report()
        entity = integration_entity("ros2", self.health(), observed_at="2026-06-01T08:00:00Z")
        self.assertEqual((entity["id"], entity["type"]),
                         ("urn:ngsi-ld:IntegrationHealth:ros2", "IntegrationHealth"))
        self.assertEqual({k: v["value"] for k, v in entity.items() if isinstance(v, dict)},
                         {"expected": True, "state": "delivering", "runId": "none"},
                         "nothing that was measured on ROS 2: that comes over DDS")


class AlertTest(RulesCase):
    """From the entity through the history to the rule, as on a running stack."""

    def reports(self, cycles, state, expected=True):
        for _ in range(cycles):
            entity = integration_entity("ros2", {"state": state, "expected": expected},
                                        self.farm.run, iso_from_epoch(self.farm.ms / 1000.0))
            self.engine.observe(self.history.take(self.farm.entities() + [entity], self.farm.ms))
            self.second()
            self.farm.tick()

    def test_switched_off_never_alarms(self):
        self.reports(60, "disabled", expected=False)
        self.assertEqual(self.alerts("ros.degraded"), [])

    def test_an_interruption_is_one_episode_that_ends(self):
        self.reports(10, "delivering")
        self.reports(5, "interrupted")                      # 10 s: may recover by itself
        self.assertEqual(self.alerts("ros.degraded"), [])
        self.reports(20, "interrupted")
        [alert] = self.alerts("ros.degraded")
        self.assertEqual((alert["state"], alert["asset_id"]), ("open", "ros2"))
        self.reports(10, "delivering")
        [alert] = self.alerts("ros.degraded")
        self.assertEqual(alert["state"], "resolved")
        self.assertEqual(self.rules_seen(), ["ros.degraded"], "and nothing about the farm")

    def test_a_bridge_nobody_can_verify_is_not_judged(self):
        self.reports(60, "unverified")
        self.assertEqual(self.alerts("ros.degraded"), [])


if __name__ == "__main__":
    unittest.main()
