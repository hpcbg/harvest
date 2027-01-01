"""The ROS 2 verdict: a heartbeat is no delivery, and "off" is no fault."""
import time
import unittest

from harvest_integrations import diagnostics, ros_health, sensor_streams
from harvest_integrations.dds import health as dds_health
from harvest_integrations.fiware.entities import integration_entity, iso_from_epoch
from tests.test_analytics_rules import RulesCase

SWITCH = {"supported": True, "wanted": True, "required": False, "service": "ros2-telemetry",
          "phase": "on", "since_unix": None, "asked_unix": None, "stopped_unix": None,
          "reason": None, "message": None, "next_action": None}
MOVING = {"session": "launch:a", "engine": "mujoco", "stale": False}


class HealthCase(unittest.TestCase):
    def setUp(self):
        self.clients = diagnostics.ClientRegistry()
        self.switch, self.motion = dict(SWITCH), dict(MOVING)
        #: What the running engine says about its camera topics (a CPU engine here).
        self.cameras = sensor_streams.summary(
            sensor_streams.unavailable(sensor_streams.NO_RENDERER))

    def report(self, telemetry=True, probe=True, arrived=1.0, started=100.0, **groups):
        """``arrived``: seconds since the last message, None = never one."""
        now = time.time()
        if telemetry:
            self.clients.report("ros2-telemetry", {
                "ros": {"domain_id": 42, "rmw": "rmw_fastrtps_cpp", "transport": "UDPv4",
                        "scope": "project"}, "source": {"missed": 3},
                "cameras": {"topics": [f"camera/{place}/{name}" for place in ("front", "rear")
                                       for name in ("camera_info", "image_raw")],
                            **self.cameras},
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
        self.assertEqual((got["state"], got["expected"], got["desired"]),
                         ("disabled", False, "off"))

    def test_the_last_reports_of_a_node_that_was_stopped_do_not_count(self):
        """They stay fresh for some seconds after Docker confirmed the stop."""
        self.report()
        self.switch.update(wanted=False, phase="stopping", since_unix=time.time())
        got = self.health()
        self.assertEqual((got["message"], got["stopped_unix"], got["disabled_unix"]),
                         ("Switching off.", None, None))
        now = time.time()
        self.switch.update(phase="off", since_unix=now, stopped_unix=now)
        got = self.health()
        self.assertEqual((got["state"], got["stopped_unix"], got["disabled_unix"]),
                         ("disabled", now, now))
        self.assertTrue(got["message"].startswith("Switched off."), got["message"])
        self.switch["since_unix"] -= 60                     # and somebody still reports
        self.assertIn("started in another way", self.health()["message"])

    # -- review finding 4: three answers that used to be one -----------------------
    def test_switched_off_is_confirmed_only_by_the_stop_itself(self):
        """"Off" since the controller began is an assumption: nobody stopped
        anything, and somebody may have started the node in another way."""
        self.switch.update(wanted=False, phase="off", since_unix=time.time() - 30)
        got = self.health()
        self.assertEqual((got["state"], got["desired"], got["disabled_unix"]),
                         ("disabled", "off", None))

    def test_a_stop_that_failed_is_a_fault_and_not_off(self):
        self.report()
        self.switch.update(wanted=False, phase="failed", since_unix=time.time(),
                           reason="stop_failed", message="It could not be stopped.",
                           next_action="Switch it off again.")
        got = self.health()
        self.assertEqual((got["state"], got["desired"], got["disabled_unix"], got["expected"]),
                         ("failed", "off", None, False))
        self.assertEqual((got["message"], got["next_action"]),
                         ("It could not be stopped.", "Switch it off again."))

    def test_without_a_controller_nobody_knows_what_was_asked_for(self):
        """A node that stops reporting where nothing controls it: that is what
        a crash looks like, so it is never called "switched off"."""
        self.switch = None
        self.clients.mark("ros2-bridge")
        got = self.health()
        self.assertEqual((got["expected"], got["desired"], got["disabled_unix"]),
                         (True, "unknown", None))
        self.clients = diagnostics.ClientRegistry()         # its heartbeat is gone
        got = self.health()
        self.assertEqual((got["state"], got["expected"], got["desired"], got["disabled_unix"]),
                         ("unavailable", False, "unknown", None))
        entity = integration_entity("ros2", got, observed_at="2026-06-01T08:00:00Z")
        self.assertEqual((entity["desired"]["value"], entity["disabledAt"]["value"]),
                         ("unknown", "none"))

    def test_a_controller_from_before_is_taken_at_its_word(self):
        """It runs on until the launcher is stopped, and says "off" without
        saying when Docker confirmed it."""
        del self.switch["stopped_unix"]
        self.switch.update(wanted=False, phase="off", since_unix=1_800_000_000.0)
        self.assertEqual(self.health()["disabled_unix"], 1_800_000_000.0)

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


class CameraTest(HealthCase):
    """The camera topics are the engine's.  The verdict repeats what the engine
    says about them; nothing here claims that a picture arrived."""
    TOPICS = ["camera/front/camera_info", "camera/front/image_raw",
              "camera/rear/camera_info", "camera/rear/image_raw"]

    def test_an_engine_without_a_renderer_publishes_none_and_says_why(self):
        self.report()
        cameras = self.health()["cameras"]
        self.assertEqual((cameras["topics"], cameras["available"], cameras["reason"]),
                         (self.TOPICS, False, "no_renderer"))
        self.assertIn("renders nothing", cameras["detail"])
        self.assertEqual(self.health()["state"], "delivering")          # and that is no fault

    def test_isaac_sim_publishes_them_on_demand(self):
        self.cameras = sensor_streams.summary(sensor_streams.checked({
            "available": True, "mode": "on_demand", "rate_hz": 5.0,
            "network": {"domain_id": "42", "scope": "loopback", "where": "Isaac Sim's node"},
            "sync": "reference_time", "tf_check": {"frames": 40, "max_m": 0.0001, "max_deg": 0.004},
            "streams": {"t1": {"front": {"state": "publishing", "subscribers": 2},
                               "rear": {"state": "idle", "subscribers": 0}},
                        "t2": {"front": {"state": "refused", "subscribers": 1},
                               "rear": {"state": "idle", "subscribers": 0}}}}))
        self.report()
        cameras = self.health()["cameras"]
        self.assertEqual((cameras["available"], cameras["mode"], cameras["rate_hz"]),
                         (True, "on_demand", 5.0))
        self.assertEqual((cameras["cameras"], cameras["publishing"], cameras["subscribed"],
                          cameras["refused"], cameras["failed"]), (4, 1, 2, 1, 0))
        for name in ("cameras", "publishing", "subscribed", "refused", "failed"):
            self.assertIsInstance(cameras[name], int, name)             # counts, not 2.0
        self.assertEqual(cameras["tf_check"], {"frames": 40, "max_m": 0.0001, "max_deg": 0.004,
                                               "outside": None, "withheld": None,
                                               "tolerance_m": None,
                                               "tolerance_deg": None})
        self.assertEqual(cameras["network"],
                         {"domain_id": "42", "scope": "loopback", "where": "Isaac Sim's node"})
        self.assertEqual(cameras["sync"], "reference_time")

    def test_nothing_said_is_nothing_known(self):
        self.cameras = sensor_streams.summary(None)
        self.report()
        cameras = self.health()["cameras"]
        self.assertEqual((cameras["topics"], cameras["available"]), (self.TOPICS, None))
        for junk in (None, "x", 7, {"topics": "x"}, {"cameras": float("inf"), "failed": -1,
                                                     "tf_check": {"frames": 1.5, "more": "x" * 999}}):
            self.clients.report("ros2-telemetry", {"cameras": junk})
            got = self.health()["cameras"]
            self.assertIsNone(got["available"])
            self.assertIsInstance(got["topics"], list)
            self.assertEqual((got["cameras"], got["failed"]), (None, None))
            self.assertEqual(set(got["tf_check"].values()), {None})
        self.clients = diagnostics.ClientRegistry()                       # and no telemetry node
        self.assertEqual(self.health()["cameras"]["topics"], [])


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
                         {"expected": True, "state": "delivering", "runId": "none",
                          "desired": "on", "disabledAt": "none"},
                         "nothing that was measured on ROS 2: that comes over DDS")

    def test_a_confirmed_stop_reaches_the_broker_with_its_time(self):
        self.switch.update(wanted=False, phase="off", since_unix=1_800_000_000.5,
                           stopped_unix=1_800_000_000.5)
        entity = integration_entity("ros2", self.health(), observed_at="2026-06-01T08:00:00Z")
        self.assertEqual({k: entity[k]["value"] for k in ("expected", "desired", "disabledAt")},
                         {"expected": False, "desired": "off",
                          "disabledAt": "2027-01-15T08:00:00.500Z"})
        # Switched on again, the time is taken back: left out it would stay in the broker.
        self.switch.update(wanted=True, phase="starting", stopped_unix=None)
        entity = integration_entity("ros2", self.health(), observed_at="2026-06-01T08:00:05Z")
        self.assertEqual((entity["desired"]["value"], entity["disabledAt"]["value"]), ("on", "none"))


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
