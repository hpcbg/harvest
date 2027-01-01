"""Switching HARVEST's ROS 2 node: fixed commands, operators only -- and never a
word to the simulator or to Isaac Sim's own bridge.

No Docker: the commands go to a recorder.  That the services really start,
stop and deliver is measured on an isolated stack (docs/ros2-integration.md).
"""
import ast
import json
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

import yaml

from harvest_integrations.control import controller, ros
from harvest_integrations.control.manager import SimulatorManager
from tests.test_simulator_api import ApiCase

REPO = Path(__file__).resolve().parents[1]


class Commands:
    """Stands in for ``subprocess``: remembers, and fails where it is told to."""

    def __init__(self):
        self.ran, self.fail, self.gate = [], {}, None

    def __call__(self, argv, env, timeout):
        self.ran.append(list(argv))
        if self.gate is not None:
            self.gate.wait(5)
        for word, result in self.fail.items():
            if word in argv:
                return result
        return 0, ""

    @property
    def services(self):
        """The Compose commands, in short: ("up", "ros2-telemetry")."""
        return [(argv[4], argv[-1]) for argv in self.ran if argv[1] == "compose"]


class SwitchCase(unittest.TestCase):
    def setUp(self):
        self.dir = Path(tempfile.mkdtemp())
        self.commands, self.isaac = Commands(), False
        self.ros = self.make()

    def make(self):
        return ros.RosTelemetry(REPO, self.dir, {"HARVEST_ROS_IMAGE": "test:ros"},
                                lambda: self.isaac, run=self.commands, log=lambda line: None)

    def settle(self, switch=None):
        switch = switch or self.ros
        deadline = time.time() + 5
        while time.time() < deadline:
            worker = switch._worker                              # noqa: SLF001
            if worker is None:
                return switch.status()
            worker.join(0.05)
        self.fail("the switch did not settle")


class TestSwitch(SwitchCase):
    def test_it_is_off_until_someone_asks(self):
        status = self.ros.status()
        self.assertEqual((status["wanted"], status["phase"], status["required"]),
                         (False, "off", False))
        self.assertEqual(self.commands.ran, [])

    def test_on_and_off_concern_one_service(self):
        self.assertTrue(self.ros.switch(True)["accepted"])
        self.assertEqual(self.settle()["phase"], "on")
        self.assertEqual(self.commands.services, [("up", "ros2-telemetry")])
        self.commands.ran.clear()
        self.ros.switch(False)
        self.assertEqual(self.settle()["phase"], "off")
        self.assertEqual(self.commands.services, [("stop", "ros2-telemetry")])

    def test_the_image_is_built_only_when_it_is_missing(self):
        self.ros.switch(True)
        self.settle()
        self.assertNotIn("build", [verb for verb, _ in self.commands.services])
        self.commands.fail = {"inspect": (1, "No such image")}
        self.ros.switch(True)
        self.assertEqual(self.settle()["phase"], "on")
        self.assertIn(("build", "ros2-telemetry"), self.commands.services)

    def test_failures_have_a_reason_and_an_instruction(self):
        for fail, want in (({"up": (1, "boom")}, "command_failed"),
                           ({"inspect": (1, ""), "build": (1, "no network")}, "image"),
                           ({"docker": (None, "no docker")}, "no_docker")):
            with self.subTest(reason=want):
                self.commands.fail = fail
                self.ros.switch(True)
                status = self.settle()
                self.assertEqual((status["phase"], status["reason"]), ("failed", want))
                self.assertTrue(status["message"] and status["next_action"])
        self.commands.fail = {}
        self.ros.switch(True)
        self.assertEqual((self.settle()["phase"], self.ros.status()["reason"]), ("on", None))

    def test_off_is_confirmed_by_docker_and_by_nothing_else(self):
        """Review finding 4: any exit code of the stop used to pass for "off"."""
        self.assertIsNone(self.ros.status()["stopped_unix"], "nobody stopped anything yet")
        self.ros.switch(True)
        self.assertIsNone(self.settle()["stopped_unix"])
        began = time.time()
        self.ros.switch(False)
        status = self.settle()
        self.assertEqual(status["phase"], "off")
        self.assertGreaterEqual(status["stopped_unix"], round(began, 3))
        self.assertLessEqual(status["asked_unix"], status["stopped_unix"] + 0.001,
                             "asked first, stopped after")
        self.ros.switch(True)                               # and it may run again
        self.assertIsNone(self.settle()["stopped_unix"])

    def test_a_stop_that_failed_is_not_off(self):
        self.ros.switch(True)
        self.settle()
        for fail, want in (({"stop": (1, "cannot stop container")}, "stop_failed"),
                           ({"stop": (124, "timed out")}, "stop_failed"),
                           ({"docker": (None, "no docker")}, "no_docker")):
            with self.subTest(reason=want):
                self.commands.fail = fail
                self.ros.switch(False)
                status = self.settle()
                self.assertEqual((status["phase"], status["reason"], status["stopped_unix"]),
                                 ("failed", want, None))
                self.assertTrue(status["message"] and status["next_action"])
        self.commands.fail = {}
        self.ros.switch(False)                              # the operator tries again
        status = self.settle()
        self.assertEqual((status["phase"], status["reason"]), ("off", None))
        self.assertIsNotNone(status["stopped_unix"])

    def test_quick_clicks_end_in_the_last_wish(self):
        self.commands.gate = threading.Event()
        self.ros.switch(True)
        for wish in (False, True, False):
            self.ros.switch(wish)
        self.commands.gate.set()
        self.assertEqual(self.settle()["phase"], "off")
        self.assertEqual(self.commands.services[-1], ("stop", "ros2-telemetry"))

    def test_it_outlives_a_restart_of_the_controller(self):
        self.ros.switch(True)
        self.settle()
        again = self.make()
        self.assertTrue(again.wanted)

    def test_isaac_sims_own_bridge_is_never_touched(self):
        """An Isaac Sim session lives on it, whatever becomes of the other."""
        self.isaac = True
        for wish in (True, False):
            self.assertTrue(self.ros.switch(wish)["accepted"])
            status = self.settle()
            self.assertEqual((status["required"], status["phase"]),
                             (True, "on" if wish else "off"))
        self.assertEqual({service for _, service in self.commands.services}, {"ros2-telemetry"})

    def test_auto_starts_nothing_that_would_have_to_be_downloaded(self):
        self.assertTrue(ros.image_present({}, self.commands))
        self.commands.fail = {ros.IMAGE: (1, "No such image")}
        self.assertTrue(ros.image_present({}, self.commands), "the base image is enough")
        self.commands.fail[ros.BASE_IMAGE] = (1, "No such image")
        self.assertFalse(ros.image_present({}, self.commands))


class TestFarmDay(SwitchCase):
    def test_only_isaac_sim_gets_a_bridge_of_its_own(self):
        self.assertEqual(ros.RosTelemetry.plan("isaac"), [ros.ISAAC_ON])
        for engine in ("lightweight", "mujoco"):
            self.assertEqual(ros.RosTelemetry.plan(engine), [ros.ISAAC_OFF])

    def test_no_farm_day_touches_or_waits_for_the_optional_part(self):
        """Its commands are not among those whose failure ends a session."""
        for engine in ("isaac", "lightweight", "mujoco"):
            for command in (ros.TELEMETRY_ON, ros.TELEMETRY_OFF, ros.TELEMETRY_BUILD):
                self.assertNotIn(command, ros.RosTelemetry.plan(engine))

    def test_the_commands_name_services_that_exist(self):
        services = yaml.safe_load((REPO / "docker-compose.yml").read_text())["services"]
        for argv in (ros.TELEMETRY_ON, ros.TELEMETRY_OFF, ros.TELEMETRY_BUILD, ros.ISAAC_ON,
                     ros.ISAAC_OFF):
            profile, service = argv[3], argv[-1]
            self.assertIn(profile, services[service]["profiles"])
            self.assertEqual(argv[:3], ["docker", "compose", "--profile"])


class TestStack(unittest.TestCase):
    """What docker-compose.yml promises about ROS 2 and the broker."""

    def setUp(self):
        self.services = yaml.safe_load((REPO / "docker-compose.yml").read_text())["services"]
        self.optional = self.services["ros2-telemetry"]
        self.ros = {n: s for n, s in self.services.items() if "Dockerfile.ros2" in str(s.get("build"))}

    def test_the_optional_node_can_only_listen(self):
        self.assertIn("accept_commands:=false", self.optional["command"])
        self.assertEqual(self.optional["volumes"], [".:/harvest:ro"])
        self.assertEqual(self.optional["cap_drop"], ["ALL"])
        for name, service in self.services.items():
            self.assertNotIn("privileged", service, name)
        self.assertNotIn("docker.sock", json.dumps(self.services))

    def test_the_nodes_can_leave_in_order(self):
        """ros2 launch ends its nodes on SIGINT and abandons them on SIGTERM."""
        launched = {n: s for n, s in self.ros.items() if "launch" in s["command"]}
        self.assertEqual(set(launched), {"ros2-telemetry", "ros2-bridge", "ros2-bridge-isaac"})
        for name, service in launched.items():
            self.assertEqual(service.get("stop_signal"), "SIGINT", name)

    def test_a_node_that_crashes_is_started_again(self):
        tree = ast.parse((REPO / "ros2_ws/src/harvest_ros/launch/bridge.launch.py").read_text())
        nodes = [n for n in ast.walk(tree) if isinstance(n, ast.Call)
                 and getattr(n.func, "id", "") == "Node"]
        self.assertEqual(len(nodes), 2)
        for node in nodes:
            self.assertIn("AGAIN", [getattr(k.value, "id", None) for k in node.keywords
                                    if k.arg is None])

    def test_nothing_waits_for_it(self):
        for name, service in self.services.items():
            self.assertNotIn("ros2-telemetry", service.get("depends_on") or {}, name)
        self.assertEqual(self.optional["profiles"], ["ros2-telemetry"], "in no other profile")

    def test_the_broker_and_the_node_share_a_network_and_a_domain_nobody_else_hears(self):
        broker = self.services["orion"]
        self.assertIn("-wip dds -mongocOnly", broker["command"])
        for service in (broker, self.optional, self.services["ros2-bridge"]):
            self.assertNotIn("network_mode", service)
            self.assertNotIn("ipc", service)
            self.assertEqual(service["environment"]["ROS_DOMAIN_ID"], "${ROS_DOMAIN_ID:-42}")
            self.assertEqual(service["environment"]["FASTDDS_BUILTIN_TRANSPORTS"], "UDPv4")
        self.assertNotIn("ports", self.services["mongodb"])
        self.assertEqual(broker["ports"], ["${ORION_BIND_ADDRESS:-127.0.0.1}:${ORION_PORT:-1026}:1026"],
                         "it takes commands and asks nobody for a password")

    def test_the_mapping_is_written_before_the_broker_starts(self):
        broker, mapping = self.services["orion"], self.services["dds-mapping"]
        self.assertEqual(broker["depends_on"]["dds-mapping"]["condition"],
                         "service_completed_successfully")
        self.assertIn("harvest_orionld:/root:ro", broker["volumes"])
        self.assertIn("harvest_orionld:/orionld", mapping["volumes"])
        self.assertIn("--output /orionld/.orionld", mapping["command"])
        self.assertEqual(mapping["profiles"], broker["profiles"])
        for name in ("harvest", "dds-mapping"):         # both must expect the same mapping
            for key in ("ROS_DOMAIN_ID", "HARVEST_CONFIG_PROFILE", "HARVEST_DDS_SANDBOX"):
                self.assertIn(key, self.services[name]["environment"], (name, key))

    def test_the_command_topic_of_the_test_stack_is_not_mapped_here(self):
        self.assertEqual(self.services["dds-mapping"]["environment"]["HARVEST_DDS_SANDBOX"],
                         "${HARVEST_DDS_SANDBOX:-0}")
        self.assertNotIn("sandbox:=", (REPO / "docker-compose.yml").read_text())

    def test_the_simulators_bridge_publishes_no_document_for_the_broker(self):
        command = self.services["ros2-bridge-isaac"]["command"]
        for argument in ("observations:=false", "telemetry:=false", "probe:=false"):
            self.assertIn(argument, command)

    def test_one_image_and_it_is_vulcanexus(self):
        self.assertEqual(sorted(self.ros), ["isaac-sim-stub", "ros2-bridge", "ros2-bridge-isaac",
                                            "ros2-telemetry"])
        for name, service in self.ros.items():
            self.assertEqual(service["image"], f"${{HARVEST_ROS_IMAGE:-{ros.IMAGE}}}", name)
        self.assertIn(f"ARG VULCANEXUS_IMAGE={ros.BASE_IMAGE}",
                      (REPO / "docker/Dockerfile.ros2").read_text())
        self.assertNotIn("/opt/ros/jazzy", (REPO / "docker-compose.yml").read_text())

    def test_the_simulators_topics_stay_on_this_computer_by_default(self):
        for name in ("ros2-bridge-isaac", "isaac-sim-stub"):
            profile = self.services[name]["environment"]["FASTDDS_DEFAULT_PROFILES_FILE"]
            self.assertEqual(profile, "/harvest/docker/fastdds/${HARVEST_DDS_SCOPE:-loopback}.xml")
        text = (REPO / "docker/fastdds/loopback.xml").read_text()
        self.assertIn("<address>127.0.0.1</address>", text)
        self.assertIn("<useBuiltinTransports>false</useBuiltinTransports>", text)
        self.assertTrue((REPO / "docker/fastdds/lan.xml").is_file())
        script = (REPO / "scripts/run_isaac_sim.sh").read_text()
        self.assertIn('DDS_SCOPE="${HARVEST_DDS_SCOPE:-loopback}"', script, "the same on both sides")
        launcher = (REPO / "run_harvest_dashboard.sh").read_text()
        self.assertIn('export HARVEST_DDS_SCOPE="${HARVEST_DDS_SCOPE:-loopback}"', launcher,
                      "publishing the dashboard does not publish the fleet's command topic")
        self.assertEqual(launcher.count("HARVEST_DDS_SCOPE="), 1, "and no mode sets it otherwise")


class TestManager(SwitchCase):
    def setUp(self):
        super().setUp()
        self.manager = SimulatorManager(REPO, run_dir=self.dir / "run", preview_dir=self.dir / "pre")

    def test_without_the_launchers_services_it_says_so(self):
        self.assertFalse(self.manager.status()["ros"]["supported"])
        self.assertEqual(self.manager.switch_ros(True)["reason"], "not_supported")

    def test_the_request_is_closed(self):
        self.manager.ros = self.ros
        for args in ({}, {"enabled": 1}, {"enabled": "yes"}, {"enabled": True, "service": "x"},
                     {"enabled": True, "argv": ["sh"]}):
            self.assertEqual(controller.dispatch(self.manager, {"op": "ros", "args": args}),
                             {"ok": False, "reason": "bad_request"}, args)
        reply = controller.dispatch(self.manager, {"op": "ros", "args": {"enabled": True}})
        self.assertTrue(reply["accepted"])
        self.settle()
        self.assertTrue(self.manager.status()["ros"]["wanted"])

    def test_an_isaac_session_counts_from_its_first_second(self):
        self.assertFalse(self.manager.isaac_active())
        self.manager._launching = {"engine": "isaac"}            # noqa: SLF001
        self.assertTrue(self.manager.isaac_active())
        for engine, want in (("isaac", True), ("mujoco", False), ("lightweight", False)):
            with mock.patch.object(self.manager, "record", return_value={"engine": engine}):
                self.assertEqual(self.manager.isaac_active(), want)


class TestRoute(ApiCase):
    def setUp(self):
        super().setUp()
        self.state = {"supported": True, "wanted": False, "required": False, "phase": "off",
                      "service": "ros2-telemetry", "since_unix": None, "reason": None,
                      "message": None, "next_action": None}
        plain, self.reply = self.controller.status, {"ok": True, "accepted": True}
        self.controller.status = lambda: {**plain(), "ros": self.state}
        answer = type(self.controller).__call__

        def scripted(controller_, operation, payload=None, timeout=3.0):
            if operation == "ros":
                controller_.calls.append((operation, payload))
                return {**self.reply, "ros": self.state}
            return answer(controller_, operation, payload, timeout)
        patcher = mock.patch.object(type(self.controller), "__call__", scripted)
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_an_operator_may_switch_it(self):
        self.assertIn("ros", self.status()["actions"])
        code, doc, _ = self.post("ros", {"enabled": True})
        self.assertEqual((code, doc["accepted"]), (202, True))
        self.assertEqual(self.controller.sent("ros"), [("ros", {"enabled": True})])
        self.assertEqual(self.controller.sent("start", "stop"), [], "the farm day goes on")

    def test_only_yes_or_no(self):
        for body in ({}, {"enabled": 1}, {"enabled": True, "domain": 3}):
            self.assertEqual(self.post("ros", body)[0], 400, body)
        self.assertEqual(self.controller.sent("ros"), [])

    def test_it_is_guarded_like_every_other_action(self):
        good = self.operator()
        for headers, want in (({**good, "Origin": "http://evil.example"}, 403),
                              ({k: v for k, v in good.items() if k != "X-HARVEST-CSRF"}, 403),
                              ({**good, "Content-Type": "text/plain"}, 415)):
            self.assertEqual(self.post("ros", {"enabled": True}, headers=headers)[0], want)
        self.assertEqual(self.controller.sent("ros"), [])

    def test_a_viewer_is_offered_nothing(self):
        viewer = {"X-Forwarded-For": "203.0.113.9"}
        self.assertEqual(self.status(viewer)["actions"], [])

    def test_with_isaac_sim_as_well(self):
        """That simulator has a bridge of its own."""
        self.state.update(required=True)
        self.assertIn("ros", self.status()["actions"])

    def test_a_refusal_is_passed_on(self):
        self.reply = {"ok": False, "accepted": False, "reason": "not_supported",
                      "message": "This controller does not manage the ROS 2 services."}
        code, doc, _ = self.post("ros", {"enabled": False})
        self.assertEqual((code, doc["error"]), (409, "not_supported"))

    def test_reading_switches_nothing(self):
        for path in ("/api/simulator/status", "/api/integrations/status", "/api/diagnostics"):
            code, doc, _ = self.call(path)
            self.assertEqual(code, 200, path)
            if path != "/api/simulator/status":
                self.assertEqual(doc["ros"]["state"], "disabled")
        self.assertEqual(self.controller.sent("ros", "start", "stop"), [])


if __name__ == "__main__":
    unittest.main()
