"""The simulator-control HTTP routes, the operator access rules and the
farm-day hold -- CPU only, no Docker, no Isaac.

The controller behind the server here is either a scripted stand-in (to test
the HTTP layer alone) or the real controller with tests/support/fake_simulator
(TEST FIXTURE).  The access model on a real Docker NAT is checked separately,
on a running stack; see the test report.
"""
import json
import threading
import time
import unittest
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer

import server
from harvest_integrations import motion, simstate
from harvest_integrations.control import access, client, service
from harvest_integrations.simulators.isaac import contract
from harvest_integrations.visualization import camera as rig
from tests.test_live_tasks import CFG, FakeRuntime
from harvest_integrations.tasks import LiveTaskService

TOKEN = "t" * 40


class ScriptedController:
    """Answers like the host controller, and records what it was asked."""

    def __init__(self):
        self.calls = []
        self.down = None
        self.process = "stopped"
        self.camera_reply = {"ok": True, "accepted": True, "command_id": 7,
                             "session_id": "sess0001"}

    def status(self):
        running = self.process == "running"
        return {"process": self.process, "managed": self.process != "stopped",
                "stage": "live" if running else None, "stage_label": None,
                "launch_id": "launch01" if running else None, "started_unix": time.time(),
                "session_id": "sess0001" if running else None, "reason": None,
                "message": None, "next_action": None, "retryable": None,
                "day_ready": running, "can_reset_day": True,
                "camera": {"session_id": "sess0001", "applied_id": 0, "pending_id": None,
                           "applied": {"preset": "whole_farm", "is_default": True},
                           "capabilities": {"presets": list(rig.PRESETS),
                                            "tractors": ["tractor_1"], "tasks": []},
                           "notice": None, "shared": True} if running else None}

    def __call__(self, operation, payload=None, timeout=3.0):
        if self.down:
            raise client.ControllerUnavailable(self.down)
        self.calls.append((operation, payload or {}))
        if operation == "status":
            return {"ok": True, "status": self.status()}
        if operation == "start":
            if self.process in ("starting", "running") and not (payload or {}).get("restart"):
                return {"ok": True, "accepted": False, "duplicate": True, "status": self.status()}
            self.process = "starting"
            return {"ok": True, "accepted": True, "duplicate": False, "status": self.status()}
        if operation == "camera":
            return dict(self.camera_reply)
        return {"ok": False, "reason": "bad_request"}

    def sent(self, *operations):
        return [c for c in self.calls if c[0] in operations]


class ApiCase(unittest.TestCase):
    configured = True

    def setUp(self):
        self.controller = ScriptedController()
        self.control = service.SimulatorControl(
            configured=self.configured,
            operator_access=access.OperatorAccess(operator_token=TOKEN),
            requester=self.controller)
        saved = (server._CONTROL, server._TASK_SERVICE, server._TASK_SERVICE_ERROR)
        server._CONTROL = self.control
        self.addCleanup(lambda: setattr(server, "_CONTROL", saved[0]))
        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), server.Handler)
        self.base = f"http://127.0.0.1:{self.httpd.server_address[1]}"
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()
        self.addCleanup(self.httpd.server_close)
        self.addCleanup(self.httpd.shutdown)

    def call(self, path, body=None, headers=None, method=None, raw=None):
        data = raw if raw is not None else (json.dumps(body).encode() if body is not None else None)
        request = urllib.request.Request(self.base + path, data=data, method=method,
                                         headers=headers or {})
        try:
            with urllib.request.urlopen(request, timeout=10) as reply:
                return reply.status, json.loads(reply.read() or b"{}"), reply.headers
        except urllib.error.HTTPError as error:
            text = error.read()
            return error.code, (json.loads(text) if text else {}), error.headers

    def status(self, headers=None):
        return self.call("/api/simulator/status", headers=headers)[1]

    def operator(self, **extra):
        """Headers of a legitimate mutation from this dashboard's own page."""
        return {"Origin": self.base, "Content-Type": "application/json",
                "X-HARVEST-CSRF": self.status()["csrf"], **extra}

    def post(self, action, body, headers=None, **kwargs):
        return self.call("/api/simulator/" + action, body,
                         self.operator() if headers is None else headers, "POST", **kwargs)


class TestStatus(ApiCase):
    def test_document_shape_and_no_side_effects(self):
        code, doc, headers = self.call("/api/simulator/status")
        self.assertEqual(code, 200)
        self.assertEqual(doc["schema"], "harvest-simulator/1")
        self.assertEqual(doc["control"], {"configured": True, "reachable": True,
                                          "reason": None, "message": None})
        self.assertEqual((doc["role"], doc["can_control"]), ("local_operator", True))
        self.assertEqual(doc["actions"], ["start", "recheck"])
        self.assertEqual(doc["simulator"]["process"], "stopped")
        self.assertIn("preview", doc)
        self.assertIsNone(headers.get("Access-Control-Allow-Origin"))
        self.assertIn("no-store", headers.get("Cache-Control"))
        for _ in range(5):
            self.status()
        self.assertEqual(self.controller.sent("start", "stop", "camera"), [])

    def test_unreachable_controller_is_unknown_not_stopped(self):
        self.controller.down = "no_socket"
        doc = self.status()
        self.assertFalse(doc["control"]["reachable"])
        self.assertEqual(doc["control"]["reason"], "no_socket")
        self.assertTrue(doc["control"]["message"])
        self.assertEqual(doc["simulator"]["process"], "unknown")
        self.assertEqual(doc["actions"], [])
        code, body, _ = self.post("start", {}, headers={
            "Origin": self.base, "Content-Type": "application/json",
            "X-HARVEST-CSRF": doc["csrf"]})
        self.assertEqual((code, body["error"]), (503, "controller_unreachable"))

    def test_cross_origin_reads_are_refused(self):
        code, body, headers = self.call("/api/simulator/status",
                                        headers={"Origin": "http://evil.example"})
        self.assertEqual(code, 403)
        self.assertNotIn("csrf", body)
        self.assertIsNone(headers.get("Access-Control-Allow-Origin"))
        code, _body, headers = self.call("/api/simulator/start", method="OPTIONS", headers={
            "Origin": "http://evil.example", "Access-Control-Request-Method": "POST"})
        self.assertEqual(code, 403)
        self.assertIsNone(headers.get("Access-Control-Allow-Origin"))

    def test_running_offers_camera_and_new_day(self):
        self.controller.process = "running"
        doc = self.status()
        self.assertEqual(doc["actions"], ["camera", "restart_day", "stop"])
        self.assertEqual(doc["camera"]["session_id"], "sess0001")
        self.assertEqual(doc["simulator"]["session_id"], "sess0001")


class TestStart(ApiCase):
    def test_start_is_202_then_duplicate_200_and_reaches_the_controller_once(self):
        code, doc, _ = self.post("start", {})
        self.assertEqual((code, doc["accepted"], doc["duplicate"]), (202, True, False))
        self.assertEqual(doc["simulator"]["process"], "starting")
        code, doc, _ = self.post("start", {})
        self.assertEqual((code, doc["accepted"], doc["duplicate"]), (200, False, True))
        self.assertEqual(self.controller.sent("start"), [("start", {}), ("start", {})])

    def test_only_an_empty_object_is_accepted(self):
        # (five requests: the route is rate-limited BEFORE its body is read)
        for body in ({"argv": ["/bin/sh"]}, {"restart": True}, [], "x"):
            with self.subTest(body=body):
                code, doc, _ = self.post("start", body)
                self.assertEqual(code, 400)
        code, doc, _ = self.post("start", None, raw=b"{not json")
        self.assertEqual(code, 400)
        self.assertEqual(self.controller.sent("start"), [])

    def test_every_missing_defence_is_refused_before_the_controller(self):
        good = self.operator()
        cases = {
            "no origin": ({k: v for k, v in good.items() if k != "Origin"}, 403, "cross_origin"),
            "other origin": ({**good, "Origin": "http://evil.example"}, 403, "cross_origin"),
            "null origin": ({**good, "Origin": "null"}, 403, "cross_origin"),
            "cross-site fetch": ({**good, "Sec-Fetch-Site": "cross-site"}, 403, "cross_origin"),
            "form content type": ({**good, "Content-Type": "application/x-www-form-urlencoded"},
                                  415, "content_type"),
            "text content type": ({**good, "Content-Type": "text/plain"}, 415, "content_type"),
            "no csrf": ({k: v for k, v in good.items() if k != "X-HARVEST-CSRF"}, 403, "csrf"),
            "wrong csrf": ({**good, "X-HARVEST-CSRF": "0" * 64}, 403, "csrf"),
            "behind a proxy": ({**good, "X-Forwarded-For": "127.0.0.1"}, 403, "operator_required"),
            "forwarded": ({**good, "Forwarded": "for=127.0.0.1"}, 403, "operator_required"),
            "rebinding host": ({**good, "Host": "evil.example", "Origin": "http://evil.example"},
                               403, "operator_required"),
        }
        for name, (headers, status, error) in cases.items():
            with self.subTest(case=name):
                code, body, _ = self.post("start", {}, headers=headers)
                self.assertEqual((code, body["error"]), (status, error))
                self.assertTrue(body["message"])
        self.assertEqual(self.controller.sent("start"), [])

    def test_body_size_is_bounded(self):
        code, body, _ = self.post("start", {"pad": "x" * 5000})
        self.assertEqual((code, body["error"]), (413, "too_large"))
        self.assertEqual(self.controller.sent("start"), [])

    def test_start_is_rate_limited(self):
        codes = [self.post("start", {})[0] for _ in range(12)]
        self.assertIn(429, codes)
        self.assertLessEqual(len(self.controller.sent("start")), 7)

    def test_new_day_needs_the_explicit_confirmation(self):
        self.controller.process = "running"
        for body in ({}, {"confirm": True}, {"confirm": "yes"}):
            self.assertEqual(self.post("restart-day", body)[0], 400)
        self.assertEqual(self.controller.sent("start"), [])
        code, doc, _ = self.post("restart-day", {"confirm": "new_farm_day"})
        self.assertEqual((code, doc["accepted"]), (202, True))
        self.assertEqual(self.controller.sent("start"), [("start", {"restart": True})])

    def test_unknown_action_and_wrong_method(self):
        self.assertEqual(self.post("shell", {})[0], 404)
        # Stop exists, but only for a named session: an empty body stops nothing.
        self.assertEqual(self.post("stop", {})[0], 400)
        self.assertEqual(self.controller.sent("start", "stop"), [])


class TestCamera(ApiCase):
    def setUp(self):
        super().setUp()
        self.controller.process = "running"

    def test_each_documented_payload_is_forwarded_once(self):
        for body in ({"session_id": "sess0001", "preset": "whole_farm"},
                     {"session_id": "sess0001", "preset": "follow_tractor", "target_id": "tractor_1"},
                     {"session_id": "sess0001", "yaw": 15},
                     {"session_id": "sess0001", "pitch": -10},
                     {"session_id": "sess0001", "zoom": 0.85}):
            with self.subTest(body=body):
                before = len(self.controller.sent("camera"))
                code, reply, _ = self.post("camera", body)
                self.assertEqual((code, reply["accepted"], reply["command_id"]), (202, True, 7))
                self.assertEqual(len(self.controller.sent("camera")), before + 1)

    def test_invalid_input_never_reaches_the_controller(self):
        cases = [({"preset": "whole_farm"}, "session_required"),
                 ({"session_id": "sess0001"}, "one_operation"),
                 ({"session_id": "sess0001", "yaw": 5, "pitch": 5}, "one_operation"),
                 ({"session_id": "sess0001", "yaw": 5, "eye": [0, 0, 0]}, "unknown_field"),
                 ({"session_id": "sess0001", "yaw": 1e9}, "out_of_range"),
                 ({"session_id": "sess0001", "yaw": "15"}, "bad_number"),
                 ({"session_id": "sess0001", "preset": "follow_tractor"}, "target_required"),
                 ({"session_id": "sess0001", "preset": "launch_missiles"}, "unknown_preset")]
        for body, reason in cases:
            with self.subTest(body=body):
                code, reply, _ = self.post("camera", body)
                self.assertEqual((code, reply["error"], reply["accepted"]), (422, reason, False))
                self.assertTrue(reply["message"])
        # NaN and Infinity are not JSON; Python's parser would accept them.
        code, reply, _ = self.post("camera", None, raw=b'{"session_id":"sess0001","yaw":NaN}')
        self.assertEqual((code, reply["error"]), (422, "bad_number"))
        self.assertEqual(self.controller.sent("camera"), [])

    def test_a_controller_refusal_is_actionable(self):
        self.controller.camera_reply = {"ok": False, "accepted": False,
                                        "reason": "stale_session", "session_id": "sess0002",
                                        "message": rig.REASONS["stale_session"]}
        code, reply, _ = self.post("camera", {"session_id": "sess0001", "yaw": 15})
        self.assertEqual((code, reply["error"], reply["session_id"]),
                         (409, "stale_session", "sess0002"))
        self.assertIn("restarted", reply["message"])


class TestViewersAndSignIn(ApiCase):
    def setUp(self):
        super().setUp()
        # A dashboard published to the network from a container: nobody is a
        # local operator, however the request is dressed up.
        self.control.access.in_container = True
        self.control.access.published_bind = "0.0.0.0"
        self.control.access.gateway = "172.18.0.1"

    def test_a_viewer_can_watch_and_change_nothing(self):
        self.controller.process = "running"
        doc = self.status()
        self.assertEqual((doc["role"], doc["can_control"], doc["csrf"]), ("viewer", False, None))
        self.assertEqual(doc["actions"], [])
        self.assertTrue(doc["sign_in_available"])
        self.assertEqual(doc["simulator"]["process"], "running")     # still told the truth
        self.assertIsNotNone(doc["camera"])
        headers = {"Origin": self.base, "Content-Type": "application/json"}
        for action, body in (("start", {}), ("restart-day", {"confirm": "new_farm_day"}),
                             ("camera", {"session_id": "sess0001", "yaw": 15})):
            code, reply, _ = self.post(action, body, headers=headers)
            self.assertEqual((code, reply["error"]), (403, "operator_required"))
        self.assertEqual(self.controller.sent("start", "camera"), [])

    def test_operator_signs_in_with_the_token_and_gets_a_strict_cookie(self):
        headers = {"Origin": self.base, "Content-Type": "application/json"}
        code, reply, _ = self.post("session", {"token": "wrong"}, headers=headers)
        self.assertEqual((code, reply["error"]), (403, "sign_in_failed"))
        code, reply, got = self.post("session", {"token": TOKEN}, headers=headers)
        self.assertEqual(code, 200)
        cookie = got.get("Set-Cookie")
        for attribute in ("HttpOnly", "SameSite=Strict", "Path=/api/simulator"):
            self.assertIn(attribute, cookie)
        self.assertNotIn(TOKEN, cookie)
        session = cookie.split(";")[0]
        doc = self.status({"Cookie": session})
        self.assertEqual((doc["role"], doc["can_control"]), ("operator", True))
        self.assertEqual(doc["actions"], ["start", "recheck"])
        self.assertFalse(doc["sign_in_available"])
        good = {**headers, "Cookie": session, "X-HARVEST-CSRF": doc["csrf"]}
        self.assertEqual(self.post("start", {}, headers=good)[0], 202)
        # The CSRF token belongs to THAT session; the cookie alone is not enough.
        self.assertEqual(self.post("start", {}, headers={**headers, "Cookie": session})[1]["error"], "csrf")
        self.assertEqual(self.post("start", {}, headers={**good, "Cookie": "harvest_operator=" + "a" * 43})[1]["error"],
                         "operator_required")

    def test_sign_in_is_same_origin_json_only_and_rate_limited(self):
        self.assertEqual(self.post("session", {"token": TOKEN}, headers={
            "Origin": "http://evil.example", "Content-Type": "application/json"})[1]["error"],
            "cross_origin")
        self.assertEqual(self.post("session", {"token": TOKEN}, headers={
            "Origin": self.base, "Content-Type": "text/plain"})[1]["error"], "content_type")
        self.assertEqual(self.post("session", {"token": TOKEN, "x": 1}, headers={
            "Origin": self.base, "Content-Type": "application/json"})[0], 400)
        codes = [self.post("session", {"token": "guess%d" % i}, headers={
            "Origin": self.base, "Content-Type": "application/json"})[0] for i in range(10)]
        self.assertIn(429, codes)

    def test_the_token_never_appears_in_a_url_or_a_status_document(self):
        self.assertNotIn(TOKEN, json.dumps(self.status()))
        page = server.DASHBOARD.read_text()
        self.assertNotRegex(page, r"[?&]token=")       # the page never builds a URL with it
        self.assertIn('type="password"', page)


class TestNotConfigured(ApiCase):
    configured = False

    def test_legacy_launches_have_no_control_and_keep_operations_as_the_landing_view(self):
        doc = self.status()
        self.assertEqual(doc["control"]["configured"], False)
        self.assertEqual((doc["can_control"], doc["actions"], doc["csrf"]), (False, [], None))
        code, reply, _ = self.post("start", {}, headers={
            "Origin": self.base, "Content-Type": "application/json"})
        self.assertEqual((code, reply["error"]), (409, "not_configured"))
        self.assertEqual(self.controller.calls, [])
        with urllib.request.urlopen(self.base + "/") as reply:
            self.assertIn('<meta name="harvest-landing" content="ops">', reply.read().decode())


class TestIsaacLaunchIdentity(ApiCase):
    """Isaac Sim reports through its ROS 2 bridge.  What an earlier launch
    measured, and what arrives after a newer frame, is refused at the door,
    before a task is touched (review finding 6, docs/phase4-handoff.md 18).

    The frames are built the way the simulator and the bridge build them
    (simulators/isaac/contract.py); the door and the task service are real."""

    def setUp(self):
        super().setUp()
        self.launch = "launch01"
        scripted = self.controller.status
        self.controller.process = "running"
        self.controller.status = lambda: {**scripted(), "engine": "isaac",
                                          "launch_id": self.launch}
        self.runtime = FakeRuntime()
        self.service = LiveTaskService(CFG, self.runtime, tick_period_s=3600.0)
        self.addCleanup(self.service.stop)
        self.service.tick()
        self.tractor, self.task = next(iter(self.service.document()["assignments"].items()))
        saved = (server._TASK_SERVICE, server._SIM_STATE, server._MOTION)
        server._TASK_SERVICE, server._SIM_STATE = self.service, simstate.SimStateStore()
        server._MOTION = motion.MotionTracker()
        self.addCleanup(lambda: (setattr(server, "_TASK_SERVICE", saved[0]),
                                 setattr(server, "_SIM_STATE", saved[1]),
                                 setattr(server, "_MOTION", saved[2])))
        self.first = contract.Speaker("process-1", launch_id="launch01")

    @classmethod
    def tearDownClass(cls):
        if server._FLEET_RUNTIME is not None:
            server._FLEET_RUNTIME.close()
            server._FLEET_RUNTIME = None

    def frame(self, speaker, **physical):
        """One telemetry message of the simulator, as the bridge hands it on."""
        location = next(r["location"] for r in self.service.document()["tasks"]
                        if r["id"] == self.task)
        row = {"kind": "tractor", "pose": location, "task_id": self.task, "at_task": False,
               "task_progress_pct": 0.0, "task_complete": False, **physical}
        return contract.progress_report(contract.telemetry_message(
            {"kind": "isaac", "state": "running"}, {self.tractor: row}, "fp", {}, speaker))

    def send(self, report):
        self.control.controller_status(max_age_s=0.0)       # the door asks the controller anew
        time.sleep(0.01)
        code, body, _ = self.call("/api/tasks/progress", report,
                                  {"Content-Type": "application/json"}, "POST")
        self.service.tick()
        return body.get("accepted", code == 200 and "reason" not in body), body.get("reason")

    def state(self):
        return next(r["state"] for r in self.service.document()["tasks"] if r["id"] == self.task)

    def test_the_frames_say_who_sent_them_and_in_which_order(self):
        one, two = self.frame(self.first), self.frame(self.first)
        self.assertEqual([(f["launch_id"], f["session_id"], f["seq"]) for f in (one, two)],
                         [("launch01", "process-1", 1), ("launch01", "process-1", 2)])

    def test_the_current_launch_is_heard(self):
        self.assertEqual(self.send(self.frame(self.first, at_task=True)), (True, None))
        self.assertEqual(self.state(), "active")

    def test_a_frame_of_the_launch_before_does_not_touch_a_task(self):
        held_up = self.frame(self.first, at_task=True, task_progress_pct=100.0,
                             task_complete=True)
        self.launch = "launch02"                            # Isaac Sim was started again
        time.sleep(0.6)                                     # the controller is asked again
        self.assertEqual(self.send(held_up), (False, "stale_session"))
        self.assertEqual(self.state(), "assigned", "nothing of it reached the task")
        second = contract.Speaker("process-2", launch_id="launch02")
        self.assertEqual(self.send(self.frame(second)), (True, None))
        self.assertEqual(self.send(held_up), (False, "stale_session"))
        self.assertEqual(self.state(), "assigned")

    def test_a_frame_without_a_launch_is_not_this_launch(self):
        nameless = contract.Speaker("process-9", launch_id="")
        self.assertEqual(self.send(self.frame(nameless, at_task=True)), (False, "stale_session"))
        self.assertEqual(self.state(), "assigned")

    def test_two_frames_that_arrive_the_wrong_way_round(self):
        arrival = self.frame(self.first, at_task=True)
        done = self.frame(self.first, at_task=True, task_progress_pct=100.0, task_complete=True)
        later = self.frame(self.first, at_task=True, task_progress_pct=100.0, task_complete=True)
        self.assertEqual(self.send(done), (True, None))
        self.assertEqual(self.send(arrival), (False, "out_of_order"))
        self.assertEqual(self.send(done), (False, "out_of_order"), "nor the same one twice")
        self.assertEqual(self.send(later), (True, None))
        self.assertEqual(server._SIM_STATE.document(
            simstate.expectation(self.controller.status()), True)["refused"],
            {"out_of_order": 2})

    def test_the_older_of_two_reversed_frames_changes_nothing(self):
        """The newer frame says the tractor has left; the older, arriving after
        it, says the work is complete."""
        complete = self.frame(self.first, at_task=True, task_progress_pct=100.0,
                              task_complete=True)
        left = self.frame(self.first, at_task=False)
        self.assertEqual(self.send(left), (True, None))
        self.assertEqual(self.send(complete), (False, "out_of_order"))
        self.assertEqual(self.state(), "assigned")


class TestLanding(ApiCase):
    def test_the_canonical_launch_opens_on_live_farm(self):
        with urllib.request.urlopen(self.base + "/") as reply:
            self.assertIn('<meta name="harvest-landing" content="live">', reply.read().decode())


class TestInternalTrafficIsUntouched(ApiCase):
    def test_bridge_posts_need_none_of_the_operator_machinery(self):
        code, body, headers = self.call("/api/integrations/status", {"kind": "isaac-bridge",
                                                                     "state": "healthy"},
                                        {"Content-Type": "application/json"}, "POST")
        self.assertNotIn(code, (403, 415, 429))
        code, _body, headers = self.call("/api/fleet/command", method="OPTIONS",
                                         headers={"Origin": "http://x.example"})
        self.assertEqual(code, 204)                    # the older routes keep their CORS behaviour


class TestAccessRules(unittest.TestCase):
    def local(self, headers, peer, **kwargs):
        options = {"published_bind": "127.0.0.1", "in_container": True, "gateway": "172.21.0.1"}
        options.update(kwargs)
        return access.is_local_request(headers, peer, **options)

    def test_docker_nat_local_operator(self):
        host = {"Host": "localhost:8765"}
        self.assertTrue(self.local(host, "172.21.0.1"))
        self.assertTrue(self.local({"Host": "127.0.0.1:9000"}, "172.21.0.1"))
        self.assertTrue(self.local({"Host": "[::1]:8765"}, "172.21.0.1"))
        self.assertFalse(self.local(host, "172.21.0.5"), "another container on the network")
        self.assertFalse(self.local(host, "172.21.0.1", published_bind="0.0.0.0"))
        self.assertFalse(self.local(host, "172.21.0.1", published_bind=None))
        self.assertFalse(self.local(host, "172.21.0.1", gateway=None))
        self.assertFalse(self.local({"Host": "farm.example.org"}, "172.21.0.1"), "DNS rebinding")
        self.assertFalse(self.local({"Host": "localhost.evil.example"}, "172.21.0.1"))
        for header in access.FORWARDING_HEADERS:
            self.assertFalse(self.local({**host, header: "127.0.0.1"}, "172.21.0.1"), header)

    def test_host_process_local_operator(self):
        host = {"Host": "localhost:8765"}
        self.assertTrue(self.local(host, "127.0.0.1", in_container=False))
        self.assertTrue(self.local(host, "::1", in_container=False))
        self.assertTrue(self.local(host, "::ffff:127.0.0.1", in_container=False))
        self.assertFalse(self.local(host, "192.168.1.20", in_container=False))
        self.assertFalse(self.local(host, "not-an-address", in_container=False))

    def test_gateway_is_read_from_the_route_table(self):
        table = ("Iface\tDestination\tGateway\tFlags\n"
                 "eth0\t00000000\t010015AC\t0003\n"
                 "eth0\t000015AC\t00000000\t0001\n")
        self.assertEqual(access.container_gateway(table), "172.21.0.1")
        self.assertIsNone(access.container_gateway("Iface\tDestination\tGateway\n"))

    def test_loopback_bind(self):
        for value in ("127.0.0.1", "::1", "[::1]", "localhost", "127.0.0.2"):
            self.assertTrue(access.is_loopback_bind(value), value)
        for value in ("0.0.0.0", "::", "192.168.1.5", "", None, "example.org"):
            self.assertFalse(access.is_loopback_bind(value), value)

    def test_a_short_or_missing_token_disables_sign_in(self):
        self.assertFalse(access.OperatorAccess().sign_in_available)
        self.assertFalse(access.OperatorAccess(operator_token="short").sign_in_available)
        self.assertIsNone(access.OperatorAccess(operator_token="short").sign_in("short"))

    def test_rate_limiter_refills(self):
        limiter = access.RateLimiter({"x": (1.0, 2.0)})
        self.assertEqual([limiter.allow("p", "x", now=0.0) for _ in range(3)], [True, True, False])
        self.assertTrue(limiter.allow("p", "x", now=1.5))
        self.assertTrue(limiter.allow("other", "x", now=0.0))


class TestFarmDayWaitsForTheSimulator(unittest.TestCase):
    """The mission is not consumed while no simulator runs, and a new launch is
    a new farm day."""

    def setUp(self):
        self.runtime = FakeRuntime(clock_min=8 * 60)
        self.token = None
        self.service = LiveTaskService(CFG, self.runtime, tick_period_s=3600.0,
                                       require_simulator=True,
                                       simulator_ready=lambda: self.token)
        self.addCleanup(self.service.stop)

    def report(self):
        self.service.report_physical({"kind": "isaac", "tractors": {
            tid: {"pose": list(self.runtime.pos[tid])} for tid in self.runtime.soc}})

    def run_minutes(self, minutes, report=True):
        for _ in range(int(minutes)):
            self.runtime.clock_min += 1.0
            if report:
                self.report()
            self.service.tick()

    def test_nothing_is_consumed_while_the_simulator_is_stopped(self):
        before = self.service.document()
        self.run_minutes(600, report=False)                 # ten farm hours pass
        after = self.service.document()
        self.assertTrue(after["held"] and after["requires_simulator"])
        self.assertEqual(after["execution"], "held")
        self.assertEqual(after["counts"], before["counts"])
        self.assertEqual(after["counts"]["pending"], len(after["tasks"]))
        self.assertEqual(after["assignments"], {})
        self.assertEqual(after["days_rolled"], 0)
        self.assertFalse(after["day_complete"])
        self.assertEqual(self.runtime.submitted, [])

    def test_reports_alone_do_not_start_the_day_until_the_launch_is_ready(self):
        self.run_minutes(30)                                # physical reports, no ready token
        self.assertTrue(self.service.document()["held"])
        self.token = "launch:a"
        self.run_minutes(10)
        document = self.service.document()
        self.assertFalse(document["held"])
        self.assertEqual(document["execution"], "physical")

    def test_a_stale_clock_from_before_the_reset_cannot_roll_the_day(self):
        self.runtime.clock_min = 15 * 60                    # the old, pre-restart reading
        self.token = "launch:a"
        for _ in range(3):                                  # repeated, not advancing
            self.report()
            self.service.tick()
        self.assertTrue(self.service.document()["held"])
        self.runtime.clock_min = 8 * 60                     # the restarted clock appears
        self.run_minutes(8)
        document = self.service.document()
        self.assertFalse(document["held"])
        self.assertEqual(document["days_rolled"], 0)
        self.assertEqual(document["counts"]["missed"], 0)
        self.assertEqual(document["day"], self.service.document()["day"])

    def test_a_new_launch_is_a_new_farm_day(self):
        self.token = "launch:a"
        self.run_minutes(120)
        first = self.service.document()
        self.assertTrue(first["assignments"] or first["counts"]["assigned"]
                        or first["counts"]["active"] or first["counts"]["completed"])
        self.token = None                                   # the simulator stopped
        self.run_minutes(5, report=False)
        self.token = "launch:b"                             # ...and was started again
        self.runtime.clock_min = 8 * 60
        self.run_minutes(6)
        second = self.service.document()
        self.assertGreater(second["day_serial"], first["day_serial"])
        self.assertEqual(second["day"], first["day"])
        self.assertEqual(second["days_rolled"], 0)
        self.assertEqual(second["counts"]["completed"], 0)
        self.assertEqual(sum(second["counts"].values()), len(second["tasks"]))

    def test_begin_day_resets_and_releases_assignments(self):
        self.token = "launch:a"
        self.run_minutes(120)
        self.runtime.submitted.clear()
        self.service.begin_day()
        document = self.service.document()
        self.assertTrue(document["held"])
        self.assertEqual(document["assignments"], {})
        self.assertEqual(document["counts"]["pending"], len(document["tasks"]))

    def test_without_the_flag_the_day_runs_on_the_clock_as_before(self):
        plain = LiveTaskService(CFG, FakeRuntime(), tick_period_s=3600.0)
        self.addCleanup(plain.stop)
        plain.tick()
        document = plain.document()
        self.assertEqual((document["held"], document["requires_simulator"],
                          document["execution"]), (False, False, "clock"))


if __name__ == "__main__":
    unittest.main()
