"""The charging policy over HTTP.

``GET`` and ``POST /api/charging`` are for programs.  The Live Farm page asks
through ``POST /api/simulator/charging``, where the rules of every other thing
an operator does on that page apply (tests/test_simulator_api.py).

The real request handler of ``server.py`` on a port of its own, with the real
task service over a fleet that does what it is told (tests/test_charging_service).
No engine, no Docker; the farm clock moves when the test says so.
"""
import http.client
import json
import threading
import unittest
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer

import server
from harvest_control.interface import CommandType
from harvest_integrations import charging
from harvest_integrations.control import access, service as control_service
from harvest_integrations.tasks import LiveTaskService
from tests.test_charging_service import Fleet, pilot
from tests.test_simulator_api import TOKEN, ScriptedController


class ApiCase(unittest.TestCase):
    #: Settings of the policy the farm starts with (None: as shipped, off).
    policy = None
    levels = {"tractor_3": 15.0}
    #: The farm clock at the start.  The day's work begins at 09:00.
    start_min = 9 * 60.0

    def setUp(self):
        cfg = pilot(self.policy, **self.levels)
        self.fleet = Fleet(cfg, clock_min=self.start_min)
        self.service = LiveTaskService(cfg, self.fleet, tick_period_s=3600.0)
        self.addCleanup(self.service.stop)
        saved = server._get_task_service
        server._get_task_service = lambda: self.service
        self.addCleanup(setattr, server, "_get_task_service", saved)
        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), server.Handler)
        self.host = f"127.0.0.1:{self.httpd.server_address[1]}"
        self.base = f"http://{self.host}"
        self.addCleanup(self.httpd.server_close)
        self.addCleanup(self.httpd.shutdown)
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    def minutes(self, count):
        for _ in range(count):
            self.fleet.clock_min += 1.0
            self.service.tick()

    def get(self, path):
        with urllib.request.urlopen(self.base + path, timeout=10) as response:
            return json.loads(response.read().decode())

    def post(self, body, headers=None, raw=None):
        """(status, document, response headers) of ``POST /api/charging``."""
        request = urllib.request.Request(
            self.base + "/api/charging", method="POST",
            data=raw if raw is not None else json.dumps(body).encode(),
            headers={"Content-Type": "application/json", **(headers or {})})
        try:
            with urllib.request.urlopen(request, timeout=10) as response:
                return response.status, json.loads(response.read().decode()), response.headers
        except urllib.error.HTTPError as error:
            return error.code, json.loads(error.read().decode() or "{}"), error.headers


class TestReading(ApiCase):
    def test_the_document_says_that_it_is_off_and_with_which_settings(self):
        document = self.get("/api/charging")
        self.assertEqual(document["schema"], "harvest-charging/1.0")
        self.assertEqual((document["enabled"], document["active"], document["inactive_reason"]),
                         (False, False, "switched off"))
        self.assertTrue(document["simulated_fleet"])
        self.assertEqual(document["settings"], charging.Settings().public())
        self.assertEqual(set(document["chargers"]), {"charger_1", "charger_2"})
        self.assertEqual(document["resumable_tasks"], {})

    def test_the_task_document_carries_it_in_short_and_the_goals_the_places(self):
        self.post({"enabled": True, "settings": {"top_up_below_pct": 0}})
        self.minutes(1)
        brief = self.get("/api/tasks")["charging"]
        self.assertTrue(brief["active"])
        self.assertEqual(brief["tractors"]["tractor_3"]["state"], "returning")
        goal = self.get("/api/tasks/goals")["charging"]["tractor_3"]
        self.assertEqual((goal["state"], goal["charger"], goal["target"]),
                         ("returning", "charger_2", [90.0, 16.0]))
        row = self.get("/api/charging")["tractors"]["tractor_3"]
        self.assertEqual((row["state"], row["need"], row["mode"]),
                         ("returning", "required", "auto"))
        self.assertIn("15.0 %", row["reason"])

    def test_without_a_task_service_it_says_so(self):
        server._get_task_service = lambda: None
        with self.assertRaises(urllib.error.HTTPError) as caught:
            self.get("/api/charging")
        self.assertEqual(caught.exception.code, 501)
        status, document, _headers = self.post({"enabled": True})
        self.assertEqual((status, document["error"]), (501, "task service unavailable"))


class TestSwitchingAndSetting(ApiCase):
    start_min = 8 * 60.0                    # nobody has work yet

    def test_switched_on_it_acts_at_the_next_look_and_off_it_stops(self):
        self.minutes(2)
        self.assertEqual(self.fleet.sent(CommandType.REQUEST_CHARGE), [])
        status, answer, _headers = self.post({"enabled": True,
                                              "settings": {"top_up_below_pct": 0}})
        self.assertEqual((status, answer["accepted"]), (200, True))
        self.assertTrue(answer["charging"]["active"])
        self.minutes(1)
        self.assertEqual(self.get("/api/charging")["tractors"]["tractor_3"]["state"], "returning")

        status, answer, _headers = self.post({"enabled": False})
        self.assertEqual((status, answer["charging"]["inactive_reason"]), (200, "switched off"))
        self.minutes(1)
        document = self.get("/api/charging")
        self.assertEqual(document["tractors"]["tractor_3"]["state"], "ready")
        self.assertEqual(self.get("/api/tasks/goals")["charging"], {})
        self.assertIn("policy_off", [event["event"] for event in document["events"]])

    def test_settings_change_all_together_or_not_at_all(self):
        status, answer, _headers = self.post({"settings": {"reserve_pct": 12.0,
                                                           "selection": "closest"}})
        self.assertEqual((status, answer["accepted"]), (400, False))
        self.assertIn("selection", answer["reason"])
        self.assertEqual(self.get("/api/charging")["settings"]["reserve_pct"], 10.0)

        status, answer, _headers = self.post({"settings": {"reserve_pct": 12.0,
                                                           "selection": "first"}})
        self.assertEqual(status, 200)
        settings = self.get("/api/charging")["settings"]
        self.assertEqual((settings["reserve_pct"], settings["selection"]), (12.0, "first"))

    def test_a_setting_that_does_not_exist_is_refused(self):
        status, answer, _headers = self.post({"settings": {"reserve": 12.0}})
        self.assertEqual(status, 400)
        self.assertIn("not a setting", answer["reason"])

    def test_with_nothing_to_do_it_says_what_could_be_asked(self):
        status, answer, _headers = self.post({})
        self.assertEqual((status, answer["accepted"]), (400, False))
        self.assertIn("nothing to do", answer["reason"])


class TestOneTractor(ApiCase):
    policy = {"top_up_below_pct": 0}
    levels = {"tractor_1": 80.0, "tractor_2": 70.0, "tractor_3": 70.0}

    def test_an_operator_sends_a_tractor_to_a_charger_of_their_choice(self):
        self.minutes(1)
        status, answer, _headers = self.post({"tractor": "tractor_2", "action": "charge",
                                              "charger": "charger_1"})
        self.assertEqual((status, answer["accepted"], answer["charger"]), (200, True, "charger_1"))
        self.minutes(1)
        row = self.get("/api/charging")["tractors"]["tractor_2"]
        self.assertEqual((row["state"], row["need"], row["charger"]),
                         ("returning", "operator", "charger_1"))

    def test_manual_keeps_the_policy_away_and_auto_hands_it_back(self):
        status, answer, _headers = self.post({"tractor": "tractor_3", "action": "manual"})
        self.assertEqual((status, answer["mode"]), (200, "manual"))
        self.fleet.soc["tractor_3"] = 9.0             # below its reserve, task or not
        self.minutes(2)
        row = self.get("/api/charging")["tractors"]["tractor_3"]
        self.assertEqual((row["state"], row["mode"]), ("ready", "manual"))
        self.assertEqual(self.fleet.sent(CommandType.REQUEST_CHARGE), [])

        status, answer, _headers = self.post({"tractor": "tractor_3", "action": "auto"})
        self.assertEqual((status, answer["mode"]), (200, "auto"))
        self.minutes(1)
        self.assertEqual(self.get("/api/charging")["tractors"]["tractor_3"]["state"], "returning")

    def test_what_cannot_be_done_is_refused_with_the_reason(self):
        for body, words in (
                ({"tractor": "tractor_9", "action": "charge"}, "unknown tractor"),
                ({"tractor": "tractor_2", "action": "charge", "charger": "charger_9"},
                 "unknown charger"),
                ({"tractor": "tractor_2", "action": "fly"}, "unknown action")):
            status, answer, _headers = self.post(body)
            self.assertEqual((status, answer["accepted"]), (400, False), body)
            self.assertIn(words, answer["reason"])


class TestWhoMayAsk(ApiCase):
    def refused(self, headers):
        status, answer, response = self.post({"enabled": True}, headers)
        self.assertEqual((status, answer["error"]), (403, "cross_origin"), headers)
        self.assertIsNone(response.get("Access-Control-Allow-Origin"))
        self.assertFalse(self.get("/api/charging")["enabled"], "nothing was switched")

    def test_a_page_of_another_site_in_the_same_browser_is_refused(self):
        self.refused({"Origin": "http://farm.example.net"})
        self.refused({"Origin": self.base, "Sec-Fetch-Site": "cross-site"})
        self.refused({"Sec-Fetch-Site": "same-site"})
        self.refused({"Origin": "null"})

    def test_the_dashboard_itself_and_a_script_are_not(self):
        status, _answer, response = self.post(
            {"enabled": True}, {"Origin": self.base, "Sec-Fetch-Site": "same-origin"})
        self.assertEqual(status, 200)
        # Its answer gives no other site leave to read it, and is not kept.
        self.assertIsNone(response.get("Access-Control-Allow-Origin"))
        self.assertEqual(response.get("Cache-Control"), "no-store")
        status, _answer, _response = self.post({"enabled": False})       # no browser at all
        self.assertEqual(status, 200)

    def test_a_preflight_is_given_no_permission(self):
        connection = http.client.HTTPConnection(self.host, timeout=10)
        self.addCleanup(connection.close)
        connection.request("OPTIONS", "/api/charging", headers={
            "Origin": "http://farm.example.net", "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": "content-type"})
        response = connection.getresponse()
        response.read()
        self.assertEqual(response.status, 403)
        self.assertIsNone(response.getheader("Access-Control-Allow-Origin"))


class TestWhatIsNotARequest(ApiCase):
    def test_a_body_that_is_too_long_is_not_read(self):
        status, answer, _headers = self.post(
            None, raw=json.dumps({"settings": {"x": "y" * 5000}}).encode())
        self.assertEqual((status, answer["error"]), (413, "too_large"))

    def test_a_body_without_a_length_is_not_read(self):
        connection = http.client.HTTPConnection(self.host, timeout=10)
        self.addCleanup(connection.close)
        connection.putrequest("POST", "/api/charging")
        connection.putheader("Content-Type", "application/json")
        connection.endheaders()
        response = connection.getresponse()
        self.assertEqual((response.status, json.loads(response.read().decode())["error"]),
                         (411, "length_required"))

    def test_what_is_not_json_or_not_an_object_changes_nothing(self):
        status, answer, _headers = self.post(None, raw=b"enabled=true")
        self.assertEqual(status, 400)
        self.assertIn("bad request", answer["reason"])
        for raw in (b"[true]", b"true", b'"on"', b""):
            status, answer, _headers = self.post(None, raw=raw)
            self.assertEqual((status, answer["accepted"]), (400, False), raw)
        self.assertFalse(self.get("/api/charging")["enabled"])

    def test_a_switch_that_is_no_switch_is_refused(self):
        status, answer, _headers = self.post({"enabled": "yes"})
        self.assertEqual(status, 400)
        self.assertIn("neither true nor false", answer["reason"])
        self.assertFalse(self.get("/api/charging")["enabled"])

    def test_a_field_that_is_no_part_of_a_request_is_refused(self):
        for body, words in (({"enabled": True, "force": True}, "force"),
                            ({"settings": [["reserve_pct", 12]]}, "settings"),
                            ({"enable": True}, "enable")):
            status, answer, _headers = self.post(body)
            self.assertEqual((status, answer["accepted"]), (400, False), body)
            self.assertIn(words, answer["reason"])
        self.assertFalse(self.get("/api/charging")["enabled"])


class TestTheDashboardsOwnRoute(ApiCase):
    """``POST /api/simulator/charging``: what the Live Farm page sends."""
    start_min = 8 * 60.0

    def setUp(self):
        super().setUp()
        self.controller = ScriptedController()
        control = control_service.SimulatorControl(
            configured=True, operator_access=access.OperatorAccess(operator_token=TOKEN),
            requester=self.controller)
        saved = server._CONTROL
        server._CONTROL = control
        self.addCleanup(setattr, server, "_CONTROL", saved)

    def page(self, body, **changed):
        """As the page would ask; ``changed`` replaces or (None) drops a header."""
        headers = {"Origin": self.base, "Content-Type": "application/json",
                   "X-HARVEST-CSRF": self.get("/api/simulator/status")["csrf"]}
        for name, value in changed.items():
            name = name.replace("_", "-")
            if value is None:
                headers.pop(name, None)
            else:
                headers[name] = value
        request = urllib.request.Request(self.base + "/api/simulator/charging", method="POST",
                                         data=json.dumps(body).encode(), headers=headers)
        try:
            with urllib.request.urlopen(request, timeout=10) as response:
                return response.status, json.loads(response.read().decode())
        except urllib.error.HTTPError as error:
            return error.code, json.loads(error.read().decode() or "{}")

    def test_an_operator_switches_it_and_sends_a_tractor(self):
        status, answer = self.page({"enabled": True, "settings": {"top_up_below_pct": 0}})
        self.assertEqual((status, answer["accepted"]), (200, True))
        self.assertTrue(answer["charging"]["active"])
        self.minutes(1)
        self.assertEqual(self.get("/api/charging")["tractors"]["tractor_3"]["state"], "returning")
        status, answer = self.page({"tractor": "tractor_1", "action": "charge",
                                    "charger": "charger_1"})
        self.assertEqual((status, answer["accepted"]), (200, True))
        self.minutes(1)
        row = self.get("/api/charging")["tractors"]["tractor_1"]
        self.assertEqual((row["state"], row["need"], row["charger"]),
                         ("returning", "operator", "charger_1"))
        # It is decided in the dashboard's own process: the host controller,
        # which starts simulators, was asked for nothing but its state.
        self.assertEqual(self.controller.sent("start", "stop", "camera"), [])

    def test_what_cannot_be_done_says_why(self):
        status, answer = self.page({"tractor": "tractor_9", "action": "charge"})
        self.assertEqual((status, answer["accepted"], answer["error"]), (409, False, "refused"))
        self.assertIn("unknown tractor", answer["message"])
        self.assertEqual(self.page([True])[0], 400)

    def test_everybody_else_changes_nothing(self):
        for name, changed, status, error in (
                ("another site", {"Origin": "http://farm.example.net"}, 403, "cross_origin"),
                ("no origin", {"Origin": None}, 403, "cross_origin"),
                ("no token of the page", {"X_HARVEST_CSRF": None}, 403, "csrf"),
                ("a wrong token", {"X_HARVEST_CSRF": "0" * 64}, 403, "csrf"),
                ("through a proxy", {"X_Forwarded_For": "127.0.0.1"}, 403, "operator_required"),
                ("not JSON", {"Content_Type": "text/plain"}, 415, "content_type")):
            with self.subTest(case=name):
                code, answer = self.page({"enabled": True}, **changed)
                self.assertEqual((code, answer["error"]), (status, error))
        self.assertFalse(self.get("/api/charging")["enabled"])

    def test_without_a_task_service_there_is_nothing_to_ask(self):
        server._get_task_service = lambda: None
        status, answer = self.page({"enabled": True})
        self.assertEqual((status, answer["error"]), (503, "task_service_unavailable"))

    def test_it_is_rate_limited(self):
        codes = [self.page({"tractor": "tractor_1", "action": "auto"})[0] for _ in range(16)]
        self.assertEqual(codes[:10], [200] * 10)
        self.assertIn(429, codes)


if __name__ == "__main__":
    unittest.main()
