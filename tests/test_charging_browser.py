"""Browser tests of "Return to charge" on the Live Farm page.

A real (headless) Chromium drives the real ``dashboard.html`` served by the
real ``server.Handler``, with the real task service and charging policy over a
fleet that does what it is told (tests/test_charging_service).  The host
controller is a scripted stand-in and no simulator runs: what is proved is the
page, the one request each deliberate click sends, and what the page shows of
the policy's answer.  How tractors then drive is in tests/test_charging_days.py
and tests/test_sim_engines.py.

Needs Playwright (not a HARVEST dependency); without it the module is skipped.
"""
from __future__ import annotations

import json
import threading
import unittest
from http.server import ThreadingHTTPServer
from urllib.parse import urlsplit

import server
from harvest_integrations.control import access, service
from harvest_integrations.tasks import LiveTaskService
from tests.test_charging_service import Fleet, pilot
from tests.test_simulator_api import TOKEN, ScriptedController

try:
    from playwright.sync_api import sync_playwright
    _BROWSER_ERROR = None
except Exception as exc:                                   # pragma: no cover
    sync_playwright = None
    _BROWSER_ERROR = f"Playwright is not installed ({type(exc).__name__})"

POST = "/api/simulator/charging"


@unittest.skipIf(sync_playwright is None, _BROWSER_ERROR or "")
class ChargingBrowserTest(unittest.TestCase):
    #: Settings of the policy the farm starts with (None: as shipped, off).
    policy = {"top_up_below_pct": 0}
    levels = {"tractor_1": 80.0, "tractor_2": 70.0, "tractor_3": 15.0}
    #: Headers every request of the page carries (a proxy's, for a viewer).
    extra_headers: dict = {}

    @classmethod
    def setUpClass(cls):
        cls._pw = sync_playwright().start()
        try:
            cls.browser = cls._pw.chromium.launch()
        except Exception as exc:
            cls._pw.stop()
            raise unittest.SkipTest(f"Chromium is not available ({type(exc).__name__})")

    @classmethod
    def tearDownClass(cls):
        cls.browser.close()
        cls._pw.stop()

    def setUp(self):
        cfg = pilot(self.policy, **self.levels)
        self.fleet = Fleet(cfg, clock_min=8 * 60.0)          # before the day's work
        self.tasks = LiveTaskService(cfg, self.fleet, tick_period_s=3600.0)
        self.addCleanup(self.tasks.stop)
        self.controller = ScriptedController()
        saved = (server._CONTROL, server._get_task_service, server._get_fleet_runtime)
        self.addCleanup(lambda: (setattr(server, "_CONTROL", saved[0]),
                                 setattr(server, "_get_task_service", saved[1]),
                                 setattr(server, "_get_fleet_runtime", saved[2])))
        server._CONTROL = service.SimulatorControl(
            configured=True, operator_access=access.OperatorAccess(operator_token=TOKEN),
            requester=self.controller)
        server._get_task_service = lambda: self.tasks
        server._get_fleet_runtime = lambda: self.fleet

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), server.Handler)
        self.base = f"http://127.0.0.1:{self.httpd.server_address[1]}"
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()
        self.addCleanup(self.httpd.server_close)
        self.addCleanup(self.httpd.shutdown)

        self.context = self.browser.new_context(viewport={"width": 1280, "height": 900},
                                                extra_http_headers=self.extra_headers)
        self.addCleanup(self.context.close)
        self.requests, self.page_errors = [], []
        self.page = self.context.new_page()
        self.page.on("request", lambda r: self.requests.append(
            (r.method, urlsplit(r.url).path, r.post_data or "")))
        self.page.on("pageerror", lambda e: self.page_errors.append(str(e)))
        self.minutes(1)
        self.page.goto(self.base + "/")
        self.page.wait_for_function("typeof startLiveFarm === 'function'")
        self.page.wait_for_function("currentView === 'live' && !!LV.tasksDoc && !!SIM.doc")
        self.page.wait_for_selector("#lv-charge .lv-title")

    def tearDown(self):
        self.assertEqual(self.page_errors, [])

    # -- helpers -----------------------------------------------------------------
    def minutes(self, count):
        for _ in range(count):
            self.fleet.clock_min += 1.0
            self.tasks.tick()

    def writes(self):
        return [(m, p, json.loads(d or "null")) for m, p, d in self.requests if m != "GET"]

    def text(self, selector="#lv-charge"):
        return " ".join(self.page.inner_text(selector).split())

    def shows(self, words, selector="#lv-charge", timeout=10000):
        """Wait until the page shows ``words`` (it asks for the tasks every 3 s)."""
        self.page.wait_for_function(
            "([s, w]) => (document.querySelector(s)?.innerText || '').replace(/\\s+/g, ' ')"
            ".includes(w)", arg=[selector, words], timeout=timeout)

    def row(self, tractor):
        """The cells of one tractor's row in the policy's table."""
        return self.page.evaluate(
            """id => { const row = [...document.querySelectorAll('#lv-charge tbody tr')]
                     .find(r => r.cells[0].innerText.trim() === id);
                   return row ? [...row.cells].map(c => c.innerText.replace(/\\s+/g, ' ').trim())
                              : null; }""", tractor)

    def press(self, tractor, label):
        self.page.click(f"#lv-charge tbody tr:has(td:text-is('{tractor}')) "
                        f"button:text-is('{label}')")


class TestSwitchedOff(ChargingBrowserTest):
    policy = None

    def test_it_says_that_it_is_off_and_one_click_switches_it_on(self):
        self.assertIn("Return to charge OFF", self.text().replace("off", "OFF"))
        self.assertIn("Off: HARVEST sends no tractor to a charger by itself", self.text())
        self.assertIn("reserve of 10 %", self.text())
        self.assertIsNone(self.page.query_selector("#lv-charge table"))
        self.page.wait_for_timeout(3500)                     # a poll and more
        self.assertEqual(self.writes(), [], "looking at it sends nothing")

        self.page.click("#lv-chg-switch")
        self.shows("Switched on. The policy acts at its next look at the farm.")
        self.assertEqual(self.writes(), [("POST", POST, {"enabled": True})])
        self.assertEqual(self.page.get_attribute("#lv-chg-switch", "aria-pressed"), "true")
        self.assertEqual(self.text("#lv-chg-switch"), "Switch off")

        self.minutes(1)
        self.shows("Going to charger_2")
        row = self.row("tractor_3")
        self.assertEqual(row[:4], ["tractor_3", "15 %", "10.0 %", "→ Going to charger_2"])
        self.assertIn("battery 15.0 % is below 25 %: no new work before a charge", row[4])
        # The tractor list above it says the same, where it said "No task assigned".
        self.shows("→ Going to charger_2", "#lv-task-body")

        self.page.click("#lv-chg-switch")
        self.shows("Switched off. A charge that is under way is not ended.")
        self.assertEqual(self.writes()[-1], ("POST", POST, {"enabled": False}))
        self.assertEqual(len(self.writes()), 2)


class TestSwitchedOn(ChargingBrowserTest):
    def test_the_table_says_what_each_tractor_does_and_why(self):
        self.shows("Going to charger_2")
        self.assertIn("On: a simulated tractor goes back to a charger before its battery falls "
                      "to the reserve of 10 %", self.text())
        self.assertNotIn("tops up", self.text(), "top-up is off in this farm")
        self.assertEqual(self.page.evaluate(
            "[...document.querySelectorAll('#lv-charge th')].map(t => t.innerText.trim().toUpperCase())"),
            ["TRACTOR", "BATTERY", "GOES BACK AT", "CHARGING POLICY", "WHY", "OPERATOR"])
        self.assertEqual(self.row("tractor_1")[:4], ["tractor_1", "80 %", "10.0 %", "Ready"])
        self.assertIn("charger_2: kept for tractor_3", self.text())
        self.assertIn("charger_1: free", self.text())
        self.page.click("#lv-charge summary")
        self.assertIn("tractor_3 — battery 15.0 % is below 25 %", self.text("#lv-charge details"))
        self.assertEqual(self.writes(), [])

    def test_an_operator_sends_a_tractor_to_the_charger_they_choose(self):
        self.page.select_option("#lv-chg-where", "charger_1")
        self.press("tractor_1", "Send to charge")
        self.shows("tractor_1 is sent to charge at charger_1 at the policy's next look.")
        self.assertEqual(self.writes(), [("POST", POST, {
            "tractor": "tractor_1", "action": "charge", "charger": "charger_1"})])
        self.minutes(1)
        self.shows("Going to charger_1")
        row = self.row("tractor_1")
        self.assertEqual(row[3], "→ Going to charger_1")
        self.assertIn("an operator sent it to charge at charger_1", row[4])
        self.assertEqual(self.page.input_value("#lv-chg-where"), "charger_1", "the choice stays")

    def test_a_tractor_is_left_alone_and_handed_back(self):
        self.press("tractor_2", "Leave alone")
        self.shows("tractor_2 is left alone by the policy until it is handed back.")
        self.assertEqual(self.row("tractor_2")[3], "Left alone (manual)")
        self.assertEqual(self.row("tractor_2")[2], "—", "no return level is promised for it")
        self.press("tractor_2", "Hand back to the policy")
        self.shows("tractor_2 is handed back to the policy.")
        self.assertEqual(self.row("tractor_2")[3], "Ready")
        self.assertEqual([body for _m, _p, body in self.writes()], [
            {"tractor": "tractor_2", "action": "manual"},
            {"tractor": "tractor_2", "action": "auto"}])

    def test_what_the_policy_refuses_is_said_in_its_words(self):
        self.fleet.soc["tractor_3"] = 9.0                    # below its reserve
        self.minutes(1)
        self.shows("Going to charger_2")
        self.press("tractor_3", "Call off")
        self.shows("the policy would send tractor_3 straight back", "#lv-chg-msg")
        self.assertEqual(self.writes(), [("POST", POST, {"tractor": "tractor_3",
                                                         "action": "release"})])
        self.assertEqual(self.row("tractor_3")[3], "→ Going to charger_2", "nothing changed")


class TestAViewer(ChargingBrowserTest):
    """Somebody who reaches the page through a proxy and has not signed in."""
    extra_headers = {"X-Forwarded-For": "192.0.2.7"}

    def test_sees_what_the_policy_does_and_can_change_nothing(self):
        self.shows("Going to charger_2")
        self.assertFalse(self.page.evaluate("SIM.doc.can_control"))
        self.assertEqual(self.page.evaluate(
            "document.querySelectorAll('#lv-charge button, #lv-charge select').length"), 0)
        self.assertIn("Only an operator can switch it or send a tractor.", self.text())
        self.assertEqual(len(self.row("tractor_3")), 5, "no column for an operator")
        self.page.evaluate("chgSwitch(false)")               # the page does not even ask
        self.assertEqual(self.writes(), [])
        # And a request made by hand from this page is refused by the server.
        answer = self.page.evaluate("simPost('charging', {enabled: false})")
        self.assertEqual((answer["status"], answer["json"]["error"]), (403, "operator_required"))
        self.assertTrue(self.tasks.charging_document()["enabled"])


if __name__ == "__main__":
    unittest.main()
