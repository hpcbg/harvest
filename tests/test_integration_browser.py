"""ROS 2, DDS and FIWARE in Diagnostics, in a real browser.

The two documents the panel shows are built by the code that builds them in
service (``ros_health``, ``dds.health``), from the reports and the stand-in
broker of their own tests.  Only their delivery is replaced: this page runs
without ROS and without a broker, and nothing it asks for reaches a farm.

Needs Playwright, like tests/test_dashboard_browser.py; skipped without it.
"""
from __future__ import annotations

import json
import threading
import unittest
from http.server import ThreadingHTTPServer

import server
from tests import test_dds_health, test_ros_health
from tests.test_dashboard_browser import _BROWSER_ERROR, MUTATING, sync_playwright


@unittest.skipIf(sync_playwright is None, _BROWSER_ERROR or "")
class PanelTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.httpd = ThreadingHTTPServer(("127.0.0.1", 0), server.Handler)
        cls.base = f"http://127.0.0.1:{cls.httpd.server_address[1]}"
        threading.Thread(target=cls.httpd.serve_forever, daemon=True).start()
        cls.addClassCleanup(cls.httpd.server_close)
        cls.addClassCleanup(cls.httpd.shutdown)
        cls._pw = sync_playwright().start()
        cls.addClassCleanup(cls._pw.stop)
        try:
            cls.browser = cls._pw.chromium.launch()
        except Exception as exc:                           # browser not downloaded
            raise unittest.SkipTest(f"Chromium is not available ({type(exc).__name__})")
        cls.addClassCleanup(cls.browser.close)

    def setUp(self):
        self.ros, self.dds = test_ros_health.HealthCase(), test_dds_health.HealthCase()
        for part in (self.ros, self.dds):
            part.setUp()
            self.addCleanup(part.doCleanups)
        self.sent, self.errors, self.documents = [], [], {}

    def tearDown(self):
        self.assertEqual(self.errors, [], "uncaught JavaScript errors")

    def open(self, width=1280, theme="light", actions=("ros",)):
        context = self.browser.new_context(viewport={"width": width, "height": 900})
        self.addCleanup(context.close)
        context.add_init_script(f"localStorage.setItem('htheme', '{theme}')")
        page = self.page = context.new_page()
        page.on("pageerror", lambda e: self.errors.append(str(e)))
        page.on("request", lambda r: r.method in MUTATING and self.sent.append(
            (r.method, r.url.rpartition("/api/")[2], r.post_data)))

        def answer(route, document, status=200):
            route.fulfill(status=status, content_type="application/json", body=json.dumps(document))
        page.route("**/api/diagnostics", lambda route: answer(route, {
            "services": [], "devices": [], "telemetry": None, "demo": None, **self.documents}))
        page.route("**/api/simulator/status", lambda route: answer(route, {
            "configured": True, "csrf": "t", "actions": list(actions)}))
        page.route("**/api/simulator/ros", lambda route: answer(route, {"accepted": True}, 202))
        page.goto(self.base + "/#diag")
        page.wait_for_function("document.getElementById('diag-updated').textContent.includes('updated')")
        return page

    def text(self, selector):
        return self.page.inner_text(selector)

    def pills(self):
        """The states as written; the style sheet shows them in capitals."""
        return tuple(self.page.text_content(s) for s in ("#ros-state", "#dds-state"))

    def running(self):
        """HARVEST's node publishes, and its messages reach the history."""
        self.ros.report()
        self.dds.farm.draw_kw = 0.0
        self.dds.publish()
        ms = self.dds.farm.ms
        self.documents = {"ros": self.ros.health(), "dds": self.dds.report(
            recorder={"received_ms": ms + 50, "stored_ms": ms + 50, "recording": True})}

    def test_the_whole_way_link_by_link(self):
        self.running()
        self.open()
        self.assertEqual(self.pills(), ("delivering", "recorded"))
        self.assertEqual(self.page.evaluate("[...document.querySelectorAll('#dds-links li')].map("
                                            "l => [l.className, l.innerText.split('\\n')[0]])"),
                         [["yes", f"✓ {name}"] for name in
                          ("Context broker", "Topic mapping", "Message types", "Messages", "History")])
        self.page.click("#dds-more > summary")
        rows = {r[0]: r[1:] for r in self.page.evaluate(
            "[...document.querySelectorAll('#dds-topics tr')].map(r => [...r.cells].map(c => c.innerText))")}
        self.assertEqual(rows["/harvest/grid/draw_kw"][1], "0", "zero is a value")
        self.assertIn("RosGridTelemetry:main", rows["/harvest/grid/draw_kw"][0])
        self.assertEqual(rows["/harvest/grid/tariff"][1], "nothing yet")
        self.assertRegex(rows["/harvest/grid/observation"][4], r"^\d+ B$")
        self.assertIn("containers on HARVEST’s own Docker network", self.text("#ros-facts"))

    def test_what_is_sent_and_what_arrives_are_two_things(self):
        self.ros.report(arrived=None)
        self.documents = {"ros": self.ros.health(), "dds": self.dds.report()}
        self.open()
        odom = self.page.evaluate("[...document.querySelectorAll('#ros-topics tr')].map(r => "
                                  "[...r.cells].map(c => c.innerText)).find(r => r[0].includes('odom'))")
        self.assertEqual(odom[1:3], ["15.0 /s", "nothing yet"])
        self.assertEqual(self.pills()[1], "nothing yet")
        self.assertNotIn("healthy", self.page.get_attribute("#dds-state", "class"))

    def test_a_broken_link_is_named_and_the_ones_after_it_are_left_open(self):
        for entity in self.dds.orion.entities.values():
            for found in entity.values():
                if isinstance(found, dict) and found.get("value") == "uninitialized":
                    found["ddsTypeName"] = {"type": "Property", "value": "std_msgs::msg::dds_::String_"}
        self.ros.report()
        self.documents = {"ros": self.ros.health(), "dds": self.dds.report()}
        self.open()
        self.assertEqual(self.pills()[1], "no types")
        self.assertEqual(self.page.evaluate("[...document.querySelectorAll('#dds-links li')].map("
                                            "l => l.className)"), ["yes", "yes", "no", "", ""])
        self.assertIn("Vulcanexus", self.text("#dds-msg"))

    def test_switched_off_is_calm_and_one_click_switches_it_on(self):
        self.ros.switch.update(wanted=False, phase="off")
        self.documents = {"ros": self.ros.health(), "dds": self.dds.report(wanted=False)}
        self.open()
        self.assertEqual(self.pills(), ("off", "off"))
        self.assertEqual(self.page.locator("#dds-links li").count(), 0)
        self.page.get_by_role("button", name="Enable ROS 2").click()
        self.page.wait_for_function("document.getElementById('ros-switch').textContent !== 'Working…'")
        self.assertEqual([(m, u, json.loads(b)) for m, u, b in self.sent],
                         [("POST", "simulator/ros", {"enabled": True})])

    def test_who_may_not_switch_it_sees_no_switch(self):
        self.running()
        self.open(actions=())
        self.assertFalse(self.page.is_visible("#ros-switch"))

    def test_isaac_keeps_its_own_channel_whatever_the_switch_says(self):
        self.ros.switch.update(required=True)
        self.ros.clients.report("ros2-bridge-isaac", {"accepts_commands": True,
                                                      "ros": {"scope": "loopback"}})
        self.running()
        self.open()
        said = self.text("#ros-note")
        self.assertIn("channel of its own", said)
        # Who can command the farm is said of the channel where it is true.
        self.assertIn("It only publishes: no program can control the farm through it.", said)
        self.assertIn("On that channel, programs on this computer can also command the fleet", said)
        self.assertTrue(self.page.is_visible("#ros-switch"))
        # Its bridge outlives the simulation, and so does the notice.
        self.ros.switch.update(required=False)
        self.running()
        self.open()
        said = self.text("#ros-note")
        self.assertIn("The ROS 2 channel of the last Isaac Sim session stays open", said)
        self.assertIn("can also command the fleet", said)

    def test_both_themes_and_both_widths(self):
        self.running()
        for theme in ("light", "dark"):
            for width in (1280, 390):
                with self.subTest(theme=theme, width=width):
                    page = self.open(width, theme)
                    page.click("#dds-more > summary")
                    self.assertLessEqual(page.evaluate("document.documentElement.scrollWidth"), width)
                    if width == 1280:                   # the narrow one scrolls inside its frame
                        self.assertLessEqual(*page.evaluate(
                            "(e => [e.scrollWidth, e.clientWidth])(document.getElementById('ros-table'))"))
                    self.assertTrue(page.is_visible("#dds-links"))


if __name__ == "__main__":
    unittest.main()
