"""Browser tests of the farm views: the Farm map without WebGL, Browser 3D,
switching between them, Stop, an external simulator and a lost controller.

A real (headless) Chromium drives the real ``dashboard.html`` and viewer code
against the in-process live stack of ``tests/support/live_stack.py``: the real
server, the real controller on its socket and the real Lightweight CPU engine,
with a FIXTURE fleet in place of the Docker device simulator.  Nothing here
involves Isaac Sim, MuJoCo, a GPU or Docker.

Needs Playwright (not a HARVEST dependency); without it the module is skipped.
"""
from __future__ import annotations

import json
import unittest

from tests.support.live_stack import LiveStack

try:
    from playwright.sync_api import sync_playwright
    _BROWSER_ERROR = None
except Exception as exc:                                   # pragma: no cover
    sync_playwright = None
    _BROWSER_ERROR = f"Playwright is not installed ({type(exc).__name__})"

NO_MUJOCO = {"mujoco": {"available": False, "reason": "mujoco_not_installed"}}
READY = "typeof SIM !== 'undefined' && !!SIM.doc && typeof FV !== 'undefined' && !!FV.view"
START = ("POST", "/api/simulator/start", {"backend": "auto", "profile": "pilot6_grid"})


@unittest.skipIf(sync_playwright is None, _BROWSER_ERROR or "")
class FarmViewsBrowserTest(unittest.TestCase):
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
        # Slow enough that a browser can watch tractors travel before the day is over.
        self.stack = LiveStack(self, overrides=NO_MUJOCO, speed_mps=9.0,
                               seconds_per_work_minute=0.25)
        self.context = self.browser.new_context(viewport={"width": 1280, "height": 860})
        self.addCleanup(self.context.close)
        self.requests, self.page_errors = [], []
        self.page = self.new_page()

    def new_page(self):
        page = self.context.new_page()
        page.on("request", lambda r: self.requests.append((r.method, r.url, r.post_data)))
        page.on("pageerror", lambda e: self.page_errors.append(str(e)))
        return page

    def open(self, query="", page=None, ready=READY):
        page = page or self.page
        page.goto(self.stack.base + "/" + query)
        page.wait_for_function(ready, timeout=20000)
        return page

    def js(self, expression, page=None):
        return (page or self.page).evaluate(expression)

    def writes(self):
        return [(m, "/" + u.split("/", 3)[3].split("?")[0], json.loads(b or "{}"))
                for m, u, b in self.requests if m not in ("GET", "HEAD")]

    def wait(self, expression, timeout=20000, page=None):
        (page or self.page).wait_for_function(expression, timeout=timeout)

    def start(self):
        self.page.click("#lv-start")
        self.wait("fvSim().process === 'running' && FV.store.tractorIds().length === 3", 30000)

    def tearDown(self):
        self.assertEqual(self.page_errors, [])

    # ── a CPU-only machine, WebGL off ────────────────────────────────────────
    def test_without_webgl_the_map_shows_a_moving_farm_and_stop_returns_to_the_preview(self):
        self.open("?webgl=off")
        self.assertEqual(self.js("FV.kind"), "map")
        self.assertEqual(self.page.inner_text("#lv-fvflag"), "Preview · simulation stopped")
        self.assertIn("Lightweight CPU", self.page.inner_text("#lv-why"))      # resolved before launch
        self.assertIn("Isaac Sim", self.page.inner_text("#lv-why"))            # ...and why not the first choice
        options = self.js("[...document.querySelectorAll('#lv-view option')]"
                          ".map(o => [o.value, o.disabled])")
        self.assertIn(["map", False], options)
        self.assertNotIn(["3d", False], options)                                # not offered as working
        self.page.wait_for_timeout(1200)
        self.assertEqual(self.writes(), [])                                     # opening sends nothing
        self.assertEqual(self.stack.status()["simulator"]["process"], "stopped")

        self.start()
        self.assertEqual(self.writes(), [START])                                # one click, one request
        self.assertEqual(self.js("FV.kind"), "map")
        label = self.page.inner_text("#lv-fvflag2")
        self.assertIn("Farm map", label)
        self.assertIn("Lightweight CPU", label)                                 # view and engine, separately
        self.assertNotIn("Preview", self.page.inner_text("#lv-fvflag"))
        self.assertIn("Kinematic", self.page.inner_text("#lv-fvflag"))          # called what it is
        first = self.js("FV.store.tractorIds().map(id => [FV.store.pose(id).x, FV.store.pose(id).y])")
        self.wait("FV.store.tractorIds().some(id => FV.store.describeTractor(id).activity === 'travelling')", 30000)
        self.page.wait_for_timeout(1500)
        later = self.js("FV.store.tractorIds().map(id => [FV.store.pose(id).x, FV.store.pose(id).y])")
        self.assertNotEqual(first, later)                                       # the farm moves
        # the drawn positions are the engine's, not invented by the page
        reported = self.stack.state()["entities"]
        drawn = dict(zip(self.js("FV.store.tractorIds()"), self.js(
            "FV.store.tractorIds().map(id => [FV.store.pose(id).x, FV.store.pose(id).y])")))
        for tid, pos in drawn.items():
            self.assertLess(abs(pos[0] - reported[tid]["pose"][0]) + abs(pos[1] - reported[tid]["pose"][1]),
                            40.0, tid)                                          # within a second of travel
        self.page.click("#lv-fleetlist summary")
        self.wait("document.getElementById('lv-fleetlist-body').textContent.includes('tractor_1')")
        listing = self.page.inner_text("#lv-fleetlist-body")
        for name in ("tractor_1", "tractor_2", "tractor_3", "Mowing"):
            self.assertIn(name, listing)                                        # the same farm, as text

        # Stop: asks first while work is unfinished; "no" changes nothing.
        self.page.click("#lv-stop")
        self.wait("document.getElementById('lv-stop-confirm').offsetParent !== null")
        self.page.click("#lv-stop-no")
        self.page.wait_for_timeout(400)
        self.assertEqual(self.writes(), [START])
        self.assertEqual(self.stack.status()["simulator"]["process"], "running")
        launch = self.stack.status()["simulator"]["launch_id"]
        self.page.click("#lv-stop")
        self.page.click("#lv-stop-yes")
        self.wait("fvSim().process === 'stopped' && !!document.getElementById('lv-start')")
        self.assertEqual(self.writes()[1:], [("POST", "/api/simulator/stop", {"session_id": launch})])
        self.wait("document.getElementById('lv-fvflag').textContent.includes('Preview')")
        # ...and within a poll the tractors are back at their configured homes
        # (the layout), not left where telemetry last put them.
        self.wait("FV.store.layout.tractors.every(t => FV.store.pose(t.id).source === 'preview')", 5000)
        self.assertFalse(self.js("FV.store.live"))
        self.assertFalse(self.js("document.getElementById('lv-engine').disabled"))   # may choose again

    # ── what is on screen is said beside the picture, never on it ────────────
    def test_a_battery_says_what_it_used_and_a_low_one_is_explained(self):
        use = {"model": 1, "exhausted": False, "seq": 1, "elapsed_min": 60.0, "start_kwh": 35.84,
               "driving_kwh": 0.5, "pto_kwh": 1.0, "standby_kwh": 0.3, "charged_kwh": 0.0,
               "v2l_kwh": 0.0, "short_kwh": 0.0, "distance_m": 1000.0}
        self.open("?webgl=off")
        self.start()
        fleet = self.stack.fleet
        text = lambda: self.page.inner_text("#lv-sel")                          # noqa: E731

        def card(tractor, soc, **changed):
            home = fleet.tractors[tractor][1]
            fleet.tractors[tractor] = (soc, home)
            if changed:
                fleet.energy_use[tractor] = {**use, **changed}
            self.js(f"fvSelect('tractor', '{tractor}')")
            self.wait("document.getElementById('lv-sel-battery')?.textContent"
                      f".startsWith('{soc:.2f} %')")
            return text()
        # A tractor whose device says nothing about its use: nothing is said either.
        plain = card("tractor_1", 78.88)
        self.assertIn("78.88 % · 30.00 kWh left (as its device reports it)", plain)
        self.assertNotIn("Used this farm day", plain)
        # A simulated one: how much, on what, and that this is an estimate.
        shown = card("tractor_1", 78.77, seq=2)
        self.assertIn("simulation estimate", shown)
        self.assertIn("driving 0.50 kWh (1000 m) · PTO work 1.00 · standby 0.30", shown)
        self.assertFalse(self.js("!!document.getElementById('lv-sel-low')"))
        # Low, then empty, then on a charger.
        self.assertIn("At 2 % it stops.", card("tractor_2", 8.5, seq=2))
        empty = card("tractor_3", 1.95, exhausted=True)
        self.assertIn("It has stopped at 2 % and keeps its task. It goes on from 3 %.", empty)
        self.assertIn("Nothing charges a tractor by itself here", empty)
        self.js("lvEl('lv-fleetlist').open = true")
        self.wait("document.getElementById('lv-fleetlist-body').textContent.includes('2.0 % empty')"
                  " || document.getElementById('lv-fleetlist-body').textContent.includes('1.9 % empty')")
        fleet.charging["tractor_3"] = fleet.chargers[0]
        self.wait("document.getElementById('lv-sel-low').textContent.includes('It is being charged.')")

    def test_the_description_never_covers_the_picture(self):
        self.open()
        boxes = """(() => {const r = id => {const b = document.getElementById(id).getBoundingClientRect();
            return {top: b.top, bottom: b.bottom, left: b.left, right: b.right, width: b.width};};
            return {line: r('lv-viewline'), status: r('lv-fvflag'), what: r('lv-fvflag2'), stage: r('lv-stage'),
                    page: document.documentElement.scrollWidth, window: innerWidth,
                    bar: Math.max(...[...document.querySelectorAll('#lv-viewbar button, #lv-viewbar select')]
                        .filter(e => e.offsetParent).map(e => e.getBoundingClientRect().right))};})()"""

        def check(where):
            b = self.js(boxes)
            self.assertGreater(b["status"]["width"], 0, where)
            self.assertGreater(b["what"]["width"], 0, where)
            for box in (b["line"], b["status"], b["what"]):
                self.assertLessEqual(box["bottom"], b["stage"]["top"] + 0.5, (where, b))
            self.assertLessEqual(max(b["status"]["right"], b["what"]["right"]), b["window"], where)
            self.assertLessEqual(b["page"], b["window"], where)
            self.assertLessEqual(b["bar"], b["window"], where)
            texts = [self.page.inner_text("#lv-fvflag"), self.page.inner_text("#lv-fvflag2")]
            for text in texts:                                      # said once, and not inside the picture
                self.assertNotIn(text, self.page.inner_text("#lv-stage"), where)
            return texts

        def everywhere(state):
            for width, height in ((1280, 860), (390, 844)):
                self.page.set_viewport_size({"width": width, "height": height})
                self.page.wait_for_timeout(250)
                for onboard in (False, True):
                    self.js("fvOnboard('tractor_2', 'rear_rgb')" if onboard else "fvReset()")
                    self.page.wait_for_timeout(200)
                    status, what = check((state, width, onboard))
                    self.assertIn({"stopped": "stopped", "running": "Live"}[state], status)
                    if onboard:
                        for part in ("tractor_2", "Rear RGB"):
                            self.assertIn(part, what)
            self.page.set_viewport_size({"width": 1280, "height": 860})

        everywhere("stopped")
        self.start()
        everywhere("running")
        self.page.click("#lv-fs")
        self.wait("!!document.fullscreenElement")
        self.page.wait_for_timeout(300)
        check("fullscreen")

    # ── Browser 3D, switching views, a lost renderer ─────────────────────────
    def test_browser_3d_switching_views_keeps_the_session_and_a_lost_renderer_falls_back(self):
        self.open()
        if not self.js("FV.gl.ok"):
            self.skipTest("this Chromium has no WebGL 2 (the map path is tested above)")
        if self.js("FV.gl.software"):
            # A software renderer: the page opens on the cheaper map by itself,
            # and Browser 3D stays one choice away.
            self.assertEqual(self.js("FV.kind"), "map")
            self.page.select_option("#lv-view", "3d")
        self.wait("FV.kind === '3d' && !!FV.view && !!FV.view.renderer")
        self.start()
        self.assertEqual(self.js("FV.kind"), "3d")
        self.assertIn("Browser 3D", self.page.inner_text("#lv-fvflag2"))
        session = self.js("fvSim().launch_id")
        self.js("fvSelect('tractor', 'tractor_2', false)")
        self.page.select_option("#lv-view", "map")
        self.wait("FV.kind === 'map' && !!FV.view")
        self.assertEqual(self.js("FV.sel"), {"type": "tractor", "id": "tractor_2"})
        self.page.select_option("#lv-view", "3d")
        self.wait("FV.kind === '3d' && !!FV.view && !!FV.view.renderer")
        self.assertEqual(self.js("FV.sel"), {"type": "tractor", "id": "tractor_2"})
        self.assertEqual(self.js("fvSim().launch_id"), session)
        self.assertEqual(self.stack.status()["simulator"]["launch_id"], session)
        # a second viewer has its own camera and sends nothing
        second = self.open(page=self.new_page())
        if self.js("FV.kind", page=second) != "3d":
            second.select_option("#lv-view", "3d")
        self.wait("FV.kind === '3d' && !!FV.view && !!FV.view.renderer", page=second)
        self.js("fvCamSelect('top_down')", page=second)
        second.wait_for_timeout(600)
        self.assertEqual(self.js("FV.camDesc && FV.camDesc.preset", page=second), "top_down")
        self.assertNotEqual(self.js("FV.camDesc && FV.camDesc.preset"), "top_down")
        self.assertEqual(self.writes(), [START])                                # views and cameras are local
        second.close()
        # the browser drops the graphics context: the farm stays visible, as a map, and says why
        self.js("FV.view.renderer.getContext().getExtension('WEBGL_lose_context').loseContext()")
        self.wait("FV.kind === 'map' && !!FV.view")
        self.assertIn("3D view was lost", self.page.inner_text("#live-main"))
        self.assertEqual(self.stack.status()["simulator"]["launch_id"], session)
        self.assertEqual(self.writes(), [START])

    # ── a simulator HARVEST did not start; a controller that cannot be asked ─
    def test_an_external_simulator_is_view_only(self):
        def external(route):
            reply = route.fetch()
            document = reply.json()
            document["simulator"].update({"process": "external", "managed": False,
                                          "engine": "isaac", "engine_label": "Isaac Sim"})
            document["actions"] = []
            route.fulfill(response=reply, json=document)
        self.page.route("**/api/simulator/status*", external)
        self.open(ready="typeof SIM !== 'undefined' && !!SIM.doc")
        self.wait("document.getElementById('lv-why').textContent.includes('External simulator')")
        text = self.page.inner_text("#lv-why")
        self.assertIn("External simulator · view only", text)
        self.assertIn("Stop it where it was started", text)
        self.assertFalse(self.js("!!document.getElementById('lv-start')"))
        self.assertFalse(self.js("!!document.getElementById('lv-stop')"))
        self.assertTrue(self.js("document.getElementById('lv-engine').disabled"))
        self.page.wait_for_timeout(800)
        self.assertEqual(self.writes(), [])
        # it exits: Start comes back by itself
        self.page.unroute("**/api/simulator/status*")
        self.wait("!!document.getElementById('lv-start') && !document.getElementById('lv-start').disabled")
        self.assertNotIn("External simulator", self.page.inner_text("#lv-why"))
        self.assertEqual(self.writes(), [])

    def test_an_unreachable_controller_is_said_to_be_that(self):
        self.stack.stop_controller()
        self.open()
        self.wait("document.getElementById('lv-why').textContent.includes('unavailable')")
        text = self.page.inner_text("#lv-why")
        self.assertIn("Simulation control is unavailable", text)
        self.assertNotIn("External simulator", text)
        self.assertFalse(self.js("!!document.getElementById('lv-start') && "
                                 "!document.getElementById('lv-start').disabled"))
        self.stack.start_controller()
        self.wait("!!document.getElementById('lv-start') && !document.getElementById('lv-start').disabled")
        self.assertEqual(self.writes(), [])


if __name__ == "__main__":
    unittest.main()
