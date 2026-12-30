"""Browser tests of Start simulation and the camera controls.

A real (headless) Chromium drives the real ``dashboard.html`` served by the
real ``server.Handler``, which talks over a real Unix socket to the real host
controller.  The one thing that is NOT real is the simulator: the controller
launches ``tests/support/fake_simulator.py``, a TEST FIXTURE that publishes
numbered colour cards and runs the camera director without USD.

So these tests prove the page, the server routes, the controller and the
camera mailbox, and exactly which requests each deliberate action sends.  They
prove NOTHING about Isaac Sim, the GPU or Docker; those are verified on a real
stack and reported separately.

Needs Playwright (not a HARVEST dependency); without it the module is skipped.
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
import threading
import time
import unittest
from http.server import ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

import server
from harvest_integrations.control import access, controller, service
from harvest_integrations.control.manager import SimulatorManager
from harvest_integrations.tasks import LiveTaskService
from harvest_integrations.visualization import relay
from tests.test_live_tasks import CFG, FakeRuntime

try:
    from playwright.sync_api import sync_playwright
    _BROWSER_ERROR = None
except Exception as exc:                                   # pragma: no cover
    sync_playwright = None
    _BROWSER_ERROR = f"Playwright is not installed ({type(exc).__name__})"

ROOT = Path(__file__).resolve().parent.parent
FAKE = ROOT / "tests" / "support" / "fake_simulator.py"
TOKEN = "operator-token-for-tests-0123456789abcdef"
# One click sends one request, naming the engine and farm the selectors showed
# (the endpoint still accepts {} -- tests/test_simulator_api.py).
START = ("POST", "/api/simulator/start", '{"backend":"isaac","profile":"default"}')


class TaskStub:
    """The real task service, with the two things a test needs to steer."""

    def __init__(self, real):
        self._real = real
        self.day_complete = False
        self.begin_day_calls = 0

    def __getattr__(self, name):
        return getattr(self._real, name)

    def document(self):
        document = self._real.document()
        if self.day_complete:
            document["day_complete"] = True
            document["counts"] = {**document["counts"], "pending": 0,
                                  "completed": len(document["tasks"])}
        return document

    def begin_day(self):
        self.begin_day_calls += 1
        self.day_complete = False
        return self._real.begin_day()


@unittest.skipIf(sync_playwright is None, _BROWSER_ERROR or "")
class SimulatorBrowserTest(unittest.TestCase):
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

    # ── plumbing ─────────────────────────────────────────────────────────
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        root = Path(self.tmp.name)
        self.preview_dir, self.control_dir = root / "preview", root / "control"
        self.preview_dir.mkdir()
        self.mark, self.pause = root / "launches", root / "pause"
        self.sim_env = {**os.environ, "FAKE_SIM_MARK": str(self.mark),
                        "FAKE_SIM_PAUSE_FILE": str(self.pause),
                        "FAKE_SIM_LOAD_S": "0.3", "FAKE_SIM_SCENE_S": "0.3",
                        "FAKE_SIM_FIRST_FRAME_S": "0.3"}
        self.gpu = True
        self.manager = SimulatorManager(
            ROOT, run_dir=root / "run", preview_dir=self.preview_dir,
            launch_argv=[sys.executable, str(FAKE)], launch_env=self.sim_env,
            prepare_argv=[sys.executable, "-c", "pass"], cleanup_argv=[],
            gpu_check=lambda: self.gpu, log=lambda line: None)
        self.addCleanup(self.manager.stop)
        self.sim_env = self.manager.launch_env      # the manager keeps its own copy: steer that one
        self.controller = None
        self.start_controller()
        self.addCleanup(self.stop_controller)

        saved = (server._PREVIEW, server._CONTROL, server._get_task_service,
                 relay.MIN_STALE_AFTER_S, relay.HEARTBEAT_STALE_S)
        self.addCleanup(lambda: (setattr(server, "_PREVIEW", saved[0]),
                                 setattr(server, "_CONTROL", saved[1]),
                                 setattr(server, "_get_task_service", saved[2]),
                                 setattr(relay, "MIN_STALE_AFTER_S", saved[3]),
                                 setattr(relay, "HEARTBEAT_STALE_S", saved[4])))
        relay.MIN_STALE_AFTER_S = relay.HEARTBEAT_STALE_S = 1.5
        self.relay = relay.PreviewRelay(str(self.preview_dir), poll_s=0.02, max_viewers=4).start()
        self.addCleanup(self.relay.close)
        server._PREVIEW = self.relay
        self.control = service.SimulatorControl(
            configured=True, control_dir=self.control_dir,
            operator_access=access.OperatorAccess(operator_token=TOKEN))
        server._CONTROL = self.control
        real = LiveTaskService(CFG, FakeRuntime(), tick_period_s=3600.0,
                               require_simulator=True, simulator_ready=self.control.day_ready)
        self.addCleanup(real.stop)
        self.tasks = TaskStub(real)
        server._get_task_service = lambda: self.tasks
        if server._CLIENTS is not None:
            saved_clients = dict(server._CLIENTS._status)
            server._CLIENTS._status.clear()
            self.addCleanup(server._CLIENTS._status.update, saved_clients)
            self.addCleanup(server._CLIENTS._status.clear)

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), server.Handler)
        self.base = f"http://127.0.0.1:{self.httpd.server_address[1]}"
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()
        self.addCleanup(self.httpd.server_close)
        self.addCleanup(self.httpd.shutdown)

        self.context = self.browser.new_context(viewport={"width": 1280, "height": 800},
                                                accept_downloads=True)
        self.addCleanup(self.context.close)
        self.requests, self.page_errors = [], []
        self.page = self.new_page()

    def start_controller(self):
        self.controller = controller.ControllerServer(self.manager, self.control_dir)
        threading.Thread(target=self.controller.serve_forever,
                         kwargs={"poll_interval": 0.05}, daemon=True).start()

    def stop_controller(self):
        if self.controller is not None:
            self.controller.shutdown()
            self.controller.close()
            self.controller = None

    def new_page(self):
        page = self.context.new_page()
        page.on("request", lambda r: self.requests.append(
            (r.method, urlsplit(r.url).path, r.post_data or "", r.url)))
        page.on("pageerror", lambda e: self.page_errors.append(str(e)))
        return page

    def writes(self):
        """Every mutating request any page of this test has sent, in order."""
        return [(m, p, d) for m, p, d, _u in self.requests if m != "GET"]

    def launches(self):
        return len(self.mark.read_text().split()) if self.mark.exists() else 0

    def open(self, path="/", page=None):
        page = page or self.page
        page.goto(self.base + path)
        page.wait_for_function("typeof startLiveFarm === 'function'")
        return page

    def kind(self, expected, timeout=15000, page=None):
        (page or self.page).wait_for_function(f"LV.kind === {json.dumps(expected)}", timeout=timeout)

    def live(self, timeout=20000, page=None):
        (page or self.page).wait_for_function(
            "LV.kind === 'fixture' && LV.hasImage && !!SIM.doc.camera", timeout=timeout)

    def js(self, expression, page=None):
        return (page or self.page).evaluate(expression)

    def text(self, selector, page=None):
        return (page or self.page).inner_text(selector).strip()

    def start_and_wait_live(self):
        self.open()
        self.kind("sim-stopped")
        self.page.click("#lv-start")
        self.live()

    def tearDown(self):
        self.assertEqual(self.page_errors, [])

    # ── opening the page ─────────────────────────────────────────────────
    def test_opens_on_live_farm_with_start_visible_and_sends_nothing(self):
        self.open()
        self.kind("sim-stopped")
        self.assertEqual(self.js("currentView"), "live")
        self.assertEqual(self.text("#lv-empty-t"), "Start the farm simulation")
        self.assertEqual(self.text("#lv-start"), "Start simulation")
        box = self.page.query_selector("#lv-start").bounding_box()
        self.assertLess(box["y"] + box["height"], 800, "visible without scrolling")
        # The stopped page shows the configured plantation, labelled as a preview
        # -- not a camera picture, not an example image, not a live farm.
        self.page.wait_for_function(
            "document.getElementById('lv-fvflag').textContent.includes('Preview')")
        self.assertEqual(self.text("#lv-fvflag"), "Preview · simulation stopped")
        self.assertTrue(self.page.is_visible("#lv-fvflag"))
        self.assertEqual(self.js("document.querySelectorAll('#lv-exflag,#lv-example,#lv-rec,[id^=lv-rec-]').length"), 0)
        self.assertFalse(self.page.is_visible("#lv-img"))
        self.assertIn("Isaac Sim", self.text("#lv-why"))       # what would run, before launch
        self.assertFalse(self.page.is_visible("#lv-cam"))
        self.assertEqual(self.js("document.querySelectorAll('#lv-empty .le-t').length"), 1)
        self.assertNotIn("No live camera", self.page.inner_text("#live-main"))
        # Reload, a second tab, the other tabs and back, both themes, waiting.
        self.page.reload()
        self.kind("sim-stopped")
        second = self.open(page=self.new_page())
        self.kind("sim-stopped", page=second)
        for tab in ("ops", "roi", "diag", "live"):
            self.page.click(f"#vtab-{tab}")
        self.js("document.documentElement.setAttribute('data-theme','dark')")
        self.page.wait_for_timeout(2500)
        second.close()
        self.assertEqual(self.writes(), [])
        self.assertEqual(self.launches(), 0)
        self.assertEqual(self.manager.status()["process"], "stopped")
        self.assertTrue(self.tasks.document()["held"])

    def test_deliberate_deep_links_win_over_the_landing_view(self):
        for link, view in (("/#ops", "ops"), ("/#diag", "diag"), ("/#roi", "roi"),
                           ("/#live", "live"), ("/#nonsense", "live")):
            self.open(link)
            self.assertEqual(self.js("currentView"), view, link)
        self.page.click("#vtab-ops")
        self.assertEqual(self.js("location.hash"), "#ops")
        self.page.reload()
        self.page.wait_for_function("typeof startLiveFarm === 'function'")
        self.assertEqual(self.js("currentView"), "ops")
        self.assertEqual(self.writes(), [])

    # ── starting ─────────────────────────────────────────────────────────
    def test_one_click_starts_once_and_shows_only_observed_stages(self):
        self.sim_env.update(FAKE_SIM_LOAD_S="1.3", FAKE_SIM_SCENE_S="1.3",
                            FAKE_SIM_FIRST_FRAME_S="1.3")
        self.open()
        self.kind("sim-stopped")
        self.page.click("#lv-start")
        # Immediately: no second activation is possible.
        self.assertTrue(self.js("LV.kind === 'sim-starting' && "
                                "(!document.getElementById('lv-start') || "
                                "document.getElementById('lv-start').disabled)"))
        self.js("typeof simStart === 'function' && simStart()")      # a second "click"
        seen, cards = [], []
        deadline = time.time() + 20
        while time.time() < deadline:
            stage = self.js("SIM.doc && SIM.doc.simulator && SIM.doc.simulator.stage")
            if stage and (not seen or seen[-1] != stage):
                seen.append(stage)
            if self.js("LV.kind") == "sim-starting":
                cards.append(self.page.inner_text("#lv-empty"))
            elif self.js("LV.kind") == "fixture":
                break
            self.page.wait_for_timeout(60)
        for stage in ("kit_loading", "waiting_for_scene", "waiting_for_frames"):
            self.assertIn(stage, seen)
        text = "\n".join(cards)
        self.assertIn("Starting the farm simulation", text)
        self.assertIn("You can leave this tab open.", text)
        self.assertRegex(text, r"Isaac Sim is loading · \d+ s so far")
        self.assertIn("waiting for the first camera frame", text)
        self.assertNotIn("%", text, "no invented percentages")
        self.live()                                         # the real feed, by itself
        self.assertTrue(self.page.is_visible("#lv-cam"))
        self.assertEqual(self.js("document.querySelectorAll('#lv-exflag,#lv-example,#lv-rec,[id^=lv-rec-]').length"), 0)
        self.assertTrue(self.page.is_visible("#lv-fxflag"))  # ...and labelled as the fixture
        self.assertEqual(self.writes(), [START])
        self.assertEqual(self.launches(), 1)

    def test_two_tabs_starting_together_launch_one_simulator(self):
        second = self.open(page=self.new_page())
        self.open()
        for page in (self.page, second):
            self.kind("sim-stopped", page=page)
        for page in (self.page, second):
            page.evaluate("document.getElementById('lv-start').click()")
        self.live()
        self.live(page=second)
        self.assertEqual(self.writes(), [START, START])
        self.assertEqual(self.launches(), 1)
        self.assertEqual(self.js("SIM.doc.simulator.session_id"),
                         self.js("SIM.doc.simulator.session_id", page=second))

    def test_failed_launch_gives_cause_next_action_and_try_again(self):
        self.sim_env["FAKE_SIM_EXIT"] = "3"
        self.open()
        self.kind("sim-stopped")
        self.page.click("#lv-start")
        self.kind("sim-failed")
        self.assertEqual(self.text("#lv-empty-t"), "The simulation did not start")
        self.assertIn("Isaac Sim was not found on this computer.", self.text("#lv-empty-s"))
        self.assertIn("ISAAC_SIM_ROOT", self.text("#lv-empty-s"))
        buttons = self.js("[...document.querySelectorAll('#lv-empty-a button')].map(b => b.textContent)")
        self.assertEqual(buttons, ["See the simulator in Diagnostics"])
        self.assertEqual(self.text("#lv-start"), "Try again")   # the one Start button, in the Simulator bar
        self.assertNotIn("Traceback", self.page.inner_text("#live-main"))
        self.page.reload()                                  # a reload does not retry
        self.kind("sim-failed")
        self.page.wait_for_timeout(1500)
        self.assertEqual(self.writes(), [START])
        del self.sim_env["FAKE_SIM_EXIT"]
        self.page.click("#lv-start")
        self.live()
        self.assertEqual(self.writes(), [START, START])
        self.assertEqual(self.launches(), 2)

    def test_failure_links_to_diagnostics(self):
        self.sim_env["FAKE_SIM_EXIT"] = "9"
        self.open()
        self.kind("sim-stopped")
        self.page.click("#lv-start")
        self.kind("sim-failed")
        self.assertIn("settings are not valid", self.text("#lv-empty-s"))
        self.assertFalse(self.js("!!document.getElementById('lv-start')"),
                         "bad settings are not fixed by trying again")
        self.page.click("text=See the simulator in Diagnostics")
        self.assertEqual(self.js("currentView"), "diag")

    def test_missing_gpu_is_explained_and_nothing_is_spawned(self):
        # Explained BEFORE launch: the engine is shown as unavailable with the
        # reason, Start is disabled for it, and nothing is sent or spawned.
        self.gpu = False
        self.open()
        self.kind("sim-stopped")
        self.page.wait_for_function("document.getElementById('lv-start') && "
                                    "document.getElementById('lv-start').disabled")
        self.assertIn("NVIDIA GPU", self.text("#lv-why"))
        self.assertIn("unavailable here", self.text("#lv-engine"))
        self.page.wait_for_timeout(800)
        self.assertEqual(self.writes(), [])
        self.assertEqual(self.launches(), 0)
        # A request that names it anyway is refused by the server, not substituted.
        reply = self.control.start(engine="isaac", profile="default")
        self.assertFalse(reply.get("accepted"))
        self.assertEqual(self.launches(), 0)
        self.page.click("#vtab-ops")                        # the page stays usable
        self.assertTrue(self.page.is_visible("#ops-main"))

    def test_no_recording_is_requested_stopped_failed_gpu_free_or_reconnecting(self):
        # The recorded clip and the example still are gone: whatever state Live
        # Farm is in, the page asks for no /media/ file and no GIF.
        def recordings():
            return [u for _m, _p, _d, u in self.requests
                    if "/media/" in u or ".gif" in u.lower() or "isaac-sim-" in u]
        self.open()                                         # stopped
        self.kind("sim-stopped")
        self.page.wait_for_timeout(1500)
        self.assertEqual(recordings(), [])
        self.sim_env["FAKE_SIM_EXIT"] = "3"                 # a start that fails
        self.page.click("#lv-start")
        self.kind("sim-failed")
        self.page.wait_for_timeout(1500)
        self.assertEqual(recordings(), [])
        self.assertNotIn("recorded example", self.page.inner_text("#live-main").lower())
        self.page.reload()                                  # reload in the failed state
        self.kind("sim-failed")
        self.page.wait_for_timeout(1500)
        self.assertEqual(recordings(), [])
        self.gpu = False                                    # GPU-free host, second tab
        second = self.open(page=self.new_page())
        second.wait_for_function("!!SIM.doc")
        second.wait_for_timeout(1500)
        second.close()
        self.assertEqual(recordings(), [])
        self.gpu = True
        del self.sim_env["FAKE_SIM_EXIT"]                   # a good start, then reconnection
        self.page.click("#lv-start")
        self.live()
        self.page.reload()
        self.live()
        self.assertEqual(recordings(), [])
        self.assertTrue(self.requests, "requests were recorded")
        self.assertEqual(self.js("document.querySelectorAll('[id^=lv-rec],#lv-example,#lv-exflag').length"), 0)

    def test_crash_offers_start_again_and_only_a_click_restarts(self):
        self.sim_env["FAKE_SIM_CRASH_AFTER_S"] = "2.5"
        self.start_and_wait_live()
        first = self.js("SIM.doc.simulator.session_id")
        self.kind("sim-failed", timeout=20000)
        self.assertEqual(self.text("#lv-empty-t"), "The simulation stopped")
        self.assertEqual(self.text("#lv-start"), "Start simulation")
        self.page.reload()
        self.kind("sim-failed")
        self.page.wait_for_timeout(1500)
        self.assertEqual(self.launches(), 1)
        del self.sim_env["FAKE_SIM_CRASH_AFTER_S"]
        self.page.click("#lv-start")
        self.live()
        self.assertNotEqual(self.js("SIM.doc.simulator.session_id"), first)
        self.assertEqual(self.writes(), [START, START])
        self.assertEqual(self.launches(), 2)

    def test_stopping_only_the_simulator_leaves_start_available(self):
        self.start_and_wait_live()
        self.manager.stop()                                 # what `isaac-stop` does
        self.kind("sim-stopped")
        self.assertEqual(self.text("#lv-start"), "Start simulation")
        self.page.click("#lv-start")
        self.live()
        self.assertEqual(self.launches(), 2)

    def test_an_already_running_simulator_is_reconnected_not_restarted(self):
        self.manager.start()
        self.open()
        self.live()
        self.assertFalse(self.js("!!document.getElementById('lv-start')"))
        self.page.reload()
        self.live()
        self.assertEqual(self.writes(), [])
        self.assertEqual(self.launches(), 1)

    # ── when something is wrong ──────────────────────────────────────────
    def test_unreachable_controller_is_unknown_not_stopped_and_recovers(self):
        self.open()
        self.kind("sim-stopped")
        self.stop_controller()
        self.kind("ctl-down")
        self.assertEqual(self.text("#lv-empty-t"), "Simulation control is unavailable")
        self.assertIn("not known", self.text("#lv-empty-s"))
        self.assertIn("Reconnecting automatically", self.text("#lv-empty-s"))
        self.assertFalse(self.js("!!document.getElementById('lv-start')"))
        self.start_controller()                             # a recreated socket, same directory
        self.kind("sim-stopped", timeout=40000)             # no reload needed
        self.assertEqual(self.text("#lv-start"), "Start simulation")
        self.assertEqual(self.writes(), [])

    def test_stalled_camera_with_a_healthy_process_reconnects_without_a_new_launch(self):
        self.start_and_wait_live()
        session = self.js("SIM.doc.simulator.session_id")
        self.pause.write_text("x")
        self.kind("stale", timeout=20000)
        self.assertRegex(self.text("#lv-status"), r"^Camera reconnecting · last frame .* ago")
        self.assertRegex(self.text("#lv-flag"), r"^Last frame · .* old$")
        self.assertEqual(self.js("SIM.doc.simulator.process"), "running")
        self.assertFalse(self.js("!!document.getElementById('lv-start')"))
        self.pause.unlink()
        self.live()
        self.assertEqual(self.js("SIM.doc.simulator.session_id"), session)
        self.assertEqual(self.writes(), [START])
        self.assertEqual(self.launches(), 1)

    # ── the camera ───────────────────────────────────────────────────────
    def camera_writes(self):
        return [json.loads(d) for m, p, d in self.writes() if p == "/api/simulator/camera"]

    def applied(self, expression, timeout=8000, page=None):
        (page or self.page).wait_for_function(
            f"!SIM.pendingId && SIM.doc.camera && ({expression})", timeout=timeout)

    def test_each_camera_action_sends_exactly_one_request_and_is_acknowledged(self):
        second = self.open(page=self.new_page())
        self.start_and_wait_live()
        session = self.js("SIM.doc.camera.session_id")
        self.assertIn("Camera changes affect everyone watching", self.text("#lv-shared"))
        self.assertEqual(self.js("document.getElementById('lv-cam-select').value"), "whole_farm")
        options = self.js("[...document.querySelectorAll('#lv-cam-select option')].map(o => [o.value, o.disabled])")
        self.assertIn(["follow_tractor:tractor_2", False], options)
        self.assertIn(["charging_depot", False], options)

        self.page.select_option("#lv-cam-select", "follow_tractor:tractor_2")
        self.assertEqual(self.text("#lv-cam-state"), "Applying to the farm camera…")   # pending
        self.applied("SIM.doc.camera.applied.preset === 'follow_tractor'")
        self.assertEqual(self.camera_writes(), [
            {"session_id": session, "preset": "follow_tractor", "target_id": "tractor_2"}])
        self.assertRegex(self.text("#lv-cam-state"), r"^Following tractor_2")
        # Every viewer sees the same selection.
        self.live(page=second)
        second.wait_for_function(
            "document.getElementById('lv-cam-select').value === 'follow_tractor:tractor_2'")

        self.page.click("#lv-cam-in")
        self.applied("SIM.doc.camera.applied.zoom < 1")
        self.assertEqual(self.camera_writes()[1:], [{"session_id": session, "zoom": 0.85}])
        self.assertEqual(self.js("SIM.doc.camera.applied.preset"), "follow_tractor")

        self.page.focus("#lv-stage")
        for _ in range(3):
            self.page.keyboard.press("ArrowRight")           # rapid input: one request
        self.applied("SIM.doc.camera.applied.yaw_deg === 45")
        self.assertEqual(self.camera_writes()[2:], [{"session_id": session, "yaw": 45}])

        self.page.click("#lv-cam-up")
        self.applied("SIM.doc.camera.applied.pitch_deg === 10")
        self.assertEqual(self.camera_writes()[3:], [{"session_id": session, "pitch": 10}])

        self.page.click("#lv-cam-reset")
        self.applied("SIM.doc.camera.applied.is_default")
        self.assertEqual(self.camera_writes()[4:], [{"session_id": session, "preset": "whole_farm"}])
        self.assertEqual(self.js("document.getElementById('lv-cam-select').value"), "whole_farm")
        self.assertRegex(self.text("#lv-cam-state"), r"^Whole farm · default view")

        # Pause, snapshot and fullscreen are local: they send nothing.
        before = len(self.writes())
        self.page.click("#lv-pause")
        self.page.click("#lv-pause")
        with self.page.expect_download():
            self.page.click("#lv-snap")
        self.page.click("#lv-fs")
        self.page.wait_for_function("document.fullscreenElement && document.fullscreenElement.id === 'lv-shell'")
        self.assertTrue(self.page.is_visible("#lv-cam-select"), "controls stay usable in fullscreen")
        self.js("document.exitFullscreen()")
        self.assertEqual(len(self.writes()), before)
        self.assertEqual([w for w in self.writes() if w[1] != "/api/simulator/camera"], [START])
        self.assertEqual([r for r in self.requests if r[0] != "GET" and r[3].startswith(self.base) is False], [])

    def test_camera_controls_have_names_and_work_from_the_keyboard(self):
        self.start_and_wait_live()
        labels = self.js("['lv-cam-left','lv-cam-right','lv-cam-up','lv-cam-down','lv-cam-out','lv-cam-in']"
                         ".map(id => document.getElementById(id).getAttribute('aria-label'))")
        self.assertEqual(labels, ["Orbit left", "Orbit right", "Tilt up", "Tilt down",
                                  "Zoom out", "Zoom in"])
        self.assertEqual(self.js("document.querySelector('label[for=lv-cam-select]').textContent"), "Camera")
        self.page.focus("#lv-cam-left")
        self.page.keyboard.press("Enter")
        self.applied("SIM.doc.camera.applied.yaw_deg === -15")
        self.page.focus("#lv-stage")
        self.page.keyboard.press("0")
        self.applied("SIM.doc.camera.applied.is_default")
        sizes = self.js("[...document.querySelectorAll('#lv-cam button')].map(b => "
                        "[b.getBoundingClientRect().width, b.getBoundingClientRect().height])")
        self.assertTrue(all(w >= 34 and h >= 34 for w, h in sizes), sizes)

    def test_wheel_only_zooms_a_focused_picture_and_drag_orbits(self):
        self.start_and_wait_live()
        box = self.page.query_selector("#lv-stage").bounding_box()
        self.js("document.activeElement.blur()")
        self.page.mouse.move(box["x"] + 300, box["y"] + 200)
        self.page.mouse.wheel(0, 240)                        # scrolling past it: nothing
        self.page.wait_for_timeout(400)
        self.assertEqual(self.camera_writes(), [])
        self.js("window.scrollTo(0, 0)")
        box = self.page.query_selector("#lv-stage").bounding_box()
        self.page.mouse.move(box["x"] + 400, box["y"] + 200)
        self.page.mouse.down()
        for step in range(1, 9):
            self.page.mouse.move(box["x"] + 400 - step * 20, box["y"] + 200)
        self.page.mouse.up()
        self.applied("SIM.doc.camera.applied.yaw_deg > 5")
        self.assertTrue(all(set(w) == {"session_id", "yaw"} for w in self.camera_writes()))
        self.assertLessEqual(len(self.camera_writes()), 4, "a drag is coalesced")

    def test_a_restart_makes_earlier_camera_commands_stale(self):
        self.start_and_wait_live()
        old = self.js("SIM.doc.camera.session_id")
        self.page.select_option("#lv-cam-select", "top_down")
        self.applied("SIM.doc.camera.applied.preset === 'top_down'")
        self.manager.start(restart=True)
        self.page.wait_for_function(
            f"SIM.doc.camera && SIM.doc.camera.session_id !== {json.dumps(old)}", timeout=20000)
        self.assertTrue(self.js("SIM.doc.camera.applied.is_default"))   # a new stage: whole farm
        reply = self.page.evaluate("""async (old) => { const r = await fetch('/api/simulator/camera', {method: 'POST',
            headers: {'Content-Type': 'application/json', 'X-HARVEST-CSRF': SIM.doc.csrf},
            body: JSON.stringify({session_id: old, yaw: 15})}); return [r.status, (await r.json()).error]; }""", old)
        self.assertEqual(reply, [409, "stale_session"])
        self.page.wait_for_timeout(600)
        self.assertTrue(self.js("SIM.doc.camera.applied.is_default"))

    # ── who may do what ──────────────────────────────────────────────────
    def make_everyone_a_viewer(self):
        # As when the dashboard is published to a network from its container.
        self.control.access.in_container = True
        self.control.access.published_bind = "0.0.0.0"
        self.control.access.gateway = "172.18.0.1"

    def test_a_viewer_keeps_live_playback_but_cannot_start_or_steer(self):
        self.make_everyone_a_viewer()
        self.open()
        self.kind("sim-stopped")
        self.assertFalse(self.js("!!document.getElementById('lv-start')"))
        self.assertIn("An operator can start the simulation or change the shared view",
                      self.page.inner_text("#live-main"))
        self.manager.start()                                # an operator starts it elsewhere
        self.live()                                         # ...and the viewer simply sees it
        self.assertTrue(self.js("document.getElementById('lv-cam-select').disabled"))
        self.assertTrue(self.js("document.getElementById('lv-cam-reset').disabled"))
        self.assertIn("Only an operator", self.js("document.getElementById('lv-cam-reset').title"))
        self.page.focus("#lv-stage")
        self.page.keyboard.press("ArrowLeft")
        self.page.keyboard.press("0")
        self.page.wait_for_timeout(500)
        self.assertFalse(self.js("document.getElementById('lv-pause').disabled"))   # local controls work
        self.assertEqual(self.writes(), [])

    def test_operator_sign_in_unlocks_the_controls_without_leaking_the_token(self):
        self.make_everyone_a_viewer()
        self.open()
        self.kind("sim-stopped")
        self.page.click("#lv-signin summary")
        self.page.fill("#lv-token", "not-the-token")
        self.page.click("#lv-signin-btn")
        self.page.wait_for_function("document.getElementById('lv-signin-msg').textContent.includes('not correct')")
        self.assertFalse(self.js("!!document.getElementById('lv-start')"))
        self.page.fill("#lv-token", TOKEN)
        self.page.click("#lv-signin-btn")
        self.page.wait_for_selector("#lv-start")
        self.assertEqual(self.js("document.getElementById('lv-token').value"), "")
        self.assertFalse(self.page.is_visible("#lv-signin"))
        self.assertEqual(self.js("document.cookie"), "", "the session cookie is HttpOnly")
        self.assertFalse([u for _m, _p, _d, u in self.requests if TOKEN in u])
        self.page.click("#lv-start")
        self.live()
        self.assertEqual([w[1] for w in self.writes()],
                         ["/api/simulator/session", "/api/simulator/session", "/api/simulator/start"])

    # ── the farm day ─────────────────────────────────────────────────────
    def test_farm_day_complete_and_a_confirmed_new_day(self):
        self.start_and_wait_live()
        self.assertFalse(self.page.is_visible("#lv-day"))
        self.tasks.day_complete = True                      # the authoritative task state says so
        self.page.wait_for_selector("#lv-day-again")
        self.assertIn("Farm day complete", self.text("#lv-day"))
        first = self.js("SIM.doc.simulator.session_id")
        self.page.click("#lv-day-again")
        self.page.wait_for_selector("#lv-day-yes")
        self.assertIn("for everyone watching", self.text("#lv-day"))
        self.assertIn("Operations results are not affected", self.text("#lv-day"))
        self.assertEqual(self.writes(), [START])            # asking is not doing
        self.page.click("text=Cancel")
        self.page.wait_for_selector("#lv-day-again")
        self.page.click("#lv-day-again")
        self.page.click("#lv-day-yes")
        self.page.wait_for_function(
            f"SIM.doc.simulator.session_id && SIM.doc.simulator.session_id !== {json.dumps(first)}",
            timeout=25000)
        self.live()
        self.assertEqual(self.writes(), [START, ("POST", "/api/simulator/restart-day",
                                                 '{"confirm":"new_farm_day"}')])
        self.assertEqual(self.launches(), 2)
        self.assertGreaterEqual(self.tasks.begin_day_calls, 2)     # the schedule restarted with it
        self.assertFalse(self.page.is_visible("#lv-day"))

    # ── small screens ────────────────────────────────────────────────────
    def test_phone_width_keeps_start_and_the_camera_controls_usable(self):
        self.page.set_viewport_size({"width": 390, "height": 780})
        self.open()
        self.kind("sim-stopped")
        box = self.page.query_selector("#lv-start").bounding_box()
        self.assertLess(box["y"] + box["height"], 780, "Start is visible without scrolling")
        self.assertLessEqual(self.js("document.documentElement.scrollWidth"), 391)
        self.page.click("#lv-start")
        self.live()
        self.assertLessEqual(self.js("document.documentElement.scrollWidth"), 391)
        self.page.click("#lv-cam-in")
        self.applied("SIM.doc.camera.applied.zoom < 1")
        boxes = self.js("[...document.querySelectorAll('#lv-cam button, #lv-cam select')].map(b => "
                        "{const r = b.getBoundingClientRect(); return [r.left, r.right];})")
        self.assertTrue(all(left >= 0 and right <= 391 for left, right in boxes), boxes)


if __name__ == "__main__":
    unittest.main()
