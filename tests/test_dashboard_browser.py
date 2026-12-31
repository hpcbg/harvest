"""Browser tests of the dashboard: Live Farm, the Start-here guide, examples.

A real (headless) Chromium drives the real ``dashboard.html`` served by the
real ``server.Handler`` on a RANDOM port -- so every test is also a
custom-port test.  The camera is ``tests.support.fake_preview_producer``:
flat-colour frames labelled TEST FIXTURE.  That proves the relay-to-browser
half of the path and the page's behaviour; it proves NOTHING about Isaac Sim
capture, which has its own GPU smoke test
(``./scripts/run_isaac_sim.sh --self-test-preview``).

Needs Playwright, which is deliberately not a HARVEST dependency:

    python -m pip install playwright && python -m playwright install chromium
    python -m unittest tests.test_dashboard_browser

Without it the whole module is skipped.
"""
from __future__ import annotations

import http.client
import json
import re
import tempfile
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

import server
from harvest_integrations.visualization import relay
from tests.support import fake_preview_producer as fake

try:
    from playwright.sync_api import sync_playwright
    _BROWSER_ERROR = None
except Exception as exc:                                   # pragma: no cover
    sync_playwright = None
    _BROWSER_ERROR = f"Playwright is not installed ({type(exc).__name__})"

ROOT = Path(__file__).resolve().parent.parent
STALE_S = 1.5
MUTATING = ("POST", "PUT", "PATCH", "DELETE")


class _PrefixProxy(BaseHTTPRequestHandler):
    """A minimal reverse proxy that mounts the dashboard under /farm/ -- the
    shape of an HTTPS front end: another origin, a path prefix, and the
    original host passed on in X-Forwarded-Host."""
    backend_port = 0
    protocol_version = "HTTP/1.0"

    def log_message(self, *args):
        pass

    def do_GET(self):
        if not self.path.startswith("/farm/"):
            self.send_error(404)
            return
        conn = http.client.HTTPConnection("127.0.0.1", self.backend_port, timeout=10)
        headers = {k: v for k, v in self.headers.items() if k.lower() != "host"}
        headers["X-Forwarded-Host"] = self.headers.get("Host", "")
        try:
            conn.request("GET", self.path[len("/farm"):], headers=headers)
            resp = conn.getresponse()
            self.send_response(resp.status)
            for key, value in resp.getheaders():
                if key.lower() not in ("connection", "transfer-encoding"):
                    self.send_header(key, value)
            self.end_headers()
            while True:
                chunk = resp.read1(65536)
                if not chunk:
                    break
                self.wfile.write(chunk)
                self.wfile.flush()
        except OSError:
            pass
        finally:
            conn.close()


@unittest.skipIf(sync_playwright is None, _BROWSER_ERROR or "")
class DashboardBrowserTest(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.httpd = ThreadingHTTPServer(("127.0.0.1", 0), server.Handler)
        cls.port = cls.httpd.server_address[1]
        cls.base = f"http://127.0.0.1:{cls.port}"
        cls.thread = threading.Thread(target=cls.httpd.serve_forever, daemon=True)
        cls.thread.start()
        cls._saved = (server._PREVIEW, relay.MIN_STALE_AFTER_S, relay.HEARTBEAT_STALE_S)
        relay.MIN_STALE_AFTER_S = STALE_S                  # keep the suite quick
        relay.HEARTBEAT_STALE_S = STALE_S
        cls._pw = sync_playwright().start()
        try:
            cls.browser = cls._pw.chromium.launch()
        except Exception as exc:                           # browser not downloaded
            cls._pw.stop()
            cls.httpd.shutdown()
            cls.httpd.server_close()
            (server._PREVIEW, relay.MIN_STALE_AFTER_S, relay.HEARTBEAT_STALE_S) = cls._saved
            raise unittest.SkipTest(f"Chromium is not available ({type(exc).__name__})")

    @classmethod
    def tearDownClass(cls):
        cls.browser.close()
        cls._pw.stop()
        (server._PREVIEW, relay.MIN_STALE_AFTER_S, relay.HEARTBEAT_STALE_S) = cls._saved
        cls.httpd.shutdown()
        cls.thread.join(timeout=5)
        cls.httpd.server_close()

    # ── per-test plumbing ────────────────────────────────────────────────
    def setUp(self):
        # Other test modules report simulated clients to the server's shared
        # registry; start each test with none, and put them back afterwards.
        if server._CLIENTS is not None:
            saved_clients = dict(server._CLIENTS._status)
            server._CLIENTS._status.clear()
            self.addCleanup(server._CLIENTS._status.update, saved_clients)
            self.addCleanup(server._CLIENTS._status.clear)
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.relay = relay.PreviewRelay(self.tmp.name, poll_s=0.02, max_viewers=4).start()
        server._PREVIEW = self.relay
        self.addCleanup(self.relay.close)
        self.cam = fake.FakeProducer(self.tmp.name, fps=10.0)
        self._pump_stop = threading.Event()
        self._pump_thread = None
        self.addCleanup(self.stop_camera, clean=False)
        self.context = self.browser.new_context(viewport={"width": 1280, "height": 900},
                                                accept_downloads=True)
        self.addCleanup(self.context.close)
        self.requests, self.page_errors = [], []
        self.page = self.new_page()

    def new_page(self):
        page = self.context.new_page()
        page.on("request", lambda r: self.requests.append((r.method, r.url)))
        page.on("pageerror", lambda e: self.page_errors.append(str(e)))
        return page

    def start_camera(self):
        self._pump_stop.clear()

        def pump():
            while not self._pump_stop.is_set():
                self.cam.publish()
                self.cam.write_status("running")
                self._pump_stop.wait(0.1)
        self._pump_thread = threading.Thread(target=pump, daemon=True)
        self._pump_thread.start()

    def stop_camera(self, clean=False):
        self._pump_stop.set()
        if self._pump_thread is not None:
            self._pump_thread.join(timeout=3)
            self._pump_thread = None
            self.cam.stop(clean=clean)

    def open(self, view=None, base=None):
        self.page.goto((base or self.base) + "/")
        self.page.wait_for_function("typeof startLiveFarm === 'function'")
        if view:
            self.page.click(f"#vtab-{view}")

    def js(self, expression):
        return self.page.evaluate(expression)

    def wait_js(self, expression, timeout=10000):
        self.page.wait_for_function(expression, timeout=timeout)

    def wait_live(self):
        self.wait_js("LV.hasImage && /^(Live|Test fixture) · /.test("
                     "document.getElementById('lv-status').textContent)")

    def text(self, selector):
        return self.page.inner_text(selector)

    def viewers(self):
        with urlopen_json(self.base + "/api/visualization") as doc:
            return doc["preview"]["viewers"]

    def tearDown(self):
        self.assertEqual(self.page_errors, [], "uncaught JavaScript errors")

    # ── page origin ──────────────────────────────────────────────────────
    def test_custom_port_every_request_goes_to_the_serving_origin(self):
        self.start_camera()
        self.open("live")
        self.wait_live()
        self.page.click("#vtab-diag")
        self.page.wait_for_timeout(400)
        self.assertNotEqual(self.port, 8765)
        self.assertEqual(self.js("SRV"), self.base)
        self.assertIn(f"127.0.0.1:{self.port}", self.text("#slbl"))
        origins = {urlsplit(u).scheme + "://" + urlsplit(u).netloc
                   for _m, u in self.requests if not u.startswith(("blob:", "data:"))}
        self.assertEqual(origins, {self.base})
        self.assertFalse([u for _m, u in self.requests if u.startswith(("ws:", "wss:"))])

    def test_no_browser_local_simulator_urls_or_frames(self):
        self.start_camera()
        self.open("live")
        self.wait_live()
        self.assertEqual(self.js("document.querySelectorAll('iframe,frame,embed,object,video').length"), 0)
        self.assertEqual(len(self.page.frames), 1)
        html = self.js("document.getElementById('live-main').outerHTML + "
                       "document.getElementById('live-controls').outerHTML")
        for needle in ("8211", "49100", "47998", "ws://", "wss://", "/tmp/", "/dev/shm", "/run/"):
            self.assertNotIn(needle, html)
        self.assertTrue(self.js("document.getElementById('lv-img').src.startsWith('blob:')"))

    def test_behind_a_prefix_proxy_on_another_origin(self):
        _PrefixProxy.backend_port = self.port
        proxy = ThreadingHTTPServer(("127.0.0.1", 0), _PrefixProxy)
        thread = threading.Thread(target=proxy.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(proxy.server_close)
        self.addCleanup(proxy.shutdown)
        front = f"http://127.0.0.1:{proxy.server_address[1]}/farm"
        self.start_camera()
        self.open("live", base=front)
        self.assertEqual(self.js("SRV"), front)
        self.wait_live()
        urls = [u for _m, u in self.requests if not u.startswith(("blob:", "data:"))]
        self.assertTrue(all(u.startswith(front + "/") for u in urls), urls)
        self.assertTrue(any(u.startswith(front + "/api/visualization/stream.mjpg") for u in urls))

    def test_opened_as_a_file_uses_the_explicit_fallback(self):
        self.page.goto((ROOT / "dashboard.html").as_uri())
        self.page.wait_for_function("typeof startLiveFarm === 'function'")
        self.assertFalse(self.js("SERVED"))
        self.assertEqual(self.js("SRV"), "http://localhost:8765")
        self.page.click("#vtab-live")
        self.assertIn("opened as a file", self.text("#lv-empty-s"))
        self.assertIsNone(self.js("LV.statusTimer"))
        self.assertTrue(self.js("document.getElementById('lv-pause').disabled"))
        self.assertTrue(self.js("document.getElementById('lv-retry').title.length > 0"))

    # ── tabs ─────────────────────────────────────────────────────────────
    def test_five_tabs_in_order_and_operations_is_the_landing_view(self):
        self.open()
        self.assertEqual(self.js("[...document.querySelectorAll('.vtab')].map(t => t.textContent.trim())"),
                         ["Operations", "Live Farm", "Analytics", "ROI & Investment", "Diagnostics"])
        self.assertEqual(self.js("currentView"), "ops")
        self.assertTrue(self.page.is_visible("text=Watch live farm"))
        for view in ("live", "analytics", "roi", "diag", "ops"):
            self.page.click(f"#vtab-{view}")
            shown = self.js("VIEWS.filter(k => document.getElementById(k + '-main').style.display !== 'none')")
            self.assertEqual(shown, [view])
            self.assertEqual(self.js(f"document.getElementById('{view}-controls').style.display"), "flex")
        self.page.click("text=Watch live farm")
        self.assertEqual(self.js("currentView"), "live")

    def test_tabs_work_from_the_keyboard(self):
        self.open()
        self.page.focus("#vtab-live")
        self.page.keyboard.press("Enter")
        self.assertEqual(self.js("currentView"), "live")
        self.page.focus("#vtab-ops")
        self.page.keyboard.press("Space")
        self.assertEqual(self.js("currentView"), "ops")

    def test_repeated_tab_changes_start_one_stream_and_release_it(self):
        self.start_camera()
        self.open("live")
        self.wait_live()
        for _ in range(6):
            self.page.click("#vtab-live")
        self.page.wait_for_timeout(600)
        streams = [u for _m, u in self.requests if "stream.mjpg" in u]
        self.assertEqual(len(streams), 1, streams)
        self.assertEqual(self.relay.viewers, 1)
        for view in ("ops", "live", "roi", "live", "diag", "live"):
            self.page.click(f"#vtab-{view}")
        self.wait_live()
        self.page.wait_for_timeout(500)
        self.assertEqual(self.relay.viewers, 1, "one browser, one viewer slot")
        self.page.click("#vtab-ops")
        self.wait_js("!document.getElementById('lv-img').hasAttribute('src')")
        self.assertIsNone(self.js("LV.statusTimer || LV.tasksTimer || LV.tick || LV.streamCtl"))
        deadline = time.monotonic() + 5
        while self.relay.viewers and time.monotonic() < deadline:
            time.sleep(0.05)
        self.assertEqual(self.relay.viewers, 0, "leaving the tab releases the stream")
        before = len(self.requests)
        self.page.wait_for_timeout(2600)
        late = [u for _m, u in self.requests[before:] if "/api/visualization" in u or "/api/tasks" in u]
        self.assertEqual(late, [], "no polling after the view is left")

    def test_closing_the_tab_releases_the_stream(self):
        self.start_camera()
        self.open("live")
        self.wait_live()
        self.assertEqual(self.relay.viewers, 1)
        self.page.close()
        deadline = time.monotonic() + 5
        while self.relay.viewers and time.monotonic() < deadline:
            time.sleep(0.05)
        self.assertEqual(self.relay.viewers, 0)
        self.page = self.new_page()                         # for tearDown

    def test_two_browsers_share_one_source(self):
        self.start_camera()
        self.open("live")
        other = self.new_page()
        other.goto(self.base + "/")
        other.click("#vtab-live")
        self.wait_live()
        other.wait_for_function("LV.hasImage")
        self.assertEqual(self.relay.viewers, 2)
        self.assertEqual(self.js("LV.session"), other.evaluate("LV.session"))

    # ── live states ──────────────────────────────────────────────────────
    def test_no_camera_is_a_truthful_empty_state_and_requests_no_recording(self):
        self.open("live")
        self.wait_js("LV.doc !== null")
        self.assertEqual(self.text("#lv-empty-t"), "No live camera is connected.")
        self.assertFalse(self.js("LV.hasImage"))
        self.assertFalse(self.js("document.getElementById('lv-img').hasAttribute('src')"))
        for control in ("lv-pause", "lv-snap", "lv-fs"):
            self.assertTrue(self.js(f"document.getElementById('{control}').disabled"), control)
            self.assertTrue(self.js(f"document.getElementById('{control}').title.length > 0"), control)
        self.assertFalse([u for _m, u in self.requests if "stream.mjpg" in u or "frame.jpg" in u])
        # No recording and no example still: nothing of the kind is on the page
        # or fetched, and the copy names the supported fallback instead.
        self.assertEqual(self.js("document.querySelectorAll('[id^=lv-rec],#lv-example,#lv-exflag').length"), 0)
        self.assertNotIn("recorded example", self.text("#live-main").lower())
        self.assertIn("Lightweight CPU", self.text("#lv-empty-s"))
        self.page.wait_for_timeout(2500)                    # a couple of status polls
        self.page.reload()
        self.page.click("#vtab-live")
        self.wait_js("LV.doc !== null")
        self.page.wait_for_timeout(500)
        self.assertFalse([u for _m, u in self.requests if "/media/" in u or ".gif" in u])
        # Launch instructions live under "For operators", closed by default.
        self.assertFalse(self.js("document.querySelectorAll('details.lv-more')[1].open"))
        self.assertIn("./run_harvest_dashboard.sh isaac", self.js("document.getElementById('lv-operators').textContent"))

    def test_starting_then_first_frame_then_live(self):
        self.cam.write_status("starting", "waiting_for_first_frame")
        self.open("live")
        self.wait_js("document.getElementById('lv-empty-t').textContent === 'Waiting for the first camera frame.'")
        self.assertFalse(self.js("LV.hasImage"))
        self.start_camera()
        self.wait_live()
        # A fixture is never called "Live", and says so on the picture as well.
        self.assertRegex(self.text("#lv-status"), r"^Test fixture · \d+\.\d s ago")
        self.assertNotIn("Live", self.text("#lv-status"))
        self.assertTrue(self.page.is_visible("#lv-fxflag"))
        self.assertIn("Test fixture", self.text("#lv-source"))
        frames = self.js("LV.frames")
        self.page.wait_for_timeout(700)
        self.assertGreater(self.js("LV.frames"), frames + 2)
        box = self.js("(() => { const s = getComputedStyle(document.getElementById('lv-img'));"
                      " return [s.objectFit, document.getElementById('lv-stage').style.aspectRatio]; })()")
        self.assertEqual(box[0], "contain")
        self.assertEqual(box[1].replace(" ", ""), "320/180")

    def test_pause_freezes_this_view_only_and_resume_continues(self):
        self.start_camera()
        self.open("live")
        self.wait_live()
        self.page.click("#lv-pause")
        self.assertEqual(self.text("#lv-pause"), "Resume view")
        self.assertIn("The farm keeps running.", self.text("#lv-status"))
        self.assertIn("The farm keeps running.", self.text("#lv-hint"))
        frames = self.js("LV.frames")
        sequence = self.relay.status()["sequence"]
        self.page.wait_for_timeout(1000)
        self.assertEqual(self.js("LV.frames"), frames, "no frames arrive while paused")
        self.assertGreater(self.relay.status()["sequence"], sequence, "the source kept running")
        self.assertTrue(self.js("LV.hasImage"), "the frozen frame stays on screen")
        self.assertEqual(self.relay.viewers, 0, "a paused view holds no stream")
        # Paused survives leaving and returning; nothing restarts behind the visitor's back.
        self.page.click("#vtab-ops")
        self.page.click("#vtab-live")
        self.page.wait_for_timeout(700)
        self.assertEqual(self.js("LV.frames"), frames)
        self.page.click("#lv-pause")
        self.wait_js(f"LV.frames > {frames}")
        self.wait_live()
        self.assertEqual(self.text("#lv-pause"), "Pause view")

    def test_stale_keeps_the_last_frame_labelled_then_recovers_on_a_new_session(self):
        self.start_camera()
        self.open("live")
        self.wait_live()
        first_session = self.js("LV.session")
        self.stop_camera(clean=False)                       # the producer just vanishes
        self.wait_js("document.getElementById('lv-flag').textContent.startsWith('Last frame · ')")
        self.assertTrue(self.page.is_visible("#lv-flag"))
        self.assertRegex(self.text("#lv-flag"), r"^Last frame · .* old$")
        self.assertRegex(self.text("#lv-status"), r"^Camera lost · last frame .* ago · retrying automatically")
        self.assertNotRegex(self.text("#lv-status"), r"^(Live|Test fixture) ·")
        self.assertTrue(self.js("document.getElementById('lv-stage').classList.contains('dim')"))
        self.assertFalse(self.js("document.getElementById('lv-retry').disabled"))
        self.assertIn("T1", self.text("#lv-task-body"), "telemetry stays visible")
        # The simulator comes back as a NEW session whose numbering starts again.
        self.cam.restart()
        self.start_camera()
        self.wait_js(f"LV.session && LV.session !== '{first_session}'")
        self.wait_live()
        self.assertFalse(self.page.is_visible("#lv-flag"))
        streams = [u for _m, u in self.requests if "stream.mjpg" in u]
        self.assertGreaterEqual(len(streams), 2)
        self.assertIn(self.js("LV.session"), streams[-1])

    def test_clean_producer_stop_removes_the_picture(self):
        self.start_camera()
        self.open("live")
        self.wait_live()
        self.stop_camera(clean=True)
        self.wait_js("!LV.hasImage && LV.doc.preview.state !== 'live'")
        self.assertFalse(self.js("document.getElementById('lv-img').hasAttribute('src')"))
        self.assertNotRegex(self.text("#lv-status"), r"^(Live|Test fixture) ·")

    def test_stream_blocked_falls_back_to_bounded_snapshots(self):
        self.page.route("**/api/visualization/stream.mjpg*", lambda route: route.abort())
        self.start_camera()
        self.open("live")
        self.wait_js("LV.playback === 'snapshot' && LV.hasImage", timeout=20000)
        self.assertIn("snapshot mode", self.text("#lv-status"))
        streams = [u for _m, u in self.requests if "stream.mjpg" in u]
        self.assertLessEqual(len(streams), 4, "bounded stream retries")
        self.assertEqual(self.relay.viewers, 0)

    def test_stream_and_snapshot_blocked_is_a_playback_error_with_retry(self):
        self.page.route("**/api/visualization/stream.mjpg*", lambda route: route.abort())
        self.page.route("**/api/visualization/frame.jpg*", lambda route: route.abort())
        self.start_camera()
        self.open("live")
        self.wait_js("LV.playback === 'error'", timeout=30000)
        self.assertIn("could not play it", self.text("#lv-empty-t"))
        snaps = len([u for _m, u in self.requests if "frame.jpg" in u])
        self.page.wait_for_timeout(2500)
        self.assertEqual(len([u for _m, u in self.requests if "frame.jpg" in u]), snaps,
                         "snapshot polling stops after its limit")
        self.assertIn("T1", self.text("#lv-task-body"), "telemetry is independent of video")
        self.page.unroute("**/api/visualization/stream.mjpg*")
        self.page.click("#lv-retry")
        self.wait_live()

    def test_telemetry_failure_does_not_stop_the_video(self):
        self.page.route("**/api/tasks", lambda route: route.abort())
        self.start_camera()
        self.open("live")
        self.wait_live()
        self.wait_js("document.getElementById('lv-task-body').textContent.includes('unavailable')")
        self.assertRegex(self.text("#lv-status"), r"^Test fixture ·")

    def test_hidden_page_stops_and_visible_page_resumes(self):
        self.start_camera()
        self.open("live")
        self.wait_live()
        self.js("(() => { Object.defineProperty(document, 'hidden', {configurable: true, get: () => true});"
                " document.dispatchEvent(new Event('visibilitychange')); })()")
        self.wait_js("!LV.on && LV.suspended && !document.getElementById('lv-img').hasAttribute('src')")
        deadline = time.monotonic() + 5
        while self.relay.viewers and time.monotonic() < deadline:
            time.sleep(0.05)
        self.assertEqual(self.relay.viewers, 0)
        self.js("(() => { Object.defineProperty(document, 'hidden', {configurable: true, get: () => false});"
                " document.dispatchEvent(new Event('visibilitychange')); })()")
        self.wait_live()

    def test_snapshot_downloads_the_frame_on_screen(self):
        self.start_camera()
        self.open("live")
        self.wait_live()
        with self.page.expect_download() as info:
            self.page.click("#lv-snap")
        download = info.value
        self.assertRegex(download.suggested_filename, r"^harvest-farm-.*\.jpg$")
        data = Path(download.path()).read_bytes()
        self.assertEqual(data[:3], b"\xff\xd8\xff")
        self.assertEqual(data[-2:], b"\xff\xd9")

    def test_task_list_counts_come_from_the_task_response(self):
        self.open("live")
        self.wait_js("LV.tasksDoc !== null")
        with urlopen_json(self.base + "/api/tasks") as doc:
            rows = doc["tasks"]
        self.wait_js("document.querySelectorAll('#lv-task-body .lv-chips .lv-chip').length === 6")
        chips = self.js("[...document.querySelectorAll('#lv-task-body .lv-chips .lv-chip')].map(c => c.textContent.trim())")
        total = sum(int(re.search(r'(\d+) \w+$', c).group(1)) for c in chips)
        self.assertEqual(total, len(rows))
        self.assertEqual(self.js("[...document.querySelectorAll('#lv-task-body th')].map(t => t.textContent)"),
                         ["Tractor", "Assigned task", "State", "Deadline (farm time)"])
        self.assertIn("independent of the picture", self.text("#lv-task-age"))

    # ── the viewer only watches ──────────────────────────────────────────
    def test_live_view_makes_no_mutating_request(self):
        self.start_camera()
        self.open("live")
        self.wait_live()
        self.page.click("#lv-pause")
        self.page.click("#lv-pause")
        self.wait_live()
        self.page.click("#lv-retry")
        self.page.wait_for_timeout(2500)
        self.assertEqual([(m, u) for m, u in self.requests if m in MUTATING], [])
        # Passive viewing reads; it never writes.  (/api/simulator/status is the
        # read-only state of the Start button; the deliberate actions and the
        # exact requests they send are in tests/test_simulator_browser.py.)
        allowed = ("/api/visualization", "/api/tasks", "/api/fleet/snapshot",
                   "/health", "/api/config", "/chart.js", "/api/simulator/status",
                   # the browser's own farm views: static files and read-only state
                   "/api/simulator/state", "/api/farm/", "/web/", "/farm-assets/")
        paths = {urlsplit(u).path for _m, u in self.requests if u.startswith("http")} - {"/"}
        self.assertFalse([p for p in paths if not p.startswith(allowed)], paths)

    def test_watching_does_not_invalidate_operations_or_roi(self):
        self.start_camera()
        self.open()
        self.page.click("#p-smart")                          # 2 scenarios keep the run short
        self.page.click("#p-pv_roof")
        self.page.click("#runbtn")
        self.wait_js("document.getElementById('results').style.display === 'flex'", timeout=180000)
        self.assertEqual(self.js("roiState()"), "ready")
        run_id = self.js("opsRun.id")
        html = self.js("document.getElementById('results').innerHTML.length")
        self.js("document.getElementById('in-seed').dataset.probe = 'kept'")
        posts = len([m for m, _u in self.requests if m in MUTATING])
        self.page.click("text=Watch live farm")
        self.wait_live()
        self.page.click("#lv-pause")
        self.page.click("#lv-pause")
        self.page.wait_for_timeout(1500)
        self.page.click("#vtab-ops")
        self.assertEqual(self.js("roiState()"), "ready")
        self.assertEqual(self.js("opsRun.id"), run_id)
        self.assertEqual(self.js("document.getElementById('results').innerHTML.length"), html)
        self.assertEqual(self.js("document.getElementById('results').style.display"), "flex")
        self.assertEqual(self.js("document.getElementById('ops-stale').style.display"), "none")
        self.assertEqual(self.js("document.getElementById('in-seed').dataset.probe"), "kept")
        self.assertEqual(len([m for m, _u in self.requests if m in MUTATING]), posts)

    # ── guide and examples ───────────────────────────────────────────────
    def test_guide_is_dismissible_and_show_guide_brings_it_back(self):
        self.open()
        self.assertTrue(self.page.is_visible("#guide"))
        self.assertIn("Can the farm finish today's work without overloading the grid?", self.text("#guide"))
        self.assertIn("does not send these settings to the running farm", self.text("#guide"))
        self.page.click("text=Hide guide")
        self.assertFalse(self.page.is_visible("#guide"))
        self.page.reload()
        self.page.wait_for_function("typeof startLiveFarm === 'function'")
        self.assertFalse(self.page.is_visible("#guide"), "the choice is remembered")
        self.page.click("#vtab-roi")
        self.assertFalse(self.page.is_visible("text=Show guide"))
        self.page.click("#vtab-ops")
        self.page.click("text=Show guide")
        self.assertTrue(self.page.is_visible("#guide"))
        self.page.click("#guide >> text=Compare strategies >> nth=-1")
        self.assertEqual(self.js("document.activeElement.id"), "in-grid")
        self.page.click("#guide >> text=Watch the farm >> nth=-1")
        self.assertEqual(self.js("currentView"), "live")

    def test_example_shows_changes_first_applies_on_request_and_restores(self):
        self.open()
        self.js("(() => { setParam('grid', 12); setParam('seed', 77); })()")
        before = self.js("({p: Object.assign({}, params), a: [...active].sort()})")
        self.page.click("#gd-card-grid >> text=Load example")
        # Previewing changes nothing.
        self.assertEqual(self.js("({p: Object.assign({}, params), a: [...active].sort()})"), before)
        preview = self.text("#gd-prev-grid")
        self.assertIn("12 kW →", preview)
        self.assertIn("7 kW", preview)
        self.assertIn("RNG seed 77", preview)
        self.assertIn("nothing is run", preview)
        self.page.click("#gd-apply-grid")
        self.assertEqual(self.js("params.grid"), 7)
        self.assertEqual(self.js("document.getElementById('in-grid').value"), "7")
        self.assertEqual(self.js("[...active].sort()"), ["full_smart", "naive"])
        self.assertEqual(self.js("params.seed"), 77, "same seed")
        self.assertEqual(self.js("params.tasks"), before["p"]["tasks"], "same task set")
        self.assertIn("Nothing has been run", self.text("#gd-card-grid"))
        # A second example on top still restores to the visitor's own settings.
        self.page.click("#gd-card-solar >> text=Load example")
        self.page.click("#gd-apply-solar")
        self.assertEqual(self.js("params.pv"), 10)
        self.page.click("text=Restore previous settings")
        self.assertEqual(self.js("({p: Object.assign({}, params), a: [...active].sort()})"), before)
        self.assertEqual(self.js("document.getElementById('in-grid').value"), "12")
        self.assertEqual([(m, u) for m, u in self.requests if m in MUTATING], [],
                         "loading an example never runs a job")
        self.assertEqual(self.js("document.getElementById('results').style.display"), "none")

    def test_example_values_are_supported_by_the_controls(self):
        self.open()
        bad = self.js("""(() => { const bad = [];
          for (const ex of EXERCISES) {
            for (const [k, v] of Object.entries(ex.params)) {
              const el = document.getElementById('in-' + k);
              if (!el || v < +el.min || v > +el.max || ((v - +el.min) / +(el.step || 1)) % 1 > 1e-9) bad.push(ex.id + ':' + k);
            }
            for (const s of (ex.scenarios || [])) if (!SCS.some(x => x.id === s)) bad.push(ex.id + ':' + s);
          } return bad; })()""")
        self.assertEqual(bad, [])

    def test_after_a_run_the_summary_reports_only_what_the_run_returned(self):
        self.open()
        self.page.click("#gd-card-grid >> text=Load example")
        self.page.click("#gd-apply-grid")
        with self.page.expect_response("**/simulate", timeout=180000) as info:
            self.page.click("#runbtn")
        results = {r["scenario"]: r for r in info.value.json()["results"]}
        self.wait_js("document.getElementById('ops-exsum').style.display === 'block'")
        summary = self.text("#ops-exsum")
        self.assertIn("what this run showed", summary)
        naive, smart = results["Naive"], results["Full smart"]
        for r in (naive, smart):
            self.assertIn(f"{r['completed_tasks']} of {r['total_tasks']}", summary)
            self.assertIn(f"{r['peak_grid_kw']:.1f} kW", summary)
            self.assertIn(f"€{r['total_cost_eur']:.2f}", summary)
        if naive["peak_grid_kw"] > 7.05:
            self.assertIn("above the 7 kW limit", summary)
        self.assertNotRegex(summary.lower(), r"\b(better|best|improve|winner|should)\b")
        self.assertIn("ROI", summary)
        # Changing a setting flags the results as belonging to the previous settings.
        self.assertEqual(self.js("document.getElementById('ops-stale').style.display"), "none")
        self.js("setParam('grid', 9)")
        self.assertEqual(self.js("document.getElementById('ops-stale').style.display"), "block")
        self.assertEqual(self.js("roiState()"), "stale")

    def test_summary_handles_ties_and_missing_values(self):
        self.open()
        out = self.js("""(() => {
          GD.applied = 'grid';
          const row = (name, extra) => Object.assign({scenario: name, completed_tasks: 5, total_tasks: 6,
            missed_tasks: 1, peak_grid_kw: 7.0, tractor_downtime_pct: 10, total_cost_eur: 4.5, tasks: []}, extra);
          opsAfterRun([row('Naive', {}), row('Full smart', {total_cost_eur: null})], '2026-01-01 10:00:00');
          const a = document.getElementById('ops-exsum').textContent;
          opsAfterRun([row('Naive', {})], '2026-01-01 10:01:00');
          return [a, document.getElementById('ops-exsum').textContent]; })()""")
        self.assertIn("no difference", out[0])
        self.assertIn("n/a", out[0])
        self.assertIn("not reported", out[0])
        self.assertNotIn("NaN", out[0])
        self.assertNotIn("undefined", out[0])
        self.assertIn("did not include both", out[1])

    def test_busy_day_needs_a_saved_baseline_and_compares_like_with_like(self):
        self.open()
        out = self.js("""(() => {
          const row = (done, total) => ({scenario: 'Smart', completed_tasks: done, total_tasks: total,
            missed_tasks: total - done, tractor_downtime_pct: 12.5, total_cost_eur: 9, tasks: []});
          GD.applied = 'busy'; setParam('tasks', 40);
          opsAfterRun([row(22, 41)], '2026-01-01 10:00:00');
          const without = document.getElementById('ops-exsum').textContent;
          GD.applied = null; setParam('tasks', 20);
          opsAfterRun([row(19, 21)], '2026-01-01 10:01:00'); keepBaseline();
          GD.applied = 'busy'; setParam('tasks', 40);
          opsAfterRun([row(22, 41)], '2026-01-01 10:02:00');
          const paired = document.getElementById('ops-exsum').textContent;
          setParam('grid', 6);
          opsAfterRun([row(22, 41)], '2026-01-01 10:03:00');
          return [without, paired, document.getElementById('ops-exsum').textContent]; })()""")
        self.assertIn("no saved baseline", out[0])
        self.assertIn("19 of 21 → 22 of 41", out[1])
        self.assertIn("the workload, not the strategy", out[1])
        self.assertNotIn("not a like-for-like", out[1])
        self.assertIn("not a like-for-like comparison", out[2])
        self.assertIn("Grid cap", out[2])

    # ── themes and narrow screens ────────────────────────────────────────
    def test_both_themes_render_live_farm_with_theme_colours(self):
        self.start_camera()
        self.open("live")
        self.wait_live()
        seen = {}
        for _ in range(2):
            theme = self.js("document.documentElement.getAttribute('data-theme')")
            seen[theme] = self.js("getComputedStyle(document.querySelector('#live-main .lv-panel')).backgroundColor")
            self.assertEqual(seen[theme], self.js(
                "(() => { const d = document.createElement('div'); d.style.background = 'var(--bg2)';"
                " document.body.appendChild(d); const c = getComputedStyle(d).backgroundColor; d.remove(); return c; })()"))
            self.js("toggleTheme()")
        self.assertEqual(set(seen), {"light", "dark"})
        self.assertNotEqual(seen["light"], seen["dark"])
        self.assertRegex(self.text("#lv-status"), r"^Test fixture ·")

    def test_narrow_viewport_stacks_with_the_camera_first(self):
        self.page.set_viewport_size({"width": 390, "height": 800})
        self.start_camera()
        self.open("live")
        self.wait_live()
        self.assertLessEqual(self.js("document.documentElement.scrollWidth"), 390)
        camera = self.page.locator("#lv-stage").bounding_box()
        guide = self.page.locator("#live-controls").bounding_box()
        self.assertLess(camera["y"], guide["y"], "the camera comes before the explanations")
        self.assertLessEqual(camera["width"], 390)
        self.assertAlmostEqual(camera["width"] / camera["height"], 320 / 180, delta=0.05)
        tabs = self.js("[...document.querySelectorAll('.vtab')].every(t => t.getBoundingClientRect().width > 0)")
        self.assertTrue(tabs)
        self.page.click("#vtab-ops")
        self.assertLessEqual(self.js("document.documentElement.scrollWidth"), 390)
        self.assertTrue(self.page.is_visible("#guide"))

    def test_the_farm_view_goes_on_when_harvest_restarts_under_a_running_engine(self):
        """The server numbers its reports and starts from one again; the engine,
        its session and its clock go on.  An older report is still dropped."""
        self.open()
        seen = self.js("""(async () => {
          const {FarmStore} = await import('./web/farmview.js'), farm = new FarmStore({url: p => p});
          const say = (seq, t, x) => farm.ingest({session: 'launch:a', seq, sim_time_unix: t, age_s: 0,
            entities: {tractor_1: {pose: [x, 0], heading_deg: 0}}, routes: {}});
          say(900, 100.0, 1); say(3, 100.4, 2); say(2, 100.2, 99); say(4, 100.6, 3);
          return farm.buffers.get('tractor_1').map(p => p.x);
        })()""")
        self.assertEqual(seen, [1, 2, 3])

    def test_state_changes_are_announced_politely_and_ages_are_not(self):
        self.start_camera()
        self.open("live")
        self.wait_live()
        self.assertEqual(self.js("document.getElementById('lv-announce').getAttribute('aria-live')"), "polite")
        first = self.text("#lv-announce") if self.page.is_visible("#lv-announce") else self.js(
            "document.getElementById('lv-announce').textContent")
        self.page.wait_for_timeout(1200)
        self.assertEqual(self.js("document.getElementById('lv-announce').textContent"), first)
        self.assertNotRegex(first, r"\d s ago")
        self.assertIsNone(self.js("document.getElementById('lv-status').getAttribute('aria-live')"))


class urlopen_json:
    def __init__(self, url):
        self.url = url

    def __enter__(self):
        from urllib.request import urlopen
        with urlopen(self.url, timeout=5) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def __exit__(self, *exc):
        return False


if __name__ == "__main__":
    unittest.main()
