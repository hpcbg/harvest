"""The Analytics tab in a real browser, on stored history.

A headless Chromium drives the real ``dashboard.html`` from the real
``server.Handler``.  The history is written by the real ingestor from invented
farm days (tests/support/history.py, TEST FIXTURE) -- the path from a simulator
through Orion-LD to this page is checked on a running stack, see docs/analytics.md.

Needs Playwright (python -m pip install playwright && python -m playwright
install chromium); without it the module is skipped.
"""
from __future__ import annotations

import csv
import io
import json
import os
import re
import tempfile
import threading
import time
import unittest
from http.server import ThreadingHTTPServer
from pathlib import Path
from unittest import mock

import server
from harvest_integrations.analytics import http as api, rules, settings
from harvest_integrations.analytics.collector import Collector
from tests.support.dds import Wire
from tests.support.history import FakeFarm, History
from tests.test_dashboard_browser import MUTATING, _BROWSER_ERROR, sync_playwright

DAY_MS = 86_400_000
FORMULA = '=HYPERLINK("http://x")'


def play_day(history, farm, cycles=200, fault=False, tasks=("T1", "T2")):
    """One farm day: tractor 1 works, tractor 2 charges.  ``fault`` is an
    INJECTED charger fault: occupied, asked for power, delivering none."""
    engine = rules.Engine(history.store, now=lambda: farm.ms / 1000.0)
    broker = {"reachable": True, "since_ms": farm.ms}
    history.take([farm.event("run.started", day="2026-06-01")], farm.ms)
    for cycle in range(cycles):
        farm.draw_kw = 9.7 if cycle == 77 else 4.0 + (cycle // 20) % 3
        for number, task in enumerate(tasks):
            start = 10 + 70 * number
            if cycle == start:
                farm.drive("tractor_1", task)
                history.take([farm.event("task.assigned", task, "tractor_1", to="assigned",
                                         name=FORMULA if number == 0 else "Mowing")], farm.ms)
            if cycle == start + 25:
                farm.work("tractor_1", task)
                history.take([farm.event("task.started", task, "tractor_1", to="active")], farm.ms)
            if cycle == start + 50:
                farm.unplug("tractor_1")                    # idle again
                history.take([farm.event("task.completed", task, "tractor_1", to="completed")],
                             farm.ms)
        if cycle == 30:
            farm.plug_in("tractor_2", "charger_1", 0.0 if fault else 6.0)
        if cycle == 110:
            farm.unplug("tractor_2")
        if not 140 <= cycle < 148:                          # 16 s that nobody recorded
            engine.observe(history.take(farm.entities(), farm.ms))
        with history.store.transaction():
            engine.evaluate({"updated_ms": farm.ms, "broker": broker})
        farm.tick()
    history.take([farm.close()], farm.ms)


@unittest.skipIf(sync_playwright is None, _BROWSER_ERROR or "")
class AnalyticsCase(unittest.TestCase):
    """Two finished days of June in the history; ``live()`` adds a running one."""

    @classmethod
    def setUpClass(cls):
        cls.folder = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.folder.cleanup)
        cls.path = Path(cls.folder.name) / "history.sqlite3"
        history = cls.history = History(cls.path)
        cls.addClassCleanup(history.close)
        base = int(time.time() * 1000) - DAY_MS
        cls.good, cls.bad = FakeFarm(start_ms=base), FakeFarm(start_ms=base + 7_200_000)
        play_day(history, cls.good)
        play_day(history, cls.bad, fault=True, tasks=("T1",))
        cls.collector = Collector(history.store, settings.Settings())
        for farm in (cls.good, cls.bad):
            assert cls.collector.finalize(history.store.run(farm.run_id)["run_pk"])
        cls.collector.engine = rules.Engine(history.store)
        patcher = mock.patch.dict(os.environ, {"HARVEST_HISTORY_DB": str(cls.path)})
        patcher.start()
        cls.addClassCleanup(patcher.stop)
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
        api._cache._items.clear()                          # noqa: SLF001
        self.collector.heartbeat()
        self.requests, self.errors = [], []
        self.page = self.new_page()

    def tearDown(self):
        # Whatever a test did in this tab: nothing was sent, nothing failed.
        self.assertEqual([r for r in self.requests if r[0] in MUTATING], [])
        self.assertEqual(self.errors, [])

    def new_page(self, width=1280, height=900, theme="light"):
        context = self.browser.new_context(viewport={"width": width, "height": height},
                                           accept_downloads=True)
        self.addCleanup(context.close)
        context.add_init_script(f"localStorage.setItem('htheme', '{theme}')")
        page = context.new_page()
        page.on("request", lambda r: self.requests.append((r.method, r.url)))
        page.on("pageerror", lambda e: self.errors.append(str(e)))
        return page

    def open(self, fragment="#analytics", page=None):
        page = page or self.page
        page.goto(self.base + "/" + fragment)
        run = re.search(r"[?&]run=([^&]+)", fragment)
        if run:                                            # not the day shown before it
            page.wait_for_function("id => document.getElementById('an-run')?.value === id",
                                   arg=run.group(1))
        page.wait_for_selector("#an-lane-power canvas", state="visible")
        page.wait_for_function("document.querySelectorAll('#an-lane-power .an-read b').length > 0")
        page.wait_for_function("document.querySelectorAll('#analytics-main .kpi-card').length === 5")

    def live(self, faulty=False, pump=True):
        """A farm day that is running now (one cycle every quarter second)."""
        farm = FakeFarm(start_ms=int(time.time() * 1000) - 60_000)
        self.history.take([farm.event("run.started", day="2026-06-03")], farm.ms)
        farm.plug_in("tractor_2", "charger_1", 0.0 if faulty else 6.0)
        engine = rules.Engine(self.history.store, now=lambda: farm.ms / 1000.0)
        stop = threading.Event()

        def cycle():
            engine.observe(self.history.take(farm.entities(), farm.ms))
            with self.history.store.transaction():
                engine.evaluate({"updated_ms": farm.ms, "broker": {"reachable": True,
                                                                   "since_ms": 0}})
        for _ in range(30):
            cycle()
            farm.tick()

        def run():
            while not stop.wait(0.25):
                farm.ms = int(time.time() * 1000)
                farm.farm += 0.25
                cycle()
                self.collector.heartbeat()

        def finish():
            stop.set()
            if pump:
                thread.join(timeout=5)
            farm.ms = max(farm.ms, int(time.time() * 1000))
            self.history.take([farm.close()], farm.ms)
        if pump:
            thread = threading.Thread(target=run, daemon=True)
            thread.start()
        self.addCleanup(finish)
        return farm

    # -- reading the page --------------------------------------------------------------
    def text(self, selector):
        return self.page.inner_text(selector)

    def lane(self, name):
        """The words of a chart once its readings are in: they come after the figures."""
        self.page.wait_for_function(
            "id => document.querySelector(`#an-lane-${id} .an-legend`)?.innerText.trim()", arg=name)
        return self.text(f"#an-lane-{name}")

    def tiles(self):
        return {card[0]: card[1:] for card in self.page.evaluate(
            "[...document.querySelectorAll('#analytics-main .kpi-card')].map(c => "
            "[...c.querySelectorAll('.kpi-label,.kpi-val,.kpi-delta')].map(e => e.innerText))")}

    def window(self):
        return self.text(".an-window")

    def analytics_calls(self):
        return [url for _, url in self.requests if "/api/analytics/" in url]

    def quality(self, farm, page=None):
        """What Diagnostics says about the data of a stored run."""
        page = page or self.page
        page.goto(self.base + "/#diag?run=" + farm.run_id)
        page.wait_for_function("document.getElementById('dg-quality')?.innerText.includes('Came by')")
        return page.inner_text("#dg-quality") + page.inner_text("#dg-communication")

    def show(self, farm, **more):
        query = "&".join(f"{k}={v}" for k, v in {"run": farm.run_id, **more}.items())
        self.open("#analytics?" + query)


class TestFirstScreen(AnalyticsCase):
    def test_it_is_useful_without_any_choice(self):
        farm = self.live()
        self.page.goto(self.base + "/")
        self.page.click("#vtab-analytics")
        self.page.wait_for_function("document.querySelectorAll('#analytics-main .kpi-card').length === 5")
        self.page.wait_for_function("document.querySelector('.an-identity').innerText.includes('live')")
        identity = self.text(".an-identity")
        for words in ("Simulation, stored FIWARE history", "Test farm", "Lightweight", "Coverage",
                      "Last observation", farm.run_id[:8]):
            self.assertIn(words, identity)
        self.assertEqual(set(self.tiles()), {"Tasks done", "Energy imported", "Peak demand",
                                             "Charging time", "Open alerts"})
        self.lane("chargers")
        for lane in ("power", "battery", "activity", "chargers", "alerts"):
            box = self.page.locator(f"#an-lane-{lane} canvas").bounding_box()
            self.assertGreater(box["width"], 500, lane)
            self.assertGreater(box["height"], 40, lane)
        self.assertIn("following the live day", self.window())

    def test_a_running_day_moves_on_and_leaving_the_tab_stops_the_asking(self):
        self.live()
        self.open()
        before = self.text(".an-cursor")
        self.page.wait_for_function(
            "before => document.querySelector('.an-cursor').innerText !== before", arg=before)
        self.page.click("#vtab-roi")
        self.page.wait_for_timeout(600)
        asked = len(self.analytics_calls())
        self.page.wait_for_timeout(2600)
        self.assertEqual(len(self.analytics_calls()), asked, "polling goes on in another tab")
        self.page.click("#vtab-analytics")
        self.page.wait_for_function("n => performance.getEntriesByType('resource').filter("
                                    "e => e.name.includes('/api/analytics/')).length > n", arg=asked)

    def test_without_a_history_it_says_so_and_offers_no_figures(self):
        with mock.patch.dict(os.environ, {"HARVEST_HISTORY_DB": ""}):
            self.page.goto(self.base + "/#analytics")
            self.page.wait_for_selector("#analytics-main .an-say.bad")
            self.assertIn("no history service", self.text("#analytics-main .an-banner"))
            self.assertIn("./run_harvest_dashboard.sh", self.text("#analytics-main .an-banner"))
            self.assertEqual(self.page.locator("#analytics-main .kpi-card:visible").count(), 0)

    def test_an_empty_history_names_the_moment_it_began(self):
        with tempfile.TemporaryDirectory() as folder:
            empty = History(Path(folder) / "h.sqlite3")
            self.addCleanup(empty.close)
            Collector(empty.store, settings.Settings()).heartbeat()
            with mock.patch.dict(os.environ, {"HARVEST_HISTORY_DB": str(Path(folder) / "h.sqlite3")}):
                api._cache._items.clear()                  # noqa: SLF001
                self.page.goto(self.base + "/#analytics")
                self.page.wait_for_function(
                    "document.querySelector('#analytics-main .an-empty').innerText.includes('Earlier')")
                self.assertRegex(self.text("#analytics-main .an-empty"),
                                 r"History collection started at \d\d:\d\d UTC .* unavailable")
                # Beside a list of rules that is taller than the screen, and still in sight.
                for width, height in ((1280, 720), (1440, 900), (390, 844)):
                    self.page.set_viewport_size({"width": width, "height": height})
                    self.page.evaluate("scrollTo(0, 0)")
                    for part in (".an-empty-t", "button"):
                        box = self.page.locator(f"#analytics-main .an-empty {part}").bounding_box()
                        self.assertLess(box["y"] + box["height"], height, f"{part} at {width}x{height}")


class TestHistory(AnalyticsCase):
    def test_a_stored_day(self):
        self.show(self.good)
        tiles = self.tiles()
        self.assertEqual(tiles["Tasks done"][0].split(), ["2", "of", "2"])
        self.assertTrue(tiles["Peak demand"][0].startswith("9.7"), "a single reading is never lost")
        self.assertIn("ended", self.text(".an-identity"))
        # The charts keep the hole; what it means for the figures is one link away.
        self.page.locator("#an-lane-power").get_by_role("button", name="Table").click()
        link = self.page.get_by_role("button", name="Incomplete data · View diagnostics")
        self.assertIn("1 gap in the readings", link.get_attribute("title"))
        self.assertEqual(self.page.locator("#analytics-main .an-health").count(), 0)
        self.assertEqual(self.page.locator("#an-run").input_value(), self.good.run_id)

    def test_the_address_brings_the_view_back(self):
        self.show(self.bad, tractor="tractor_2", clock="utc")
        self.assertEqual(self.page.locator("#an-tractor").input_value(), "tractor_2")
        self.assertIn("UTC", self.window())
        self.page.locator("#an-tractor").select_option("tractor_1")
        self.page.wait_for_function("location.hash.includes('tractor=tractor_1')")
        self.page.reload()
        self.page.wait_for_selector("#an-lane-speed canvas", state="visible")
        self.page.wait_for_function("document.getElementById('an-tractor').value === 'tractor_1'")
        self.assertEqual(self.page.locator("#an-run").input_value(), self.bad.run_id)

    def test_the_same_moment_on_both_clocks(self):
        self.show(self.good, range="60")
        self.assertRegex(self.window(), r"farm time")
        self.page.get_by_role("button", name="UTC", exact=True).click()
        self.page.wait_for_function("document.querySelector('.an-window').innerText.includes('UTC')")
        # A range named by its length is that long on the clock that is chosen,
        # and says so: the whole of this day took less than one real hour.
        self.assertEqual(self.seconds_in_view() // 10, 40)
        self.assertEqual(self.page.locator("#an-range option:checked").inner_text(),
                         "Last hour of real time")
        self.page.get_by_role("button", name="Farm time", exact=True).click()
        self.page.wait_for_function("document.querySelector('.an-window').innerText.includes('farm')")
        self.assertEqual(self.page.locator("#an-range option:checked").inner_text(),
                         "Last hour of farm time")
        # What was zoomed into stays the same moment: 100 farm minutes, 100 s here.
        self.page.locator("#an-range").select_option("custom")
        self.page.fill("#an-from", "09:00")
        self.page.fill("#an-to", "10:40")
        self.page.keyboard.press("Enter")
        self.page.wait_for_function("/09:00 – 10:40/.test(document.querySelector('.an-window').innerText)")
        self.page.get_by_role("button", name="UTC", exact=True).click()
        self.page.wait_for_function("document.querySelector('.an-window').innerText.includes('UTC')")
        self.assertAlmostEqual(self.seconds_in_view(), 100, delta=2)

    def seconds_in_view(self):
        low, high = self.page.evaluate(
            "/(\\d+):(\\d+):(\\d+)\\D+(\\d+):(\\d+):(\\d+)/.exec("
            "document.querySelector('.an-window').innerText).slice(1).reduce((a, v, i) => "
            "{ a[i < 3 ? 0 : 1] = a[i < 3 ? 0 : 1] * 60 + +v; return a; }, [0, 0])")
        return (high - low) % 86400

    def test_a_table_holds_the_exact_values_and_the_gap(self):
        self.show(self.good)
        lane = self.page.locator("#an-lane-power")
        button = lane.get_by_role("button", name="show as a table")
        button.focus()
        self.page.keyboard.press("Enter")
        rows = self.page.evaluate("[...document.querySelectorAll('#an-lane-power tbody tr')]"
                                  ".map(r => [...r.cells].map(c => c.innerText))")
        self.assertGreater(len(rows), 100)
        self.assertEqual(rows[0][0], "08:00")
        self.assertRegex(rows[0][1], r"^\d\d:\d\d:\d\d$")
        self.assertIn("9.7", [r[2] for r in rows])
        self.assertEqual(self.page.evaluate("document.querySelector('#an-lane-power .an-table').tabIndex"), 0)

    def test_what_a_closed_day_left_undone_is_not_in_progress(self):
        farm = FakeFarm(start_ms=int(time.time() * 1000) - 2 * DAY_MS)
        self.history.take([farm.event("task.assigned", "T1", "tractor_1", to="assigned")], farm.ms)
        farm.drive("tractor_1", "T1")
        self.history.play(farm, 40)
        self.history.take([farm.event("task.started", "T1", "tractor_1", to="active")], farm.ms)
        self.history.play(farm, 5)
        self.history.take([farm.close()], farm.ms)
        self.show(farm)
        # Two were planned: one was in hand, the other never released.
        self.assertIn("2 unfinished", " ".join(self.tiles()["Tasks done"]))
        self.assertIn("ended before its work was finished", self.text(".an-banner"))

    def test_a_day_that_a_stuck_tractor_never_finished(self):
        """The record names the work, the tractor and the reason, and the next
        day's record leads back to it."""
        start = int(time.time() * 1000) - 3 * DAY_MS
        farm, after = FakeFarm(start_ms=start), FakeFarm(start_ms=start + 600_000)
        self.history.take([farm.event("task.assigned", "T1", "tractor_1", to="assigned",
                                      name="Bin transport")], farm.ms)
        farm.drive("tractor_1", "T1")
        self.history.play(farm, 10)
        farm.motion["tractor_1"].update(speed_mps=0.0, blocked=True,
                                        blocked_reason="trailer_no_room_to_couple")
        self.history.play(farm, 20)
        left = {"unfinished_total": 1, "unfinished": [{
            "task_id": "T1", "name": "Bin transport", "state": "assigned", "tractor": "tractor_1",
            "without_progress_min": 75.0, "blocked_reason": "trailer_no_room_to_couple"}]}
        farm.state, farm.closed = "closed", {"ended_unix": farm.ms / 1000.0, "outcome": "partial",
                                             "closed_reason": "work_unfinished", **left}
        self.history.take([farm.event("run.closed", reason="work_unfinished", outcome="partial",
                                      **left)], farm.ms)
        after.closed = {"continues": farm.run_id}
        self.history.take([after.event("run.started", reason="carried_over",
                                       continues=farm.run_id)], after.ms)
        self.history.play(after, 10)
        self.history.take([after.close()], after.ms)
        self.show(after)
        self.page.get_by_role("button", name="Show that day").click()
        self.page.wait_for_function("id => document.getElementById('an-run').value === id",
                                    arg=farm.run_id)
        self.page.wait_for_function("document.querySelector('.an-banner').innerText.includes('Bin')")
        banner = self.text(".an-banner")
        self.assertIn("1 of 2 tasks unfinished", banner)
        self.assertIn("neither as completed nor as missed", banner)
        self.assertIn("Bin transport: Tractor 1, no progress for 1 h 15 min of farm time, "
                      "trailer no room to couple", banner)
        self.assertIn("the day was over, with work unfinished", self.text(".an-identity"))
        self.assertEqual(self.tiles()["Tasks done"][0].split(), ["0", "of", "2"])
        # Sent to travel is not travelling: the chart tells the two apart.
        lane = self.lane("activity")
        self.assertIn("Tractor 1 blocked, T1", " ".join(lane.split()))
        self.assertIn("Travelling", lane)
        self.page.locator("#an-lane-activity").get_by_role("button", name="Table").click()
        self.assertRegex(self.text("#an-lane-activity table"), r"Tractor 1\s+Reported blocked\s+yes")


class TestWays(AnalyticsCase):
    """How the readings came into the broker is said, not assumed."""

    def test_the_http_mirror(self):
        self.show(self.good)
        self.assertIn("Into Orion-LD by HTTP mirror", self.text(".an-identity"))
        self.assertIn("Came by HTTP mirror", self.quality(self.good))

    def test_ros_2_over_dds_and_what_was_lost_on_the_way(self):
        farm = FakeFarm(start_ms=int(time.time() * 1000) - 4 * DAY_MS, period_s=1.0)
        wire = Wire(farm)
        for cycle in range(60):
            messages = wire.cycle()
            if not 30 <= cycle < 42:                        # twelve messages of each topic
                for entity in messages:
                    self.history.take([entity], farm.ms + 30)
            farm.tick()
        self.history.take([wire.event("run.closed", reason="session_stopped", outcome="partial")],
                          farm.ms)
        self.show(farm)
        self.assertIn("Into Orion-LD by ROS 2 over DDS", self.text(".an-identity"))
        quality = self.quality(farm)
        self.assertIn("messages lost", quality)
        self.assertRegex(quality, r"Came by ROS 2 over DDS\s+.*grid")

    def test_values_without_a_farm_day(self):
        farm = FakeFarm(start_ms=int(time.time() * 1000) - 5 * DAY_MS)
        wire = Wire(farm)
        for value in (3.5, 0.0, 7.25):
            self.history.take([wire.value("/harvest/grid/draw_kw", value),
                               wire.value("/harvest/tractors/tractor_1/soc_pct", 50.0 + value)],
                              farm.ms + 30)
            farm.tick()
        with self.history.store.transaction():
            self.history.ingestor.due(farm.ms + 60_000)
            self.history.ingestor.flush()
        run_id, = self.history.store.db.execute(
            "SELECT run_id FROM runs WHERE source_kind = 'ros'").fetchone()
        self.page.goto(f"{self.base}/#analytics?run={run_id}")
        self.page.wait_for_function("document.querySelectorAll('#analytics-main .kpi-card').length === 4")
        self.assertEqual(self.tiles()["Values received"][0].strip(), "6")
        self.assertEqual(self.tiles()["Highest grid draw"][0].split(), ["7.25", "kW"])
        self.assertIn("ROS 2 values without a farm day", self.text(".an-identity"))
        self.page.wait_for_function("document.querySelector('#an-lane-power .an-legend').innerText.includes('7.25')")
        self.page.click(".an-more > summary")
        cells = self.page.evaluate("[...document.querySelectorAll('.an-details tbody tr')].map("
                                   "r => [...r.cells].map(c => c.innerText))")
        self.assertIn(["Grid", "3", "3.5 kW", "7.25 kW", "0 kW", "7.25 kW"], [c[1:] for c in cells])
        self.page.goto(f"{self.base}/#diag?run={run_id}")
        self.page.wait_for_function("document.getElementById('dg-quality')?.innerText.includes("
                                    "'without a farm day, a reading time or a number')")


class TestExplore(AnalyticsCase):
    def test_zoom_cursor_and_reset_from_the_keyboard(self):
        self.show(self.good)
        whole = self.window()
        self.page.locator(".an-panel[tabindex='0']").focus()
        for key in ("ArrowLeft", "ArrowLeft"):
            self.page.keyboard.press(key)
        self.page.wait_for_function("document.querySelector('.an-cursor').innerText.includes('At the cursor')")
        self.page.keyboard.press("+")
        self.page.wait_for_function("w => document.querySelector('.an-window').innerText !== w", arg=whole)
        self.page.keyboard.press("0")
        self.page.wait_for_function("w => document.querySelector('.an-window').innerText === w", arg=whole)
        self.page.wait_for_function("document.querySelector('#analytics-main [role=status].sr-only')"
                                    ".textContent.includes('Grid import')")
        self.page.keyboard.press("Escape")
        self.page.wait_for_function("document.querySelector('.an-cursor').innerText.includes('Latest in view')")

    def test_one_cursor_for_every_chart(self):
        self.show(self.good)
        box = self.page.locator("#an-lane-power canvas").bounding_box()
        self.page.mouse.move(box["x"] + box["width"] * 0.42, box["y"] + 60)
        self.page.wait_for_function("document.querySelector('.an-cursor').innerText.includes('At the cursor')")
        at = self.text(".an-cursor")
        self.assertRegex(at, r"\d\d:\d\d farm time · \d\d:\d\d:\d\d UTC")
        self.assertIn("charging", self.text("#an-lane-activity .an-legend"))
        self.assertIn("6 kW, Tractor 2", self.text("#an-lane-chargers .an-legend"))
        self.assertIn("Grid import", self.text("#an-lane-power .an-legend"))

    def test_a_zoom_by_hand_survives_live_updates(self):
        self.live()
        self.open()
        box = self.page.locator("#an-lane-power canvas").bounding_box()
        y = box["y"] + 60
        self.page.mouse.move(box["x"] + 200, y)
        self.page.mouse.down()
        self.page.mouse.move(box["x"] + 420, y, steps=6)
        self.page.mouse.up()
        self.page.wait_for_function("!document.querySelector('.an-window').innerText.includes('following')")
        zoomed, asked = self.window(), len(self.analytics_calls())
        self.page.wait_for_function("n => performance.getEntriesByType('resource').filter("
                                    "e => e.name.includes('/series')).length > n", arg=asked)
        self.page.wait_for_timeout(500)
        self.assertEqual(self.window(), zoomed)
        self.page.get_by_role("button", name="Whole range").click()
        self.page.wait_for_function("document.querySelector('.an-window').innerText.includes('following')")

    def test_a_range_by_hand(self):
        self.show(self.good)
        self.page.locator("#an-range").select_option("custom")
        self.page.fill("#an-from", "09:00")
        self.page.fill("#an-to", "08:00")
        self.page.get_by_role("button", name="Apply").click()
        self.assertIn("the first one earlier", self.text("#analytics-main .an-top"))
        self.page.fill("#an-to", "10:30")
        self.page.keyboard.press("Enter")
        self.page.wait_for_function("/09:00 – 10:30/.test(document.querySelector('.an-window').innerText)")


class TestAlerts(AnalyticsCase):
    def alert(self):
        return self.page.locator(".an-alerts li", has_text="delivers nothing").first

    def test_from_a_finding_to_the_readings_behind_it(self):
        self.show(self.bad)
        self.assertEqual(self.tiles()["Alerts in this run"][0], "1")
        self.alert().locator(".an-alert-head").click()
        self.page.wait_for_selector(".an-alert-body table")
        body = self.text(".an-alert-body")
        for words in ("Observed", "0 kW", "Threshold", "Duration", "Charger 1, Tractor 2", "Rule",
                      "charging.no_delivery", "Likely explanations", "Recommended checks",
                      "Delivered power"):
            self.assertIn(words.lower(), body.lower())
        self.assertRegex(body, r"Noticed\s+\d+ s after it began")
        self.assertIn("alert=", self.page.evaluate("location.hash"))
        # A finished run has no live picture to go to.
        self.assertEqual(self.page.get_by_role("button", name="on farm").count(), 0)
        self.assertIn("not running now", body)
        whole = self.window()
        self.page.get_by_role("button", name="Inspect telemetry").click()
        self.page.wait_for_function("w => document.querySelector('.an-window').innerText !== w", arg=whole)

    def test_a_shared_link_opens_the_finding(self):
        self.show(self.bad)
        self.alert().locator(".an-alert-head").click()
        self.page.wait_for_function("location.hash.includes('alert=')")
        link = self.page.evaluate("location.hash")
        page = self.new_page()
        self.open(link, page)
        page.wait_for_selector(".an-alert-body")

    def test_what_the_farm_does_lasts_farm_time_and_an_outage_real_time(self):
        self.show(self.bad)
        self.assertRegex(self.alert().inner_text(), r"\d min farm time · resolved")

        def as_outage(route):
            body = route.fetch().json()
            for alert in body["alerts"]:
                alert["category"] = "service"
            route.fulfill(json=body)
        self.page.route("**/api/analytics/alerts*", as_outage)
        self.page.reload()
        self.page.wait_for_selector(".an-alerts li")
        self.assertRegex(self.alert().inner_text(), r"\d (min|s) real time · resolved")

    def test_filters(self):
        self.show(self.bad)
        self.page.locator(".an-sevs button", has_text="Warning").click()
        self.page.wait_for_function(
            "document.querySelector('.an-alerts').innerText.includes('No alerts of this severity')")
        self.page.locator(".an-sevs button", has_text="Warning").click()
        self.page.locator("#an-tractor").select_option("tractor_1")
        self.page.wait_for_function("!document.querySelector('.an-alerts').innerText.includes('delivers')")
        self.page.locator("#an-tractor").select_option("tractor_2")
        self.page.wait_for_function("document.querySelector('.an-alerts').innerText.includes('delivers')")

    def test_from_a_live_finding_to_the_tractor_and_nothing_is_commanded(self):
        self.live(faulty=True)
        self.open()
        self.page.wait_for_function("document.querySelector('.an-alerts').innerText.includes('open')")
        self.alert().locator(".an-alert-head").click()
        self.page.get_by_role("button", name="View Tractor 2 on farm").click()
        self.page.wait_for_function("document.getElementById('live-main').style.display !== 'none'")
        self.assertEqual(self.page.evaluate("currentView"), "live")
        self.page.wait_for_timeout(800)                     # tearDown: no request but GET


class TestCompare(AnalyticsCase):
    def test_a_run_that_did_less_work_is_not_ranked_better(self):
        self.show(self.good)
        self.page.get_by_role("button", name="Compare").click()
        self.page.locator("#an-other").select_option(self.bad.run_id)
        self.page.wait_for_selector("[aria-label='Comparison of two runs'] table")
        said = self.text("[aria-label='Comparison of two runs']")
        self.assertIn("neither run is ranked as better", said)
        for words in ("Tasks completed", "Completion rate", "Tasks missed", "Observed",
                      "Energy per completed task", "Peak demand"):
            self.assertIn(words, said)
        rows = dict(self.page.evaluate("[...document.querySelectorAll('[aria-label=\"Comparison of "
                                       "two runs\"] tbody tr')].map(r => [r.cells[0].innerText, "
                                       "[r.cells[1].innerText, r.cells[2].innerText]])"))
        self.assertEqual(rows["Tasks completed"], ["2", "1"])
        self.assertIn("view=compare", self.page.evaluate("location.hash"))


class TestExport(AnalyticsCase):
    def save(self, name):
        self.page.locator(".an-export > summary").click()
        with self.page.expect_download() as caught:
            self.page.get_by_role("button", name=name).click()
        self.page.wait_for_function("document.querySelector('.an-pop').innerText.includes('Saved')")
        return caught.value.suggested_filename, Path(caught.value.path()).read_text(encoding="utf-8")

    def test_the_readings_in_view_as_csv(self):
        self.show(self.good, tractor="tractor_2")
        name, text = self.save("Readings in view as CSV")
        self.assertTrue(name.endswith(".csv"), name)
        rows = list(csv.DictReader(io.StringIO(text.lstrip("\ufeff"))))
        self.assertGreater(len(rows), 500)
        self.assertEqual({r["asset_id"] for r in rows}, {"tractor_2", "grid"})
        self.assertEqual({r["run_id"] for r in rows}, {self.good.run_id})

    def test_a_task_name_cannot_become_a_formula(self):
        self.show(self.good)
        _, text = self.save("Task events of the run as CSV")
        cells = [cell for row in csv.reader(io.StringIO(text)) for cell in row]
        self.assertTrue(any("HYPERLINK" in c for c in cells))
        self.assertFalse([c for c in cells if c[:1] in "=+@" and c], "a spreadsheet would run it")
        self.assertNotIn("<a ", self.page.inner_html("#an-lane-activity"))

    def test_the_figures_as_json(self):
        self.show(self.good)
        _, text = self.save("Figures of the run as JSON")
        document = json.loads(text)
        self.assertEqual(document["schema"], "harvest-analytics/1")


class TestHonesty(AnalyticsCase):
    def test_a_day_nobody_updates_any_more_is_not_called_live(self):
        farm = self.live(pump=False)
        with self.history.store.transaction():              # the last word was two minutes ago
            self.history.store.db.execute(
                "UPDATE runs SET last_ms = last_ms - 120000, last_seen_ms = last_seen_ms - 120000 "
                "WHERE run_id = ?", (farm.run_id,))
        self.show(farm)
        self.assertIn("no longer updated", self.text(".an-identity"))
        self.assertNotIn("· live", self.text(".an-identity"))

    def test_an_unreachable_broker_leaves_the_history_readable(self):
        with mock.patch.object(self.collector, "status", return_value={
                **self.collector.status(), "broker": {"reachable": False, "since_ms": 1_798_700_000_000}}):
            self.collector.heartbeat()
        self.show(self.good)
        self.assertEqual(self.tiles()["Tasks done"][0].split()[0], "2")
        # The day was over long before: its data lack nothing because of it.
        self.assertNotIn("broker", self.page.locator(".an-incomplete").get_attribute("title"))

    def test_a_rule_that_failed_is_named(self):
        """It watches nothing: no alert from it would otherwise look like good news."""
        failed = {"tractor.stalled": {"error": "KeyError: 'x'", "title": "Tractor makes no progress",
                                      "ms": 1_798_700_000_000}}
        with mock.patch.dict(self.collector.engine.failures, failed):
            self.collector.heartbeat()
            self.page.goto(self.base + "/#diag")
            row = self.page.locator("#diag-store .an-health > div", has_text="Rules")
            row.wait_for()
            self.assertIn('"Tractor makes no progress" stopped with an error and watches nothing',
                          row.text_content())
            self.assertEqual(row.locator(".ds-failed").count(), 1)
        self.collector.heartbeat()

    def test_a_silent_collector_is_said_to_be_silent(self):
        with self.history.store.transaction():
            self.history.store.set_meta("collector_heartbeat_ms", int(time.time() * 1000) - 300_000)
        self.page.goto(self.base + "/#diag")
        row = self.page.locator("#diag-store .an-health > div", has_text="History service")
        row.filter(has_text="Nothing new is being recorded").wait_for()
        self.assertEqual(row.locator(".ds-failed").count(), 1)


class TestLayout(AnalyticsCase):
    def test_both_themes_and_both_widths(self):
        for theme in ("light", "dark"):
            for width in (1280, 390):
                with self.subTest(theme=theme, width=width):
                    page = self.new_page(width, 844, theme)
                    self.open(f"#analytics?run={self.bad.run_id}", page)
                    self.assertEqual(page.evaluate("document.documentElement.dataset.theme || 'light'"),
                                     theme)
                    self.assertLessEqual(page.evaluate("document.documentElement.scrollWidth"), width)
                    small = page.evaluate(
                        "[...document.querySelectorAll('#analytics-main .an-lane canvas')].filter("
                        "c => c.offsetParent && c.getBoundingClientRect().width < 200).length")
                    self.assertEqual(small, 0)
                    order = page.evaluate("['#an-lane-power', '.an-alerts', '.an-more'].map(s => "
                                          "document.querySelector(s).getBoundingClientRect().top)")
                    self.assertEqual(order, sorted(order))
                    page.context.close()

    def test_changing_the_theme_repaints_the_charts(self):
        self.show(self.good)
        pixel = ("(() => { const c = document.querySelector('#an-lane-battery canvas');"
                 "return c.toDataURL().length + c.toDataURL().slice(-400); })()")
        before = self.page.evaluate(pixel)
        self.page.evaluate("document.documentElement.dataset.theme = 'dark'")
        self.page.wait_for_timeout(300)
        self.assertNotEqual(self.page.evaluate(pixel), before)


if __name__ == "__main__":
    unittest.main()
