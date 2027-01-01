"""Farm decisions in Analytics, technical matters in Diagnostics, in a real browser.

The same set-up as tests/test_analytics_browser.py: the real page and server on
a history that the real ingestor and the real rules wrote.  The farm days and
their faults are invented (tests/support, TEST FIXTURE).  How the messages come
from ROS 2 over DDS and Orion-LD into such a history is checked on a running
stack, see docs/analytics.md.
"""
from __future__ import annotations

import os
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

from harvest_integrations.analytics import http as api, rules, settings
from harvest_integrations.analytics.collector import Collector
from tests.support.history import History
from tests.support.mixed_day import MixedDay, made_up_alerts
from tests.test_analytics_browser import DAY_MS, AnalyticsCase

INCOMPLETE = "Incomplete data · View diagnostics"
STALL, LOSS, FROZEN = "no progress", "never arrived", "motion report repeats"


class DiagnosticsCase(AnalyticsCase):
    """Beside the two days of the Analytics tests: one with three faults at once."""

    #: A live day is played by a thread of its own, and it writes through the ONE
    #: connection the test writes through too.  SQLite has one transaction on a
    #: connection, so whoever writes while such a day runs takes a turn.  Without
    #: it a test failed now and then (once in six runs of the whole suite) with
    #: "cannot start a transaction within a transaction".
    turn = threading.Lock()

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        base = int(time.time() * 1000) - DAY_MS
        cls.mixed = MixedDay(cls.history, start_ms=base + 14_400_000).faults().close()
        cls.healed = MixedDay(cls.history, start_ms=base + 21_600_000).faults().recover().close()
        for day in (cls.mixed, cls.healed):
            assert cls.collector.finalize(cls.history.store.run(day.run_id)["run_pk"])
        cls.collector.engine = rules.Engine(cls.history.store)

    def diag(self, fragment="", page=None):
        """Open the tab and wait until a run is described there."""
        page = page or self.page
        page.goto(self.base + "/#diag" + fragment)
        page.wait_for_function("document.getElementById('dg-quality')?.innerText.includes('Came by')")
        return page

    def told(self, page=None):
        """What each place lists: titles of the events, in words."""
        return (page or self.page).evaluate(
            "Object.fromEntries([['analytics', '#analytics-main .an-alerts'],"
            "['communication', '#dg-communication .an-alerts'], ['quality', '#dg-quality .an-alerts']]"
            ".map(([name, at]) => [name, [...document.querySelectorAll(at + ' .an-alert-head')]"
            ".map(e => e.innerText.replace(/\\s+/g, ' '))]))")

    def live_day(self, faults=True):
        """A day that is running now; what happens on it is up to the test."""
        day = MixedDay(self.history, start_ms=int(time.time() * 1000) - 100_000)
        day.faults() if faults else day.play(92)
        stop = threading.Event()

        def run():
            while not stop.wait(0.3):
                with self.turn:
                    day.farm.ms = int(time.time() * 1000)
                    day.play(1)
                    self.collector.heartbeat()

        def finish():
            stop.set()
            thread.join(timeout=5)
            with self.turn:
                day.close()
        thread = threading.Thread(target=run, daemon=True)
        thread.start()
        self.addCleanup(finish)
        api._cache._items.clear()                          # noqa: SLF001 -- a list without it
        return day


class TestOneMixedDay(DiagnosticsCase):
    def test_analytics_shows_the_stall_and_diagnostics_the_other_two(self):
        self.open(f"#analytics?run={self.mixed.run_id}")
        self.page.wait_for_selector("#analytics-main .an-alert-head")
        shown = self.told()["analytics"]
        self.assertEqual((len(shown), STALL in shown[0]), (1, True), shown)
        self.assertEqual(self.tiles()["Alerts in this run"][0], "1")
        self.assertIn("0 open · 1 resolved", self.text("#analytics-main"))
        # The lane, its table and the filters speak of the same single event.
        self.page.locator("#an-lane-alerts").get_by_role("button", name="Table").click()
        self.assertEqual(self.page.locator("#an-lane-alerts tbody tr").count(), 1)
        self.assertRegex(" ".join(self.text("#analytics-main .an-sevs").split()),
                         r"Critical 0 . Warning 1 . Note 0")

        self.page.locator(".an-incomplete", has_text=INCOMPLETE).click()
        self.page.wait_for_function("document.querySelectorAll('#diag-run .an-alert-head').length === 2")
        self.page.wait_for_function("document.getElementById('dg-communication').innerText.includes('messages lost')")
        shown = self.told()
        self.assertEqual((len(shown["communication"]), len(shown["quality"])), (1, 1), shown)
        self.assertIn(LOSS, shown["communication"][0])
        self.assertIn(FROZEN, shown["quality"][0])
        page = self.text("#diag-main")
        self.assertEqual((page.count(STALL), page.count(FROZEN)), (0, 1))
        self.assertRegex(self.text("#dg-communication"),
                         r"Grid.*\s+messages lost\s+each: 4 messages never arrived")

    def test_after_recovery_they_are_resolved_in_the_same_places(self):
        self.diag(f"?run={self.healed.run_id}")
        self.page.wait_for_function("document.querySelectorAll('#diag-run .an-alert-head').length === 2")
        shown = self.told()
        self.assertTrue(LOSS in shown["communication"][0] and "resolved" in shown["communication"][0])
        self.assertTrue(FROZEN in shown["quality"][0] and "resolved" in shown["quality"][0])

    def test_a_running_day_shows_them_open_and_says_new_ones_once_where_they_belong(self):
        day = self.live_day()
        self.open()
        self.page.wait_for_function("document.querySelector('#analytics-main .an-alerts').innerText.includes('open')")
        self.assertEqual(self.tiles()["Open alerts"][0], "1")
        self.assertEqual(len(self.told()["analytics"]), 1)
        self.assertIn("1 open", self.text("#analytics-main .diag-title .diag-note"))
        # A technical event is no news here, one on the farm is.
        spoken = "document.querySelector('#analytics-main [aria-live]').textContent"
        now = int(time.time() * 1000)
        with self.turn:
            made_up_alerts(self.history, day.run_id, rule="dds.messages", category="quality",
                           state="open", related=("dds",), prefix="second", first_ms=now)
        self.page.wait_for_timeout(3500)
        self.assertNotIn("dds", self.page.evaluate(spoken))
        self.assertEqual(self.tiles()["Open alerts"][0], "1")
        with self.turn:
            made_up_alerts(self.history, day.run_id, state="open", prefix="second", first_ms=now)
        self.page.wait_for_function(spoken + ".includes('Made up 0 grid.over_cap')", timeout=15000)
        self.assertEqual(self.tiles()["Open alerts"][0], "2")

    def test_one_outage_of_many_devices_is_one_row(self):
        """Every device writes down its own silence; it was one matter all the same."""
        at = self.good.started_ms + 60_000
        rows = [(name, at + n * 10, at + 41_000 + n * 10) for n, name in enumerate(
            ("grid", "tractor_1", "tractor_2", "charger_1", "charger_2"))]
        rows.append(("charger_2", at + 90_000, at + 120_000))
        with self.history.store.transaction():
            self.history.store.db.executemany(
                "INSERT INTO gaps (scope, asset_id, run_id, start_ms, end_ms, reason, detail) VALUES "
                "('device', ?, ?, ?, ?, 'device_unreachable', 'The device did not answer.')",
                [(name, self.good.run_id, start, end) for name, start, end in rows])
        self.addCleanup(self.history.store.db.execute, "DELETE FROM gaps WHERE run_id = ?",
                        (self.good.run_id,))
        api._cache._items.clear()                          # noqa: SLF001
        self.diag(f"?run={self.good.run_id}")
        self.page.wait_for_selector("#dg-quality .task-table")
        listed = [" ".join(row.split()) for row in self.page.evaluate(
            "[...document.querySelectorAll('#dg-quality .task-table tbody tr')].map(r => r.innerText)")]
        self.assertEqual(len(listed), 2, listed)
        self.assertIn("Charger 2 device silent", listed[0])
        self.assertIn("Charger 1, Charger 2, Grid, Tractor 1, Tractor 2 device silent", listed[1])

    def test_an_event_of_an_unknown_rule_is_not_lost(self):
        made_up_alerts(self.history, self.good.run_id, rule="future.oddity", category="something new",
                       severity="odd", first_ms=self.good.started_ms + 1000)
        self.diag(f"?run={self.good.run_id}")
        event = self.page.locator("#dg-quality .an-alert-head", has_text="future.oddity")
        event.click()
        self.assertIn("does not know the rule", self.text("#dg-quality .an-alert-body"))
        self.assertIn("Odd 1", self.text("#dg-quality .an-sevs"))


class TestWaysBetweenTheTabs(DiagnosticsCase):
    def test_run_and_tractor_go_along_and_come_back(self):
        self.open(f"#analytics?run={self.mixed.run_id}&tractor=tractor_2")
        self.page.locator(".an-incomplete").click()
        self.page.wait_for_function("document.getElementById('dg-run')?.value.length > 0")
        self.assertEqual(self.page.input_value("#dg-run"), self.mixed.run_id)
        self.assertEqual(self.page.input_value("#dg-tractor"), "tractor_2")
        where = self.page.evaluate("location.hash")
        self.assertIn(f"run={self.mixed.run_id}", where)
        self.assertIn("tractor=tractor_2", where)
        # The reader is taken to the run, not to the top of the page.
        self.page.wait_for_function("Math.abs(document.getElementById('diag-run')"
                                    ".getBoundingClientRect().top) < innerHeight / 2")
        self.page.select_option("#dg-tractor", "tractor_1")
        self.page.get_by_role("button", name="← Back to Analytics").click()
        self.page.wait_for_selector("#an-lane-power canvas", state="visible")
        self.page.wait_for_function("document.getElementById('an-tractor').value === 'tractor_1'")
        self.assertEqual(self.page.input_value("#an-run"), self.mixed.run_id)

    def test_whoever_follows_the_live_day_goes_on_following_it(self):
        self.live_day()
        self.open()
        self.page.locator(".an-incomplete").click()
        self.page.wait_for_function("document.getElementById('diag-run').innerText.includes('live, still')")
        self.assertNotIn("run=", self.page.evaluate("location.hash"))
        self.page.locator(".dg-back").click()
        self.page.wait_for_function("document.querySelector('.an-identity').innerText.includes('· live')")
        self.assertEqual(self.page.locator("#analytics-main .lv-btn[aria-pressed=true]").first.inner_text(),
                         "Live")

    def test_opened_first_it_asks_for_itself_and_loads_no_analytics(self):
        self.diag()
        self.assertEqual(self.page.input_value("#dg-run"), self.healed.run_id)          # the newest
        self.assertEqual(self.page.locator(".dg-back").inner_text(), "Open this run in Analytics")
        asked = [url for _, url in self.requests]
        self.assertFalse([u for u in asked if "web/analytics.js" in u or "/series" in u], asked)
        self.assertIn("Right now", self.text("#diag-main"))
        self.assertEqual(self.page.evaluate("scrollY"), 0)                  # nobody asked for a run

    def test_a_link_to_one_technical_event_opens_it(self):
        self.diag(f"?run={self.mixed.run_id}")
        self.page.locator("#dg-quality .an-alert-head").first.click()
        self.page.wait_for_function("location.hash.includes('alert=')")
        link, page = self.page.evaluate("location.hash"), self.new_page()
        page.goto(self.base + "/" + link)
        page.wait_for_selector("#dg-quality .an-alert-body table")
        self.assertIn("telemetry.frozen", page.inner_text("#dg-quality .an-alert-body"))
        page.get_by_role("button", name="See that time in Analytics").click()
        page.wait_for_selector("#an-lane-power canvas", state="visible")
        page.wait_for_function("location.hash.includes('from=')")

    def test_an_old_link_to_a_technical_event_in_analytics_shows_the_way(self):
        alert, = [a for a in self.mixed.alerts()
                  if a["rule"] == "dds.messages" and a["run_id"] == self.mixed.run_id]
        self.open(f"#analytics?run={self.mixed.run_id}&alert={alert['alert_id']}")
        self.page.get_by_role("button", name="Show it in Diagnostics").click()
        self.page.wait_for_selector("#dg-communication .an-alert-body")
        self.assertIn("dds.messages", self.text("#dg-communication .an-alert-body"))

    def test_another_run_can_be_chosen_here(self):
        self.diag(f"?run={self.mixed.run_id}")
        self.page.select_option("#dg-run", self.good.run_id)
        self.page.wait_for_function("document.getElementById('dg-communication').innerText.includes('No interruption')")
        self.page.wait_for_function("document.getElementById('dg-quality').innerText.includes('95 %')")
        self.assertIn(self.good.run_id, self.page.evaluate("location.hash"))
        self.assertNotIn(FROZEN, self.text("#diag-run"))


class TestMany(DiagnosticsCase):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.busy = MixedDay(cls.history, start_ms=int(time.time() * 1000) - 2 * DAY_MS)
        cls.busy.play(120).close()
        at = {"first_ms": cls.busy.farm.started_ms + 1000}
        made_up_alerts(cls.history, cls.busy.run_id, 320, **at)
        made_up_alerts(cls.history, cls.busy.run_id, 7, severity="critical", prefix="oldest",
                       rule="charging.no_delivery", related=("charger_1", "tractor_2"), **at)
        made_up_alerts(cls.history, cls.busy.run_id, 260, rule="telemetry.stale", category="quality",
                       related=("tractor_1",), **at)
        assert cls.collector.finalize(cls.history.store.run(cls.busy.run_id)["run_pk"])
        cls.collector.engine = rules.Engine(cls.history.store)

    def test_counts_are_of_the_run_and_filters_reach_beyond_the_page(self):
        self.open(f"#analytics?run={self.busy.run_id}")
        heads = "document.querySelectorAll('#analytics-main .an-alert-head').length"
        self.page.wait_for_function(heads + " === 200")
        self.assertEqual(self.tiles()["Alerts in this run"][0], "327")
        self.assertRegex(" ".join(self.text("#analytics-main .an-sevs").split()),
                         r"Critical 7 . Warning 320 . Note 0")
        self.assertIn("200 of 327 events", self.text("#an-lane-alerts"))    # the lane says so too
        # Seven critical ones, all older than the page that was loaded.
        self.page.locator("#analytics-main .an-sevs button", has_text="Critical").click()
        self.page.wait_for_function(heads + " === 7")
        self.page.locator("#analytics-main .an-sevs button", has_text="Critical").click()
        self.page.wait_for_function(heads + " === 200")
        self.page.get_by_role("button", name="Show older events").click()
        self.page.wait_for_function(heads + " === 327")
        self.assertEqual(self.page.get_by_role("button", name="Show older events").count(), 0)
        self.assertNotIn("of 327 events", self.text("#an-lane-alerts"))
        ids = self.page.evaluate("[...document.querySelectorAll('#analytics-main .an-alerts li')].map(e => e.id)")
        self.assertEqual(len(set(ids)), 327)

    def test_technical_events_have_pages_of_their_own(self):
        self.diag(f"?run={self.busy.run_id}")
        heads = "document.querySelectorAll('#dg-quality .an-alert-head').length"
        self.page.wait_for_function(heads + " === 200")
        self.assertIn("260 resolved", self.text("#dg-quality"))
        self.page.locator("#dg-quality").get_by_role("button", name="Show older events").click()
        self.page.wait_for_function(heads + " === 260")
        self.page.select_option("#dg-tractor", "tractor_2")
        self.page.wait_for_function(heads + " === 0")
        self.assertIn("0 open · 0 resolved", self.text("#dg-quality"))


class TestStatesOfTheServices(DiagnosticsCase):
    def broken_broker(self):
        status = {**self.collector.status(),
                  "broker": {"reachable": False, "since_ms": int(time.time() * 1000) - 90_000}}
        return mock.patch.object(self.collector, "status", return_value=status)

    def test_an_unreachable_broker(self):
        """Said once, in the live part.  The stored day stays readable, and only
        a day that is running now lacks something because of it."""
        with self.broken_broker():
            self.collector.heartbeat()
            self.diag(f"?run={self.good.run_id}")
            row = self.page.locator("#diag-store .an-health > div", has_text="Context broker")
            self.assertIn("has not answered since", row.inner_text())
            self.assertEqual(row.locator(".ds-failed").count(), 1)
            self.assertIn("95 %", self.text("#dg-quality"))
            self.assertNotIn("has not answered", self.text("#diag-run"))
            self.live_day(faults=False)
            self.open()
            link = self.page.locator(".an-incomplete")
            link.wait_for()
            self.assertIn("The context broker does not answer", link.get_attribute("title"))
            self.assertNotIn("broker", self.text(".an-banner"))
        with self.turn:
            self.collector.heartbeat()

    def test_a_farm_rule_that_failed_makes_a_running_day_doubtful(self):
        failed = {"tractor.stalled": {"error": "KeyError: 'x'", "title": "Tractor makes no progress",
                                      "ms": 1_798_700_000_000}}
        with mock.patch.dict(self.collector.engine.failures, failed):
            self.live_day(faults=False)
            self.open()
            link = self.page.locator(".an-incomplete")
            link.wait_for()
            self.assertIn('"Tractor makes no progress" stopped with an error', link.get_attribute("title"))
        with self.turn:
            self.collector.heartbeat()

    def test_without_a_history_the_live_part_still_works(self):
        with mock.patch.dict(os.environ, {"HARVEST_HISTORY_DB": ""}):
            self.page.goto(self.base + "/#diag")
            self.page.wait_for_selector("#diag-store .an-say.bad")
            self.assertIn("no history service", self.text("#diag-store"))
            self.page.wait_for_function(
                "document.getElementById('diag-run').innerText.includes('no history service')")
            self.page.wait_for_selector("#diag-services .diag-card")
            self.assertEqual(self.page.locator("#dg-run:visible, #dg-quality:visible").count(), 0)

    def test_an_empty_history_says_what_will_appear_here(self):
        with tempfile.TemporaryDirectory() as folder:
            empty = History(Path(folder) / "h.sqlite3")
            self.addCleanup(empty.close)
            Collector(empty.store, settings.Settings()).heartbeat()
            with mock.patch.dict(os.environ, {"HARVEST_HISTORY_DB": str(Path(folder) / "h.sqlite3")}):
                api._cache._items.clear()                  # noqa: SLF001
                self.page.goto(self.base + "/#diag")
                self.page.wait_for_function(
                    "document.getElementById('diag-run').innerText.includes('No farm day has been recorded')")
                self.assertIn("running", self.text("#diag-store").lower())

    def test_it_asks_once_in_a_round_and_not_at_all_from_another_tab(self):
        self.live_day(faults=False)
        self.open()
        self.page.click("#vtab-diag")
        self.page.wait_for_function("document.getElementById('dg-quality')?.innerText.includes('Came by')")
        self.page.wait_for_timeout(500)
        before = len(self.requests)
        self.page.wait_for_timeout(11_000)                  # two rounds of five seconds
        asked = [u.split("/api/analytics/")[1].split("?")[0] for _, u in self.requests[before:]
                 if "/api/analytics/" in u]
        for name, most in (("health", 3), ("summary", 3), ("runs", 3), ("alerts", 6)):
            self.assertLessEqual(asked.count(name), most, asked)
            self.assertGreaterEqual(asked.count(name), 1, asked)
        self.assertNotIn("series", asked, "Analytics goes on asking behind this tab")
        self.page.click("#vtab-roi")
        self.page.wait_for_timeout(700)
        before = len(self.requests)
        self.page.wait_for_timeout(5600)
        self.assertEqual([u for _, u in self.requests[before:] if "/api/analytics/" in u], [])

    def test_refresh_asks_again_at_once(self):
        self.diag(f"?run={self.good.run_id}")
        self.page.wait_for_timeout(400)
        before = len(self.requests)
        with self.page.expect_request(lambda r: "/summary?" in r.url):
            self.page.locator("#diag-run").get_by_role("button", name="Refresh").click()
        self.page.wait_for_timeout(900)
        asked = [u for _, u in self.requests[before:]]
        self.assertEqual(len([u for u in asked if "/summary?" in u]), 1, asked)


class TestBatteryInWords(DiagnosticsCase):
    def test_an_older_day_explains_its_flat_line_and_a_new_one_its_estimate(self):
        """The two days of the Analytics tests were recorded without an energy model."""
        self.open(f"#analytics?run={self.good.run_id}")
        self.assertIn("only charging and V2L changed a battery", self.lane("battery"))
        self.open(f"#analytics?run={self.mixed.run_id}")
        lane = self.lane("battery")
        self.assertIn("Simulation estimate, not a measurement", lane)
        self.assertRegex(lane, r"Tractor 1\s+\d\d\.\d\d %")                 # two decimals, always


class TestDiagnosticsLayout(DiagnosticsCase):
    def test_narrow_and_wide_in_both_themes(self):
        for theme in ("light", "dark"):
            for width in (1280, 390):
                with self.subTest(theme=theme, width=width):
                    page = self.new_page(width, 844, theme)
                    self.diag(f"?run={self.mixed.run_id}", page)
                    page.locator("#dg-quality .an-alert-head").first.click()
                    page.wait_for_selector("#dg-quality .an-alert-body table")
                    self.assertLessEqual(page.evaluate("document.documentElement.scrollWidth"), width)
                    boxes = [page.locator(s).bounding_box() for s in ("#dg-communication", "#dg-quality")]
                    if width == 390:                        # one under the other
                        self.assertGreater(boxes[1]["y"], boxes[0]["y"] + boxes[0]["height"] - 1)
                    else:                                   # side by side
                        self.assertGreater(boxes[1]["x"], boxes[0]["x"] + boxes[0]["width"] - 1)
                    page.context.close()


del AnalyticsCase, DiagnosticsCase                         # bases, not tests


if __name__ == "__main__":
    unittest.main()
