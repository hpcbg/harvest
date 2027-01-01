"""GET /api/analytics/*: what it answers, what it refuses, and that it only reads."""
import copy
import csv
import hashlib
import io
import json
import os
import sqlite3
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path
from unittest import mock

import server
from harvest_integrations.analytics import http as api, queries, rules, settings
from harvest_integrations.analytics.collector import Collector
from tests.support.dds import Wire
from tests.support.history import START_MS, FakeFarm, History
from tests.support.mixed_day import PLACES, MixedDay, made_up_alerts


class ApiCase(unittest.TestCase):
    """Two finished runs and one that is still going."""

    @classmethod
    def setUpClass(cls):
        cls.folder = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.folder.cleanup)
        cls.path = Path(cls.folder.name) / "history.sqlite3"
        history = cls.history = History(cls.path)
        cls.addClassCleanup(history.close)
        cls.first = cls._day(history, FakeFarm(start_ms=START_MS), spike=33.0)
        cls.second = cls._day(history, FakeFarm(start_ms=START_MS + 3_600_000), spike=12.0)
        collector = Collector(history.store, settings.Settings())
        for farm in (cls.first, cls.second):
            assert collector.finalize(history.store.run(farm.run_id)["run_pk"])
        collector.engine = rules.Engine(history.store)
        collector.heartbeat()
        cls.live = FakeFarm(start_ms=START_MS + 7_200_000)
        history.play(cls.live, 20)
        api._cache._items.clear()

    @staticmethod
    def _day(history, farm, spike):
        history.take([farm.event("run.started", day="2026-06-01")], farm.ms)
        for cycle in range(200):
            farm.draw_kw = spike if cycle == 77 else 4.0 + cycle % 3
            if cycle == 20:
                farm.drive("tractor_1", "T1")
                history.take([farm.event("task.assigned", "T1", "tractor_1", to="assigned",
                                         name="=HYPERLINK(\"http://x\")")], farm.ms)
            if cycle == 50:
                farm.work("tractor_1", "T1")
                history.take([farm.event("task.started", "T1", "tractor_1", to="active")], farm.ms)
            if cycle == 90:
                history.take([farm.event("task.completed", "T1", "tractor_1", to="completed")],
                             farm.ms)
                farm.plug_in("tractor_1", "charger_1", 5.0)
            if not 120 <= cycle < 130:                  # ten cycles nobody recorded
                history.take(farm.entities(), farm.ms)
            farm.tick()
        history.take([farm.close()], farm.ms)
        return farm

    def get(self, name, status=200, **query):
        got, document = api.answer(api.PREFIX + name, {k: str(v) for k, v in query.items()},
                                   self.path)
        self.assertEqual(got, status, document)
        return document

    def download(self, **query):
        answer = self.get("export", **query)
        self.assertIsInstance(answer, api.Download)
        with answer.body as body:
            data = body.read()
        self.assertEqual(len(data), answer.size)
        return answer, data.decode("utf-8")


class TestRuns(ApiCase):
    def test_runs_newest_first_page_by_page(self):
        seen, cursor = [], None
        while True:
            page = self.get("runs", limit=1, **({"cursor": cursor} if cursor else {}))
            seen += [r["run_id"] for r in page["runs"]]
            cursor = page["next_cursor"]
            if not cursor:
                break
        self.assertEqual(seen, [self.live.run_id, self.second.run_id, self.first.run_id])
        self.assertEqual(self.get("runs", state="closed")["runs"][0]["run_id"], self.second.run_id)
        self.assertEqual(self.get("runs", profile="other")["runs"], [])

    def test_a_list_entry_says_what_the_run_was_worth(self):
        run = self.get("runs", state="closed")["runs"][0]
        self.assertEqual(run["headline"]["tasks_done"]["value"], 1)
        self.assertEqual(run["coverage"]["status"], "ok")

    def test_without_an_id_the_newest_run(self):
        self.assertEqual(self.get("summary")["run"]["run_id"], self.live.run_id)
        self.get("summary", 404, run_id="00000000-0000-0000-0000-000000000000")
        self.get("summary", 400, run_id="x' OR 1=1 --")

    def test_an_old_open_run_is_not_live(self):
        self.assertFalse(self.get("summary")["run"]["live"])       # last heard of in June


class TestSummary(ApiCase):
    def test_a_stored_summary_and_a_computed_one_agree(self):
        stored = self.get("summary", run_id=self.first.run_id)
        self.assertTrue(stored["final"])
        self.assertFalse(self.get("summary", run_id=self.live.run_id)["final"])
        from harvest_integrations.analytics import summary
        fresh = summary.summarise(self.history.store.db, self.history.store.run(self.first.run_id))
        fresh["data_quality"] = summary.placed(fresh["data_quality"])
        self.assertEqual({k: stored[k] for k in fresh}, json.loads(json.dumps(fresh)))

    def test_the_hole_is_reported_and_not_filled(self):
        coverage = self.get("summary", run_id=self.first.run_id)["coverage"]
        gap, = coverage["gaps"]
        self.assertEqual(gap["end_ms"] - gap["start_ms"], 22_000)
        self.assertAlmostEqual(coverage["pct"], 100 * (1 - 22 / 398), delta=0.6)

    def test_compare_names_differences_and_refuses_a_verdict(self):
        same = self.get("compare", run_id=self.first.run_id, **{"with": self.second.run_id})
        self.assertTrue(same["same_conditions"] and same["rankable"], same["reasons"])
        other = self.get("compare", run_id=self.first.run_id, **{"with": self.live.run_id})
        self.assertFalse(other["rankable"])
        self.assertIn("The second run has not ended.", other["reasons"])
        self.assertTrue(any("number of tasks" in r for r in other["reasons"]))
        self.get("compare", 400, run_id=self.first.run_id)
        self.get("compare", 400, run_id=self.first.run_id, **{"with": self.first.run_id})

    def test_a_day_with_a_head_start_is_not_called_better(self):
        """Measured on two days in a row: the second began with the batteries
        the first had filled, and "used 7.57 kWh less per completed task"."""
        pair = self.get("compare", run_id=self.first.run_id, **{"with": self.second.run_id})["runs"]

        def verdict(change):
            other = copy.deepcopy(pair[1])
            change(other)
            return queries.comparability(pair[0], other)
        self.assertEqual(verdict(lambda b: None)["reasons"], [])

        full = verdict(lambda b: b["tractors"][0]["soc"].update(start_pct=95.0))
        self.assertEqual(full["reasons"], ["Different conditions: battery level at the start."])
        self.assertFalse(full["same_conditions"])
        condition, = full["differences"]
        self.assertEqual((condition["a"]["tractor_1"], condition["b"]["tractor_1"]), (50.0, 95.0))
        # The same fraction of a percent apart is no other start.
        self.assertTrue(verdict(lambda b: b["tractors"][0]["soc"].update(start_pct=51.0))["rankable"])

        longer = verdict(lambda b: b["run"].update(farm_start=0.0))
        self.assertEqual(longer["reasons"], ["Different conditions: hours of the day."])
        self.assertRegex(longer["differences"][0]["b"], r"^00:00 to \d\d:\d\d$")

        stored = verdict(lambda b: b["tractors"][0]["battery_change_kwh"].update(value=2.5))
        self.assertTrue(stored["same_conditions"])
        self.assertEqual(stored["stored_kwh"], [17.3, 2.5])
        self.assertIn("still in the batteries: they ended +17.3 kWh and +2.5 kWh against their start",
                      stored["reasons"][0])


class TestSeries(ApiCase):
    def one(self, **query):
        series, = self.get("series", run_id=self.first.run_id, **query)["series"]
        return series

    def test_units_quality_gaps_and_both_clocks(self):
        series = self.one(metric="grid.draw_kw")
        self.assertEqual((series["unit"], series["count"], series["asset_id"]),
                         ("kW", 190, "grid"))
        self.assertEqual((series["ms"][0], series["farm"][0], series["value"][0]),
                         (START_MS, 480.0, 4.0))
        self.assertEqual(len(series["gaps"]), 1)
        self.assertEqual(series["gaps"][0]["reason"], "not_observed")
        self.assertEqual(series["entity_type"], "FarmEnergySystem")

    def test_thinning_keeps_the_peak(self):
        series = self.one(metric="grid.draw_kw", max_points=20)
        self.assertLessEqual(len(series["value"]), 20)
        self.assertTrue(series["downsampled"])
        self.assertIn(33.0, series["value"])

    def test_the_same_range_on_either_clock(self):
        farm = self.one(metric="grid.draw_kw", start=500, end=540, clock="farm")
        utc = self.one(metric="grid.draw_kw", start=(START_MS + 20_000) / 1000,
                       end="2026-06-01T06:01:00Z", clock="utc")
        self.assertEqual(farm["ms"], utc["ms"])
        self.assertEqual((farm["farm"][0], farm["farm"][-1]), (500.0, 540.0))

    def test_states_come_as_spans_with_words(self):
        spans = self.one(metric="motion.activity", asset_id="tractor_1")["spans"]
        self.assertEqual([s["value"] for s in spans][:4],
                         ["idle", "travelling", "working", "charging"])
        self.assertEqual(spans[1]["farm_start"], 480.0 + 40)

    def test_unbounded_and_unknown_requests_are_refused(self):
        run = {"run_id": self.first.run_id}
        for query in ({}, {"metric": "fleet.secret"}, {"metric": "grid.draw_kw", "max_points": 1},
                      {"metric": "grid.draw_kw", "max_points": 10 ** 9},
                      {"metric": "grid.draw_kw", "start": "yesterday"},
                      {"metric": "grid.draw_kw", "start": 600, "end": 500},
                      {"metric": "grid.draw_kw", "clock": "sidereal"},
                      {"metric": "grid.draw_kw", "start": "nan"},
                      {"metric": "grid.draw_kw", "asset_id": "a;DROP TABLE runs"},
                      {"metric": "grid.draw_kw", "colour": "red"}):
            with self.subTest(query):
                self.get("series", 400, **run, **query)
        self.get("nothing", 404)
        self.get("../fleet/command", 404)

    def test_work_beyond_the_budget_is_cut_off(self):
        with mock.patch.object(queries, "MAX_STEPS", 1), \
                mock.patch.object(queries.History, "__init__",
                                  lambda self, path: setattr(self, "_now", __import__("time").time)
                                  or setattr(self, "db", queries.connect_reader(path, max_steps=1))
                                  ):
            self.get("export", 413, run_id=self.first.run_id, what="samples")

    def test_an_expired_run_still_has_its_extremes(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        history = History(Path(folder.name) / "h.sqlite3")
        self.addCleanup(history.close)
        farm = self._day(history, FakeFarm(), spike=33.0)
        run_pk = history.store.run(farm.run_id)["run_pk"]
        Collector(history.store, settings.Settings()).finalize(run_pk)
        history.store.drop_samples(run_pk)
        with queries.History(history.store.path) as reader:
            series, = reader.series(farm.run_id, metric="grid.draw_kw")["series"]
            self.assertIn("15-minute", series["resolution"])
            self.assertEqual(max(series["value"]), 33.0)
            states, = reader.series(farm.run_id, metric="motion.activity",
                                    asset_id="tractor_1")["series"]
            self.assertIn("working", [s["value"] for s in states["spans"]])
            self.assertEqual(reader.summary(farm.run_id)["tasks"]["completed"], 1)


class TestEventsAndAlerts(ApiCase):
    def test_events_page_in_order(self):
        first = self.get("events", run_id=self.first.run_id, kind="task", limit=2)
        rest = self.get("events", run_id=self.first.run_id, kind="task", limit=2,
                        cursor=first["next_cursor"])
        self.assertEqual([e["kind"] for e in first["events"] + rest["events"]],
                         ["task.assigned", "task.started", "task.completed"])
        self.assertIsNone(rest["next_cursor"])

    def test_alerts_carry_their_explanation(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        history = History(Path(folder.name) / "h.sqlite3")
        self.addCleanup(history.close)
        farm = FakeFarm()
        engine = rules.Engine(history.store, now=lambda: farm.ms / 1000)
        farm.plug_in("tractor_1", "charger_1", 0.0)
        for _ in range(12):
            engine.observe(history.take(farm.entities(), farm.ms))
            with history.store.transaction():
                engine.evaluate({"updated_ms": farm.ms, "broker": {"reachable": True}})
            farm.tick()
        with queries.History(history.store.path) as reader:
            alert, = reader.alerts(farm.run_id, asset_id="tractor_1")["alerts"]
            self.assertEqual(alert["rule_title"], "Charging without delivery")
            self.assertTrue(alert["causes"] and alert["checks"] and alert["meaning"])
            self.assertEqual(alert["evidence"]["observed"]["unit"], "kW")
            self.assertEqual(reader.alerts(farm.run_id, asset_id="tractor_2")["alerts"], [])
            self.assertEqual(reader.alerts(farm.run_id, state="resolved")["alerts"], [])
            counts = reader.summary(farm.run_id)["alerts"]
            self.assertEqual((counts["open"], counts["resolved"]), (1, 0))
            self.assertEqual(counts["open_by_severity"][alert["severity"]], 1)
            self.assertEqual(counts["by_severity"], counts["open_by_severity"])
            # The stored readings a verdict rests on can be asked for by name.
            self.assertTrue(alert["metrics"])
            found = reader.series(farm.run_id, metric=",".join(alert["metrics"]),
                                  asset_id="tractor_1,charger_1,grid")
            self.assertEqual(found["missing"], [])
            with self.assertRaises(queries.BadQuery):
                reader.alerts(farm.run_id, severity="terrible")

    def test_health_says_since_when_there_is_history(self):
        health = self.get("health")
        self.assertGreater(health["history_started_ms"], 1_700_000_000_000)
        self.assertTrue(health["collector"]["running"])
        self.assertEqual(health["counts"]["runs"], 3)
        self.assertIn("raw_days", health["collector"]["retention"])
        self.assertEqual(len(health["collector"]["rules"]["catalog"]), len(rules.RULES))


class TestOrigin(unittest.TestCase):
    """A day whose readings came over DDS, and that ended with work undone."""

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "h.sqlite3"
        self.history = History(self.path)
        self.addCleanup(self.history.close)
        self.farm = FakeFarm(period_s=1.0)
        self.wire = Wire(self.farm)
        self.engine = rules.Engine(self.history.store, now=lambda: self.farm.ms / 1000 + 0.05)

    def take(self, *entities):
        for entity in entities:
            self.engine.observe(self.history.take([entity], self.farm.ms + 30))

    def play(self, cycles, http=False):
        for _ in range(cycles):
            if http:
                self.engine.observe(self.history.take(self.farm.entities(), self.farm.ms + 40))
            else:
                self.take(*self.wire.cycle())
            with self.history.store.transaction():
                self.engine.evaluate({"updated_ms": self.farm.ms + 50,
                                      "broker": {"reachable": True}})
            self.farm.tick()

    def answer(self, name, **query):
        if name != "health":
            query = {"run_id": self.farm.run_id, **query}
        status, document = api.answer(api.PREFIX + name, query, self.path)
        self.assertEqual(status, 200, document)
        return document

    def test_every_answer_says_which_way_the_readings_came(self):
        self.play(3, http=True)
        self.play(20)
        self.take(self.wire.event("task.assigned", "T1", "tractor_1"))
        run = self.answer("summary")
        self.assertEqual(run["run"]["data_path"], "mixed")
        self.assertEqual({(p["origin"], p["family"]) for p in run["provenance"]
                          if p["family"] == "grid"}, {("http", "grid"), ("dds", "grid")})
        series, = self.answer("series", metric="grid.draw_kw")["series"]
        self.assertEqual(series["origins"], {"http": 3, "dds": 20})
        self.assertEqual(self.answer("events")["events"][0]["origin"], "dds")
        sources = self.answer("health")["dds_sources"]
        self.assertIn("/harvest/grid/observation", {row["topic"] for row in sources})

    def test_a_table_names_the_message_of_every_reading(self):
        self.play(5)
        answer = self.answer("export", what="samples", format="csv")
        with answer.body as body:
            rows = list(csv.DictReader(io.StringIO(body.read().decode())))
        grid = [r for r in rows if r["metric"] == "grid.draw_kw"]
        self.assertEqual([(r["origin"], r["dds_stream"], r["dds_seq"]) for r in grid],
                         [("dds", self.wire.stream, str(n)) for n in range(1, 6)])

    def test_unfinished_work_is_named_and_never_counted_as_done(self):
        self.play(3)
        self.take(self.wire.event("run.started", day="2026-06-01"))
        for task in ("T1", "T2"):
            self.take(self.wire.event("task.assigned", task, "tractor_1", to="assigned", name=task))
        self.take(self.wire.event("task.completed", "T1", "tractor_1", to="completed"))
        self.farm.drive("tractor_1", "T2", speed=0.0)
        self.farm.motion["tractor_1"].update(blocked=True,
                                             blocked_reason="trailer_no_room_to_couple")
        self.play(200)
        self.farm.state, self.farm.closed = "closed", {
            "ended_unix": self.farm.ms / 1000.0, "closed_reason": "work_unfinished",
            "outcome": "partial"}
        self.take(self.wire.event(
            "run.closed", reason="work_unfinished", outcome="partial", unfinished_total=1,
            unfinished=[{"task_id": "T2", "name": "T2", "state": "assigned",
                         "tractor": "tractor_1", "deadline_min": 600.0,
                         "without_progress_min": 200.0,
                         "blocked_reason": "trailer_no_room_to_couple"}]))
        run = self.answer("summary")
        self.assertEqual((run["run"]["state"], run["run"]["closed_reason"], run["run"]["outcome"]),
                         ("closed", "work_unfinished", "partial"))
        tasks = run["tasks"]
        self.assertEqual((tasks["completed"], tasks["unfinished"], tasks["in_progress"]), (1, 1, 0))
        self.assertEqual(tasks["unfinished_tasks"][0]["blocked_reason"], "trailer_no_room_to_couple")
        note = next(q for q in run["data_quality"] if q["code"] == "work_unfinished")
        self.assertIn("T2", note["text"])
        alert, = [a for a in self.answer("alerts")["alerts"] if a["rule"] == "tractor.stalled"]
        self.assertGreater(alert["seconds_to_detect"], 40)
        self.assertLess(alert["seconds_to_detect"], 60)
        self.assertEqual(alert["resolution"], None if alert["state"] == "open" else "run_ended")

    def test_a_run_that_goes_on_with_the_work_points_back(self):
        first = self.farm.run_id
        self.play(3)
        self.farm = FakeFarm(period_s=1.0, start_ms=self.farm.ms + 1000)
        self.wire = Wire(self.farm)
        self.take(self.wire.event("run.started", day="2026-06-02", continues=first))
        self.play(3)
        run = self.answer("summary")
        self.assertEqual(run["run"]["continues"], first)
        self.assertIn("continues", [q["code"] for q in run["data_quality"]])


class TestOnePlaceForEveryAlert(unittest.TestCase):
    """Farm decisions in Analytics, technical matters in Diagnostics: sorted by
    the server, for every view, before anything is counted or cut into pages."""

    #: The whole policy, written out: rule -> place.
    POLICY = {
        "analytics": {"charging.no_delivery", "charging.supply_limited", "grid.offgrid_import",
                      "grid.over_cap", "pv.below_expected", "tractor.stalled", "task.missed",
                      "battery.empty", "battery.inconsistent",
                      "stat.charger_power", "stat.travel_pace"},
        "communication": {"fiware.degraded", "history.dropped", "dds.interrupted", "dds.messages",
                          "ros.degraded", "events.lost"},
        "data_quality": {"telemetry.stale", "telemetry.delayed", "telemetry.frozen",
                         "assignment.conflict", "charger.occupancy", "battery.constant",
                         "power.balance", "stat.reading_delay"}}

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.history = History(Path(folder.name) / "h.sqlite3")
        self.addCleanup(self.history.close)
        self.day = MixedDay(self.history)

    def reader(self):
        reader = queries.History(self.history.store.path, now=lambda: self.day.farm.ms / 1000.0)
        self.addCleanup(reader.db.close)
        return reader

    def places(self, **query):
        """What each place shows: ``{place: {(rule, state), ...}}``."""
        reader, out = self.reader(), {}
        for place in rules.DESTINATIONS:
            found = reader.alerts(self.day.run_id, destination=place, **query)
            out[place] = [(a["rule"], a["state"]) for a in found["alerts"]]
            self.assertEqual({a["destination"] for a in found["alerts"]} - {place}, set())
        return out

    def add(self, count, **what):
        made_up_alerts(self.history, self.day.run_id, count, **what)

    def test_the_policy_covers_every_rule(self):
        self.assertEqual(set().union(*self.POLICY.values()), set(rules.BY_ID))
        for place, names in self.POLICY.items():
            self.assertEqual({r.id for r in rules.RULES
                              if rules.destination(r.id, r.category) == place}, names)
        _, catalogue = api.answer(api.PREFIX + "catalog", {}, None)
        self.assertEqual({r["id"]: r["destination"] for r in catalogue["rules"]},
                         {name: place for place, names in self.POLICY.items() for name in names})

    def test_a_stall_a_loss_and_a_frozen_signal_are_shown_once_each(self):
        self.day.faults()
        self.assertEqual(self.places(), {place: [(rule, "open")] for rule, place in PLACES.items()})
        counts = self.reader().summary(self.day.run_id)["alerts"]
        self.assertEqual({p: (c["open"], c["resolved"]) for p, c in counts["by_destination"].items()},
                         dict.fromkeys(rules.DESTINATIONS, (1, 0)))
        self.assertEqual((counts["open"], counts["by_rule"]), (3, dict.fromkeys(PLACES, 1)))

    def test_after_recovery_they_are_resolved_where_they_were(self):
        self.day.faults().recover()
        self.assertEqual(self.places(),
                         {place: [(rule, "resolved")] for rule, place in PLACES.items()})
        self.assertEqual(self.places(state="open"), dict.fromkeys(rules.DESTINATIONS, []))
        self.day.close()                                        # and in a run that is over
        self.assertEqual(self.places(),
                         {place: [(rule, "resolved")] for rule, place in PLACES.items()})

    def test_a_loss_that_goes_on_into_the_next_run_is_shown_in_both(self):
        self.day.play(20).play(4, lost=True).play(2)
        first, self.day = self.day, MixedDay(self.history, start_ms=self.day.farm.ms + 5000)
        self.day.engine = first.engine                          # one service for both days
        self.day.play(20).play(3, lost=True).play(2)
        self.assertEqual(len(first.alerts()), 1, "seconds apart: one alert")
        for run in (first, self.day):
            found = self.reader().alerts(run.run_id, destination="communication")
            self.assertEqual([a["rule"] for a in found["alerts"]], ["dds.messages"])
            self.assertEqual(found["counts"]["open"], 1)
        # What happens on the farm stays with its own day.
        made_up_alerts(self.history, first.run_id, first_ms=self.day.farm.ms - 1000)
        self.assertEqual(self.reader().alerts(self.day.run_id, destination="analytics")["alerts"], [])

    def test_a_rule_this_version_does_not_know_is_shown_too(self):
        self.day.play(3)
        self.add(1, rule="future.stall", category="operational")
        self.add(1, rule="future.link", category="service")
        self.add(1, rule="future.oddity", category="something new", severity="odd")
        self.assertEqual({p: [r for r, _ in v] for p, v in self.places().items()}, {
            "analytics": ["future.stall"], "communication": ["future.link"],
            "data_quality": ["future.oddity"]})
        everything = self.reader().alerts(self.day.run_id)
        self.assertEqual(len(everything["alerts"]), 3)
        self.assertEqual(everything["counts"]["by_severity"]["odd"], 1)

    def test_more_alerts_than_one_page_holds(self):
        """Counted over the run, filtered before the page is cut, each one once."""
        self.day.play(3)
        self.add(230)                                           # Analytics
        self.add(40, severity="critical", related=("charger_1", "tractor_2"))
        self.add(3, state="open", prefix="old")                 # as old as the oldest
        self.add(260, rule="telemetry.stale", category="quality")
        reader = self.reader()
        seen, cursor, pages = [], None, 0
        while pages == 0 or cursor:
            page = reader.alerts(self.day.run_id, destination="analytics", order="open_first",
                                 limit="200", cursor=cursor)
            seen += [(a["state"], a["alert_id"]) for a in page["alerts"]]
            cursor, pages = page["next_cursor"], pages + 1
            self.assertEqual((page["counts"]["open"], page["counts"]["resolved"]), (3, 270))
        self.assertEqual((pages, len(seen), len(set(seen))), (2, 273, 273))
        self.assertEqual([state for state, _ in seen[:4]], ["open", "open", "open", "resolved"])
        # Every critical one, although newer warnings alone would fill the page.
        critical = reader.alerts(self.day.run_id, destination="analytics", severity="critical",
                                 limit="200")
        self.assertEqual((len(critical["alerts"]), critical["next_cursor"]), (40, None))
        self.assertEqual(critical["counts"]["by_severity"], {"critical": 40, "warning": 233,
                                                             "info": 0})
        both = reader.alerts(self.day.run_id, destination="communication,data_quality", limit="1")
        self.assertEqual(both["counts"]["by_destination"]["data_quality"]["resolved"], 260)
        summary = reader.summary(self.day.run_id)["alerts"]
        self.assertEqual((summary["open"], summary["resolved"]), (3, 530))
        # Without the order, newest first as ever.
        plain = reader.alerts(self.day.run_id, limit="5")
        times = [a["first_ms"] for a in plain["alerts"]]
        self.assertEqual(times, sorted(times, reverse=True))

    def test_one_tractor_s_view_has_its_own_alerts_and_nobody_s(self):
        self.day.play(3)
        self.add(1, rule="tractor.stalled", related=("tractor_1",))
        self.add(1, rule="charging.no_delivery", related=("charger_1", "tractor_2"))
        self.add(1, rule="grid.over_cap", related=("grid",))
        shown = self.reader().alerts(self.day.run_id, tractor="tractor_1")
        self.assertEqual({a["rule"] for a in shown["alerts"]}, {"tractor.stalled", "grid.over_cap"})
        self.assertEqual(shown["counts"]["resolved"], 2)

    def test_one_alert_by_its_id_wherever_it_is_shown(self):
        self.day.faults()
        reader = self.reader()
        stale, = reader.alerts(self.day.run_id, destination="data_quality")["alerts"]
        again, = reader.alerts(self.day.run_id, alert_id=stale["alert_id"])["alerts"]
        self.assertEqual((again["rule"], again["destination"]), ("telemetry.frozen", "data_quality"))

    def test_what_makes_the_data_doubtful_is_said(self):
        self.day.play(20)
        clean = self.reader().summary(self.day.run_id)["reliability"]
        self.assertEqual(clean["reasons"], ["The history service does not report, so nothing new "
                                            "is being recorded."])    # no collector in this test
        self.day.faults().close()
        doubt = self.reader().summary(self.day.run_id)["reliability"]
        self.assertFalse(doubt["complete"])
        self.assertEqual(doubt["reasons"], ["ROS 2 messages were lost or refused.",
                                            "Readings arrive but do not advance."])
        losses = self.reader().summary(self.day.run_id)["losses"]
        grid = next(r for r in losses["newest"] if r["asset_id"] == "grid")
        self.assertRegex(grid["detail"], r"4 messages never arrived \(number \d+ to \d+\)")

    def test_a_complete_day_raises_no_doubt(self):
        self.day.play(30).close()
        self.assertEqual(self.reader().summary(self.day.run_id)["reliability"],
                         {"complete": True, "reasons": []})

    def test_an_export_still_holds_every_alert_of_the_run(self):
        self.day.faults().close()
        _, _, chunks = self.reader().export(self.day.run_id, what="alerts", fmt="json")
        rows = json.loads("".join(chunks))["rows"]
        place = queries.ALERT_COLUMNS.index("rule")
        self.assertEqual({row[place] for row in rows}, set(PLACES))

    def test_nonsense_is_refused(self):
        self.day.play(2)
        reader = self.reader()
        for query in ({"destination": "somewhere"}, {"order": "random"}, {"alert_id": "a b"},
                      {"tractor": "x y"}, {"order": "open_first", "cursor": "7:1:abc"},
                      {"cursor": "1:7:abc"}, {"severity": "critical,odd"}):
            with self.subTest(query), self.assertRaises(queries.BadQuery):
                reader.alerts(self.day.run_id, **query)


class TestExport(ApiCase):
    def test_csv_round_trip(self):
        answer, text = self.download(run_id=self.first.run_id, what="samples", format="csv")
        self.assertEqual(answer.media_type, "text/csv; charset=utf-8")
        rows = list(csv.DictReader(io.StringIO(text)))
        self.assertEqual(tuple(rows[0]), queries.SAMPLE_COLUMNS)
        back = [(r["observed_utc"], float(r["farm_min"]), float(r["value"])) for r in rows
                if r["metric"] == "grid.draw_kw"]
        stored = [(queries.iso(ms), farm, value) for ms, farm, value, _ in
                  self.history.rows("grid.draw_kw", "grid", self.first.run_id)]
        self.assertEqual(back, stored)                  # nothing lost, nothing rounded
        total = self.history.store.db.execute(
            "SELECT COUNT(*) FROM samples JOIN series USING (series_id) JOIN runs USING (run_pk) "
            "WHERE run_id = ?", (self.first.run_id,)).fetchone()[0]
        self.assertEqual(len(rows), total)

    def test_json_holds_the_same_rows(self):
        query = {"run_id": self.first.run_id, "metric": "grid.draw_kw,motion.activity"}
        document = json.loads(self.download(**query, format="json")[1])
        _, text = self.download(**query, format="csv")
        rows = list(csv.reader(io.StringIO(text)))
        self.assertEqual(document["columns"], rows[0])
        self.assertEqual(len(document["rows"]), len(rows) - 1)
        self.assertEqual(document["run"]["run_id"], self.first.run_id)
        self.assertEqual(document["rows"][0][document["columns"].index("unit")], "kW")

    def test_text_cannot_become_a_formula(self):
        _, text = self.download(run_id=self.first.run_id, what="events", format="csv")
        for row in csv.reader(io.StringIO(text)):
            for value in row:
                self.assertNotRegex(value, r"^[=+@\t\r]")
        for nasty in ("=1+1", "+1", "-1", "@SUM(A1)", "\t=1", "\r=1", "'quoted", "plain"):
            with self.subTest(nasty):
                self.assertNotRegex(queries.cell(nasty), r"^[=+\-@\t\r]")
                self.assertEqual(queries.uncell(queries.cell(nasty)), nasty)
        self.assertEqual(queries.cell(-4.5), "-4.5")            # a number is no formula
        self.assertEqual((queries.cell(None), queries.cell(True)), ("", "true"))

    def test_every_kind_in_both_formats(self):
        for what in ("samples", "events", "alerts", "summary"):
            for kind in ("csv", "json"):
                with self.subTest(what=what, format=kind):
                    answer, text = self.download(run_id=self.first.run_id, what=what, format=kind)
                    self.assertTrue(answer.filename.endswith("." + kind))
                    if kind == "json":
                        self.assertEqual(json.loads(text)["run"]["run_id"], self.first.run_id)
                    else:
                        widths = {len(r) for r in csv.reader(io.StringIO(text))}
                        self.assertEqual(len(widths), 1)

    def test_too_much_is_refused_before_a_byte_is_sent(self):
        with mock.patch.object(queries, "MAX_EXPORT_ROWS", 100):
            document = self.get("export", 400, run_id=self.first.run_id)
        self.assertIn("name metrics or assets", document["error"])


class TestWithoutHistory(unittest.TestCase):
    def test_every_absence_has_its_own_words(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "history.sqlite3"
            for prepare, reason in (
                    (lambda: None, "no_history"),
                    (lambda: path.write_bytes(b"\0" * 10 + b"noise" * 500), "unreadable"),
                    (lambda: (path.unlink(), History(path).close(), sqlite3.connect(path).executescript(
                        "INSERT INTO schema_migrations VALUES (99, 'x', 0)").connection.close()),
                     "newer_schema")):
                prepare()
                with self.subTest(reason):
                    status, document = api.answer("/api/analytics/health", {}, path)
                    self.assertEqual((status, document["reason"]), (503, reason))
                    self.assertFalse(document["available"])
        with mock.patch.dict(os.environ, {"HARVEST_HISTORY_DB": ""}):
            status, document = api.answer("/api/analytics/runs", {})
            self.assertEqual((status, document["reason"]), (503, "not_configured"))

    def test_the_catalogue_needs_no_history(self):
        status, document = api.answer("/api/analytics/catalog", {})
        self.assertEqual(status, 200)
        self.assertTrue(document["metrics"] and document["rules"])


class TestOverHttp(ApiCase):
    """The same through server.py."""

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.enterClassContext(mock.patch.dict(os.environ, {"HARVEST_HISTORY_DB": str(cls.path)}))
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), server.Handler)
        cls.base = f"http://127.0.0.1:{cls.server.server_address[1]}"
        threading.Thread(target=cls.server.serve_forever, args=(0.02,), daemon=True).start()
        cls.addClassCleanup(cls.server.server_close)
        cls.addClassCleanup(cls.server.shutdown)

    def fetch(self, path, method="GET", **headers):
        request = urllib.request.Request(self.base + path, method=method, headers=headers,
                                         data=b"{}" if method == "POST" else None)
        try:
            with urllib.request.urlopen(request, timeout=10) as answer:
                return answer.status, answer.headers, answer.read()
        except urllib.error.HTTPError as exc:
            with exc:
                return exc.code, exc.headers, exc.read()

    def test_answers_are_private_to_this_page(self):
        status, headers, body = self.fetch("/api/analytics/summary")
        self.assertEqual((status, json.loads(body)["available"]), (200, True))
        self.assertEqual(headers["Cache-Control"], "no-store")
        self.assertIsNone(headers["Access-Control-Allow-Origin"])

    def test_a_download_is_named_and_not_sniffed(self):
        status, headers, body = self.fetch(
            f"/api/analytics/export?run_id={self.first.run_id}&metric=grid.draw_kw")
        self.assertEqual(status, 200)
        self.assertIn(f"harvest_run_{self.first.run_id[:8]}_samples.csv",
                      headers["Content-Disposition"])
        self.assertEqual(headers["X-Content-Type-Options"], "nosniff")
        self.assertIsNone(headers["Access-Control-Allow-Origin"])
        self.assertEqual(int(headers["Content-Length"]), len(body))

    def test_reading_changes_nothing_and_writing_is_not_offered(self):
        def digest():
            with sqlite3.connect(f"file:{self.path}?mode=ro", uri=True) as db:
                return hashlib.sha256("\n".join(db.iterdump()).encode()).hexdigest()
        before = digest()
        for name in ("runs", "summary", "health", "catalog", "alerts", "events",
                     "series?metric=grid.draw_kw", "export",
                     f"compare?run_id={self.first.run_id}&with={self.second.run_id}"):
            self.assertEqual(self.fetch("/api/analytics/" + name)[0], 200, name)
        self.assertEqual(self.fetch("/api/analytics/runs", "POST")[0], 404)
        self.assertEqual(digest(), before)

    def test_a_missing_file_is_a_plain_answer_not_an_error_page(self):
        with mock.patch.dict(os.environ, {"HARVEST_HISTORY_DB": "/nonexistent/h.sqlite3"}):
            status, _, body = self.fetch("/api/analytics/runs?limit=7")
        self.assertEqual((status, json.loads(body)["reason"]), (503, "no_history"))


if __name__ == "__main__":
    unittest.main()
