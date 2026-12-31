"""The history database and what goes into it (no broker, no network)."""
import json
import sqlite3
import tempfile
import time
import unittest
from pathlib import Path

from harvest_integrations.analytics import catalog, store as store_module
from harvest_integrations.analytics.store import (FINAL, LATE, RECONCILED, HistoryStore,
                                                  NewerSchema, NotHistory, connect_reader)
from tests.support.history import START_MS, FakeFarm, History


class HistoryCase(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "history.sqlite3"
        self.history = History(self.path)
        self.addCleanup(self.history.close)
        self.farm = FakeFarm()


class TestSchema(HistoryCase):
    def test_new_database_is_at_the_latest_version_and_wal(self):
        db = self.history.store.db
        self.assertEqual(store_module.schema_version(db), store_module.SCHEMA_VERSION)
        self.assertEqual(db.execute("PRAGMA journal_mode").fetchone()[0], "wal")

    def test_every_version_migrates_to_the_latest_and_keeps_its_data(self):
        for version in range(1, store_module.SCHEMA_VERSION):
            with self.subTest(version=version):
                path = self.path.with_name(f"v{version}.sqlite3")
                old = store_module.connect_writer(path)
                store_module.migrate(old, target=version)
                old.execute("INSERT INTO meta (key, value) VALUES ('history_started_ms', '5')")
                old.close()
                opened = HistoryStore(path)
                self.addCleanup(opened.close)
                self.assertEqual(opened.migrated[-1], store_module.SCHEMA_VERSION)
                self.assertEqual(opened.meta("history_started_ms"), 5)

    def test_readings_and_alerts_of_version_2_are_all_there_in_version_3(self):
        """Version 3 rebuilds the table of readings to give each its message."""
        path = self.path.with_name("v2.sqlite3")
        old = store_module.connect_writer(path)
        store_module.migrate(old, target=2)
        old.execute("INSERT INTO runs (run_pk, run_id, state, first_seen_ms, last_seen_ms) "
                    "VALUES (1, 'run-00000001', 'closed', 1, 2)")
        old.execute("INSERT INTO series (series_id, run_pk, metric, asset_id) "
                    "VALUES (1, 1, 'grid.draw_kw', 'grid')")
        rows = [(1, START_MS + i * 2000, 480.0 + i, i / 3.0, i % 4, 5) for i in range(5000)]
        old.executemany("INSERT INTO samples (series_id, ms, farm, value, quality, delay_ms) "
                        "VALUES (?, ?, ?, ?, ?, ?)", rows)
        old.execute("INSERT INTO events (event_id, stream_id, seq, run_id, kind, ms, data, received_ms)"
                    " VALUES ('s-1', 's', 1, 'run-00000001', 'run.started', 1, '{}', 1)")
        alert = {name: 0 for _, name, kind, required, default, _ in old.execute(
            "PRAGMA table_info(alerts)") if required and default is None}
        alert.update(alert_id="a-1", state="open", first_ms=7)
        old.execute(f"INSERT INTO alerts ({', '.join(alert)}) VALUES "
                    f"({', '.join('?' * len(alert))})", tuple(alert.values()))
        old.close()
        opened = HistoryStore(path)
        self.addCleanup(opened.close)
        self.assertEqual([tuple(r) for r in opened.db.execute(
            "SELECT series_id, ms, farm, value, quality, delay_ms FROM samples ORDER BY ms")], rows)
        self.assertEqual({tuple(r) for r in opened.db.execute("SELECT source, seq FROM samples")},
                         {(0, 0)}, "they came from the mirror")
        self.assertEqual(tuple(opened.db.execute("SELECT origin FROM events").fetchone()), ("http",))
        self.assertEqual(tuple(opened.db.execute(
            "SELECT alert_id, first_ms, detected_ms FROM alerts").fetchone()), ("a-1", 7, None),
            "when it was noticed was not recorded then, and is not invented now")

    def test_a_reader_waits_for_the_collector_to_bring_an_old_database_up_to_date(self):
        path = self.path.with_name("v2.sqlite3")
        old = store_module.connect_writer(path)
        store_module.migrate(old, target=2)
        old.close()
        with self.assertRaises(store_module.OlderSchema):
            connect_reader(path)
        HistoryStore(path).close()
        connect_reader(path).close()

    def test_a_newer_database_is_left_alone(self):
        self.history.store.db.execute("INSERT INTO schema_migrations VALUES (99, 'later', 0)")
        with self.assertRaises(NewerSchema):
            HistoryStore(self.path)
        with self.assertRaises(NewerSchema):
            connect_reader(self.path)

    def test_a_reader_cannot_write_and_wants_a_history(self):
        reader = connect_reader(self.path)
        self.addCleanup(reader.close)
        with self.assertRaises(sqlite3.OperationalError):
            reader.execute("DELETE FROM runs")
        other = self.path.with_name("other.sqlite3")
        with sqlite3.connect(other) as db:
            db.execute("CREATE TABLE something (x)")
        with self.assertRaises(NotHistory):
            connect_reader(other)
        with self.assertRaises(FileNotFoundError):
            connect_reader(self.path.with_name("absent.sqlite3"))
        noise = self.path.with_name("noise.sqlite3")
        noise.write_bytes(b"not a database, whatever its name says" * 100)
        with self.assertRaises(sqlite3.DatabaseError):
            connect_reader(noise)


class TestIngestion(HistoryCase):
    def test_one_cycle_is_stored_with_its_own_times_and_units(self):
        result = self.history.take(self.farm.entities(), START_MS + 40)
        self.assertFalse(result.rejected, result.rejected)
        self.assertEqual(self.history.rows("tractor.soc_pct", "tractor_1"),
                         [(START_MS, 480.0, 50.0, 0)])
        self.assertEqual(self.history.rows("grid.draw_kw", "grid"), [(START_MS, 480.0, 4.0, 0)])
        run = self.history.store.run(self.farm.run_id)
        self.assertEqual((run["profile"], run["engine"], run["source_kind"], run["farm_day"]),
                         ("pilot6_grid", "lightweight", "simulation", "2026-06-01"))

    def test_the_same_notification_twice_changes_nothing(self):
        cycle = self.farm.entities()
        first = self.history.take(cycle, START_MS + 40)
        again = self.history.take(cycle, START_MS + 90)
        self.assertGreater(first.stored, 20)
        self.assertEqual((again.stored, again.observations), (0, []))
        self.assertEqual(again.duplicates, first.stored)

    def test_a_constant_value_is_observed_again_a_repeated_time_is_not(self):
        self.history.play(self.farm, 3)
        self.assertEqual([v for _, _, v, _ in self.history.rows("tractor.soc_pct", "tractor_1")],
                         [50.0, 50.0, 50.0])
        # The device falls silent: the mirror goes on repeating its last value
        # under its old time, and that is no evidence of anything.
        self.farm.silent["tractor_1"] = self.farm.ms - 2000
        self.history.play(self.farm, 3)
        self.assertEqual(len(self.history.rows("tractor.soc_pct", "tractor_1")), 3)
        self.assertEqual(len(self.history.rows("tractor.soc_pct", "tractor_2")), 6)

    def test_late_and_reconciled_samples_are_kept_in_order_and_marked(self):
        cycles = []
        for _ in range(3):
            cycles.append((self.farm.entities(), self.farm.ms))
            self.farm.tick()
        for index in (0, 2):
            self.history.take(cycles[index][0], cycles[index][1] + 10)
        late = self.history.take(cycles[1][0], cycles[2][1] + 500, reconciled=True)
        self.assertGreater(late.late, 0)
        self.assertEqual(late.observations, [])                 # no rule fires on the past
        rows = self.history.rows("grid.draw_kw", "grid")
        self.assertEqual([r[0] for r in rows], [START_MS, START_MS + 2000, START_MS + 4000])
        self.assertEqual([r[3] for r in rows], [0, LATE | RECONCILED, 0])

    def test_a_running_day_is_as_far_as_its_newest_reading(self):
        """The run document comes every ten seconds, the readings every second."""
        self.history.play(self.farm, 1)
        for _ in range(3):
            readings = [e for e in self.farm.entities() if e["type"] != "FarmRun"]
            self.history.take(readings, self.farm.ms + 50)
            self.farm.tick()
        run = self.history.store.run(self.farm.run_id)
        self.assertEqual((run["farm_end"], run["last_ms"]), (486.0, START_MS + 6000))
        # A finished day ends where HARVEST says, whatever still comes in.
        self.history.take([self.farm.close()], self.farm.ms)
        ended = self.history.store.run(self.farm.run_id)["farm_end"]
        self.farm.tick()
        self.history.take([e for e in self.farm.entities() if e["type"] != "FarmRun"], self.farm.ms)
        self.assertEqual(self.history.store.run(self.farm.run_id)["farm_end"], ended)

    def test_equal_tractors_and_dates_never_mix_runs(self):
        other = FakeFarm(start_ms=START_MS + 600_000)
        self.history.play(self.farm, 2)
        self.history.take([self.farm.close()], self.farm.ms)
        other.tractors["tractor_1"]["soc"] = 77.0
        self.history.play(other, 2)
        first = self.history.rows("tractor.soc_pct", "tractor_1", self.farm.run_id)
        second = self.history.rows("tractor.soc_pct", "tractor_1", other.run_id)
        self.assertEqual([r[2] for r in first], [50.0, 50.0])
        self.assertEqual([r[2] for r in second], [77.0, 77.0])
        days = {r["farm_day"] for r in self.history.store.db.execute("SELECT farm_day FROM runs")}
        self.assertEqual(days, {"2026-06-01"})

    def test_outside_a_farm_day_nothing_is_history(self):
        self.farm.state = "held"
        result = self.history.take(self.farm.entities(), self.farm.ms)
        self.assertEqual(result.stored, 0)
        self.assertGreater(result.outside_run, 0)
        self.assertEqual(self.history.store.run(self.farm.run_id)["state"], "held")

    def test_what_is_not_a_measurement_is_refused_by_name(self):
        cycle = {e["type"]: e for e in self.farm.entities()}
        meter = cycle["FarmEnergySystem"]
        for change, reason in ((lambda p: p.pop("observedAt"), "no_observation_time"),
                               (lambda p: p.update(unitCode="MAW"), "unit"),
                               (lambda p: p.update(value="4.0"), "value"),
                               (lambda p: p.update(value=True), "value"),
                               (lambda p: p.update(observedAt="2036-01-01T00:00:00Z"), "future")):
            entity = json.loads(json.dumps(meter))
            change(entity["gridDrawKw"])
            with self.subTest(reason=reason):
                result = self.history.take([cycle["FarmRun"], entity], self.farm.ms)
                self.assertEqual(result.rejected[reason], 1)
        for entity, reason in (({"id": "urn:ngsi-ld:FarmCommand:queue", "type": "FarmCommand"},
                                "entity_type"),
                               ({**meter, "id": "urn:ngsi-ld:ElectricTractor:x"}, "entity_id"),
                               ({**meter, "id": "urn:ngsi-ld:FarmEnergySystem:a b"}, "entity_id"),
                               ("text", "not_an_entity")):
            with self.subTest(reason=reason):
                self.assertEqual(self.history.take([entity]).rejected[reason], 1)

    def test_commands_and_acknowledgements_are_not_in_the_vocabulary(self):
        for name in ("FarmCommand", "FarmCommandAck", "Command"):
            self.assertNotIn(name, catalog.ENTITY_TYPES)
        for metric in catalog.METRICS:
            self.assertNotRegex(metric.attribute.lower(), r"command|ack\b|acknowledg|pendingcommand")

    def test_expanded_names_are_understood(self):
        prefix = "https://uri.etsi.org/ngsi-ld/default-context/"
        entities = [{k if k in ("id", "type") else prefix + k: v for k, v in e.items()}
                    | {"type": prefix + e["type"]} for e in self.farm.entities()]
        self.assertGreater(self.history.take(entities, self.farm.ms).stored, 20)


class TestEvents(HistoryCase):
    def test_a_task_that_starts_and_ends_between_two_cycles_counts_once(self):
        self.history.play(self.farm, 1)
        events = [self.farm.event("task.assigned", "T1", "tractor_1"),
                  self.farm.event("task.started", "T1", "tractor_1"),
                  self.farm.event("task.completed", "T1", "tractor_1")]
        self.farm.tick(0.4)
        first = self.history.take(events, self.farm.ms)
        again = self.history.take([*reversed(events), events[2]], self.farm.ms + 900)
        self.assertEqual((first.events, again.events), (3, 0))
        kinds = [r["kind"] for r in self.history.store.db.execute(
            "SELECT kind FROM events ORDER BY seq")]
        self.assertEqual(kinds, ["task.assigned", "task.started", "task.completed"])

    def test_an_event_that_is_not_what_its_id_says_is_refused(self):
        event = self.farm.event("task.completed", "T1", "tractor_1")
        event["seq"]["value"] = 7
        self.assertEqual(self.history.take([event]).rejected["event"], 1)
        command = self.farm.event("fleet.command", "tractor_1", None, type="request_charge")
        self.assertEqual(self.history.take([command]).rejected["event"], 1)

    def test_the_closing_record_brings_the_final_sample(self):
        self.history.play(self.farm, 2)
        last = self.farm.ms + 700
        self.farm.ms = last + 300
        final = {"ts": last / 1000.0, "farm_min": self.farm.farm,
                 "grid": {"draw_kw": 4.5, "import_kwh": 9.0},
                 "tractors": {"tractor_1": {"soc_pct": 48.5, "energy_kwh": 19.4}}}
        closing = self.farm.event("run.closed", None, None, reason="session_stopped",
                                  outcome="partial", final=final)
        self.history.take([closing], self.farm.ms)
        self.assertEqual(self.history.rows("tractor.soc_pct", "tractor_1")[-1],
                         (last, self.farm.farm, 48.5, FINAL))
        run = self.history.store.run(self.farm.run_id)
        self.assertEqual((run["state"], run["closed_reason"], run["ended_ms"], run["last_ms"]),
                         ("closed", "session_stopped", self.farm.ms, last))

    def test_a_run_nobody_closed_ends_where_it_was_last_seen(self):
        self.history.play(self.farm, 3)
        seen = self.history.store.run(self.farm.run_id)["last_ms"]
        self.farm.ms += 3_600_000
        self.history.take([self.farm.event("run.closed", None, None, reason="interrupted",
                                           outcome="partial", end_unknown=True)], self.farm.ms)
        self.assertEqual(self.history.store.run(self.farm.run_id)["ended_ms"], seen)

    def test_a_pause_is_a_gap_with_a_reason(self):
        self.history.play(self.farm, 2)
        held = self.farm.ms
        self.history.take([self.farm.event("run.held")], self.farm.ms)
        self.farm.ms += 30_000
        self.history.take([self.farm.event("run.resumed")], self.farm.ms)
        gap = dict(self.history.store.db.execute("SELECT * FROM gaps").fetchone())
        self.assertEqual((gap["reason"], gap["start_ms"], gap["end_ms"], gap["run_id"]),
                         ("held", held, held + 30_000, self.farm.run_id))


class TestRetention(HistoryCase):
    def _closed_run(self, start_ms, cycles=20):
        from harvest_integrations.analytics import settings
        from harvest_integrations.analytics.collector import Collector
        farm = FakeFarm(start_ms=start_ms)
        for _ in range(cycles):
            farm.draw_kw = 9.0 if _ == 7 else 4.0
            self.history.take(farm.entities(), farm.ms + 20)
            farm.tick()
        self.history.take([farm.close()], farm.ms)
        collector = Collector(self.history.store, settings.Settings())
        run_pk = self.history.store.run(farm.run_id)["run_pk"]
        self.assertTrue(collector.finalize(run_pk))
        return farm, collector

    def test_old_runs_give_up_samples_and_keep_summary_and_peaks(self):
        now = int(time.time() * 1000)
        old, collector = self._closed_run(now - 20 * 86_400_000)
        new, _ = self._closed_run(now - 3_600_000)
        states = len(self.history.rows("motion.activity", "tractor_1", old.run_id))
        self.history.store.expire(raw_days=14, rollup_days=365, max_bytes=0,
                                  compact=collector.finalize)
        self.assertEqual(self.history.rows("grid.draw_kw", "grid", old.run_id), [])
        self.assertEqual(len(self.history.rows("grid.draw_kw", "grid", new.run_id)), 20)
        self.assertLessEqual(len(self.history.rows("motion.activity", "tractor_1", old.run_id)),
                             min(2, states))
        run = self.history.store.run(old.run_id)
        self.assertIsNotNone(run["raw_expired_ms"])
        peak = self.history.store.db.execute(
            "SELECT MAX(vmax) FROM rollups JOIN series USING (series_id) WHERE run_pk = ? "
            "AND metric = 'grid.draw_kw'", (run["run_pk"],)).fetchone()[0]
        self.assertEqual(peak, 9.0)

    def test_very_old_runs_go_entirely(self):
        old, collector = self._closed_run(int(time.time() * 1000) - 400 * 86_400_000)
        self.history.store.expire(raw_days=14, rollup_days=365, max_bytes=0,
                                  compact=collector.finalize)
        self.assertIsNone(self.history.store.run(old.run_id))
        for table in ("samples", "series", "rollups", "summaries", "events"):
            count = self.history.store.db.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
            self.assertEqual(count, 0, table)

    def test_a_size_limit_takes_the_oldest_samples_first(self):
        now = int(time.time() * 1000)
        old, collector = self._closed_run(now - 7_200_000, cycles=250)
        new, _ = self._closed_run(now - 3_600_000, cycles=250)
        used = self.history.store.live_bytes()
        self.history.store.expire(raw_days=14, rollup_days=365, max_bytes=int(used * 0.8),
                                  compact=collector.finalize)
        self.assertIsNotNone(self.history.store.run(old.run_id)["raw_expired_ms"])
        self.assertIsNone(self.history.store.run(new.run_id)["raw_expired_ms"])


if __name__ == "__main__":
    unittest.main()
