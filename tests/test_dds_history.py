"""From the messages in the broker to the history: identity, losses, origin.

The farm and its faults are invented (tests/support); the producer, the
ingestor, the database and the queries are the real ones.
"""
import json
import tempfile
import unittest
from pathlib import Path

from harvest_integrations.analytics import queries, rules, summary
from harvest_integrations.analytics.store import DDS, HTTP
from harvest_integrations.fiware.entities import integration_entity, iso_from_epoch
from tests.support.dds import Wire, as_notified
from tests.support.history import FakeFarm, History

GRID = "/harvest/grid/observation"


class DdsCase(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        self.history = History(self.folder / "h.sqlite3")
        self.addCleanup(self.history.close)
        self.farm = FakeFarm(period_s=1.0)
        self.wire = Wire(self.farm)

    @property
    def db(self):
        return self.history.store.db

    @property
    def intake(self):
        return self.history.ingestor.dds

    def take(self, *entities, reconciled=False, at_ms=None):
        """One notification for each: that is how the broker sends them."""
        out = None
        for entity in entities:
            out = self.history.take([entity], self.farm.ms + 30 if at_ms is None else at_ms,
                                    reconciled)
        return out

    def play(self, cycles, http=False, dds=True):
        for _ in range(cycles):
            if http:
                self.history.take(self.farm.entities(), self.farm.ms + 40)
            if dds:
                self.take(*self.wire.cycle())
            self.farm.tick()

    def grid(self):
        """The next message about the grid alone, and time goes on."""
        found = [e for e in self.wire.cycle() if e["type"] == "RosGridTelemetry"]
        self.farm.tick()
        return found[0]

    def draws(self, run_id=None):
        return self.history.rows("grid.draw_kw", "grid", run_id)

    def gaps(self, reason=None):
        return [dict(r) for r in self.db.execute(
            "SELECT * FROM gaps WHERE ? IS NULL OR reason = ? ORDER BY gap_id", (reason, reason))]

    def source(self, topic=GRID, stream=None):
        return dict(self.db.execute("SELECT * FROM sources WHERE topic = ? AND stream = ?",
                                    (topic, stream or self.wire.stream)).fetchone())

    def due(self, ms):
        with self.history.store.transaction():
            result = self.history.ingestor.due(ms)
            self.history.ingestor.flush()
        return result


class TestIdentity(DdsCase):
    """(topic, publisher, number) -- never the time."""

    def test_every_message_once_however_often_it_is_delivered(self):
        messages = [self.grid() for _ in range(5)]
        self.take(*messages)
        result = self.take(*messages)                   # the broker was restarted
        self.assertEqual((result.stored, result.duplicates), (0, 1))
        self.assertEqual(len(self.draws()), 5)
        self.assertEqual({k: self.source()[k] for k in ("first_seq", "last_seq", "received",
                                                        "duplicates", "missing")},
                         {"first_seq": 1, "last_seq": 5, "received": 5, "duplicates": 5,
                          "missing": 0})

    def test_two_readings_of_the_same_moment_are_two_readings(self):
        for number, kw in ((1, 4.0), (2, 9.5)):
            text = json.dumps({"schema": "harvest-observation/1", "stream": "stream-0001",
                               "seq": number, "sent_at": self.farm.ms / 1000.0,
                               "run_id": self.farm.run_id, "farm_min": 480.0, "readings": [
                                   {"asset": "grid", "observed_at": self.farm.ms / 1000.0,
                                    "metrics": {"grid.draw_kw": kw}}]})
            self.take(as_notified(GRID, text, self.farm.ms))
        self.assertEqual([(ms, value) for ms, _, value, _ in self.draws()],
                         [(self.farm.ms, 4.0), (self.farm.ms, 9.5)])

    def test_the_clock_of_the_publisher_may_go_back(self):
        first = self.grid()
        self.farm.ms -= 60_000                          # an NTP correction
        second = self.grid()
        self.take(first, second)
        self.assertEqual(len(self.draws()), 2)
        self.assertEqual(self.gaps(), [])

    def test_a_message_read_back_from_the_broker_is_the_same_message(self):
        self.take(self.grid())
        number = next(i for i, sent in enumerate(self.wire.log) if sent[0] == GRID)
        result = self.take(self.wire.again(number, queried=True), reconciled=True)
        self.assertEqual((result.stored, len(self.draws())), (0, 1))

    def test_it_survives_a_restart_of_the_collector(self):
        messages = [self.grid() for _ in range(3)]
        self.take(*messages)
        self.history.close()
        self.history = History(self.folder / "h.sqlite3")
        self.addCleanup(self.history.close)
        self.assertEqual(self.take(messages[1]).duplicates, 1)
        self.take(self.grid())
        self.assertEqual((len(self.draws()), self.gaps()), (4, []))

    def test_zero_and_an_unchanged_value_are_readings(self):
        self.farm.draw_kw = 0.0
        self.take(self.grid(), self.grid())
        self.assertEqual([row[2] for row in self.draws()], [0.0, 0.0])


class TestLosses(DdsCase):
    def test_a_hole_in_the_numbers_is_a_loss_with_a_size(self):
        messages = [self.grid() for _ in range(6)]
        self.take(messages[0], messages[1], messages[5])
        gap, = self.gaps()
        self.assertEqual((gap["scope"], gap["reason"], gap["asset_id"], gap["run_id"]),
                         ("dds", "messages_lost", "grid", self.farm.run_id))
        self.assertEqual(gap["detail"], "3 messages never arrived (number 3 to 5).")
        self.assertEqual(gap["end_ms"] - gap["start_ms"], 4000)
        self.assertEqual((self.source()["received"], self.source()["missing"]), (3, 3))

    def test_the_chart_says_so_where_the_line_breaks(self):
        messages = [self.grid() for _ in range(20)]
        self.take(*messages[:5], *messages[15:])
        with queries.History(self.history.store.path) as reader:
            row, = reader.series(self.farm.run_id, metric="grid.draw_kw")["series"]
            whole = reader.summary(self.farm.run_id)["coverage"]
        self.assertEqual([g["reason"] for g in row["gaps"]], ["messages_lost"])
        self.assertEqual([g["reason"] for g in whole["gaps"]], ["messages_lost"])

    def test_what_arrives_late_after_all_was_not_lost(self):
        messages = [self.grid() for _ in range(6)]
        self.take(messages[0], messages[1], messages[5])
        self.take(messages[3])
        self.assertEqual((self.source()["missing"], self.gaps()[0]["detail"]),
                         (2, "2 messages never arrived (number 3 to 5)."))
        self.take(messages[2], messages[4])
        self.assertEqual((self.source()["missing"], self.gaps()), (0, []))
        self.assertEqual(len(self.draws()), 6)
        self.assertEqual(self.take(messages[2]).duplicates, 1)

    def test_a_message_the_publisher_withheld_is_named(self):
        entities = [e for e in self.farm.entities() if e["type"] == "TractorMotion"][:1]
        entities[0]["activity"]["value"] = "x" * 20_000
        (topic, text), = self.wire.producer.observations(entities, self.farm.run)
        result = self.take(as_notified(topic, text, self.farm.ms))
        gap, = self.gaps("too_large")
        self.assertEqual((result.withheld, gap["asset_id"], self.source(topic)["withheld"]),
                         (1, "tractor_1", 1))
        self.assertRegex(gap["detail"], r"held back 20\d\d\d bytes; the broker takes 16384\.")
        self.assertEqual(self.gaps("messages_lost"), [], "it is reported once, for what it is")

    def test_a_message_the_broker_could_not_take_is_reported_once(self):
        lost = as_notified(GRID, "too big string", self.farm.ms)
        for _ in range(3):
            self.take(lost)
        gap, = self.gaps("too_large")
        self.assertEqual(gap["asset_id"], "grid")
        self.take(as_notified(GRID, "too big string", self.farm.ms + 5000))
        self.assertEqual(len(self.gaps("too_large")), 2)

    def test_what_is_no_message_is_counted_and_not_stored(self):
        for text, reason in (("not json", "dds_json"), ("{}", "dds_schema")):
            self.farm.ms += 1000
            result = self.take(as_notified(GRID, text, self.farm.ms))
            self.assertEqual(dict(result.rejected), {reason: 1})
        for nothing in ("uninitialized",):
            result = self.take({"id": "urn:ngsi-ld:RosGridTelemetry:main", "type": "RosGridTelemetry",
                                "observation": {"type": "Property", "value": nothing}})
            self.assertEqual((result.stored, dict(result.rejected)), (0, {}))
        self.assertEqual(self.draws(), [])


class TestPublishers(DdsCase):
    def test_a_restarted_node_goes_on_without_a_hole(self):
        self.take(self.grid(), self.grid())
        self.wire = Wire(self.farm, participant="01.0f.bb")
        self.take(self.grid(), self.grid())
        self.assertEqual((len(self.draws()), self.gaps()), (4, []))
        self.assertEqual(self.source()["first_seq"], 1)

    def test_two_nodes_on_one_topic_are_not_mixed(self):
        old, new = self.wire, Wire(self.farm, participant="01.0f.bb")
        self.take(self.grid())
        for _ in range(4):
            for self.wire in (new, old):                # both read the same meter
                message = next(e for e in self.wire.cycle() if e["type"] == "RosGridTelemetry")
                result = self.take(message)
            self.farm.tick()
        self.assertEqual(dict(result.rejected), {"dds_second_publisher": 1})
        self.assertEqual(len(self.draws()), 5, "each reading is there once")
        self.assertEqual(list(self.intake.status()["second_publisher"]), [GRID])
        self.assertEqual(self.gaps(), [], "a refused message is not a lost one")

    def test_the_old_node_may_take_over_again_when_the_new_one_is_gone(self):
        old, new = self.wire, Wire(self.farm, participant="01.0f.bb")
        self.take(self.grid())
        self.wire = new
        self.take(self.grid())
        self.wire = old
        self.assertEqual(self.take(self.grid()).stored, 0)
        self.farm.tick(20)
        self.assertGreater(self.take(self.grid()).stored, 0)


class TestTwoWays(DdsCase):
    """The mirror writes over HTTP what the ROS 2 node publishes over DDS."""

    def figures(self, history, farm):
        key = history.store.db.execute("SELECT run_pk FROM runs WHERE run_id = ?",
                                       (farm.run_id,)).fetchone()[0]
        self.assertIsNotNone(key)
        return summary.summarise(history.store.db, history.store.run(farm.run_id))

    def test_nothing_is_there_twice(self):
        self.farm.draw_kw = 6.0
        self.play(20, http=True)
        rows = self.draws()
        self.assertEqual(len(rows), 20)
        counts = dict(self.db.execute(
            "SELECT origin, SUM(superseded) FROM origins WHERE family = 'grid' GROUP BY origin"))
        self.assertGreater(counts[DDS], 0)

    def test_the_same_day_has_the_same_figures_either_way(self):
        results = {}
        for way in ("http", "dds", "both"):
            with self.subTest(way), tempfile.TemporaryDirectory() as folder:
                self.farm = FakeFarm(period_s=1.0, run_id="same-run-0001")
                self.wire = Wire(self.farm)
                self.history = History(Path(folder) / "h.sqlite3")
                self.farm.draw_kw, self.farm.pv_kw = 6.0, 1.5
                self.farm.plug_in("tractor_1", "charger_1", 6.0)
                self.farm.drive("tractor_2", "T1")
                self.play(120, http=way != "dds", dds=way != "http")
                results[way] = self.figures(self.history, self.farm)
                self.history.close()
        for way in ("dds", "both"):
            for part in ("grid", "tractors", "chargers", "tasks"):
                self.assertEqual(_rounded(results[way][part]), _rounded(results["http"][part]),
                                 f"{part} over {way}")
        self.assertAlmostEqual(results["dds"]["grid"]["imported_kwh"]["value"], 6.0 * 119 / 60, 1)

    def test_events_are_stored_once_whichever_way_they_came_first(self):
        first = self.wire.event("task.assigned", "T1", "tractor_1")
        self.take(first)
        record = json.loads(self.wire.log[-1][1])["event"]
        self.farm.seq -= 1
        over_http = self.farm.event("task.assigned", "T1", "tractor_1")
        self.assertEqual(over_http["id"].rpartition(":")[2], record["event_id"])
        self.assertEqual(self.take(over_http).duplicates, 1)
        rows = self.db.execute("SELECT origin FROM events").fetchall()
        self.assertEqual([tuple(r) for r in rows], [(DDS,)])

    def test_a_silent_ros_node_is_not_replaced_without_a_word(self):
        self.play(5, http=True)
        before = len(self.draws())
        self.play(30, http=True, dds=False)
        self.assertEqual(len(self.draws()), before, "the mirror must not step in")
        origins = [tuple(r) for r in self.db.execute(
            "SELECT origin, reason FROM origins WHERE family = 'grid' ORDER BY since_ms")]
        self.assertEqual(origins[-1], (DDS, "dds_available"))
        self.play(3, http=True)
        self.assertEqual(len(self.draws()), before + 3)

    def switch(self, expected):
        return integration_entity("ros2", {"state": "x", "expected": expected}, self.farm.run,
                                  iso_from_epoch(self.farm.ms / 1000.0))

    def test_ros_that_is_switched_off_gives_the_readings_back_to_the_mirror(self):
        self.play(5, http=True)
        before = len(self.draws())
        self.history.take([self.switch(False)], self.farm.ms + 1)
        self.farm.tick()
        self.play(5, http=True, dds=False)
        self.assertEqual(len(self.draws()), before + 5)
        origins = [tuple(r) for r in self.db.execute(
            "SELECT origin, reason FROM origins WHERE family = 'grid' ORDER BY since_ms")]
        self.assertEqual(origins[-2:], [(DDS, "dds_available"), (HTTP, "ros_switched_off")])

    def test_a_farm_without_ros_is_stored_from_the_mirror(self):
        self.play(5, http=True, dds=False)
        self.assertEqual(len(self.draws()), 5)
        self.assertEqual({r[0] for r in self.db.execute("SELECT origin FROM origins")}, {HTTP})

    def next_day(self):
        """A new run begins, and the mirror is the first to tell it."""
        self.play(8, http=True)
        self.farm.run_id, self.farm.farm = "11111111-2222-3333-4444-555555555555", 480.0
        self.farm.started_ms = self.farm.ms

    def origins(self):
        return {tuple(r) for r in self.db.execute(
            "SELECT family, origin FROM origins JOIN runs USING (run_pk) WHERE run_id = ?",
            (self.farm.run_id,))}

    def test_a_day_that_begins_while_dds_is_heard_belongs_to_it_from_the_first_second(self):
        self.next_day()
        self.play(12, http=True)
        self.due(self.farm.ms)
        self.assertEqual({origin for _, origin in self.origins()}, {DDS})
        self.assertEqual(self.db.execute(
            "SELECT COUNT(*) FROM samples JOIN series USING (series_id) JOIN runs USING (run_pk) "
            "WHERE run_id = ? AND source = 0", (self.farm.run_id,)).fetchone()[0], 0)
        self.assertEqual(len(self.draws(self.farm.run_id)), 12)

    def test_what_dds_does_not_tell_after_all_is_stored_from_the_mirror(self):
        """Another node, which publishes the grid and nothing else."""
        self.next_day()
        began = self.farm.ms
        for _ in range(12):
            self.history.take(self.farm.entities(), self.farm.ms + 40)
            self.take(self.grid())
            self.due(self.farm.ms)
        origins = dict(self.origins())
        self.assertEqual((origins["grid"], origins["tractor"], origins["motion"]),
                         (DDS, HTTP, HTTP))
        soc = self.history.rows("tractor.soc_pct", "tractor_1", self.farm.run_id)
        self.assertEqual((soc[0][0], len(soc)), (began, 12), "the first ones had only waited")
        self.assertEqual(len(self.draws(self.farm.run_id)), 12)

    def test_a_mirror_alone_waits_for_nobody(self):
        self.next_day()
        self.farm.tick(30)                              # the node has been silent for a while
        self.history.take(self.farm.entities(), self.farm.ms + 40)
        self.assertEqual(len(self.draws(self.farm.run_id)), 1)

    def test_the_farm_day_itself_can_come_over_dds_alone(self):
        self.play(3)
        run = self.history.store.run(self.farm.run_id)
        self.assertEqual((run["profile"], run["engine"], run["state"], run["mirror_period_s"]),
                         ("pilot6_grid", "lightweight", "active", 1.0))
        self.assertEqual(json.loads(run["config"])["grid_cap_kw"], 10.5)
        self.assertEqual(run["started_ms"], self.farm.started_ms)


class TestValues(DdsCase):
    """A plain number from any ROS 2 node: a value, a time, and no farm day."""
    TOPIC = "/harvest/grid/draw_kw"

    def recordings(self):
        return [dict(r) for r in self.db.execute(
            "SELECT * FROM runs WHERE source_kind = 'ros' ORDER BY run_id")]

    def test_a_node_that_publishes_nothing_else_is_recorded_as_such(self):
        for kw in (1.5, 0.0, 7.25):
            self.take(self.wire.value(self.TOPIC, kw))
            self.farm.tick()
        self.assertEqual(self.draws(), [], "it may still be told by a document")
        self.due(self.farm.ms + 4000)
        run, = self.recordings()
        self.assertEqual((run["run_id"], run["time_base"], run["state"]),
                         ("ros2-2026-06-01", "utc", "active"))
        self.assertEqual([(ms, value) for ms, _, value, _ in self.draws(run["run_id"])],
                         [(self.farm.started_ms + 20 + i * 1000, v)
                          for i, v in enumerate((1.5, 0.0, 7.25))])
        self.assertEqual({r[1] for r in self.draws()}, {None}, "a farm time would be invented")

    def test_the_same_value_sent_twice_is_two_values(self):
        for _ in range(2):
            self.take(self.wire.value(self.TOPIC, 5.0))
            self.farm.tick()
        self.take(self.wire.value(self.TOPIC, 5.0, at_ms=self.farm.ms - 980))   # delivered again
        self.due(self.farm.ms + 4000)
        self.assertEqual(len(self.draws()), 2)

    def test_next_to_its_document_it_is_the_same_reading(self):
        for _ in range(6):
            self.take(self.grid())
            self.take(self.wire.value(self.TOPIC, 4.0))
        self.due(self.farm.ms + 4000)
        self.assertEqual((self.recordings(), len(self.draws())), ([], 6))

    def test_a_value_beside_the_documents_of_another_node_is_a_second_publisher(self):
        self.take(self.grid())
        stranger = Wire(self.farm, participant="01.0f.ee")
        self.take(stranger.value(self.TOPIC, 99.0))
        self.due(self.farm.ms + 4000)
        self.assertEqual([r[2] for r in self.draws()], [4.0])
        self.assertEqual(list(self.intake.status()["second_publisher"]), [self.TOPIC])

    def test_the_last_values_of_a_node_that_crashed_are_no_second_publisher(self):
        """They are judged seconds later, and by then its successor has spoken."""
        for _ in range(3):
            self.take(self.grid())
            self.take(self.wire.value(self.TOPIC, 4.0))
        self.farm.tick(2)
        self.wire = Wire(self.farm, participant="01.0f.cc")
        for _ in range(4):
            self.take(self.wire.value(self.TOPIC, 4.0))
            self.take(self.grid())
            self.due(self.farm.ms)
        self.assertEqual(self.intake.status()["second_publisher"], {})
        self.assertEqual(self.recordings(), [])

    def test_a_value_the_broker_is_asked_for_has_no_known_age(self):
        self.take(self.wire.value(self.TOPIC, 5.0, queried=True), reconciled=True)
        self.due(self.farm.ms + 4000)
        self.assertEqual(self.draws(), [], "it may be a year old")
        # A second look a moment later shows another one: that one is new.
        self.farm.tick()
        self.take(self.wire.value(self.TOPIC, 6.0, queried=True), reconciled=True)
        self.due(self.farm.ms + 4000)
        row, = self.draws()
        self.assertEqual(row[2], 6.0)
        self.assertAlmostEqual(row[0], self.farm.ms + 20, delta=1)

    def test_a_recording_ends_with_its_publisher_and_goes_on_with_it(self):
        self.take(self.wire.value(self.TOPIC, 5.0))
        self.due(self.farm.ms + 4000)
        self.due(self.farm.ms + 90_000)
        run, = self.recordings()
        self.assertEqual((run["state"], run["closed_reason"], run["ended_ms"]),
                         ("closed", "source_silent", self.farm.ms + 20))
        self.farm.tick(120)
        self.take(self.wire.value(self.TOPIC, 5.5))
        self.due(self.farm.ms + 4000)
        run, = self.recordings()
        self.assertEqual((run["state"], run["closed_reason"], len(self.draws())), ("active", None, 2))

    def test_no_energy_is_calculated_from_values_of_unknown_origin(self):
        for _ in range(20):
            self.take(self.wire.value(self.TOPIC, 5.0))
            self.farm.tick()
        self.due(self.farm.ms + 4000)
        document = summary.summarise(self.db, self.history.store.run("ros2-2026-06-01"))
        self.assertNotIn("imported_kwh", document.get("grid") or {})
        self.assertEqual(document["values"][0]["metric"], "grid.draw_kw")
        self.assertIn("values_only", [q["code"] for q in document["data_quality"]])


class TestRules(DdsCase):
    def setUp(self):
        super().setUp()
        self.engine = rules.Engine(self.history.store, now=lambda: self.farm.ms / 1000.0)

    def second(self):
        with self.history.store.transaction():
            self.engine.evaluate({
                "updated_ms": self.farm.ms, "started_ms": self.farm.started_ms,
                "broker": {"reachable": True, "since_ms": self.farm.started_ms},
                "rejected": {}, "dds": {**self.intake.status(), "switched_off_ms":
                                        self.history.ingestor.origins.ros_off_ms}})

    def run_for(self, cycles, http=True, dds=True, expected=True):
        for _ in range(cycles):
            if http:            # the state of the integration keeps coming, whatever ROS does
                health = integration_entity(
                    "ros2", {"state": "disabled" if not expected else
                             "delivering" if dds else "failed", "expected": expected},
                    self.farm.run, iso_from_epoch(self.farm.ms / 1000.0))
                self.engine.observe(self.history.take([*self.farm.entities(), health],
                                                      self.farm.ms + 40))
            for entity in self.wire.cycle() if dds else ():
                self.engine.observe(self.take(entity))
            self.second()
            self.farm.tick()

    def nothing_for(self, seconds):
        """The broker is away: the publisher's numbers go on, nothing arrives."""
        for _ in range(seconds):
            self.wire.cycle()
            self.second()
            self.farm.tick()

    def alerts(self, rule=None):
        return [dict(r) for r in self.db.execute(
            "SELECT * FROM alerts WHERE ? IS NULL OR rule = ?", (rule, rule))]

    def test_silence_over_dds_is_one_alert_although_the_mirror_goes_on(self):
        self.run_for(10)
        self.assertEqual(self.alerts(), [])
        self.run_for(40, dds=False)
        alert, = self.alerts()
        self.assertEqual((alert["rule"], alert["state"], alert["asset_id"]),
                         ("dds.interrupted", "open", "dds"))
        self.assertIn("the service does not report", alert["detail"])
        self.run_for(15)
        self.assertEqual([(a["rule"], a["state"]) for a in self.alerts()],
                         [("dds.interrupted", "resolved")])

    def test_what_arrives_first_after_an_outage_accuses_nobody(self):
        """The broker returns.  The first message may be the farm day or an event;
        the devices' own follow within a moment, or, from slow ones, in seconds."""
        self.run_for(10)
        self.nothing_for(40)
        self.engine.observe(self.take(self.wire.event("task.started", "T1", "tractor_1")))
        self.second()
        self.run_for(40)
        self.assertEqual(self.alerts("telemetry.stale"), [])

    def test_a_device_that_does_not_return_after_an_outage_is_found(self):
        self.run_for(10)
        self.farm.silent["tractor_2"] = self.farm.ms
        self.nothing_for(40)
        self.run_for(10)
        self.assertEqual(self.alerts("telemetry.stale"), [], "it may only be slow")
        self.run_for(20)
        alert, = self.alerts("telemetry.stale")
        self.assertEqual((alert["asset_id"], alert["state"], alert["occurrences"]),
                         ("tractor_2", "open", 1))

    def test_switched_off_on_purpose_is_no_alert(self):
        self.run_for(5)
        self.run_for(40, dds=False, expected=False)
        self.assertEqual(self.alerts(), [])
        self.assertGreater(len(self.draws()), 40, "the mirror supplies the readings again")

    def test_lost_messages_are_a_note_on_the_data_and_not_on_a_machine(self):
        self.run_for(5)
        for _ in range(4):                              # four seconds that never arrive
            self.wire.cycle()
            self.farm.tick()
        self.run_for(5)
        rows = self.alerts()
        self.assertEqual({(a["rule"], a["category"]) for a in rows}, {("dds.messages", "quality")})

    def test_a_second_publisher_is_named_by_its_topic(self):
        self.run_for(5)
        stranger = Wire(self.farm, participant="01.0f.ee")
        self.take(stranger.value("/harvest/grid/draw_kw", 99.0))
        self.run_for(5)
        self.due(self.farm.ms)
        self.run_for(3)
        alert, = self.alerts("dds.messages")
        self.assertEqual(alert["title"], "Two publishers send the same ROS 2 topic")
        self.assertIn("/harvest/grid/draw_kw", alert["detail"])

    def test_an_alert_says_when_it_was_noticed(self):
        self.run_for(5)
        self.run_for(30, dds=False)
        alert, = self.alerts()
        self.assertGreater(alert["detected_ms"], alert["first_ms"])
        self.assertLess(alert["detected_ms"] - alert["first_ms"], 20_000)


def _rounded(value):
    if isinstance(value, dict):
        return {k: _rounded(v) for k, v in value.items() if k not in (
            "coverage", "samples", "ms", "start_ms", "end_ms")}
    if isinstance(value, list):
        return [_rounded(v) for v in value]
    return round(value, 2) if isinstance(value, float) else value


if __name__ == "__main__":
    unittest.main()
