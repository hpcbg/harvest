"""From the messages in the broker to the history: identity, losses, origin.

The farm and its faults are invented (tests/support); the producer, the
ingestor, the database and the queries are the real ones.
"""
import json
import tempfile
import unittest
from pathlib import Path

from harvest_integrations.analytics import queries, rules, settings, summary
from harvest_integrations.analytics.collector import Collector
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

    def again(self, **farm):
        """Another farm and another empty history, within one test."""
        self.history = History(self.folder / f"h{len(list(self.folder.iterdir()))}.sqlite3")
        self.addCleanup(self.history.close)
        self.farm = FakeFarm(period_s=1.0, **farm)
        self.wire = Wire(self.farm)

    def doubled(self):
        """Every moment that a series holds more than once.  The made-up farm is
        read once a second, so that is a reading stored twice."""
        return [tuple(r) for r in self.db.execute(
            "SELECT metric, asset_id, ms, COUNT(*) FROM samples JOIN series USING (series_id) "
            "GROUP BY series_id, ms HAVING COUNT(*) > 1 ORDER BY 1, 2, 3")]

    def stored(self):
        """Every reading in the history, whichever way it came."""
        return sorted(tuple(r) for r in self.db.execute(
            "SELECT metric, asset_id, ms, value FROM samples JOIN series USING (series_id)"))

    def per_series(self):
        return {(r[0], r[1]): r[2] for r in self.db.execute(
            "SELECT metric, asset_id, COUNT(*) FROM samples JOIN series USING (series_id) "
            "GROUP BY series_id")}

    def owners(self, family="grid"):
        return [tuple(r) for r in self.db.execute(
            "SELECT origin, reason FROM origins WHERE family = ? AND asset_id = ? "
            "ORDER BY since_ms", (family, "grid" if family == "grid" else "farm"))]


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

    def numbers(self):
        return {k: self.source()[k] for k in ("first_seq", "last_seq", "received", "duplicates",
                                              "missing")}

    def test_a_number_below_the_first_one_heard_is_a_message_too(self):
        """3, 1, 2, 3: the newest was read back from the broker while the
        notifications of the two before it were still on their way."""
        messages = [self.grid() for _ in range(3)]
        self.take(messages[2], reconciled=True)
        early = self.take(messages[0], messages[1])
        self.assertEqual((early.stored > 0, early.duplicates), (True, 0))
        self.assertEqual(self.take(messages[2]).duplicates, 1, "that one was here")
        self.assertEqual(len(self.draws()), 3)
        self.assertEqual(self.numbers(), {"first_seq": 1, "last_seq": 3, "received": 3,
                                          "duplicates": 1, "missing": 0})
        self.assertEqual(self.gaps(), [], "nothing was lost")

    def test_and_so_it_is_after_a_restart_of_the_collector(self):
        messages = [self.grid() for _ in range(4)]
        self.take(messages[2])
        for early in (messages[0], messages[1], messages[2], messages[3]):
            self.history.close()
            self.history = History(self.folder / "h.sqlite3")
            self.take(early)
        self.assertEqual(len(self.draws()), 4)
        self.assertEqual(self.numbers(), {"first_seq": 1, "last_seq": 4, "received": 4,
                                          "duplicates": 1, "missing": 0})
        self.assertEqual(self.gaps(), [])
        for again in messages:
            self.assertEqual(self.take(again).duplicates, 1)
        self.assertEqual(len(self.draws()), 4)

    def test_what_lies_between_an_early_number_and_the_first_one_heard_is_a_loss(self):
        messages = [self.grid() for _ in range(6)]
        self.take(messages[4], messages[5])             # the collector came late: 5 and 6
        self.assertEqual(self.gaps(), [], "what was before is not known, and no loss")
        self.take(messages[1])                          # 2 after all
        gap, = self.gaps("messages_lost")
        self.assertEqual((gap["detail"], gap["asset_id"], self.numbers()["missing"]),
                         ("2 messages never arrived (number 3 to 4).", "grid", 2))
        sent = [round(_document(m)["sent_at"] * 1000) for m in messages]
        self.assertEqual((gap["start_ms"], gap["end_ms"]), (sent[1], sent[4]))
        self.take(messages[2], messages[3])
        self.assertEqual((self.gaps(), self.numbers()["missing"], len(self.draws())), ([], 0, 5))
        self.assertEqual(self.numbers()["first_seq"], 2, "number 1 stays unknown")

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

    def handover(self, first):
        """The mirror alone, then both ways -- and which of them is heard first
        in each second."""
        self.farm.draw_kw, self.farm.pv_kw = 6.0, 1.5
        self.farm.plug_in("tractor_1", "charger_1", 6.0)
        self.farm.drive("tractor_2", "T1")
        self.play(5, http=True, dds=False)
        ways = (lambda: self.history.take(self.farm.entities(), self.farm.ms + 40),
                lambda: self.take(*self.wire.cycle()))
        for _ in range(10):
            for way in ways if first == "http" else ways[::-1]:
                way()
            self.farm.tick()

    def test_no_metric_is_there_twice_when_dds_takes_over(self):
        """Review finding 2: the first metric of an observation the mirror had
        already told was refused, and its siblings were stored beside the
        mirror's."""
        for first in ("http", "dds"):
            with self.subTest(heard_first=first):
                self.again()
                self.handover(first)
                self.assertEqual(self.doubled(), [])
                counts = self.per_series()
                self.assertGreater(len(counts), 30, "the whole farm, not one meter")
                self.assertEqual({n for n in counts.values()}, {15},
                                 "every series has every second once")
                self.assertEqual(self.owners(), [(HTTP, "first"), (DDS, "dds_available")])

    def test_the_history_is_the_same_whichever_way_was_heard_first(self):
        found = {}
        for first in ("http", "dds"):
            self.again(run_id="same-run-0002")
            self.handover(first)
            found[first] = self.stored()
        self.assertEqual(found["http"], found["dds"])

    def test_a_message_that_is_held_up_finds_the_stretch_it_belongs_to(self):
        """One second of DDS arrives after the three that followed it, and one
        from before the handover is delivered once more."""
        self.farm.draw_kw = 6.0
        self.play(5, http=True, dds=False)
        kept = {}
        for second in range(8):
            self.history.take(self.farm.entities(), self.farm.ms + 40)
            kept[second] = self.wire.cycle()
            if second != 3:
                self.take(*kept[second])
            self.farm.tick()
        self.take(*kept[3], *kept[0])
        self.assertEqual(self.doubled(), [])
        self.assertEqual(set(self.per_series().values()), {13})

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

    def switch(self, expected, desired=None, stopped_ms=None):
        """What HARVEST says about its ROS 2 node (IntegrationHealth:ros2):
        in use or not, what was asked for, and since when its stop is confirmed."""
        health = {"state": "x", "expected": expected,
                  "desired": desired or ("on" if expected else "off"),
                  "disabled_unix": None if stopped_ms is None else stopped_ms / 1000.0}
        return integration_entity("ros2", health, self.farm.run,
                                  iso_from_epoch(self.farm.ms / 1000.0))

    def test_ros_that_is_switched_off_gives_the_readings_back_to_the_mirror(self):
        self.play(5, http=True)
        before = len(self.draws())
        self.history.take([self.switch(False, stopped_ms=self.farm.ms)], self.farm.ms + 1)
        self.farm.tick()
        self.play(5, http=True, dds=False)
        self.assertEqual(len(self.draws()), before + 5)
        origins = [tuple(r) for r in self.db.execute(
            "SELECT origin, reason FROM origins WHERE family = 'grid' ORDER BY since_ms")]
        self.assertEqual(origins[-2:], [(DDS, "dds_available"), (HTTP, "ros_switched_off")])

    # -- review finding 4: "not in use" is not "switched off" -------------------------
    def test_a_node_that_only_stopped_reporting_was_not_switched_off(self):
        """Where nothing controls the node, its silence is all HARVEST sees: a
        crash looks the same.  The mirror must not step in unseen."""
        self.play(5, http=True)
        before = len(self.draws())
        self.history.take([self.switch(False, desired="unknown")], self.farm.ms + 1)
        self.farm.tick()
        self.play(30, http=True, dds=False)
        self.assertEqual(len(self.draws()), before)
        self.assertIsNone(self.history.ingestor.origins.ros_off_ms)
        self.assertEqual(self.owners()[-1], (DDS, "dds_available"))

    def test_a_stop_that_was_not_confirmed_changes_nothing(self):
        """Switched off, and Docker could not stop the service: it still
        publishes, and its readings are still the history's."""
        self.play(5, http=True)
        self.history.take([self.switch(False, desired="off")], self.farm.ms + 1)
        self.play(5, http=True)
        self.assertEqual((self.doubled(), len(self.draws())), ([], 10))
        self.assertEqual(self.owners()[-1], (DDS, "dds_available"))
        self.assertEqual(self.db.execute(
            "SELECT COUNT(*) FROM samples JOIN series USING (series_id) WHERE source = 0 "
            "AND ms > ? AND metric NOT LIKE 'integration.%'",
            (self.farm.started_ms,)).fetchone()[0], 0, "nothing of the farm from the mirror since")

    def test_what_the_node_read_before_it_stopped_is_kept_when_it_arrives_late(self):
        self.play(5, http=True)
        last, held_up = self.farm.ms, self.wire.cycle()     # its last second, still on the way
        self.history.take(self.farm.entities(), self.farm.ms + 40)
        self.farm.tick()
        self.history.take([self.switch(False, stopped_ms=self.farm.ms - 500)], self.farm.ms + 1)
        self.play(3, http=True, dds=False)                  # the mirror has taken over
        self.take(*held_up)
        rows = self.draws()
        self.assertEqual(self.doubled(), [])
        self.assertIn(last, [row[0] for row in rows], "read before the stop: it belongs to DDS")
        self.assertEqual(len(rows), 9)
        self.play(3, http=True, dds=False)
        self.assertEqual(len(self.draws()), 12, "and the mirror goes on")

    def test_a_message_dated_after_the_stop_does_not_take_the_farm_day_back(self):
        """Whoever still publishes while ROS 2 is switched off, the mirror tells
        this farm day -- and is not shut out of it for the rest of the run."""
        self.play(5, http=True)
        self.history.take([self.switch(False, stopped_ms=self.farm.ms)], self.farm.ms + 1)
        self.farm.tick()
        self.play(3, http=True, dds=False)
        self.take(*self.wire.cycle())                       # a straggler, dated now
        before = len(self.draws())
        self.play(5, http=True, dds=False)
        self.assertEqual(len(self.draws()), before + 5, "the history must not stop")
        self.assertEqual(self.doubled(), [])
        self.assertEqual(self.owners()[-1], (HTTP, "ros_switched_off"))

    def test_switched_on_again_dds_takes_the_farm_day_back(self):
        self.play(5, http=True)
        self.history.take([self.switch(False, stopped_ms=self.farm.ms)], self.farm.ms + 1)
        self.farm.tick()
        self.play(3, http=True, dds=False)
        self.history.take([self.switch(True)], self.farm.ms + 1)
        self.play(4, http=True)
        self.assertEqual(self.doubled(), [])
        self.assertEqual(self.owners()[-3:], [(DDS, "dds_available"), (HTTP, "ros_switched_off"),
                                              (DDS, "dds_available")])
        self.assertEqual(len(self.draws()), 5 + 3 + 4)

    def test_the_stretches_are_still_known_after_a_restart_of_the_collector(self):
        self.play(5, http=True)
        last, held_up = self.farm.ms, self.wire.cycle()
        self.farm.tick()
        self.history.take([self.switch(False, stopped_ms=self.farm.ms - 500)], self.farm.ms + 1)
        self.play(3, http=True, dds=False)
        self.history.close()
        self.history = History(self.folder / "h.sqlite3")
        self.addCleanup(self.history.close)
        self.take(*held_up)                                 # the switch is not known again yet
        self.assertIn(last, [row[0] for row in self.draws()])
        self.history.take([self.switch(False, stopped_ms=last + 500)], self.farm.ms + 1)
        self.play(3, http=True, dds=False)
        self.assertEqual((self.doubled(), len(self.draws())), ([], 12))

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


class TestOutlines(DdsCase):
    """An event too large for one ROS 2 text goes out as its outline: what
    happened, without the details.  The complete record comes over HTTP."""

    def closing(self):
        """What a large farm writes when its day ends: about 20 kB."""
        left = [{"task_id": f"T{n}", "name": "row of kiwi " + "x" * 360, "state": "pending",
                 "deadline_min": 900.0} for n in range(50)]
        return {"reason": "day_complete", "outcome": "complete", "unfinished": left,
                "unfinished_total": 50, "work_completed_min": 1010.0, "final": {
                    "ts": self.farm.ms / 1000.0, "farm_min": self.farm.farm,
                    "grid": {"grid_draw_kw": 7.5, "energy": {"grid_import_kwh": 42.0}},
                    "tractors": {"tractor_1": {"soc_pct": 61.0, "energy_kwh": 12.2,
                                               "charging": False}},
                    "counts": {"completed": 9, "missed": 1}}}

    def both(self, data, kind="run.closed"):
        """The same record as (the outline over DDS, the whole of it over HTTP)."""
        outline = self.wire.event(kind, **data)
        sent = json.loads(self.wire.log[-1][1])
        self.assertEqual(sent["withheld"]["parts"], ["data"], "larger than one text")
        self.assertNotIn("data", sent["event"])
        self.farm.seq -= 1
        return outline, self.farm.event(kind, **data)

    def event(self):
        row, = self.db.execute("SELECT * FROM events").fetchall()
        return dict(row)

    def day(self):
        return dict(self.db.execute("SELECT * FROM runs WHERE run_id = ?",
                                    (self.farm.run_id,)).fetchone())

    def finals(self):
        return sorted((r[0], r[1], r[2]) for r in self.db.execute(
            "SELECT metric, asset_id, value FROM samples JOIN series USING (series_id) "
            "WHERE quality & 4"))

    def assert_whole(self, origin):
        event, day = self.event(), self.day()
        self.assertEqual((event["origin"], event["incomplete"]), (origin, None))
        self.assertEqual({k: json.loads(event["data"])[k] for k in ("reason", "outcome")},
                         {"reason": "day_complete", "outcome": "complete"})
        self.assertEqual((day["state"], day["closed_reason"], day["outcome"],
                          day["work_completed"]), ("closed", "day_complete", "complete", 1010.0))
        left = json.loads(day["unfinished"])
        self.assertEqual((left["total"], len(left["tasks"]), left["tasks"][0]["task_id"]),
                         (50, 50, "T0"))
        self.assertEqual(self.finals(), [
            ("grid.draw_kw", "grid", 7.5), ("grid.import_kwh", "grid", 42.0),
            ("tasks.completed", "farm", 9.0), ("tasks.missed", "farm", 1.0),
            ("tractor.charging", "tractor_1", 0.0), ("tractor.energy_kwh", "tractor_1", 12.2),
            ("tractor.soc_pct", "tractor_1", 61.0)])
        self.assertEqual(self.gaps("too_large"), [], "nothing is missing from the history")

    def test_an_outline_is_stored_as_one(self):
        self.play(3, http=True)
        outline, _ = self.both(self.closing())
        result = self.take(outline)
        event, day = self.event(), self.day()
        self.assertEqual((event["origin"], json.loads(event["data"]),
                          json.loads(event["incomplete"])["parts"]), (DDS, {}, ["data"]))
        self.assertEqual((day["state"], day["closed_reason"], day["unfinished"]),
                         ("closed", "unknown", None))
        self.assertEqual(self.finals(), [])
        gap, = self.gaps("too_large")
        self.assertEqual((result.withheld, gap["run_id"]), (1, self.farm.run_id))
        with queries.History(self.history.store.path) as reader:
            listed, = reader.events(self.farm.run_id)["events"]
        self.assertEqual(listed["missing"], ["data"])

    def test_the_whole_record_fills_in_what_dds_could_not_carry(self):
        self.play(3, http=True)
        outline, whole = self.both(self.closing())
        self.take(outline)
        day = self.history.ingestor.run(self.farm.run_id, self.farm.ms)
        self.history.ingestor.update_run(day, finalized=1)      # its summary was final
        result = self.take(whole)
        self.assertEqual((result.completed, result.duplicates, result.events), (1, 0, 0))
        self.assert_whole(HTTP)
        self.assertEqual(self.day()["finalized"], 0, "the summary is calculated again")
        with queries.History(self.history.store.path) as reader:
            listed, = reader.events(self.farm.run_id)["events"]
        self.assertEqual((listed["missing"], listed["data"]["reason"]), ([], "day_complete"))

    def test_an_outline_does_not_replace_the_whole_record(self):
        self.play(3, http=True)
        outline, whole = self.both(self.closing())
        self.take(whole)
        result = self.take(outline)
        self.assertEqual((result.duplicates, result.withheld, result.completed), (1, 0, 0))
        self.assert_whole(HTTP)
        self.assertEqual(self.source("/harvest/farm/event")["withheld"], 1,
                         "what the publisher held back is still counted on its topic")

    def test_the_history_is_the_same_in_either_order_and_however_often(self):
        stored = {}
        for order in ("dds first", "http first"):
            self.again()
            self.play(3, http=True)
            outline, whole = self.both(self.closing())
            first, second = (outline, whole) if order == "dds first" else (whole, outline)
            for entity in (first, second, first, second, second, first):
                self.take(entity)
            self.assert_whole(HTTP)
            event, day = self.event(), self.day()
            stored[order] = (json.loads(event["data"]), self.finals(), self.stored(),
                             {k: day[k] for k in ("state", "closed_reason", "outcome", "ended_ms",
                                                  "farm_end", "work_completed", "unfinished")})
        self.assertEqual(stored["dds first"], stored["http first"])

    def test_it_is_still_an_outline_after_a_restart_of_the_collector(self):
        self.play(3, http=True)
        outline, whole = self.both(self.closing())
        self.take(outline)
        self.history.close()
        self.history = History(self.folder / "h.sqlite3")
        self.take(outline)                              # the broker hands it out again
        self.assertEqual(json.loads(self.event()["incomplete"])["parts"], ["data"])
        self.assertEqual(len(self.gaps("too_large")), 1)
        self.take(whole)
        self.assert_whole(HTTP)

    def test_the_summary_says_that_details_are_missing_until_they_come(self):
        self.play(3, http=True)
        outline, whole = self.both({"to": "missed", "name": "n" * 20_000}, "task.missed")
        self.take(outline)
        body = summary.summarise(self.db, self.history.store.run(self.farm.run_id))
        note, = [n for n in body["data_quality"] if n["code"] == "events_incomplete"]
        self.assertEqual((body["tasks"]["events_incomplete"], note["count"], note["level"]),
                         (1, 1, "warning"))
        self.take(whole)
        body = summary.summarise(self.db, self.history.store.run(self.farm.run_id))
        self.assertEqual((body["tasks"]["events_incomplete"],
                          [n for n in body["data_quality"] if n["code"] == "events_incomplete"]),
                         (0, []))

    def test_any_event_is_completed_and_not_only_the_end_of_a_day(self):
        self.play(2, http=True)
        outline, whole = self.both({"to": "missed", "name": "n" * 20_000}, "task.missed")
        self.take(outline)
        self.assertEqual(json.loads(self.event()["data"]), {})
        self.take(whole)
        event = self.event()
        self.assertEqual((json.loads(event["data"])["to"], event["incomplete"]), ("missed", None))
        self.assertEqual(self.gaps("too_large"), [])

    def test_the_export_says_what_a_row_lacks(self):
        self.play(2, http=True)
        outline, whole = self.both(self.closing())
        self.take(outline)
        columns = queries.EVENT_COLUMNS
        with queries.History(self.history.store.path) as reader:
            row, = reader._event_rows(self.day())
        self.assertEqual((row[columns.index("origin")], row[columns.index("missing")]),
                         (DDS, "data"))
        self.take(whole)
        with queries.History(self.history.store.path) as reader:
            row, = reader._event_rows(self.day())
        self.assertEqual((row[columns.index("origin")], row[columns.index("missing")]),
                         (HTTP, ""))


class TestWhichWayAnExportedReadingCame(DdsCase):
    """Review finding 10.  The export called "http" whatever it could not look
    up: the last readings of a day, which come inside the record it is closed
    with, and all that is left of a day once its samples have expired."""

    def closing(self):
        return {"reason": "day_complete", "outcome": "complete", "final": {
            "ts": self.farm.ms / 1000.0, "farm_min": self.farm.farm,
            "grid": {"grid_draw_kw": 7.5, "energy": {"grid_import_kwh": 42.0}},
            "tractors": {"tractor_1": {"soc_pct": 61.0}}}}

    def export(self, metric="grid.draw_kw"):
        with queries.History(self.history.store.path) as reader:
            _, _, chunks = reader.export(self.farm.run_id, what="samples", fmt="json",
                                         metric=metric)
            body = json.loads("".join(chunks))
        return [dict(zip(body["columns"], row)) for row in body["rows"]]

    def counted(self):
        with queries.History(self.history.store.path) as reader:
            series, = reader.series(self.farm.run_id, metric="grid.draw_kw")["series"]
        return series["origins"]

    def expire(self):
        """The day's samples go; what is left are its 15-minute summaries."""
        run_pk = self.history.store.run(self.farm.run_id)["run_pk"]
        self.assertTrue(Collector(self.history.store, settings.Settings()).finalize(run_pk))
        self.history.store.drop_samples(run_pk)
        self.assertEqual(self.draws(), [])

    def test_a_day_told_over_dds_alone_says_so_before_and_after_its_samples_expire(self):
        self.play(30)
        self.take(self.wire.event("run.closed", **self.closing()))
        rows = self.export()
        self.assertEqual((len(rows), {r["origin"] for r in rows}), (31, {DDS}))
        last = rows[-1]
        self.assertEqual((last["quality"], last["value"], last["origin"]), ("final", 7.5, DDS))
        self.assertTrue(last["dds_stream"] and last["dds_seq"], "the message it came in")
        self.assertEqual(self.counted(), {DDS: 31})
        self.expire()
        rows = self.export()
        self.assertGreaterEqual(len(rows), 4)
        self.assertEqual({(r["quality"], r["origin"], r["dds_stream"]) for r in rows},
                         {("summarised", DDS, None)})
        self.assertEqual(self.counted(), {DDS: 31})

    def test_the_mirror_alone_is_the_mirror_before_and_after(self):
        self.play(30, http=True, dds=False)
        self.history.take([self.farm.event("run.closed", **self.closing())], self.farm.ms)
        self.assertEqual({(r["origin"], r["dds_stream"]) for r in self.export()}, {(HTTP, None)})
        self.expire()
        self.assertEqual({r["origin"] for r in self.export()}, {HTTP})
        self.assertEqual(self.counted(), {HTTP: 31})

    def test_a_day_that_changed_its_way_says_which_part_came_how(self):
        self.play(20, http=True, dds=False)             # farm minutes 480 to 499: the mirror
        self.play(20, http=True)                        # 500 to 519: ROS 2 was switched on
        # (The mirror was quicker with minute 500; DDS has what came after it.)
        self.assertEqual([r["origin"] for r in self.export()], [HTTP] * 21 + [DDS] * 19)
        self.history.take([self.farm.close()], self.farm.ms)
        self.expire()
        rows = self.export()
        # Quarters of an hour: all from the mirror, some of each, all over DDS.
        by_quarter = {}
        for row in rows:
            by_quarter.setdefault(int(row["farm_min"] // 15), set()).add(row["origin"])
        self.assertEqual(by_quarter, {32: {HTTP}, 33: {"mixed"}, 34: {DDS}})
        self.assertEqual(self.counted(), {HTTP: 21, DDS: 19})

    def test_the_last_readings_came_the_way_their_record_did(self):
        """A day told over DDS, and its closing record over HTTP: too large for
        one ROS 2 text, for instance."""
        self.play(10)
        self.history.take([self.farm.event("run.closed", **self.closing())], self.farm.ms)
        rows = self.export()
        self.assertEqual([r["origin"] for r in rows], [DDS] * 10 + [HTTP])
        self.assertEqual((rows[-1]["quality"], rows[-1]["dds_stream"]), ("final", None))

    def test_a_last_reading_stored_before_this_was_kept_is_told_by_its_record(self):
        """They used to be stored without their source.  The record they came in
        is still there, and says which way it came."""
        self.play(10)
        self.take(self.wire.event("run.closed", **self.closing()))
        self.db.execute("UPDATE samples SET source = 0, seq = 0 WHERE quality & 4")
        self.db.commit()
        last = self.export()[-1]
        self.assertEqual((last["quality"], last["origin"], last["dds_stream"]),
                         ("final", DDS, None))
        self.db.execute("DELETE FROM events")
        self.db.commit()
        self.assertEqual(self.export()[-1]["origin"], "unknown", "and without it nobody knows")

    def test_summaries_made_before_this_was_kept_say_that_they_do_not_know(self):
        self.play(30)
        self.history.take([self.farm.close()], self.farm.ms)
        self.expire()
        self.db.execute("UPDATE rollups SET n_dds = NULL")
        self.db.commit()
        self.assertEqual({r["origin"] for r in self.export()}, {"unknown"})
        self.assertEqual(self.counted(), {"unknown": 30})

    def test_states_keep_the_message_each_change_came_in(self):
        """Of a state the samples at which it changed are kept, and they still
        name their source."""
        self.play(5)
        self.farm.drive("tractor_1", "T1")
        self.play(5)
        self.history.take([self.farm.close()], self.farm.ms)
        self.expire()
        rows = self.export(metric="motion.activity")
        self.assertTrue(rows)
        self.assertEqual({(r["origin"], bool(r["dds_stream"])) for r in rows}, {(DDS, True)})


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

    def test_each_of_the_two_forms_says_when_it_last_came_and_what_it_added(self):
        """Review finding 8.  One time for both forms let the plain values stand
        for the documents, of which the farm day is made."""
        for _ in range(4):
            self.take(self.grid())
            self.take(self.wire.value(self.TOPIC, 4.0))
        both = self.farm.ms + 30                        # grid() lets a second pass
        status = self.intake.status()
        self.assertEqual(status["forms"], {
            "documents": {"received_ms": both, "stored_ms": both},
            "values": {"received_ms": both, "stored_ms": None}})
        self.assertEqual(status["runs"], [
            {"run_id": self.farm.run_id, "form": "documents", "stored_ms": both}])
        for _ in range(20):                             # the documents stay away
            self.take(self.wire.value(self.TOPIC, 4.0))
            self.due(self.farm.ms + 30)
            self.farm.tick()
        last = self.farm.ms - 1000 + 30
        kept = last - 3000                              # a value waits for its document first
        status = self.intake.status()
        self.assertEqual(status["forms"], {
            "documents": {"received_ms": both, "stored_ms": both},
            "values": {"received_ms": last, "stored_ms": kept}})
        self.assertEqual((status["received_ms"], status["stored_ms"]), (kept, kept),
                         "of both forms together, as before")
        self.assertEqual(
            {run["form"]: (run["run_id"], run["stored_ms"]) for run in status["runs"]},
            {"documents": (self.farm.run_id, both), "values": ("ros2-2026-06-01", kept)})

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

    def run_for(self, cycles, http=True, dds=True, expected=True, desired=None):
        """``desired``: what the switch says; by default what ``expected`` implies,
        and a node that is switched off was stopped at that moment."""
        desired = desired or ("on" if expected else "off")
        stopped = self.farm.ms / 1000.0 if desired == "off" else None
        for _ in range(cycles):
            if http:            # the state of the integration keeps coming, whatever ROS does
                health = integration_entity(
                    "ros2", {"state": "disabled" if desired == "off" else "unavailable"
                             if not expected else "delivering" if dds else "failed",
                             "expected": expected, "desired": desired, "disabled_unix": stopped},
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

    def test_plain_values_that_go_on_do_not_hide_that_the_documents_stopped(self):
        """Review finding 8.  A value on its own used to count as "a message
        came", and the farm day went on without readings and without a word."""
        self.run_for(10)
        before = len(self.draws(self.farm.run_id))
        for _ in range(40):
            self.engine.observe(self.take(self.wire.value("/harvest/grid/draw_kw", 5.0)))
            self.engine.observe(self.due(self.farm.ms + 30))
            self.second()
            self.farm.tick()
        self.assertEqual(len(self.draws(self.farm.run_id)), before, "the farm day has a gap")
        self.assertGreater(len(self.draws("ros2-2026-06-01")), 20, "and the values are kept")
        alert, = self.alerts()
        self.assertEqual((alert["rule"], alert["state"], alert["asset_id"]),
                         ("dds.interrupted", "open", "dds"))
        self.assertIn("Plain values still arrive", alert["detail"])
        self.assertLess(alert["first_ms"], self.farm.started_ms + 12_000)
        self.run_for(15)
        self.assertEqual([(a["rule"], a["state"]) for a in self.alerts()],
                         [("dds.interrupted", "resolved")])

    def test_values_alone_are_judged_as_values(self):
        """Nobody sends documents and there is no farm day: the silence that
        counts is that of the values."""
        for _ in range(10):
            self.engine.observe(self.take(self.wire.value("/harvest/grid/draw_kw", 5.0)))
            self.engine.observe(self.due(self.farm.ms + 30))
            self.second()
            self.farm.tick()
        self.assertEqual(self.alerts(), [])
        for _ in range(30):
            self.engine.observe(self.due(self.farm.ms + 30))
            self.second()
            self.farm.tick()
        alert, = self.alerts()
        self.assertEqual((alert["rule"], alert["state"]), ("dds.interrupted", "open"))
        self.assertNotIn("Plain values still arrive", alert["detail"])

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

    def test_a_node_that_died_where_nothing_controls_it_is_an_interruption(self):
        """Review finding 4: no controller and no heartbeat used to pass for
        "switched off", and the mirror took over without a word."""
        self.run_for(10)
        before = len(self.draws())
        self.run_for(40, dds=False, expected=False, desired="unknown")
        alert, = self.alerts()
        self.assertEqual((alert["rule"], alert["state"]), ("dds.interrupted", "open"))
        self.assertEqual(len(self.draws()), before, "a gap, not another source")

    def test_lost_messages_are_a_note_on_the_data_and_not_on_a_machine(self):
        self.run_for(5)
        for _ in range(4):                              # four seconds that never arrive
            self.wire.cycle()
            self.farm.tick()
        self.run_for(5)
        rows = self.alerts()
        self.assertEqual({(a["rule"], a["category"]) for a in rows}, {("dds.messages", "quality")})

    def large_event(self):
        """(outline over DDS, whole record over HTTP) of an event of about 20 kB."""
        data = {"to": "missed", "name": "n" * 20_000}
        outline = self.wire.event("task.missed", "T9", "tractor_1", **data)
        self.farm.seq -= 1
        return outline, self.farm.event("task.missed", "T9", "tractor_1", **data)

    def test_a_large_event_whose_record_follows_is_no_alert(self):
        self.run_for(5)
        outline, whole = self.large_event()
        self.engine.observe(self.take(outline))
        self.run_for(3)                                 # the mirror needs a moment
        self.engine.observe(self.take(whole))
        self.run_for(60)
        self.assertEqual(self.alerts("dds.messages"), [])
        self.assertEqual(self.intake.status()["outlines"]["count"], 0)

    def test_a_large_event_already_stored_whole_is_no_alert(self):
        self.run_for(5)
        outline, whole = self.large_event()
        self.engine.observe(self.take(whole))
        self.engine.observe(self.take(outline))
        self.run_for(60)
        self.assertEqual(self.alerts("dds.messages"), [])

    def test_an_event_that_stays_an_outline_is_reported_as_that(self):
        self.run_for(5)
        outline, _ = self.large_event()
        self.engine.observe(self.take(outline))
        self.run_for(20)
        self.assertEqual(self.alerts("dds.messages"), [], "its record may still come")
        self.run_for(40)
        alert, = self.alerts("dds.messages")
        self.assertEqual((alert["title"], alert["rule_version"]),
                         ("The details of 1 event did not arrive", 2))
        self.assertIn("incomplete", alert["detail"])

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


def _document(entity):
    """The message inside an entity the broker's DDS module wrote."""
    attribute, = (v for k, v in entity.items() if k not in ("id", "type"))
    return json.loads(attribute["value"]["data"])


def _rounded(value):
    if isinstance(value, dict):
        return {k: _rounded(v) for k, v in value.items() if k not in (
            "coverage", "samples", "ms", "start_ms", "end_ms")}
    if isinstance(value, list):
        return [_rounded(v) for v in value]
    return round(value, 2) if isinstance(value, float) else value


if __name__ == "__main__":
    unittest.main()
