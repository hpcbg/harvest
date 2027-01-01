"""The history collector against a stand-in broker: delivery, outages, access."""
import http.client
import json
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from unittest import mock

from harvest_integrations.analytics import collector as module, rules, settings
from harvest_integrations.analytics.collector import (KEY_HEADER, SUBSCRIPTION_ID, SUBSCRIPTIONS,
                                                      BrokerWatch, Collector, Inbox, Receiver,
                                                      installation_key)
from harvest_integrations.analytics.store import HistoryStore
from harvest_integrations.fiware.client import ContextBrokerClient, ContextBrokerError, parts_of
from tests.support.fake_orion import FakeOrion
from tests.support.history import FakeFarm


def now_ms():
    return int(time.time() * 1000)


class CollectorCase(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "history.sqlite3"
        self.orion = FakeOrion()
        self.orion.start()
        self.addCleanup(self.orion.stop)
        self.mirror = ContextBrokerClient(self.orion.url)
        self.farm = FakeFarm(start_ms=now_ms() - 1000)
        self.part = None
        self.addCleanup(lambda: self.part and self.stop())
        self.start()

    def start(self, port=0):
        self.store = HistoryStore(self.path)
        self.key = installation_key(self.store)
        inbox = Inbox()
        self.collector = Collector(self.store, settings.Settings(), inbox=inbox)
        self.collector.engine = rules.Engine(self.store)
        self.receiver = Receiver(inbox, self.key)
        self.port = self.receiver.start("127.0.0.1", port)
        self.watch = BrokerWatch(ContextBrokerClient(self.orion.url, timeout_s=2), inbox,
                                 self.receiver, key=self.key,
                                 notify_url=f"http://127.0.0.1:{self.port}/notify")
        self.collector.receiver, self.collector.watch = self.receiver, self.watch
        self.part = True

    def stop(self):
        self.collector.heartbeat()
        self.receiver.stop()
        self.store.close()
        self.part = None

    def drain(self):
        while len(self.collector.inbox):
            self.collector.engine.observe(self.collector.process(self.collector.inbox.take(0)))

    def soc_rows(self):
        return self.store.db.execute(
            "SELECT ms, quality FROM samples JOIN series USING (series_id) WHERE metric = "
            "'tractor.soc_pct' AND asset_id = 'tractor_1' ORDER BY ms").fetchall()

    def cycle(self, seconds=2.0):
        self.mirror.upsert_entities(self.farm.entities())
        self.farm.tick(seconds)


class TestDelivery(CollectorCase):
    def test_notifications_reach_the_history(self):
        self.watch.step()
        self.cycle()
        self.drain()
        self.assertEqual([tuple(r) for r in self.soc_rows()], [(self.farm.started_ms, 0)])
        self.assertEqual(self.receiver.accepted, len(parts_of(self.farm.entities())))
        status = self.collector.status()
        self.assertEqual((status["mode"], status["subscription"]["state"]),
                         ("notifications", "active"))

    def test_a_new_history_is_seeded_with_what_the_broker_holds(self):
        self.cycle()
        self.mirror.upsert_entities([self.farm.event("task.assigned", "T1", "tractor_1")])
        self.watch.step()                               # nobody notified it of either
        self.drain()
        self.assertEqual(len(self.soc_rows()), 1)
        self.assertEqual(self.store.db.execute("SELECT COUNT(*) FROM events").fetchone()[0], 1)

    def test_the_same_subscriptions_however_often_it_starts(self):
        for _ in range(3):
            self.watch.step()
            port = self.port
            self.stop()
            self.start(port)
        self.watch.step()
        self.assertEqual(list(self.orion.subscriptions), list(SUBSCRIPTIONS))
        self.assertEqual(self.watch.created, 0)         # found the existing ones, and kept them

    def test_a_subscription_that_points_elsewhere_is_replaced(self):
        self.watch.step()
        self.orion.subscriptions[SUBSCRIPTION_ID]["notification"]["endpoint"]["uri"] = \
            "http://127.0.0.1:1/notify"
        self.watch.ensure_subscription()
        self.assertEqual(len(self.orion.subscriptions), len(SUBSCRIPTIONS))
        self.assertEqual(self.orion.subscriptions[SUBSCRIPTION_ID]["notification"]["endpoint"][
            "uri"], self.watch.notify_url)

    def test_two_histories_on_one_broker_are_named_not_only_suffered(self):
        """The ids are fixed, so that there is exactly one of each however often
        the collector starts.  A second collector on the same broker takes them
        away every time it looks, and the first takes them back (review, lower
        priority).  Which of the two is notified changes every few seconds; what
        is new is that both say why."""
        inbox = Inbox()
        other = BrokerWatch(ContextBrokerClient(self.orion.url, timeout_s=2), inbox,
                            Receiver(inbox, "another-key"), key="another-key",
                            notify_url="http://127.0.0.1:1/notify")
        self.watch.ensure_subscription()
        self.assertEqual(self.collector.status()["subscription"]["taken"], 0)
        for _ in range(3):
            other.ensure_subscription()
            self.watch.ensure_subscription()
        told = self.collector.status()["subscription"]
        self.assertEqual(told["taken"], 3 * len(SUBSCRIPTIONS))
        self.assertEqual(told["other_endpoint"], "http://127.0.0.1:1/notify")
        self.assertIsNotNone(told["taken_ms"])
        self.assertEqual(other.taken, 3 * len(SUBSCRIPTIONS))
        self.assertNotIn("another-key", json.dumps(told))

    def test_a_subscription_changed_in_another_way_is_no_second_history(self):
        self.watch.ensure_subscription()
        self.orion.subscriptions[SUBSCRIPTION_ID]["entities"] = [{"type": "Other"}]
        self.watch.ensure_subscription()
        told = self.collector.status()["subscription"]
        self.assertEqual((told["taken"], told["other_endpoint"]), (0, None))

    def test_a_paused_subscription_is_resumed(self):
        self.watch.step()
        port = self.port
        self.stop()
        for _ in range(4):                              # three failures pause it
            self.cycle()
        self.assertEqual(self.orion.subscriptions[SUBSCRIPTION_ID]["status"], "paused")
        self.start(port)
        self.watch.step()
        self.assertEqual(self.watch.resumed, 1)
        self.cycle()
        self.drain()
        self.assertGreaterEqual(len(self.soc_rows()), 2)

    def test_a_silent_subscription_is_replaced_by_polling(self):
        self.watch.step()
        with mock.patch.object(self.orion, "_notify"):
            for _ in range(3):
                self.cycle()
                self.watch.mirror.polled = float("-inf")
                self.watch.step()
            self.drain()
        self.assertTrue(self.watch.polling)
        self.assertEqual(self.collector.status()["mode"], "polling")
        self.assertEqual(len(self.soc_rows()), 3)
        self.assertTrue(all(q & 2 for _, q in self.soc_rows()))     # marked: read back

    def test_only_its_own_subscription_is_ever_written(self):
        self.watch.step()
        self.cycle()
        self.watch.mirror.polled = self.watch.dds.polled = float("-inf")
        self.watch.step()
        writes = [r for r in self.orion.requests if not r.startswith("GET")
                  and "upsert" not in r]                # the upserts are the test's own mirror
        self.assertEqual(writes, ["POST /ngsi-ld/v1/subscriptions"] * len(SUBSCRIPTIONS))


class TestOutages(CollectorCase):
    def test_a_broker_outage_is_a_gap_and_history_goes_on_after_it(self):
        self.watch.step()
        self.cycle()
        self.drain()
        port = self.orion.port
        self.orion.stop()
        self.watch._checked = float("-inf")
        self.watch.step()
        self.assertIs(self.watch.reachable, False)
        self.collector.heartbeat()
        gap = self.store.db.execute("SELECT * FROM gaps").fetchone()
        self.assertEqual((gap["reason"], gap["end_ms"]), ("broker_unreachable", None))
        self.orion.start(port)
        self.watch.step()
        self.collector.heartbeat()
        self.assertIsNotNone(self.store.db.execute("SELECT end_ms FROM gaps").fetchone()[0])
        self.cycle()
        self.drain()
        self.assertEqual(len(self.soc_rows()), 2)
        self.assertEqual(len(self.orion.subscriptions), len(SUBSCRIPTIONS))

    def test_a_broker_that_hangs_up_is_an_outage_not_a_crash(self):
        for failure in (http.client.RemoteDisconnected("closed"), TimeoutError("timed out"),
                        http.client.IncompleteRead(b""), ConnectionResetError()):
            with self.subTest(type(failure).__name__), \
                    mock.patch("urllib.request.urlopen", side_effect=failure):
                with self.assertRaises(ContextBrokerError):
                    self.watch.broker.version()
                self.watch._checked = float("-inf")
                self.watch.step()
                self.assertIs(self.watch.reachable, False)
                self.watch.reachable = True

    def test_time_without_a_collector_is_a_gap(self):
        self.watch.step()
        self.cycle()
        self.drain()
        self.collector.heartbeat()
        self.store.set_meta("collector_heartbeat_ms", now_ms() - 60_000)
        self.receiver.stop()
        self.store.close()
        self.start()
        gap = dict(self.store.db.execute("SELECT * FROM gaps").fetchone())
        self.assertEqual((gap["scope"], gap["reason"]), ("collector", "collector_stopped"))
        self.assertGreater(gap["end_ms"] - gap["start_ms"], 59_000)

    def test_a_device_that_stops_answering_has_a_gap_of_its_own(self):
        self.watch.step()
        self.cycle()
        self.farm.silent["charger_2"] = self.farm.started_ms
        self.cycle()
        self.farm.silent.clear()
        self.cycle()
        self.drain()
        gaps = [dict(r) for r in self.store.db.execute("SELECT * FROM gaps")]
        self.assertEqual([(g["asset_id"], g["reason"]) for g in gaps],
                         [("charger_2", "device_unreachable")])
        self.assertIsNotNone(gaps[0]["end_ms"])

    def test_a_disk_that_refuses_to_write_does_not_stop_the_collector(self):
        self.watch.step()
        self.cycle()
        batch = self.collector.inbox.take(0)
        with mock.patch.object(self.collector.ingestor, "apply",
                               side_effect=OSError(28, "No space left on device")), \
                mock.patch.object(self.collector._stop, "wait", return_value=False):
            self.collector.process(batch)
        self.assertEqual(self.collector.totals["batches_lost"], len(batch))
        self.assertIn("No space left", self.collector.status()["last_error"])
        self.cycle()
        self.drain()
        self.assertGreaterEqual(len(self.soc_rows()), 1)

    def test_a_flood_drops_the_oldest_and_says_so(self):
        inbox = Inbox(limit=3)
        for index in range(5):
            inbox.put("notification", index, [index])
        self.assertEqual((inbox.dropped, [b[1] for b in inbox.take(0)]), (2, [2, 3, 4]))


class TestRuns(CollectorCase):
    def test_a_closed_run_gets_its_summary_and_late_data_renew_it(self):
        self.watch.step()
        cycles = []
        for _ in range(5):
            cycles.append(self.farm.entities())
            self.farm.tick()
        self.farm.ms = now_ms()
        for cycle in (*cycles[:3], cycles[4], [self.farm.close()]):
            self.mirror.upsert_entities(cycle)
        self.drain()
        run_pk = self.store.run(self.farm.run_id)["run_pk"]
        self.assertTrue(self.collector.finalize(run_pk))

        def stored():
            return json.loads(self.store.db.execute(
                "SELECT body FROM summaries WHERE run_pk = ?", (run_pk,)).fetchone()[0])
        self.assertEqual(stored()["coverage"]["samples"], 4)
        self.assertEqual(self.store.run(self.farm.run_id)["finalized"], 1)
        self.mirror.upsert_entities(cycles[3])
        self.drain()
        self.assertEqual(self.store.run(self.farm.run_id)["finalized"], 0)
        self.collector.finalize(run_pk)
        self.assertEqual(stored()["coverage"]["samples"], 5)

    def test_figures_of_another_version_are_worked_out_again(self):
        """After an update of HARVEST: from the samples, for as long as they exist."""
        self.watch.step()
        for _ in range(5):
            self.cycle()
        self.mirror.upsert_entities([self.farm.close()])
        self.drain()
        run_pk = self.store.run(self.farm.run_id)["run_pk"]
        self.assertTrue(self.collector.finalize(run_pk))
        with self.store.transaction():
            self.store.db.execute("UPDATE summaries SET version = 0, body = '{}'")
            for start, body in ((1, '{"version": 0}'), (2, '{"version": 2}')):
                self.store.db.execute("INSERT INTO segments (run_pk, from_ms, to_ms, body) "
                                      "VALUES (?, ?, ?, ?)", (run_pk, start, start + 1, body))
        self.stop()
        self.start()
        self.assertEqual(self.store.db.execute("SELECT COUNT(*) FROM segments").fetchone()[0], 0)
        self.assertTrue(self.collector.finalize(run_pk))
        version, body = self.store.db.execute("SELECT version, body FROM summaries").fetchone()
        self.assertEqual(version, module.summary.SUMMARY_VERSION)
        self.assertIn("headline", json.loads(body))

    def test_a_run_that_was_never_closed_ends_when_the_next_one_speaks(self):
        self.watch.step()
        self.cycle()
        self.drain()
        with self.store.transaction():
            self.store.db.execute("UPDATE runs SET last_seen_ms = last_seen_ms - 3600000")
        self.collector.ingestor.forget()
        after = FakeFarm(start_ms=now_ms())
        self.mirror.upsert_entities(after.entities())
        self.drain()
        old = self.store.run(self.farm.run_id)
        self.assertEqual((old["state"], old["closed_reason"]), ("closed", "superseded"))
        self.assertEqual(self.store.run(after.run_id)["state"], "active")

    def test_delivered_numbers_that_never_came_are_counted_as_lost(self):
        self.watch.step()
        self.cycle()
        events = [self.farm.event("task.assigned", f"T{i}", "tractor_1") for i in range(4)]
        self.mirror.upsert_entities([events[0], events[1], events[3], self.farm.delivered(4)])
        self.drain()
        self.collector.count_events()
        self.assertEqual(self.collector.events_lost, 1)
        self.assertEqual(self.watch.watermarks, {self.farm.stream: 2})
        self.mirror.upsert_entities([events[2]])
        self.drain()
        self.collector.count_events()
        self.assertEqual(self.collector.events_lost, 0)

    def test_what_the_charging_policy_did_is_kept_and_leaves_no_hole(self):
        """Events are numbered at their source, so one that the history refuses
        is a missing number: an event reported as lost.  What the charging
        policy does (charging.py) stands between the task events of its run."""
        self.watch.step()
        self.cycle()
        why = "battery 10.9 % falls by 0.38 % a farm minute and reaches the return level"
        self.mirror.upsert_entities([
            self.farm.event("task.started", "T1", "tractor_1"),
            self.farm.event("charging.needs_charge", None, "tractor_1", reason=why),
            self.farm.event("charging.returning", "charger_1", "tractor_1", reason=why),
            self.farm.event("task.deferred", "T1"),
            self.farm.delivered(4)])
        self.drain()
        self.collector.count_events()
        self.assertEqual(self.collector.events_lost, 0)
        rows = [tuple(r) for r in self.store.db.execute(
            "SELECT kind, subject, tractor_id FROM events WHERE run_id = ? ORDER BY seq",
            (self.farm.run_id,))]
        self.assertEqual(rows, [("task.started", "T1", "tractor_1"),
                                ("charging.needs_charge", None, "tractor_1"),
                                ("charging.returning", "charger_1", "tractor_1"),
                                ("task.deferred", "T1", None)])
        kept = self.store.db.execute(
            "SELECT data FROM events WHERE kind = 'charging.returning'").fetchone()[0]
        self.assertIn(why, kept)
        # A kind of no known family is refused as before, and is then a known loss.
        self.mirror.upsert_entities([self.farm.event("weather.rain"), self.farm.delivered(5)])
        self.drain()
        self.collector.count_events()
        self.assertEqual(self.collector.events_lost, 1)


class TestAccess(CollectorCase):
    """The receiver believes the broker and nobody else."""

    def post(self, document, key=None, path="/notify", raw=None, **headers):
        body = raw if raw is not None else json.dumps(document).encode()
        request = urllib.request.Request(
            f"http://127.0.0.1:{self.port}{path}", data=body, method="POST",
            headers={"Content-Type": "application/json", KEY_HEADER: self.key if key is None
                     else key, **headers})
        try:
            with urllib.request.urlopen(request, timeout=5) as answer:
                return answer.status
        except urllib.error.HTTPError as exc:
            with exc:
                return exc.code

    def notification(self, entities, **change):
        return {"id": "urn:ngsi-ld:Notification:1", "type": "Notification",
                "subscriptionId": SUBSCRIPTION_ID, "data": entities, **change}

    def test_only_a_genuine_notification_is_accepted(self):
        good = self.notification(self.farm.entities())
        self.assertEqual(self.post(good), 200)
        self.assertEqual(self.post(good, key=""), 403)
        self.assertEqual(self.post(good, key="guess"), 403)
        self.assertEqual(self.post(good, **{"NGSILD-Tenant": "other"}), 403)
        self.assertEqual(self.post({**good, "subscriptionId": "urn:x"}), 403)
        self.assertEqual(self.post({**good, "type": "Command"}), 400)
        self.assertEqual(self.post(None, raw=b"{not json"), 400)
        self.assertEqual(self.post({**good, "data": {"a": 1}}), 400)
        self.assertEqual(self.post(good, path="/api/fleet/command"), 404)
        self.assertEqual(self.receiver.accepted, 1)
        self.assertEqual(sum(self.receiver.refused.values()), 8)

    def test_an_oversized_body_is_refused_unread(self):
        with mock.patch.object(module, "MAX_BODY_BYTES", 1000):
            self.assertEqual(self.post(self.notification(self.farm.entities())), 413)

    def test_a_forged_or_replayed_command_acts_on_nothing(self):
        """Even with the right key, a notification can only become history."""
        command = {"id": "urn:ngsi-ld:FarmCommand:queue", "type": "FarmCommand",
                   "command": {"type": "Property", "value": {
                       "type": "request_charge", "target_id": "tractor_1"}}}
        event = self.farm.event("task.completed", "T1", "tractor_1",
                                commands=[{"type": "request_charge", "target_id": "tractor_1"}])
        self.assertEqual(self.post(self.notification([command, event, event])), 200)
        self.assertEqual(self.post(self.notification([command, event])), 200)
        self.orion.requests.clear()
        self.drain()
        self.assertEqual(self.orion.requests, [])       # nothing was sent anywhere
        self.assertEqual(self.collector.rejected["entity_type"], 2)
        self.assertEqual(self.store.db.execute("SELECT COUNT(*) FROM events").fetchone()[0], 1)

    def test_the_key_stays_between_collector_and_broker(self):
        self.watch.step()
        self.collector.heartbeat()
        self.assertNotIn(self.key, json.dumps(self.collector.status()))
        self.assertEqual(self.key, installation_key(self.store))
        with urllib.request.urlopen(f"http://127.0.0.1:{self.port}/health", timeout=5) as answer:
            self.assertNotIn(self.key.encode(), answer.read())


class TestService(CollectorCase):
    def test_the_whole_loop_runs_and_stops(self):
        worker = threading.Thread(target=self.collector.run)
        broker = threading.Thread(target=self.watch.run)
        for thread in (worker, broker):
            thread.start()
        deadline = time.monotonic() + 10
        while not self.orion.subscriptions and time.monotonic() < deadline:
            time.sleep(0.02)
        self.cycle()
        while not self.collector.totals["stored"] and time.monotonic() < deadline:
            time.sleep(0.02)
        self.collector.stop()
        self.watch.stop()
        for thread in (worker, broker):
            thread.join(10)
            self.assertFalse(thread.is_alive())
        self.assertGreater(self.collector.totals["stored"], 20)


if __name__ == "__main__":
    unittest.main()
