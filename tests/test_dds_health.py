"""Broker, mapping, types, samples, history: which link holds, and which does not.

A stand-in broker with the DDS behaviour that was measured on Orion-LD; the
collector, its HTTP receiver and the database are the real ones.
"""
import tempfile
import threading
import time
import unittest
from pathlib import Path

from harvest_integrations.analytics import settings
from harvest_integrations.analytics.collector import (DDS_SUBSCRIPTION_ID,
                                                      DDS_VALUES_SUBSCRIPTION_ID, BrokerWatch,
                                                      Collector, Inbox, Receiver, installation_key)
from harvest_integrations.analytics.store import HistoryStore
from harvest_integrations.dds import health, mapping
from harvest_integrations.dds.manifest import Fleet
from harvest_integrations.fiware.client import ContextBrokerClient
from tests.support.dds import FLEET, Wire, mapped
from tests.support.fake_orion import FakeOrion
from tests.support.history import FakeFarm

TOPICS = mapped()


def now_ms():
    return int(time.time() * 1000)


class HealthCase(unittest.TestCase):
    mapping = TOPICS

    def setUp(self):
        self.orion = FakeOrion(mapping=self.mapping)
        self.addCleanup(self.orion.stop)
        self.broker = ContextBrokerClient(self.orion.start(), timeout_s=1)
        self.farm = FakeFarm(period_s=1.0, start_ms=now_ms())
        self.wire = Wire(self.farm)
        self.memory = health.Memory()

    def publish(self, *, companions=True):
        """One cycle of HARVEST's node reaches the broker."""
        before = len(self.wire.log)
        self.wire.cycle()
        for topic, text, at in self.wire.log[before:]:
            self.orion.publish(topic, text, at_ms=at)
        if companions:
            self.orion.publish("/harvest/grid/draw_kw", self.farm.draw_kw, at_ms=self.farm.ms + 20,
                               message="Float32_")

    def report(self, **more):
        return health.document(self.broker, TOPICS, memory=self.memory,
                               now_ms=more.pop("now_ms", self.farm.ms + 200), **more)

    def link(self, report, name):
        return next(link["ok"] for link in report["links"] if link["name"] == name)


class TestChain(HealthCase):
    def test_nothing_was_published_yet(self):
        report = self.report()
        self.assertEqual((report["state"], self.link(report, "broker"),
                          self.link(report, "mapping"), self.link(report, "samples")),
                         ("no_sample", True, True, None))
        self.assertIsNone(report["newest_ms"])
        self.assertIn("ROS_DOMAIN_ID", report["next_action"])

    def test_messages_arrive_and_are_recorded(self):
        self.publish()
        self.assertEqual(self.report()["state"], "arriving")
        recorder = {"received_ms": self.farm.ms + 50, "stored_ms": self.farm.ms + 50,
                    "recording": True}
        report = self.report(recorder=recorder)
        self.assertEqual((report["state"], self.link(report, "history")), ("recorded", True))
        old = {**recorder, "received_ms": self.farm.ms - 60_000, "stored_ms": self.farm.ms - 60_000}
        report = self.report(recorder=old)
        self.assertEqual((report["state"], self.link(report, "history")), ("not_recorded", False))

    def test_values_that_are_stored_do_not_stand_for_the_farm_day(self):
        """Review finding 8.  The documents stopped reaching the history; the
        plain values are then kept as a recording of their own, every second.
        "Something was stored" said nothing about the farm day."""
        self.publish()
        recorder = {"received_ms": self.farm.ms + 50, "stored_ms": self.farm.ms + 50,
                    "recording": True, "updated_ms": self.farm.ms + 100, "runs": [
                        {"run_id": self.farm.run_id, "form": "documents",
                         "stored_ms": self.farm.ms - 60_000},
                        {"run_id": "ros2-2026-06-01", "form": "values",
                         "stored_ms": self.farm.ms + 50}]}
        report = self.report(recorder=recorder)
        self.assertEqual((report["state"], self.link(report, "history")), ("not_recorded", False))
        recorder["runs"][0]["stored_ms"] = self.farm.ms + 50
        self.assertEqual(self.report(recorder=recorder)["state"], "recorded")
        # Values alone, and no farm day: they are what is recorded.
        del recorder["runs"][0]
        self.assertEqual(self.report(recorder=recorder)["state"], "recorded")

    def test_a_dead_publisher_is_never_fresh_although_its_values_stay(self):
        self.publish()
        self.assertEqual(self.report()["state"], "arriving")
        for later in (13_000, 60_000, 4_295_000, 86_400_000):
            report = self.report(now_ms=self.farm.ms + later)
            self.assertEqual((report["state"], self.link(report, "samples")), ("stale", False),
                             f"{later / 1000:.0f} s after its last message")
            self.assertEqual(report["newest_ms"], self.farm.ms + 20)

    def test_a_value_of_unknown_age_does_not_count_as_arriving(self):
        self.orion.publish("/harvest/grid/draw_kw", 5.0, at_ms=self.farm.ms - 86_400_000,
                           message="Float32_")
        report = self.report()
        self.assertEqual(self.link(report, "samples"), False)
        self.assertNotIn(report["state"], ("arriving", "recorded"))
        # Seen to change between two looks: that is a message.
        self.orion.publish("/harvest/grid/draw_kw", 6.0, at_ms=self.farm.ms + 900,
                           message="Float32_")
        self.assertEqual(self.report(now_ms=self.farm.ms + 1000)["state"], "arriving")

    def test_a_publisher_without_type_information(self):
        """Plain Jazzy: the topic is matched, its data cannot be decoded."""
        for entity in self.orion.entities.values():
            for name, found in entity.items():
                if isinstance(found, dict) and found.get("value") == "uninitialized":
                    found["ddsTypeName"] = {"type": "Property", "value": "std_msgs::msg::dds_::String_"}
        report = self.report()
        self.assertEqual((report["state"], self.link(report, "types"), self.link(report, "samples")),
                         ("no_type_information", False, None))
        self.assertIn("Vulcanexus", report["next_action"])

    def test_a_broker_with_another_mapping(self):
        other = mapping.topics_of(Fleet(("tractor_9",), ("charger_1",)))
        report = health.document(self.broker, other, memory=self.memory)
        self.assertEqual((report["state"], self.link(report, "mapping")), ("mapping_differs", False))

    def test_no_broker(self):
        self.orion.stop()
        report = self.report()
        self.assertEqual((report["state"], self.link(report, "broker"),
                          self.link(report, "samples")), ("broker_unreachable", False, None))

    def test_switched_off_is_no_fault(self):
        report = self.report(wanted=False)
        self.assertEqual(report["state"], "off")

    def test_what_was_sent_before_the_stop_says_nothing_about_now(self):
        self.publish()
        self.assertEqual(self.report(wanted=False)["state"], "arriving")
        stopped = self.farm.ms + 100
        report = self.report(wanted=False, stopped_ms=stopped)
        self.assertEqual((report["state"], self.link(report, "samples")), ("off", False))
        # A program of somebody else goes on publishing: that is no silence.
        self.orion.publish("/harvest/grid/draw_kw", 6.0, at_ms=stopped + 3000, message="Float32_")
        self.assertEqual(self.report(wanted=False, stopped_ms=stopped, now_ms=stopped + 3500)
                         ["state"], "arriving")


class TestWithoutDds(HealthCase):
    mapping = None

    def test_a_broker_that_was_started_without_dds(self):
        report = self.report()
        self.assertEqual((report["state"], self.link(report, "broker"),
                          self.link(report, "mapping")), ("dds_not_enabled", True, False))


class TestCollector(HealthCase):
    """The same, with the history collector behind the broker."""

    def setUp(self):
        super().setUp()
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "history.sqlite3"
        self.port = 0
        self.start()
        self.addCleanup(self.stop)

    def start(self):
        self.store = HistoryStore(self.path)
        key, inbox = installation_key(self.store), Inbox()
        self.collector = Collector(self.store, settings.Settings(), inbox=inbox)
        self.receiver = Receiver(inbox, key)
        self.port = self.receiver.start("127.0.0.1", self.port)
        self.watch = BrokerWatch(self.broker, inbox, self.receiver, key=key,
                                 notify_url=f"http://127.0.0.1:{self.port}/notify")
        self.collector.receiver, self.collector.watch = self.receiver, self.watch
        self.watch.step()

    def stop(self):
        self.receiver.stop()
        self.store.close()

    def drain(self):
        while len(self.collector.inbox):
            self.collector.process(self.collector.inbox.take(0))

    def draws(self):
        return [tuple(r) for r in self.store.db.execute(
            "SELECT ms, value, source > 0 FROM samples JOIN series USING (series_id) "
            "WHERE metric = 'grid.draw_kw' ORDER BY ms")]

    def second(self, **more):
        self.publish(**more)
        self.farm.tick()

    # -- one of two ways fails (review finding 8) ---------------------------------
    def notified_except(self, dropped):
        """From now on the broker tells nothing of what ``dropped(subscription,
        entity)`` names; everything else is notified as before."""
        notify = self.orion._notify

        def some(subscription, stored, changed=None):
            if not dropped(subscription["id"], stored[0]):
                notify(subscription, stored, changed=changed)
        self.orion._notify = some
        self.addCleanup(setattr, self.orion, "_notify", notify)

    def a_second_later(self):
        """For the broker thread a second has passed; it looks again."""
        for channel in (self.watch.mirror, self.watch.dds, self.watch.dds_values):
            channel.polled -= 1.0
        self.watch.step()
        self.drain()

    def recorder(self):
        """The collector's account in the farm's time.  The farm of these tests
        runs a second per message, ahead of the clock on the wall."""
        ahead = self.farm.ms - now_ms()

        def moved(found, name=None):
            if isinstance(found, dict):
                return {key: moved(value, key) for key, value in found.items()}
            if isinstance(found, list):
                return [moved(value, name) for value in found]
            shifted = name in ("received_ms", "stored_ms", "updated_ms", "polling_since_ms")
            return found + ahead if shifted and isinstance(found, int) else found
        return moved(self.collector.status()["dds"])

    def test_documents_that_are_no_longer_notified_are_read_back_on_their_own(self):
        """The plain values went on being notified, which passed for both: the
        documents, of which the history is made, were read twice a minute."""
        for _ in range(3):
            self.second()
        self.drain()
        self.notified_except(lambda subscription, _entity: subscription == DDS_SUBSCRIPTION_ID)
        self.receiver.last_by[DDS_SUBSCRIPTION_ID] = now_ms() - 60_000
        for _ in range(6):
            self.second()
            self.a_second_later()
        self.assertEqual((self.watch.dds.polling, self.watch.dds_values.polling), (True, False))
        self.assertEqual(len(self.draws()), 9, "each of them, read back at the publisher's pace")
        status = self.collector.status()["dds"]
        self.assertEqual({name: form["mode"] for name, form in status["forms"].items()},
                         {"documents": "polling", "values": "notifications"})
        self.assertEqual(status["mode"], "polling")
        missing = self.store.db.execute("SELECT SUM(missing) FROM sources").fetchone()[0]
        self.assertEqual(missing, 0)

    def test_health_says_which_of_the_two_ways_is_only_read_back(self):
        for _ in range(3):
            self.second()
        self.drain()
        self.assertEqual(self.report(recorder=self.recorder())["state"], "recorded")
        self.notified_except(lambda subscription, _entity: subscription == DDS_SUBSCRIPTION_ID)
        self.receiver.last_by[DDS_SUBSCRIPTION_ID] = now_ms() - 60_000
        for _ in range(4):
            self.second()
            self.a_second_later()
        # A moment without notifications is no finding: a collector that has
        # just started reads back first as well.
        self.assertEqual(self.report(recorder=self.recorder())["state"], "recorded")
        self.watch.dds.polling_since_ms -= 60_000
        report = self.report(recorder=self.recorder())
        self.assertEqual((report["state"], self.link(report, "samples"),
                          self.link(report, "history")), ("degraded", True, True))
        self.assertIn("documents", report["message"])
        self.assertNotIn("plain values", report["message"])
        self.assertTrue(report["next_action"])

    def test_one_topic_that_does_not_reach_the_history_is_named(self):
        """Messages arrive on every topic, and all but one are stored: the newest
        on any topic passed for all of them."""
        for _ in range(3):
            self.second()
        self.drain()
        self.assertEqual(self.report(recorder=self.recorder())["behind"], [])
        self.notified_except(lambda subscription, entity: subscription == DDS_SUBSCRIPTION_ID
                             and entity["id"].endswith("RosTractorTelemetry:tractor_2"))
        for _ in range(20):
            self.second()
        self.drain()
        report = self.report(recorder=self.recorder())
        self.assertEqual([row["topic"] for row in report["behind"]],
                         ["/harvest/tractors/tractor_2/observation"])
        self.assertGreaterEqual(report["behind"][0]["behind_s"], 19.0)
        self.assertEqual(report["state"], "degraded")
        self.assertIn("/harvest/tractors/tractor_2/observation", report["message"])
        # Read back, it is in the history again, and the loss has its size.
        self.watch.poll(self.watch.dds)
        self.drain()
        report = self.report(recorder=self.recorder())
        self.assertEqual((report["state"], report["behind"]), ("recorded", []))
        lost = self.store.db.execute(
            "SELECT missing FROM sources WHERE topic = '/harvest/tractors/tractor_2/observation'"
        ).fetchone()[0]
        self.assertEqual(lost, 19)

    def test_from_the_broker_into_the_history_without_any_mirror(self):
        for kw in (4.0, 0.0, 9.5):
            self.farm.draw_kw = kw
            self.second()
        self.drain()
        self.assertEqual([(value, dds) for _, value, dds in self.draws()],
                         [(4.0, 1), (0.0, 1), (9.5, 1)])
        self.assertFalse([r for r in self.orion.requests if "upsert" in r])
        self.assertEqual(self.orion.crashed, 0)
        status = self.collector.status()["dds"]
        self.assertTrue(status["recording"])
        self.assertEqual(status["mode"], "notifications")
        report = self.report(recorder={**status, "stored_ms": self.farm.ms - 500,
                                       "received_ms": self.farm.ms - 500})
        self.assertEqual(report["state"], "recorded")

    def test_each_subscription_watches_its_own_attributes(self):
        subscriptions = self.orion.subscriptions
        for sub_id in (DDS_SUBSCRIPTION_ID, DDS_VALUES_SUBSCRIPTION_ID):
            found = subscriptions[sub_id]
            self.assertTrue(found["watchedAttributes"])
            self.assertEqual(found["watchedAttributes"], found["notification"]["attributes"],
                             "a notification must not drag the whole entity along")

    def test_silent_notifications_are_replaced_by_polling_and_losses_are_counted(self):
        self.second()
        self.drain()
        notify, self.orion._notify = self.orion._notify, lambda *a, **k: None
        self.receiver.last_by.clear()
        for _ in range(4):
            self.second()
            self.second()                           # two messages between two polls
            self.watch.dds.polled = float("-inf")
            self.watch.step()
        self.orion._notify = notify
        self.drain()
        self.assertTrue(self.watch.dds.polling)
        status = self.collector.status()["dds"]
        self.assertEqual(status["mode"], "polling")
        self.assertEqual(len(self.draws()), 5, "the last value of each pair")
        lost = self.store.db.execute(
            "SELECT missing FROM sources WHERE topic = '/harvest/grid/observation'").fetchone()[0]
        self.assertEqual(lost, 4, "the broker keeps the last value only")

    def test_a_restarted_broker_delivers_again_and_nothing_is_there_twice(self):
        for _ in range(5):
            self.second()
        self.orion.stop()
        self.orion.start(self.orion.port)
        for topic, text, at in list(self.wire.log):     # TRANSIENT_LOCAL: all of them, again
            self.orion.publish(topic, text, at_ms=at)
        self.second()
        self.drain()
        self.assertEqual(len(self.draws()), 6)
        gaps = self.store.db.execute("SELECT COUNT(*) FROM gaps WHERE scope = 'dds'").fetchone()[0]
        self.assertEqual(gaps, 0)

    def test_a_collector_that_was_away_knows_exactly_what_it_missed(self):
        for _ in range(3):
            self.second()
        self.drain()
        self.stop()
        for _ in range(4):
            self.second()
        self.start()                                    # reads the last message back
        self.second()
        self.drain()
        lost = self.store.db.execute(
            "SELECT missing FROM sources WHERE topic = '/harvest/grid/observation'").fetchone()[0]
        self.assertEqual((len(self.draws()), lost), (5, 3))

    def test_what_a_notification_says_moves_nothing(self):
        """Not even a forged one with the right key: there is nothing to call."""
        threads = threading.active_count()
        self.second()
        self.drain()
        self.assertFalse([r for r in self.orion.requests if r.startswith(("PATCH", "DELETE"))])
        self.assertLessEqual(threading.active_count(), threads + 1)

    def test_the_sandbox_is_not_history(self):
        orion = FakeOrion(mapping=mapped(sandbox=True))
        self.addCleanup(orion.stop)
        kinds = {e["type"] for s in self.orion.subscriptions.values() for e in s["entities"]}
        self.assertTrue({e["type"] for e in orion.entities.values()} - kinds
                        >= {"RosSandboxCommand", "RosSandboxAck"})


class TestMemory(unittest.TestCase):
    def test_fleet_of_the_tests_is_a_valid_mapping(self):
        self.assertEqual(len(TOPICS), len(mapping.topics_of(FLEET)))


if __name__ == "__main__":
    unittest.main()
