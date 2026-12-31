"""The messages HARVEST sends over DDS, and what the broker makes of them."""
import copy
import json
import math
import unittest

from harvest_integrations.analytics import catalog
from harvest_integrations.dds import manifest, observations, sandbox, values
from harvest_integrations.dds.observations import Producer, Refused
from tests.support.history import FakeFarm

KEY = "0123456789abcdef-test-only"


def prop(value):
    return {"type": "Property", "value": value}


def held(data, stamp=None, kind="Float32_", participant="01.0f.aa"):
    """An attribute as Orion-LD holds it after a message."""
    return {"type": "Property", "value": {"data": data}, "participantId": prop(participant),
            "ddsDataType": prop(f"std_msgs::msg::dds_::{kind}"), "publishedAt": prop(stamp)}


NOW = 1_798_710_276_605                 # ms


def low32(ms):
    bits = int(ms * 1_000_000) & 0xFFFFFFFF
    return bits - (1 << 32) if bits >= 1 << 31 else bits


class TestValues(unittest.TestCase):
    def test_what_is_no_sample(self):
        self.assertEqual(values.state(None), values.MISSING)
        self.assertEqual(values.state(prop("uninitialized")), values.UNINITIALIZED)
        self.assertEqual(values.state({**prop("uninitialized"), "ddsTypeName": prop("Float32_")}),
                         values.UNTYPED)
        self.assertEqual(values.state(held("too big string", kind="String_")), values.OVERSIZED)
        self.assertEqual(values.state(prop(5.0)), values.MISSING, "that came over HTTP, not DDS")
        for found in (None, prop("uninitialized"), held("too big string"), prop(5.0)):
            self.assertIsNone(values.read(found))

    def test_zero_false_and_the_empty_word_are_values(self):
        for data in (0, 0.0, False, ""):
            self.assertEqual(values.read(held(data)).data, data)
            self.assertEqual(values.state(held(data)), values.REAL)

    def test_a_float32_is_the_number_that_was_sent(self):
        self.assertEqual(values.read(held(5.400000095)).data, 5.4)
        self.assertEqual(values.read(held(0.18999999762)).data, 0.19)
        self.assertEqual(values.read(held(5.400000095, kind="Float64_")).data, 5.400000095)

    def test_a_notification_tells_the_time_in_full(self):
        sample = values.read(held(1.0, NOW * 100 + 37))
        self.assertEqual((sample.published_ms, sample.stamp), (NOW, NOW * 100 + 37))

    def test_a_query_does_not_and_yesterday_is_not_taken_for_now(self):
        day = 86_400_000
        for age in (0, 3_000, 5_000, day, 30 * day):
            sample = values.read(held(1.0, low32(NOW - age)))
            self.assertIsNone(sample.published_ms, f"{age} ms ago")

    def test_a_message_known_to_be_recent_can_be_dated(self):
        for age in (1, 900, 3_900):
            sample = values.read(held(1.0, low32(NOW - age)))
            self.assertAlmostEqual(values.recent_ms(sample.low, NOW), NOW - age, delta=1)

    def test_one_message_told_in_both_ways_is_recognised(self):
        full, low = held(1.0, NOW * 100), held(1.0, low32(NOW))
        self.assertTrue(values.same(full, low) and values.same(low, full) and values.same(low, low))
        self.assertFalse(values.same(held(1.0, low32(NOW + 1)), full), "the same value, sent again")
        self.assertFalse(values.same(held(1.0, NOW * 100, participant="01.0f.bb"), full))
        self.assertFalse(values.same(full, None))

    def test_a_document_is_an_object(self):
        self.assertEqual(values.document('{"a":1}'), {"a": 1})
        for text in ("[1]", "x", "", None, 5, "[" * 100_000):
            self.assertIsNone(values.document(text))


class ProducerCase(unittest.TestCase):
    def setUp(self):
        self.farm = FakeFarm()
        self.producer = Producer(stream="stream-0001", now=lambda: self.farm.ms / 1000.0 + 0.05)

    def messages(self, entities=None):
        out = self.producer.observations(
            self.farm.entities() if entities is None else entities, self.farm.run)
        return {topic: json.loads(text) for topic, text in out}


class TestProducer(ProducerCase):
    def test_every_reading_of_the_mirror_and_its_very_values(self):
        entities, sent = self.farm.entities(), self.messages()
        told = {(r["asset"], name): (round(r["observed_at"] * 1000), value)
                for doc in sent.values() for r in doc["readings"] for name, value in r["metrics"].items()}
        count = 0
        for entity in entities:
            kind, local = entity["type"], entity["id"].split(":", 3)[3]
            for metric in catalog.BY_ENTITY.get(kind, ()):
                name, _, key = metric.attribute.partition(".")
                if name not in entity or metric.name.startswith(("integration.", "telemetry.")):
                    continue
                value = entity[name]["value"].get(key) if key else entity[name]["value"]
                if value is None:
                    continue
                count += 1
                self.assertEqual(told[(catalog.asset_of(kind, local), metric.name)],
                                 (self.farm.ms, value), metric.name)
        self.assertEqual(len(told), count)
        self.assertGreater(count, 50)

    def test_only_topics_of_the_manifest(self):
        known = {row.topic for row in manifest.expand(manifest.DEFAULT_FLEET)}
        self.assertLessEqual(set(self.messages()), known)

    def test_numbers_without_holes_per_topic_and_a_run_and_a_clock(self):
        for number in (1, 2, 3):
            doc = self.messages()["/harvest/grid/observation"]
            self.assertEqual((doc["seq"], doc["stream"], doc["run_id"], doc["farm_min"]),
                             (number, "stream-0001", self.farm.run_id, self.farm.farm))
            self.farm.tick()

    def test_a_reading_goes_out_once(self):
        self.messages()
        self.assertEqual(self.messages(), {}, "nothing was read since")
        self.farm.tick()
        self.assertIn("/harvest/grid/observation", self.messages())

    def test_an_unchanged_value_that_was_read_again_goes_out_again(self):
        self.messages()
        self.farm.ms += 1000                    # read again, same values
        reading = self.messages()["/harvest/tractors/tractor_1/observation"]["readings"][0]
        self.assertEqual(reading["metrics"]["tractor.soc_pct"], 50.0)

    def test_zero_goes_out(self):
        self.farm.draw_kw = self.farm.pv_kw = 0.0
        metrics = self.messages()["/harvest/grid/observation"]["readings"][0]["metrics"]
        self.assertEqual((metrics["grid.draw_kw"], metrics["grid.pv_kw"]), (0.0, 0.0))

    def test_a_dead_device_is_reported_once_and_its_values_are_not_repeated(self):
        topic = "/harvest/chargers/charger_1/observation"
        self.messages()
        self.farm.silent["charger_1"] = self.farm.ms
        self.farm.tick()
        reading = self.messages()[topic]["readings"][0]
        self.assertEqual((reading["reachable"], reading["metrics"]), (False, {}))
        self.farm.tick()
        self.assertNotIn(topic, self.messages())
        del self.farm.silent["charger_1"]
        self.farm.tick()
        self.assertTrue(self.messages()[topic]["readings"][0]["reachable"])

    def test_between_farm_days_readings_name_no_run(self):
        self.farm.state = "held"
        doc = self.messages()["/harvest/grid/observation"]
        self.assertEqual((doc["run_id"], "farm_min" in doc), (None, False))

    def test_what_is_not_a_number_is_left_out(self):
        self.farm.draw_kw = math.nan
        metrics = self.messages()["/harvest/grid/observation"]["readings"][0]["metrics"]
        self.assertNotIn("grid.draw_kw", metrics)
        self.assertIn("grid.cap_kw", metrics)

    def test_a_real_tractors_telemetry_is_left_to_its_own_path(self):
        entities = self.farm.entities()
        for entity in entities:
            if entity["type"] == "ElectricTractor":
                entity["dataSource"] = prop("telemetry")
        readings = self.messages(entities)["/harvest/tractors/tractor_1/observation"]["readings"]
        self.assertFalse([r for r in readings if "tractor.soc_pct" in r["metrics"]])


class TestSize(ProducerCase):
    def load(self, number, name="x"):
        return {"id": f"urn:ngsi-ld:EnergyConsumer:{name}{number}", "type": "EnergyConsumer",
                "powerKw": {**prop(1.0), "observedAt": "2026-06-01T08:00:00Z"},
                "shed": {**prop(False), "observedAt": "2026-06-01T08:00:00Z"}}

    def test_many_readings_are_split_and_none_is_lost(self):
        out = self.producer.observations([self.load(i) for i in range(400)], self.farm.run)
        self.assertGreater(len(out), 1)
        self.assertTrue(all(observations.wire_bytes(text) <= manifest.MAX_TEXT for _, text in out))
        documents = [json.loads(text) for _, text in out]
        self.assertEqual([d["seq"] for d in documents], list(range(1, len(out) + 1)))
        self.assertEqual(len({r["asset"] for d in documents for r in d["readings"]}), 400)

    def test_one_reading_too_large_is_withheld_under_a_number_of_its_own(self):
        entities = self.farm.entities()
        board = next(e for e in entities if e["type"] == "TractorMotion")
        board["activity"]["value"] = "x" * 20_000
        sent = self.messages(entities)["/harvest/tractors/tractor_1/observation"]
        # The tractor's battery and its motion are two readings: the second is gone.
        self.assertEqual(self.producer.oversized, 1)
        everything = self.producer.sent["/harvest/tractors/tractor_1/observation"]
        self.assertEqual(everything, 2)
        self.assertEqual(sent["withheld"]["reason"], "too_large")
        self.assertGreater(sent["withheld"]["bytes"], 20_000)
        self.assertEqual((sent["withheld"]["limit"], sent["withheld"]["assets"], sent["readings"]),
                         (manifest.MAX_TEXT, ["tractor_1"], []))

    def test_quotes_count_twice_because_the_broker_escapes_them(self):
        self.assertEqual(observations.wire_bytes('{"a":"\u00e9"}'), len('"{\\"a\\":\\"\u00e9\\"}"'.encode()))

    def test_a_large_farm_keeps_its_identity(self):
        run = {**self.farm.run, "config": {"tractors": ["t" * 100] * 300}}
        topic, text = self.producer.run_message(run, 1.0)
        document = json.loads(text)
        self.assertEqual(document["withheld"]["parts"], ["config"])
        self.assertEqual(document["run"]["run_id"], self.farm.run_id)
        self.assertNotIn("config", document["run"])

    def test_an_event_keeps_its_number_without_its_details(self):
        event = {"event_id": "s-1", "stream_id": "s", "seq": 1, "kind": "run.closed", "ts": 1.0,
                 "run_id": self.farm.run_id, "data": {"final": "x" * 20_000}}
        document = json.loads(self.producer.event_message(event)[1])
        self.assertEqual((document["event"]["event_id"], "data" in document["event"]), ("s-1", False))
        self.assertEqual(document["withheld"]["parts"], ["data"])


class TestRunMessage(ProducerCase):
    def test_on_every_change_and_every_ten_seconds(self):
        self.assertIsNotNone(self.producer.run_message(self.farm.run, 1.0))
        self.farm.tick(2)
        self.assertIsNone(self.producer.run_message(self.farm.run, 1.0), "only its clock moved")
        self.farm.tick(9)
        self.assertIsNotNone(self.producer.run_message(self.farm.run, 1.0))
        self.farm.state = "held"
        self.assertIsNotNone(self.producer.run_message(self.farm.run, 1.0))
        self.assertIsNone(self.producer.run_message(None, 1.0))


class TestParsing(ProducerCase):
    def setUp(self):
        super().setUp()
        self.good = self.messages()["/harvest/tractors/tractor_1/observation"]

    def parse(self, **change):
        document = {**copy.deepcopy(self.good), **change}
        return observations.parse_observation(document, manifest.TRACTOR, "tractor_1")

    def test_there_and_back(self):
        message = self.parse()
        self.assertEqual((message.stream, message.seq, message.run_id),
                         ("stream-0001", 1, self.farm.run_id))
        self.assertEqual({r.observed_ms for r in message.readings}, {self.farm.ms})

    def test_what_is_refused_and_why(self):
        reading = self.good["readings"][0]
        cases = {
            "dds_schema": {"schema": "other/1"}, "dds_stream": {"stream": "no spaces"},
            "dds_time": {"sent_at": "now"}, "run_id": {"run_id": "../x"},
            "dds_readings": {"readings": "x"},
            "dds_asset": {"readings": [{**reading, "asset": "tractor_2"}]},
            "dds_metric": {"readings": [{**reading, "metrics": {"grid.draw_kw": 1.0}}]},
            "no_observation_time": {"readings": [{**reading, "observed_at": None}]},
        }
        for reason, change in cases.items():
            with self.subTest(reason), self.assertRaises(Refused) as caught:
                self.parse(**change)
            self.assertEqual(caught.exception.args[0], reason)

    def test_numbers_that_no_database_could_hold(self):
        for seq in (0, -1, True, 1.5, 1 << 60, 10 ** 400):
            with self.subTest(seq), self.assertRaises(Refused):
                self.parse(seq=seq)
        for sent in (1e300, -1, 4e11):
            with self.subTest(sent), self.assertRaises(Refused):
                self.parse(sent_at=sent)


class TestSandbox(unittest.TestCase):
    def setUp(self):
        self.now = 1_000_000.0
        self.desk = sandbox.Desk(KEY, now=lambda: self.now)
        self.now += 10

    def order(self, action="lamp_on", **more):
        return sandbox.command(KEY, action, now=more.pop("now", self.now), **more)

    def send(self, order):
        return self.desk.receive(json.dumps(order))

    def test_carried_out_once_and_acknowledged_by_id(self):
        order = self.order()
        ack = self.send(order)
        self.assertEqual((ack["command_id"], ack["result"], ack["lamp"], ack["lamp_switched"]),
                         (order["command_id"], "executed", "on", 1))

    def test_the_same_id_is_never_carried_out_again(self):
        order = self.order(command_id="command-0001")
        first = self.send(order)
        for number in (2, 3):
            self.now += 1
            again = self.send(order)
            self.assertEqual((again["result"], again["deliveries"], again["executed_at"]),
                             ("duplicate", number, first["executed_at"]))
        signed_anew = self.order(command_id="command-0001")
        self.assertEqual(self.send(signed_anew)["result"], "duplicate")
        self.assertEqual(self.desk.lamp.switched, 1)

    def test_an_old_id_with_another_action_is_refused(self):
        self.send(self.order(command_id="command-0001"))
        ack = self.send(self.order("lamp_off", command_id="command-0001"))
        self.assertEqual((ack["result"], ack["reason"], self.desk.lamp.on),
                         ("refused", "id_used_before", True))

    def test_the_time_identifies_nothing(self):
        """Two commands of the same instant are two commands."""
        for action in ("lamp_on", "lamp_off"):
            self.assertEqual(self.send(self.order(action))["result"], "executed")
        self.assertEqual(self.desk.lamp.switched, 2)

    def test_without_the_key_nothing_happens(self):
        forged = sandbox.command("another-key-0123456789", "lamp_on", now=self.now)
        changed = {**self.order(), "action": "lamp_off"}
        for order in (forged, changed, {**self.order(), "signature": None}):
            ack = self.send(order)
            self.assertEqual((ack["result"], ack["reason"]), ("refused", "not_authorized"))
        self.assertEqual(self.desk.lamp.switched, 0)

    def test_old_and_future_commands(self):
        order = self.order()
        self.now += 100
        self.assertEqual(self.send(order)["reason"], "expired")
        self.assertEqual(self.send(self.order(now=self.now + 60))["reason"], "issued_in_the_future")
        self.assertEqual(self.send(self.order("open_the_gate"))["reason"], "unknown_action")

    def test_a_restarted_node_refuses_what_it_may_have_done_before(self):
        order = self.order()
        self.assertEqual(self.send(order)["result"], "executed")
        self.now += 1
        reborn = sandbox.Desk(KEY, now=lambda: self.now)
        self.assertEqual(reborn.receive(json.dumps(order))["reason"], "issued_before_start")
        self.assertEqual(reborn.lamp.switched, 0)

    def test_what_is_no_command_gets_no_answer(self):
        for text in ("uninitialized", "", "{}", None, 5, "[" * 100_000,
                     json.dumps({"schema": sandbox.COMMAND_SCHEMA, "command_id": "x"})):
            self.assertIsNone(self.desk.receive(text))

    def test_a_weak_key_is_no_key(self):
        with self.assertRaises(ValueError):
            sandbox.Desk("short")


if __name__ == "__main__":
    unittest.main()
