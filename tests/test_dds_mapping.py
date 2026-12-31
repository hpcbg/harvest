"""The DDS mapping of the context broker: what is mapped, by whom, how large."""
import dataclasses
import io
import json
import tempfile
import unittest
import unittest.mock
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

from harvest_integrations.analytics import catalog
from harvest_integrations.dds import __main__ as cli, manifest, mapping
from harvest_integrations.dds.manifest import Fleet, Mapped, Topic
from harvest_integrations.farm import profiles

FLEET = Fleet(("tractor_1", "tractor_2"), ("charger_1",))


def row(name="/harvest/x", message=manifest.STRING, entity="urn:ngsi-ld:RosX:main", attribute="x",
        **more):
    entry = Topic(name, message, entity.split(":")[2], "main", attribute, "observation", "node", "",
                  **more)
    return Mapped(name, entry, entity, None)


class TestManifest(unittest.TestCase):
    def test_one_topic_one_attribute_one_writer(self):
        rows = manifest.expand(manifest.DEFAULT_FLEET, sandbox=True)
        self.assertEqual(mapping.problems_of(rows), [])
        self.assertEqual(len({r.topic for r in rows}), len(rows))
        self.assertEqual(len({(r.entity_id, r.entry.attribute) for r in rows}), len(rows))

    def test_dds_and_the_http_mirror_share_no_entity_type(self):
        """Orion-LD republishes every mapped attribute of an entity that is
        written over HTTP: one shared type would be a feedback loop."""
        self.assertEqual(set(manifest.ENTITY_TYPES) & set(catalog.ENTITY_TYPES), set())
        self.assertTrue(all(kind.startswith("Ros") for kind in manifest.ENTITY_TYPES))

    def test_neither_commands_nor_descriptions_are_history(self):
        for kind in (manifest.SANDBOX_COMMAND, manifest.SANDBOX_ACK, manifest.SENSOR_SET):
            self.assertNotIn(kind, manifest.HISTORY_TYPES)
        self.assertNotIn("command", manifest.DOCUMENTS + manifest.PLAIN)

    def test_the_required_signals_are_there_as_numbers(self):
        rows = {r.topic: (r.entry.message, r.entity_id, r.entry.attribute)
                for r in manifest.expand(FLEET)}
        self.assertEqual(rows["/harvest/grid/draw_kw"],
                         (manifest.FLOAT32, "urn:ngsi-ld:RosGridTelemetry:main", "drawKw"))
        self.assertEqual(rows["/harvest/tractors/tractor_2/soc_pct"],
                         (manifest.FLOAT32, "urn:ngsi-ld:RosTractorTelemetry:tractor_2", "socPct"))
        for name in ("/harvest/grid/pv_kw", "/harvest/grid/price_eur_per_kwh",
                     "/harvest/grid/tariff", "/harvest/farm/event"):
            self.assertIn(name, rows)

    def test_sensor_streams_are_described_and_never_mapped(self):
        names = " ".join(r.topic for r in manifest.expand(manifest.DEFAULT_FLEET, sandbox=True))
        for stream in ("image", "camera", "odom", "path", "joint", "points", "/tf", "telemetry"):
            self.assertNotIn(stream, names)
        self.assertIn("/harvest/tractors/tractor_1/sensors", names)

    def test_the_mirror_entity_of_a_device_points_at_its_dds_twin(self):
        self.assertEqual(manifest.counterpart("urn:ngsi-ld:ElectricTractor:tractor_1"),
                         "urn:ngsi-ld:RosTractorTelemetry:tractor_1")
        self.assertIsNone(manifest.counterpart("urn:ngsi-ld:FarmTaskBoard:main"))
        self.assertIsNone(manifest.counterpart("urn:ngsi-ld:RosTractorTelemetry:tractor_1"))

    def test_a_device_id_becomes_a_legal_topic(self):
        rows = manifest.expand(Fleet(("7-east.b",), ()))
        self.assertEqual(mapping.problems_of(rows), [])
        topic = next(r for r in rows if r.entry.attribute == "socPct")
        self.assertEqual((topic.topic, topic.entity_id), (
            "/harvest/tractors/t_7_east_b/soc_pct", "urn:ngsi-ld:RosTractorTelemetry:7-east.b"))

    def test_two_ids_that_become_one_topic_are_an_error(self):
        with self.assertRaises(mapping.MappingError) as caught:
            mapping.topics_of(Fleet(("a-1", "a.1"), ()))
        self.assertIn("mapped twice", str(caught.exception))


class TestDocument(unittest.TestCase):
    def test_the_document_orion_reads(self):
        document = mapping.document(77, FLEET)
        module, topics = document["dds"]["ddsmodule"]["dds"], document["dds"]["ngsild"]["topics"]
        self.assertEqual((module["domain"], module["transport"]), (77, "udp"))
        self.assertEqual({entry["name"] for entry in module["allowlist"]}, set(topics),
                         "without the list the broker would subscribe to every camera")
        self.assertEqual(topics["rt/harvest/grid/draw_kw"], {
            "entityType": "RosGridTelemetry", "entityId": "urn:ngsi-ld:RosGridTelemetry:main",
            "attribute": "drawKw"})
        self.assertFalse([name for name in topics if "sandbox" in name])

    def test_the_sandbox_is_mapped_only_on_request(self):
        self.assertIn("rt/harvest/sandbox/command", mapping.topics_of(FLEET, sandbox=True))

    def test_a_domain_that_cannot_be(self):
        for domain in (-1, 233, 1000):
            with self.assertRaises(mapping.MappingError):
                mapping.document(domain, FLEET)

    def test_equal_mappings_have_equal_digests(self):
        one, two = mapping.topics_of(FLEET), dict(reversed(mapping.topics_of(FLEET).items()))
        self.assertEqual(mapping.digest(one), mapping.digest(two))
        self.assertNotEqual(mapping.digest(one), mapping.digest(mapping.topics_of(Fleet())))


class TestProblems(unittest.TestCase):
    """Everything Orion-LD would drop or mix up without a word."""

    def one(self, *rows):
        found = mapping.problems_of(rows)
        self.assertEqual(len(found), 1, found)
        return found[0]

    def test_two_topics_for_one_attribute(self):
        self.assertIn("two writers", self.one(row("/harvest/a"), row("/harvest/b")))

    def test_a_topic_that_ends_in_status(self):
        self.assertIn("never bridges", self.one(row("/harvest/farm/status")))

    def test_a_message_that_is_no_attribute(self):
        for message in ("sensor_msgs/msg/Image", "std_msgs/msg/Int64", "nav_msgs/msg/Odometry"):
            self.assertIn("cannot be bridged", self.one(row(message=message)))

    def test_names_ros_or_ngsi_would_refuse(self):
        self.assertIn("not a ROS 2 topic name", self.one(row("/harvest/7up")))
        self.assertIn("no usable NGSI-LD name", self.one(row(attribute="a b")))

    def test_an_entity_that_could_outgrow_a_notification(self):
        rows = [row(f"/harvest/part_{i}", attribute=f"part{i}") for i in range(4)]
        self.assertIn("dies when it notifies", self.one(*rows))
        self.assertEqual(mapping.problems_of(rows[:3]), [])

    def test_the_budget_of_one_entity_is_below_the_limit_that_was_measured(self):
        self.assertLess(manifest.MAX_ENTITY, 61_905)
        self.assertLess(manifest.MAX_TEXT, 65_465)
        self.assertLessEqual(3 * (manifest.MAX_TEXT + manifest.ATTRIBUTE_OVERHEAD),
                             manifest.MAX_ENTITY)


class TestFleet(unittest.TestCase):
    def test_every_farm_the_dashboard_offers_is_covered(self):
        fleet = mapping.installed_fleet()
        import yaml
        base = yaml.safe_load((mapping.REPO / "config.yaml").read_text())
        for name in profiles.REGISTRY:
            farm = manifest.fleet_of(profiles.apply(base, name))
            self.assertLessEqual(set(farm.tractors), set(fleet.tractors), name)
            self.assertLessEqual(set(farm.chargers), set(fleet.chargers), name)

    def test_devices_that_are_switched_off_are_left_out(self):
        fleet = manifest.fleet_of({"tractors": {"fleet": [{"id": "a"}, {"id": "b", "enabled": False}]},
                                   "charging": {"stations": [{"id": "c"}]}})
        self.assertEqual(fleet, Fleet(("a",), ("c",)))

    def test_a_profile_that_does_not_exist(self):
        with self.assertRaises(mapping.MappingError):
            mapping.installed_fleet(profile="no/such.yaml")


class TestCommandLine(unittest.TestCase):
    def call(self, *argv):
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            code = cli.main(list(argv))
        return code, out.getvalue(), err.getvalue()

    def test_generate_writes_what_orion_reads(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "sub" / ".orionld"
            code, out, _ = self.call("generate", "--domain", "91", "--output", str(path))
            self.assertEqual(code, 0, out)
            document = json.loads(path.read_text())
            self.assertEqual(document["dds"]["ddsmodule"]["dds"]["domain"], 91)
            self.assertEqual(list(path.parent.iterdir()), [path], "no half-written file is left")

    def test_a_mapping_that_would_lose_data_is_not_written(self):
        broken = dataclasses.replace(manifest.TOPICS[0], name="/harvest/grid/status")
        with tempfile.TemporaryDirectory() as folder, \
                unittest.mock.patch.object(manifest, "TOPICS", (broken,)):
            path = Path(folder) / ".orionld"
            code, _, err = self.call("generate", "--output", str(path))
            self.assertEqual((code != 0, path.exists()), (True, False))
            self.assertIn("status", err)


if __name__ == "__main__":
    unittest.main()
