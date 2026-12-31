"""What the ROS 2 node publishes, from what HARVEST answers.  No ROS needed."""
import json
import re
import unittest
from pathlib import Path

from harvest_integrations.codec import snapshot_to_dict
from harvest_integrations.dds import describe, manifest
from harvest_integrations.dds.farm import FLOAT32, STRING, FarmReader
from harvest_integrations.farm import sensors
from harvest_integrations.runs import EventOutbox
from tests.support.history import FakeFarm

ROS = Path(__file__).resolve().parents[1] / "ros2_ws" / "src" / "harvest_ros" / "harvest_ros"


class FakeApi:
    """HARVEST's four read-only documents, for the made-up farm."""

    def __init__(self, farm):
        self.farm, self.closed = farm, None
        self.new_outbox()
        self.asked, self.down = [], set()

    def new_outbox(self):
        self.outbox = EventOutbox(None, now=lambda: self.farm.ms / 1000.0)

    def __call__(self, path):
        name, _, query = path.partition("?")
        self.asked.append(name)
        if name in self.down or "all" in self.down:
            raise OSError("connection refused")
        if name == "/api/fleet/snapshot":
            document = snapshot_to_dict(self.farm.snapshot())
            document["run"] = {k: self.farm.run[k] for k in ("run_id", "state", "farm_min")}
            return document
        if name == "/api/runs/live":
            args = dict(re.findall(r"(\w+)=([^&]*)", query))
            return {"run": self.farm.run, "last_closed": self.closed, "motion": {
                "engine": self.farm.engine, "tractors": {
                    t: {**row, "ts": self.farm.ms / 1000.0} for t, row in self.farm.motion.items()}},
                "outbox": self.outbox.after(args.get("after"), int(args["limit"]), int(args["last"]))}
        if name == "/api/tasks":
            return {"counts": {"completed": 0}, "assignments": {}, "run": self.farm.run}
        if name == "/api/integrations/status":
            return {"clients": {"sim-runner": {"age_s": 0.2, "status": {"engine": "lightweight"}}}}
        raise AssertionError(path)

    def event(self, kind, subject):
        return self.outbox.append(kind, run_id=self.farm.run_id, ts=self.farm.ms / 1000.0,
                                  farm_min=self.farm.farm, subject=subject)


class FarmCase(unittest.TestCase):
    def setUp(self):
        self.farm = FakeFarm(period_s=1.0)
        self.api = FakeApi(self.farm)
        self.reader = self.new()

    def new(self, **more):
        return FarmReader("http://harvest", now=lambda: self.farm.ms / 1000.0, get=self.api, **more)

    def cycle(self):
        out = self.reader.cycle()
        self.farm.tick()
        return out


class TestCycle(FarmCase):
    def test_every_topic_of_the_fleet_node_and_no_other(self):
        self.api.event("task.assigned", "T1")
        sent = {(row.topic, row.message) for row in self.cycle()}
        fleet = manifest.Fleet(tuple(self.farm.tractors), tuple(self.farm.chargers))
        self.assertEqual(sent, {(row.topic, row.entry.message) for row in manifest.expand(fleet)
                                if row.entry.writer == manifest.FLEET_NODE})

    def test_documents_go_first_so_that_a_number_is_known_as_their_copy(self):
        kinds = ["." in row.content for row in self.cycle()]
        self.assertEqual(kinds, sorted(kinds))

    def test_the_numbers_are_those_of_the_documents(self):
        self.farm.draw_kw = 0.0
        out = self.cycle()
        grid = next(json.loads(r.data) for r in out if r.topic == "/harvest/grid/observation")
        metrics = grid["readings"][0]["metrics"]
        plain = {r.content: r.data for r in out if r.topic.startswith("/harvest/grid/")
                 and "." in r.content}
        self.assertEqual(plain, {k: metrics[k] for k in plain})
        self.assertEqual(plain["grid.draw_kw"], 0.0)

    def test_a_dead_device_sends_neither_zero_nor_its_last_value(self):
        self.cycle()
        self.farm.silent["grid"] = self.farm.silent["tractor_1"] = self.farm.ms - 1000
        self.cycle()                                    # says once that they do not answer
        topics = {row.topic for row in self.cycle()}
        self.assertFalse([t for t in topics if t.startswith("/harvest/grid/")])
        self.assertNotIn("/harvest/tractors/tractor_1/soc_pct", topics)
        self.assertIn("/harvest/tractors/tractor_2/soc_pct", topics)

    def test_a_missing_value_is_not_a_zero(self):
        def without(path):
            document = self.api(path)
            if path == "/api/fleet/snapshot":
                del document["grid"]["pv_kw"]
                document["grid"]["tariff"] = ""
            return document
        self.reader = FarmReader("http://harvest", now=lambda: self.farm.ms / 1000.0,
                                 get=without, documents=False)
        topics = {row.topic for row in self.cycle()}
        self.assertNotIn("/harvest/grid/pv_kw", topics)
        self.assertNotIn("/harvest/grid/tariff", topics)
        self.assertIn("/harvest/grid/draw_kw", topics)

    def test_nothing_is_said_while_harvest_does_not_answer(self):
        self.cycle()
        self.api.down.add("all")
        self.assertEqual(self.cycle(), [])
        self.assertEqual(self.reader.status()["errors"], {"/api/fleet/snapshot": 1})

    def test_one_missing_document_takes_only_its_own_part_away(self):
        self.api.down.update({"/api/tasks", "/api/integrations/status"})
        topics = {row.topic for row in self.cycle()}
        self.assertIn("/harvest/grid/observation", topics)
        self.assertIn("/harvest/farm/run", topics)

    def test_a_bridge_for_isaac_sends_the_plain_topics_only(self):
        self.reader = self.new(documents=False)
        self.assertTrue(all("." in row.content for row in self.cycle()))
        self.assertEqual(set(self.api.asked), {"/api/fleet/snapshot"})

    def test_it_only_reads(self):
        self.cycle()
        source = (Path(manifest.__file__).parent / "farm.py").read_text()
        self.assertNotIn("POST", source)
        self.assertNotIn("/api/fleet/command", source)


class TestEvents(FarmCase):
    def events(self, out):
        return [json.loads(row.data)["event"]["subject"] for row in out
                if row.content == manifest.EVENT]

    def test_each_once_and_in_order(self):
        self.api.event("task.assigned", "T1")
        self.assertEqual(self.events(self.cycle()), ["T1"])
        for name in ("T2", "T3"):                       # both between two cycles
            self.api.event("task.assigned", name)
        self.assertEqual(self.events(self.cycle()), ["T2", "T3"])
        self.assertEqual(self.events(self.cycle()), [])

    def test_a_restarted_node_repeats_the_newest_ones_not_all(self):
        for number in range(80):
            self.api.event("task.assigned", f"T{number}")
        self.assertEqual(self.events(self.cycle()), [f"T{n}" for n in range(30, 80)])

    def test_an_outbox_that_begins_again_is_followed(self):
        self.api.event("task.assigned", "T1")
        self.cycle()
        self.api.new_outbox()                           # HARVEST restarted without its disk
        self.api.event("task.assigned", "T2")
        self.assertEqual(self.events(self.cycle()), ["T2"])

    def test_the_end_of_a_day_is_told_once_and_before_the_next(self):
        self.cycle()
        self.api.closed = {**self.farm.run, "state": "closed", "closed_reason": "work_unfinished"}
        self.farm.run_id = "another-run-0002"
        runs = [json.loads(r.data)["run"] for r in self.cycle() if r.content == manifest.RUN]
        self.assertEqual([r["state"] for r in runs], ["closed", "active"])
        self.farm.tick(20)
        runs = [json.loads(r.data)["run"] for r in self.cycle() if r.content == manifest.RUN]
        self.assertEqual([r["state"] for r in runs], ["active"])


class TestDescriptions(unittest.TestCase):
    """The broker learns which sensor streams exist, never what is in them."""

    def setUp(self):
        self.at = 1000.0
        self.described = describe.Descriptions(stream="node-0001", now=lambda: self.at,
                                               domain_id=77, rmw="rmw_fastrtps_cpp")

    def cameras(self, config=None):
        return describe.cameras(lambda name: f"/harvest/tractors/t1/{name}", "t1/base_link", config)

    def test_on_change_and_every_half_minute(self):
        idle = [{"name": "odom", "state": describe.IDLE}]
        moving = [{"name": "odom", "state": describe.PUBLISHING}]
        self.assertIsNotNone(self.described.due("t1", idle))
        self.at += 1
        self.assertIsNone(self.described.due("t1", idle))
        text = json.loads(self.described.due("t1", moving))
        self.assertEqual((text["seq"], text["stream"], text["domain_id"]), (2, "node-0001", 77))
        self.at += describe.EVERY_S
        self.assertEqual(json.loads(self.described.due("t1", moving))["seq"], 3)
        self.assertEqual(json.loads(self.described.due("t2", idle))["seq"], 1)

    def test_a_camera_nobody_publishes_says_so_and_is_still_described(self):
        front, rear = self.cameras()
        for camera in (front, rear):
            self.assertEqual(camera["state"], describe.NOT_PUBLISHED)
            self.assertIn("No engine publishes", camera["reason"])
        self.assertEqual(front["image"]["width_px"], sensors.MOUNTS["front_rgb"]["width_px"])
        self.assertEqual(front["mount"]["translation_m"],
                         sensors.MOUNTS["front_rgb"]["translation_m"])
        w, x, y, z = rear["mount"]["rotation_wxyz"]
        self.assertAlmostEqual(w * w + x * x + y * y + z * z, 1.0, places=4)
        moved = {"integrations": {"sensors": {"mounts": {"front_rgb": {"hfov_deg": 70.0}}}}}
        self.assertEqual(self.cameras(moved)[0]["image"]["hfov_deg"], 70.0)

    def test_the_whole_text_is_small_and_holds_no_data(self):
        namespace = ros_topics()
        streams = [{"name": suffix, "topic": namespace["tractor"]("tractor_1", suffix), "type": kind,
                    "frame": "tractor_1/base_link", "child_frame": "tractor_1/base_link",
                    "expected_hz": rate, "stamp": stamp, "qos": "reliable, transient local",
                    "state": describe.PUBLISHING}
                   for suffix, (kind, rate, stamp, _) in namespace["PER_TRACTOR"].items()]
        text = self.described.due("tractor_1", streams + self.cameras())
        self.assertLess(len(text), 4096)
        self.assertNotIn("position", text)
        for camera in describe.CAMERAS:
            self.assertIn(f"{camera}/image_raw", namespace["UNSUPPORTED"])


def ros_topics():
    namespace = {}
    exec(compile((ROS / "topics.py").read_text(), "topics.py", "exec"), namespace)
    return namespace


class TestTopicNames(unittest.TestCase):
    """The ROS package cannot import the manifest everywhere, so it repeats the
    names.  They must be the same."""

    def test_the_ros_package_and_the_manifest_agree(self):
        namespace = ros_topics()
        rows = {t.name: t for t in manifest.TOPICS}
        for constant, name in (("GRID_DRAW_KW", "/harvest/grid/draw_kw"),
                               ("GRID_PV_KW", "/harvest/grid/pv_kw"),
                               ("GRID_PRICE", "/harvest/grid/price_eur_per_kwh"),
                               ("GRID_TARIFF", "/harvest/grid/tariff")):
            self.assertEqual(namespace[constant], name)
            self.assertIn(name, rows)
        for name in ("7-east.b", "tractor_1"):
            self.assertEqual(namespace["tractor_soc"](name),
                             rows["/harvest/tractors/{tractor}/soc_pct"].name.replace(
                                 "{tractor}", manifest.ros_name(name)))
            self.assertEqual(namespace["safe_name"](name), manifest.ros_name(name))
            self.assertEqual(namespace["tractor"](name, "sensors"),
                             rows["/harvest/tractors/{tractor}/sensors"].name.replace(
                                 "{tractor}", manifest.ros_name(name)))
        launched = (ROS.parent / "launch" / "bridge.launch.py").read_text()
        for node in (manifest.FLEET_NODE, manifest.TELEMETRY_NODE):
            self.assertIn(f'"{node}"', launched)
        self.assertEqual({FLOAT32, STRING}, {"std_msgs/msg/Float32", "std_msgs/msg/String"})


if __name__ == "__main__":
    unittest.main()
