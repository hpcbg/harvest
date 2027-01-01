"""What the ROS 2 node publishes, from what HARVEST answers.  No ROS needed."""
import json
import re
import unittest
from pathlib import Path

from harvest_integrations import sensor_streams
from harvest_integrations.codec import snapshot_to_dict
from harvest_integrations.dds import describe, manifest
from harvest_integrations.dds.farm import FLOAT32, STRING, FarmReader
from harvest_integrations.farm import sensors
from harvest_integrations.fiware.sync import ContextSync
from harvest_integrations.runs import EventOutbox
from tests.support.history import FakeFarm

ROS = Path(__file__).resolve().parents[1] / "ros2_ws" / "src" / "harvest_ros" / "harvest_ros"


class FakeApi:
    """HARVEST's four read-only documents, for the made-up farm."""

    def __init__(self, farm):
        self.farm, self.closed = farm, None
        self.new_outbox()
        self.asked, self.down = [], set()
        self.completed, self.sim_time_s = 0, 12.0
        #: path -> what happens on the farm just before that request is answered
        self.before = {}

    def new_outbox(self):
        self.outbox = EventOutbox(None, now=lambda: self.farm.ms / 1000.0)

    def __call__(self, path):
        name, _, query = path.partition("?")
        self.asked.append(name)
        if name in self.down or "all" in self.down:
            raise OSError("connection refused")
        happens = self.before.pop(name, None)
        if happens:
            happens()
        identity = {k: self.farm.run[k] for k in ("run_id", "state", "farm_min", "session_id")}
        if name == "/api/fleet/snapshot":
            document = snapshot_to_dict(self.farm.snapshot())
            document["run"] = identity
            return document
        if name == "/api/runs/live":
            args = dict(re.findall(r"(\w+)=([^&]*)", query))
            return {"run": self.farm.run, "last_closed": self.closed, "motion": {
                "engine": self.farm.engine, "session": self.farm.session_id, "tractors": {
                    t: {**row, "ts": self.farm.ms / 1000.0} for t, row in self.farm.motion.items()}},
                "outbox": self.outbox.after(args.get("after"), int(args["limit"]), int(args["last"]))}
        if name == "/api/tasks":
            return {"counts": {"completed": self.completed}, "run": identity, "assignments": {
                t: row["task"] for t, row in self.farm.tractors.items() if row["task"]}}
        if name == "/api/integrations/status":
            return {"clients": {"sim-runner": {"age_s": 0.2, "status": {
                "engine": "lightweight", "launch_id": self.farm.session_id,
                "health": {"sim_time_s": self.sim_time_s}}}}}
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

    def test_a_text_too_long_for_the_broker_is_not_sent_as_a_plain_value_either(self):
        """The documents are measured before they are handed over; the one plain
        TEXT was not (review, lower priority).  It is left out and counted, and
        the numbers beside it travel as before."""
        long = {"text": "x" * (manifest.MAX_TEXT + 1)}

        def tariff(path):
            document = self.api(path)
            if path == "/api/fleet/snapshot":
                document["grid"]["tariff"] = long["text"]
            return document
        self.reader = FarmReader("http://harvest", now=lambda: self.farm.ms / 1000.0,
                                 get=tariff, documents=False)
        topics = {row.topic for row in self.cycle()}
        self.assertNotIn("/harvest/grid/tariff", topics)
        self.assertIn("/harvest/grid/draw_kw", topics)
        self.assertEqual(self.reader.status()["too_large"], 1)
        # Quotes count twice on the wire: what is measured is what the broker sends on.
        long["text"] = '"' * (manifest.MAX_TEXT // 2)
        self.assertNotIn("/harvest/grid/tariff", {row.topic for row in self.cycle()})
        long["text"] = "peak"
        sent = {row.topic: row.data for row in self.cycle()}
        self.assertEqual(sent["/harvest/grid/tariff"], "peak")
        self.assertEqual(self.reader.status()["too_large"], 2)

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


class TestOneFarmDay(FarmCase):
    """One cycle reads HARVEST four times, and the task board and the engines
    only every other second.  A farm day that ends in between must not get the
    other day's readings, whichever request it falls before."""

    OLD = {"tasks.completed": 7, "engine.sim_time_s": 900.0, "tractor.task": "T-old"}

    def setUp(self):
        super().setUp()
        self.days = {}                                  # run id -> what its readings must say
        self.api.completed, self.api.sim_time_s = 7, 900.0
        for row in self.farm.motion.values():
            row.update(distance_m=500.0, moving_s=300.0)
        self.farm.tractors["tractor_1"]["task"] = "T-old"
        self.days[self.farm.run_id] = "old"
        self.sent = []

    def next_day(self):
        """Midnight, or another simulator: a new farm day with its own figures."""
        farm = self.farm
        self.api.closed = {**farm.run, "state": "closed", "closed_reason": "superseded"}
        farm.run_id, farm.session_id = f"day-{len(self.days):04d}-{farm.ms}", f"launch:{farm.ms}"
        farm.started_ms, farm.farm_start = farm.ms, farm.farm
        self.api.completed, self.api.sim_time_s = 0, 3.0
        for row in farm.motion.values():
            row.update(distance_m=0.0, moving_s=0.0)
        farm.tractors["tractor_1"]["task"] = None
        self.days[farm.run_id] = "new"

    def play(self, cycles):
        for _ in range(cycles):
            self.sent.extend((self.farm.ms, row) for row in self.cycle())

    def readings(self):
        """(day, asset, metric, value, observed at) of everything that was published."""
        for _, row in self.sent:
            if row.content != manifest.OBSERVATION:
                continue
            message = json.loads(row.data)
            for reading in message["readings"]:
                for metric, value in reading["metrics"].items():
                    yield (self.days.get(message["run_id"]), reading["asset"], metric, value,
                           reading["observed_at"])

    def of_another_day(self):
        """Readings published under a farm day they were not made in."""
        wrong = []
        for day, asset, metric, value, _ in self.readings():
            old = (metric == "tasks.completed" and value == 7) \
                or (metric == "engine.sim_time_s" and value == 900.0) \
                or (metric == "motion.distance_m" and value >= 500.0) \
                or (metric == "tractor.task" and value == "T-old")
            new = (metric == "tasks.completed" and value == 0) \
                or (metric == "engine.sim_time_s" and value == 3.0) \
                or (metric == "motion.distance_m" and value < 500.0)
            if (old and day != "old") or (new and day != "new"):
                wrong.append((day, asset, metric, value))
        return wrong

    def test_the_days_are_told_apart_at_all(self):
        self.play(3)
        self.next_day()
        self.play(3)
        found = {(day, metric) for day, _, metric, *_ in self.readings()}
        for metric in ("tasks.completed", "engine.sim_time_s", "motion.distance_m"):
            self.assertIn(("old", metric), found)
            self.assertIn(("new", metric), found)
        self.assertEqual(self.of_another_day(), [])

    def test_a_day_that_ends_between_two_requests_keeps_its_readings_to_itself(self):
        for path in ("/api/runs/live", "/api/tasks", "/api/integrations/status"):
            with self.subTest(before=path):
                self.setUp()
                self.play(2)                            # the board is asked for in this cycle again
                self.api.before[path] = self.next_day
                self.play(4)
                self.assertNotIn(path, self.api.before, "the day did change there")
                self.assertEqual(self.of_another_day(), [])
                new = {metric for day, _, metric, *_ in self.readings() if day == "new"}
                self.assertLessEqual({"tasks.completed", "engine.sim_time_s", "motion.distance_m",
                                      "grid.draw_kw"}, new, "the new day gets its own")

    def test_a_day_that_ends_while_the_board_is_remembered_does_not_get_that_board(self):
        self.play(1)                                    # board and engines read: remembered 2 s
        self.assertEqual(self.api.asked.count("/api/tasks"), 1)
        self.next_day()
        self.play(1)                                    # within those two seconds
        self.assertEqual(self.of_another_day(), [])
        self.assertEqual(self.api.asked.count("/api/tasks"), 2,
                         "what was remembered belonged to the day before")
        self.play(3)
        self.assertEqual(self.of_another_day(), [])

    def test_another_simulator_within_one_day_is_another_session(self):
        """Clock-driven days keep their run when an engine attaches: its
        readings are joined by the session."""
        self.play(2)

        def attach():
            self.farm.session_id = "launch:attached"
            self.api.sim_time_s = 3.0
        self.api.before["/api/integrations/status"] = attach
        stale = self.api.sim_time_s
        self.play(1)
        engines = [(value, at) for _, _, metric, value, at in self.readings()
                   if metric == "engine.sim_time_s"]
        self.assertNotIn(3.0, [value for value, _ in engines],
                         "the snapshot of this cycle was read under the session before")
        self.assertEqual({value for value, _ in engines}, {stale})
        self.play(2)
        self.assertIn(3.0, [value for _, _, metric, value, _ in self.readings()
                            if metric == "engine.sim_time_s"])

    def test_a_reading_keeps_the_time_it_was_made(self):
        """The board is read every other second: published in between, it would
        be an old reading under a new time."""
        self.play(5)
        board = [(value, at) for _, _, metric, value, at in self.readings()
                 if metric == "tasks.completed"]
        asked = self.api.asked.count("/api/tasks")
        self.assertEqual(len(board), asked, "once for each time it was read")
        times = [at for _, at in board]
        self.assertEqual(times, sorted(set(times)))
        self.assertEqual(asked, 3)


class MirrorHarvest:
    """The same four documents, as the HTTP mirror (fiware/sync.py) asks for them."""

    def __init__(self, api):
        self.api = api

    def snapshot(self):
        return self.api("/api/fleet/snapshot")

    def runs_live(self, after=None, limit=200):
        return self.api(f"/api/runs/live?limit={limit}&last=0" + (f"&after={after}" if after else ""))

    def tasks(self):
        return self.api("/api/tasks")

    def integrations_status(self):
        return self.api("/api/integrations/status")

    def telemetry(self):
        return None

    def report_status(self, status):
        pass


class MirrorBroker:
    def __init__(self):
        self.written = []

    def upsert_entities(self, entities):
        self.written.extend(entities)

    def get_entity(self, entity_id):
        return None

    def query_entities(self, *args, **more):
        return []

    def delete_entities(self, ids):
        pass

    def dds_topics(self):
        return None


class TestOneFarmDayOverHttp(TestOneFarmDay):
    """The mirror reads the same documents one after the other, and has the
    same days to keep apart.  Its entities each name their day."""

    def setUp(self):
        super().setUp()
        self.broker = MirrorBroker()
        self.sync = ContextSync(MirrorHarvest(self.api), self.broker, 1.0)

    def play(self, cycles):
        for _ in range(cycles):
            self.sync.sync_once()
            self.farm.tick()

    def readings(self):
        named = {"TractorMotion": (("distanceM", "motion.distance_m"),),
                 "FarmSimulation": (("simTimeS", "engine.sim_time_s"),),
                 "ElectricTractor": (("currentTask", "tractor.task"),),
                 "FarmTaskBoard": (("taskCounts", "tasks.completed"),),
                 "FarmEnergySystem": (("gridDrawKw", "grid.draw_kw"),)}
        for entity in self.broker.written:
            day = self.days.get((entity.get("runId") or {}).get("value"))
            for attribute, metric in named.get(entity["type"], ()):
                found = entity.get(attribute)
                if found is None:
                    continue
                value = found["value"]
                if metric == "tasks.completed":
                    value = value.get("completed")
                yield (day, entity["id"].rpartition(":")[2], metric, value, found["observedAt"])

    def test_a_day_that_ends_while_the_board_is_remembered_does_not_get_that_board(self):
        """The mirror remembers nothing between two cycles."""

    def test_a_reading_keeps_the_time_it_was_made(self):
        """Nor does it publish anything it read earlier."""

    def test_another_simulator_within_one_day_is_another_session(self):
        self.play(2)

        def attach():
            self.farm.session_id = "launch:attached"
            self.api.sim_time_s = 3.0
        self.api.before["/api/integrations/status"] = attach
        self.play(1)
        self.assertNotIn(3.0, [value for _, _, metric, value, _ in self.readings()
                               if metric == "engine.sim_time_s"])
        self.assertEqual(self.sync.status()["left_out"], {})
        self.assertFalse([e for e in self.broker.written if e["type"] == "FarmSimulation"
                          and e["connected"]["value"] is False],
                         "an engine of another session is running all the same")
        self.play(2)
        self.assertIn(3.0, [value for _, _, metric, value, _ in self.readings()
                            if metric == "engine.sim_time_s"])


class TestDescriptions(unittest.TestCase):
    """The broker learns which sensor streams exist, never what is in them."""

    def setUp(self):
        self.at = 1000.0
        self.described = describe.Descriptions(stream="node-0001", now=lambda: self.at,
                                               domain_id=77, rmw="rmw_fastrtps_cpp")

    def cameras(self, config=None, report=None, tractor="t1"):
        return describe.cameras(lambda name: f"/harvest/tractors/t1/{name}", "t1/base_link", config,
                                report=report, tractor=tractor)

    @staticmethod
    def isaac(front="publishing", rear="idle", **more):
        """What Isaac Sim says about its camera topics, as HARVEST keeps it."""
        return sensor_streams.checked({
            "available": True, "mode": "on_demand", "rate_hz": 5.0, "encoding": "rgb8",
            "qos": "reliable, volatile, keep last 1", "tf": "full",
            "network": {"domain_id": "42", "scope": "loopback",
                        "where": "Isaac Sim's own ROS 2 node, on the host"},
            "streams": {"t1": {"front": {"state": front, "subscribers": 1, "rate_hz": 5.0,
                                         "last_stamp_unix": 1000.0},
                               "rear": {"state": rear, "subscribers": 0, "rate_hz": 0.0,
                                        "last_stamp_unix": None}}}, **more})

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
            self.assertIn("says nothing about camera topics", camera["reason"])
        self.assertEqual(front["image"]["width_px"], sensors.MOUNTS["front_rgb"]["width_px"])
        self.assertEqual(front["mount"]["translation_m"],
                         sensors.MOUNTS["front_rgb"]["translation_m"])
        w, x, y, z = rear["mount"]["rotation_wxyz"]
        self.assertAlmostEqual(w * w + x * x + y * y + z * z, 1.0, places=4)
        moved = {"integrations": {"sensors": {"mounts": {"front_rgb": {"hfov_deg": 70.0}}}}}
        self.assertEqual(self.cameras(moved)[0]["image"]["hfov_deg"], 70.0)

    def test_an_engine_without_a_renderer_is_described_as_one(self):
        """Not "not yet": a CPU engine has no picture to publish, and says why."""
        for camera in self.cameras(report=sensor_streams.unavailable(sensor_streams.NO_RENDERER)):
            self.assertEqual(camera["state"], describe.NOT_PUBLISHED)
            self.assertIn("renders nothing", camera["reason"])
            self.assertNotIn("frame", camera)
            self.assertIn("mount", camera)                      # where it WOULD sit is still said

    def test_isaac_cameras_are_idle_until_somebody_subscribes(self):
        front, rear = self.cameras(report=self.isaac())
        self.assertEqual((front["state"], rear["state"]), (describe.PUBLISHING, describe.IDLE))
        for camera, name in ((front, "front"), (rear, "rear")):
            self.assertEqual(camera["frame"], f"t1/camera_{name}_optical_frame")
            self.assertEqual((camera["mode"], camera["expected_hz"], camera["encoding"]),
                             ("on_demand", 5.0, "rgb8"))
            self.assertIn("only while a program subscribes", camera["note"])
            self.assertNotIn("reason", camera)
        # The topic is on the simulator's network, which is said with it.
        self.assertEqual(front["network"], {
            "domain_id": "42", "scope": "loopback",
            "reach": "programs on the computer that runs the simulator"})
        self.assertIn("Isaac Sim's own ROS 2 node", front["published_by"])

    def test_a_camera_that_is_not_rendered_says_why(self):
        front, rear = self.cameras(report=self.isaac(front="refused", rear="failed"))
        self.assertEqual((front["state"], rear["state"]),
                         (describe.NOT_PUBLISHED, describe.NOT_PUBLISHED))
        self.assertIn("HARVEST_ISAAC_ROS_CAMERA_STREAMS", front["reason"])
        self.assertIn("could not render", rear["reason"])
        stranger = self.cameras(report=self.isaac(), tractor="t9")[0]
        self.assertEqual((stranger["state"], stranger["reason"]),
                         (describe.NOT_PUBLISHED, describe.NO_SUCH_CAMERA))

    def test_counts_do_not_make_a_new_description(self):
        """Subscribers, rates and the last stamp change all the time.  None of
        them is in the text, so it is sent again only when a state changes."""
        first = self.cameras(report=self.isaac())
        report = self.isaac()
        report["streams"]["t1"]["front"].update(subscribers=3, rate_hz=4.8, last_stamp_unix=2000.0)
        self.assertEqual(self.cameras(report=report), first)
        self.assertIsNotNone(self.described.due("t1", first))
        self.at += 1
        self.assertIsNone(self.described.due("t1", self.cameras(report=report)))
        self.assertIsNotNone(self.described.due("t1", self.cameras(report=self.isaac(rear="publishing"))))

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
            self.assertIn(f"{camera}/image_raw", namespace["CAMERA_TOPICS"])
        # With cameras that publish it says more, and is still a short text
        # with no picture in it.
        live = describe.Descriptions(stream="node-0002", now=lambda: self.at).due(
            "tractor_1", streams + self.cameras(report=self.isaac(rear="publishing")))
        self.assertLess(len(live), 6144)
        self.assertLess(len(live), manifest.MAX_TEXT)
        self.assertNotIn("data", json.loads(live)["streams"][-1])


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
