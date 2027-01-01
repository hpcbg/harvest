"""What the ROS 2 telemetry publishes: signs, units, frames, times and counts.

No ROS needed: the decisions are in ``harvest_ros/telemetry_core.py``, and the
turning tractor with its trailer is HARVEST's own trailer model.  That messages
really arrive is measured on the running stack (docs/ros2-integration.md).
"""
import math
import sys
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "ros2_ws" / "src" / "harvest_ros"))
from harvest_ros import telemetry_core as core, topics  # noqa: E402

from harvest_integrations.farm import trailer  # noqa: E402

T0 = 1_798_700_000.0


def state(seq, session="launch:a", stale=False, engine="lightweight", **tractors):
    return {"session": session, "engine": engine, "seq": seq, "stale": stale,
            "sim_time_unix": T0 + seq * 0.2, "received_unix": T0 + seq * 0.2 + 0.01,
            "entities": tractors, "routes": {}}


def row(x=0.0, y=0.0, heading=0.0, speed=0.0, **more):
    return {"pose": [x, y], "heading_deg": heading, "speed_mps": speed, "yaw_rate_dps": 0.0, **more}


class FollowerTest(unittest.TestCase):
    def setUp(self):
        self.follow = core.StateFollower()

    def test_each_report_is_published_once(self):
        self.assertIn("t1", self.follow.feed(state(1, t1=row())))
        self.assertIsNone(self.follow.feed(state(1, t1=row())))
        self.assertIsNotNone(self.follow.feed(state(2, t1=row())))
        self.assertEqual((self.follow.accepted, self.follow.missed), (2, 0))

    def test_skipped_reports_are_counted(self):
        self.follow.feed(state(1, t1=row()))
        self.follow.feed(state(5, t1=row()))
        self.assertEqual(self.follow.missed, 3)

    def test_a_new_session_starts_over(self):
        """The number may start again and a pose may jump: neither is a missed
        report nor a fast tractor going backwards."""
        self.follow.feed(state(500, t1=row(x=100.0, speed=2.0)))
        rows = self.follow.feed(state(3, session="launch:b", t1=row(x=0.0, speed=2.0)))
        self.assertEqual(rows["t1"]["speed"], 2.0)
        self.assertEqual((self.follow.missed, self.follow.sessions), (0, 2))

    def test_harvest_restarts_under_a_running_engine(self):
        """It counts from one again; the engine, its session and its clock go on."""
        self.follow.feed(state(5000, t1=row(x=1.0, speed=1.0)))
        after = state(5010, t1=row(x=2.0, speed=1.0))
        self.assertIsNotNone(self.follow.feed({**after, "seq": 3}))
        self.assertEqual((self.follow.seq, self.follow.missed, self.follow.sessions), (3, 0, 1))
        # An older answer that comes late is still no new measurement.
        self.assertIsNone(self.follow.feed({**state(4990, t1=row()), "seq": 2}))
        self.assertIsNotNone(self.follow.feed({**state(5011, t1=row()), "seq": 4}))

    def test_reasons_for_silence(self):
        self.assertIsNone(self.follow.feed(None))
        self.assertEqual(self.follow.reason, "api_unreachable")
        self.assertIsNone(self.follow.feed({"session": None, "seq": 0}))
        self.assertEqual(self.follow.reason, "no_session")
        self.assertIsNone(self.follow.feed(state(4, stale=True, t1=row())))
        self.assertEqual(self.follow.reason, "stale")
        self.follow.feed(state(5, t1=row()))
        self.assertIsNone(self.follow.reason)

    def test_the_stamp_is_the_engines_step(self):
        rows = self.follow.feed(state(1, t1=row(state_ts=T0 - 7.5), t2=row()))
        self.assertEqual(rows["t1"]["stamp"], T0 - 7.5)
        self.assertEqual(rows["t2"]["stamp"], T0 + 0.2, "an engine that stamps only the report")


class MotionTest(unittest.TestCase):
    def test_units_are_si(self):
        got = core.tractor_state(row(1.0, 2.0, heading=90.0, speed=1.5, yaw_rate_dps=18.0), T0)
        self.assertAlmostEqual(got["yaw"], math.pi / 2)
        self.assertAlmostEqual(got["yaw_rate"], math.pi / 10)
        self.assertEqual(got["speed"], 1.5)

    def test_reversing_is_a_negative_speed(self):
        """The engines report the size of the velocity."""
        ahead = core.tractor_state(row(0.0, 1.0, heading=90.0, speed=1.0), T0, before=(0.0, 0.8))
        back = core.tractor_state(row(0.0, 0.6, heading=90.0, speed=1.0), T0, before=(0.0, 0.8))
        self.assertEqual((ahead["speed"], back["speed"]), (1.0, -1.0))

    def test_a_row_without_a_pose_is_nothing(self):
        for bad in (None, {}, {"pose": [1.0]}, row(x=float("nan")), {**row(), "heading_deg": None}):
            self.assertIsNone(core.tractor_state(bad, T0), bad)
        self.assertIsNone(core.tractor_state(row(), None), "no time, no measurement")

    def test_unknown_stays_unknown(self):
        got = core.tractor_state({"pose": [0, 0], "heading_deg": 0.0}, T0)
        self.assertIsNone(got["speed"])
        self.assertIsNone(got["yaw_rate"])
        self.assertIsNone(got["trailer"])

    def test_quaternion_and_wrap(self):
        self.assertAlmostEqual(core.quaternion(math.pi / 2)[2], math.sqrt(0.5))
        self.assertEqual(core.wrap(-math.pi), math.pi)
        self.assertAlmostEqual(core.wrap(3 * math.pi / 2), -math.pi / 2)


class LeftTurnTest(unittest.TestCase):
    """A tractor drives a left circle; every sign follows from the pictures in
    REP 103: x forward, y left, positive angles counter-clockwise."""

    def setUp(self):
        radius, step, x, y, yaw = 6.0, 0.02, 0.0, 0.0, 0.0
        tow = trailer.attach((x, y), 0.0)
        before = (x, y)
        for _ in range(400):
            before = (x, y)
            x, y = x + step * math.cos(yaw), y + step * math.sin(yaw)
            yaw += step / radius
            trailer.step(tow, (x, y), math.degrees(yaw))
        block = {"attachment": "attached", "hitch": list(tow.hitch), "yaw_deg": tow.yaw_deg,
                 "hitch_angle_deg": tow.hitch_angle_deg(math.degrees(yaw)),
                 "wheel_spin_rad": [tow.spin_left_rad, tow.spin_right_rad], "ts": T0}
        self.block = block
        self.got = core.tractor_state(
            {"pose": [x, y], "heading_deg": math.degrees(yaw), "speed_mps": 1.0,
             "yaw_rate_dps": math.degrees(1.0 / radius), "trailer": block}, T0, before)

    def test_left_is_positive(self):
        self.assertGreater(self.got["yaw_rate"], 0)
        self.assertGreater(self.got["yaw"], 0)
        self.assertGreater(self.got["y"], 0, "it has moved to its left")
        self.assertGreater(self.got["speed"], 0)

    def test_the_hitch_joint_turns_the_trailer_relative_to_the_tractor(self):
        joints = dict(self.got["trailer"]["joints"])
        self.assertGreater(self.block["hitch_angle_deg"], 5.0, "HARVEST's own sign: tractor - trailer")
        self.assertAlmostEqual(joints[core.HITCH_JOINT],
                               -math.radians(self.block["hitch_angle_deg"]), places=3)
        # The trailer lags behind the turn: seen from the tractor it points right.
        self.assertLess(joints[core.HITCH_JOINT], 0)
        self.assertEqual(set(joints), {core.HITCH_JOINT, *core.WHEEL_JOINTS})

    def test_the_two_frames_meet_at_the_tow_pin(self):
        """odom -> trailer_link has its origin at the drawbar eye, which is the
        tractor's tow pin 1.42 m behind base_link."""
        tow = self.got["trailer"]
        behind = -trailer.TRAILER["tractor_hitch_offset_m"]
        self.assertAlmostEqual(tow["x"], self.got["x"] + behind * math.cos(self.got["yaw"]), places=6)
        self.assertAlmostEqual(tow["y"], self.got["y"] + behind * math.sin(self.got["yaw"]), places=6)

    def test_an_uncoupled_trailer_has_a_place_but_no_hitch(self):
        got = core.trailer_state({**self.block, "attachment": "detached"}, 0.0, T0)
        self.assertEqual(got["joints"], [])
        self.assertIsNotNone(got["x"])
        self.assertIsNone(core.trailer_state({"attachment": "none", "hitch": None}, 0.0, T0))


class PathTest(unittest.TestCase):
    def test_points_face_the_next_one(self):
        got = core.path_points({"ok": True, "points": [[0, 0], [2, 0], [2, 3]]})
        self.assertEqual([p[:2] for p in got], [(0, 0), (2, 0), (2, 3)])
        for (_, _, yaw), want in zip(got, (0.0, math.pi / 2, math.pi / 2)):
            self.assertAlmostEqual(yaw, want)

    def test_no_plan_is_an_empty_path(self):
        for route in (None, {}, {"ok": False, "points": [[0, 0], [1, 1]]},
                      {"ok": True, "points": [[5, 5]]}):
            self.assertEqual(core.path_points(route), [])


class BatteryTest(unittest.TestCase):
    def snapshot(self, reachable=True, age=1.0, **tractor):
        return {"tractors": [{"id": "t1", "soc_pct": 55.0, **tractor}],
                "observed": {"t1": {"ts": T0 - age, "reachable": reachable}}}

    def test_percentage_is_a_fraction_and_the_stamp_is_the_read(self):
        got = core.battery_states(self.snapshot(charging=True), T0)["t1"]
        self.assertAlmostEqual(got["percentage"], 0.55)
        self.assertEqual((got["stamp"], got["fresh"], got["status"]),
                         (T0 - 1.0, True, core.STATUS_CHARGING))

    def test_a_device_that_does_not_answer_is_not_fresh(self):
        for snap in (self.snapshot(reachable=False), self.snapshot(age=60.0),
                     {"tractors": [{"id": "t1", "soc_pct": 55.0}]}):
            got = core.battery_states(snap, T0)["t1"]
            self.assertFalse(got["fresh"])
            self.assertEqual(got["status"], core.STATUS_UNKNOWN)

    def test_unknown_charge_is_not_zero(self):
        self.assertIsNone(core.battery_states(self.snapshot(soc_pct=None), T0)["t1"]["percentage"])
        self.assertEqual(core.battery_states(None, T0), {})

    def test_status_words(self):
        for more, want in (({}, core.STATUS_NOT_CHARGING), ({"discharging": True}, core.STATUS_DISCHARGING),
                           ({"charging": True, "soc_pct": 100.0}, core.STATUS_FULL)):
            self.assertEqual(core.battery_states(self.snapshot(**more), T0)["t1"]["status"], want)

    def test_only_tractors_of_the_simulation(self):
        """A replayed recording also appears in the fleet; it is no live battery."""
        self.assertEqual(core.battery_states(self.snapshot(), T0, only=["tractor_9"]), {})


class DiagnosticsTest(unittest.TestCase):
    def rows(self, **over):
        facts = dict(reason=None, state=core.tractor_state(row(), T0), battery=None, missed=0,
                     session="launch:a", engine="mujoco", farm_time="08:05", now=T0 + 0.5,
                     camera_topics=["camera/front/image_raw"])
        return {r["name"].rsplit("/", 1)[1]: r for r in core.diagnostics("t1", **{**facts, **over})}

    def test_levels(self):
        self.assertEqual(self.rows()["motion"]["level"], core.OK)
        self.assertEqual(self.rows(missed=4)["motion"]["level"], core.WARN)
        self.assertEqual(self.rows(reason="stale")["motion"]["level"], core.ERROR)
        self.assertEqual(self.rows(reason="no_session")["motion"]["level"], core.STALE)
        self.assertEqual(self.rows()["battery"]["level"], core.STALE)

    def test_the_farm_clock_is_a_named_value_and_no_stamp(self):
        self.assertEqual(self.rows()["motion"]["values"]["farm_time"], "08:05")

    def test_missing_cameras_are_said_to_be_missing(self):
        cameras = self.rows()["cameras"]
        self.assertIn("no running simulator reports camera topics", cameras["message"])
        self.assertEqual((cameras["level"], cameras["values"]["topics"]),
                         (core.OK, "camera/front/image_raw"))

    def test_an_engine_without_a_renderer_says_why_and_that_is_no_fault(self):
        cameras = self.rows(cameras={
            "available": False, "reason": "no_renderer",
            "detail": "This engine computes motion on the processor and renders nothing."})["cameras"]
        self.assertEqual(cameras["level"], core.OK)
        self.assertIn("renders nothing", cameras["message"])
        self.assertEqual(cameras["values"]["reason"], "no_renderer")

    @staticmethod
    def isaac(**states):
        return {"available": True, "mode": "on_demand", "rate_hz": 5.0, "sync": "reference_time",
                "network": {"domain_id": "42", "scope": "loopback", "where": "Isaac Sim's node"},
                "streams": {"t1": {name: {"state": state, "subscribers": int(state != "idle"),
                                          "rate_hz": 5.0 if state == "publishing" else 0.0}
                                   for name, state in states.items()}}}

    def test_cameras_on_demand_say_who_is_served(self):
        cameras = self.rows(cameras=self.isaac(front="publishing", rear="idle"))["cameras"]
        self.assertEqual(cameras["level"], core.OK)
        self.assertEqual(cameras["message"],
                         "front publishing at 5.0 Hz; rear on demand, nobody subscribes.")
        self.assertEqual((cameras["values"]["scope"], cameras["values"]["domain_id"],
                          cameras["values"]["front_subscribers"], cameras["values"]["rear_subscribers"]),
                         ("loopback", "42", "1", "0"))

    def test_a_subscribed_camera_that_is_not_rendered_is_a_warning(self):
        for state, words in (("refused", "more cameras are subscribed"),
                             ("failed", "could not be rendered")):
            cameras = self.rows(cameras=self.isaac(front="publishing", rear=state))["cameras"]
            self.assertEqual(cameras["level"], core.WARN, state)
            self.assertIn(words, cameras["message"])
        # Another tractor's cameras are not this one's.
        other = core.camera_status("t9", self.isaac(front="publishing"))
        self.assertEqual(other[0], core.OK)
        self.assertIn("no camera on this tractor", other[1])


class NamesTest(unittest.TestCase):
    def test_frames_are_globally_unique(self):
        frames = {topics.frame(t, f) for t in ("tractor_1", "tractor_2")
                  for f in ("odom", "base_link", "trailer_link")}
        self.assertEqual(len(frames), 6)
        self.assertIn("tractor_1/base_link", frames)

    def test_any_device_id_gives_a_legal_topic(self):
        self.assertEqual(topics.tractor("tractor_1", "odom"), "/harvest/tractors/tractor_1/odom")
        for odd in ("9-lives", "köln traktor", ""):
            self.assertRegex(topics.tractor(odd, "odom"), r"^/harvest/tractors/[A-Za-z_][A-Za-z0-9_]*/odom$")

    def test_every_measurement_is_described(self):
        for suffix, (kind, rate, stamp, meaning) in topics.PER_TRACTOR.items():
            self.assertRegex(kind, r"^[a-z_]+/msg/[A-Za-z]+$")
            self.assertTrue(stamp and meaning, suffix)
        self.assertFalse(set(topics.PER_TRACTOR) & set(topics.CAMERA_TOPICS))


class PublisherTest(unittest.TestCase):
    """Orion-LD announces a writer of its own for every topic it maps."""
    BROKER, NODE = (core.BARE, b"broker"), ("harvest_fleet_bridge", b"node")

    def test_the_broker_is_no_second_publisher(self):
        writers, readers = core.without_broker(
            [self.BROKER, self.NODE], [self.BROKER, ("harvest_ros_probe", b"probe")])
        self.assertEqual((writers, readers), ([self.NODE], [("harvest_ros_probe", b"probe")]))

    def test_every_other_publisher_counts(self):
        for rival in (("harvest_fleet_bridge", b"another"), (core.BARE, b"a DDS program")):
            writers, _ = core.without_broker([self.BROKER, self.NODE, rival], [self.BROKER])
            self.assertEqual(writers, [self.NODE, rival])


    def test_a_crashed_node_is_no_second_publisher(self):
        """DDS announces it for 20 s more, beside the one in its place."""
        rivals, topic = core.Rivals(), "/harvest/grid/draw_kw"
        self.assertEqual([rivals.feed([topic], float(t)) for t in range(0, 20, 2)], [[]] * 10)
        self.assertEqual(rivals.feed([], 21.0), [])
        self.assertEqual([rivals.feed([topic], t) for t in (30.0, 50.0, 56.0)], [[], [], [topic]])


class ReadOnlyTest(unittest.TestCase):
    def test_telemetry_and_probe_cannot_command_the_farm(self):
        """The new nodes know no command topic and no writing route."""
        package = REPO / "ros2_ws" / "src" / "harvest_ros" / "harvest_ros"
        for name in ("telemetry.py", "probe.py", "telemetry_core.py"):
            text = (package / name).read_text(encoding="utf-8")
            for word in ("FLEET_COMMAND", "SIM_COMMAND", "/api/fleet/command", "/api/tasks",
                         "/api/simulator/start", "subprocess"):
                self.assertNotIn(word, text, name)
        self.assertNotIn("create_subscription", (package / "telemetry.py").read_text())
        self.assertNotIn("create_publisher", (package / "probe.py").read_text())

    def test_what_the_broker_takes_in_is_offered_so_that_it_always_hears_it(self):
        """Its reader asks for the QoS of whoever was first on the topic.  Shown
        with the real one in scripts/validate_dds.py, part ``harvest``."""
        text = (REPO / "ros2_ws/src/harvest_ros/harvest_ros/bridge.py").read_text(encoding="utf-8")
        self.assertIn("mapped_qos(depth) if depth else state_qos()", text)
        self.assertNotIn("telemetry_qos", text)
        qos = (REPO / "ros2_ws/src/harvest_ros/harvest_ros/qos.py").read_text(encoding="utf-8")
        for name in ("state_qos", "mapped_qos"):
            body = qos.split(f"def {name}(", 1)[1].split("\ndef ", 1)[0]
            self.assertIn("ReliabilityPolicy.RELIABLE", body)
            self.assertIn("DurabilityPolicy.TRANSIENT_LOCAL", body)

    def test_the_bridge_does_not_even_subscribe_when_read_only(self):
        text = (REPO / "ros2_ws/src/harvest_ros/harvest_ros/bridge.py").read_text(encoding="utf-8")
        guarded = text.split('self.get_parameter("accept_commands").value)', 1)
        self.assertNotIn("create_subscription", guarded[0])
        self.assertRegex(guarded[1], r"if commands:\n\s+self\._pub_ack = [\s\S]+?create_subscription")


if __name__ == "__main__":
    unittest.main()
