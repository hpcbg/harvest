"""Browser-preview tests: frame format, producer worker, relay and HTTP routes.

CPU-only.  The camera is ``tests/support/fake_preview_producer.py`` -- a
deterministic fixture whose frames are flat colours with a frame number -- so
nothing here needs Isaac Sim or a GPU, and NOTHING HERE IS EVIDENCE THAT THE
ISAAC CAPTURE WORKS.  That is checked on a GPU host with
``./scripts/run_isaac_sim.sh --self-test-preview`` (see the Isaac README).
"""
import http.client
import io
import json
import os
import socket
import sys
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

import server
from harvest_integrations.visualization import access, frames, producer, relay
from tests.support import fake_preview_producer as fake

try:
    from PIL import Image
    HAVE_PIL = True
except ImportError:                                           # pragma: no cover
    HAVE_PIL = False

needs_pil = unittest.skipUnless(HAVE_PIL, "Pillow not installed")


class FakeClock:
    """Monotonic and wall time that only move when a test says so."""

    def __init__(self):
        self.t = 1000.0

    def mono(self):
        return self.t

    def wall(self):
        return 1_700_000_000.0 + self.t

    def advance(self, seconds):
        self.t += seconds


def _wait_until(predicate, timeout=5.0, step=0.02):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(step)
    return predicate()


# --------------------------------------------------------------------------- #
#  Wire format
# --------------------------------------------------------------------------- #
@needs_pil
class TestFrameFormat(unittest.TestCase):
    def _blob(self, **over):
        fields = dict(session_id="a" * 16, sequence=3, width=320, height=180,
                      captured_unix=123.5, source="fixture", jpeg=fake.render(3))
        fields.update(over)
        return frames.pack_frame(**fields)

    def test_round_trip(self):
        frame = frames.unpack_frame(self._blob())
        self.assertEqual((frame.session_id, frame.sequence, frame.width, frame.height),
                         ("a" * 16, 3, 320, 180))
        self.assertEqual(frame.source, "fixture")
        self.assertTrue(frames.is_jpeg(frame.jpeg))

    def test_rejects_malformed(self):
        good = self._blob()
        bad = {
            "empty": b"",
            "no magic": b"JUNK" + good,
            "truncated jpeg": good[:-10],
            "trailing bytes": good + b"xx",
            "not json": frames.MAGIC + b"{nope\n" + fake.render(1),
            "html": b"<html>not a frame</html>",
        }
        for name, blob in bad.items():
            with self.subTest(name), self.assertRaises(frames.FrameError):
                frames.unpack_frame(blob)

    def test_pack_refuses_bad_fields(self):
        for over in ({"session_id": "../../etc"}, {"source": "desktop"},
                     {"jpeg": b"not a jpeg"}):
            with self.subTest(over=list(over)), self.assertRaises(frames.FrameError):
                self._blob(**over)

    def test_header_is_bounded(self):
        blob = frames.MAGIC + b"x" * (frames.MAX_HEADER_BYTES + 100) + b"\n"
        with self.assertRaises(frames.FrameError):
            frames.unpack_frame(blob)


# --------------------------------------------------------------------------- #
#  Settings
# --------------------------------------------------------------------------- #
class TestPreviewSettings(unittest.TestCase):
    def test_defaults(self):
        s = producer.PreviewSettings.from_env({})
        self.assertTrue(s.enabled)
        self.assertEqual((s.fps, s.quality, s.max_width, s.max_height),
                         (5.0, 75, 960, 540))

    def test_opt_out_and_overrides(self):
        s = producer.PreviewSettings.from_env({
            "HARVEST_ISAAC_PREVIEW": "0", "HARVEST_ISAAC_PREVIEW_FPS": "2.5",
            "HARVEST_ISAAC_PREVIEW_QUALITY": "60",
            "HARVEST_ISAAC_PREVIEW_SIZE": "640x360"})
        self.assertFalse(s.enabled)
        self.assertEqual((s.fps, s.quality, s.max_width, s.max_height),
                         (2.5, 60, 640, 360))

    def test_invalid_values_are_errors_not_silent_defaults(self):
        for env in ({"HARVEST_ISAAC_PREVIEW_FPS": "fast"},
                    {"HARVEST_ISAAC_PREVIEW_FPS": "500"},
                    {"HARVEST_ISAAC_PREVIEW_QUALITY": "101"},
                    {"HARVEST_ISAAC_PREVIEW_SIZE": "huge"},
                    {"HARVEST_ISAAC_PREVIEW_SIZE": "9000x9000"},
                    {"HARVEST_ISAAC_PREVIEW": "maybe"}):
            with self.subTest(env=env), self.assertRaises(ValueError):
                producer.PreviewSettings.from_env(env)

    def test_fit_preserves_proportions_and_never_enlarges(self):
        self.assertEqual(producer.fit_within(1280, 720, 960, 540), (960, 540))
        self.assertEqual(producer.fit_within(1000, 1000, 960, 540), (540, 540))
        self.assertEqual(producer.fit_within(2560, 1080, 960, 540), (960, 405))
        self.assertEqual(producer.fit_within(640, 360, 960, 540), (640, 360))


# --------------------------------------------------------------------------- #
#  Producer worker
# --------------------------------------------------------------------------- #
class TestFramePublisher(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.logs = []

    def _publisher(self, encoder=None, **over):
        settings = producer.PreviewSettings(directory=self.tmp.name, **over)
        pub = producer.FramePublisher(settings, source="fixture", encoder=encoder,
                                      log=self.logs.append).start()
        self.addCleanup(pub.close)
        return pub

    def _status(self):
        return frames.read_status(Path(self.tmp.name) / frames.STATUS_FILE)

    @needs_pil
    def test_slow_encoder_never_blocks_submit_and_drops_superseded(self):
        jpeg = fake.render(1)

        def slow(pixels, width, height, **_):
            time.sleep(0.08)
            return jpeg, width, height

        pub = self._publisher(encoder=slow)
        worst = 0.0
        for _ in range(40):
            started = time.perf_counter()
            self.assertTrue(pub.submit(b"\0" * 16, 2, 2))
            worst = max(worst, time.perf_counter() - started)
            time.sleep(0.005)
        self.assertLess(worst, 0.05, "submit must not wait for the encoder")
        _wait_until(lambda: pub.sequence >= 2)
        self.assertGreater(pub.dropped, 20)
        self.assertLess(pub.sequence, 10)

    @needs_pil
    def test_real_encode_resizes_in_proportion(self):
        pub = self._publisher()
        self.assertEqual(self._status()["state"], "starting")
        pixels = bytes([10, 200, 30, 255]) * (1280 * 360) + bytes([200, 20, 20, 255]) * (1280 * 360)
        pub.submit(pixels, 1280, 720)
        self.assertTrue(_wait_until(lambda: pub.sequence == 1))
        frame = frames.unpack_frame((Path(self.tmp.name) / frames.FRAME_FILE).read_bytes())
        self.assertEqual((frame.width, frame.height), (960, 540))
        image = Image.open(io.BytesIO(frame.jpeg))
        self.assertEqual(image.size, (960, 540))
        top, bottom = image.getpixel((480, 100)), image.getpixel((480, 440))
        self.assertGreater(top[1], 150)        # green on top: not flipped, not BGR
        self.assertGreater(bottom[0], 150)     # red below
        self.assertTrue(_wait_until(lambda: self._status()["state"] == "running"))

    @needs_pil
    def test_blank_frame_is_not_published(self):
        pub = self._publisher()
        pub.submit(bytes([0, 0, 0, 255]) * (64 * 36), 64, 36)
        time.sleep(0.3)
        self.assertEqual(pub.sequence, 0)
        self.assertFalse((Path(self.tmp.name) / frames.FRAME_FILE).exists())
        self.assertEqual(pub.stats()["reason"], "waiting_for_first_frame")

    def test_missing_encoder_is_reported_and_stops_capture(self):
        def unavailable(*_a, **_k):
            raise producer.EncoderUnavailable("No module named 'PIL'")

        pub = self._publisher(encoder=unavailable)
        pub.submit(b"\0" * 16, 2, 2)
        self.assertTrue(_wait_until(lambda: not pub.accepting))
        self.assertFalse(pub.submit(b"\0" * 16, 2, 2))
        self.assertTrue(_wait_until(
            lambda: (self._status() or {}).get("reason") == "encoder_unavailable"))
        self.assertEqual(self._status()["state"], "error")
        self.assertTrue(any("encoder_unavailable" in line for line in self.logs))

    def test_encode_failure_keeps_running_and_logs_rate_limited(self):
        def broken(*_a, **_k):
            raise RuntimeError("secret /home/user/path")

        pub = self._publisher(encoder=broken)
        for _ in range(10):
            pub.submit(b"\0" * 16, 2, 2)
            time.sleep(0.02)
        self.assertTrue(pub.accepting)
        self.assertEqual(pub.stats()["reason"], "encode_failed")
        self.assertEqual(sum("encode_failed" in line for line in self.logs), 1)
        # The detail goes to the log only -- never into the shared status file.
        self.assertTrue(_wait_until(lambda: (self._status() or {}).get("state") == "error", 3))
        self.assertNotIn("secret", json.dumps(self._status()))

    def test_disabled_says_so_and_captures_nothing(self):
        pub = self._publisher(enabled=False)
        self.assertFalse(pub.accepting)
        self.assertEqual(self._status()["state"], "disabled")
        self.assertEqual(self._status()["reason"], "preview_disabled")
        self.assertFalse(pub.submit(b"\0" * 16, 2, 2))
        # The notice is kept fresh for as long as the simulator runs; written
        # once, the relay would call the producer dead five seconds later.
        first = self._status()["heartbeat_unix"]
        self.assertTrue(_wait_until(
            lambda: (self._status() or {}).get("heartbeat_unix", first) > first, 4))
        self.assertEqual(self._status()["state"], "disabled")
        self.assertFalse((Path(self.tmp.name) / frames.FRAME_FILE).exists())
        pub.close()
        self.assertEqual(self._status()["state"], "stopped")

    @needs_pil
    def test_close_removes_the_frame_and_says_stopped(self):
        pub = self._publisher(encoder=lambda p, w, h, **_: (fake.render(1), w, h))
        pub.submit(b"\0" * 16, 320, 180)
        self.assertTrue(_wait_until(lambda: pub.sequence == 1))
        pub.close()
        pub.close()                                  # idempotent
        self.assertFalse((Path(self.tmp.name) / frames.FRAME_FILE).exists())
        self.assertEqual(self._status()["state"], "stopped")
        self.assertFalse(pub.submit(b"\0" * 16, 2, 2))

    def test_unwritable_directory_does_not_raise(self):
        settings = producer.PreviewSettings(directory="/proc/harvest-nope/x")
        pub = producer.FramePublisher(settings, log=self.logs.append).start()
        self.assertFalse(pub.accepting)
        pub.close()


# --------------------------------------------------------------------------- #
#  Relay state machine (fake clocks, polled by hand: no threads, no sleeps)
# --------------------------------------------------------------------------- #
@needs_pil
class TestRelayStates(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.clock = FakeClock()
        self.relay = relay.PreviewRelay(self.tmp.name, monotonic=self.clock.mono,
                                        wall=self.clock.wall)
        self.cam = fake.FakeProducer(self.tmp.name, fps=5.0)

    def _publish(self, **kw):
        number = self.cam.publish(captured_unix=self.clock.wall(), **kw)
        self.cam.write_status("running", heartbeat_unix=self.clock.wall())
        self.relay.poll_once()
        return number

    def test_no_producer(self):
        self.relay.poll_once()
        status = self.relay.status()
        self.assertEqual((status["state"], status["reason"]), ("unavailable", "no_producer"))
        self.assertEqual(status["message"], "No live camera is connected.")
        for key in ("session_id", "sequence", "age_ms", "width", "height", "source"):
            self.assertIsNone(status[key], key)
        self.assertIsNone(self.relay.current())

    def test_missing_directory_is_just_unavailable(self):
        gone = relay.PreviewRelay(os.path.join(self.tmp.name, "absent"))
        gone.poll_once()
        self.assertEqual(gone.status()["state"], "unavailable")

    def test_starting_then_first_frame(self):
        self.cam.write_status("starting", "waiting_for_scene",
                              heartbeat_unix=self.clock.wall())
        self.relay.poll_once()
        status = self.relay.status()
        self.assertEqual((status["state"], status["reason"]),
                         ("starting", "waiting_for_scene"))
        self.assertEqual(status["session_id"], self.cam.session_id)
        self.assertIsNone(status["sequence"])

        self._publish()
        status = self.relay.status()
        self.assertEqual(status["state"], "live")
        self.assertIsNone(status["reason"])
        self.assertEqual((status["sequence"], status["width"], status["height"]),
                         (1, 320, 180))
        self.assertEqual(status["source"], "fixture")
        self.assertEqual(status["age_ms"], 0)
        generation, frame = self.relay.current()
        self.assertEqual(frame.sequence, 1)

    def test_a_stationary_camera_is_still_live(self):
        # Identical pixels, new sequence numbers: freshness follows the
        # producer's frames, not whether the picture changed.
        for _ in range(5):
            self._publish(sequence=None)
            self.clock.advance(1.0)
        self.assertEqual(self.relay.status()["state"], "live")

    def test_stale_transition_and_rereads_never_refresh(self):
        self._publish()
        self.clock.advance(4.0)
        self.relay.poll_once()
        self.assertEqual(self.relay.status()["state"], "live")
        self.assertEqual(self.relay.status()["age_ms"], 4000)

        self.clock.advance(2.0)
        for _ in range(20):                       # reading the same file again ...
            self.relay.poll_once()
            self.relay.status()
            self.relay.current()
        status = self.relay.status()              # ... makes nothing younger
        self.assertEqual(status["state"], "stale")
        self.assertEqual(status["reason"], "producer_silent")
        self.assertEqual(status["age_ms"], 6000)
        self.assertEqual(status["sequence"], 1)
        self.assertIsNone(self.relay.current())
        self.assertFalse(self.relay.is_fresh())

    def test_touching_the_file_does_not_refresh_it(self):
        self._publish()
        self.clock.advance(6.0)
        path = Path(self.tmp.name) / frames.FRAME_FILE
        path.write_bytes(path.read_bytes())        # new mtime, same (session, seq)
        self.relay.poll_once()
        self.assertEqual(self.relay.status()["state"], "stale")
        self.assertEqual(self.relay.status()["age_ms"], 6000)

    def test_initial_age_counts(self):
        # A frame captured 4 s before the relay first saw it has 1 s left.
        self.cam.publish(captured_unix=self.clock.wall() - 4.0)
        self.relay.poll_once()
        self.assertEqual(self.relay.status()["state"], "live")
        self.assertEqual(self.relay.status()["age_ms"], 4000)
        self.clock.advance(1.5)
        self.assertNotEqual(self.relay.status()["state"], "live")

    def test_stale_threshold_is_three_frame_intervals_when_longer(self):
        self.assertEqual(relay.stale_after_s(5), 5.0)
        self.assertEqual(relay.stale_after_s(0.5), 6.0)
        self.assertEqual(relay.stale_after_s(None), 5.0)
        slow = fake.FakeProducer(self.tmp.name, fps=0.25)
        slow.publish(captured_unix=self.clock.wall())
        slow.write_status("running", heartbeat_unix=self.clock.wall())
        self.relay.poll_once()
        self.clock.advance(10.0)
        slow.write_status("running", heartbeat_unix=self.clock.wall())
        self.relay.poll_once()
        self.assertEqual(self.relay.status()["stale_after_ms"], 12000)
        self.assertEqual(self.relay.status()["state"], "live")

    def test_leftover_file_from_a_previous_session_is_rejected(self):
        self.cam.publish(captured_unix=self.clock.wall() - 3600.0)
        self.cam.write_status("running", heartbeat_unix=self.clock.wall() - 3600.0)
        self.relay.poll_once()
        status = self.relay.status()
        self.assertEqual((status["state"], status["reason"]),
                         ("unavailable", "previous_session"))
        self.assertIsNone(self.relay.current())
        for key in ("session_id", "sequence", "age_ms", "width", "source"):
            self.assertIsNone(status[key], key)

    def test_restart_with_sequence_reset_recovers(self):
        for _ in range(7):
            self._publish()
        first = self.relay.status()
        self.assertEqual(first["sequence"], 7)
        self.clock.advance(30.0)
        self.assertEqual(self.relay.status()["state"], "stale")

        self.cam.restart()                         # new process: new id, seq 1
        self._publish()
        status = self.relay.status()
        self.assertEqual(status["state"], "live")
        self.assertEqual(status["sequence"], 1)
        self.assertNotEqual(status["session_id"], first["session_id"])

    def test_older_sequence_in_same_session_is_ignored(self):
        for _ in range(3):
            self._publish()
        generation, _ = self.relay.current()
        self.clock.advance(1.0)
        self._publish(sequence=2)
        self.assertEqual(self.relay.current()[0], generation)
        self.assertEqual(self.relay.status()["sequence"], 3)
        self.assertEqual(self.relay.status()["age_ms"], 1000)

    def test_invalid_data_is_an_error_and_is_never_served(self):
        samples = {
            "garbage": b"\x00\x01\x02 definitely not a frame",
            "html": b"<html><body>404</body></html>",
            "truncated": frames.pack_frame(
                session_id="b" * 16, sequence=1, width=320, height=180,
                captured_unix=self.clock.wall(), source="fixture",
                jpeg=fake.render(1))[:-40],
            "oversized": b"x" * (frames.MAX_JPEG_BYTES + frames.MAX_HEADER_BYTES + 100),
        }
        for name, blob in samples.items():
            with self.subTest(name):
                self.cam.write_raw(blob)
                self.relay.poll_once()
                status = self.relay.status()
                self.assertEqual((status["state"], status["reason"]),
                                 ("error", "invalid_frame"))
                self.assertIsNone(self.relay.current())

    def test_invalid_data_after_live_recovers_with_next_good_frame(self):
        self._publish()
        self.cam.write_raw(b"corrupt")
        self.relay.poll_once()
        self.assertEqual(self.relay.status()["state"], "live")   # last good frame, still fresh
        self._publish()
        self.assertEqual(self.relay.status()["sequence"], 2)

    def test_producer_reported_states(self):
        cases = [
            ("disabled", "preview_disabled", "disabled", "preview_disabled"),
            ("error", "encoder_unavailable", "error", "encoder_unavailable"),
            ("error", "camera_not_selected", "error", "camera_not_selected"),
            # A reason outside the vocabulary is never echoed to a browser.
            ("error", "Traceback: /home/secret/path.py", "error", "capture_failed"),
            ("starting", "waiting_for_first_frame", "starting", "waiting_for_first_frame"),
            ("stopped", "producer_stopped", "unavailable", "producer_stopped"),
        ]
        for pstate, preason, state, reason in cases:
            with self.subTest(pstate=pstate, preason=preason):
                self.clock.advance(1.0)
                self.cam.write_status(pstate, preason, heartbeat_unix=self.clock.wall())
                self.relay.poll_once()
                status = self.relay.status()
                self.assertEqual((status["state"], status["reason"]), (state, reason))
                self.assertNotIn("secret", json.dumps(status))
                self.assertTrue(status["message"])
                self.assertTrue(status["operator_fix"])

    def test_silent_producer_heartbeat_expires(self):
        self.cam.write_status("starting", "waiting_for_scene",
                              heartbeat_unix=self.clock.wall())
        self.relay.poll_once()
        self.assertEqual(self.relay.status()["state"], "starting")
        self.clock.advance(relay.HEARTBEAT_STALE_S + 1)
        self.relay.poll_once()                    # same file, same heartbeat value
        self.assertEqual(self.relay.status()["reason"], "no_producer")

    def test_frames_stop_while_producer_alive(self):
        self._publish()
        for _ in range(8):
            self.clock.advance(1.0)
            self.cam.write_status("running", heartbeat_unix=self.clock.wall())
            self.relay.poll_once()
        status = self.relay.status()
        self.assertEqual((status["state"], status["reason"]), ("stale", "frames_stopped"))

    def test_clean_stop_removes_the_picture(self):
        self._publish()
        self.cam.stop(clean=True)
        self.relay.poll_once()
        status = self.relay.status()
        self.assertEqual((status["state"], status["reason"]),
                         ("unavailable", "producer_stopped"))
        self.assertIsNone(self.relay.current())

    def test_disabled_relay(self):
        off = relay.PreviewRelay(self.tmp.name, enabled=False)
        self._publish()
        off.poll_once()
        self.assertEqual(off.status()["reason"], "relay_disabled")
        self.assertIsNone(off.current())

    def test_viewer_slots_are_bounded(self):
        small = relay.PreviewRelay(self.tmp.name, max_viewers=2)
        self.assertTrue(small.acquire_viewer())
        self.assertTrue(small.acquire_viewer())
        self.assertFalse(small.acquire_viewer())
        small.release_viewer()
        self.assertTrue(small.acquire_viewer())
        for _ in range(5):
            small.release_viewer()
        self.assertEqual(small.viewers, 0)


# --------------------------------------------------------------------------- #
#  Same-origin rule
# --------------------------------------------------------------------------- #
class TestPreviewAccess(unittest.TestCase):
    def test_same_origin_rule(self):
        host = {"Host": "farm.example:8765"}
        cases = [
            ({}, True),                                               # curl, tests
            ({"Sec-Fetch-Site": "same-origin"}, True),
            ({"Sec-Fetch-Site": "none"}, True),                       # address bar
            ({"Sec-Fetch-Site": "cross-site"}, False),
            ({"Sec-Fetch-Site": "same-site"}, False),
            ({"Origin": "http://farm.example:8765"}, True),
            ({"Origin": "http://evil.example"}, False),
            ({"Origin": "null"}, False),                              # file://, sandbox
            ({"Referer": "http://farm.example:8765/"}, True),
            ({"Referer": "http://evil.example/page"}, False),
            ({"Origin": "https://proxy.example", "X-Forwarded-Host": "proxy.example"}, True),
        ]
        for extra, expected in cases:
            with self.subTest(extra=extra):
                self.assertEqual(access.same_origin_request({**host, **extra}), expected)

    def test_operator_allowlist(self):
        headers = {"Host": "internal:8765", "Origin": "https://farm.example",
                   "Sec-Fetch-Site": "cross-site"}
        self.assertFalse(access.same_origin_request(headers))
        self.assertTrue(access.same_origin_request(headers, ("https://farm.example",)))


# --------------------------------------------------------------------------- #
#  HTTP: the real Handler on an ephemeral port, the fixture as its camera
# --------------------------------------------------------------------------- #
def _read_part(fp):
    """One multipart part from a raw response body -> (headers, body bytes)."""
    boundary = fp.readline()
    if boundary == b"--harvestframe--\r\n":
        return None, None
    if boundary != b"--harvestframe\r\n":
        raise AssertionError(f"bad boundary line {boundary!r}")
    headers = {}
    while True:
        line = fp.readline()
        if not line.endswith(b"\r\n"):
            raise AssertionError(f"header line without CRLF: {line!r}")
        if line == b"\r\n":
            break
        name, _, value = line.decode("ascii").partition(":")
        headers[name.strip().lower()] = value.strip()
    body = fp.read(int(headers["content-length"]))
    if fp.read(2) != b"\r\n":
        raise AssertionError("part not terminated by CRLF")
    return headers, body


def _fixture_number(jpeg):
    """Which fixture frame is this?  Recovered from its colour."""
    pixel = Image.open(io.BytesIO(jpeg)).convert("RGB").getpixel((160, 120))
    return min(range(len(fake.PALETTE)),
               key=lambda i: sum((a - b) ** 2 for a, b in zip(fake.PALETTE[i], pixel)))


@needs_pil
class TestVisualizationHttp(unittest.TestCase):
    STALE_S = 0.8

    @classmethod
    def setUpClass(cls):
        cls.httpd = ThreadingHTTPServer(("127.0.0.1", 0), server.Handler)
        cls.port = cls.httpd.server_address[1]
        cls.base = f"http://127.0.0.1:{cls.port}"
        cls.thread = threading.Thread(target=cls.httpd.serve_forever, daemon=True)
        cls.thread.start()
        cls._saved = (server._PREVIEW, relay.MIN_STALE_AFTER_S,
                      relay.HEARTBEAT_STALE_S, server._PREVIEW_WRITE_TIMEOUT_S)
        relay.MIN_STALE_AFTER_S = cls.STALE_S          # keep the suite quick
        relay.HEARTBEAT_STALE_S = cls.STALE_S

    @classmethod
    def tearDownClass(cls):
        (server._PREVIEW, relay.MIN_STALE_AFTER_S, relay.HEARTBEAT_STALE_S,
         server._PREVIEW_WRITE_TIMEOUT_S) = cls._saved
        cls.httpd.shutdown()
        cls.thread.join(timeout=5)
        cls.httpd.server_close()

    def setUp(self):
        # Other test modules report simulated clients to the server's shared
        # registry; start each test with none, and put them back afterwards.
        if server._CLIENTS is not None:
            saved_clients = dict(server._CLIENTS._status)
            server._CLIENTS._status.clear()
            self.addCleanup(server._CLIENTS._status.update, saved_clients)
            self.addCleanup(server._CLIENTS._status.clear)
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.relay = relay.PreviewRelay(self.tmp.name, poll_s=0.01,
                                        max_viewers=4).start()
        server._PREVIEW = self.relay
        self.addCleanup(self.relay.close)
        self.cam = fake.FakeProducer(self.tmp.name, fps=20.0)
        self._pump_stop = threading.Event()
        self._pump_thread = None

    def tearDown(self):
        self._stop_pump()

    # -- helpers ------------------------------------------------------------
    def _pump(self, fps=20.0):
        """Publish fixture frames in the background until stopped."""
        def run():
            while not self._pump_stop.is_set():
                self.cam.publish()
                self.cam.write_status("running")
                self._pump_stop.wait(1.0 / fps)
        self._pump_stop.clear()
        self._pump_thread = threading.Thread(target=run, daemon=True)
        self._pump_thread.start()
        self.assertTrue(_wait_until(self.relay.is_fresh))

    def _stop_pump(self):
        self._pump_stop.set()
        if self._pump_thread is not None:
            self._pump_thread.join(timeout=2)
            self._pump_thread = None

    def _get(self, path, headers=None, timeout=5):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=timeout)
        conn.request("GET", path, headers=headers or {})
        return conn, conn.getresponse()

    def _json(self, path="/api/visualization", headers=None):
        conn, resp = self._get(path, headers)
        try:
            return resp.status, dict(resp.getheaders()), json.loads(resp.read())
        finally:
            conn.close()

    # -- status -------------------------------------------------------------
    def test_status_is_json_even_with_no_producer(self):
        status, headers, doc = self._json()
        self.assertEqual(status, 200)
        self.assertEqual(doc["schema"], "harvest-visualization/1.0")
        self.assertEqual(doc["preview"]["state"], "unavailable")
        self.assertEqual(doc["preview"]["reason"], "no_producer")
        self.assertIn(doc["mode"], ("none", "unknown"))
        self.assertEqual(doc["stream_path"], "api/visualization/stream.mjpg")
        self.assertEqual(doc["snapshot_path"], "api/visualization/frame.jpg")
        self.assertFalse(doc["native"]["configured"])
        for key in ("session_id", "sequence", "age_ms", "width", "height"):
            self.assertIn(key, doc["preview"])
            self.assertIsNone(doc["preview"][key])
        # Same-origin data: no CORS grant, and browsers may not embed it elsewhere.
        self.assertNotIn("Access-Control-Allow-Origin", headers)
        self.assertEqual(headers["Cross-Origin-Resource-Policy"], "same-origin")
        self.assertIn("no-store", headers["Cache-Control"])

    def test_status_with_frames_reports_the_fixture_as_a_fixture(self):
        self._pump()
        _, _, doc = self._json()
        preview = doc["preview"]
        self.assertEqual(preview["state"], "live")
        self.assertEqual(preview["source"], "fixture")
        self.assertEqual(doc["mode"], "test-fixture")      # never "isaac"
        self.assertEqual((preview["width"], preview["height"]), (320, 180))
        self.assertEqual(preview["session_id"], self.cam.session_id)
        self.assertGreaterEqual(preview["sequence"], 1)
        self.assertLess(preview["age_ms"], 800)

    def test_status_exposes_no_paths_or_internals(self):
        self._pump()
        _, _, doc = self._json()
        text = json.dumps(doc)
        self.assertNotIn(self.tmp.name, text)
        self.assertNotIn("/dev/shm", text)
        self.assertNotIn("Traceback", text)
        self.assertNotIn("pid", doc["preview"])

    def test_cross_origin_requests_are_refused(self):
        self._pump()
        for path in ("/api/visualization", "/api/visualization/frame.jpg",
                     "/api/visualization/stream.mjpg"):
            for bad in ({"Origin": "http://evil.example"},
                        {"Sec-Fetch-Site": "cross-site"},
                        {"Origin": "null"},
                        {"Referer": "http://evil.example/x"}):
                with self.subTest(path=path, bad=bad):
                    conn, resp = self._get(path, bad)
                    body = resp.read()
                    conn.close()
                    self.assertEqual(resp.status, 403)
                    self.assertNotIn(b"\xff\xd8", body)
                    self.assertIsNone(resp.getheader("Access-Control-Allow-Origin"))
        conn, resp = self._get("/api/visualization/frame.jpg",
                               {"Sec-Fetch-Site": "same-origin",
                                "Referer": f"{self.base}/"})
        self.assertEqual(resp.status, 200)
        conn.close()
        self.assertEqual(self.relay.viewers, 0)

    def test_existing_routes_keep_their_cors_behaviour(self):
        conn, resp = self._get("/health", {"Origin": "http://elsewhere.example"})
        self.assertEqual(resp.status, 200)
        self.assertEqual(resp.getheader("Access-Control-Allow-Origin"), "*")
        conn.close()

    # -- snapshot -----------------------------------------------------------
    def test_snapshot_503_before_any_frame(self):
        for path in ("/api/visualization/frame.jpg", "/api/visualization/stream.mjpg"):
            with self.subTest(path=path):
                conn, resp = self._get(path)
                body = resp.read()
                conn.close()
                self.assertEqual(resp.status, 503)
                self.assertEqual(resp.getheader("Retry-After"), "2")
                self.assertLess(len(body), 200)
        self.assertEqual(self.relay.viewers, 0)

    def test_snapshot_is_one_valid_current_jpeg(self):
        self._pump()
        conn, resp = self._get("/api/visualization/frame.jpg")
        body = resp.read()
        conn.close()
        self.assertEqual(resp.status, 200)
        self.assertEqual(resp.getheader("Content-Type"), "image/jpeg")
        self.assertEqual(int(resp.getheader("Content-Length")), len(body))
        self.assertIn("no-store", resp.getheader("Cache-Control"))
        image = Image.open(io.BytesIO(body))
        image.load()
        self.assertEqual(image.size, (320, 180))

    def test_snapshot_refuses_a_stale_frame(self):
        self._pump()
        self._stop_pump()
        self.assertTrue(_wait_until(lambda: not self.relay.is_fresh(), 3))
        conn, resp = self._get("/api/visualization/frame.jpg")
        resp.read()
        conn.close()
        self.assertEqual(resp.status, 503)
        _, _, doc = self._json()
        self.assertEqual(doc["preview"]["state"], "stale")
        self.assertGreater(doc["preview"]["age_ms"], self.STALE_S * 1000)

    # -- stream -------------------------------------------------------------
    def test_multipart_stream_delivers_newer_frames_in_order(self):
        self._pump(fps=20)
        conn, resp = self._get("/api/visualization/stream.mjpg")
        self.assertEqual(resp.status, 200)
        self.assertEqual(resp.getheader("Content-Type"),
                         "multipart/x-mixed-replace; boundary=harvestframe")
        self.assertEqual(resp.getheader("X-Accel-Buffering"), "no")
        numbers = []
        for _ in range(8):
            headers, body = _read_part(resp.fp)
            self.assertEqual(headers["content-type"], "image/jpeg")
            self.assertTrue(frames.is_jpeg(body))
            numbers.append(_fixture_number(body))
        conn.close()
        # Colours cycle 0..5; consecutive parts must always move FORWARD through
        # the cycle (frames may be skipped, never repeated or reordered).
        steps = [(b - a) % 6 for a, b in zip(numbers, numbers[1:])]
        self.assertTrue(all(step != 0 for step in steps), numbers)
        self.assertGreaterEqual(len(set(numbers)), 3, numbers)

    def test_first_part_arrives_immediately(self):
        self.cam.publish()
        self.cam.write_status("running")
        self.assertTrue(_wait_until(self.relay.is_fresh))
        started = time.monotonic()
        conn, resp = self._get("/api/visualization/stream.mjpg")
        _, body = _read_part(resp.fp)
        self.assertLess(time.monotonic() - started, 0.5)
        self.assertTrue(frames.is_jpeg(body))
        conn.close()

    def test_stalled_source_closes_the_stream_cleanly(self):
        self._pump()
        conn, resp = self._get("/api/visualization/stream.mjpg", timeout=10)
        _read_part(resp.fp)
        self._stop_pump()                              # the camera goes quiet
        started = time.monotonic()
        while True:
            headers, _ = _read_part(resp.fp)
            if headers is None:                        # closing boundary
                break
        self.assertEqual(resp.fp.read(), b"")          # ... then EOF
        self.assertLess(time.monotonic() - started, self.STALE_S + 3)
        conn.close()
        self.assertTrue(_wait_until(lambda: self.relay.viewers == 0))

    def test_restart_with_sequence_reset_keeps_the_stream_and_status_follows(self):
        self._pump()
        conn, resp = self._get("/api/visualization/stream.mjpg")
        _read_part(resp.fp)
        _, _, before = self._json()
        self._stop_pump()
        self.cam.restart()                             # new session, sequence 1
        self._pump()
        for _ in range(3):
            _, body = _read_part(resp.fp)
            self.assertTrue(frames.is_jpeg(body))
        _, _, after = self._json()
        conn.close()
        self.assertEqual(after["preview"]["state"], "live")
        self.assertNotEqual(after["preview"]["session_id"],
                            before["preview"]["session_id"])
        self.assertLess(after["preview"]["sequence"], before["preview"]["sequence"] + 1000)

    def test_disconnect_releases_the_viewer_slot(self):
        self._pump()
        conn, resp = self._get("/api/visualization/stream.mjpg")
        _read_part(resp.fp)
        self.assertEqual(self.relay.viewers, 1)
        resp.close()
        conn.close()
        self.assertTrue(_wait_until(lambda: self.relay.viewers == 0, 5),
                        "slot not released after the browser went away")

    def test_concurrent_viewers_share_one_feed_and_are_bounded(self):
        self._pump(fps=10)
        polls_before = self.relay._generation
        open_conns = []
        try:
            for _ in range(4):                         # max_viewers=4
                conn, resp = self._get("/api/visualization/stream.mjpg")
                self.assertEqual(resp.status, 200)
                open_conns.append((conn, resp))
            self.assertEqual(self.relay.viewers, 4)

            conn, resp = self._get("/api/visualization/stream.mjpg")   # one too many
            resp.read()
            conn.close()
            self.assertEqual(resp.status, 503)
            self.assertEqual(resp.getheader("Retry-After"), "5")

            first = [_read_part(resp.fp)[1] for _, resp in open_conns]
            self.assertTrue(all(frames.is_jpeg(b) for b in first))
            for _ in range(3):
                for _, resp in open_conns:
                    _read_part(resp.fp)
            # /health, status and the snapshot stay responsive with every slot busy.
            started = time.monotonic()
            with urllib.request.urlopen(f"{self.base}/health", timeout=3) as r:
                self.assertEqual(r.status, 200)
            self.assertEqual(self._json()[0], 200)
            self.assertLess(time.monotonic() - started, 1.0)
            self.assertEqual(self._json()[2]["preview"]["viewers"], 4)
        finally:
            for conn, resp in open_conns:
                resp.close()
                conn.close()
        self.assertTrue(_wait_until(lambda: self.relay.viewers == 0, 5))
        # One upstream for all four: the relay accepted roughly one frame per
        # produced frame, not four times as many.
        self.assertLessEqual(self.relay._generation - polls_before, self.cam.sequence)

    def test_slow_client_is_dropped_and_never_blocks_health(self):
        server._PREVIEW_WRITE_TIMEOUT_S = 0.4
        # Big frames so the kernel buffers fill quickly: random noise at q95.
        noise = Image.frombytes("RGB", (1600, 900), os.urandom(1600 * 900 * 3))
        buffer = io.BytesIO()
        noise.save(buffer, format="JPEG", quality=95)
        jpeg = buffer.getvalue()
        self.assertGreater(len(jpeg), 500_000)
        stop = threading.Event()

        def flood():
            sequence = 0
            while not stop.is_set():
                sequence += 1
                self.cam.write_raw(frames.pack_frame(
                    session_id=self.cam.session_id, sequence=sequence, width=1600,
                    height=900, captured_unix=time.time(), source="fixture", jpeg=jpeg))
                stop.wait(0.02)

        thread = threading.Thread(target=flood, daemon=True)
        thread.start()
        self.addCleanup(thread.join, 2)
        self.addCleanup(stop.set)
        self.assertTrue(_wait_until(self.relay.is_fresh))

        sock = socket.socket()
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 4096)
        sock.connect(("127.0.0.1", self.port))
        sock.sendall(b"GET /api/visualization/stream.mjpg HTTP/1.0\r\n\r\n")
        self.addCleanup(sock.close)                    # ... and never reads
        self.assertTrue(_wait_until(lambda: self.relay.viewers == 1, 3))

        started = time.monotonic()
        with urllib.request.urlopen(f"{self.base}/health", timeout=3) as r:
            self.assertEqual(r.status, 200)
        self.assertLess(time.monotonic() - started, 1.0)

        self.assertTrue(_wait_until(lambda: self.relay.viewers == 0, 15),
                        "a client that never reads must lose its slot")

    def test_relay_shutdown_ends_open_streams(self):
        self._pump()
        conn, resp = self._get("/api/visualization/stream.mjpg", timeout=10)
        _read_part(resp.fp)
        self.relay.close()
        self._stop_pump()
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            try:
                headers, _ = _read_part(resp.fp)
            except (AssertionError, OSError, ValueError):
                break
            if headers is None:
                break
        conn.close()
        self.assertTrue(_wait_until(lambda: self.relay.viewers == 0, 5))

    # -- the view cannot change anything -------------------------------------
    def test_preview_routes_are_get_only(self):
        for path in ("/api/visualization", "/api/visualization/frame.jpg",
                     "/api/visualization/stream.mjpg"):
            with self.subTest(path=path):
                req = urllib.request.Request(self.base + path, data=b"{}", method="POST")
                with self.assertRaises(urllib.error.HTTPError) as caught:
                    urllib.request.urlopen(req, timeout=3)
                self.assertEqual(caught.exception.code, 404)

    def test_status_does_not_start_the_fleet_runtime(self):
        runtime_before = server._FLEET_RUNTIME
        for _ in range(3):
            self._json()
        self.assertIs(server._FLEET_RUNTIME, runtime_before)

    # -- recorded example ----------------------------------------------------
    def test_recorded_example_is_served_from_an_allowlist(self):
        _, _, doc = self._json()
        self.assertTrue(doc["recorded_example"]["available"])
        for key, magic in (("animation_path", b"GIF8"), ("still_path", b"\xff\xd8")):
            with urllib.request.urlopen(f"{self.base}/{doc['recorded_example'][key]}",
                                        timeout=5) as resp:
                self.assertEqual(resp.status, 200)
                self.assertEqual(resp.read()[:len(magic)], magic)
        for path in ("/media/../server.py", "/media/config.yaml",
                     "/media/isaac-sim-webrtc-stream.png", "/images/isaac-sim-task-cycle.gif"):
            with self.subTest(path=path):
                conn, resp = self._get(path)
                resp.read()
                conn.close()
                self.assertEqual(resp.status, 404)


class TestFarmEvidence(unittest.TestCase):
    """Mode is read from runtime evidence; ``unknown`` when it is not clear."""

    def setUp(self):
        if server._CLIENTS is None:
            self.skipTest("integration layer not importable")
        self._saved = dict(server._CLIENTS._status), dict(server._CLIENTS._seen)
        server._CLIENTS._status.clear()

    def tearDown(self):
        server._CLIENTS._status.clear()
        server._CLIENTS._status.update(self._saved[0])

    def _report(self, simulator):
        server._CLIENTS.report("isaac-bridge", {"simulator": simulator})

    def test_no_bridge_means_none(self):
        self.assertEqual(server._farm_evidence()["mode"], "none")

    def test_stand_in_is_detected_from_the_simulator_kind(self):
        self._report({"connected": True, "kind": "stub", "state": "running",
                      "telemetry_age_s": 0.4})
        evidence = server._farm_evidence()
        self.assertEqual(evidence["mode"], "stand-in")
        self.assertFalse(evidence["native"]["configured"])

    def test_isaac_with_native_stream(self):
        self._report({"connected": True, "kind": "isaac", "state": "running",
                      "telemetry_age_s": 0.2,
                      "visualization": {"state": "serving",
                                        "viewer_url": "http://127.0.0.1:49100",
                                        "signal_port": 49100, "stream_port": 47998}})
        evidence = server._farm_evidence()
        self.assertEqual(evidence["mode"], "isaac")
        self.assertTrue(evidence["native"]["configured"])
        self.assertEqual(evidence["native"]["signal_port"], 49100)

    def test_bridge_waiting_for_a_simulator_is_unknown(self):
        self._report({"connected": False})
        self.assertEqual(server._farm_evidence()["mode"], "unknown")

    def test_unrecognised_simulator_kind_is_unknown(self):
        self._report({"connected": True, "kind": "something-else"})
        self.assertEqual(server._farm_evidence()["mode"], "unknown")


class TestIsolation(unittest.TestCase):
    def test_server_and_relay_import_no_simulator_modules(self):
        for name in ("isaacsim", "omni", "pxr", "rclpy"):
            self.assertNotIn(name, sys.modules, f"{name} leaked into the server process")

    def test_production_code_does_not_import_the_fixture(self):
        root = Path(server.__file__).parent
        offenders = []
        for path in list(root.glob("*.py")) + list((root / "harvest_integrations").rglob("*.py")):
            if "fake_preview_producer" in path.read_text(encoding="utf-8", errors="ignore"):
                offenders.append(path.name)
        self.assertEqual(offenders, [])


if __name__ == "__main__":
    unittest.main()
