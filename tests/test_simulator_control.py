"""The host controller, CPU only.

The "simulator" here is tests/support/fake_simulator.py -- a TEST FIXTURE that
the controller launches exactly as it would launch Isaac Sim.  Nothing in this
file is evidence that Isaac Sim itself works.
"""
import contextlib
import fcntl
import io
import json
import os
import signal
import socket
import stat
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path

from harvest_integrations.control import client, controller
from harvest_integrations.control.manager import (REASONS, STAGES, SimulatorManager,
                                                  process_start_ticks)
from harvest_integrations.visualization import frames

REPO = Path(__file__).resolve().parents[1]
FAKE = REPO / "tests" / "support" / "fake_simulator.py"


def wait_for(predicate, timeout=10.0, step=0.03):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        value = predicate()
        if value:
            return value
        time.sleep(step)
    return predicate()


class ControlCase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        root = Path(self.tmp.name)
        self.run_dir, self.preview_dir = root / "run", root / "preview"
        self.preview_dir.mkdir()
        self.mark = root / "launches"
        self.managers = []
        self.addCleanup(self._stop_all)

    def manager(self, gpu=True, prepare=None, **env):
        launch_env = {**os.environ, "FAKE_SIM_MARK": str(self.mark),
                      **{k: str(v) for k, v in env.items()}}
        made = SimulatorManager(
            REPO, run_dir=self.run_dir, preview_dir=self.preview_dir,
            launch_argv=[sys.executable, str(FAKE)], launch_env=launch_env,
            prepare_argv=prepare, cleanup_argv=[], gpu_check=lambda: gpu,
            log=lambda line: None)
        self.managers.append(made)
        return made

    def _stop_all(self):
        for made in self.managers:
            try:
                made.stop()
            except Exception:                                  # noqa: BLE001
                pass

    def launches(self):
        return len(self.mark.read_text().split()) if self.mark.exists() else 0

    def live(self, made, timeout=15.0):
        return wait_for(lambda: made.status()["stage"] == "live", timeout)


class TestLifecycle(ControlCase):
    def test_nothing_runs_until_start_is_called(self):
        made = self.manager()
        for _ in range(5):
            status = made.status()
        self.assertEqual(status["process"], "stopped")
        self.assertFalse(status["managed"])
        self.assertEqual(self.launches(), 0)
        self.assertIsNone(made.record())

    def test_start_goes_through_observed_stages_to_live(self):
        made = self.manager(FAKE_SIM_LOAD_S=0.5, FAKE_SIM_SCENE_S=0.5,
                            FAKE_SIM_FIRST_FRAME_S=0.5)
        reply = made.start()
        self.assertTrue(reply["accepted"])
        seen = []
        end = time.monotonic() + 15
        while time.monotonic() < end:
            stage = made.status()["stage"]
            if stage and (not seen or seen[-1] != stage):
                seen.append(stage)
            if stage == "live":
                break
            time.sleep(0.02)
        self.assertEqual(seen[-1], "live")
        for stage in ("kit_loading", "waiting_for_scene", "waiting_for_frames"):
            self.assertIn(stage, seen)
        order = list(STAGES)
        self.assertEqual(seen, sorted(seen, key=order.index))       # never backwards
        status = made.status()
        self.assertEqual(status["process"], "running")
        self.assertTrue(status["managed"] and status["day_ready"])
        self.assertTrue(status["session_id"])
        self.assertEqual(self.launches(), 1)

    def test_duplicate_and_racing_starts_launch_once(self):
        made = self.manager()
        replies = []
        threads = [threading.Thread(target=lambda: replies.append(made.start()))
                   for _ in range(8)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        self.assertEqual(sum(1 for r in replies if r["accepted"]), 1)
        self.assertTrue(all(r["ok"] for r in replies))
        self.assertTrue(self.live(made))
        self.assertFalse(made.start()["accepted"])
        self.assertTrue(made.start()["duplicate"])
        self.assertEqual(self.launches(), 1)

    def test_two_owners_in_different_processes_converge(self):
        """The launcher's CLI and the controller daemon are separate processes."""
        first, second = self.manager(), self.manager()
        replies = []
        threads = [threading.Thread(target=lambda m=m: replies.append(m.start()))
                   for m in (first, second, first, second)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        self.assertEqual(sum(1 for r in replies if r["accepted"]), 1)
        self.assertTrue(self.live(first))
        self.assertEqual(second.status()["process"], "running")     # sees the other's
        self.assertFalse(second.start()["accepted"])
        self.assertEqual(self.launches(), 1)
        script = ("import sys; sys.path.insert(0, %r)\n"
                  "from pathlib import Path\n"
                  "from harvest_integrations.control.manager import SimulatorManager\n"
                  "m = SimulatorManager(Path(%r), run_dir=Path(%r), preview_dir=Path(%r),"
                  " launch_argv=[sys.executable, %r], cleanup_argv=[], gpu_check=lambda: True,"
                  " log=lambda l: None)\n"
                  "r = m.start(); print(r['accepted'], r['duplicate'], r['status']['process'])\n"
                  % (str(REPO), str(REPO), str(self.run_dir), str(self.preview_dir), str(FAKE)))
        out = subprocess.run([sys.executable, "-c", script], capture_output=True,
                             text=True, timeout=30)
        self.assertEqual(out.stdout.split(), ["False", "True", "running"], out.stderr)
        self.assertEqual(self.launches(), 1)

    def test_stop_then_start_gives_a_new_session(self):
        made = self.manager()
        made.start()
        self.assertTrue(self.live(made))
        first = made.status()
        pid = made.record()["pid"]
        self.assertTrue(made.stop()["stopped"])
        self.assertIsNone(process_start_ticks(pid))
        stopped = made.status()
        self.assertEqual(stopped["process"], "stopped")
        self.assertIsNone(stopped["reason"])                       # on purpose: no failure
        self.assertFalse((self.preview_dir / frames.FRAME_FILE).exists())
        self.assertTrue(made.start()["accepted"])
        self.assertTrue(self.live(made))
        second = made.status()
        self.assertNotEqual(first["session_id"], second["session_id"])
        self.assertNotEqual(first["launch_id"], second["launch_id"])
        self.assertEqual(self.launches(), 2)

    def test_crash_is_reported_and_start_is_offered_again(self):
        made = self.manager(FAKE_SIM_CRASH_AFTER_S=1.5)
        made.start()
        self.assertTrue(self.live(made))
        status = wait_for(lambda: made.status()["process"] == "failed" and made.status())
        self.assertEqual(status["reason"], "exited_unexpectedly")
        self.assertTrue(status["retryable"])
        self.assertIsNone(made.record())
        made.launch_env.pop("FAKE_SIM_CRASH_AFTER_S")
        self.assertTrue(made.start()["accepted"])
        self.assertTrue(self.live(made))
        self.assertEqual(self.launches(), 2)

    def test_restart_replaces_the_managed_simulator(self):
        made = self.manager()
        made.start()
        self.assertTrue(self.live(made))
        old = made.record()["pid"]
        self.assertTrue(made.start(restart=True)["accepted"])
        self.assertTrue(wait_for(lambda: made.record() and made.record()["pid"] != old))
        self.assertIsNone(process_start_ticks(old))
        self.assertTrue(self.live(made))
        self.assertEqual(self.launches(), 2)


class TestFailures(ControlCase):
    def fail_with(self, made):
        self.assertTrue(made.start()["accepted"])
        return wait_for(lambda: made.status()["process"] == "failed" and made.status())

    def test_exit_codes_map_to_fixed_reasons(self):
        for code, reason in ((3, "isaac_not_installed"), (9, "bad_settings"),
                             (6, "port_in_use"), (1, "exited_during_startup")):
            with self.subTest(code=code):
                status = self.fail_with(self.manager(FAKE_SIM_EXIT=code))
                self.assertEqual(status["reason"], reason)
                self.assertEqual(status["message"], REASONS[reason][0])
                self.assertTrue(status["next_action"])

    def test_missing_gpu_never_spawns(self):
        status = self.fail_with(self.manager(gpu=False))
        self.assertEqual(status["reason"], "no_gpu")
        self.assertFalse(status["retryable"])
        self.assertEqual(self.launches(), 0)

    def test_missing_launcher_is_its_own_reason(self):
        made = self.manager()
        made.launch_argv = [str(Path(self.tmp.name) / "not-there.sh")]
        self.assertEqual(self.fail_with(made)["reason"], "launcher_missing")

    def test_failed_day_reset_stops_the_simulator_and_says_so(self):
        made = self.manager(prepare=[sys.executable, "-c", "import sys; sys.exit(4)"])
        status = self.fail_with(made)
        self.assertEqual(status["reason"], "prepare_failed")
        self.assertIsNone(made.record())

    def test_day_reset_runs_after_load_and_gates_live(self):
        flag = Path(self.tmp.name) / "prepared"
        made = self.manager(prepare=[sys.executable, "-c",
                                     "import time,sys; time.sleep(1.0); "
                                     f"open({str(flag)!r},'w').close()"],
                            FAKE_SIM_LOAD_S=0.6)
        made.start()
        self.assertTrue(wait_for(lambda: made.status()["stage"] == "kit_loading"))
        self.assertFalse(flag.exists())                 # not before Kit has loaded
        self.assertTrue(wait_for(lambda: made.status()["stage"] == "preparing"))
        self.assertFalse(made.status()["day_ready"])
        self.assertTrue(self.live(made))
        self.assertTrue(flag.exists() and made.status()["day_ready"])


class TestIdentity(ControlCase):
    def test_a_reused_pid_is_not_ours_and_is_never_signalled(self):
        victim = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"],
                                  start_new_session=True)
        self.addCleanup(victim.kill)
        made = self.manager()
        # A record naming a live pid, but with another process's start time --
        # exactly what a recycled pid looks like.
        made.record_path.write_text(json.dumps({
            "pid": victim.pid, "pgid": victim.pid, "launch_id": "old",
            "start_ticks": (process_start_ticks(victim.pid) or 0) - 12345}))
        self.assertIsNone(made.record())
        self.assertEqual(made.status()["process"], "stopped")
        self.assertFalse(made.stop()["stopped"])
        time.sleep(0.2)
        self.assertIsNone(victim.poll())                # untouched

    def test_external_simulator_is_attached_not_owned(self):
        env = {**os.environ, frames.DIR_ENV: str(self.preview_dir),
               "FAKE_SIM_LOAD_S": "0", "FAKE_SIM_SCENE_S": "0",
               "FAKE_SIM_FIRST_FRAME_S": "0"}
        external = subprocess.Popen([sys.executable, str(FAKE)], env=env,
                                    start_new_session=True)
        self.addCleanup(external.kill)
        made = self.manager()
        status = wait_for(lambda: made.status()["process"] == "external" and made.status())
        self.assertTrue(status, made.status())
        self.assertFalse(status["managed"])
        self.assertTrue(status["session_id"])
        reply = made.start()
        self.assertFalse(reply["accepted"])
        self.assertEqual(reply["reason"], "external_simulator")
        self.assertFalse(made.stop()["stopped"])
        time.sleep(0.2)
        self.assertIsNone(external.poll())              # still running, not ours
        self.assertEqual(self.launches(), 0)
        refused = made.camera({"session_id": status["session_id"], "yaw": 15})
        self.assertEqual(refused["reason"], "not_running")


class TestCamera(ControlCase):
    def setUp(self):
        super().setUp()
        self.made = self.manager(FAKE_SIM_LOAD_S=0, FAKE_SIM_SCENE_S=0.1,
                                 FAKE_SIM_FIRST_FRAME_S=0.1)
        self.made.start()
        self.assertTrue(self.live(self.made))
        self.camera = wait_for(lambda: self.made.status()["camera"])
        self.session = self.camera["session_id"]

    def send(self, **operation):
        return self.made.camera({"session_id": self.session, **operation})

    def applied(self, command_id):
        return wait_for(lambda: (self.made.status()["camera"] or {}).get("applied_id", 0)
                        >= command_id and self.made.status()["camera"], timeout=5)

    def test_capabilities_come_from_the_scene(self):
        caps = self.camera["capabilities"]
        self.assertEqual(caps["tractors"], ["tractor_1", "tractor_2", "tractor_3"])
        self.assertEqual(caps["tasks"], ["task_001", "task_002"])   # no coordinates: absent
        self.assertTrue(self.camera["applied"]["is_default"])
        self.assertTrue(self.camera["shared"])

    def test_each_operation_is_acknowledged_by_applied_state(self):
        reply = self.send(preset="follow_tractor", target_id="tractor_2")
        self.assertTrue(reply["accepted"])
        camera = self.applied(reply["command_id"])
        self.assertEqual((camera["applied"]["preset"], camera["applied"]["target_id"]),
                         ("follow_tractor", "tractor_2"))
        self.assertIsNone(camera["pending_id"])
        reply = self.send(zoom=0.85)
        camera = self.applied(reply["command_id"])
        self.assertAlmostEqual(camera["applied"]["zoom"], 0.85)
        self.assertEqual(camera["applied"]["preset"], "follow_tractor")   # kept
        first_eye = camera["applied"]["eye"]
        moved = wait_for(lambda: self.made.status()["camera"]["applied"]["eye"] != first_eye)
        self.assertTrue(moved)                           # it follows a moving tractor
        reply = self.send(preset="whole_farm")
        camera = self.applied(reply["command_id"])
        self.assertTrue(camera["applied"]["is_default"])
        self.assertEqual(camera["applied"]["eye"], [38.2, -96.4, 171.9])

    def test_rapid_input_is_coalesced_and_bounded(self):
        ids = [self.send(yaw=15)["command_id"] for _ in range(40)]
        self.assertEqual(ids, sorted(ids))
        self.assertLess(self.made.camera_command_path.stat().st_size, 512)   # a queue of one
        camera = self.applied(ids[-1])
        total = (40 * 15 + 180) % 360 - 180
        self.assertAlmostEqual(camera["applied"]["yaw_deg"], total)

    def test_invalid_requests_are_refused_with_a_reason(self):
        for operation, reason in (({"yaw": float("nan")}, "bad_number"),
                                  ({"yaw": 500}, "out_of_range"),
                                  ({"yaw": 5, "zoom": 0.9}, "one_operation"),
                                  ({"yaw": 5, "shell": "rm"}, "unknown_field"),
                                  ({"preset": "follow_tractor", "target_id": "tractor_9"},
                                   "bad_target"),
                                  ({"preset": "task_zone", "target_id": "task_no_position"},
                                   "bad_target")):
            with self.subTest(operation=operation):
                reply = self.send(**operation)
                self.assertFalse(reply["accepted"])
                self.assertEqual(reply["reason"], reason)
        self.assertFalse(self.made.camera_command_path.exists())

    def test_stale_session_is_refused_after_a_restart(self):
        old = self.session
        self.made.start(restart=True)
        fresh = wait_for(lambda: (self.made.status()["camera"] or {}).get("session_id")
                         not in (None, old) and self.made.status()["camera"], timeout=15)
        self.assertTrue(fresh)
        reply = self.made.camera({"session_id": old, "yaw": 15})
        self.assertFalse(reply["accepted"])
        self.assertEqual(reply["reason"], "stale_session")
        self.assertTrue(fresh["applied"]["is_default"])
        self.assertTrue(self.made.camera({"session_id": fresh["session_id"],
                                          "yaw": 15})["accepted"])

    def test_camera_refused_when_nothing_is_running(self):
        self.made.stop()
        self.assertEqual(self.send(yaw=15)["reason"], "not_running")


class TestSocket(ControlCase):
    def setUp(self):
        super().setUp()
        self.control_dir = Path(self.tmp.name) / "control"
        self.made = self.manager()
        self.server = controller.ControllerServer(self.made, self.control_dir)
        thread = threading.Thread(target=self.server.serve_forever,
                                  kwargs={"poll_interval": 0.05}, daemon=True)
        thread.start()
        self.addCleanup(self._close)

    def _close(self):
        self.server.shutdown()
        self.server.close()

    def ask(self, operation, args=None):
        return client.request(operation, args, path=self.server.socket_path)

    def test_directory_and_socket_are_private(self):
        self.assertEqual(stat.S_IMODE(self.control_dir.stat().st_mode), 0o700)
        self.assertEqual(stat.S_IMODE(self.server.socket_path.stat().st_mode), 0o600)
        self.assertEqual(self.ask("ping")["pid"], os.getpid())

    def test_only_fixed_operations_with_fixed_arguments(self):
        self.assertEqual(self.ask("status")["status"]["process"], "stopped")
        for args in ({"argv": ["/bin/sh"]}, {"restart": "yes"}, {"env": {"A": "B"}},
                     {"restart": True, "path": "/tmp/x"}):
            with self.subTest(args=args):
                self.assertEqual(self.ask("start", args), {"ok": False, "reason": "bad_request"})
        self.assertEqual(self.ask("stop", {"pid": 1})["reason"], "bad_request")
        self.assertEqual(self.ask("status", {"x": 1})["reason"], "bad_request")
        with self.assertRaises(ValueError):
            client.request("exec", path=self.server.socket_path)
        for raw in (b'{"op":"exec","args":{}}\n', b'{"op":"start","args":[]}\n',
                    b'{"op":"start","cmd":"x"}\n', b"not json\n", b"x" * 5000 + b"\n"):
            with socket.socket(socket.AF_UNIX) as sock:
                sock.settimeout(3)
                sock.connect(str(self.server.socket_path))
                sock.sendall(raw)
                self.assertEqual(json.loads(sock.recv(4096))["reason"], "bad_request")
        self.assertEqual(self.launches(), 0)

    def test_other_users_are_refused(self):
        self.server.allowed_uids = {os.getuid() + 1}
        self.assertEqual(self.ask("status"), {"ok": False, "reason": "not_permitted"})
        self.assertEqual(self.ask("start"), {"ok": False, "reason": "not_permitted"})
        self.assertEqual(self.launches(), 0)

    def test_start_over_the_socket_and_simultaneous_requests(self):
        replies = []
        threads = [threading.Thread(target=lambda: replies.append(self.ask("start")))
                   for _ in range(6)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        self.assertEqual(sum(1 for r in replies if r.get("accepted")), 1)
        self.assertTrue(self.live(self.made))
        self.assertEqual(self.launches(), 1)

    def test_unreachable_controller_is_an_error_not_a_stopped_simulator(self):
        with self.assertRaises(client.ControllerUnavailable) as caught:
            client.request("status", path=Path(self.tmp.name) / "nowhere" / "c.sock")
        self.assertEqual(caught.exception.reason, "no_socket")

    def test_a_directory_too_deep_for_a_unix_socket_is_named_as_the_reason(self):
        deep = Path(self.tmp.name) / ("d" * 60) / ("e" * 60)
        with self.assertRaises(controller.PathTooLong) as caught:
            controller.ControllerServer(self.manager(), deep)
        self.assertIn("HARVEST_CONTROL_DIR", str(caught.exception))
        self.assertIn(str(controller.SOCKET_PATH_BYTES), str(caught.exception))
        # ... and it holds no lock, so a shorter directory can be tried at once
        with open(deep / "controller.lock", "a+") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            self.assertEqual(controller.serve(self.manager(), deep), 2)
        self.assertIn("cannot start", out.getvalue())
        self.assertNotIn("Traceback", out.getvalue())

    def test_a_second_controller_refuses_and_a_restarted_one_reuses_the_path(self):
        with self.assertRaises(controller.AlreadyRunning):
            controller.ControllerServer(self.made, self.control_dir)
        self.assertEqual(self.ask("ping")["ok"], True)            # first one unharmed
        self.made.start()
        self.assertTrue(self.live(self.made))
        self._close()
        with self.assertRaises(client.ControllerUnavailable):
            self.ask("ping")
        self.assertIsNotNone(self.made.record())        # controller gone, simulator not
        self.server = controller.ControllerServer(self.manager(), self.control_dir)
        threading.Thread(target=self.server.serve_forever,
                         kwargs={"poll_interval": 0.05}, daemon=True).start()
        status = self.ask("status")["status"]
        self.assertEqual((status["process"], status["managed"]), ("running", True))
        self.assertFalse(self.ask("start")["accepted"])
        self.assertEqual(self.launches(), 1)


if __name__ == "__main__":
    unittest.main()
