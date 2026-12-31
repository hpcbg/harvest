"""The launcher's one-time MuJoCo setup: decisions, states, failure classes.

FIXTURES, not a real installation: the module tests replace
scripts/setup_mujoco.sh with small shell scripts, and the tests of the real
script stop it before any download (package index = a closed local port).
Nothing here reaches the network or a real .venv-mujoco.
"""
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from harvest_integrations.control import engines, manager, mujoco_env, mujoco_setup, service  # noqa: E402
from tests.test_mujoco_env import Prober                                                     # noqa: E402


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="harvest-autosetup-"))
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.repo, self.run_dir = self.tmp / "repo", self.tmp / "run"
        (self.repo / "scripts").mkdir(parents=True)
        self.dedicated = self.repo / ".venv-mujoco" / "bin" / "python"
        self.controller = self.tmp / "ctl" / "python3"
        self.executable(self.controller)
        self.lines = []

    @staticmethod
    def executable(path, text="#!/bin/sh\n"):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
        path.chmod(0o755)

    def script(self, body):
        """A stand-in for scripts/setup_mujoco.sh that counts its runs."""
        self.executable(self.repo / "scripts" / "setup_mujoco.sh",
                        f"#!/bin/sh\necho run >> {self.tmp}/runs\n{body}\n")

    def runs(self):
        path = self.tmp / "runs"
        return len(path.read_text().splitlines()) if path.exists() else 0

    def go(self, outcomes=None, env=None, **kwargs):
        environment = mujoco_env.MujocoEnvironment(
            self.repo, env or {}, controller_python=str(self.controller),
            prober=Prober(outcomes or {}))
        return mujoco_setup.run(self.repo, self.run_dir, {**os.environ, **(env or {})},
                                environment=environment, log=self.lines.append, **kwargs)

    def state(self):
        return mujoco_setup.read_state(self.run_dir, self.repo)

    def states_logged(self):
        return [m.group(1) for m in (re.match(r"\[mujoco-setup\] \S+ \S+ (\w+)", x)
                                     for x in self.lines) if m]


class TestDecisions(Base):
    def test_a_working_interpreter_is_reused_and_nothing_is_installed(self):
        self.script("exit 1")
        for _ in range(3):
            self.assertEqual(self.go({str(self.controller): None}), 0)
        self.assertEqual((self.runs(), self.state()["state"]), (0, "ready"))
        self.assertFalse(self.state()["installed"])

    def test_missing_runs_the_script_once_through_every_state(self):
        self.script(f"echo '@stage installing'; echo '@stage validating'\n"
                    f"mkdir -p {self.dedicated.parent}; cp {self.controller} {self.dedicated}")
        self.assertEqual(self.go({str(self.dedicated): None}), 0)
        self.assertEqual(self.states_logged(), ["checking", "installing", "validating", "ready"])
        self.assertEqual((self.runs(), self.state()["installed"]), (1, True))

    def test_a_broken_explicit_override_is_respected(self):
        self.script("exit 0")
        self.assertEqual(self.go({"/nope/python": "mujoco_python_missing"},
                                 {mujoco_env.ENV_VAR: "/nope/python"}), 1)
        self.assertEqual((self.runs(), self.state()["reason"]), (0, "mujoco_python_missing"))

    def test_the_opt_out_checks_and_installs_nothing(self):
        self.script("exit 0")
        for value in ("0", "false", "off", "NO"):
            self.assertEqual(self.go(env={mujoco_setup.OPT_OUT_ENV: value}), 0)
        self.assertEqual((self.runs(), self.state()["state"]), (0, "off"))
        self.assertTrue(mujoco_setup.enabled({}))                 # on unless switched off

    def test_a_check_that_timed_out_is_no_reason_to_install(self):
        self.script("exit 0")
        self.go({str(self.controller): "mujoco_probe_timeout"})
        self.assertEqual((self.runs(), self.state()["reason"]), (0, "mujoco_probe_timeout"))

    def test_every_exit_code_of_the_script_has_its_own_reason_and_no_retry(self):
        for code, reason in mujoco_setup.EXIT_REASONS.items():
            if code == 17:                                        # refined by a real probe
                continue
            self.script(f"exit {code}")
            before = self.runs()
            self.assertEqual(self.go(), 1)
            self.assertEqual((self.runs() - before, self.state()["state"], self.state()["reason"]),
                             (1, "failed", reason))
            self.assertIn(reason, manager.REASONS)
        self.script("exit 77")
        self.go()
        self.assertEqual(self.state()["reason"], "mujoco_setup_failed")

    def test_the_script_and_the_module_agree_on_the_exit_codes(self):
        text = (REPO / "scripts" / "setup_mujoco.sh").read_text()
        used = {int(code) for code in re.findall(r"\bfail (\d+) ", text)}
        self.assertEqual(used - {1}, set(mujoco_setup.EXIT_REASONS))

    def test_concurrent_launches_run_one_setup(self):
        self.script("sleep 1; exit 14")
        codes = []
        first = threading.Thread(target=lambda: codes.append(subprocess.run(
            self.command(), env=self.env()).returncode))
        first.start()
        self.wait_state("installing")
        self.assertEqual(self.go(), 0)                            # leaves the first one to it
        self.assertEqual(self.state()["state"], "installing")
        first.join()
        self.assertEqual((codes, self.runs(), self.state()["reason"]),
                         ([1], 1, "mujoco_setup_download"))

    # A separate process, for the tests that need one.
    def command(self):
        return [sys.executable, "-c",
                "import sys; from pathlib import Path\n"
                "from harvest_integrations.control import mujoco_env, mujoco_setup\n"
                "repo, run, ctl = map(Path, sys.argv[1:])\n"
                "e = mujoco_env.MujocoEnvironment(repo, {}, controller_python=str(ctl), prober=lambda *a, **k:"
                " {'ok': False, 'reason': 'mujoco_not_installed'})\n"
                "sys.exit(mujoco_setup.run(repo, run, environment=e))",
                str(self.repo), str(self.run_dir), str(self.controller)]

    def env(self):
        env = {k: v for k, v in os.environ.items() if k not in (mujoco_env.ENV_VAR, mujoco_setup.OPT_OUT_ENV)}
        return {**env, "PYTHONPATH": str(REPO)}

    def wait_state(self, name):
        deadline = time.monotonic() + 10
        while (self.state() or {}).get("state") != name:
            self.assertLess(time.monotonic(), deadline, name)
            time.sleep(0.02)

    def test_a_killed_setup_reads_as_interrupted_and_the_next_launch_continues(self):
        self.script("sleep 30")
        child = subprocess.Popen(self.command(), env=self.env(), start_new_session=True,
                                 stdout=subprocess.DEVNULL)
        self.wait_state("installing")
        os.killpg(child.pid, signal.SIGKILL)
        child.wait()
        self.assertEqual((self.state()["state"], self.state()["reason"]),
                         ("failed", "mujoco_setup_interrupted"))
        self.script(f"mkdir -p {self.dedicated.parent}; cp {self.controller} {self.dedicated}")
        self.assertEqual(self.go({str(self.dedicated): None}), 0)

    def test_stop_ends_a_running_setup_and_only_that(self):
        self.assertFalse(mujoco_setup.cancel(self.run_dir, self.repo))
        self.script("sleep 30")
        child = subprocess.Popen(self.command(), env=self.env(), start_new_session=True,
                                 stdout=subprocess.DEVNULL)
        self.wait_state("installing")
        self.assertFalse(mujoco_setup.cancel(self.run_dir, self.tmp))      # another checkout's
        reaper = threading.Thread(target=child.wait)
        reaper.start()
        self.assertTrue(mujoco_setup.cancel(self.run_dir, self.repo))
        reaper.join(5)
        self.assertEqual(self.state()["reason"], "mujoco_setup_interrupted")


class TestControllerView(Base):
    """What the controller and the status document make of the state."""

    def registry(self, outcomes, setup):
        self.prober = Prober(outcomes)
        self.setup_doc = setup
        return engines.EngineRegistry(
            self.repo, env={}, gpu_check=lambda: False, local_python=str(self.controller),
            mujoco_prober=self.prober, mujoco_setup_state=lambda: self.setup_doc)

    def row(self, registry):
        return next(e for e in registry.capabilities() if e["id"] == "mujoco")

    def test_preparing_then_ready_without_recheck_and_without_probing_half_an_install(self):
        outcomes = {}
        registry = self.registry(outcomes, {"state": "installing", "started_unix": 1})
        self.executable(self.dedicated)
        for index in range(5):                                    # files keep appearing
            (self.dedicated.parent.parent / "lib/python3/site-packages" / str(index)).mkdir(parents=True)
            self.assertEqual(self.row(registry)["reason"], "mujoco_preparing")
        self.assertEqual(self.prober.calls, [])
        self.assertTrue(registry.mujoco_setup()["active"])
        self.assertEqual(registry.resolve("auto")["engine"], "lightweight")
        self.assertIn("still being prepared", registry.resolve("auto")["reason"])
        self.assertFalse(registry.resolve("mujoco", refresh=True)["available"])
        outcomes[str(self.dedicated)] = None
        self.setup_doc = {"state": "ready", "started_unix": 1}
        self.assertTrue(self.row(registry)["available"])          # inside the 20 s cache
        self.assertEqual(registry.resolve("auto")["engine"], "mujoco")

    def test_a_failed_setup_explains_the_missing_engine_and_lightweight_still_runs(self):
        registry = self.registry({}, {"state": "failed", "reason": "mujoco_setup_download"})
        row = self.row(registry)
        self.assertEqual(row["reason"], "mujoco_setup_download")
        self.assertIn("downloaded", row["message"])
        self.assertTrue(registry.resolve("lightweight")["available"])
        self.assertNotIn(str(self.tmp), json.dumps([row, registry.mujoco_setup()]))

    def test_the_opt_out_is_named_as_the_reason(self):
        self.assertEqual(self.row(self.registry({}, {"state": "off"}))["reason"], "mujoco_setup_off")
        self.assertTrue(self.row(self.registry({str(self.controller): None}, {"state": "off"}))["available"])

    def test_a_later_repair_wins_over_an_old_failure(self):
        registry = self.registry({str(self.controller): None},
                                 {"state": "failed", "reason": "mujoco_setup_download"})
        self.assertTrue(self.row(registry)["available"])

    def test_an_unfinished_environment_is_never_used_or_probed(self):
        self.executable(self.dedicated)
        (self.dedicated.parent.parent / mujoco_env.INCOMPLETE_MARK).touch()
        registry = self.registry({str(self.dedicated): None}, None)
        self.assertEqual(self.row(registry)["reason"], "mujoco_setup_incomplete")
        self.assertNotIn(str(self.dedicated), self.prober.calls)
        (self.dedicated.parent.parent / mujoco_env.INCOMPLETE_MARK).unlink()
        self.assertTrue(self.row(registry)["available"])

    def test_starting_while_preparing_is_refused_and_recorded_as_nothing(self):
        control = manager.SimulatorManager(
            self.repo, run_dir=self.run_dir, preview_dir=self.tmp / "p", launch_env={},
            engines=self.registry({}, {"state": "validating"}), default_engine="auto")
        reply = control.start(engine="mujoco", wait=True)
        self.assertEqual((reply["accepted"], reply["reason"]), (False, "mujoco_preparing"))
        self.assertEqual(control.status()["process"], "stopped")

    def test_automatic_never_starts_an_engine_it_was_not_shown_to_mean(self):
        answer = {"ok": True, "engines": [], "automatic": {"engine": "lightweight"},
                  "setup": {"state": "installing", "active": True}}
        sent = []

        def controller(operation, payload=None, timeout=0):
            sent.append(operation)
            return dict(answer) if operation == "choices" else (
                {"ok": True, "status": {"process": "stopped", "requested_engine": "auto"}}
                if operation == "status" else {"accepted": True})
        control = service.SimulatorControl(configured=True, requester=controller)
        doc = control.document({}, "127.0.0.1")
        self.assertEqual(doc["engines"]["setup"]["state"], "installing")
        answer.update(automatic={"engine": "mujoco"}, setup={"state": "ready", "active": False})
        refused = control.start(engine="auto")
        self.assertEqual((refused["accepted"], refused["reason"]), (False, "automatic_changed"))
        self.assertIn("MuJoCo CPU", refused["message"])
        self.assertNotIn("start", sent)
        self.assertTrue(control.start(engine="auto")["accepted"])         # shown now: a new click
        self.assertTrue(control.start(engine="lightweight")["accepted"])  # explicit: as asked

    def test_a_setup_step_reaches_the_page_with_the_next_status_poll(self):
        step, count = ["ready:1"], []

        def controller(operation, payload=None, timeout=0):
            if operation == "status":
                return {"ok": True, "status": {"process": "stopped", "setup_step": step[0]}}
            count.append(1)
            return {"ok": True, "engines": [], "automatic": {}, "setup": {"active": False}}
        control = service.SimulatorControl(configured=True, requester=controller)
        for expected in (1, 1, 2, 2):
            if expected == 2:
                step[0] = "checking:2"                 # another launch, a moment later
            control._cached = None
            control.document({}, "127.0.0.1")
            self.assertEqual(len(count), expected)

    def test_the_status_is_followed_closely_only_while_preparing(self):
        setup, count = {"active": True, "state": "installing"}, []
        control = service.SimulatorControl(configured=True, requester=lambda *a, **k: (
            count.append(1), {"ok": True, "engines": [], "automatic": {}, "setup": dict(setup)})[1])
        control.choices()
        control._choices_at -= 2
        control.choices()
        self.assertEqual(len(count), 2)
        setup["active"] = False
        control._choices_at -= 2
        control.choices()
        control._choices_at -= 2
        control.choices()
        self.assertEqual(len(count), 3)


class TestLauncher(unittest.TestCase):
    text = (REPO / "run_harvest_dashboard.sh").read_text()

    def test_only_the_launch_paths_start_a_setup(self):
        calls = [line for line in self.text.splitlines()
                 if "mujoco_prepare" in line and "()" not in line]
        self.assertEqual(len(calls), 2)
        for line in calls:
            self.assertIn('[ "$CONTROL" = "1" ]', line)
        management = self.text[self.text.index("  stop)"):self.text.index("# ── Profile / backend")]
        self.assertNotIn("mujoco_prepare", management)

    def test_background_processes_do_not_keep_the_launch_lock(self):
        for line in self.text.splitlines():
            if line.rstrip().endswith("</dev/null &") or "</dev/null 8>&- &" in line:
                self.assertIn("8>&-", line)
        # ... and it is not the controller's own lock: Start works meanwhile.
        name = re.search(r'exec 8>"\$ISAAC_RUN_DIR/([^"]+)"', self.text).group(1)
        self.assertNotIn(f'"{name}"', (REPO / "harvest_integrations/control/manager.py").read_text())
        self.assertLess(self.text.index("flock -n 8"), self.text.index("compose $PROFILES up"))

    def test_no_request_handler_can_reach_the_setup(self):
        for name in ("server.py", "harvest_integrations/control/service.py",
                     "harvest_integrations/control/controller.py",
                     "harvest_integrations/control/client.py"):
            self.assertNotIn("mujoco_setup", (REPO / name).read_text(), name)


@unittest.skipUnless(shutil.which("flock") and subprocess.run(
    ["/usr/bin/python3", "-c", "import ensurepip,sys;sys.exit(sys.version_info<(3,10))"],
    capture_output=True).returncode == 0, "needs flock and a system Python 3.10+ with venv")
class TestRealScript(Base):
    """The real scripts/setup_mujoco.sh in a scratch checkout, always offline."""

    def setUp(self):
        super().setUp()
        shutil.copy(REPO / "scripts" / "setup_mujoco.sh", self.repo / "scripts")
        shutil.copy(REPO / "requirements-mujoco.txt", self.repo)
        (self.repo / "harvest_integrations").symlink_to(REPO / "harvest_integrations")
        self.venv = self.repo / ".venv-mujoco"

    def setup(self, *args, **env):
        return subprocess.run(
            [str(self.repo / "scripts" / "setup_mujoco.sh"), *args], capture_output=True, text=True,
            env={**os.environ, "PIP_INDEX_URL": "http://127.0.0.1:9/simple", "PIP_NO_CACHE_DIR": "1",
                 "PIP_CONFIG_FILE": "/dev/null", **env}, timeout=120)

    def test_offline_is_a_download_failure_and_leaves_a_resumable_environment(self):
        done = self.setup()
        self.assertEqual(done.returncode, 14, done.stdout + done.stderr)
        self.assertTrue((self.venv / ".harvest-mujoco-env").is_file())
        self.assertTrue((self.venv / mujoco_env.INCOMPLETE_MARK).is_file())
        again = self.setup()
        self.assertEqual(again.returncode, 14)
        self.assertIn("completing it", again.stdout)

    def test_a_strangers_environment_is_untouched_but_an_empty_directory_is_no_stranger(self):
        self.venv.mkdir()
        (self.venv / "theirs").write_text("x")
        self.assertEqual(self.setup().returncode, 12)
        self.assertEqual(self.setup("--recreate").returncode, 12)
        self.assertEqual([p.name for p in self.venv.iterdir()], ["theirs"])
        (self.venv / "theirs").unlink()
        self.assertEqual(self.setup().returncode, 14)

    @unittest.skipIf(os.getuid() == 0, "root may write anywhere")
    def test_an_unwritable_checkout_is_a_permission_problem(self):
        self.repo.chmod(0o555)
        self.addCleanup(self.repo.chmod, 0o755)
        self.assertEqual(self.setup().returncode, 13)

    def test_one_setup_per_checkout(self):
        holder = subprocess.Popen(["flock", str(self.repo), "sleep", "20"])
        try:
            time.sleep(0.3)
            done = self.setup(HARVEST_MUJOCO_SETUP_TIMEOUT_S="1")
        finally:
            holder.kill()
            holder.wait()
        self.assertEqual(done.returncode, 18)
        self.assertFalse(self.venv.exists())

    def test_check_installs_nothing(self):
        self.assertEqual(self.setup("--check").returncode, 17)
        self.assertFalse(self.venv.exists())


if __name__ == "__main__":
    unittest.main()
