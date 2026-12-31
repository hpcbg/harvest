"""Finding and checking the interpreter of the MuJoCo CPU engine.

No MuJoCo is needed: the interpreters here are small wrapper scripts around
the Python running the tests, with STUB ``numpy`` / ``mujoco`` modules on
their path (TEST FIXTURES), so every failure class of the real check
(``mujoco_env.probe``) is produced on purpose.
"""
import json
import os
import stat
import sys
import tempfile
import textwrap
import time
import unittest
from pathlib import Path

from harvest_integrations.control import access, engines, manager, mujoco_env, service
from tests.test_simulator_api import ApiCase, ScriptedController

REAL_REPO = Path(__file__).resolve().parents[1]

GOOD_MUJOCO = '''
__version__ = "{version}"
class MjModel:
    @staticmethod
    def from_xml_string(xml):
        {compile}
        return MjModel()
class MjData:
    def __init__(self, model):
        self.qpos = [0.0, 0.0, 0.5]
def mj_step(model, data):
    data.qpos[2] = {z}
'''


class Fixture:
    """A temp dir with a fake repo and a factory for fake interpreters."""

    def __init__(self, case: unittest.TestCase, backend: str = "") -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="harvest-mjenv-"))
        case.addCleanup(lambda: __import__("shutil").rmtree(self.tmp, ignore_errors=True))
        self.repo = self.tmp / "repo"
        package = self.repo / "harvest_integrations" / "simulators"
        package.mkdir(parents=True)
        (self.repo / "requirements-mujoco.txt").write_text("# test\nmujoco>=3.1\nnumpy\n")
        (self.repo / "harvest_integrations" / "__init__.py").write_text("")
        (package / "__init__.py").write_text("")
        (package / "mujoco_backend.py").write_text(backend)
        (package / "runner.py").write_text("")
        self.count = 0

    def interpreter(self, where: Path = None, *, mujoco: str = None, numpy: str = "",
                    body: str = None) -> str:
        """A wrapper script.  ``mujoco`` / ``numpy`` are the SOURCE of stub
        modules (None: a module that is "not installed")."""
        self.count += 1
        stubs = self.tmp / f"stubs{self.count}"
        stubs.mkdir()
        absent = 'raise ModuleNotFoundError("No module named %r" % __name__, name=__name__)\n'
        (stubs / "numpy.py").write_text(absent if numpy is None else numpy)
        (stubs / "mujoco.py").write_text(absent if mujoco is None else mujoco)
        path = Path(where) if where else self.tmp / f"python{self.count}"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(body if body is not None else
                        f'#!/bin/sh\nPYTHONPATH="{stubs}" exec "{sys.executable}" "$@"\n')
        path.chmod(0o755)
        return str(path)

    def good(self, where: Path = None, version: str = "3.2.1") -> str:
        return self.interpreter(where, mujoco=GOOD_MUJOCO.format(version=version, compile="pass", z="0.3"))


class TestProbeFailureClasses(unittest.TestCase):
    """Each way the check can fail has its own code -- not all "missing package"."""

    def setUp(self):
        self.fx = Fixture(self)

    def probe(self, python, **kwargs):
        return mujoco_env.probe(python, self.fx.repo, **kwargs)

    def test_a_working_environment_passes_and_reports_its_version(self):
        got = self.probe(self.fx.good())
        self.assertEqual((got["ok"], got["reason"], got["version"], got["stage"]),
                         (True, None, "3.2.1", "passed"))
        self.assertRegex(got["python_version"], r"^\d+\.\d+\.\d+$")

    def test_missing_file(self):
        got = self.probe(str(self.fx.tmp / "nope" / "python"))
        self.assertEqual((got["ok"], got["reason"]), (False, "mujoco_python_missing"))

    def test_not_executable_and_a_directory(self):
        path = Path(self.fx.good())
        path.chmod(0o644)
        self.assertEqual(self.probe(str(path))["reason"], "mujoco_python_not_executable")
        self.assertEqual(self.probe(str(self.fx.tmp))["reason"], "mujoco_python_not_executable")

    def test_timeout(self):
        slow = self.fx.interpreter(body="#!/bin/sh\nsleep 5\n")
        started = time.monotonic()
        got = self.probe(slow, timeout_s=0.4)
        self.assertEqual(got["reason"], "mujoco_probe_timeout")
        self.assertLess(time.monotonic() - started, 3.0)

    def test_mujoco_not_installed(self):
        got = self.probe(self.fx.interpreter(mujoco=None))
        self.assertEqual((got["reason"], got["stage"]), ("mujoco_not_installed", "import"))

    def test_missing_numpy_is_a_missing_dependency_not_missing_mujoco(self):
        got = self.probe(self.fx.interpreter(mujoco="__version__='3.2.0'\n", numpy=None))
        self.assertEqual((got["reason"], got["missing"]), ("mujoco_dependency_missing", "numpy"))

    def test_a_package_only_the_worker_needs_is_checked_too(self):
        path = self.fx.good()
        (self.fx.tmp / f"stubs{self.fx.count}" / "yaml.py").write_text(
            'raise ModuleNotFoundError("No module named \'yaml\'", name="yaml")\n')
        got = self.probe(path)
        self.assertEqual((got["reason"], got["missing"]), ("mujoco_dependency_missing", "yaml"))

    def test_missing_transitive_dependency_of_mujoco(self):
        got = self.probe(self.fx.interpreter(
            mujoco='raise ModuleNotFoundError("No module named \'absl\'", name="absl")\n'))
        self.assertEqual((got["reason"], got["missing"]), ("mujoco_dependency_missing", "absl"))

    def test_too_old_is_measured_against_the_requirements_file(self):
        self.assertEqual(mujoco_env.minimum_version(self.fx.repo), (3, 1))
        self.assertEqual(self.probe(self.fx.good(version="2.3.7"))["reason"], "mujoco_too_old")
        self.assertTrue(self.probe(self.fx.good(version="3.1.0"))["ok"])
        (self.fx.repo / "requirements-mujoco.txt").write_text("mujoco >= 4.0\n")
        self.assertEqual(self.probe(self.fx.good(version="3.9.0"))["reason"], "mujoco_too_old")

    def test_the_real_requirements_file_states_a_floor(self):
        text = (REAL_REPO / "requirements-mujoco.txt").read_text()
        self.assertRegex(text, r"(?m)^\s*mujoco\s*>=\s*\d")
        self.assertGreaterEqual(mujoco_env.minimum_version(REAL_REPO), (3,))

    def test_native_library_failure(self):
        got = self.probe(self.fx.interpreter(
            mujoco='raise OSError("libmujoco.so.3: cannot open shared object file")\n'))
        self.assertEqual(got["reason"], "mujoco_native_failure")
        got = self.probe(self.fx.interpreter(
            mujoco='raise ImportError("undefined symbol: mj_foo")\n'))
        self.assertEqual(got["reason"], "mujoco_native_failure")

    def test_a_crash_while_loading_is_a_native_failure(self):
        crash = self.fx.interpreter(body="#!/bin/sh\nkill -SEGV $$\n")
        self.assertEqual(self.probe(crash)["reason"], "mujoco_native_failure")

    def test_failed_compile_and_failed_physics_step(self):
        broken = GOOD_MUJOCO.format(version="3.2.0", compile='raise ValueError("XML error")', z="0.3")
        self.assertEqual(self.probe(self.fx.interpreter(mujoco=broken))["reason"], "mujoco_step_failed")
        nowhere = GOOD_MUJOCO.format(version="3.2.0", compile="pass", z="float('nan')")
        got = self.probe(self.fx.interpreter(mujoco=nowhere))
        self.assertEqual((got["reason"], got["stage"]), ("mujoco_step_failed", "step"))

    def test_broken_worker_import(self):
        fx = Fixture(self, backend='raise RuntimeError("boom at /secret/path")\n')
        got = mujoco_env.probe(fx.good(), fx.repo)
        self.assertEqual((got["reason"], got["stage"]), ("mujoco_worker_failed", "worker"))
        fx = Fixture(self, backend="import a_package_the_worker_needs_xyz\n")
        got = mujoco_env.probe(fx.good(), fx.repo)
        self.assertEqual(got["reason"], "mujoco_dependency_missing")

    def test_an_interpreter_that_prints_nothing_useful_is_broken_not_missing(self):
        got = self.probe(self.fx.interpreter(body="#!/bin/sh\necho hello\nexit 3\n"))
        self.assertEqual(got["reason"], "mujoco_broken")

    def test_every_code_has_a_message_a_repair_and_a_manager_reason(self):
        for code, (message, repair) in mujoco_env.REASONS.items():
            with self.subTest(code=code):
                self.assertTrue(message and repair)
                self.assertNotIn("/home", message + repair)
                self.assertNotIn("Traceback", message + repair)
                self.assertIn(code, engines.UNAVAILABLE)
                self.assertIn(code, manager.REASONS)
        self.assertEqual(len({m for m, _ in mujoco_env.REASONS.values()}), len(mujoco_env.REASONS))

    def test_the_check_does_not_inherit_pythonpath(self):
        # A PYTHONPATH that would make MuJoCo importable must not make the check pass.
        stubs = self.fx.tmp / "leak"
        stubs.mkdir()
        (stubs / "mujoco.py").write_text(GOOD_MUJOCO.format(version="3.2.0", compile="pass", z="0.3"))
        seen = self.fx.tmp / "seen.txt"
        spy = self.fx.interpreter(
            body=f'#!/bin/sh\necho "PP=${{PYTHONPATH:-}} GL=${{MUJOCO_GL:-}}" > "{seen}"\nexit 1\n')
        self.probe(spy, env={**os.environ, "PYTHONPATH": str(stubs)})
        self.assertEqual(seen.read_text().strip(), "PP= GL=disable")


class Prober:
    """An injected check: ``outcomes`` maps an interpreter path to a result."""

    def __init__(self, outcomes):
        self.outcomes = outcomes
        self.calls = []

    def __call__(self, python, repo, timeout_s=0, env=None):
        self.calls.append(python)
        reason = self.outcomes.get(python, "mujoco_not_installed")
        return {"ok": reason is None, "reason": reason, "version": "3.3.0" if reason is None else None,
                "python_version": "3.12.0", "stage": "passed" if reason is None else "import",
                "detail": "Traceback (most recent call last): /secret/site-packages/x.py",
                "missing": None, "seconds": 0.0}


class TestDiscovery(unittest.TestCase):
    def setUp(self):
        self.fx = Fixture(self)
        self.repo = self.fx.repo
        self.dedicated = str(self.repo / ".venv-mujoco" / "bin" / "python")
        self.project = str(self.repo / ".venv" / "bin" / "python")
        self.controller = str(self.fx.tmp / "ctl" / "python3")
        for path in (self.dedicated, self.project, self.controller):
            Path(path).parent.mkdir(parents=True)
            Path(path).write_text("#!/bin/sh\n")
            Path(path).chmod(0o755)

    def env(self, outcomes, explicit=None, environ=None):
        prober = Prober(outcomes)
        found = mujoco_env.MujocoEnvironment(
            self.repo, {} if environ is None else environ, controller_python=self.controller,
            explicit=explicit, prober=prober)
        return found, prober

    def test_documented_order(self):
        found, _ = self.env({})
        self.assertEqual(found.candidates(), [("dedicated", self.dedicated),
                                              ("project", self.project),
                                              ("controller", self.controller)])

    def test_first_candidate_that_passes_wins_and_later_ones_are_not_probed(self):
        found, prober = self.env({self.dedicated: None, self.project: None, self.controller: None})
        got = found.discover()
        self.assertEqual((got["available"], got["python"], got["source"]),
                         (True, self.dedicated, "dedicated"))
        self.assertEqual(prober.calls, [self.dedicated])

    def test_a_candidate_that_merely_exists_is_not_chosen(self):
        found, prober = self.env({self.dedicated: "mujoco_not_installed",
                                  self.project: "mujoco_native_failure", self.controller: None})
        got = found.discover()
        self.assertEqual((got["available"], got["python"], got["source"]),
                         (True, self.controller, "controller"))
        self.assertEqual(prober.calls, [self.dedicated, self.project, self.controller])
        self.assertIsNone(got["reason"])

    def test_nothing_passes_reports_the_most_deliberate_candidate(self):
        found, _ = self.env({self.dedicated: "mujoco_too_old", self.project: "mujoco_native_failure"})
        got = found.discover()
        self.assertEqual((got["available"], got["python"], got["reason"], got["source"]),
                         (False, None, "mujoco_too_old", "dedicated"))
        self.assertTrue(got["message"] and got["repair"])
        # without a dedicated environment, "present but broken" beats "not installed"
        os.remove(self.dedicated)
        found, _ = self.env({self.project: "mujoco_not_installed",
                             self.controller: "mujoco_native_failure"})
        self.assertEqual(found.discover()["reason"], "mujoco_native_failure")

    def test_no_candidate_passes_anywhere_is_not_installed(self):
        found, _ = self.env({})
        got = found.discover()
        self.assertEqual((got["available"], got["reason"]), (False, "mujoco_not_installed"))
        self.assertIn("setup_mujoco.sh", got["repair"])

    def test_explicit_override_is_used_first_and_alone(self):
        chosen = str(self.fx.tmp / "mine" / "python")
        found, prober = self.env({chosen: None, self.dedicated: None}, explicit=chosen)
        got = found.discover()
        self.assertEqual((got["python"], got["source"]), (chosen, "explicit"))
        self.assertEqual(prober.calls, [chosen])

    def test_the_environment_variable_is_the_explicit_choice(self):
        chosen = str(self.fx.tmp / "mine" / "python")
        found, _ = self.env({chosen: None}, environ={mujoco_env.ENV_VAR: f"  {chosen} "})
        self.assertEqual(found.candidates(), [("explicit", chosen)])

    def test_an_invalid_explicit_override_is_a_specific_error_and_nothing_else_is_tried(self):
        # the REAL check, on a path that does not exist, with a working dedicated env present
        good = self.fx.good(Path(self.dedicated))
        bad = str(self.fx.tmp / "nope" / "python")
        found = mujoco_env.MujocoEnvironment(self.repo, {}, controller_python=self.controller,
                                             explicit=bad)
        got = found.discover()
        self.assertEqual((got["available"], got["reason"], got["source"], got["python"]),
                         (False, "mujoco_python_missing", "explicit", None))
        self.assertEqual([c["path"] for c in got["candidates"]], [bad])
        self.assertIn("HARVEST_MUJOCO_PYTHON", got["message"])
        # ... and without the override the dedicated environment is found by itself
        found = mujoco_env.MujocoEnvironment(self.repo, {}, controller_python=self.controller)
        got = found.discover()
        self.assertEqual((got["available"], got["python"], got["version"]), (True, good, "3.2.1"))

    def test_public_carries_no_path_detail_or_traceback(self):
        for outcomes in ({self.dedicated: None}, {self.dedicated: "mujoco_native_failure"}):
            found, _ = self.env(outcomes)
            text = json.dumps(found.public())
            with self.subTest(outcomes=outcomes):
                for secret in (str(self.fx.tmp), "Traceback", "site-packages", "/bin/python",
                               "candidates", "detail"):
                    self.assertNotIn(secret, text)
                self.assertIn(".venv-mujoco", text)             # a name, not a location

    def test_result_is_cached_until_refresh_or_a_change_on_disk(self):
        os.remove(self.dedicated)
        found, prober = self.env({self.dedicated: None})
        for _ in range(25):
            self.assertFalse(found.discover()["available"])
        self.assertEqual(found.probes_run, 2)                   # project + controller, once
        found.discover(refresh=True)
        self.assertEqual(found.probes_run, 4)
        # the dedicated environment appears (scripts/setup_mujoco.sh ran): seen without a restart
        Path(self.dedicated).write_text("#!/bin/sh\n")
        Path(self.dedicated).chmod(0o755)
        got = found.discover()
        self.assertEqual((got["available"], got["source"]), (True, "dedicated"))
        self.assertEqual(found.probes_run, 5)
        found.discover()
        self.assertEqual(found.probes_run, 5)

    def test_describe_is_the_local_diagnostic_with_paths_and_a_repair(self):
        code, text = mujoco_env.describe(self.repo, {mujoco_env.ENV_VAR: "/nope/python"},
                                         controller_python=self.controller)
        self.assertEqual(code, 1)
        for part in ("/nope/python", "mujoco_python_missing", "REPAIR:", "nothing else is tried"):
            self.assertIn(part, text)
        self.fx.good(Path(self.dedicated))
        code, text = mujoco_env.describe(self.repo, {}, controller_python=self.controller)
        self.assertEqual(code, 0)
        self.assertIn("RESULT: available", text)
        self.assertIn("3.2.1", text)
        self.assertIn(self.dedicated, text)


class TestEngineRegistry(unittest.TestCase):
    def setUp(self):
        self.fx = Fixture(self)
        self.controller = str(self.fx.tmp / "ctl" / "python3")
        Path(self.controller).parent.mkdir()
        Path(self.controller).write_text("#!/bin/sh\n")
        Path(self.controller).chmod(0o755)

    def registry(self, outcomes, **kwargs):
        self.prober = Prober(outcomes)
        return engines.EngineRegistry(self.fx.repo, env={}, gpu_check=lambda: False,
                                      local_python=self.controller, cache_s=0.0,
                                      mujoco_prober=self.prober, **kwargs)

    def mujoco(self, registry, refresh=False):
        return next(e for e in registry.capabilities(refresh) if e["id"] == "mujoco")

    def test_status_polls_do_not_probe(self):
        registry = self.registry({})
        for _ in range(40):                                     # cache_s=0: every call re-reads
            self.assertFalse(self.mujoco(registry)["available"])
        self.assertEqual(registry.mujoco.probes_run, 1)
        self.mujoco(registry, refresh=True)
        self.assertEqual(registry.mujoco.probes_run, 2)

    def test_choice_has_reason_repair_source_and_no_paths(self):
        row = self.mujoco(self.registry({self.controller: "mujoco_native_failure"}))
        self.assertEqual((row["available"], row["reason"]), (False, "mujoco_native_failure"))
        self.assertIn("native library", row["message"])
        self.assertTrue(row["repair"])
        self.assertEqual(row["source"], mujoco_env.SOURCES["controller"])
        self.assertIsInstance(row["checked_unix"], float)
        text = json.dumps(registry_rows := self.registry({}).capabilities())
        self.assertNotIn(str(self.fx.tmp), text)
        self.assertNotIn("Traceback", text)
        self.assertEqual([r["id"] for r in registry_rows], list(engines.PREFERENCE))

    def test_an_explicit_choice_is_never_substituted(self):
        registry = self.registry({})
        got = registry.resolve("mujoco")
        self.assertEqual((got["engine"], got["available"], got["reason_code"]),
                         (None, False, "mujoco_not_installed"))
        self.assertEqual(registry.resolve("auto")["engine"], "lightweight")

    def test_argv_uses_the_interpreter_that_passed_and_raises_when_none_did(self):
        with self.assertRaises(RuntimeError):
            self.registry({}).argv("mujoco", run_dir="/tmp/x", launch_id="l1", profile="pilot6_grid")
        registry = self.registry({self.controller: None})
        self.assertEqual(registry.mujoco_python, self.controller)
        argv = registry.argv("mujoco", run_dir="/tmp/x", launch_id="l1", profile="pilot6_grid")
        self.assertEqual(argv[0], self.controller)

    def test_an_invalid_override_reaches_the_choice_as_its_own_reason(self):
        row = self.mujoco(engines.EngineRegistry(
            self.fx.repo, env={mujoco_env.ENV_VAR: "/nope/python"}, gpu_check=lambda: False,
            local_python=self.controller))
        self.assertEqual((row["available"], row["reason"]), (False, "mujoco_python_missing"))
        self.assertNotIn("/nope", json.dumps(row))


class RecheckController(ScriptedController):
    def __init__(self):
        super().__init__()
        self.available = False

    def __call__(self, operation, payload=None, timeout=3.0):
        if operation == "choices" and not self.down:
            self.calls.append((operation, payload or {}))
            row = {"id": "mujoco", "label": "MuJoCo CPU", "motion": "physics", "views": ["3d", "map"],
                   "available": self.available, "version": "3.3.0" if self.available else None,
                   "reason": None if self.available else "mujoco_not_installed",
                   "message": None if self.available else "The MuJoCo Python package is not installed.",
                   "repair": None if self.available else "Run scripts/setup_mujoco.sh once.",
                   "source": "the project's MuJoCo environment (.venv-mujoco)", "checked_unix": 1.0}
            light = {"id": "lightweight", "label": "Lightweight CPU", "motion": "kinematic",
                     "views": ["3d", "map"], "available": True, "version": "bundled", "reason": None,
                     "message": None}
            return {"ok": True, "engines": [row, light], "automatic": {"engine": "lightweight"},
                    "preference": ["isaac", "mujoco", "lightweight"]}
        return super().__call__(operation, payload, timeout)


class TestRecheck(ApiCase):
    def setUp(self):
        super().setUp()
        self.controller = RecheckController()
        self.control = service.SimulatorControl(
            configured=True, operator_access=access.OperatorAccess(operator_token="t" * 40),
            requester=self.controller)
        import server                                           # noqa: PLC0415
        server._CONTROL = self.control

    def mujoco(self, doc):
        return next(c for c in doc["engines"]["choices"] if c["id"] == "mujoco")

    def test_recheck_refreshes_the_choices_and_starts_nothing(self):
        first = self.status()
        self.assertEqual(first["actions"], ["start", "recheck"])
        self.assertFalse(self.mujoco(first)["available"])
        self.assertTrue(self.mujoco(first)["repair"])
        self.controller.available = True                        # installed meanwhile
        self.assertFalse(self.mujoco(self.status())["available"])   # polls do not look again
        code, doc, _ = self.post("recheck", {})
        self.assertEqual((code, doc["rechecked"]), (200, True))
        self.assertTrue(self.mujoco(doc)["available"])
        self.assertEqual(self.controller.sent("choices")[-1][1], {"refresh": True})
        self.assertEqual(self.controller.sent("start", "stop", "camera"), [])
        self.assertEqual(doc["simulator"]["process"], "stopped")
        polls = [c for c in self.controller.sent("choices") if c[1].get("refresh")]
        for _ in range(5):
            self.status()
        self.assertEqual([c for c in self.controller.sent("choices") if c[1].get("refresh")], polls)

    def test_only_an_empty_object(self):
        for body in ({"engine": "mujoco"}, {"python": "/usr/bin/python3"}):
            with self.subTest(body=body):
                code, doc, _ = self.post("recheck", body)
                self.assertEqual((code, doc["error"]), (400, "bad_request"))
        self.assertEqual([c for c in self.controller.sent("choices") if c[1].get("refresh")], [])

    def test_every_defence_applies(self):
        good = self.operator()
        cases = {
            "no origin": ({k: v for k, v in good.items() if k != "Origin"}, 403, "cross_origin"),
            "other origin": ({**good, "Origin": "http://evil.example"}, 403, "cross_origin"),
            "text content type": ({**good, "Content-Type": "text/plain"}, 415, "content_type"),
            "no csrf": ({k: v for k, v in good.items() if k != "X-HARVEST-CSRF"}, 403, "csrf"),
            "behind a proxy": ({**good, "X-Forwarded-For": "127.0.0.1"}, 403, "operator_required"),
        }
        for name, (headers, status, error) in cases.items():
            with self.subTest(case=name):
                code, body, _ = self.post("recheck", {}, headers=headers)
                self.assertEqual((code, body["error"]), (status, error))
        self.assertEqual([c for c in self.controller.sent("choices") if c[1].get("refresh")], [])
        self.assertEqual(self.call("/api/simulator/recheck")[0], 404)       # GET

    def test_refused_while_a_session_runs(self):
        self.controller.process = "running"
        self.assertNotIn("recheck", self.status()["actions"])
        self.assertEqual(self.control.recheck()["reason"], "session_active")
        code, doc, _ = self.post("recheck", {})
        self.assertEqual((code, doc["rechecked"], doc["refusal"]["reason"]),
                         (409, False, "session_active"))
        self.assertEqual([c for c in self.controller.sent("choices") if c[1].get("refresh")], [])
        self.controller.process = "starting"
        self.assertEqual(self.control.recheck()["reason"], "session_active")

    def test_rate_limited(self):
        codes = [self.post("recheck", {})[0] for _ in range(8)]
        self.assertEqual(codes[0], 200)
        self.assertIn(429, codes)
        self.assertLessEqual(codes.count(200), 4)

    def test_an_unreachable_controller_is_not_a_success(self):
        headers = self.operator()
        self.controller.down = "unreachable"
        code, doc, _ = self.post("recheck", {}, headers=headers)
        self.assertNotEqual(code, 200)
        self.assertFalse(doc.get("rechecked"))


if __name__ == "__main__":
    unittest.main()
