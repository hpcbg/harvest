"""Which Python runs the MuJoCo CPU engine on this host, and whether it works.

The MuJoCo engine is a separate worker process, so the question "is MuJoCo
available?" is a question about ONE interpreter: the one the worker would be
launched with.  This module finds that interpreter, checks it by running the
same things the worker needs, and says precisely what is wrong when it fails.

Where the interpreter comes from, in this order (documented in
docs/live-farm-simulation.md):

1. ``HARVEST_MUJOCO_PYTHON`` -- an explicit choice.  It is used or it is an
   error; nothing else is tried in its place.
2. ``<repo>/.venv-mujoco/bin/python`` -- the dedicated environment that
   ``scripts/setup_mujoco.sh`` creates (run once by the launcher, see
   control/mujoco_setup.py).  Not considered while its installation is
   unfinished.
3. ``<repo>/.venv/bin/python`` -- the project environment, if MuJoCo was
   installed into it.
4. the interpreter running the controller.

Without an explicit choice the FIRST candidate that passes the whole check is
used.  A candidate is never chosen because it merely exists: an interpreter
without MuJoCo is skipped, and when none passes, the failure reported is that
of the most deliberate candidate (the dedicated environment when there is one).

The check is one short subprocess: import the dependencies, import MuJoCo,
compare its version with ``requirements-mujoco.txt``, compile a model, take a
physics step and import HARVEST's MuJoCo worker.  No window, no OpenGL.  The
result is cached; it is recomputed only when asked (``refresh``) or when the
candidate environments change on disk -- never on a status poll.

Nothing here installs anything.
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

ENV_VAR = "HARVEST_MUJOCO_PYTHON"
DEDICATED_DIR = ".venv-mujoco"
REQUIREMENTS = "requirements-mujoco.txt"
SETUP_COMMAND = "scripts/setup_mujoco.sh"
LAUNCH_COMMAND = "./run_harvest_dashboard.sh"
#: In the dedicated environment from the start of an installation until its
#: check has passed (written and removed by the setup script).
INCOMPLETE_MARK = ".harvest-setup-incomplete"
#: Used when requirements-mujoco.txt cannot be read (it states the real floor).
FALLBACK_MIN_VERSION = (3, 1)
PROBE_TIMEOUT_S = 20.0
#: An upper bound for one whole discovery (every candidate), so "Recheck
#: availability" always answers.
DISCOVERY_BUDGET_S = 45.0

#: source id -> how it is named to an operator (never an absolute path).
SOURCES = {
    "explicit": "the interpreter named by HARVEST_MUJOCO_PYTHON",
    "dedicated": "the project's MuJoCo environment (.venv-mujoco)",
    "project": "the project environment (.venv)",
    "controller": "the interpreter running the HARVEST controller",
}

_RETRY = f"run {LAUNCH_COMMAND} again on this computer"
_REPAIR_SETUP = (f"{_RETRY[0].upper()}{_RETRY[1:]}: it prepares MuJoCo by itself "
                 f"({SETUP_COMMAND} does the same by hand).")
#: reason code -> (what is wrong, what to do).  Safe for a web page: no path,
#: no traceback, no environment value.
REASONS: Dict[str, Tuple[str, str]] = {
    "mujoco_python_missing": (
        "HARVEST_MUJOCO_PYTHON names an interpreter that does not exist.",
        "Correct or unset HARVEST_MUJOCO_PYTHON and restart HARVEST "
        "(python3 -m harvest_integrations.control mujoco-check shows the details)."),
    "mujoco_python_not_executable": (
        "The Python interpreter chosen for MuJoCo cannot be executed (permissions).",
        "Make it executable, or unset HARVEST_MUJOCO_PYTHON and run "
        f"{SETUP_COMMAND}."),
    "mujoco_probe_timeout": (
        "The MuJoCo self-check did not finish in time.",
        "Choose Recheck availability; if it repeats, run "
        "python3 -m harvest_integrations.control mujoco-check on this computer."),
    "mujoco_not_installed": (
        "The MuJoCo Python package is not installed for HARVEST on this computer.",
        _REPAIR_SETUP),
    "mujoco_dependency_missing": (
        "MuJoCo is installed, but a package it or HARVEST's MuJoCo worker needs is missing.",
        f"Run {SETUP_COMMAND} again to complete the environment, then Recheck availability."),
    "mujoco_too_old": (
        "The installed MuJoCo is older than HARVEST supports.",
        f"Run {SETUP_COMMAND} to install a supported version, then Recheck availability."),
    "mujoco_native_failure": (
        "MuJoCo is installed, but its native library failed to load on this computer.",
        "Run python3 -m harvest_integrations.control mujoco-check for the loader's "
        f"message; reinstalling with {SETUP_COMMAND} --recreate usually repairs it."),
    "mujoco_step_failed": (
        "MuJoCo loaded, but compiling a model or taking a physics step failed.",
        "Run python3 -m harvest_integrations.control mujoco-check on this computer."),
    "mujoco_worker_failed": (
        "MuJoCo works, but HARVEST's MuJoCo worker could not be loaded with it.",
        f"Run {SETUP_COMMAND} again (the worker's own requirements are installed there)."),
    "mujoco_broken": (
        "MuJoCo is installed but failed its self-check.",
        "Run python3 -m harvest_integrations.control mujoco-check on this computer."),
    # The automatic setup (control/mujoco_setup.py): under way, or why it failed.
    "mujoco_preparing": (
        "MuJoCo CPU is being prepared and cannot be started yet.",
        "It becomes available here by itself. Lightweight CPU can be used meanwhile."),
    "mujoco_setup_off": (
        "MuJoCo is not installed for HARVEST, and its automatic setup is switched off "
        "(HARVEST_MUJOCO_AUTOSETUP=0).",
        f"Unset that and {_RETRY}, or point HARVEST_MUJOCO_PYTHON at a prepared environment."),
    "mujoco_setup_incomplete": (
        "The MuJoCo environment is only partly installed.", _REPAIR_SETUP),
    "mujoco_setup_interrupted": (
        "The automatic MuJoCo setup was interrupted.",
        f"To continue it, {_RETRY}."),
    "mujoco_setup_download": (
        "The MuJoCo packages could not be downloaded (no network, or a proxy or package "
        "index problem).",
        f"When this computer is online, {_RETRY}. For a computer that stays offline, set "
        "HARVEST_MUJOCO_AUTOSETUP=0 or point HARVEST_MUJOCO_PYTHON at a prepared environment."),
    "mujoco_setup_no_venv": (
        "Python on this computer cannot create virtual environments.",
        f"Install that support (Debian/Ubuntu: apt install python3-venv), then {_RETRY}."),
    "mujoco_setup_permission": (
        "MuJoCo could not be installed: the HARVEST directory or its .venv-mujoco is not "
        "writable by the user who started HARVEST.",
        f"Correct the ownership or permissions, then {_RETRY}."),
    "mujoco_setup_unowned": (
        "A .venv-mujoco directory exists that HARVEST did not create, and it has no working "
        "MuJoCo. It was left untouched.",
        f"Move it away and {_RETRY}, or point HARVEST_MUJOCO_PYTHON at another environment."),
    "mujoco_setup_unsupported": (
        "MuJoCo cannot be installed here: Linux with Python 3.10 or newer is needed.",
        "Use Lightweight CPU, or point HARVEST_MUJOCO_PYTHON at a suitable interpreter."),
    "mujoco_setup_no_package": (
        "No MuJoCo package exists for this computer's Python version or processor.",
        "Use Lightweight CPU, or point HARVEST_MUJOCO_PYTHON at a suitable interpreter."),
    "mujoco_setup_disk": (
        "MuJoCo could not be installed: the disk is full.",
        f"Free some space, then {_RETRY}."),
    "mujoco_setup_timeout": (
        "The automatic MuJoCo setup took too long and was ended.",
        f"To continue it, {_RETRY}."),
    "mujoco_setup_failed": (
        "The automatic MuJoCo setup failed.",
        f"See mujoco_setup.log in HARVEST's run directory on this computer, or run "
        f"{SETUP_COMMAND} there."),
}

# The check itself.  One JSON object on the last line of stdout; every stage
# that was reached is named, so a failure says WHERE it failed.
_PROBE = r'''
import json, sys
out = {"stage": "start", "python": "%d.%d.%d" % sys.version_info[:3]}
def done(reason=None, **extra):
    out.update(extra)
    out["reason"] = reason
    print(json.dumps(out))
    sys.exit(0)
repo = sys.argv[1]
floor = tuple(int(x) for x in sys.argv[2].split("."))
out["stage"] = "dependencies"
try:
    import numpy
except ModuleNotFoundError as e:
    done("mujoco_dependency_missing", missing=e.name, detail=str(e))
except Exception as e:
    done("mujoco_dependency_missing", missing="numpy", detail="%s: %s" % (type(e).__name__, e))
out["stage"] = "import"
try:
    import mujoco
except ModuleNotFoundError as e:
    if e.name == "mujoco":
        done("mujoco_not_installed", detail=str(e))
    done("mujoco_dependency_missing", missing=e.name, detail=str(e))
except (ImportError, OSError) as e:
    done("mujoco_native_failure", detail="%s: %s" % (type(e).__name__, e))
except Exception as e:
    done("mujoco_broken", detail="%s: %s" % (type(e).__name__, e))
out["version"] = getattr(mujoco, "__version__", "")
out["stage"] = "version"
try:
    have = tuple(int(x) for x in out["version"].split(".")[:len(floor)])
except ValueError:
    done("mujoco_broken", detail="unreadable version %r" % out["version"])
if have < floor:
    done("mujoco_too_old", detail="%s < %s" % (out["version"], sys.argv[2]))
out["stage"] = "compile"
try:
    model = mujoco.MjModel.from_xml_string(
        '<mujoco><worldbody><geom type="plane" size="5 5 .1"/>'
        '<body pos="0 0 .5"><freejoint/><geom size=".1"/></body></worldbody></mujoco>')
    data = mujoco.MjData(model)
    out["stage"] = "step"
    for _ in range(20):
        mujoco.mj_step(model, data)
    z = float(data.qpos[2])
    if not (0.0 < z < 0.5):
        done("mujoco_step_failed", detail="a dropped body ended at z=%r" % z)
except Exception as e:
    done("mujoco_step_failed", detail="%s: %s" % (type(e).__name__, e))
out["stage"] = "worker"
try:
    import yaml  # noqa: F401  -- the worker reads config.yaml, after its imports
    sys.path.insert(0, repo)
    from harvest_integrations.simulators import mujoco_backend, runner  # noqa: F401
except ModuleNotFoundError as e:
    done("mujoco_dependency_missing" if not (e.name or "").startswith("harvest_integrations")
         else "mujoco_worker_failed", missing=e.name, detail=str(e))
except Exception as e:
    done("mujoco_worker_failed", detail="%s: %s" % (type(e).__name__, e))
out["stage"] = "passed"
done(None)
'''


def minimum_version(repo: Path) -> Tuple[int, ...]:
    """The MuJoCo floor stated in requirements-mujoco.txt (``mujoco>=X.Y``)."""
    try:
        text = (Path(repo) / REQUIREMENTS).read_text(encoding="utf-8")
    except OSError:
        return FALLBACK_MIN_VERSION
    for line in text.splitlines():
        match = re.match(r"\s*mujoco\s*>=\s*([0-9]+(?:\.[0-9]+)*)", line)
        if match:
            return tuple(int(part) for part in match.group(1).split("."))
    return FALLBACK_MIN_VERSION


def probe(python: str, repo: Path, *, timeout_s: float = PROBE_TIMEOUT_S,
          env: Optional[Dict[str, str]] = None) -> Dict[str, Any]:
    """Check one interpreter.  ``{"ok", "reason", "version", "python_version",
    "stage", "detail", "missing", "seconds"}`` -- ``detail`` is for the local
    diagnostic only and never leaves this computer's terminal."""
    result: Dict[str, Any] = {"ok": False, "reason": None, "version": None,
                              "python_version": None, "stage": "launch", "detail": None,
                              "missing": None, "seconds": 0.0}
    path = Path(python)
    if not path.exists():
        result.update(reason="mujoco_python_missing", detail="no such file")
        return result
    if path.is_dir() or not os.access(str(path), os.X_OK):
        result.update(reason="mujoco_python_not_executable",
                      detail="not an executable file for this user")
        return result
    floor = ".".join(str(part) for part in minimum_version(repo))
    # The worker's own environment: no display, no OpenGL, and nothing
    # inherited that could make this check pass where the worker would not.
    child_env = {key: value for key, value in (env if env is not None else os.environ).items()
                 if key not in ("PYTHONPATH", "PYTHONHOME", "PYTHONSTARTUP")}
    child_env["MUJOCO_GL"] = "disable"
    started = time.monotonic()
    try:
        done = subprocess.run([str(path), "-c", _PROBE, str(repo), floor],
                              capture_output=True, text=True, timeout=timeout_s,
                              cwd=str(repo), env=child_env)
    except subprocess.TimeoutExpired:
        result.update(reason="mujoco_probe_timeout", seconds=round(time.monotonic() - started, 2),
                      detail=f"no answer within {timeout_s:.0f} s")
        return result
    except PermissionError as exc:
        result.update(reason="mujoco_python_not_executable", detail=str(exc))
        return result
    except OSError as exc:
        result.update(reason="mujoco_python_missing", detail=str(exc))
        return result
    result["seconds"] = round(time.monotonic() - started, 2)
    report: Dict[str, Any] = {}
    for line in reversed(done.stdout.strip().splitlines()):
        try:
            parsed = json.loads(line)
        except ValueError:
            continue
        if isinstance(parsed, dict) and "stage" in parsed:
            report = parsed
            break
    result.update(version=report.get("version") or None,
                  python_version=report.get("python"), stage=report.get("stage", "launch"),
                  missing=report.get("missing"), detail=report.get("detail"))
    if not report:
        # No report at all: the interpreter did not get as far as printing one.
        # A negative return code is a signal -- a native crash while loading.
        tail = (done.stderr or "").strip().splitlines()[-1:] or [""]
        result.update(reason="mujoco_native_failure" if done.returncode < 0 else "mujoco_broken",
                      detail=(f"ended by signal {-done.returncode}" if done.returncode < 0
                              else f"exit code {done.returncode}: {tail[0][:200]}"))
        return result
    if report.get("reason"):
        result["reason"] = report["reason"]
        return result
    if report.get("stage") != "passed":
        result.update(reason="mujoco_broken", detail="the check stopped early")
        return result
    result["ok"] = True
    return result


class MujocoEnvironment:
    """Discovery and its cached result for one HARVEST checkout."""

    def __init__(self, repo: Path, env: Optional[Dict[str, str]] = None,
                 controller_python: Optional[str] = None,
                 explicit: Optional[str] = None,
                 prober=probe) -> None:
        self.repo = Path(repo)
        self.env = dict(os.environ if env is None else env)
        self.controller_python = controller_python or sys.executable
        #: ``explicit`` (a constructor argument, used by tests) behaves exactly
        #: like the environment variable.
        self.explicit = explicit if explicit is not None else (
            self.env.get(ENV_VAR) or "").strip() or None
        self._prober = prober
        self._cached: Optional[Dict[str, Any]] = None
        self._signature: Optional[Tuple] = None
        self.probes_run = 0                       # for tests: discovery is not per-poll

    # ---------------------------------------------------------- candidates --
    def candidates(self) -> List[Tuple[str, str]]:
        """``[(source, interpreter path)]`` in the documented order."""
        if self.explicit:
            return [("explicit", self.explicit)]
        found: List[Tuple[str, str]] = []
        seen = set()
        for source, path in (
                ("dedicated", self.repo / DEDICATED_DIR / "bin" / "python"),
                ("project", self.repo / ".venv" / "bin" / "python"),
                ("controller", Path(self.controller_python))):
            # A venv's python is a symlink to the base interpreter: compare the
            # paths as written, not resolved, or every venv "is" the system one.
            key = os.path.abspath(str(path))
            if key in seen or not os.path.lexists(key):
                continue
            seen.add(key)
            found.append((source, key))
        return found

    def signature(self) -> Tuple:
        """Changes when a candidate environment appears, goes or is modified
        (a few ``stat`` calls -- cheap enough for a status poll)."""
        marks: List[Tuple] = [("explicit", self.explicit)]
        for source, path in self.candidates():
            root = Path(path).parent.parent
            stamps: List[float] = []
            for item in [Path(path), root / "pyvenv.cfg"] + sorted(root.glob("lib/python*/site-packages")):
                try:
                    stamps.append(item.stat().st_mtime)
                except OSError:
                    stamps.append(-1.0)
            marks.append((source, path, tuple(stamps), source == "dedicated" and self.incomplete()))
        return tuple(marks)

    def incomplete(self) -> bool:
        """The dedicated environment is being installed, or that was cut short."""
        return (self.repo / DEDICATED_DIR / INCOMPLETE_MARK).exists()

    # ------------------------------------------------------------ discover --
    def discover(self, refresh: bool = False) -> Dict[str, Any]:
        """The interpreter to use and the outcome of its check.

        ``{"available", "python"|None, "source", "source_label", "reason",
        "message", "repair", "version", "checked_unix", "candidates": [...]}``.
        ``python`` and the per-candidate details are for local use (launching,
        the CLI diagnostic); ``public()`` gives the part a web page may show.
        """
        signature = self.signature()
        if not refresh and self._cached is not None and signature == self._signature:
            return self._cached
        deadline = time.monotonic() + DISCOVERY_BUDGET_S
        checked: List[Dict[str, Any]] = []
        chosen: Optional[Dict[str, Any]] = None
        for source, path in self.candidates():
            if source == "dedicated" and self.incomplete():
                # Never load packages that are being written at this moment.
                checked.append({"ok": False, "reason": "mujoco_setup_incomplete", "version": None,
                                "stage": "setup", "source": source, "path": path})
                continue
            budget = max(2.0, min(PROBE_TIMEOUT_S, deadline - time.monotonic()))
            self.probes_run += 1
            outcome = dict(self._prober(path, self.repo, timeout_s=budget, env=self.env))
            outcome.update(source=source, path=path)
            checked.append(outcome)
            if outcome["ok"]:
                chosen = outcome
                break
        if chosen is None and checked:
            # Nothing passed.  Report the most deliberate candidate: the
            # explicit one, else the dedicated environment, else the one that
            # got furthest (MuJoCo present but broken beats "not installed").
            order = {"explicit": 0, "dedicated": 1}
            blame = min(checked, key=lambda c: (
                order.get(c["source"], 2 if c["reason"] != "mujoco_not_installed" else 3)))
        else:
            blame = chosen
        result: Dict[str, Any] = {
            "available": chosen is not None,
            "python": chosen["path"] if chosen else None,
            "source": blame["source"] if blame else None,
            "source_label": SOURCES.get(blame["source"]) if blame else None,
            "reason": None if chosen else (blame["reason"] if blame else "mujoco_not_installed"),
            "version": blame.get("version") if blame else None,
            "minimum_version": ".".join(str(p) for p in minimum_version(self.repo)),
            "checked_unix": round(time.time(), 1),
            "candidates": checked,
        }
        message, repair = REASONS.get(result["reason"] or "", (None, None))
        result["message"], result["repair"] = message, repair
        self._cached, self._signature = result, self.signature()
        return result

    def public(self, refresh: bool = False) -> Dict[str, Any]:
        """What a status document may carry: no path, no detail, no traceback."""
        found = self.discover(refresh)
        return {key: found[key] for key in (
            "available", "source", "source_label", "reason", "message", "repair",
            "version", "minimum_version", "checked_unix")}


def describe(repo: Path, env: Optional[Dict[str, str]] = None,
             controller_python: Optional[str] = None) -> Tuple[int, str]:
    """The local diagnostic (``... control mujoco-check``): exit code and text.
    Prints interpreter paths and loader messages -- for a terminal on this
    computer, never for the web status."""
    environment = MujocoEnvironment(repo, env, controller_python)
    found = environment.discover(refresh=True)
    lines = ["MuJoCo CPU engine -- availability check",
             f"  supported: mujoco >= {found['minimum_version']} ({REQUIREMENTS})",
             f"  {ENV_VAR}: {environment.explicit or '(not set)'}",
             "  candidates, in the order they are tried:"]
    if environment.explicit:
        lines.append("    (an explicit interpreter is set, so nothing else is tried)")
    for item in found["candidates"]:
        state = "PASS" if item["ok"] else "FAIL"
        lines.append(f"    [{state}] {SOURCES[item['source']]}")
        lines.append(f"           interpreter : {item['path']}")
        lines.append(f"           python      : {item.get('python_version') or 'not started'}")
        lines.append(f"           mujoco      : {item.get('version') or 'not imported'}")
        lines.append(f"           reached     : {item.get('stage')} ({item.get('seconds', 0)} s)")
        if not item["ok"]:
            message, repair = REASONS.get(item["reason"], REASONS["mujoco_broken"])
            lines.append(f"           problem     : {item['reason']} -- {message}")
            if item.get("missing"):
                lines.append(f"           missing     : {item['missing']}")
            if item.get("detail"):
                lines.append(f"           detail      : {item['detail']}")
    if not found["candidates"]:
        lines.append("    (none exist)")
    lines.append("")
    if found["available"]:
        lines.append(f"RESULT: available -- {SOURCES[found['source']]}, mujoco {found['version']}.")
        lines.append("        This interpreter runs the check AND the worker.")
        return 0, "\n".join(lines)
    lines.append(f"RESULT: unavailable -- {found['message']}")
    lines.append(f"REPAIR: {found['repair']}")
    return 1, "\n".join(lines)


__all__ = ["DEDICATED_DIR", "ENV_VAR", "INCOMPLETE_MARK", "MujocoEnvironment", "REASONS", "SETUP_COMMAND",
           "SOURCES", "describe", "minimum_version", "probe"]
