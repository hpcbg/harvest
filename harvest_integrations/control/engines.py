"""The simulation engines HARVEST can manage, and which one "Automatic" means.

A closed registry: a request names an engine ID from ``ENGINE_IDS`` and nothing
else.  Command lines are built here, on the host, from fixed parts -- no path,
argument or environment variable ever comes from a request.

Capability checks are INEXPENSIVE by design: they look for an install, a
driver, a Python module.  None of them boots an engine, loads a GPU context or
touches the network.  The MuJoCo check (control/mujoco_env.py) runs a short
subprocess, so its result is kept until someone asks again ("Recheck
availability", a start) or the candidate environments change on disk -- a
status poll never spawns it.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from . import mujoco_env

AUTO = "auto"
ENGINE_IDS = ("isaac", "mujoco", "lightweight")
#: "Automatic" prefers the most capable engine that is actually usable here.
PREFERENCE = ("isaac", "mujoco", "lightweight")

LABELS = {
    "isaac": "Isaac Sim",
    "mujoco": "MuJoCo CPU",
    "lightweight": "Lightweight CPU",
    AUTO: "Automatic",
}
MOTION = {
    "isaac": "PhysX vehicle physics, RTX camera",
    "mujoco": "CPU rigid-body physics",
    "lightweight": "Kinematic simulation",
}
VIEWS = {
    "isaac": ["isaac_camera", "browser3d", "map"],
    "mujoco": ["browser3d", "map"],
    "lightweight": ["browser3d", "map"],
}
#: Whether an engine renders, and so whether it can publish the onboard
#: cameras on ROS 2.  The CPU engines compute motion and render nothing: what
#: the browser draws from their poses is no sensor reading.
RENDERS = {"isaac": True, "mujoco": False, "lightweight": False}
ROS_CAMERAS = {
    True: "Publishes the front and rear cameras on ROS 2 (images, CameraInfo and the camera "
          "frames), on demand, from Isaac Sim's own node.",
    False: "No camera images on ROS 2: this engine computes motion on the processor and "
           "renders nothing.",
}

#: Why an engine is unavailable: code -> sentence for the operator.
UNAVAILABLE = {
    "isaac_not_installed": "Isaac Sim is not installed on this computer.",
    "no_gpu": "No NVIDIA GPU was found.",
    "no_docker": "Docker is needed for the ROS 2 bridge and was not found.",
    "launcher_missing": "The Isaac Sim launcher script is missing from this checkout.",
}
UNAVAILABLE.update({code: text for code, (text, _repair) in mujoco_env.REASONS.items()})
#: What to do about it, where there is something to do: code -> sentence.
REPAIR = {code: repair for code, (_text, repair) in mujoco_env.REASONS.items()}

_ISAAC_ROOTS = ("/data/isaac-sim/isaac-sim-6.0.1", "/isaac-sim", "~/isaacsim",
                "~/.local/share/ov/pkg/isaac-sim-4.5.0", "/opt/isaac-sim")


def _isaac_root(repo: Path, env: Dict[str, str]) -> Optional[Path]:
    """Where Isaac Sim is installed, the way scripts/run_isaac_sim.sh looks."""
    candidates: List[str] = []
    if env.get("ISAAC_SIM_ROOT"):
        candidates.append(env["ISAAC_SIM_ROOT"])
    else:
        try:
            for line in (repo / "config.local.env").read_text(encoding="utf-8").splitlines():
                key, _, value = line.partition("=")
                if key.strip() == "ISAAC_SIM_ROOT" and value.strip():
                    candidates.append(value.strip().strip("'\""))
        except OSError:
            pass
        candidates.extend(_ISAAC_ROOTS)
        base = Path("/data/isaac-sim")
        if base.is_dir():
            candidates.extend(str(p) for p in sorted(base.glob("isaac-sim-*"), reverse=True))
    for candidate in candidates:
        root = Path(candidate).expanduser()
        if (root / "python.sh").is_file():
            return root
    return None


def gpu_present() -> bool:
    try:
        out = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.SubprocessError):
        return False
    return out.returncode == 0 and "GPU" in out.stdout


class EngineRegistry:
    """What can run here, why not, and the fixed command line for each engine."""

    def __init__(self, repo: Path, *, env: Optional[Dict[str, str]] = None,
                 dashboard_url: Optional[str] = None,
                 gpu_check: Optional[Callable[[], bool]] = None,
                 isaac_argv: Optional[Sequence[str]] = None,
                 local_python: Optional[str] = None,
                 mujoco_python: Optional[str] = None,
                 overrides: Optional[Dict[str, Dict[str, Any]]] = None,
                 cache_s: float = 20.0,
                 mujoco_prober: Optional[Callable[..., Dict[str, Any]]] = None,
                 mujoco_setup_state: Optional[Callable[[], Optional[Dict[str, Any]]]] = None
                 ) -> None:
        self.repo = Path(repo)
        self.env = dict(os.environ if env is None else env)
        self.dashboard_url = dashboard_url or (
            f"http://127.0.0.1:{self.env.get('HARVEST_PORT', '8765')}")
        self._gpu_check = gpu_check or gpu_present
        self.isaac_argv = list(isaac_argv) if isaac_argv else [
            str(self.repo / "scripts" / "run_isaac_sim.sh")]
        self.local_python = local_python or sys.executable
        #: Finds, checks and remembers the ONE interpreter that both the
        #: availability check and the MuJoCo worker use.
        self.mujoco = mujoco_env.MujocoEnvironment(
            self.repo, self.env, controller_python=self.local_python, explicit=mujoco_python,
            **({"prober": mujoco_prober} if mujoco_prober else {}))
        #: Reads what the launcher's background setup is doing (a small file).
        self._setup_state = mujoco_setup_state or (lambda: None)
        self._setup_was_active = False
        #: Tests and fixtures may pin an engine's availability / argv.
        self.overrides = overrides or {}
        self._cache_s = cache_s
        self._cache: Optional[Tuple[float, List[Dict[str, Any]], Any]] = None
        self._lock = threading.Lock()
        self._check_lock = threading.Lock()

    # -------------------------------------------------------------- checks --
    @property
    def mujoco_python(self) -> Optional[str]:
        """The interpreter that passed the MuJoCo check (None when none did)."""
        return self.mujoco.discover().get("python")

    def _check_mujoco(self, refresh: bool, setup: Optional[Dict[str, Any]]) -> Dict[str, Any]:
        """The MuJoCo check, aware of an automatic setup in progress."""
        setup = {} if self.mujoco.explicit else (setup or {})
        state = setup.get("state")
        preparing = {"available": False, "reason": "mujoco_preparing", "version": None,
                     "source_label": None, "checked_unix": None}
        if state in ("installing", "validating"):
            # The environment is being written: probing it now would load half
            # a package, and once per file change at that.
            self._setup_was_active = True
            return preparing
        if self._setup_was_active:                # just finished: look afresh, once
            self._setup_was_active, refresh = False, True
        found = self.mujoco.public(refresh)
        if found["available"]:
            return found
        if state == "checking":
            return preparing
        if state == "off" and found["reason"] == "mujoco_not_installed":
            return dict(found, reason="mujoco_setup_off")
        if state == "failed" and setup.get("reason") in mujoco_env.REASONS and (
                found["reason"] in ("mujoco_not_installed", "mujoco_setup_incomplete")
                or setup["reason"] == "mujoco_setup_unowned"):
            found = dict(found, reason=setup["reason"])   # why it is not installed
        return found

    def setup_step(self) -> Optional[str]:
        """Changes whenever the automatic setup takes a step (one file read)."""
        setup = self._setup_state()
        return f"{setup['state']}:{setup.get('started_unix')}" if setup else None

    def mujoco_setup(self) -> Optional[Dict[str, Any]]:
        """The automatic setup for a status document: state and sentences only."""
        setup = self._setup_state()
        if not setup or self.mujoco.explicit:
            return None
        message, repair = mujoco_env.REASONS.get(setup.get("reason") or "", (None, None))
        return {"state": setup["state"],
                "active": setup["state"] in ("checking", "installing", "validating"),
                "reason": setup.get("reason"), "message": message, "repair": repair,
                "started_unix": setup.get("started_unix")}

    def _check(self, engine: str, refresh: bool = False,
               setup: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        out: Dict[str, Any] = {"id": engine, "label": LABELS[engine], "motion": MOTION[engine],
                               "views": list(VIEWS[engine]),
                               "renders": RENDERS[engine],
                               "ros_cameras": ROS_CAMERAS[RENDERS[engine]],
                               "available": False,
                               "reason": None, "message": None, "version": None,
                               "repair": None, "source": None, "checked_unix": None}
        override = self.overrides.get(engine) or {}
        if "available" in override:
            out["available"] = bool(override["available"])
            out["reason"] = override.get("reason")
            out["version"] = override.get("version")
        elif engine == "lightweight":
            out["available"] = True
            out["version"] = "bundled"
        elif engine == "mujoco":
            found = self._check_mujoco(refresh, setup)
            out.update(available=found["available"], reason=found["reason"],
                       version=found["version"], source=found["source_label"],
                       checked_unix=found["checked_unix"])
        else:
            if not (os.path.isfile(self.isaac_argv[0]) and os.access(self.isaac_argv[0], os.X_OK)):
                out["reason"] = "launcher_missing"
            elif _isaac_root(self.repo, self.env) is None:
                out["reason"] = "isaac_not_installed"
            elif not self._gpu_check():
                out["reason"] = "no_gpu"
            elif shutil.which("docker") is None:
                out["reason"] = "no_docker"
            else:
                out["available"] = True
                root = _isaac_root(self.repo, self.env)
                out["version"] = root.name if root else None
        if out["reason"]:
            out["message"] = UNAVAILABLE.get(out["reason"], "Not available on this computer.")
            out["repair"] = REPAIR.get(out["reason"])
        return out

    def capabilities(self, refresh: bool = False) -> List[Dict[str, Any]]:
        """Every engine, in preference order, with why it can or cannot run."""
        setup = self._setup_state()
        if "available" in (self.overrides.get("mujoco") or {}):
            signature = None
        else:
            # A step of the automatic setup invalidates the cache.  While files
            # are being written, only such a step does -- not every new file.
            step = tuple((setup or {}).get(key) for key in ("state", "reason", "started_unix"))
            signature = (step,) if step[0] in ("installing", "validating") \
                else (step, self.mujoco.signature())
        with self._lock:
            if (not refresh and self._cache is not None
                    and time.monotonic() - self._cache[0] < self._cache_s
                    and self._cache[2] == signature):
                return self._cache[1]
        # Serialised: two polls arriving together must not run two checks.
        with self._check_lock:
            with self._lock:
                if (not refresh and self._cache is not None
                        and time.monotonic() - self._cache[0] < self._cache_s
                        and self._cache[2] == signature):
                    return self._cache[1]
            result = [self._check(engine, refresh, setup) for engine in PREFERENCE]
            with self._lock:
                self._cache = (time.monotonic(), result, signature)
        return result

    def resolve(self, requested: str, refresh: bool = False) -> Dict[str, Any]:
        """Which engine a request means, and why.

        ``{"requested", "engine"|None, "reason": sentence, "available": bool}``.
        An explicit choice is never substituted: if it cannot run, the answer
        is "unavailable", not a different engine.
        """
        engines = {e["id"]: e for e in self.capabilities(refresh)}
        if requested != AUTO:
            chosen = engines[requested]
            return {"requested": requested, "engine": requested if chosen["available"] else None,
                    "available": chosen["available"],
                    "reason": (f"{chosen['label']} was selected."
                               if chosen["available"] else chosen["message"]),
                    "reason_code": chosen["reason"]}
        skipped: List[str] = []
        for engine in PREFERENCE:
            if engines[engine]["available"]:
                why = f"Automatic selected {LABELS[engine]}"
                if skipped:
                    why += " · " + " ".join(skipped)
                else:
                    why += " · the most capable engine available here."
                return {"requested": AUTO, "engine": engine, "available": True,
                        "reason": why, "reason_code": None}
            if engines[engine]["reason"] == "mujoco_preparing":
                skipped.append(f"{LABELS[engine]} is still being prepared.")
                continue
            skipped.append(f"{LABELS[engine]} is unavailable ({engines[engine]['message']})")
        return {"requested": AUTO, "engine": None, "available": False,
                "reason": "No simulation engine can run on this computer.",
                "reason_code": "no_engine"}

    # ------------------------------------------------------------ launching --
    def argv(self, engine: str, *, run_dir: Path, launch_id: str, profile: str) -> List[str]:
        """The fixed command line for one engine."""
        override = (self.overrides.get(engine) or {}).get("argv")
        if override:
            return list(override)
        if engine == "isaac":
            return list(self.isaac_argv)
        python = self.local_python
        if engine == "mujoco":
            # The interpreter that PASSED the check -- never another one.
            python = self.mujoco_python
            if not python:
                raise RuntimeError("MuJoCo is not available on this computer")
        return [python, "-m", "harvest_integrations.simulators.runner",
                "--engine", engine, "--url", self.dashboard_url,
                "--run-dir", str(run_dir), "--launch-id", launch_id, "--profile", profile]


__all__ = ["AUTO", "ENGINE_IDS", "EngineRegistry", "LABELS", "MOTION", "PREFERENCE",
           "UNAVAILABLE", "VIEWS", "gpu_present"]
