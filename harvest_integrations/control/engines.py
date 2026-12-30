"""The simulation engines HARVEST can manage, and which one "Automatic" means.

A closed registry: a request names an engine ID from ``ENGINE_IDS`` and nothing
else.  Command lines are built here, on the host, from fixed parts -- no path,
argument or environment variable ever comes from a request.

Capability checks are INEXPENSIVE by design: they look for an install, a
driver, a Python module.  None of them boots an engine, loads a GPU context or
touches the network, so they are safe to run from a status poll.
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

#: Why an engine is unavailable: code -> sentence for the operator.
UNAVAILABLE = {
    "isaac_not_installed": "Isaac Sim is not installed on this computer.",
    "no_gpu": "No NVIDIA GPU was found.",
    "no_docker": "Docker is needed for the ROS 2 bridge and was not found.",
    "launcher_missing": "The Isaac Sim launcher script is missing from this checkout.",
    "mujoco_not_installed": "The MuJoCo Python package is not installed "
                            "(pip install -r requirements-mujoco.txt).",
    "mujoco_too_old": "The installed MuJoCo is older than 3.0.",
    "mujoco_broken": "MuJoCo is installed but failed its self-check.",
}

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


def _mujoco_probe(python: str) -> Tuple[bool, str, str]:
    """(available, reason, version) for the MuJoCo module of ``python``.

    The probe imports the module and steps a two-body model once on the CPU --
    a few tens of milliseconds, no window, no OpenGL context.
    """
    code = ("import mujoco,sys;m=mujoco.MjModel.from_xml_string("
            "'<mujoco><worldbody><body><freejoint/><geom size=\".1\"/></body></worldbody></mujoco>');"
            "d=mujoco.MjData(m);mujoco.mj_step(m,d);print(mujoco.__version__)")
    try:
        out = subprocess.run([python, "-c", code], capture_output=True, text=True, timeout=30,
                             env={**os.environ, "MUJOCO_GL": "disable"})
    except (OSError, subprocess.SubprocessError):
        return (False, "mujoco_not_installed", "")
    if out.returncode != 0:
        missing = "No module named" in out.stderr
        return (False, "mujoco_not_installed" if missing else "mujoco_broken", "")
    version = out.stdout.strip().splitlines()[-1] if out.stdout.strip() else ""
    try:
        if int(version.split(".")[0]) < 3:
            return (False, "mujoco_too_old", version)
    except ValueError:
        return (False, "mujoco_broken", version)
    return (True, "", version)


class EngineRegistry:
    """What can run here, why not, and the fixed command line for each engine."""

    def __init__(self, repo: Path, *, env: Optional[Dict[str, str]] = None,
                 dashboard_url: Optional[str] = None,
                 gpu_check: Optional[Callable[[], bool]] = None,
                 isaac_argv: Optional[Sequence[str]] = None,
                 local_python: Optional[str] = None,
                 mujoco_python: Optional[str] = None,
                 overrides: Optional[Dict[str, Dict[str, Any]]] = None,
                 cache_s: float = 20.0) -> None:
        self.repo = Path(repo)
        self.env = dict(os.environ if env is None else env)
        self.dashboard_url = dashboard_url or (
            f"http://127.0.0.1:{self.env.get('HARVEST_PORT', '8765')}")
        self._gpu_check = gpu_check or gpu_present
        self.isaac_argv = list(isaac_argv) if isaac_argv else [
            str(self.repo / "scripts" / "run_isaac_sim.sh")]
        self.local_python = local_python or sys.executable
        venv = self.repo / ".venv" / "bin" / "python"
        self.mujoco_python = (mujoco_python or self.env.get("HARVEST_MUJOCO_PYTHON")
                              or (str(venv) if venv.is_file() else self.local_python))
        #: Tests and fixtures may pin an engine's availability / argv.
        self.overrides = overrides or {}
        self._cache_s = cache_s
        self._cache: Optional[Tuple[float, List[Dict[str, Any]]]] = None
        self._lock = threading.Lock()

    # -------------------------------------------------------------- checks --
    def _check(self, engine: str) -> Dict[str, Any]:
        out: Dict[str, Any] = {"id": engine, "label": LABELS[engine], "motion": MOTION[engine],
                               "views": list(VIEWS[engine]), "available": False,
                               "reason": None, "message": None, "version": None}
        override = self.overrides.get(engine) or {}
        if "available" in override:
            out["available"] = bool(override["available"])
            out["reason"] = override.get("reason")
            out["version"] = override.get("version")
        elif engine == "lightweight":
            out["available"] = True
            out["version"] = "bundled"
        elif engine == "mujoco":
            ok, reason, version = _mujoco_probe(self.mujoco_python)
            out.update(available=ok, reason=reason or None, version=version or None)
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
        return out

    def capabilities(self, refresh: bool = False) -> List[Dict[str, Any]]:
        """Every engine, in preference order, with why it can or cannot run."""
        with self._lock:
            if (not refresh and self._cache is not None
                    and time.monotonic() - self._cache[0] < self._cache_s):
                return self._cache[1]
        result = [self._check(engine) for engine in PREFERENCE]
        with self._lock:
            self._cache = (time.monotonic(), result)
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
        python = self.mujoco_python if engine == "mujoco" else self.local_python
        return [python, "-m", "harvest_integrations.simulators.runner",
                "--engine", engine, "--url", self.dashboard_url,
                "--run-dir", str(run_dir), "--launch-id", launch_id, "--profile", profile]


__all__ = ["AUTO", "ENGINE_IDS", "EngineRegistry", "LABELS", "MOTION", "PREFERENCE",
           "UNAVAILABLE", "VIEWS", "gpu_present"]
