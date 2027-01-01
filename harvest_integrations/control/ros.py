"""HARVEST's ROS 2 services: which of them runs, and who asked.

Two Compose services are managed here, and they do not depend on each other:

* ``ros2-telemetry`` is HARVEST's ROS 2 node.  It sits beside Orion-LD on the
  project's own network, publishes the farm for every engine, and the broker
  receives it over DDS.  Read-only and optional: an operator switches it on and
  off in the dashboard, and that never touches the farm day;
* ``ros2-bridge-isaac`` is Isaac Sim's own channel on the host's network.  An
  Isaac Sim session cannot run without it, so it starts with the session and is
  nobody's to switch.  As in earlier releases it stays until another engine
  starts or HARVEST stops.  It publishes nothing the broker takes in.

``ros2-bridge`` belongs to the launcher's ``full`` mode, which has no host
controller, and is not managed here.

A request says on or off and nothing else: every command is fixed below.
Standard library only.
"""
from __future__ import annotations

import json
import os
import subprocess
import threading
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

TELEMETRY, ISAAC_BRIDGE = "ros2-telemetry", "ros2-bridge-isaac"
STATE_FILE = "ros.json"
#: The defaults of docker-compose.yml and docker/Dockerfile.ros2.
IMAGE, BASE_IMAGE = "harvest:ros2-vulcanexus", "eprosima/vulcanexus:jazzy-desktop"
#: The first start downloads the base image and builds on it.
IMAGE_TIMEOUT_S, COMMAND_TIMEOUT_S = 1800, 120


def _compose(profile: str, *words: str) -> List[str]:
    return ["docker", "compose", "--profile", profile, *words]


TELEMETRY_ON = _compose("ros2-telemetry", "up", "-d", "--no-deps", TELEMETRY)
TELEMETRY_OFF = _compose("ros2-telemetry", "stop", "-t", "3", TELEMETRY)
TELEMETRY_BUILD = _compose("ros2-telemetry", "build", TELEMETRY)
# Recreated: the bridge derives the scene once, from the farm profile of ITS
# session -- one left over from an earlier session would describe another farm.
ISAAC_ON = _compose("isaac", "up", "-d", "--force-recreate", "--no-deps", ISAAC_BRIDGE)
# A no-op when it is not running or was never created.
ISAAC_OFF = _compose("isaac", "stop", "-t", "2", ISAAC_BRIDGE)

#: reason -> (what happened, what to do).
REASONS: Dict[str, Tuple[str, str]] = {
    "not_supported": (
        "This controller does not manage the ROS 2 services.",
        "Start HARVEST with ./run_harvest_dashboard.sh."),
    "no_docker": (
        "Docker could not be run on this computer.",
        "Check that Docker is installed and that you may use it."),
    "image": (
        "The ROS 2 image could not be prepared.",
        f"It is built once from {BASE_IMAGE} (about 1.5 GB from Docker Hub). "
        "To see the reason, run: " + " ".join(TELEMETRY_BUILD)),
    "command_failed": (
        "HARVEST's ROS 2 service could not be started.",
        "To see the reason, run: " + " ".join(TELEMETRY_ON)),
    "stop_failed": (
        "ROS 2 was switched off, but its service could not be stopped. It may still publish, "
        "so the history goes on taking the farm's readings from it.",
        "Switch it off again, or run: " + " ".join(TELEMETRY_OFF)),
}

Runner = Callable[[Sequence[str], Dict[str, str], float], Tuple[Optional[int], str]]


def _run(argv: Sequence[str], env: Dict[str, str], timeout: float) -> Tuple[Optional[int], str]:
    """(exit code, last line of the output); no code when it could not run."""
    try:
        done = subprocess.run(list(argv), env=env, capture_output=True, text=True, timeout=timeout,
                              cwd=env.get("PWD") or None, stdin=subprocess.DEVNULL)
    except subprocess.TimeoutExpired:
        return 124, "timed out"
    except OSError as exc:
        return None, str(exc)
    lines = (done.stderr or done.stdout or "").strip().splitlines()
    return done.returncode, lines[-1] if lines else ""


def image_present(env: Dict[str, str], run: Runner = _run) -> bool:
    """Can the service start without a download?"""
    names = (env.get("HARVEST_ROS_IMAGE") or IMAGE, env.get("VULCANEXUS_IMAGE") or BASE_IMAGE)
    return any(run(["docker", "image", "inspect", name], env, COMMAND_TIMEOUT_S)[0] == 0
               for name in names)


class RosTelemetry:
    """Keeps HARVEST's ROS 2 node in line with the switch."""

    def __init__(self, repo: Path, run_dir: Path, env: Dict[str, str],
                 isaac_active: Callable[[], bool], run: Runner = _run,
                 log: Callable[[str], None] = lambda line: print(line, flush=True)) -> None:
        self.path = Path(run_dir) / STATE_FILE
        self.env = {**env, "PWD": str(repo)}
        self._isaac_active, self._run, self._log = isaac_active, run, log
        self._lock = threading.Lock()
        self._worker: Optional[threading.Thread] = None
        self._phase, self._since, self._reason = "off", time.time(), None
        #: When Docker last confirmed that the service is stopped, and nothing
        #: was started since.  "Off" from the start of this controller is an
        #: assumption until then: somebody may have started it in another way.
        self._stopped: Optional[float] = None
        self._again = False

    # -- the switch -------------------------------------------------------------
    @property
    def wanted(self) -> bool:
        try:
            return json.loads(self.path.read_text(encoding="utf-8")).get("wanted") is True
        except (OSError, ValueError, AttributeError):
            return False

    @property
    def asked_unix(self) -> Optional[float]:
        """When the switch was last set, if it ever was in this stack."""
        try:
            at = json.loads(self.path.read_text(encoding="utf-8")).get("at_unix")
        except (OSError, ValueError, AttributeError):
            return None
        return float(at) if isinstance(at, (int, float)) and not isinstance(at, bool) else None

    def _remember(self, wanted: bool) -> None:
        tmp = self.path.with_suffix(f".{os.getpid()}.tmp")
        tmp.write_text(json.dumps({"wanted": wanted, "at_unix": round(time.time(), 3)}),
                       encoding="utf-8")
        os.replace(tmp, self.path)

    def switch(self, enabled: bool) -> Dict[str, Any]:
        """Returns at once; ``status`` shows how it goes."""
        self._remember(enabled)
        self.converge()
        return {"ok": True, "accepted": True}

    # -- a farm day begins ------------------------------------------------------
    @staticmethod
    def plan(engine: str) -> List[List[str]]:
        """What a session of ``engine`` needs before it can run.  HARVEST's own
        node is not among it: its trouble must never stop a farm day."""
        return [ISAAC_ON] if engine == "isaac" else [ISAAC_OFF]

    # -- making it so -----------------------------------------------------------
    def converge(self) -> None:
        """Bring the service in line, on a thread of its own."""
        with self._lock:
            self._again = True
            if self._worker is not None and self._worker.is_alive():
                return                              # it looks again before it ends
            self._set("starting" if self.wanted else "stopping")
            self._worker = threading.Thread(target=self._work, name="harvest-ros", daemon=True)
            self._worker.start()

    def _set(self, phase: str, reason: Optional[str] = None) -> None:
        if (phase, reason) != (self._phase, self._reason):
            self._phase, self._reason, self._since = phase, reason, time.time()

    def _work(self) -> None:
        while True:
            with self._lock:
                if not self._again:
                    self._worker = None
                    return
                self._again = False
            wanted = self.wanted
            self._set("starting" if wanted else "stopping")
            if wanted:
                self._stopped = None                # whatever happens next, it may run
            reason = self._start() if wanted else self._stop()
            if not wanted and reason is None:
                self._stopped = time.time()
            self._set("failed" if reason else "on" if wanted else "off", reason)

    def _command(self, argv: Sequence[str], timeout: float) -> Tuple[Optional[int], str]:
        code, said = self._run(argv, self.env, timeout)
        if code != 0:
            self._log(f"[harvest-control] {' '.join(argv)}: "
                      f"{'could not run' if code is None else f'exit {code}'}: {said}")
        return code, said

    def _start(self) -> Optional[str]:
        image = self.env.get("HARVEST_ROS_IMAGE") or IMAGE
        code, _ = self._run(["docker", "image", "inspect", image], self.env, COMMAND_TIMEOUT_S)
        if code is None:
            return "no_docker"
        if code != 0:
            self._set("preparing_image")
            if self._command(TELEMETRY_BUILD, IMAGE_TIMEOUT_S)[0] != 0:
                return "image"
            self._set("starting")
        return None if self._command(TELEMETRY_ON, COMMAND_TIMEOUT_S)[0] == 0 else "command_failed"

    def _stop(self) -> Optional[str]:
        """None only when Docker says the service is stopped (stopping one that
        does not run, or was never created, succeeds).  Any other answer leaves
        it possibly running, and that must not pass for "off"."""
        code = self._command(TELEMETRY_OFF, COMMAND_TIMEOUT_S)[0]
        return "no_docker" if code is None else None if code == 0 else "stop_failed"

    # -- for the page -----------------------------------------------------------
    def status(self) -> Dict[str, Any]:
        """``required``: the running engine is itself connected through ROS 2."""
        message, action = REASONS.get(self._reason or "", (None, None))
        wanted, stopped = self.wanted, self._stopped
        return {"supported": True, "wanted": wanted, "required": self._isaac_active(),
                "service": TELEMETRY, "phase": self._phase,
                "since_unix": round(self._since, 3), "reason": self._reason,
                "asked_unix": self.asked_unix,
                # Confirmed, not assumed: switched off, and Docker stopped it then.
                "stopped_unix": round(stopped, 3) if stopped is not None and not wanted
                and self._phase == "off" else None,
                "message": message, "next_action": action}


UNSUPPORTED = {"supported": False, "wanted": False, "required": False, "service": None,
               "phase": "off", "since_unix": None, "asked_unix": None, "stopped_unix": None,
               "reason": "not_supported",
               "message": REASONS["not_supported"][0], "next_action": REASONS["not_supported"][1]}

__all__ = ["BASE_IMAGE", "IMAGE", "ISAAC_BRIDGE", "ISAAC_OFF", "ISAAC_ON", "REASONS",
           "RosTelemetry", "STATE_FILE",
           "TELEMETRY", "TELEMETRY_BUILD", "TELEMETRY_OFF", "TELEMETRY_ON", "UNSUPPORTED",
           "image_present"]
