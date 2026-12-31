"""One-time automatic setup of the MuJoCo CPU engine.  Standard library only.

``./run_harvest_dashboard.sh`` runs ``python3 -m harvest_integrations.control
mujoco-setup`` detached, as the launching user.  That is the ONLY trigger: the
controller and the dashboard read the state written here and never start it.

1. ``checking``    the normal discovery (control/mujoco_env.py).  Whatever
   works is used as it is, without pip or network.  ``HARVEST_MUJOCO_PYTHON``
   is used or it is an error; nothing is installed in its place.
2. ``installing``  otherwise ``scripts/setup_mujoco.sh``, once: it owns the
   project-local environment, the per-checkout lock and the network bounds.
3. ``validating``  its check and the offline worker self-test.
4. ``ready`` or ``failed`` with a reason code of ``mujoco_env.REASONS``.

A failure is final for this launch -- there is no retry loop; the next launch
tries again.  ``HARVEST_MUJOCO_AUTOSETUP=0`` (state ``off``) installs nothing.

The state is one small JSON file in the private run directory.  It names the
process that writes it, so a setup that was killed reads as interrupted.
"""
from __future__ import annotations

import fcntl
import hashlib
import json
import os
import signal
import subprocess
import time
from pathlib import Path
from typing import Any, Callable, Dict, Optional

from . import mujoco_env

OPT_OUT_ENV = "HARVEST_MUJOCO_AUTOSETUP"
STATE_NAME = "mujoco_setup.json"
LOCK_NAME = "mujoco_setup.lock"
ACTIVE = ("checking", "installing", "validating")
STATES = ACTIVE + ("ready", "failed", "off")

#: Exit code of scripts/setup_mujoco.sh -> reason code.
EXIT_REASONS = {10: "mujoco_setup_unsupported", 11: "mujoco_setup_no_venv",
                12: "mujoco_setup_unowned", 13: "mujoco_setup_permission",
                14: "mujoco_setup_download", 15: "mujoco_setup_no_package",
                16: "mujoco_setup_disk", 17: "mujoco_worker_failed",
                18: "mujoco_setup_timeout", 19: "mujoco_setup_timeout"}


def _start_ticks(pid: int) -> Optional[int]:
    """With the pid, an identity a recycled pid cannot counterfeit."""
    try:
        return int(Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[19])
    except (OSError, ValueError, IndexError):
        return None


def _checkout(repo: Path) -> str:
    return hashlib.sha256(str(Path(repo).resolve()).encode()).hexdigest()[:16]


def _alive(doc: Dict[str, Any]) -> bool:
    pid, ticks = doc.get("pid"), doc.get("pid_start")
    return isinstance(pid, int) and ticks is not None and _start_ticks(pid) == ticks


def enabled(env: Dict[str, str]) -> bool:
    return env.get(OPT_OUT_ENV, "1").strip().lower() not in ("0", "false", "no", "off")


def read_state(run_dir: Path, repo: Path) -> Optional[Dict[str, Any]]:
    """The last known setup state of THIS checkout, or None."""
    try:
        doc = json.loads((Path(run_dir) / STATE_NAME).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(doc, dict) or doc.get("state") not in STATES \
            or doc.get("checkout") != _checkout(repo):
        return None
    if doc["state"] in ACTIVE and not _alive(doc):
        doc.update(state="failed", reason="mujoco_setup_interrupted")
    return doc


def summary(run_dir: Path, repo: Path, wait_s: float = 0.0) -> str:
    """A few words for the launcher's summary box (after at most ``wait_s``,
    so that the check of a healthy environment has finished)."""
    deadline = time.monotonic() + wait_s
    while True:
        doc = read_state(run_dir, repo) or {"state": "checking"}
        if doc["state"] != "checking" or time.monotonic() >= deadline:
            break
        time.sleep(0.1)
    if doc["state"] == "failed":
        return "not available - Live Farm says why"
    return {"ready": "ready", "off": "automatic setup is off"}.get(
        doc["state"], "being prepared in the background")


def cancel(run_dir: Path, repo: Path) -> bool:
    """End a running setup (``stop``).  Only the recorded process group, and
    only while it provably is that process."""
    doc = read_state(run_dir, repo)
    if not doc or doc["state"] not in ACTIVE:
        return False
    pid = doc["pid"]
    try:
        if os.getpgid(pid) != pid:                 # not detached: not ours to group-kill
            return False
        os.killpg(pid, signal.SIGTERM)
        deadline = time.monotonic() + 5.0
        while _alive(doc) and time.monotonic() < deadline:
            time.sleep(0.05)
        if _alive(doc):
            os.killpg(pid, signal.SIGKILL)
    except OSError:
        pass
    return True


class _Interrupted(Exception):
    pass


def run(repo: Path, run_dir: Path, env: Optional[Dict[str, str]] = None, *,
        environment: Optional[mujoco_env.MujocoEnvironment] = None,
        log: Callable[[str], None] = lambda line: print(line, flush=True)) -> int:
    """Check, and set up if needed.  0 = MuJoCo is usable (or setup is off, or
    another launch is already at it), 1 = it is not."""
    repo, run_dir = Path(repo), Path(run_dir)
    env = dict(os.environ if env is None else env)
    run_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
    lock = open(run_dir / LOCK_NAME, "a+")            # closed on exec: not inherited
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        lock.close()
        log("[mujoco-setup] already being prepared by another launch; nothing to do")
        return 0

    began = time.time()
    doc: Dict[str, Any] = {"schema": 1, "checkout": _checkout(repo), "pid": os.getpid(),
                           "pid_start": _start_ticks(os.getpid()), "started_unix": round(began, 3),
                           "installed": False}

    def publish(state: str, reason: Optional[str] = None, **extra: Any) -> None:
        doc.update(state=state, reason=reason, updated_unix=round(time.time(), 3), **extra)
        tmp = run_dir / f".{STATE_NAME}.{os.getpid()}.tmp"
        fd = os.open(str(tmp), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(doc, handle)
        os.replace(tmp, run_dir / STATE_NAME)
        log(f"[mujoco-setup] {time.strftime('%F %T')} {state}"
            + (f": {reason} -- {mujoco_env.REASONS[reason][0]}" if reason else "")
            + f" ({time.time() - began:.1f} s)")

    def finish(found: Dict[str, Any], failure: Optional[str] = None) -> int:
        if found["available"]:
            publish("ready", version=found["version"])
            return 0
        publish("failed", failure or found["reason"])
        return 1

    def interrupted(_signum: int, _frame: Any) -> None:
        raise _Interrupted()

    previous = signal.signal(signal.SIGTERM, interrupted)
    try:
        if not enabled(env):
            publish("off")
            return 0
        publish("checking")
        environment = environment or mujoco_env.MujocoEnvironment(repo, env)
        found = environment.discover(refresh=True)
        if found["available"]:
            return finish(found)
        if environment.explicit or found["reason"] == "mujoco_probe_timeout":
            # An explicit choice is used or it is an error, never replaced; and
            # a check that ran out of time is no evidence that anything is missing.
            return finish(found)
        doc["installed"] = True
        publish("installing")
        child = subprocess.Popen(
            [str(repo / mujoco_env.SETUP_COMMAND)], stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace",
            cwd=str(repo), env={**env, "HARVEST_MUJOCO_SETUP_STAGES": "1"})
        assert child.stdout is not None
        for line in child.stdout:
            line = line.rstrip("\n")
            if line.startswith("@stage "):
                if line[7:] in ACTIVE and line[7:] != doc["state"]:
                    publish(line[7:])
            else:
                log(line)
        child.stdout.close()
        code = child.wait()
        found = environment.discover(refresh=True)
        if code == 0 or found["available"]:
            return finish(found)
        reason = EXIT_REASONS.get(code, "mujoco_setup_failed")
        if code == 17:                                 # say what the check found, if it did
            broken = mujoco_env.probe(str(repo / mujoco_env.DEDICATED_DIR / "bin" / "python"),
                                      repo, env=env)
            reason = broken["reason"] or reason
        publish("failed", reason)
        return 1
    except _Interrupted:
        publish("failed", "mujoco_setup_interrupted")
        return 1
    except Exception as exc:                           # noqa: BLE001
        log(f"[mujoco-setup] {type(exc).__name__}: {exc}")
        permission = isinstance(exc, PermissionError)
        publish("failed", "mujoco_setup_permission" if permission else "mujoco_setup_failed")
        return 1
    finally:
        signal.signal(signal.SIGTERM, previous)
        lock.close()


__all__ = ["ACTIVE", "EXIT_REASONS", "OPT_OUT_ENV", "STATES", "cancel", "enabled",
           "read_state", "run", "summary"]
