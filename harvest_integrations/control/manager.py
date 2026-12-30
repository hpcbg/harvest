"""The single owner of the managed simulator process.  Standard library only."""
from __future__ import annotations

import fcntl
import json
import os
import signal
import subprocess
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from harvest_integrations.visualization import camera as rig
from harvest_integrations.visualization import frames

VERSION = "harvest-control/1"
RUN_DIR_ENV = "HARVEST_ISAAC_RUN_DIR"
CONTROL_DIR_ENV = "HARVEST_CONTROL_DIR"
CONTAINER_CONTROL_DIR = "/run/harvest-control"
SOCKET_NAME = "controller.sock"
TOKEN_NAME = "operator.token"

#: A producer whose heartbeat is older than this is not evidence of anything.
EVIDENCE_MAX_AGE_S = 5.0
CAMERA_STATE_MAX_AGE_S = 5.0
STOP_GRACE_S = 20.0

PROCESS_STATES = ("stopped", "starting", "running", "failed", "external", "unknown")
#: Startup stages, each reported only when the named evidence exists.
STAGES = {
    "checking":           "Checking this computer",                 # the launch thread is in preflight
    "launching":          "Starting Isaac Sim",                     # the process is being spawned
    "kit_loading":        "Isaac Sim is loading",                   # process alive, no producer heartbeat yet
    "preparing":          "Isaac Sim is ready - starting a new farm day",  # heartbeat seen, day reset running
    "waiting_for_scene":  "Isaac Sim is ready - building the farm scene",   # producer says waiting_for_scene
    "waiting_for_frames": "Scene built - waiting for the first camera frame",  # producer says waiting_for_first_frame
    "live":               "Camera frames are arriving",             # producer running with published frames
}

#: reason -> (what happened, what to do next, worth trying again unchanged?)
REASONS: Dict[str, Tuple[str, str, bool]] = {
    "isaac_not_installed": (
        "Isaac Sim was not found on this computer.",
        "Install NVIDIA Isaac Sim, or set ISAAC_SIM_ROOT in config.local.env, then try again.", True),
    "no_gpu": (
        "No NVIDIA GPU was found on this computer.",
        "The live simulation needs an NVIDIA GPU. Operations works without one.", False),
    "launcher_missing": (
        "The simulator launcher script is missing.",
        "Check that the HARVEST checkout is complete, then try again.", False),
    "port_in_use": (
        "A port the simulator needs is already in use.",
        "Stop the other program using it (often another simulator), then try again.", True),
    "bad_settings": (
        "The simulator settings are not valid.",
        "Correct the HARVEST_ISAAC_* settings named in Diagnostics, then try again.", False),
    "runtime_dir": (
        "The simulator could not create its working directory.",
        "Check free space and permissions in the temporary directory, then try again.", True),
    "prepare_failed": (
        "The farm's device simulator could not be reset for a new day.",
        "Check that Docker is running (Diagnostics lists the services), then try again.", True),
    "launch_error": (
        "The simulator could not be started.",
        "See Diagnostics for the simulator's state, then try again.", True),
    "exited_during_startup": (
        "Isaac Sim stopped while it was starting.",
        "Try again. If it repeats, the simulator log on the host says why.", True),
    "exited_unexpectedly": (
        "Isaac Sim stopped unexpectedly.",
        "Start the simulation again. A new farm day will begin.", True),
    "external_simulator": (
        "A simulator that HARVEST did not start is already running.",
        "HARVEST shows its camera but does not control it. Stop it to start a managed one.", False),
    "preview_disabled": (
        "The simulator is running with its browser camera switched off.",
        "Restart it without HARVEST_ISAAC_PREVIEW=0.", False),
    "camera_error": (
        "The simulator is running but its camera is failing.",
        "See Diagnostics. The farm itself keeps running.", False),
    "not_running": (
        "The simulator is not running.",
        "Start the simulation first.", False),
    "camera_not_ready": (
        "The simulator's camera is not ready yet.",
        "Wait for the live picture, then try again.", True),
    "busy": (
        "Another start or stop is in progress.",
        "Wait a moment.", True),
}
_EXIT_REASONS = {3: "isaac_not_installed", 6: "port_in_use", 7: "runtime_dir",
                 8: "bad_settings", 9: "bad_settings"}


def default_run_dir() -> Path:
    explicit = os.environ.get(RUN_DIR_ENV)
    if explicit:
        return Path(explicit)
    return Path(os.environ.get("TMPDIR") or "/tmp") / f"harvest-isaac-{os.getuid()}"


def default_control_dir() -> Path:
    explicit = os.environ.get(CONTROL_DIR_ENV)
    if explicit:
        return Path(explicit)
    return Path("/tmp") / f"harvest-control-{os.getuid()}"


def _write_json(path: Path, doc: Dict[str, Any], mode: int = 0o600) -> None:
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    fd = os.open(str(tmp), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, mode)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(doc, handle, separators=(",", ":"))
        os.replace(tmp, path)
    except OSError:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def _read_json(path: Path, limit: int = 65536) -> Optional[Dict[str, Any]]:
    try:
        if path.stat().st_size > limit:
            return None
        doc = json.loads(path.read_bytes().decode("utf-8"))
    except (OSError, ValueError, UnicodeDecodeError):
        return None
    return doc if isinstance(doc, dict) else None


def process_start_ticks(pid: int) -> Optional[int]:
    """The kernel's start time of ``pid`` -- with the pid, an identity that a
    recycled pid cannot counterfeit.  None when there is no such process."""
    try:
        stat = Path(f"/proc/{pid}/stat").read_text()
        return int(stat.rsplit(")", 1)[1].split()[19])
    except (OSError, ValueError, IndexError):
        return None


def _gpu_present() -> bool:
    try:
        out = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True,
                             timeout=10)
    except (OSError, subprocess.SubprocessError):
        return False
    return out.returncode == 0 and "GPU" in out.stdout


class SimulatorManager:
    """Starts, stops and describes the one simulator HARVEST manages.

    ``launch_argv`` and ``prepare_argv`` are fixed when the manager is built
    (by the launcher, on the host).  Nothing a request carries can alter them.
    """

    def __init__(self, repo: Path, *, run_dir: Optional[Path] = None,
                 preview_dir: Optional[Path] = None,
                 launch_argv: Optional[Sequence[str]] = None,
                 prepare_argv: Optional[Sequence[str]] = None,
                 launch_env: Optional[Dict[str, str]] = None,
                 gpu_check: Optional[Callable[[], bool]] = None,
                 cleanup_argv: Optional[Sequence[str]] = None,
                 log: Optional[Callable[[str], None]] = None) -> None:
        self.repo = Path(repo)
        self.run_dir = Path(run_dir) if run_dir else default_run_dir()
        self.preview_dir = Path(preview_dir or frames.default_runtime_dir())
        self.launch_argv = list(launch_argv) if launch_argv else [
            str(self.repo / "scripts" / "run_isaac_sim.sh")]
        self.prepare_argv = list(prepare_argv) if prepare_argv else []
        self.cleanup_argv = list(cleanup_argv) if cleanup_argv is not None else (
            [str(self.repo / "scripts" / "clean_dds_shm.sh")]
            if (self.repo / "scripts" / "clean_dds_shm.sh").exists() else [])
        self.launch_env = dict(launch_env) if launch_env is not None else dict(os.environ)
        self._gpu_check = gpu_check or _gpu_present
        self._log = log or (lambda line: print(line, flush=True))
        self._mutex = threading.Lock()
        self._launch_thread: Optional[threading.Thread] = None
        self._stage: Optional[str] = None            # checking | preparing | launching
        self._stage_since = 0.0
        self._child: Optional[subprocess.Popen] = None
        self._camera_lock = threading.Lock()
        self._camera_command: Optional[Dict[str, Any]] = None   # the queue of one
        self._camera_session = ""
        self._camera_epoch = ""
        self.run_dir.mkdir(parents=True, exist_ok=True)
        try:
            os.chmod(self.run_dir, 0o700)
        except OSError:
            pass

    # ------------------------------------------------------------- files --
    @property
    def record_path(self) -> Path:
        return self.run_dir / "isaac.json"

    @property
    def pid_path(self) -> Path:                       # plain pid, for humans and old scripts
        return self.run_dir / "isaac.pid"

    @property
    def log_path(self) -> Path:
        return self.run_dir / "isaac.log"

    @property
    def outcome_path(self) -> Path:
        return self.run_dir / "last_outcome.json"

    @property
    def camera_command_path(self) -> Path:
        return self.run_dir / "camera_cmd.json"

    @property
    def camera_state_path(self) -> Path:
        return self.run_dir / "camera_state.json"

    def _lock(self, blocking: bool):
        """The interprocess lock.  Returns an open file, or None if it is held."""
        handle = open(self.run_dir / "launch.lock", "a+")
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | (0 if blocking else fcntl.LOCK_NB))
        except OSError:
            handle.close()
            return None
        return handle

    # ----------------------------------------------------------- identity --
    def record(self) -> Optional[Dict[str, Any]]:
        """The managed simulator's record IF that exact process is still alive."""
        doc = _read_json(self.record_path)
        if not doc:
            return None
        try:
            pid, ticks = int(doc["pid"]), int(doc["start_ticks"])
        except (KeyError, TypeError, ValueError):
            return None
        if pid <= 1 or process_start_ticks(pid) != ticks:
            return None                               # gone, or the pid was reused
        return doc

    def _in_managed_group(self, pid: Any, record: Optional[Dict[str, Any]]) -> bool:
        if record is None:
            return False
        try:
            return os.getpgid(int(pid)) == int(record["pgid"])
        except (OSError, TypeError, ValueError, KeyError):
            return False

    def _producer(self) -> Optional[Dict[str, Any]]:
        """The preview producer's status, if its heartbeat is fresh."""
        doc = frames.read_status(self.preview_dir / frames.STATUS_FILE)
        if not doc:
            return None
        try:
            age = time.time() - float(doc.get("heartbeat_unix"))
        except (TypeError, ValueError):
            return None
        return doc if -2.0 <= age <= EVIDENCE_MAX_AGE_S else None

    # --------------------------------------------------------------- start --
    def start(self, *, restart: bool = False, wait: bool = False) -> Dict[str, Any]:
        """Launch the managed simulator unless one is already there.

        Returns at once (the launch runs on a thread) unless ``wait``.  The
        result says whether THIS call started a launch; a duplicate is not an
        error, it simply reports the state everyone is converging on.
        """
        with self._mutex:
            if self._launch_thread is not None and self._launch_thread.is_alive():
                return self._reply(False, duplicate=True)
            lock = self._lock(blocking=False)
            if lock is None:                           # another PROCESS is launching
                return self._reply(False, duplicate=True, reason="busy")
            handed_over = False
            try:
                record = self.record()
                if record is not None and not restart:
                    return self._reply(False, duplicate=True)
                producer = self._producer()
                if (producer and producer.get("state") != "stopped"
                        and not self._in_managed_group(producer.get("pid"), record)
                        and process_start_ticks(int(producer.get("pid") or 0)) is not None):
                    return self._reply(False, reason="external_simulator")
                handed_over = True          # the launch thread releases the lock
            finally:
                if not handed_over:
                    lock.close()
            launch_id = uuid.uuid4().hex[:16]
            self._set_stage("checking")
            thread = threading.Thread(target=self._launch, name="harvest-launch",
                                      args=(lock, launch_id, restart), daemon=True)
            self._launch_thread = thread
            thread.start()
        if wait:
            thread.join()
            return self._reply(self.record() is not None)
        return self._reply(True)

    def _reply(self, accepted: bool, *, duplicate: bool = False,
               reason: Optional[str] = None) -> Dict[str, Any]:
        out = {"ok": True, "accepted": accepted, "duplicate": duplicate,
               "status": self.status()}
        if reason:
            out["reason"] = reason
            out["message"], out["next_action"], out["retryable"] = REASONS[reason]
        return out

    def _set_stage(self, stage: Optional[str]) -> None:
        self._stage, self._stage_since = stage, time.time()

    def _fail(self, launch_id: str, reason: str, exit_code: Optional[int] = None) -> None:
        self._log(f"[harvest-control] launch {launch_id} failed: {reason}"
                  + (f" (exit code {exit_code})" if exit_code is not None else ""))
        _write_json(self.outcome_path, {"launch_id": launch_id, "result": "failed",
                                        "reason": reason, "exit_code": exit_code,
                                        "at_unix": round(time.time(), 3)})

    def _launch(self, lock, launch_id: str, restart: bool) -> None:
        try:
            if restart:
                self._stop_locked()
            try:
                self.outcome_path.unlink()
            except OSError:
                pass
            # 1. This computer: can it run the simulator at all?
            if not (os.path.isfile(self.launch_argv[0]) and os.access(self.launch_argv[0], os.X_OK)):
                return self._fail(launch_id, "launcher_missing")
            if not self._gpu_check():
                return self._fail(launch_id, "no_gpu")
            # 2. The simulator, in its own session so the whole tree can be
            #    stopped as one group and never shares ours.
            self._set_stage("launching")
            self._clear_runtime_files()
            env = dict(self.launch_env)
            env["HARVEST_ISAAC_CAMERA_DIR"] = str(self.run_dir)
            env[frames.DIR_ENV] = str(self.preview_dir)
            try:
                log = open(self.log_path, "wb")
                child = subprocess.Popen(self.launch_argv, cwd=str(self.repo), env=env,
                                         stdin=subprocess.DEVNULL, stdout=log,
                                         stderr=subprocess.STDOUT, start_new_session=True)
                log.close()
            except OSError:
                return self._fail(launch_id, "launch_error")
            ticks = process_start_ticks(child.pid)
            record = {"schema": VERSION, "pid": child.pid, "pgid": child.pid,
                      "start_ticks": ticks, "launch_id": launch_id,
                      "started_unix": round(time.time(), 3)}
            _write_json(self.record_path, record)
            self.pid_path.write_text(f"{child.pid}\n")
            self._child = child
            if not self.prepare_argv:
                _write_json(self.prepared_path, {"launch_id": launch_id,
                                                 "at_unix": round(time.time(), 3)})
            self._log(f"[harvest-control] launch {launch_id}: simulator pid {child.pid}")
            threading.Thread(target=self._watch, args=(child, launch_id),
                             name="harvest-watch", daemon=True).start()
            threading.Thread(target=self._prepare_when_loaded, args=(child, launch_id),
                             name="harvest-prepare", daemon=True).start()
        except Exception as exc:                               # noqa: BLE001
            self._log(f"[harvest-control] launch error: {type(exc).__name__}: {exc}")
            self._fail(launch_id, "launch_error")
        finally:
            self._set_stage(None)
            lock.close()

    @property
    def prepared_path(self) -> Path:
        return self.run_dir / "prepared.json"

    def _prepared(self, launch_id: Optional[str]) -> bool:
        return (_read_json(self.prepared_path) or {}).get("launch_id") == launch_id

    def _prepare_when_loaded(self, child: subprocess.Popen, launch_id: str) -> None:
        """Begin the new farm day once Isaac has actually loaded.

        The device simulator holds the farm clock, which runs fast.  Restarting
        it BEFORE Kit loads would spend farm hours on shader compilation, so it
        waits for the first evidence that Kit is up: the producer's heartbeat.
        Until this finishes the stage is "preparing" and nothing is "live".
        """
        while child.poll() is None:
            producer = self._producer()
            if producer and self._in_managed_group(producer.get("pid"), self.record()):
                break
            time.sleep(0.5)
        else:
            return
        if not self.prepare_argv:
            return
        if True:
            try:
                done = subprocess.run(self.prepare_argv, cwd=str(self.repo),
                                      env=self.launch_env, capture_output=True,
                                      text=True, timeout=180)
                failed = done.returncode != 0
            except (OSError, subprocess.SubprocessError):
                failed = True
            if failed:
                # A simulator acting on a farm day that was never reset would
                # misreport the mission: stop it and say why.
                self._log(f"[harvest-control] launch {launch_id}: farm-day reset failed")
                lock = self._lock(blocking=True)
                try:
                    if (self.record() or {}).get("launch_id") == launch_id:
                        self._stop_locked()
                finally:
                    lock.close()
                self._fail(launch_id, "prepare_failed")
                return
        try:
            _write_json(self.prepared_path, {"launch_id": launch_id,
                                             "at_unix": round(time.time(), 3)})
        except OSError:
            pass

    def _watch(self, child: subprocess.Popen, launch_id: str) -> None:
        """Record how the simulator this controller spawned ended."""
        code = child.wait()
        existing = _read_json(self.outcome_path) or {}
        if existing.get("launch_id") == launch_id and existing.get("result") in (
                "stopped", "failed"):
            return                              # stopped on purpose / already explained
        seen_live = bool((_read_json(self.run_dir / "seen_live.json") or {})
                         .get("launch_id") == launch_id)
        reason = _EXIT_REASONS.get(code) or (
            "exited_unexpectedly" if seen_live else "exited_during_startup")
        self._fail(launch_id, reason, code)
        self._after_exit()

    # ---------------------------------------------------------------- stop --
    def stop(self) -> Dict[str, Any]:
        """Stop the managed simulator.  Never touches a process it cannot
        prove it started."""
        lock = self._lock(blocking=True)
        try:
            stopped = self._stop_locked()
        finally:
            lock.close()
        return {"ok": True, "stopped": stopped, "status": self.status()}

    def _stop_locked(self) -> bool:
        record = self.record()
        if record is None:
            for path in (self.record_path, self.pid_path):
                try:
                    path.unlink()
                except OSError:
                    pass
            return False
        pid, pgid = int(record["pid"]), int(record["pgid"])
        _write_json(self.outcome_path, {"launch_id": record.get("launch_id"),
                                        "result": "stopped", "reason": None,
                                        "at_unix": round(time.time(), 3)})
        self._log(f"[harvest-control] stopping simulator (process group {pgid})")
        self._signal_group(pgid, pid, signal.SIGTERM)
        deadline = time.time() + STOP_GRACE_S
        while time.time() < deadline and process_start_ticks(pid) == record["start_ticks"]:
            time.sleep(0.2)
        if process_start_ticks(pid) == record["start_ticks"]:
            self._log("[harvest-control] simulator ignored TERM - sending KILL")
            self._signal_group(pgid, pid, signal.SIGKILL)
            time.sleep(0.5)
        self._after_exit()
        return True

    @staticmethod
    def _signal_group(pgid: int, pid: int, sig: int) -> None:
        try:
            os.killpg(pgid, sig)
        except OSError:
            try:
                os.kill(pid, sig)
            except OSError:
                pass

    def _clear_runtime_files(self) -> None:
        for path in (self.preview_dir / frames.FRAME_FILE,
                     self.preview_dir / frames.STATUS_FILE,
                     self.camera_command_path, self.camera_state_path,
                     self.prepared_path, self.run_dir / "seen_live.json"):
            try:
                path.unlink()
            except OSError:
                pass
        with self._camera_lock:
            self._camera_command, self._camera_session = None, ""

    def _after_exit(self) -> None:
        for path in (self.record_path, self.pid_path):
            try:
                path.unlink()
            except OSError:
                pass
        self._clear_runtime_files()
        if self.cleanup_argv:
            try:                                   # orphaned Fast DDS segments
                subprocess.run(self.cleanup_argv, cwd=str(self.repo), timeout=30,
                               capture_output=True)
            except (OSError, subprocess.SubprocessError):
                pass

    # -------------------------------------------------------------- status --
    def status(self) -> Dict[str, Any]:
        """What is known, and how.  Cheap: a few small file reads."""
        record = self.record()
        producer = self._producer()
        outcome = _read_json(self.outcome_path) or {}
        launching = self._launch_thread is not None and self._launch_thread.is_alive()
        out: Dict[str, Any] = {
            "schema": VERSION, "process": "stopped", "managed": False,
            "stage": None, "stage_label": None, "stage_since_unix": None,
            "launch_id": None, "started_unix": None, "session_id": None,
            "reason": None, "message": None, "next_action": None, "retryable": None,
            "camera": None,
            # True once this launch's farm day has been reset (or there was
            # nothing to reset): the mission may run.  The task layer waits on it.
            "day_ready": False,
            "can_reset_day": bool(self.prepare_argv),
        }
        producer_pid_alive = bool(producer) and process_start_ticks(
            int(producer.get("pid") or 0)) is not None

        if record is not None:
            out.update(managed=True, launch_id=record.get("launch_id"),
                       started_unix=record.get("started_unix"))
            mine = producer if (producer and self._in_managed_group(
                producer.get("pid"), record)) else None
            state = mine.get("state") if mine else None
            if mine is None:
                stage = "kit_loading"
            elif not self._prepared(record.get("launch_id")) and state in (
                    "starting", "running"):
                stage = "preparing"
            elif state == "running" and int(mine.get("frames_published") or 0) > 0:
                stage = "live"
            elif state in ("starting", "running"):
                stage = ("waiting_for_frames"
                         if mine.get("reason") in ("waiting_for_first_frame", None)
                         else "waiting_for_scene")
            else:
                stage = None
            if stage == "live":
                out["process"] = "running"
                marker = self.run_dir / "seen_live.json"
                if not marker.exists():
                    try:
                        _write_json(marker, {"launch_id": record.get("launch_id")})
                    except OSError:
                        pass
            elif stage is None:
                out["process"] = "running"
                out["reason"] = ("preview_disabled" if state == "disabled"
                                 else "camera_error")
            else:
                out["process"] = "starting"
            out["stage"] = stage
            out["day_ready"] = self._prepared(record.get("launch_id"))
            if mine:
                out["session_id"] = mine.get("session_id")
            out["stage_since_unix"] = record.get("started_unix")
        elif launching or self._stage:
            out.update(process="starting", managed=True, stage=self._stage or "checking",
                       stage_since_unix=round(self._stage_since, 3))
        elif producer and producer.get("state") != "stopped" and producer_pid_alive:
            out.update(process="external", reason="external_simulator",
                       session_id=producer.get("session_id"), day_ready=True)
        elif outcome.get("result") == "failed":
            out.update(process="failed", reason=outcome.get("reason") or "launch_error",
                       launch_id=outcome.get("launch_id"))
        if out["stage"]:
            out["stage_label"] = STAGES.get(out["stage"])
        if out["reason"] in REASONS:
            out["message"], out["next_action"], out["retryable"] = REASONS[out["reason"]]
        out["camera"] = self._camera_view(out["session_id"]) if out["process"] in (
            "running", "starting") and record is not None else None
        return out

    # -------------------------------------------------------------- camera --
    def _camera_state(self) -> Optional[Dict[str, Any]]:
        doc = _read_json(self.camera_state_path)
        if not doc:
            return None
        try:
            if time.time() - float(doc.get("updated_unix")) > CAMERA_STATE_MAX_AGE_S:
                return None
        except (TypeError, ValueError):
            return None
        return doc

    def _camera_view(self, session_id: Optional[str]) -> Optional[Dict[str, Any]]:
        state = self._camera_state()
        if not state or not session_id or state.get("session_id") != session_id:
            return None
        applied = int(state.get("applied_id") or 0)
        waiting = _read_json(self.camera_command_path) or {}
        newest = (int((waiting.get("command") or {}).get("id") or 0)
                  if waiting.get("session_id") == session_id else 0)
        pending = [{"id": newest}] if newest > applied else []
        return {
            "session_id": session_id,
            "applied": state.get("applied"),
            "applied_id": applied,
            "pending_id": pending[-1]["id"] if pending else None,
            "notice": state.get("notice") if state.get("notice") in rig.REASONS else None,
            "capabilities": state.get("capabilities"),
            "shared": True,
        }

    def camera(self, payload: Any) -> Dict[str, Any]:
        """Queue one camera operation for the simulation thread to apply."""
        try:
            operation = rig.validate_operation(payload)
        except rig.CameraError as exc:
            return {"ok": False, "accepted": False, "reason": exc.reason,
                    "message": str(exc)}
        record = self.record()
        if record is None:
            return self._camera_refusal("not_running")
        state = self._camera_state()
        if not state:
            return self._camera_refusal("camera_not_ready")
        if state.get("session_id") != operation["session_id"]:
            return {"ok": False, "accepted": False, "reason": "stale_session",
                    "message": rig.REASONS["stale_session"],
                    "session_id": state.get("session_id")}
        capabilities = state.get("capabilities") or {}
        if "preset" in operation:
            if operation["preset"] not in (capabilities.get("presets") or []):
                return {"ok": False, "accepted": False, "reason": "bad_target",
                        "message": rig.REASONS["bad_target"]}
            known = {"follow_tractor": capabilities.get("tractors") or [],
                     "task_zone": capabilities.get("tasks") or []}.get(operation["preset"])
            if known is not None and operation["target_id"] not in known:
                return {"ok": False, "accepted": False, "reason": "bad_target",
                        "message": rig.REASONS["bad_target"]}
        with self._camera_lock:
            session = operation.pop("session_id")
            applied = int(state.get("applied_id") or 0)
            if session != self._camera_session or self._camera_command is None:
                # A new simulator session, or this controller has just started:
                # carry on from a command already waiting for THIS session,
                # otherwise begin a new sequence above everything applied.
                waiting = _read_json(self.camera_command_path) or {}
                self._camera_session = session
                self._camera_command = (waiting.get("command")
                                        if waiting.get("session_id") == session else None)
                self._camera_epoch = ((self._camera_command or {}).get("epoch")
                                      or uuid.uuid4().hex[:12])
            command_id = max(applied, int((self._camera_command or {}).get("id") or 0)) + 1
            self._camera_command = rig.merge_command(
                self._camera_command, operation, command_id, self._camera_epoch)
            _write_json(self.camera_command_path,
                        {"session_id": session, "command": self._camera_command})
        return {"ok": True, "accepted": True, "command_id": command_id,
                "session_id": session}

    @staticmethod
    def _camera_refusal(reason: str) -> Dict[str, Any]:
        message, action, retryable = REASONS[reason]
        return {"ok": False, "accepted": False, "reason": reason, "message": message,
                "next_action": action, "retryable": retryable}


__all__ = ["SimulatorManager", "REASONS", "STAGES", "VERSION", "default_run_dir",
           "default_control_dir", "process_start_ticks", "SOCKET_NAME", "TOKEN_NAME",
           "CONTAINER_CONTROL_DIR", "CONTROL_DIR_ENV", "RUN_DIR_ENV"]
