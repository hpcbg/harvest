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

from . import engines as engine_registry
from . import ros as ros_services
from .engines import AUTO, ENGINE_IDS, LABELS, EngineRegistry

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
    # ---- engines that run in the ROS-free runner (their heartbeat file) -----
    "engine_loading":     "The engine is loading",                  # process alive, no heartbeat yet
    "building_model":     "Building the farm model",                # runner says building_model
    "waiting_for_fleet":  "Waiting for the farm's devices",         # runner says waiting_for_fleet
}
#: The order stages are shown in, per kind of engine.
STAGE_ORDER = {
    "isaac": ("checking", "launching", "kit_loading", "preparing",
              "waiting_for_scene", "waiting_for_frames", "live"),
    "local": ("checking", "launching", "engine_loading", "preparing",
              "building_model", "waiting_for_fleet", "live"),
}
ENGINE_HEARTBEAT = "engine.json"


def engine_kind(engine: Optional[str]) -> str:
    return "isaac" if engine in (None, "isaac") else "local"


def stage_label(stage: str, engine: Optional[str]) -> str:
    name = LABELS.get(engine or "isaac", "the simulator")
    if stage == "launching":
        return f"Starting {name}"
    if stage == "preparing":
        return f"{name} is ready - starting a new farm day"
    if stage == "live" and engine_kind(engine) == "local":
        return "The simulation is running"
    if stage == "engine_loading":
        return f"{name} is loading"
    return STAGES[stage]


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
    "engine_unavailable": (
        "The selected simulation engine cannot run on this computer.",
        "Choose another engine, or Automatic.", False),
    "no_engine": (
        "No simulation engine can run on this computer.",
        "Check the HARVEST installation; the Lightweight CPU engine is bundled.", False),
    # MuJoCo: each cause by name (control/mujoco_env.py), never one catch-all.
    # Retrying the same engine helps only after the repair, so the page offers
    # Recheck availability and the Lightweight CPU engine instead.
    **{code: (text, repair, False)
       for code, (text, repair) in engine_registry.mujoco_env.REASONS.items()},
    "engine_not_installed": (
        "The selected engine's software is not installed.",
        "Install it, or start with another engine.", False),
    "engine_error": (
        "The simulation engine reported an error and stopped.",
        "Try again, or start with another engine.", True),
    "dashboard_unreachable": (
        "The simulation engine could not reach the HARVEST dashboard.",
        "Check that the dashboard is running on this computer, then try again.", True),
    "invalid_farm": (
        "This farm profile cannot run on the selected engine.",
        "Choose another engine or farm profile.", False),
    "bad_choice": (
        "The engine or farm profile is not one HARVEST knows.",
        "Choose from the lists on the Live Farm tab.", False),
    "stale_session": (
        "That simulation session is no longer the current one.",
        "Reload the page to see the current state.", False),
    "not_managed": (
        "This simulator was not started by HARVEST.",
        "Stop it where it was started.", False),
}
_EXIT_REASONS = {3: "isaac_not_installed", 6: "port_in_use", 7: "runtime_dir",
                 8: "bad_settings", 9: "bad_settings"}
_LOCAL_EXIT_REASONS = {3: "engine_not_installed", 4: "dashboard_unreachable",
                       5: "engine_error", 9: "bad_settings", 10: "invalid_farm"}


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
                 log: Optional[Callable[[str], None]] = None,
                 engines: Optional[EngineRegistry] = None,
                 default_engine: Optional[str] = None,
                 default_profile: str = "",
                 known_profiles: Optional[Sequence[str]] = None,
                 prepare_plan: Optional[Callable[[str, str], List[List[str]]]] = None) -> None:
        self.repo = Path(repo)
        self.run_dir = Path(run_dir) if run_dir else default_run_dir()
        self.preview_dir = Path(preview_dir or frames.default_runtime_dir())
        self.launch_argv = list(launch_argv) if launch_argv else [
            str(self.repo / "scripts" / "run_isaac_sim.sh")]
        self.prepare_argv = list(prepare_argv) if prepare_argv else []
        #: ``prepare_plan(engine, profile)`` -> the fixed commands that begin a
        #: farm day for that choice (reset the device simulator with the
        #: profile, bring up the bridges an engine needs).  Server-defined.
        self._prepare_plan = prepare_plan
        self.engines = engines or EngineRegistry(
            self.repo, env=launch_env, gpu_check=gpu_check, isaac_argv=self.launch_argv)
        # A manager built around one explicit command line (the legacy launcher
        # path, and tests) starts exactly that unless a request names an engine.
        self.default_engine = default_engine or ("isaac" if launch_argv else AUTO)
        self.default_profile = default_profile
        self.known_profiles = tuple(known_profiles) if known_profiles is not None else None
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
        self._launching: Optional[Dict[str, Any]] = None
        self._camera_lock = threading.Lock()
        self._camera_command: Optional[Dict[str, Any]] = None   # the queue of one
        self._camera_session = ""
        self._camera_epoch = ""
        #: The optional ROS 2 telemetry, where the launcher's services exist.
        self.ros: Optional[ros_services.RosTelemetry] = None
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
    def heartbeat_path(self) -> Path:
        return self.run_dir / ENGINE_HEARTBEAT

    @property
    def selection_path(self) -> Path:
        return self.run_dir / "selection.json"

    def selection(self) -> Dict[str, Any]:
        """The engine and profile last asked for (survives a controller restart)."""
        doc = _read_json(self.selection_path) or {}
        engine = doc.get("engine") if doc.get("engine") in ENGINE_IDS + (AUTO,) else None
        profile = doc.get("profile") if self._profile_ok(doc.get("profile")) else None
        return {"engine": engine or self.default_engine,
                "profile": profile if profile is not None else self.default_profile}

    def _profile_ok(self, profile: Any) -> bool:
        if not isinstance(profile, str):
            return False
        if self.known_profiles is None:
            # No list was given (a manager built without farm profiles): the
            # launch's own farm, or an ID of the packaged profile registry --
            # still a fixed, server-defined set, never free text.
            if profile == "" or profile == self.default_profile:
                return True
            try:
                from harvest_integrations.farm import profiles as farm_profiles  # noqa: PLC0415
            except ImportError:
                return False
            return isinstance(profile, str) and profile in farm_profiles.REGISTRY
        return profile in self.known_profiles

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

    def _engine_heartbeat(self) -> Optional[Dict[str, Any]]:
        """A local engine's heartbeat file, if it is fresh."""
        doc = _read_json(self.heartbeat_path)
        if not doc:
            return None
        try:
            age = time.time() - float(doc.get("heartbeat_unix"))
        except (TypeError, ValueError):
            return None
        return doc if -2.0 <= age <= EVIDENCE_MAX_AGE_S else None

    def _evidence(self, record: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
        """What the MANAGED simulator itself says, from the file its kind of
        engine writes -- and only if the writer is in the managed process group."""
        if record is None:
            return None
        doc = (self._producer() if engine_kind(record.get("engine")) == "isaac"
               else self._engine_heartbeat())
        if doc and self._in_managed_group(doc.get("pid"), record):
            return doc
        return None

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

    # --------------------------------------------------------------- ROS 2 --
    def isaac_active(self) -> bool:
        """Is an Isaac Sim session running or starting, whoever started it?"""
        record = self.record()
        if record is not None:
            return engine_kind(record.get("engine")) == "isaac"
        if self._launching is not None:
            return self._launching.get("engine") == "isaac"
        producer = self._producer()
        return (bool(producer) and producer.get("state") != "stopped"
                and process_start_ticks(int(producer.get("pid") or 0)) is not None)

    def switch_ros(self, enabled: bool) -> Dict[str, Any]:
        if self.ros is None:
            message, action = ros_services.REASONS["not_supported"]
            return {"ok": False, "accepted": False, "reason": "not_supported",
                    "message": message, "next_action": action}
        return {**self.ros.switch(enabled), "ros": self.ros.status()}

    # --------------------------------------------------------------- start --
    def start(self, *, restart: bool = False, wait: bool = False,
              engine: Optional[str] = None, profile: Optional[str] = None) -> Dict[str, Any]:
        """Launch the managed simulator unless one is already there.

        Returns at once (the launch runs on a thread) unless ``wait``.  The
        result says whether THIS call started a launch; a duplicate is not an
        error, it simply reports the state everyone is converging on.

        ``engine`` is an id from ``ENGINE_IDS`` or ``"auto"``; ``profile`` a
        known farm profile id.  Both default to the last choice.  A restart
        with neither keeps the engine and profile of the running session.
        """
        if engine is not None and engine not in ENGINE_IDS + (AUTO,):
            return self._reply(False, reason="bad_choice")
        if profile is not None and not self._profile_ok(profile):
            return self._reply(False, reason="bad_choice")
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
                chosen = self.selection()
                if restart and record is not None and engine is None and profile is None:
                    # "Run another farm day": the same engine, the same farm.
                    requested = record.get("engine") or chosen["engine"]
                    use_profile = record.get("profile", chosen["profile"])
                else:
                    requested = engine or chosen["engine"]
                    use_profile = profile if profile is not None else chosen["profile"]
                launch_id = uuid.uuid4().hex[:16]
                # An explicit engine that cannot run is refused here, by name:
                # it is never quietly replaced with another one.
                if requested == AUTO or engine is not None:
                    resolution = self.engines.resolve(requested, refresh=True)
                    if not resolution["available"]:
                        code = resolution["reason_code"] or "engine_unavailable"
                        # "Not ready yet" is no failed launch: nothing is recorded.
                        if record is None and code != "mujoco_preparing":
                            self._fail(launch_id, code if code in REASONS else "engine_unavailable",
                                       engine=None if requested == AUTO else requested,
                                       requested=requested, detail=resolution["reason"])
                        return self._reply(False, reason=(code if code in REASONS
                                                          else "engine_unavailable"))
                else:
                    resolution = {"requested": requested, "engine": requested,
                                  "reason": f"{LABELS[requested]} was selected."}
                try:
                    _write_json(self.selection_path, {"engine": requested, "profile": use_profile})
                except OSError:
                    pass
                handed_over = True          # the launch thread releases the lock
            finally:
                if not handed_over:
                    lock.close()
            self._set_stage("checking")
            self._launching = {"engine": resolution["engine"], "requested": requested,
                               "profile": use_profile, "launch_id": launch_id,
                               "selection_reason": resolution["reason"]}
            thread = threading.Thread(target=self._launch, name="harvest-launch",
                                      args=(lock, launch_id, restart, dict(self._launching)),
                                      daemon=True)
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

    def _fail(self, launch_id: str, reason: str, exit_code: Optional[int] = None, *,
              engine: Optional[str] = None, requested: Optional[str] = None,
              profile: Optional[str] = None, detail: Optional[str] = None) -> None:
        self._log(f"[harvest-control] launch {launch_id} failed: {reason}"
                  + (f" (exit code {exit_code})" if exit_code is not None else ""))
        _write_json(self.outcome_path, {"launch_id": launch_id, "result": "failed",
                                        "reason": reason, "exit_code": exit_code,
                                        "engine": engine, "requested": requested,
                                        "profile": profile, "detail": detail,
                                        "at_unix": round(time.time(), 3)})

    def _launch(self, lock, launch_id: str, restart: bool,
                choice: Optional[Dict[str, Any]] = None) -> None:
        choice = choice or {"engine": "isaac", "requested": "isaac", "profile": "",
                            "selection_reason": ""}
        engine, profile = choice["engine"], choice["profile"]
        kind = engine_kind(engine)
        tag = {"engine": engine, "requested": choice["requested"], "profile": profile}
        try:
            if restart:
                self._stop_locked()
            try:
                self.outcome_path.unlink()
            except OSError:
                pass
            # 1. This computer: can it run the simulator at all?
            if engine == "isaac" and not (self.engines.overrides.get("isaac") or {}).get("argv"):
                argv = list(self.launch_argv)
            else:
                argv = self.engines.argv(engine, run_dir=self.run_dir, launch_id=launch_id,
                                         profile=profile)
            if not (os.path.isfile(argv[0]) and os.access(argv[0], os.X_OK)):
                return self._fail(launch_id, "launcher_missing", **tag)
            if kind == "isaac" and not self._gpu_check():
                return self._fail(launch_id, "no_gpu", **tag)
            # 2. The simulator, in its own session so the whole tree can be
            #    stopped as one group and never shares ours.
            self._set_stage("launching")
            self._clear_runtime_files()
            env = dict(self.launch_env)
            env["HARVEST_ISAAC_CAMERA_DIR"] = str(self.run_dir)
            env[frames.DIR_ENV] = str(self.preview_dir)
            env["HARVEST_FARM_PROFILE"] = profile
            env["HARVEST_LAUNCH_ID"] = launch_id
            env["MUJOCO_GL"] = "disable"            # CPU physics only: never an OpenGL context
            try:
                log = open(self.log_path, "wb")
                child = subprocess.Popen(argv, cwd=str(self.repo), env=env,
                                         stdin=subprocess.DEVNULL, stdout=log,
                                         stderr=subprocess.STDOUT, start_new_session=True)
                log.close()
            except OSError:
                return self._fail(launch_id, "launch_error", **tag)
            ticks = process_start_ticks(child.pid)
            record = {"schema": VERSION, "pid": child.pid, "pgid": child.pid,
                      "start_ticks": ticks, "launch_id": launch_id,
                      "engine": engine, "requested": choice["requested"],
                      "profile": profile, "selection_reason": choice["selection_reason"],
                      "started_unix": round(time.time(), 3)}
            _write_json(self.record_path, record)
            self.pid_path.write_text(f"{child.pid}\n")
            self._child = child
            plan = self._plan(engine, profile)
            if not plan:
                _write_json(self.prepared_path, {"launch_id": launch_id,
                                                 "at_unix": round(time.time(), 3)})
            self._log(f"[harvest-control] launch {launch_id}: {engine} "
                      f"(profile {profile or '-'}), simulator pid {child.pid}")
            threading.Thread(target=self._watch, args=(child, launch_id, tag),
                             name="harvest-watch", daemon=True).start()
            threading.Thread(target=self._prepare_when_loaded,
                             args=(child, launch_id, plan, profile, tag),
                             name="harvest-prepare", daemon=True).start()
        except Exception as exc:                               # noqa: BLE001
            self._log(f"[harvest-control] launch error: {type(exc).__name__}: {exc}")
            self._fail(launch_id, "launch_error", **tag)
        finally:
            self._set_stage(None)
            self._launching = None
            lock.close()

    def _plan(self, engine: str, profile: str) -> List[List[str]]:
        """The fixed commands that begin a farm day for this engine and profile."""
        if self._prepare_plan is not None:
            return [list(argv) for argv in self._prepare_plan(engine, profile) if argv]
        return [list(self.prepare_argv)] if self.prepare_argv else []

    @property
    def prepared_path(self) -> Path:
        return self.run_dir / "prepared.json"

    def _prepared(self, launch_id: Optional[str]) -> bool:
        return (_read_json(self.prepared_path) or {}).get("launch_id") == launch_id

    def _prepare_when_loaded(self, child: subprocess.Popen, launch_id: str,
                             plan: Optional[List[List[str]]] = None, profile: str = "",
                             tag: Optional[Dict[str, Any]] = None) -> None:
        """Begin the new farm day once Isaac has actually loaded.

        The device simulator holds the farm clock, which runs fast.  Restarting
        it BEFORE Kit loads would spend farm hours on shader compilation, so it
        waits for the first evidence that Kit is up: the producer's heartbeat.
        Until this finishes the stage is "preparing" and nothing is "live".
        """
        plan = plan if plan is not None else self._plan("isaac", profile)
        tag = tag or {}
        while child.poll() is None:
            if self._evidence(self.record()) is not None:
                break
            time.sleep(0.25)
        else:
            return
        if not plan:
            return
        if True:
            failed = False
            env = {**self.launch_env, "HARVEST_FARM_PROFILE": profile}
            for argv in plan:
                try:
                    done = subprocess.run(argv, cwd=str(self.repo), env=env,
                                          capture_output=True, text=True, timeout=600)
                    failed = done.returncode != 0
                except (OSError, subprocess.SubprocessError):
                    failed = True
                if failed:
                    break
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
                self._fail(launch_id, "prepare_failed", **tag)
                return
        try:
            _write_json(self.prepared_path, {"launch_id": launch_id,
                                             "at_unix": round(time.time(), 3)})
        except OSError:
            pass

    def _watch(self, child: subprocess.Popen, launch_id: str,
               tag: Optional[Dict[str, Any]] = None) -> None:
        """Record how the simulator this controller spawned ended."""
        tag = tag or {}
        code = child.wait()
        existing = _read_json(self.outcome_path) or {}
        if existing.get("launch_id") == launch_id and existing.get("result") in (
                "stopped", "failed"):
            return                              # stopped on purpose / already explained
        seen_live = bool((_read_json(self.run_dir / "seen_live.json") or {})
                         .get("launch_id") == launch_id)
        table = (_EXIT_REASONS if engine_kind(tag.get("engine")) == "isaac"
                 else _LOCAL_EXIT_REASONS)
        reason = table.get(code) or (
            "exited_unexpectedly" if seen_live else "exited_during_startup")
        self._fail(launch_id, reason, code, **tag)
        if (self.record() or {}).get("launch_id") in (None, launch_id):
            self._after_exit()

    # ---------------------------------------------------------------- stop --
    def stop(self, launch_id: Optional[str] = None) -> Dict[str, Any]:
        """Stop the managed simulator.  Never touches a process it cannot
        prove it started.

        With ``launch_id`` the stop is scoped to that session: if another
        launch has replaced it, nothing is stopped.
        """
        lock = self._lock(blocking=True)
        try:
            record = self.record()
            if launch_id is not None and (record or {}).get("launch_id") != launch_id:
                reason = "stale_session" if record is not None else "not_running"
                message, action, retryable = REASONS[reason]
                return {"ok": False, "stopped": False, "reason": reason, "message": message,
                        "next_action": action, "retryable": retryable, "status": self.status()}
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
                     self.camera_command_path, self.camera_state_path, self.heartbeat_path,
                     self.run_dir / "onboard_cmd.json",
                     self.preview_dir / "onboard.jpg", self.preview_dir / "onboard.json",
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
        chosen = self.selection()
        out: Dict[str, Any] = {
            "schema": VERSION, "process": "stopped", "managed": False,
            # Changes with every step of the MuJoCo setup: re-read the choices.
            "setup_step": self.engines.setup_step(),
            "stage": None, "stage_label": None, "stage_since_unix": None,
            "stage_order": [],
            "launch_id": None, "started_unix": None, "session_id": None,
            "reason": None, "message": None, "next_action": None, "retryable": None,
            "camera": None,
            # Which engine is (or was last) running, and what was asked for.
            "engine": None, "engine_label": None, "motion": None,
            "requested_engine": chosen["engine"], "selection_reason": None,
            "profile": chosen["profile"], "views": [],
            "scene_fingerprint": None, "layout_fingerprint": None,
            "alternatives": [],
            # True once this launch's farm day has been reset (or there was
            # nothing to reset): the mission may run.  The task layer waits on it.
            "day_ready": False,
            "can_reset_day": bool(self.prepare_argv) or self._prepare_plan is not None,
            "ros": self.ros.status() if self.ros is not None else ros_services.UNSUPPORTED,
        }
        producer_pid_alive = bool(producer) and process_start_ticks(
            int(producer.get("pid") or 0)) is not None

        def describe(engine: Optional[str]) -> None:
            engine = engine or "isaac"
            out.update(engine=engine, engine_label=LABELS.get(engine),
                       motion=engine_registry.MOTION.get(engine),
                       views=list(engine_registry.VIEWS.get(engine, [])))
            out["stage_order"] = [{"id": name, "label": stage_label(name, engine)}
                                  for name in STAGE_ORDER[engine_kind(engine)]]

        if record is not None:
            engine = record.get("engine") or "isaac"
            kind = engine_kind(engine)
            describe(engine)
            out.update(managed=True, launch_id=record.get("launch_id"),
                       started_unix=record.get("started_unix"),
                       requested_engine=record.get("requested") or engine,
                       selection_reason=record.get("selection_reason"),
                       profile=record.get("profile", chosen["profile"]))
            mine = self._evidence(record)
            state = mine.get("state") if mine else None
            prepared = self._prepared(record.get("launch_id"))
            if mine is None:
                stage = "kit_loading" if kind == "isaac" else "engine_loading"
            elif not prepared and state in ("starting", "running"):
                stage = "preparing"
            elif kind == "isaac":
                if state == "running" and int(mine.get("frames_published") or 0) > 0:
                    stage = "live"
                elif state in ("starting", "running"):
                    stage = ("waiting_for_frames"
                             if mine.get("reason") in ("waiting_for_first_frame", None)
                             else "waiting_for_scene")
                else:
                    stage = None
            else:
                if state == "running":
                    stage = "live"
                elif state == "starting":
                    stage = (mine.get("stage") if mine.get("stage") in
                             ("building_model", "waiting_for_fleet") else "building_model")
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
                out["reason"] = ("engine_error" if kind == "local"
                                 else "preview_disabled" if state == "disabled"
                                 else "camera_error")
            else:
                out["process"] = "starting"
            out["stage"] = stage
            out["day_ready"] = prepared
            if mine:
                out["session_id"] = mine.get("session_id")
                out["scene_fingerprint"] = mine.get("scene_fingerprint") or None
                out["layout_fingerprint"] = mine.get("layout_fingerprint") or None
            out["stage_since_unix"] = record.get("started_unix")
        elif launching or self._stage:
            pending = self._launching or {}
            describe(pending.get("engine"))
            out.update(process="starting", managed=True, stage=self._stage or "checking",
                       stage_since_unix=round(self._stage_since, 3),
                       requested_engine=pending.get("requested") or chosen["engine"],
                       selection_reason=pending.get("selection_reason"),
                       profile=pending.get("profile", chosen["profile"]),
                       launch_id=pending.get("launch_id"))
        elif producer and producer.get("state") != "stopped" and producer_pid_alive:
            # A simulator HARVEST did not start is feeding the preview.  It is
            # shown, never owned: nothing here can stop it or steer it.
            describe("isaac")
            out.update(process="external", reason="external_simulator",
                       session_id=producer.get("session_id"), day_ready=True)
        elif outcome.get("result") == "failed":
            if outcome.get("engine"):
                describe(outcome.get("engine"))
            out.update(process="failed", reason=outcome.get("reason") or "launch_error",
                       launch_id=outcome.get("launch_id"))
            if outcome.get("requested"):
                out["requested_engine"] = outcome["requested"]
            # Offered, never taken: the operator chooses whether to fall back.
            failed_engine = outcome.get("engine")
            out["alternatives"] = [
                {"id": e["id"], "label": e["label"]}
                for e in self.engines.capabilities()
                if e["available"] and e["id"] != failed_engine
                and engine_kind(e["id"]) == "local"]
        if out["stage"]:
            out["stage_label"] = stage_label(out["stage"], out["engine"])
        if out["reason"] in REASONS:
            out["message"], out["next_action"], out["retryable"] = REASONS[out["reason"]]
        out["camera"] = self._camera_view(out["session_id"]) if (
            out["process"] in ("running", "starting") and record is not None
            and engine_kind(record.get("engine")) == "isaac") else None
        return out

    def choices(self, refresh: bool = False) -> Dict[str, Any]:
        """Every engine with why it can or cannot run here, and what
        "Automatic" resolves to right now.  No engine is started to find out."""
        return {"engines": self.engines.capabilities(refresh),
                "automatic": self.engines.resolve(AUTO),
                "setup": self.engines.mujoco_setup(),
                "preference": list(engine_registry.PREFERENCE)}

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

    #: How long a native onboard capture runs without a viewer fetching it.
    ONBOARD_LEASE_S = 90.0

    def onboard(self, payload: Any) -> Dict[str, Any]:
        """Ask the running Isaac Sim to render ONE fixed camera mount of one
        tractor natively -- or to stop.  Closed vocabulary: the session, a
        tractor id the scene reports, a mount id of the sensor manifest.  The
        request is a lease; ``renew`` extends one that exists, nothing else."""
        from harvest_integrations.farm import sensors          # noqa: PLC0415
        path = self.run_dir / "onboard_cmd.json"
        if not isinstance(payload, dict) or set(payload) - {"session_id", "tractor", "mount",
                                                             "release", "renew"} \
                or not isinstance(payload.get("session_id"), str):
            return {"ok": False, "accepted": False, "reason": "bad_request",
                    "message": "Send a session id with a tractor and a camera mount."}
        if self.record() is None:
            return self._camera_refusal("not_running")
        state = self._camera_state()
        if not state:
            return self._camera_refusal("camera_not_ready")
        if state.get("session_id") != payload["session_id"]:
            return {"ok": False, "accepted": False, "reason": "stale_session",
                    "message": rig.REASONS["stale_session"], "session_id": state.get("session_id")}
        with self._camera_lock:
            current = _read_json(path) or {}
            if payload.get("release") is True:
                try:
                    path.unlink()
                except OSError:
                    pass
                return {"ok": True, "accepted": True, "released": True}
            if payload.get("renew") is True:
                if current.get("session_id") != payload["session_id"]:
                    return {"ok": True, "accepted": False, "reason": "nothing_to_renew"}
                current["expires_unix"] = round(time.time() + self.ONBOARD_LEASE_S, 3)
                _write_json(path, current)
                return {"ok": True, "accepted": True, "renewed": True}
            tractor, mount = payload.get("tractor"), payload.get("mount")
            known = (state.get("capabilities") or {}).get("tractors") or []
            if not isinstance(tractor, str) or tractor not in known \
                    or not isinstance(mount, str) or mount not in sensors.MOUNTS:
                return {"ok": False, "accepted": False, "reason": "bad_target",
                        "message": rig.REASONS["bad_target"]}
            _write_json(path, {"session_id": payload["session_id"], "tractor": tractor,
                               "mount": mount,
                               "expires_unix": round(time.time() + self.ONBOARD_LEASE_S, 3)})
        return {"ok": True, "accepted": True, "tractor": tractor, "mount": mount,
                "lease_s": self.ONBOARD_LEASE_S}

    @staticmethod
    def _camera_refusal(reason: str) -> Dict[str, Any]:
        message, action, retryable = REASONS[reason]
        return {"ok": False, "accepted": False, "reason": reason, "message": message,
                "next_action": action, "retryable": retryable}


__all__ = ["SimulatorManager", "REASONS", "STAGES", "STAGE_ORDER", "ENGINE_HEARTBEAT",
           "engine_kind", "stage_label", "VERSION", "default_run_dir",
           "default_control_dir", "process_start_ticks", "SOCKET_NAME", "TOKEN_NAME",
           "CONTAINER_CONTROL_DIR", "CONTROL_DIR_ENV", "RUN_DIR_ENV"]
