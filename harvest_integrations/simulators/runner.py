"""Runs a local simulation engine against a HARVEST dashboard, without ROS.

    python3 -m harvest_integrations.simulators.runner --engine lightweight \\
        --url http://127.0.0.1:8765 --run-dir /tmp/harvest-isaac-1000 --launch-id <id>

Started by the host controller (``harvest_integrations/control``), never by a
page load.  It does over plain HTTP what the ROS 2 Isaac bridge does over DDS:

* reads the farm (``/api/config``, ``/api/farm/layout``) for the chosen profile;
* turns HARVEST's fleet snapshot and task goals into ``harvest-sim`` commands
  with the SAME ``contract.goals_from_snapshot`` the bridge uses;
* steps the engine in real time, whether or not a browser is watching;
* reports what the bodies did to ``POST /api/tasks/progress`` -- evidence, with
  the launch id and a sequence number so a stale or duplicated report is
  refused -- and its health to ``POST /api/integrations/status``.

HARVEST stays the only authority for task progress and farm time.  The engine
never completes a task; it reports that a tractor arrived and how long it has
worked, exactly like Isaac Sim does.

A heartbeat file in the run directory is the controller's evidence of each
startup stage.  Standard library only (the MuJoCo engine imports ``mujoco``).
"""
from __future__ import annotations

import argparse
import json
import os
import signal
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, Optional

_REPO = Path(__file__).resolve().parents[2]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from harvest_integrations import sensor_streams                      # noqa: E402
from harvest_integrations.simulators import adapter as adapters      # noqa: E402
from harvest_integrations.simulators.isaac import contract           # noqa: E402

HEARTBEAT_FILE = "engine.json"
HEARTBEAT_SCHEMA = "harvest-engine/1"
CLIENT = "sim-runner"
#: Engine stages, in order.  Each is written only when it is actually reached.
STAGES = ("loading_farm", "building_model", "waiting_for_fleet", "running")
_LOG = "[harvest-runner]"

EXIT_BAD_ARGS, EXIT_NO_DASHBOARD, EXIT_ENGINE, EXIT_INVALID_FARM = 9, 4, 5, 10


def _write_json(path: Path, doc: Dict[str, Any]) -> None:
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with open(tmp, "w", encoding="utf-8") as handle:
        json.dump(doc, handle, separators=(",", ":"))
    os.replace(tmp, path)


class Runner:
    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self.url = args.url.rstrip("/")
        self.run_dir = Path(args.run_dir)
        self.launch_id = args.launch_id
        self.started = time.time()
        self.stage = STAGES[0]
        self.state = "starting"
        self.detail = ""
        self.layout_fingerprint = ""
        self.scene_fingerprint = ""
        self.seq = 0
        self.stop_event = threading.Event()
        options = {"speed_mps": args.speed_mps} if args.speed_mps > 0 else {}
        self.adapter = adapters.create(args.engine, **options)
        self._stats: Dict[str, Any] = {}
        # What this engine has on ROS 2 besides motion: said with every report,
        # so that the sensor description and Diagnostics state it, not guess it.
        self._sensors = {sensor_streams.KEY: self.adapter.capabilities().get(sensor_streams.KEY)
                         or sensor_streams.unavailable(sensor_streams.NO_RENDERER)}

    # ---------------------------------------------------------------- http --
    def http(self, method: str, path: str, payload: Optional[Dict[str, Any]] = None,
             timeout: float = 4.0) -> Optional[Any]:
        data = json.dumps(payload).encode() if payload is not None else None
        request = urllib.request.Request(
            f"{self.url}{path}", data=data, method=method,
            headers={"Content-Type": "application/json", "X-Harvest-Client": CLIENT})
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                return json.loads(response.read().decode())
        except (urllib.error.URLError, OSError, ValueError):
            return None

    # ----------------------------------------------------------- heartbeat --
    def heartbeat(self) -> None:
        _write_json(self.run_dir / HEARTBEAT_FILE, {
            "schema": HEARTBEAT_SCHEMA, "pid": os.getpid(), "engine": self.args.engine,
            "launch_id": self.launch_id, "session_id": self.launch_id,
            "profile": self.args.profile, "state": self.state, "stage": self.stage,
            "detail": self.detail, "heartbeat_unix": round(time.time(), 3),
            "started_unix": round(self.started, 3),
            "layout_fingerprint": self.layout_fingerprint,
            "scene_fingerprint": self.scene_fingerprint,
            "motion_label": self.adapter.motion_label,
            "stats": self._stats,
        })

    def _heartbeat_loop(self) -> None:
        while not self.stop_event.wait(0.5):
            try:
                self.heartbeat()
            except OSError:
                pass

    def set_stage(self, stage: str, detail: str = "") -> None:
        self.stage, self.detail = stage, detail
        print(f"{_LOG} {stage}" + (f": {detail}" if detail else ""), flush=True)
        self.heartbeat()

    # ----------------------------------------------------------------- run --
    def run(self) -> int:
        self.heartbeat()
        threading.Thread(target=self._heartbeat_loop, name="heartbeat", daemon=True).start()
        query = f"?profile={self.args.profile}" if self.args.profile else ""
        cfg = layout = None
        deadline = time.time() + 60.0
        while time.time() < deadline and not self.stop_event.is_set():
            cfg = self.http("GET", "/api/config" + query)
            layout = self.http("GET", "/api/farm/layout" + query)
            if isinstance(cfg, dict) and isinstance(layout, dict) and layout.get("rows") is not None:
                break
            time.sleep(1.0)
        else:
            print(f"{_LOG} the dashboard at {self.url} did not answer", flush=True)
            return EXIT_NO_DASHBOARD
        scene = contract.scene_from_config(cfg)
        self.scene_fingerprint = contract.scene_fingerprint(scene)
        self.layout_fingerprint = str(layout.get("fingerprint") or "")

        problems = self.adapter.validate(layout, scene)
        if problems:
            print(f"{_LOG} this farm cannot run on {self.args.engine}: {problems}", flush=True)
            return EXIT_INVALID_FARM
        self.set_stage("building_model", f"{len(scene['entities'])} entities, "
                                         f"{len(layout['rows'])} vine rows")
        try:
            self.adapter.start(layout, scene, self.scene_fingerprint)
        except Exception as exc:                               # noqa: BLE001
            print(f"{_LOG} engine failed to build: {type(exc).__name__}: {exc}", flush=True)
            return EXIT_ENGINE

        self.set_stage("waiting_for_fleet")
        snapshot = None
        while not self.stop_event.is_set():
            snapshot = self.http("GET", "/api/fleet/snapshot")
            if isinstance(snapshot, dict) and snapshot.get("tractors"):
                break
            time.sleep(0.5)
        if self.stop_event.is_set():
            return 0
        self.state = "running"
        self.set_stage("running")
        return self._loop(scene, snapshot)

    def _loop(self, scene: Dict[str, Any], snapshot: Dict[str, Any]) -> int:
        period = 1.0 / max(1.0, float(self.args.rate))
        task_goals: Dict[str, Any] = {}
        last = time.monotonic()
        next_snapshot = next_goals = next_report = next_status = 0.0
        steps, loop_started = 0, time.monotonic()
        while not self.stop_event.is_set():
            now = time.monotonic()
            if now >= next_goals:
                document = self.http("GET", "/api/tasks/goals", timeout=2.0)
                if isinstance(document, dict) and "tasks" in document:
                    task_goals = document
                next_goals = now + 1.0
            if now >= next_snapshot:
                fresh = self.http("GET", "/api/fleet/snapshot", timeout=2.0)
                if isinstance(fresh, dict) and fresh.get("tractors"):
                    snapshot = fresh
                derived = contract.goals_from_snapshot(scene, snapshot, task_goals or None)
                self.adapter.apply_command(contract.command_message(scene, derived, False))
                next_snapshot = now + 0.5
            dt = min(0.25, now - last)
            last = now
            try:
                self.adapter.step(dt)
            except Exception as exc:                           # noqa: BLE001
                print(f"{_LOG} engine step failed: {type(exc).__name__}: {exc}", flush=True)
                self.state, self.detail = "error", "engine step failed"
                self.heartbeat()
                return EXIT_ENGINE
            steps += 1
            if now >= next_report:
                self._report()
                next_report = now + float(self.args.report_period)
            if now >= next_status:
                health = self.adapter.health()
                self._stats = {"steps_per_s": round(steps / max(1e-6, now - loop_started), 1),
                               "sim_time_s": health.get("sim_time_s"),
                               "problems": health.get("problems") or []}
                self._status(health)
                next_status = now + 3.0
            sleep = period - (time.monotonic() - now)
            if sleep > 0:
                self.stop_event.wait(sleep)
        return 0

    def _report(self) -> None:
        entities = self.adapter.entities()
        tractors: Dict[str, Any] = {}
        for entity_id, row in entities.items():
            if row.get("kind") != "tractor":
                continue
            tractors[entity_id] = {
                "pose": row.get("pose"), "heading_deg": row.get("heading_deg"),
                "speed_mps": row.get("speed_mps"), "moving": row.get("moving"),
                "docked": row.get("docked"), "charging": row.get("charging"),
                "physical_state": row.get("physical_state"),
                "task_id": row.get("task_id"), "at_task": bool(row.get("at_task")),
                "transit_progress_pct": row.get("transit_progress_pct", 0.0),
                "task_progress_pct": row.get("task_progress_pct", 0.0),
                "task_complete": bool(row.get("task_complete")),
                "distance_to_task_m": row.get("distance_to_target_m"),
                "activity": row.get("activity"),
                "blocked": bool(row.get("blocked")),
                "blocked_reason": row.get("blocked_reason"),
                "contacts": row.get("contacts"), "contact_with": row.get("contact_with"),
                # harvest-sim/1.2: measured yaw rate, the task's implement and
                # the trailer as the engine computed it this step.
                "yaw_rate_dps": row.get("yaw_rate_dps"),
                "implement": row.get("implement"),
                "state_ts": row.get("state_ts"),
                "trailer": row.get("trailer"),
            }
        self.seq += 1
        self.http("POST", "/api/tasks/progress", {
            "kind": self.args.engine, "launch_id": self.launch_id, "seq": self.seq,
            "ts": round(time.time(), 3), "tractors": tractors,
            "routes": self.adapter.routes(), "sensors": self._sensors,
        }, timeout=2.0)

    def _status(self, health: Dict[str, Any]) -> None:
        self.http("POST", "/api/integrations/status", {"client": CLIENT, "status": {
            "engine": self.args.engine, "launch_id": self.launch_id,
            "uptime_s": round(time.time() - self.started, 1),
            "motion_label": self.adapter.motion_label,
            "scene_fingerprint": self.scene_fingerprint,
            "layout_fingerprint": self.layout_fingerprint,
            "health": health, "capabilities": self.adapter.capabilities(),
            "steps_per_s": self._stats.get("steps_per_s"),
        }}, timeout=2.0)

    def close(self) -> None:
        self.stop_event.set()
        try:
            self.adapter.stop()
        except Exception:                                      # noqa: BLE001
            pass
        self.state, self.stage = "stopped", self.stage
        try:
            self.heartbeat()
        except OSError:
            pass


def self_test(engine: str, profile: str = "pilot6_grid", seconds: float = 6.0) -> int:
    """Run the real engine offline for a few seconds of farm time: build the
    packaged farm, give one tractor a goal and check that it MOVED.  No
    dashboard, no network, no window -- what ``scripts/setup_mujoco.sh`` runs
    last, with the interpreter the controller will launch."""
    import yaml                                             # noqa: PLC0415
    from harvest_integrations.farm import profiles          # noqa: PLC0415
    from harvest_integrations.farm.layout import build_layout  # noqa: PLC0415
    cfg = yaml.safe_load((_REPO / "config.yaml").read_text(encoding="utf-8")) or {}
    cfg = profiles.apply(cfg, profile)
    layout = build_layout(cfg)
    scene = contract.scene_from_config(cfg)
    adapter = adapters.create(engine)
    problems = adapter.validate(layout, scene)
    if problems:
        print(f"{_LOG} self-test FAILED: {problems}", flush=True)
        return EXIT_INVALID_FARM
    started = time.monotonic()
    try:
        adapter.start(layout, scene, contract.scene_fingerprint(scene))
        tractor = next(e for e in scene["entities"] if e["kind"] == "tractor")
        begin = list(adapter.entities()[tractor["id"]]["pose"])
        goal = [begin[0], begin[1] + 12.0]
        adapter.apply_command({"schema": contract.SCHEMA_VERSION, "goals": {tractor["id"]: {
            "target": goal, "activity": "task", "task_id": "self_test",
            "work_seconds": 1.0, "work_radius_m": 2.0}}, "chargers": {}})
        steps = 0
        while steps * (1.0 / 30.0) < seconds:
            adapter.step(1.0 / 30.0)
            steps += 1
        end = adapter.entities()[tractor["id"]]
        moved = ((end["pose"][0] - begin[0]) ** 2 + (end["pose"][1] - begin[1]) ** 2) ** 0.5
    except Exception as exc:                                # noqa: BLE001
        print(f"{_LOG} self-test FAILED: {type(exc).__name__}: {exc}", flush=True)
        return EXIT_ENGINE
    finally:
        adapter.stop()
    wall = time.monotonic() - started
    ok = moved > 1.0
    print(f"{_LOG} self-test {'passed' if ok else 'FAILED'}: engine={engine} "
          f"({adapter.motion_label}), profile={profile}, {seconds:.0f} s of farm time in "
          f"{wall:.1f} s, {tractor['id']} moved {moved:.1f} m", flush=True)
    return 0 if ok else EXIT_ENGINE


def main(argv: Optional[list] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--engine", required=True, choices=("lightweight", "mujoco"))
    parser.add_argument("--self-test", action="store_true",
                        help="run the engine offline for a few seconds and exit")
    parser.add_argument("--url", default="http://127.0.0.1:8765")
    parser.add_argument("--run-dir", default=os.environ.get("HARVEST_ISAAC_CAMERA_DIR", ""))
    parser.add_argument("--launch-id", default=os.environ.get("HARVEST_LAUNCH_ID", ""))
    parser.add_argument("--profile", default=os.environ.get("HARVEST_FARM_PROFILE", ""))
    parser.add_argument("--speed-mps", type=float, default=0.0,
                        help="override the travel speed (tests and demonstrations)")
    parser.add_argument("--rate", type=float, default=30.0)
    parser.add_argument("--report-period", type=float, default=0.2)
    try:
        args = parser.parse_args(argv)
    except SystemExit:
        return EXIT_BAD_ARGS
    if args.self_test:
        try:
            return self_test(args.engine, args.profile or "pilot6_grid")
        except ImportError as exc:
            print(f"{_LOG} engine {args.engine} is not installed: {exc}", flush=True)
            return 3
    if not args.run_dir or not args.launch_id:
        print(f"{_LOG} --run-dir and --launch-id are required", flush=True)
        return EXIT_BAD_ARGS
    try:
        runner = Runner(args)
    except ImportError as exc:
        print(f"{_LOG} engine {args.engine} is not installed: {exc}", flush=True)
        return 3
    signal.signal(signal.SIGTERM, lambda *_: runner.stop_event.set())
    signal.signal(signal.SIGINT, lambda *_: runner.stop_event.set())
    try:
        return runner.run()
    finally:
        runner.close()


if __name__ == "__main__":
    sys.exit(main())
