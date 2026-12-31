"""An in-process HARVEST live stack for tests: the real server, the real host
controller on a real Unix socket, the real engine runner -- and a TEST FIXTURE
in place of the Docker device simulator (a fleet whose farm clock ticks).

Nothing here needs Docker, a GPU, ROS or a network.  Isaac Sim is reported
unavailable unless a test says otherwise.
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
import threading
import time
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, Optional

import server
from harvest_control.interface import (ChargerLevel, ChargerState, CommandAck,
                                       FleetSnapshot, GridState, TractorState)
from harvest_integrations import simstate
from harvest_integrations.control import access, controller, service
from harvest_integrations.control.engines import EngineRegistry
from harvest_integrations.control.manager import SimulatorManager
from harvest_integrations.farm import profiles as farm_profiles
from harvest_integrations.tasks import LiveTaskService
from harvest_integrations.visualization import relay
from main import load_yaml_with_local

ROOT = Path(__file__).resolve().parents[2]
TOKEN = "operator-token-for-tests-0123456789abcdef"


class TickingFleet:
    """TEST FIXTURE: a fleet with a farm clock that runs, built from a config."""

    def __init__(self, cfg: Dict[str, Any], clock_min: float = 9 * 60 + 5,
                 minutes_per_s: float = 1.0):
        self._t0, self._clock0, self._rate = time.monotonic(), clock_min, minutes_per_s
        self.submitted = []
        self.charging: Dict[str, str] = {}           # tractor -> charger
        self.energy_use: Dict[str, Dict[str, Any]] = {}      # of simulated batteries, if any
        self.tractors = {str(t["id"]): (float(t.get("initial_soc_percent", 70)),
                                        (float(t["initial_location"]["x"]),
                                         float(t["initial_location"]["y"])))
                         for t in cfg["tractors"]["fleet"] if t.get("enabled", True)}
        self.chargers = [str(c["id"]) for c in cfg["charging"]["stations"]]
        self.grid_cap = float(cfg["grid"]["max_power_kw"])

    def restart_clock(self, clock_min: float = 9 * 60 + 5) -> None:
        self._t0, self._clock0 = time.monotonic(), clock_min

    def snapshot(self) -> FleetSnapshot:
        clock = (self._clock0 + (time.monotonic() - self._t0) * self._rate) % 1440
        occupied = {c: t for t, c in self.charging.items()}
        return FleetSnapshot(
            grid=GridState(clock, 2.0, self.grid_cap, 0.0, "llano", 0.17),
            tractors=[TractorState(tid, soc, 30.0, True, tid in self.charging, None, pos,
                                   False, 0.0, self.energy_use.get(tid))
                      for tid, (soc, pos) in self.tractors.items()],
            chargers=[ChargerState(cid, ChargerLevel("full" if cid in occupied else "off"),
                                   6.6 if cid in occupied else 0.0, occupied.get(cid))
                      for cid in self.chargers],
            loads=[])

    def submit(self, commands):
        self.submitted.extend(commands)
        return [CommandAck(c, True, "") for c in commands]

    def close(self) -> None:
        pass


class LiveStack:
    """Build with ``LiveStack(test)``; everything is torn down by addCleanup."""

    def __init__(self, test, *, profile: str = "pilot6_grid", speed_mps: float = 30.0,
                 seconds_per_work_minute: float = 0.12, overrides: Optional[Dict] = None,
                 prepare_plan=None, known_profiles=None):
        self.test = test
        self.tmp = tempfile.TemporaryDirectory()
        test.addCleanup(self.tmp.cleanup)
        root = Path(self.tmp.name)
        self.run_dir, self.control_dir = root / "run", root / "control"
        self.preview_dir = root / "preview"
        self.preview_dir.mkdir()
        self.profile = profile

        saved = {name: getattr(server, name) for name in (
            "_PREVIEW", "_CONTROL", "_FARM_PROFILE", "_FLEET_RUNTIME", "_TASK_SERVICE",
            "_TASK_SERVICE_ERROR", "_SIM_STATE", "_get_task_service", "_get_fleet_runtime")}
        saved_relay = (relay.MIN_STALE_AFTER_S, relay.HEARTBEAT_STALE_S)

        def restore():
            for name, value in saved.items():
                setattr(server, name, value)
            relay.MIN_STALE_AFTER_S, relay.HEARTBEAT_STALE_S = saved_relay
            server._LAYOUT_CACHE.clear()
        test.addCleanup(restore)

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), server.Handler)
        self.base = f"http://127.0.0.1:{self.httpd.server_address[1]}"
        test.addCleanup(self.httpd.server_close)
        test.addCleanup(self.httpd.shutdown)

        self.seconds_per_work_minute = seconds_per_work_minute
        self.fleet: Optional[TickingFleet] = None
        self.tasks: Optional[LiveTaskService] = None

        base_overrides = {
            "isaac": {"available": False, "reason": "isaac_not_installed"},
            "lightweight": {"available": True, "version": "bundled", "argv": [
                sys.executable, "-m", "harvest_integrations.simulators.runner",
                "--engine", "lightweight", "--url", self.base,
                "--speed-mps", str(speed_mps)]},
        }
        base_overrides.update(overrides or {})
        self.engines = EngineRegistry(ROOT, dashboard_url=self.base, gpu_check=lambda: False,
                                      overrides=base_overrides, cache_s=0.0)
        self.manager = SimulatorManager(
            ROOT, run_dir=self.run_dir, preview_dir=self.preview_dir, engines=self.engines,
            launch_env={**os.environ, "PYTHONPATH": str(ROOT)},
            default_profile=profile, prepare_plan=prepare_plan,
            known_profiles=known_profiles or tuple(farm_profiles.REGISTRY),
            cleanup_argv=[], log=lambda line: None)
        test.addCleanup(self.manager.stop)
        self.controller: Optional[controller.ControllerServer] = None
        self.start_controller()
        test.addCleanup(self.stop_controller)

        relay.MIN_STALE_AFTER_S = relay.HEARTBEAT_STALE_S = 1.5
        self.relay = relay.PreviewRelay(str(self.preview_dir), poll_s=0.02, max_viewers=4).start()
        test.addCleanup(self.relay.close)
        server._PREVIEW = self.relay
        self.control = service.SimulatorControl(
            configured=True, control_dir=self.control_dir,
            operator_access=access.OperatorAccess(operator_token=TOKEN))
        server._CONTROL = self.control
        server._SIM_STATE = simstate.SimStateStore()
        server._FARM_PROFILE = profile
        server._LAYOUT_CACHE.clear()
        server._FLEET_RUNTIME = None
        server._TASK_SERVICE, server._TASK_SERVICE_ERROR = None, ""
        server._get_fleet_runtime = self._runtime
        server._get_task_service = self._task_service
        test.addCleanup(self._close_services)
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    # -- the fixture fleet and the real task service, rebuilt per profile ------
    def _cfg(self) -> Dict[str, Any]:
        cfg = farm_profiles.apply(load_yaml_with_local(ROOT / "config.yaml"),
                                  server._active_profile())
        tasks = {**((cfg.get("integrations") or {}).get("tasks") or {}),
                 "seconds_per_work_minute": self.seconds_per_work_minute}
        cfg["integrations"] = {**(cfg.get("integrations") or {}), "tasks": tasks}
        return cfg

    def _runtime(self):
        with server._FLEET_LOCK:
            if server._FLEET_RUNTIME is None:
                self.fleet = TickingFleet(self._cfg())
                server._FLEET_RUNTIME = self.fleet
            return server._FLEET_RUNTIME

    def _task_service(self):
        runtime = self._runtime()
        with server._FLEET_LOCK:
            if server._TASK_SERVICE is None:
                self.tasks = LiveTaskService(self._cfg(), runtime, tick_period_s=0.1,
                                             require_simulator=True,
                                             simulator_ready=self.control.day_ready)
                server._TASK_SERVICE = self.tasks
            return server._TASK_SERVICE

    def _close_services(self) -> None:
        if server._TASK_SERVICE is not None and hasattr(server._TASK_SERVICE, "stop"):
            server._TASK_SERVICE.stop()

    # -- controller ------------------------------------------------------------
    def start_controller(self) -> None:
        self.controller = controller.ControllerServer(self.manager, self.control_dir)
        threading.Thread(target=self.controller.serve_forever,
                         kwargs={"poll_interval": 0.05}, daemon=True).start()

    def stop_controller(self) -> None:
        if self.controller is not None:
            self.controller.shutdown()
            self.controller.close()
            self.controller = None

    # -- http, as the page would ------------------------------------------------
    def get(self, path: str) -> Any:
        with urllib.request.urlopen(self.base + path, timeout=10) as response:
            return json.loads(response.read().decode())

    def post(self, path: str, body: Dict[str, Any], csrf: Optional[str] = None):
        csrf = csrf if csrf is not None else self.get("/api/simulator/status")["csrf"]
        request = urllib.request.Request(
            self.base + path, data=json.dumps(body).encode(), method="POST",
            headers={"Content-Type": "application/json", "Origin": self.base,
                     "X-HARVEST-CSRF": csrf or ""})
        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                return response.status, json.loads(response.read().decode())
        except urllib.error.HTTPError as error:
            return error.code, json.loads(error.read().decode() or "{}")

    def status(self) -> Dict[str, Any]:
        return self.get("/api/simulator/status")

    def state(self) -> Dict[str, Any]:
        return self.get("/api/simulator/state")

    def wait(self, predicate, timeout: float = 30.0, what: str = "condition"):
        deadline = time.time() + timeout
        last = None
        while time.time() < deadline:
            last = predicate()
            if last:
                return last
            time.sleep(0.1)
        self.test.fail(f"timed out waiting for {what}")

    def wait_live(self, timeout: float = 30.0) -> Dict[str, Any]:
        return self.wait(lambda: (lambda d: d if d["simulator"]["process"] == "running" else None)(
            self.status()), timeout, "the simulation to be live")
