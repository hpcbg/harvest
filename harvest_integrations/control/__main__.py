"""``python3 -m harvest_integrations.control <command>`` -- used by the launcher.

    serve      run the controller (foreground; the launcher detaches it)
    ping       exit 0 when a controller is serving, 1 otherwise
    status     print the simulator's state as JSON
    start      start the managed simulator and wait briefly for an early failure
    stop       stop the managed simulator
    restart    stop, then start
    pid        print the managed simulator's pid (nothing when it is not running)
    quit       stop the controller itself (not the simulator)
    ros <auto|on|off>   switch HARVEST's ROS 2 node; auto = on, unless that would
                   first have to download its image
    mujoco-check   say which Python would run the MuJoCo CPU engine, what was
                   checked and how to repair it (local diagnostic; exit 0 = usable;
                   --local does not ask the running controller)
    mujoco-setup   make MuJoCo CPU usable if it is not: what the launcher runs in
                   the background (control/mujoco_setup.py).  --status prints its
                   state in a few words, --cancel ends one that is running

Every command goes to the running controller when there is one, and otherwise
performs the same operation directly under the same interprocess lock -- so the
launcher and the browser can never start two simulators between them.
"""
from __future__ import annotations

import json
import os
import signal
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from . import client, controller, mujoco_setup
from . import ros as ros_services
from .engines import EngineRegistry
from .manager import REASONS, SimulatorManager, default_control_dir, default_run_dir

#: Farm profile ids the controller accepts.  Mirrors farm/profiles.py; kept as a
#: literal so the controller needs nothing but the standard library to start.
KNOWN_PROFILES = ("pilot6_grid", "pilot6_offgrid_solar", "pilot6_agrivoltaics", "default",
                  "default_cross_tracks")


def build_manager() -> SimulatorManager:
    repo = Path(__file__).resolve().parents[2]
    env = dict(os.environ)
    # Server-defined launch settings.  A browser start has no terminal and no
    # display to rely on, so unless the operator chose a view mode on the
    # launcher's command line the simulator runs headless.
    # An explicit choice -- exported, or in config.local.env -- always wins.
    keys = ("HARVEST_ISAAC_VIEW_MODE", "HARVEST_ISAAC_HEADLESS", "HARVEST_ISAAC_STREAMING")
    try:
        local = (repo / "config.local.env").read_text(encoding="utf-8")
    except OSError:
        local = ""
    chosen = any(env.get(key) for key in keys) or any(
        line.split("=", 1)[0].strip() in keys for line in local.splitlines())
    if not chosen:
        env["HARVEST_ISAAC_VIEW_MODE"] = "none"
    plan = None
    if os.environ.get("HARVEST_CONTROL_PREPARE") == "device-sim":
        def plan(engine: str, profile: str) -> List[List[str]]:
            # A new farm day: the device simulator holds the farm clock, the
            # batteries and the energy model, so it is recreated -- with the
            # chosen farm profile (HARVEST_FARM_PROFILE, set by the manager) --
            # together with the engine that acts on it.  Only Isaac Sim needs a
            # ROS 2 bridge of its own; the CPU engines never start it (ros.py).
            return [["docker", "compose", "--profile", "devices", "up", "-d",
                     "--force-recreate", "--no-deps", "farm-sim"],
                    *ros_services.RosTelemetry.plan(engine)]
    profile = os.environ.get("HARVEST_FARM_PROFILE", "").strip()
    if profile not in KNOWN_PROFILES:
        profile = "default"
    # Where the CPU engines reach the dashboard: the address Docker published
    # it on (loopback unless the operator chose otherwise).
    bind = os.environ.get("HARVEST_BIND_ADDRESS", "").strip()
    host = bind if bind and bind not in ("0.0.0.0", "::", "[::]") else "127.0.0.1"
    engines = EngineRegistry(
        repo, env=env,
        mujoco_setup_state=lambda: mujoco_setup.read_state(default_run_dir(), repo),
        dashboard_url=f"http://{host}:{os.environ.get('HARVEST_PORT', '8765')}")
    manager = SimulatorManager(repo, launch_env=env, engines=engines, prepare_plan=plan,
                               default_profile=profile, known_profiles=KNOWN_PROFILES)
    if plan is not None:
        manager.ros = ros_services.RosTelemetry(repo, manager.run_dir, env, manager.isaac_active)
    return manager


def _via_controller(operation: str, args: Optional[Dict[str, Any]] = None,
                    timeout: float = 5.0) -> Optional[Dict[str, Any]]:
    try:
        return client.request(operation, args, path=client.socket_path(
            default_control_dir()), timeout=timeout)
    except client.ControllerUnavailable:
        return None


def _status() -> Dict[str, Any]:
    reply = _via_controller("status")
    return reply["status"] if reply and reply.get("ok") else build_manager().status()


def _start(restart: bool, engine: Optional[str] = "isaac") -> int:
    # From the command line this is the legacy "start Isaac Sim now" path, so
    # the engine is named; a restart keeps whatever is running.
    args: Dict[str, Any] = {"restart": True} if restart else {"engine": engine}
    reply = _via_controller("start", args, timeout=45.0)
    if reply is None:
        reply = build_manager().start(restart=restart, wait=True,
                                      engine=None if restart else engine)
    if reply.get("reason") == "external_simulator":
        print("A simulator that HARVEST did not start is already running; "
              "leaving it alone.")
        return 0
    if reply.get("duplicate") and not reply.get("accepted"):
        print("Isaac Sim is already running or starting; leaving it alone.")
        return 0
    # Long enough to fail LOUDLY (no Isaac install, bad settings, a busy port)
    # rather than report a process that is already gone.
    deadline, status = time.time() + 8.0, reply.get("status") or {}
    while time.time() < deadline:
        status = _status()
        if status.get("process") == "failed":
            break
        time.sleep(0.5)
    if status.get("process") == "failed":
        message, action, _ = REASONS.get(status.get("reason"), REASONS["launch_error"])
        print(f"Isaac Sim did not start: {message}", file=sys.stderr)
        print(f"  {action}", file=sys.stderr)
        return 1
    print("Isaac Sim is starting on the host.")
    print("  NOTE: the first launch compiles shaders and can take a few minutes.")
    print("        The dashboard's Live Farm tab shows each stage as it happens.")
    return 0


def _ros(wish: str) -> int:
    """What the launcher asks for: on, off, or on if that needs no download.
    Prints one short line for its summary."""
    if wish not in ("auto", "on", "off"):
        print(f"HARVEST_ROS must be auto, on or off, not {wish!r}", file=sys.stderr)
        return 2
    if wish == "auto" and not ros_services.image_present(dict(os.environ)):
        print("off - Diagnostics, Enable ROS 2 (1.5 GB once)")
        return 0
    enabled = wish != "off"
    reply = _via_controller("ros", {"enabled": enabled})
    if not reply or not reply.get("accepted"):
        print("off - " + ("no controller" if not reply else "not available in this mode"))
        return 0 if not enabled else 1
    print("starting - see the Diagnostics tab" if enabled else "off - Diagnostics, Enable ROS 2")
    return 0


def main(argv: Optional[List[str]] = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    command = argv[0] if argv else "status"
    if command == "serve":
        manager = build_manager()
        if manager.ros is not None and manager.ros.wanted:
            manager.ros.converge()                  # a controller that was restarted
        return controller.serve(manager)
    if command == "ping":
        return 0 if _via_controller("ping", timeout=1.0) else 1
    if command == "status":
        print(json.dumps(_status(), indent=2))
        return 0
    if command == "pid":
        record = build_manager().record()
        if record:
            print(record["pid"])
        return 0
    if command == "start":
        return _start(restart=False)
    if command == "restart":
        return _start(restart=True)
    if command == "stop":
        reply = _via_controller("stop", timeout=40.0) or build_manager().stop()
        print("The simulation stopped." if reply.get("stopped")
              else "No simulation was running (nothing HARVEST started).")
        return 0
    if command == "ros":
        return _ros(argv[1] if len(argv) > 1 else "auto")
    if command == "mujoco-check":
        from . import mujoco_env
        code, text = mujoco_env.describe(Path(__file__).resolve().parents[2])
        print(text)
        serving = None if "--local" in argv else _via_controller("choices", timeout=5.0)
        if serving and serving.get("ok"):
            seen = next((e for e in serving.get("engines", []) if e.get("id") == "mujoco"), {})
            print(f"\nThe running controller currently reports MuJoCo as "
                  f"{'available' if seen.get('available') else 'unavailable'}"
                  + ("" if seen.get("available") == (code == 0) else
                     " -- it differs from this check: choose Recheck availability in "
                     "Live Farm, or restart HARVEST if HARVEST_MUJOCO_PYTHON changed."))
        return code
    if command == "mujoco-setup":
        repo = Path(__file__).resolve().parents[2]
        if "--status" in argv:
            print(mujoco_setup.summary(default_run_dir(), repo, wait_s=2.0))
            return 0
        if "--cancel" in argv:
            if mujoco_setup.cancel(default_run_dir(), repo):
                print("The background MuJoCo setup was ended; the next launch continues it.")
            return 0
        return mujoco_setup.run(repo, default_run_dir())
    if command == "quit":
        pid_file = default_control_dir() / "controller.pid"
        try:
            pid = int(pid_file.read_text().strip())
        except (OSError, ValueError):
            return 0
        ping = _via_controller("ping")
        if ping and ping.get("pid") == pid:             # it IS the controller
            os.kill(pid, signal.SIGTERM)
            for _ in range(50):
                if _via_controller("ping", timeout=0.5) is None:
                    break
                time.sleep(0.1)
        return 0
    print(__doc__, file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main())
