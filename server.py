"""
HARVEST local server
====================
Serves dashboard.html and exposes a /simulate endpoint that runs
the real Python simulation engine without any external API calls.

Usage:
    python server.py

Then open http://localhost:8765 in your browser.
"""

from __future__ import annotations

import copy
import json
import os
import shutil
import signal
import sys
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

# ── Import the simulation engine from the same directory ──────────────────────
try:
    from main import Simulator, ScenarioDef, load_yaml, load_yaml_with_local
except ImportError as exc:
    sys.exit(
        f"Could not import main.py: {exc}\n"
        "Make sure server.py is in the same folder as main.py, "
        "task_generator.py, and config.yaml."
    )

# ROI engine is optional — the dashboard Operations view works without it.
try:
    from roi import run_roi_analysis, ROIValidationError
    from roi.engine import config_hash
    _ROI_AVAILABLE = True
except ImportError:
    _ROI_AVAILABLE = False

    class ROIValidationError(Exception):
        pass

    def config_hash(cfg):
        return ""

import time
import uuid

# Live fleet integration layer (Modbus/OPC-UA/FIWARE/ROS) is optional -- the
# dashboard and batch simulation work without harvest_integrations.
try:
    from harvest_integrations import codec as fleet_codec
    from harvest_integrations import commands as fleet_commands
    from harvest_integrations.runtime import FleetRuntime
    from harvest_integrations import diagnostics as fleet_diag
    from harvest_integrations import ros_health
    _FLEET_AVAILABLE = True
except ImportError:
    _FLEET_AVAILABLE = False

# ── Run identity, task events and motion summaries (what history hangs on) ───
# Produced here because only the producer knows them: which farm day this is,
# which task changed state between two mirror samples, how far a tractor really
# drove.  Read by the FIWARE sync (GET /api/runs/live), which delivers them to
# the context broker.  Standard library only.
try:
    from harvest_integrations import activity as fleet_activity
    from harvest_integrations.simulators import battery as fleet_battery
    from harvest_integrations import motion as fleet_motion
    from harvest_integrations import runs as fleet_runs
    _RUNS_AVAILABLE = _FLEET_AVAILABLE
except ImportError:
    _RUNS_AVAILABLE = False

# ── FIWARE Analytics: the stored history, read-only (docs/analytics.md) ──────
try:
    from harvest_integrations.analytics import http as analytics_http
    _ANALYTICS_AVAILABLE = True
except ImportError:
    _ANALYTICS_AVAILABLE = False

# Known API daemons (fiware-sync, ros2-bridge) tag their requests with an
# X-Harvest-Client header; the diagnostics view reads their last-seen ages.
_CLIENTS = fleet_diag.ClientRegistry() if _FLEET_AVAILABLE else None

# ── Browser preview of the running farm (view-only) ──────────────────────────
# One camera, relayed: the simulator writes its newest JPEG into a private
# runtime directory (harvest_integrations/visualization/frames.py) and ONE
# poller thread here keeps the latest copy for every viewer.  Pure stdlib, no
# Isaac import, and independent of the fleet layer -- the routes answer with an
# honest "unavailable" when nothing is feeding them.
try:
    from harvest_integrations.visualization import access as preview_access
    from harvest_integrations.visualization import relay as preview_relay
    _PREVIEW_AVAILABLE = True
except ImportError:
    _PREVIEW_AVAILABLE = False

# ── Simulator control (Start simulation, camera) ─────────────────────────────
# Configured only by the launcher (HARVEST_SIMULATOR_CONTROL=1).  The server
# never starts anything by itself: a request reaches the host controller only
# from an authorised POST below.  Pure stdlib, no Isaac import.
try:
    from harvest_integrations.control import access as control_access
    from harvest_integrations.control import client as control_client
    from harvest_integrations.control import service as control_service
    from harvest_integrations.visualization import camera as camera_rig
    _CONTROL_AVAILABLE = True
except ImportError:
    _CONTROL_AVAILABLE = False

# ── The shared farm model (layout, profiles) and the live simulation state ───
# Pure standard library (+ pyyaml for the profile overlays).  Optional like the
# rest: without it the page falls back to the camera-only Live Farm.
try:
    from harvest_integrations import farm as farm_model
    from harvest_integrations import simstate
    from harvest_integrations.farm import inventory as farm_inventory
    from harvest_integrations.farm import profiles as farm_profiles
    _FARM_AVAILABLE = True
except ImportError:
    _FARM_AVAILABLE = False

#: One recorder per server process (it survives a change of farm profile) and one
#: odometer per simulator session.
_RUN_RECORDER = None
_RUN_FACTS: Dict[str, Any] = {}          # the static facts of the live configuration
_MOTION = fleet_motion.MotionTracker() if _RUNS_AVAILABLE else None

_CONTROL = None
_ONBOARD_RENEWED = 0.0          # when the native onboard capture's lease was last renewed
_CONTROL_LOCK = threading.Lock()


def _get_control():
    global _CONTROL
    if not _CONTROL_AVAILABLE:
        return None
    with _CONTROL_LOCK:
        if _CONTROL is None:
            _CONTROL = control_service.SimulatorControl.from_env()
        return _CONTROL


# ── The farm profile the LIVE stack runs ─────────────────────────────────────
# One id from farm_profiles.REGISTRY.  It changes the plantation and the energy
# inputs together, for the live fleet, the task day and every viewer.  The
# Operations scenarios never read it: they keep working on the launch config.
_FARM_PROFILE: Optional[str] = None
_FARM_LOCK = threading.RLock()
_LAYOUT_CACHE: Dict[str, Any] = {}
_SIM_STATE = simstate.SimStateStore() if _FARM_AVAILABLE else None


def _active_profile() -> str:
    global _FARM_PROFILE
    if not _FARM_AVAILABLE:
        return "default"
    with _FARM_LOCK:
        if _FARM_PROFILE is None:
            wanted = os.environ.get("HARVEST_FARM_PROFILE", "").strip()
            _FARM_PROFILE = wanted if farm_profiles.known(wanted) else farm_profiles.DEFAULT_PROFILE
        return _FARM_PROFILE


def _profile_config(profile: Optional[str] = None) -> Dict[str, Any]:
    """The launch config with a farm profile merged over it."""
    cfg = load_yaml_with_local(CONFIG_FILE)
    if not _FARM_AVAILABLE:
        return cfg
    return farm_profiles.apply(cfg, profile or _active_profile())


def _farm_layout(profile: Optional[str] = None) -> Dict[str, Any]:
    """The layout of a profile, with its instances and surfaces: static, so it
    is built once per profile and config and served from memory."""
    profile = profile or _active_profile()
    cfg = _profile_config(profile)
    key = f"{profile}:{config_hash(cfg) if _ROI_AVAILABLE else id(cfg)}"
    with _FARM_LOCK:
        cached = _LAYOUT_CACHE.get(profile)
        if cached is not None and cached[0] == key:
            return cached[1]
    layout = farm_model.build_layout(cfg)
    document = dict(layout)
    document["instances"] = {
        asset: [[i["pos"][0], i["pos"][1], i["pos"][2], i["yaw_deg"],
                 i["scale"][0], i["scale"][1], i["scale"][2], i.get("variant", 0)]
                for i in items]
        for asset, items in farm_inventory.instances(layout).items() if items}
    document["surfaces"] = farm_inventory.surfaces(layout)
    document["collision"] = farm_inventory.collision_shapes(layout)
    from harvest_integrations.farm.vehicle import IMPLEMENTS, TRAILER, VEHICLE     # noqa: PLC0415
    from harvest_integrations.farm import sensors as farm_sensors       # noqa: PLC0415
    document["vehicle"] = VEHICLE
    document["implements"] = IMPLEMENTS
    document["trailer"] = TRAILER
    # The onboard camera mounts, with this profile's overrides if it has any.
    document["sensors"] = farm_sensors.manifest(cfg)
    document["tasks_static"] = [
        {"id": str(t.get("id")), "name": t.get("name"), "implement": t.get("implement"),
         "location": [float((t.get("location") or {}).get("x", 0.0)),
                      float((t.get("location") or {}).get("y", 0.0))]}
        for t in cfg.get("tasks") or [] if isinstance(t, dict)]
    document["work_radius_m"] = float(
        ((cfg.get("integrations") or {}).get("tasks") or {}).get("work_radius_m", 6.0))
    with _FARM_LOCK:
        _LAYOUT_CACHE[profile] = (key, document)
    return document


def _set_farm_profile(profile: str) -> bool:
    """Make ``profile`` the live one.  The fleet runtime and the task day are
    rebuilt from it; returns True when something changed."""
    global _FARM_PROFILE, _FLEET_RUNTIME, _TASK_SERVICE, _TASK_SERVICE_ERROR
    if not _FARM_AVAILABLE or not farm_profiles.known(profile):
        return False
    with _FARM_LOCK:
        if _active_profile() == profile:
            return False
        _FARM_PROFILE = profile
    with _FLEET_LOCK:
        old_service, old_runtime = _TASK_SERVICE, _FLEET_RUNTIME
        _TASK_SERVICE, _TASK_SERVICE_ERROR, _FLEET_RUNTIME = None, "", None
    for closing in (getattr(old_service, "stop", None), getattr(old_runtime, "close", None)):
        if callable(closing):
            try:
                closing()
            except Exception:                                # noqa: BLE001
                pass
    if _SIM_STATE is not None:
        _SIM_STATE.clear()
    return True


def _sync_live() -> Optional[Dict[str, Any]]:
    """Follow the controller: adopt the profile of the session it is running.
    Returns the controller's status (None when it cannot be asked)."""
    control = _get_control()
    if control is None or not control.configured:
        return None
    status = control.controller_status().get("status")
    if status and status.get("process") in ("starting", "running") and status.get("managed"):
        profile = status.get("profile")
        if profile:
            _set_farm_profile(profile)
    return status


def _live_sync_loop() -> None:
    while True:
        try:
            _sync_live()
        except Exception:                                    # noqa: BLE001
            pass
        time.sleep(1.0)


#: The newest fleet digest for the farm views: ``(unix time, dict)``.  Read by
#: a background thread, because reading the fleet is device I/O -- it can take
#: many seconds while the device simulator is restarting, and a viewer's state
#: request must never wait on that.
_FLEET_DIGEST: Tuple[float, Optional[Dict[str, Any]]] = (0.0, None)
_FLEET_DIGEST_PERIOD_S = 0.5
_FLEET_DIGEST_THREAD = False


def _read_fleet_digest() -> Optional[Dict[str, Any]]:
    runtime = _get_fleet_runtime()
    snap = fleet_codec.snapshot_to_dict(runtime.snapshot()) if runtime else None
    if not snap:
        return None
    return {
        "grid": snap.get("grid"),
        "tractors": {t["id"]: {"soc_pct": t.get("soc_pct"), "charging": t.get("charging"),
                               "energy_kwh": t.get("energy_kwh"),
                               "energy_use": t.get("energy_use"),
                               "position": t.get("position"),
                               "current_task": t.get("current_task")}
                     for t in snap.get("tractors", [])},
        "chargers": {c["id"]: {"power_kw": c.get("power_kw"),
                               "occupied_by": c.get("occupied_by")}
                     for c in snap.get("chargers", [])},
        # Where a simulated tractor stops for want of charge, and goes on again.
        "battery": {"empty_pct": fleet_battery.EMPTY_PCT,
                    "usable_pct": fleet_battery.USABLE_PCT},
    }


def _fleet_digest_loop() -> None:
    global _FLEET_DIGEST
    while True:
        try:
            digest = _read_fleet_digest()
            if digest is not None:
                _FLEET_DIGEST = (time.time(), digest)
        except Exception:                                    # noqa: BLE001
            pass
        time.sleep(_FLEET_DIGEST_PERIOD_S)


_PREVIEW = None
_PREVIEW_LOCK = threading.Lock()
_PREVIEW_BOUNDARY = "harvestframe"
#: A viewer that cannot take a frame within this long is dropped, so one stuck
#: socket can never hold a handler thread (or a viewer slot) indefinitely.
_PREVIEW_WRITE_TIMEOUT_S = 5.0

#: Locally packaged viewer code and farm assets, by explicit name -> file.
#: An allowlist: no directory is served, and nothing is fetched from a
#: network at run time.
_WEB = {
    "/web/farmview.js": ("web/farmview.js", "application/javascript; charset=utf-8"),
    "/web/farm3d.js": ("web/farm3d.js", "application/javascript; charset=utf-8"),
    "/web/analytics.js": ("web/analytics.js", "application/javascript; charset=utf-8"),
    "/web/diagnostics.js": ("web/diagnostics.js", "application/javascript; charset=utf-8"),
    "/web/stored.js": ("web/stored.js", "application/javascript; charset=utf-8"),
    "/web/vendor/three.module.min.js": ("web/vendor/three.module.min.js",
                                        "application/javascript; charset=utf-8"),
    "/web/vendor/three.core.min.js": ("web/vendor/three.core.min.js",
                                      "application/javascript; charset=utf-8"),
    "/farm-assets/farm_assets.glb": ("harvest_integrations/farm/assets/farm_assets.glb",
                                     "model/gltf-binary"),
    "/farm-assets/manifest.json": ("harvest_integrations/farm/assets/manifest.json",
                                   "application/json; charset=utf-8"),
}


def _get_preview():
    """The preview relay, created (and its poller started) on first use."""
    global _PREVIEW
    if not _PREVIEW_AVAILABLE:
        return None
    with _PREVIEW_LOCK:
        if _PREVIEW is None:
            enabled = os.environ.get(preview_relay.RELAY_ENV, "1").strip() != "0"
            _PREVIEW = preview_relay.PreviewRelay(
                enabled=enabled,
                max_viewers=preview_relay.max_viewers_from_env()).start()
        return _PREVIEW


def _farm_evidence() -> Dict[str, Any]:
    """What is actually running the farm, from runtime evidence only.

    ``mode`` is one of isaac | stand-in | replay | none | unknown.  Nothing here
    starts the fleet runtime or probes a network: it reads the Isaac bridge's
    last pushed status and the telemetry service of a runtime that ALREADY
    exists, so the status route stays cheap and never has side effects.
    """
    sim_kind = None
    sim_connected = False
    sim_state = None
    telemetry_age_s = None
    bridge_seen = False
    native: Dict[str, Any] = {"configured": False, "state": "not_configured"}
    if _CLIENTS is not None:
        info = _CLIENTS.latest("isaac-bridge")
        if info is not None and info["age_s"] <= 20.0:
            bridge_seen = True
            status = info["status"] if isinstance(info["status"], dict) else {}
            sim = status.get("simulator") or {}
            sim_connected = bool(sim.get("connected"))
            if sim_connected:
                sim_kind = str(sim.get("kind") or "") or None
                sim_state = sim.get("state")
                age = sim.get("telemetry_age_s")
                telemetry_age_s = age if isinstance(age, (int, float)) else None
                view = sim.get("visualization") or {}
                if view.get("state") == "serving" and view.get("viewer_url"):
                    native = {
                        "configured": True, "state": "serving",
                        "client": "NVIDIA Isaac Sim WebRTC Streaming Client",
                        "viewer_url": str(view.get("viewer_url")),
                        "signal_port": view.get("signal_port"),
                        "stream_port": view.get("stream_port"),
                        "note": str(view.get("endpoint_note") or "") or None,
                    }
                elif view.get("state") == "failed":
                    native = {"configured": True, "state": "failed"}

    replay = False
    runtime = _FLEET_RUNTIME                     # read, never created here
    service = getattr(runtime, "telemetry", None) if runtime is not None else None
    if service is not None:
        replay = getattr(service, "mode", None) == "replay"

    if sim_connected and sim_kind == "isaac":
        mode = "isaac"
    elif sim_connected and sim_kind == "stub":
        mode = "stand-in"
    elif sim_connected or bridge_seen:
        mode = "unknown"         # a bridge is up; what (if anything) it drives is not known
    elif replay:
        mode = "replay"
    elif _CLIENTS is not None:
        mode = "none"
    else:
        mode = "unknown"
    return {"mode": mode, "simulator_kind": sim_kind, "simulator_state": sim_state,
            "simulator_connected": sim_connected, "bridge_seen": bridge_seen,
            "telemetry_age_s": telemetry_age_s, "telemetry_replay": replay,
            "native": native}


def _visualization_document() -> Dict[str, Any]:
    """``GET /api/visualization``: always a document, never a frame."""
    relay = _get_preview()
    if relay is None:
        preview = {"state": "unavailable", "reason": "no_producer",
                   "message": "No live camera is connected.", "operator_fix": None,
                   "session_id": None, "sequence": None, "age_ms": None,
                   "width": None, "height": None, "source": None,
                   "target_fps": None, "measured_fps": None, "stale_after_ms": None,
                   "viewers": 0, "max_viewers": 0, "transport": "mjpeg"}
    else:
        preview = relay.status()
    evidence = _farm_evidence()
    mode = evidence.pop("mode")
    native = evidence.pop("native")
    # The picture itself is evidence: a fresh frame says who made it.
    if preview["state"] == "live" and preview.get("source") == "isaac" and mode != "stand-in":
        mode = "isaac"
    elif preview["state"] == "live" and preview.get("source") == "fixture":
        mode = "test-fixture"
    return {
        "schema": "harvest-visualization/1.0",
        "mode": mode,
        "preview": preview,
        # Relative on purpose: the page resolves them against wherever it was
        # served from, so a custom port, a remote host or an HTTPS proxy all work.
        "stream_path": "api/visualization/stream.mjpg",
        "snapshot_path": "api/visualization/frame.jpg",
        "native": native,
        "farm": evidence,
    }


# ── Live fleet runtime ────────────────────────────────────────────────────────
# Created lazily on the first /api/fleet request, so plain dashboard usage
# never starts a background fleet; backend comes from integrations.fleet in
# config.yaml (env override HARVEST_FLEET_BACKEND=sim|devices).
_FLEET_RUNTIME = None
_FLEET_LOCK = threading.Lock()


def _get_fleet_runtime():
    global _FLEET_RUNTIME
    if not _FLEET_AVAILABLE:
        return None
    with _FLEET_LOCK:
        if _FLEET_RUNTIME is None:
            cfg = _profile_config()
            _FLEET_RUNTIME = FleetRuntime(cfg)
        return _FLEET_RUNTIME


# ── One command, one effect ───────────────────────────────────────────────────
# What became of every command that came with a name of its own (command_id):
# harvest_integrations/commands.py.  It outlives the runtime, which is replaced
# when another farm is chosen, and with $HARVEST_STATE_DIR also this process.
_COMMAND_LEDGER = None
_COMMAND_LEDGER_LOCK = threading.Lock()


def _get_command_ledger():
    global _COMMAND_LEDGER
    with _COMMAND_LEDGER_LOCK:
        if _COMMAND_LEDGER is None:
            _COMMAND_LEDGER = fleet_commands.ledger_from_env()
        return _COMMAND_LEDGER


def _command_answer(outcome):
    """``(document, HTTP status)`` for what became of a named command."""
    named = {"command_id": outcome.command_id, "state": outcome.state,
             "duplicate": outcome.duplicate}
    result = outcome.result if isinstance(outcome.result, dict) else {}
    if outcome.state == fleet_commands.DONE:
        return {**result, **named}, 200
    if outcome.state == fleet_commands.CONFLICT:
        return {"error": "this command_id was used for another command; nothing was done",
                "accepted": False, **named}, 409
    if outcome.state == fleet_commands.EXECUTING:
        return {"error": "this command is still being carried out; ask again",
                "accepted": False, **named}, 503
    said = result.get("error") or "what this command did is not known"
    if outcome.state == fleet_commands.FAILED and not outcome.duplicate:
        return {"error": f"fleet command failed: {said}", "accepted": False, **named}, 500
    return {"error": said, "accepted": False, **named}, 409


# ── Which farm day is this? ───────────────────────────────────────────────────
def _get_run_recorder(cfg: Dict[str, Any], runtime):
    """The run recorder, told about the configuration now live."""
    global _RUN_RECORDER
    if not _RUNS_AVAILABLE:
        return None
    from harvest_integrations.runtime import source_kind     # noqa: PLC0415
    farm = cfg.get("farm") or {}
    _RUN_FACTS.clear()
    _RUN_FACTS.update(
        farm_id=str(farm.get("id") or (cfg.get("project") or {}).get("name") or "harvest"),
        farm_name=farm.get("name"), profile=_active_profile(),
        backend=getattr(runtime, "backend_name", None), source_kind=source_kind(cfg))
    if _RUN_RECORDER is None:
        _RUN_RECORDER = fleet_runs.RunRecorder(
            fleet_runs.outbox_from_env(), describe=_describe_run,
            closing=lambda: {"motion": _MOTION.document().get("tractors") or {}})
    return _RUN_RECORDER


def _describe_run() -> Dict[str, Any]:
    """Facts of the farm day that starts now: the live configuration, and the
    simulator session that executes it (none: HARVEST's own clock does)."""
    facts = dict(_RUN_FACTS)
    control = _get_control()
    if control is not None and control.configured:
        status = control.controller_status(max_age_s=2.0).get("status")
        expected = simstate.expectation(status) if _FARM_AVAILABLE else None
        if expected:
            facts.update(engine=expected["engine"], session_id=expected["session"])
    elif _SIM_STATE is not None:
        state = _SIM_STATE.document(None, False)
        if state["session"] and not state["stale"]:
            facts.update(engine=state["engine"], session_id=state["session"])
    return facts


def _live_expectation():
    """(expected session, enforce?) for reports and for the state document."""
    control = _get_control()
    if control is None or not control.configured:
        return None, False
    status = control.controller_status(max_age_s=0.5).get("status")
    if status is None:
        # The controller cannot be asked: unknown is not "stopped".  Keep
        # judging by the last session it told us about.
        return getattr(control, "last_expectation", None), True
    expected = simstate.expectation(status)
    control.last_expectation = expected
    return expected, True


def _controller_document() -> Optional[Dict[str, Any]]:
    """The host controller's answer, or None when it cannot be asked."""
    control = _get_control()
    if control is None or not control.configured:
        return None
    document = control.controller_status(max_age_s=2.0)
    return document if document.get("reachable") else None


def _ros_document() -> Optional[Dict[str, Any]]:
    """The state of the ROS 2 integration (harvest_integrations/ros_health.py):
    what was asked for, what is published, and what is known to arrive."""
    if _CLIENTS is None:
        return None
    motion = None
    if _SIM_STATE is not None:
        try:
            motion = _SIM_STATE.document(*_live_expectation())
        except Exception:                                    # noqa: BLE001
            motion = None
    return ros_health.document(_CLIENTS, _controller_document(), motion)


def _with_run(read) -> Dict[str, Any]:
    """``read()``'s document with the identity of the run it belongs to.  Asked
    before and after: a reading taken across a change of run, or of the
    simulator session that executes it, belongs to none."""
    before = _RUN_RECORDER.identity() if _RUN_RECORDER is not None else None
    document = read()
    after = _RUN_RECORDER.identity() if _RUN_RECORDER is not None else None
    if after and before and after["run_id"] == before["run_id"] \
            and after.get("session_id") == before.get("session_id"):
        # Held at either end counts as held: nothing measured then is the day's.
        held = "held" in (before["state"], after["state"])
        run = {**after, "state": "held" if held else after["state"]}
        if "grid" in document:
            # The farm minute of THIS reading, from the meter that was read with
            # it.  A meter that did not answer has no current clock to offer.
            meter = (document.get("observed") or {}).get("grid") or {}
            run["farm_min"] = (_RUN_RECORDER.farm_minute(document["grid"].get("clock_min"))
                               if meter.get("reachable", True) else None)
        document["run"] = run
    else:
        document["run"] = None
    return document


#: The largest body POST /api/charging reads (every setting at once is < 1 kB).
CHARGING_MAX_BODY_BYTES = 4096

# ── Live task service ─────────────────────────────────────────────────────────
# HARVEST's task layer for the live stack: it reuses main.build_simulation_config
# to CREATE the tasks and main.Scheduler to ASSIGN them, and turns the physical
# simulator's reports into task-phase transitions.  Created lazily with the fleet
# runtime it drives, and reported as unavailable rather than faked when the
# simulation module cannot be imported (the host numpy/matplotlib quirk).
_TASK_SERVICE = None
_TASK_SERVICE_ERROR = ""


def _add_intents(motion, service, run) -> None:
    """What each tractor is meant to be doing joins its motion summary
    (harvest_integrations/intent.py): ``intent``, ``wait_reason`` and, only
    where HARVEST itself has set an end to a wait, ``wait_until_min`` on the
    farm day's own clock.  A summary without it stays as it is."""
    rows = (motion or {}).get("tractors") or {}
    if not rows:
        return
    try:
        intents = service.intents()
    except Exception:                                   # noqa: BLE001 - never the motion's harm
        return
    farm_min = (run or {}).get("farm_min")
    for tractor_id, row in rows.items():
        given = intents.get(tractor_id)
        if not given:
            continue
        row["intent"], row["wait_reason"] = given["intent"], given["wait_reason"]
        left = given.get("wait_left_min")
        if left is not None and isinstance(farm_min, (int, float)):
            row["wait_until_min"] = round(float(farm_min) + float(left), 2)


def _get_task_service():
    global _TASK_SERVICE, _TASK_SERVICE_ERROR
    if not _FLEET_AVAILABLE:
        return None
    runtime = _get_fleet_runtime()
    if runtime is None:
        return None
    with _FLEET_LOCK:
        if _TASK_SERVICE is None and not _TASK_SERVICE_ERROR:
            try:
                from harvest_integrations.tasks import LiveTaskService
                cfg = _profile_config()
                control = _get_control()
                recorder = _get_run_recorder(cfg, runtime)
                activity = None
                if recorder is not None:
                    # What the tractors really do, for their simulated batteries.
                    activity = fleet_activity.ActivityLedger(_MOTION)
                    runtime.follow_activity(activity)
                if control is not None and control.configured:
                    # This launch offers "Start simulation": the farm day waits
                    # for the simulator instead of running on the clock.
                    _TASK_SERVICE = LiveTaskService(
                        cfg, runtime, require_simulator=True,
                        simulator_ready=control.day_ready, recorder=recorder,
                        activity=activity)
                else:
                    _TASK_SERVICE = LiveTaskService(cfg, runtime, recorder=recorder,
                                                    activity=activity)
            except Exception as exc:                       # noqa: BLE001
                _TASK_SERVICE_ERROR = f"{type(exc).__name__}: {exc}"
                _TASK_SERVICE = None
        return _TASK_SERVICE

# ── Telemetry analysis cache ──────────────────────────────────────────────────
# The calibration summary of the configured telemetry source's history.  One
# pass over the mission (a second or two) is enough; it never changes while
# the source does not, so it is computed on first request and kept.
_TELEMETRY_ANALYSIS: Dict[str, Any] = {}


def _telemetry_analysis(runtime) -> Dict[str, Any]:
    service = getattr(runtime, "telemetry", None)
    if service is None:
        return {"state": "inactive", "error": "no telemetry source configured"}
    with _FLEET_LOCK:
        if "result" not in _TELEMETRY_ANALYSIS:
            from harvest_integrations.telemetry.analysis import MissionAnalysis
            cfg = load_yaml_with_local(CONFIG_FILE)
            model = (cfg.get("tractors") or {}).get("model") or {}
            analysis = MissionAnalysis(service.source.history(), harvest_model=model)
            _TELEMETRY_ANALYSIS["result"] = {
                "state": "ok", "source": service.source.describe(), **analysis.run()}
        return _TELEMETRY_ANALYSIS["result"]


# ── Mission KPIs / model validation cache ─────────────────────────────────────
# The KPI document (harvest_integrations/telemetry/kpi.py) of the configured
# telemetry source.  When no source is running but the configured Zetrack
# export exists, the file is analysed OFFLINE through the same
# TelemetrySource.history() call -- labelled as such -- so the mission KPIs
# are visible without starting a replay.  Cached per (source, config mtime);
# ?refresh=1 recomputes.
_TELEMETRY_KPIS: Dict[str, Any] = {}
_KPI_LOCK = threading.Lock()      # own lock: a first computation must not stall the fleet API


def _kpi_source(runtime):
    """(TelemetrySource, mode) for the KPI view, or (None, reason)."""
    service = getattr(runtime, "telemetry", None) if runtime is not None else None
    if service is not None:
        return service.source, service.mode
    if runtime is not None and getattr(runtime, "telemetry_error", ""):
        return None, f"telemetry source failed: {runtime.telemetry_error}"
    from harvest_integrations.telemetry.service import telemetry_settings
    from harvest_integrations.telemetry.zetrack import CsvTelemetrySource
    cfg = load_yaml_with_local(CONFIG_FILE)
    file = ((telemetry_settings(cfg).get("csv") or {}).get("file"))
    if not file:
        return None, "no telemetry source configured"
    path = Path(str(file))
    if not path.is_absolute():
        path = BASE_DIR / path
    if not path.exists():
        return None, (f"no telemetry source configured and the configured export {file} is not "
                      "present (it is git-ignored; copy the Zetrack CSV there)")
    return CsvTelemetrySource(path), "offline"


def _telemetry_kpis(runtime, refresh: bool = False) -> Dict[str, Any]:
    from harvest_integrations.telemetry.kpi import build_mission_kpis, sha256_file
    from harvest_integrations.telemetry.analysis import MissionAnalysis
    source, mode = _kpi_source(runtime)
    if source is None:
        return {"state": "failed" if mode.startswith("telemetry source failed") else "inactive",
                "error": mode}
    info = source.describe()
    cfg_mtime = CONFIG_FILE.stat().st_mtime if CONFIG_FILE.exists() else None
    key = f"{info.get('kind')}|{info.get('file')}|{cfg_mtime}"
    with _KPI_LOCK:
        if refresh or _TELEMETRY_KPIS.get("key") != key:
            cfg = load_yaml_with_local(CONFIG_FILE)
            model = (cfg.get("tractors") or {}).get("model") or {}
            messages = list(source.history())
            info = source.describe()
            src = {"kind": info.get("kind"), "mode": mode, "messages": len(messages),
                   "file": Path(info["file"]).name if info.get("file") else None,
                   "sha256": sha256_file(info["file"]) if info.get("file") else None,
                   "first_timestamp": info.get("first_timestamp"),
                   "last_timestamp": info.get("last_timestamp")}
            doc = build_mission_kpis(MissionAnalysis(messages, harvest_model=model).run(), model,
                                     source=src, config_file=CONFIG_FILE.name)
            doc["mode"] = mode
            _TELEMETRY_KPIS.clear()
            _TELEMETRY_KPIS.update({"key": key, "doc": doc})
        return _TELEMETRY_KPIS["doc"]


# ── Operations-run store ──────────────────────────────────────────────────────
# Single-user local dashboard: retaining only the latest successful Operations run
# in memory is sufficient.  ROI must be based strictly on this run.
_LAST_OPS_RUN: Dict[str, Any] = {}
_OPS_RUN_TTL_SECONDS = 6 * 3600   # expire after 6 hours of inactivity


def _store_ops_run(params, scenario_defs, cfg, results) -> Dict[str, str]:
    """Record the latest successful Operations run and return its identifier."""
    run_id = uuid.uuid4().hex[:12]
    timestamp = time.strftime("%Y-%m-%d %H:%M:%S")
    one_day = {}
    for sd, res in zip(scenario_defs, results):
        sid = sd.get("id") or sd.get("name") or sd.get("label")
        one_day[sid] = {
            "completed_tasks": res.get("completed_tasks"),
            "total_tasks": res.get("total_tasks"),
            "total_cost_eur": res.get("total_cost_eur"),
            "task_completion_pct": res.get("task_completion_pct"),
        }
    _LAST_OPS_RUN.clear()
    _LAST_OPS_RUN.update({
        "run_id": run_id,
        "timestamp": timestamp,
        "created_at": time.time(),
        "params": params,
        "scenarios": scenario_defs,
        "cfg": cfg,
        "hash": config_hash(cfg),
        "one_day": one_day,
    })
    return {"operations_run_id": run_id, "operations_timestamp": timestamp}


def _get_ops_run(run_id: str):
    run = _LAST_OPS_RUN.get("run_id")
    if not run or run != run_id:
        return None
    if (time.time() - _LAST_OPS_RUN.get("created_at", 0)) > _OPS_RUN_TTL_SECONDS:
        return None
    return _LAST_OPS_RUN

BASE_DIR   = Path(__file__).parent
CONFIG_FILE = BASE_DIR / "config.yaml"
DASHBOARD   = BASE_DIR / "dashboard.html"

# ── Helpers ───────────────────────────────────────────────────────────────────

def build_config_override(base: Dict[str, Any], params: Dict[str, Any]) -> Dict[str, Any]:
    """
    Deep-copy base config and apply UI parameter overrides.
    params keys mirror the slider ids in dashboard.html.
    """
    cfg = copy.deepcopy(base)

    # Grid
    if "grid_kw" in params:
        cfg["grid"]["max_power_kw"] = float(params["grid_kw"])

    # PV
    if "farm_pv_kw" in params:
        cfg["pv"]["farm_fixed_peak_kw"] = float(params["farm_pv_kw"])
    if "panel_w" in params:
        cfg["tractor_pv"]["panel_peak_w"] = float(params["panel_w"])

    # Fleet – rebuild fleet list preserving structure
    if "tractors" in params:
        n = int(params["tractors"])
        base_fleet = base["tractors"]["fleet"]
        new_fleet = []
        for i in range(n):
            if i < len(base_fleet):
                entry = copy.deepcopy(base_fleet[i])
            else:
                # Clone last tractor, give it a new id and shifted position
                entry = copy.deepcopy(base_fleet[-1])
                entry["id"] = f"tractor_{i+1}"
                entry["initial_location"] = {
                    "x": 50 + i * 10,
                    "y": 50,
                }
                entry["initial_soc_percent"] = 70
            new_fleet.append(entry)
        cfg["tractors"]["fleet"] = new_fleet

    if "chargers" in params or "charger_kw" in params:
        n_ch   = int(params.get("chargers", len(base["charging"]["stations"])))
        ch_kw  = float(params.get("charger_kw", base["charging"]["stations"][0]["max_power_kw"]))
        base_stations = base["charging"]["stations"]
        new_stations = []
        for i in range(n_ch):
            if i < len(base_stations):
                entry = copy.deepcopy(base_stations[i])
            else:
                entry = {
                    "id": f"charger_{i+1}",
                    "location": {"x": 40 + i * 5, "y": 40},
                    "max_power_kw": ch_kw,
                }
            entry["max_power_kw"] = ch_kw
            new_stations.append(entry)
        cfg["charging"]["stations"] = new_stations

    if "battery_kwh" in params:
        cfg["tractors"]["model"]["battery_capacity_kwh"] = float(params["battery_kwh"])
        # Keep swappable at 50 % of total
        cfg["tractors"]["model"]["swappable_capacity_kwh"] = round(float(params["battery_kwh"]) * 0.5, 1)

    # Tasks
    if "num_tasks" in params:
        cfg["task_generation"]["num_tasks"] = int(params["num_tasks"])
    if "seed" in params:
        cfg["task_generation"]["seed"] = int(params["seed"])

    # Always use generated mode when called from dashboard
    cfg["task_generation"]["mode"] = "generated"

    return cfg


def run_scenarios(
    cfg: Dict[str, Any],
    scenario_defs: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """Run requested scenarios and return list of summary dicts."""
    results = []
    for sd in scenario_defs:
        sdef = ScenarioDef(
            name=sd.get("name") or sd.get("label") or sd.get("id", "scenario"),
            charging_strategy=sd["charging_strategy"],
            tractor_pv_enabled=bool(sd.get("tractor_pv_enabled", False)),
            load_shedding=bool(sd.get("load_shedding", False)),
            use_marl=bool(sd.get("use_marl", False)),
        )
        sim = Simulator(cfg, sdef)
        sim.run()
        summary = sim.summarize()
        summary["tractor_pv"]    = bool(summary["tractor_pv"])
        summary["load_shedding"] = bool(summary["load_shedding"])

        # Include per-task status for live task table in dashboard
        task_df = sim.task_schedule_dataframe()
        task_rows = []
        for _, row in task_df.iterrows():
            task_rows.append({
                "task_id":              str(row["task_id"]),
                "name":                 str(row["name"]),
                "priority":             str(row["priority"]),
                "phase":                str(row["phase"]),
                "status_label":         str(row["status_label"]),
                "progress_pct":         float(row["progress_pct"]),
                "transit_progress_pct": float(row["transit_progress_pct"]),
                "is_delayed":           bool(row["is_delayed"]),
                "delay_reason":         str(row["delay_reason"]),
                "interruption_count":   int(row["interruption_count"]),
                "assigned_tractor":     str(row["assigned_tractor"]) if row["assigned_tractor"] else None,
                "earliest_start":       str(row["earliest_start"])[:16],
                "latest_finish":        str(row["latest_finish"])[:16],
                "duration_minutes":     int(row["duration_minutes"]),
                "uses_pto":             bool(row["uses_pto"]),
            })
        summary["tasks"] = task_rows
        results.append(summary)
    return results


# ── Request handler ───────────────────────────────────────────────────────────

class Handler(BaseHTTPRequestHandler):

    def log_message(self, fmt, *args):  # silence default access log spam
        pass

    def handle(self):
        # A browser that leaves a page aborts its requests; that is routine
        # (Live Farm does it on every tab change) and not worth a traceback.
        try:
            super().handle()
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            self.close_connection = True

    def _send_json(self, data: Any, status: int = 200) -> None:
        body = json.dumps(data, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        self.wfile.write(body)

    def _send_private_json(self, data: Any, status: int = 200,
                           extra_headers: tuple = ()) -> None:
        """JSON for the page itself and for HARVEST's own services: never
        cached, and no cross-origin permission."""
        body = json.dumps(data, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Cross-Origin-Resource-Policy", "same-origin")
        for name, value in extra_headers:
            self.send_header(name, value)
        self.end_headers()
        self.wfile.write(body)

    def _send_download(self, body: str, mime: str, filename: str) -> None:
        data = body.encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Content-Disposition", f'attachment; filename="{filename}"')
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        self.wfile.write(data)

    def _send_file(self, path: Path, mime: str) -> None:
        data = path.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.end_headers()
        self.wfile.write(data)

    def _send_dashboard(self) -> None:
        """The page, told which view to open first.  With simulator control
        configured (the canonical launch) that is Live Farm; a deep link in the
        URL still wins, in the page."""
        html = DASHBOARD.read_text(encoding="utf-8")
        control = _get_control()
        if control is not None and control.configured:
            html = html.replace('<meta name="harvest-landing" content="ops">',
                                '<meta name="harvest-landing" content="live">', 1)
        data = html.encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        self.wfile.write(data)

    # ── Simulator control (same-origin; mutations need an operator) ──────────
    def _simulator_reply(self, status: int, document: Dict[str, Any],
                         extra_headers: tuple = ()) -> None:
        body = json.dumps(document).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        for name, value in preview_access.RESPONSE_HEADERS:
            self.send_header(name, value)          # no-store, CORP, nosniff; NO CORS
        for name, value in extra_headers:
            self.send_header(name, value)
        self.end_headers()
        self.wfile.write(body)

    # ── The farm model and the live state (read-only) ────────────────────────
    def _query(self) -> Dict[str, str]:
        from urllib.parse import parse_qs, urlsplit          # noqa: PLC0415
        return {k: v[-1] for k, v in parse_qs(urlsplit(self.path).query).items()}

    def _requested_profile(self) -> Optional[str]:
        """``?profile=<id>`` if it names a known profile, the live one for
        ``active`` or nothing; None (-> 400) for anything else."""
        wanted = self._query().get("profile", "active")
        if wanted in ("", "active"):
            return _active_profile()
        return wanted if farm_profiles.known(wanted) else None

    def _handle_farm_layout(self) -> None:
        """GET /api/farm/layout[?profile=id] -- the plantation, once.  Static
        for a profile, so viewers fetch it once and cache it by fingerprint."""
        if not _FARM_AVAILABLE:
            self._send_json({"error": "farm model not available"}, 501)
            return
        profile = self._requested_profile()
        if profile is None:
            self._send_json({"error": "unknown profile"}, 400)
            return
        try:
            self._send_json(_farm_layout(profile))
        except Exception as exc:                             # noqa: BLE001
            self._send_json({"error": f"farm layout failed: {type(exc).__name__}"}, 500)

    def _handle_farm_profiles(self) -> None:
        if not _FARM_AVAILABLE:
            self._send_json({"error": "farm model not available"}, 501)
            return
        rows = []
        for row in farm_profiles.listing():
            try:
                energy = _farm_layout(row["id"])["energy"]
            except Exception:                                # noqa: BLE001
                energy = None
            rows.append({**row, "energy": energy})
        self._send_json({"active": _active_profile(),
                         "preferred": farm_profiles.PREFERRED_PROFILE, "profiles": rows})

    def _handle_simulator_state(self) -> None:
        """GET /api/simulator/state -- time-stamped, numbered dynamic state.

        Poses come from the engine of the current session only; the fleet and
        task digests are HARVEST's own.  Read-only, same-origin like the rest.
        """
        if not _FARM_AVAILABLE or _SIM_STATE is None:
            self._send_json({"error": "farm model not available"}, 501)
            return
        if _PREVIEW_AVAILABLE and not preview_access.same_origin_request(
                self.headers, preview_access.allowed_origins_from_env()):
            self._simulator_reply(403, {"error": "cross_origin"})
            return
        expected, enforce = _live_expectation()
        document = _SIM_STATE.document(expected, enforce)
        document["profile"] = _active_profile()
        # The fleet digest is the newest one the background reader got: this
        # request never touches a device.  Its age is reported, not hidden.
        stamp, digest = _FLEET_DIGEST
        if digest is None and not _FLEET_DIGEST_THREAD:
            try:                                             # no reader (tests, tools): read once
                digest, stamp = _read_fleet_digest(), time.time()
            except Exception:                                # noqa: BLE001
                digest = None
        if digest:
            document["fleet"] = dict(digest, age_s=round(max(0.0, time.time() - stamp), 2))
        try:
            service = _get_task_service()
            tasks = service.document() if service is not None else None
        except Exception:                                    # noqa: BLE001
            tasks = None
        if tasks:
            document["tasks"] = {
                "clock": tasks.get("clock"), "held": tasks.get("held"),
                "execution": tasks.get("execution"), "counts": tasks.get("counts"),
                "day_serial": tasks.get("day_serial"),
                "rows": [{k: row.get(k) for k in (
                    "id", "name", "state", "location", "assigned_tractor", "progress_pct",
                    "transit_progress_pct", "deadline", "priority", "completed_by")}
                    for row in tasks.get("tasks", [])],
            }
        self._simulator_reply(200, document)

    def _simulator_document(self, control) -> Dict[str, Any]:
        try:
            _sync_live()
        except Exception:                                    # noqa: BLE001
            pass
        preview = tasks = None
        try:
            preview = _visualization_document()
        except Exception:                                    # noqa: BLE001
            preview = None
        if control.configured:
            try:
                service = _get_task_service()
                tasks = service.document() if service is not None else None
            except Exception:                                # noqa: BLE001
                tasks = None
        document = control.document(self.headers, self.client_address[0],
                                    preview=preview, tasks=tasks)
        if _FARM_AVAILABLE:
            document["farm"] = {"active_profile": _active_profile(),
                                "preferred_profile": farm_profiles.PREFERRED_PROFILE,
                                "profiles": farm_profiles.listing()}
        return document

    def _handle_simulator_status(self) -> None:
        """GET /api/simulator/status -- read-only; changes nothing, ever."""
        control = _get_control()
        if control is None or not _PREVIEW_AVAILABLE:
            self._send_json({"error": "simulator control not available"}, 501)
            return
        if not preview_access.same_origin_request(
                self.headers, preview_access.allowed_origins_from_env()):
            self._simulator_reply(403, {"error": "cross_origin"})
            return
        try:
            self._simulator_reply(200, self._simulator_document(control))
        except Exception:                                    # noqa: BLE001
            self._simulator_reply(500, {"error": "simulator status failed"})

    def _handle_simulator_post(self, path: str) -> None:
        """POST /api/simulator/{start,restart-day,camera,session}.

        Checked in this order, each with its own answer: route, body size,
        origin + content type (+ operator and CSRF token for anything but
        signing in), rate, then the body itself.  Nothing is sent to the host
        controller until all of them pass.
        """
        control = _get_control()
        action = path[len("/api/simulator/"):]
        if control is None or action not in ("start", "stop", "restart-day", "camera",
                                             "session", "recheck", "onboard", "ros",
                                             "charging"):
            self._simulator_reply(404, {"error": "unknown endpoint"})
            return
        peer = self.client_address[0]
        try:
            length = int(self.headers.get("Content-Length", ""))
        except ValueError:
            self._simulator_reply(411, {"error": "length_required"})
            return
        if length < 0 or length > control_access.MAX_BODY_BYTES:
            self._simulator_reply(413, {"error": "too_large"})
            return
        if not control.configured:
            self._simulator_reply(409, {"error": "not_configured",
                                        "message": control_service.CONTROL_REASONS["not_configured"]})
            return
        origins = preview_access.allowed_origins_from_env()
        if action == "session":
            refused = None
            if not control_access.same_origin_mutation(self.headers, origins):
                refused = (403, "cross_origin")
            elif (self.headers.get("Content-Type") or "").split(";")[0].strip().lower() \
                    != "application/json":
                refused = (415, "content_type")
        else:
            refused = control.access.check_mutation(self.headers, peer, origins)
        if refused is not None:
            messages = {
                "cross_origin": "This request did not come from the HARVEST dashboard.",
                "content_type": "Send JSON (Content-Type: application/json).",
                "operator_required": "Only an operator can start the simulation, move the shared "
                                     "camera or switch ROS 2.",
                "csrf": "The page is out of date. Reload it and try again.",
            }
            self._simulator_reply(refused[0], {"error": refused[1],
                                               "message": messages[refused[1]]})
            return
        bucket = {"session": "session", "camera": "camera", "onboard": "camera",
                  "recheck": "recheck", "ros": "ros",
                  "charging": "charging"}.get(action, "start")
        if action == "camera" and isinstance(self.headers.get("X-HARVEST-Gesture"), str):
            bucket = "camera"
        if not control.access.limiter.allow(peer, bucket):
            self._simulator_reply(429, {"error": "rate_limited",
                                        "message": "Too many requests. Wait a moment."},
                                  (("Retry-After", "2"),))
            return
        try:
            payload = json.loads(self.rfile.read(length).decode("utf-8")) if length else None
        except (ValueError, UnicodeDecodeError):
            payload = None
        if not isinstance(payload, dict):
            self._simulator_reply(400, {"error": "bad_request",
                                        "message": "Send a JSON object."})
            return

        if action == "session":
            if set(payload) != {"token"}:
                self._simulator_reply(400, {"error": "bad_request"})
                return
            session_id = control.access.sign_in(payload.get("token"))
            if session_id is None:
                self._simulator_reply(403, {"error": "sign_in_failed",
                                            "message": "That operator token is not correct."})
                return
            self._simulator_reply(200, {"ok": True, "role": control_access.ROLE_OPERATOR},
                                  (("Set-Cookie", control.access.cookie(session_id)),))
            return

        try:
            if action == "camera":
                try:
                    operation = camera_rig.validate_operation(payload)
                except camera_rig.CameraError as exc:
                    self._simulator_reply(422, {"accepted": False, "error": exc.reason,
                                                "message": str(exc)})
                    return
                reply = control.camera(operation)
                if reply.get("accepted"):
                    self._simulator_reply(202, {"accepted": True,
                                                "command_id": reply.get("command_id"),
                                                "session_id": reply.get("session_id")})
                else:
                    reason = reply.get("reason") or "controller_error"
                    self._simulator_reply(
                        409,
                        {"accepted": False, "error": reason,
                         "message": reply.get("message"),
                         "next_action": reply.get("next_action"),
                         "session_id": reply.get("session_id")})
                return

            if action == "onboard":
                # Native capture of ONE fixed camera mount in Isaac Sim, or its
                # release.  IDs only; the controller checks them against the
                # running scene and the sensor manifest.  A browser can never
                # renew a lease by itself (that is done here, while frames are
                # being fetched).
                ok = isinstance(payload, dict) and isinstance(payload.get("session_id"), str) and (
                    (set(payload) == {"session_id", "release"} and payload["release"] is True)
                    or (set(payload) == {"session_id", "tractor", "mount"}
                        and all(isinstance(payload[k], str) and 0 < len(payload[k]) <= 64
                                for k in ("tractor", "mount"))))
                if not ok:
                    self._simulator_reply(400, {"error": "bad_request",
                                                "message": "Send a session id with a tractor and a mount, or release."})
                    return
                reply = control.onboard(payload)
                if reply.get("accepted"):
                    self._simulator_reply(202, {"accepted": True, "tractor": reply.get("tractor"),
                                                "mount": reply.get("mount"),
                                                "released": bool(reply.get("released"))})
                else:
                    self._simulator_reply(409, {"accepted": False,
                                                "error": reply.get("reason") or "controller_error",
                                                "message": reply.get("message"),
                                                "session_id": reply.get("session_id")})
                return

            if action == "ros":
                # The optional, read-only ROS 2 telemetry.  On or off: which
                # service that is and how it starts is fixed on the host.
                if set(payload) != {"enabled"} or not isinstance(payload["enabled"], bool):
                    self._simulator_reply(400, {"error": "bad_request",
                                                "message": 'Send {"enabled": true} or false.'})
                    return
                reply = control.ros(payload["enabled"])
                if reply.get("accepted"):
                    self._simulator_reply(202, {"accepted": True, "ros": reply.get("ros")})
                else:
                    self._simulator_reply(409, {"accepted": False,
                                                "error": reply.get("reason") or "controller_error",
                                                "message": reply.get("message"),
                                                "next_action": reply.get("next_action")})
                return

            if action == "charging":
                # The charging policy of the farm: its switch, and what an
                # operator asks for one tractor (harvest_integrations/charging.py).
                # Decided in this process; nothing of it goes to the host
                # controller.  The same request without a browser: POST
                # /api/charging.
                service = _get_task_service()
                if service is None:
                    self._simulator_reply(503, {
                        "accepted": False, "error": "task_service_unavailable",
                        "message": "The task service is not running, so there is no "
                                   "charging policy to ask."})
                    return
                answer = service.charging_command(payload)
                if not answer.get("accepted"):
                    answer = {**answer, "error": "refused", "message": answer.get("reason")}
                self._simulator_reply(200 if answer.get("accepted") else 409, answer)
                return

            if action == "recheck":
                # Look again at which engines can run on the host.  Takes no
                # arguments, launches nothing, and is refused during a session.
                if payload != {}:
                    self._simulator_reply(400, {"error": "bad_request", "message": "Send {}."})
                    return
                reply = control.recheck()
                document = self._simulator_document(control)
                document["rechecked"] = bool(reply.get("ok"))
                if not reply.get("ok"):
                    document["refusal"] = {"reason": reply.get("reason"),
                                           "message": reply.get("message")}
                self._simulator_reply(200 if reply.get("ok") else 409, document)
                return

            if action == "stop":
                # Scoped to ONE session: the id the page was looking at must
                # still be the running one, or nothing is stopped.
                if set(payload) != {"session_id"} or not isinstance(payload["session_id"], str) \
                        or not (0 < len(payload["session_id"]) <= 64):
                    self._simulator_reply(400, {"error": "bad_request",
                                                "message": 'Send {"session_id": "<current>"}.'})
                    return
                status = control.controller_status(max_age_s=0.0).get("status") or {}
                if status.get("process") == "external" or not status.get("managed"):
                    reason = "not_managed" if status.get("process") == "external" else "not_running"
                    self._simulator_reply(409, {"accepted": False, "error": reason, "message": (
                        "This simulator was not started by HARVEST. Stop it where it was started."
                        if reason == "not_managed" else "No simulation is running.")})
                    return
                if payload["session_id"] not in (status.get("launch_id"), status.get("session_id")):
                    self._simulator_reply(409, {"accepted": False, "error": "stale_session",
                                                "message": "That session is no longer running."})
                    return
                reply = control.stop(str(status.get("launch_id")))
                document = self._simulator_document(control)
                document["accepted"] = bool(reply.get("stopped"))
                if not reply.get("ok", True):
                    document["refusal"] = {"reason": reply.get("reason"),
                                           "message": reply.get("message")}
                self._simulator_reply(200 if reply.get("stopped") else 409, document)
                return

            # start: {} (the last choice), or an engine and/or a farm profile BY
            # ID from closed lists.  restart-day: a fixed confirmation.
            engine = profile = None
            if action == "start":
                ok = set(payload) <= {"backend", "profile"}
                engine, profile = payload.get("backend"), payload.get("profile")
                if engine is not None and engine not in control_service.ENGINE_CHOICES:
                    ok = False
                if profile is not None and not (_FARM_AVAILABLE and farm_profiles.known(profile)):
                    ok = False
                if not ok:
                    self._simulator_reply(400, {
                        "error": "bad_request",
                        "message": "Send {} or a known backend and profile id."})
                    return
            elif payload != {"confirm": "new_farm_day"}:
                self._simulator_reply(400, {"error": "bad_request",
                                            "message": 'Send {"confirm": "new_farm_day"}.'})
                return
            reply = control.start(restart=(action == "restart-day"), engine=engine,
                                  profile=profile)
            accepted = bool(reply.get("accepted"))
            if accepted:
                # The live stack follows the launch: same profile, new day.
                launched = (reply.get("status") or {}).get("profile")
                if launched:
                    _set_farm_profile(launched)
                # The mission restarts WITH the simulator: a process restart
                # alone would leave yesterday's half-finished schedule in place.
                try:
                    service = _get_task_service()
                    if service is not None:
                        service.begin_day()
                except Exception:                            # noqa: BLE001
                    pass
            document = self._simulator_document(control)
            document["accepted"] = accepted
            document["duplicate"] = bool(reply.get("duplicate"))
            if reply.get("reason"):
                document["refusal"] = {"reason": reply.get("reason"),
                                       "message": reply.get("message"),
                                       "next_action": reply.get("next_action")}
            status = 202 if accepted else (200 if reply.get("duplicate") else 409)
            self._simulator_reply(status, document)
        except control_client.ControllerUnavailable as exc:
            self._simulator_reply(503, {
                "accepted": False, "error": "controller_unreachable",
                "reason": exc.reason,
                "message": control_service.CONTROL_REASONS.get(
                    exc.reason, "The simulator controller cannot be reached.")})
        except Exception:                                    # noqa: BLE001
            self._simulator_reply(500, {"accepted": False, "error": "control_failed"})

    # ── Camera preview (same-origin, read-only) ──────────────────────────────
    def _preview_headers(self) -> None:
        for name, value in preview_access.RESPONSE_HEADERS:
            self.send_header(name, value)

    def _preview_reply(self, status: int, body: bytes, mime: str,
                       extra: Any = None) -> None:
        self.send_response(status)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(body)))
        self._preview_headers()
        for name, value in (extra or {}).items():
            self.send_header(name, value)
        self.end_headers()
        self.wfile.write(body)

    def _preview_allowed(self) -> bool:
        """Refuse a browser request that did not come from this dashboard."""
        if not _PREVIEW_AVAILABLE:
            self._send_json({"error": "preview not available"}, 501)
            return False
        if preview_access.same_origin_request(
                self.headers, preview_access.allowed_origins_from_env()):
            return True
        self._preview_reply(403, b'{"error": "the farm preview is only served '
                                 b'to the HARVEST dashboard itself"}',
                            "application/json; charset=utf-8")
        return False

    def _handle_visualization_status(self) -> None:
        if not self._preview_allowed():
            return
        try:
            body = json.dumps(_visualization_document()).encode("utf-8")
        except Exception:                                    # noqa: BLE001
            # No raw exception text on a route a remote viewer can read.
            self._preview_reply(500, b'{"error": "visualization status failed"}',
                                "application/json; charset=utf-8")
            return
        self._preview_reply(200, body, "application/json; charset=utf-8")

    def _handle_visualization_frame(self) -> None:
        """One current JPEG, or 503: a stale frame is never handed out as current."""
        if not self._preview_allowed():
            return
        relay = _get_preview()
        current = relay.current() if relay is not None else None
        if current is None:
            self._preview_reply(503, b"no fresh camera frame\n",
                                "text/plain; charset=utf-8", {"Retry-After": "2"})
            return
        _, frame = current
        self._preview_reply(200, frame.jpeg, "image/jpeg")

    # ── Native onboard capture (Isaac Sim), read-only ────────────────────────
    _ONBOARD_MAX_AGE_S = 3.0
    _ONBOARD_MAX_BYTES = 2 * 1024 * 1024

    def _onboard_meta(self):
        """The feed's own description of its newest frame, or None.  Read from
        two fixed file names in the preview directory; nothing else is opened."""
        relay = _get_preview()
        directory = getattr(relay, "directory", None) if relay is not None else None
        if directory is None:
            return None, None
        try:
            raw = (Path(directory) / "onboard.json").read_bytes()
            if len(raw) > 4096:
                return None, None
            meta = json.loads(raw.decode("utf-8"))
        except (OSError, ValueError):
            return None, None
        if not isinstance(meta, dict) or meta.get("schema") != "harvest-onboard-feed/1":
            return None, None
        age = time.time() - float(meta.get("updated_unix") or 0)
        public = {"state": "live" if meta.get("state") == "live" and age <= self._ONBOARD_MAX_AGE_S else "idle",
                  "session_id": meta.get("session_id"), "tractor": meta.get("tractor"),
                  "mount": meta.get("mount"), "seq": meta.get("seq"),
                  "age_s": round(max(0.0, age), 2), "renderer": meta.get("renderer"),
                  "calibration_version": meta.get("calibration_version"),
                  "width_px": meta.get("width_px"), "height_px": meta.get("height_px"),
                  "shared": True}
        return public, Path(directory) / "onboard.jpg"

    def _handle_onboard_state(self) -> None:
        if not self._preview_allowed():
            return
        meta, _ = self._onboard_meta()
        self._preview_reply(200, json.dumps(meta or {"state": "idle"}).encode("utf-8"),
                            "application/json; charset=utf-8")

    def _handle_onboard_frame(self) -> None:
        """The newest natively rendered onboard frame, or 503 -- never a stale
        one.  Fetching it is what keeps the capture's lease alive (renewed here
        at most every 20 s), so a capture nobody watches is released."""
        global _ONBOARD_RENEWED
        if not self._preview_allowed():
            return
        meta, path = self._onboard_meta()
        try:
            data = path.read_bytes() if meta and meta["state"] == "live" else b""
        except OSError:
            data = b""
        if not data or len(data) > self._ONBOARD_MAX_BYTES or data[:2] != b"\xff\xd8":
            self._preview_reply(503, b"no fresh onboard frame\n", "text/plain; charset=utf-8",
                                {"Retry-After": "1"})
            return
        control = _get_control()
        if control is not None and time.monotonic() - _ONBOARD_RENEWED > 20.0:
            _ONBOARD_RENEWED = time.monotonic()
            try:
                control.onboard({"session_id": str(meta.get("session_id") or ""), "renew": True})
            except Exception:                                    # noqa: BLE001
                pass
        self._preview_reply(200, data, "image/jpeg", {
            "X-HARVEST-Onboard": f"{meta.get('tractor')};{meta.get('mount')};{meta.get('seq')}"})

    def _handle_visualization_stream(self) -> None:
        """multipart/x-mixed-replace: the newest frame now, then only newer ones.

        Nothing here holds the relay's lock while writing to the socket, and the
        viewer slot is released in ``finally`` whatever ended the stream.
        """
        if not self._preview_allowed():
            return
        relay = _get_preview()
        current = relay.current() if relay is not None else None
        if current is None:
            self._preview_reply(503, b"no fresh camera frame\n",
                                "text/plain; charset=utf-8", {"Retry-After": "2"})
            return
        if not relay.acquire_viewer():
            self._preview_reply(503, b"viewer limit reached\n",
                                "text/plain; charset=utf-8", {"Retry-After": "5"})
            return
        try:
            self.connection.settimeout(_PREVIEW_WRITE_TIMEOUT_S)
            self.send_response(200)
            self.send_header("Content-Type",
                             f"multipart/x-mixed-replace; boundary={_PREVIEW_BOUNDARY}")
            self._preview_headers()
            # For a reverse proxy in front of the dashboard: do not buffer this.
            self.send_header("X-Accel-Buffering", "no")
            self.send_header("Connection", "close")
            self.end_headers()
            generation, frame = current
            self._write_preview_part(frame.jpeg)
            while not relay.closed:
                newer = relay.wait_newer(generation, timeout=1.0)
                if newer is None:
                    if not relay.is_fresh():
                        break               # the source went quiet: end cleanly
                    continue
                generation, frame = newer
                self._write_preview_part(frame.jpeg)
            self.wfile.write(f"--{_PREVIEW_BOUNDARY}--\r\n".encode("ascii"))
            self.wfile.flush()
        except OSError:
            pass                # disconnect, reset or write timeout: just leave
        finally:
            relay.release_viewer()
            self.close_connection = True

    def _write_preview_part(self, jpeg: bytes) -> None:
        self.wfile.write((f"--{_PREVIEW_BOUNDARY}\r\n"
                          "Content-Type: image/jpeg\r\n"
                          f"Content-Length: {len(jpeg)}\r\n\r\n").encode("ascii"))
        self.wfile.write(jpeg)
        self.wfile.write(b"\r\n")
        self.wfile.flush()

    def do_OPTIONS(self):
        if self.path.split("?")[0].startswith(("/api/simulator", "/api/charging")):
            # No cross-origin access of any kind to the control routes, nor to
            # the switch of the charging policy: a preflight is answered with
            # no permission in it.
            self.send_response(403)
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        self.send_response(204)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "POST, GET, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.end_headers()

    def do_GET(self):
        if _CLIENTS is not None:
            _CLIENTS.mark(self.headers.get("X-Harvest-Client"))
        path = self.path.split("?")[0]

        if path in ("/", "/dashboard.html"):
            if DASHBOARD.exists():
                self._send_dashboard()
            else:
                self._send_json({"error": "dashboard.html not found"}, 404)

        elif path == "/api/visualization":
            self._handle_visualization_status()

        elif path == "/api/simulator/status":
            self._handle_simulator_status()

        elif path == "/api/simulator/state":
            self._handle_simulator_state()

        elif path == "/api/farm/layout":
            self._handle_farm_layout()

        elif path == "/api/farm/profiles":
            self._handle_farm_profiles()

        elif path in _WEB:
            rel, mime = _WEB[path]
            asset = BASE_DIR / rel
            if asset.is_file():
                self._send_file(asset, mime)
            else:
                self._send_json({"error": "asset not built"}, 404)

        elif path == "/api/visualization/stream.mjpg":
            self._handle_visualization_stream()

        elif path == "/api/visualization/frame.jpg":
            self._handle_visualization_frame()

        elif path == "/api/simulator/onboard":
            self._handle_onboard_state()

        elif path == "/api/simulator/onboard.jpg":
            self._handle_onboard_frame()

        elif path == "/chart.js":
            chart_file = BASE_DIR / "chart.umd.js"
            if chart_file.exists():
                self._send_file(chart_file, "application/javascript; charset=utf-8")
            else:
                self._send_json({"error": "chart.umd.js not found — copy it next to server.py"}, 404)

        elif path in ("/config", "/api/config"):
            # Return current merged config as JSON so the dashboard can read
            # defaults (including roi: demonstration assumptions). Read-only.
            # ``?profile=<id|active>`` gives the LIVE farm (what the simulators
            # build); without it this is the launch config Operations works on.
            try:
                if "profile" in self._query() and _FARM_AVAILABLE:
                    profile = self._requested_profile()
                    if profile is None:
                        self._send_json({"error": "unknown profile"}, 400)
                        return
                    self._send_json(_profile_config(profile))
                else:
                    self._send_json(load_yaml_with_local(CONFIG_FILE))
            except Exception as e:
                self._send_json({"error": str(e)}, 500)

        elif path == "/api/fleet/snapshot":
            runtime = _get_fleet_runtime()
            if runtime is None:
                self._send_json({"error": "harvest_integrations not available"}, 501)
            else:
                try:
                    self._send_json(_with_run(
                        lambda: fleet_codec.snapshot_to_dict(runtime.snapshot())))
                except Exception as e:
                    self._send_json({"error": f"fleet snapshot failed: {e}"}, 500)

        elif path == "/api/runs/live":
            self._handle_runs_live()

        elif path.startswith("/api/analytics/"):
            self._handle_analytics(path)

        elif path == "/api/fleet/command":
            self._handle_fleet_command_record()

        elif path == "/api/fleet/status":
            runtime = _get_fleet_runtime()
            if runtime is None:
                self._send_json({"error": "harvest_integrations not available"}, 501)
            else:
                self._send_json(runtime.status())

        elif path == "/api/tasks":
            # HARVEST's live task document: what work exists, who has it, how far
            # through it is, and which layer is executing it.  Read-only; every
            # decision in here was made by main.Scheduler.
            service = _get_task_service()
            if service is None:
                self._send_json({"error": "task service unavailable"
                                 + (f": {_TASK_SERVICE_ERROR}"
                                    if _TASK_SERVICE_ERROR else "")}, 501)
            else:
                try:
                    self._send_json(_with_run(service.document))
                except Exception as e:
                    self._send_json({"error": f"task document failed: {e}"}, 500)

        elif path == "/api/tasks/goals":
            # The subset the simulator needs (locations, states, work seconds).
            # Separate from /api/tasks so the ROS 2 bridge polls a small, stable
            # document rather than the whole schedule.
            service = _get_task_service()
            if service is None:
                self._send_json({"error": "task service unavailable"}, 501)
            else:
                try:
                    self._send_json(service.task_goals())
                except Exception as e:
                    self._send_json({"error": f"task goals failed: {e}"}, 500)

        elif path == "/api/charging":
            self._handle_charging_document()

        elif path == "/api/diagnostics":
            if not _FLEET_AVAILABLE:
                self._send_json({"error": "harvest_integrations not available"}, 501)
            else:
                try:
                    runtime = _get_fleet_runtime()
                    self._send_json(fleet_diag.collect(
                        runtime, _CLIENTS, _get_task_service(), _ros_document(),
                        (_controller_document() or {}).get("status")))
                except Exception as e:
                    self._send_json({"error": f"diagnostics failed: {e}"}, 500)

        elif path == "/api/diagnostics/demo":
            if not _FLEET_AVAILABLE:
                self._send_json({"error": "harvest_integrations not available"}, 501)
            else:
                self._send_json(fleet_diag.DEMO.status())

        elif path == "/api/integrations/status":
            # Status documents pushed by integration daemons (isaac-bridge et
            # al.) with their ages; read by validation, the FIWARE mirror and
            # anyone watching the simulator loop.
            if _CLIENTS is None:
                self._send_json({"error": "harvest_integrations not available"}, 501)
            else:
                self._send_json({"clients": _CLIENTS.statuses(), "ros": _ros_document()})

        elif path == "/api/telemetry":
            # Real ZETRABOT telemetry: source description, replay progress and
            # the canonical state of every real tractor (read-only; the FIWARE
            # sync daemon mirrors it as TractorTelemetry entities).  Answers
            # 200 with state "inactive" when no source is configured, so
            # consumers can tell "off" from "broken".
            runtime = _get_fleet_runtime()
            if runtime is None:
                self._send_json({"error": "harvest_integrations not available"}, 501)
            else:
                try:
                    self._send_json(runtime.telemetry_document())
                except Exception as e:
                    self._send_json({"error": f"telemetry document failed: {e}"}, 500)

        elif path == "/api/telemetry/analysis":
            # Energy-model calibration of the configured source's full history
            # (computed once, cached).  Every figure is derived from the
            # export's own signals; see harvest_integrations/telemetry/analysis.py.
            runtime = _get_fleet_runtime()
            if runtime is None:
                self._send_json({"error": "harvest_integrations not available"}, 501)
            else:
                try:
                    self._send_json(_telemetry_analysis(runtime))
                except Exception as e:
                    self._send_json({"error": f"telemetry analysis failed: {e}"}, 500)

        elif path in ("/api/telemetry/kpis", "/api/telemetry/kpis.json", "/api/telemetry/kpis.csv"):
            # Mission KPIs + real-vs-model validation with per-value provenance
            # (MEASURED / DERIVED / CONFIGURED / ESTIMATED / MISSING).  .json and
            # .csv are downloads for the paper; ?format=wide gives one CSV row
            # per mission.  Never writes config.yaml.
            from urllib.parse import parse_qs, urlparse
            query = parse_qs(urlparse(self.path).query)
            runtime = _get_fleet_runtime()
            try:
                doc = _telemetry_kpis(runtime, refresh=query.get("refresh", ["0"])[0] == "1")
            except Exception as e:
                self._send_json({"state": "failed", "error": f"KPI computation failed: {e}"}, 500)
                return
            if path == "/api/telemetry/kpis" or doc.get("state") != "ok":
                self._send_json(doc)
            else:
                from harvest_integrations.telemetry.kpi import export_csv, export_json
                mission = str((doc.get("summary") or {}).get("mission_id") or "mission").replace(", ", "_")
                if path.endswith(".json"):
                    self._send_download(export_json(doc), "application/json; charset=utf-8",
                                        f"harvest_mission_{mission}_kpis.json")
                else:
                    wide = query.get("format", ["long"])[0] == "wide"
                    self._send_download(export_csv(doc, wide=wide), "text/csv; charset=utf-8",
                                        f"harvest_mission_{mission}_kpis{'_wide' if wide else ''}.csv")

        elif path == "/health":
            self._send_json({"status": "ok", "config": str(CONFIG_FILE)})

        else:
            self._send_json({"error": "not found"}, 404)

    def do_POST(self):
        if _CLIENTS is not None:
            _CLIENTS.mark(self.headers.get("X-Harvest-Client"))
        path = self.path.split("?")[0]

        if path.startswith("/api/simulator/"):
            self._handle_simulator_post(path)
        elif path == "/simulate":
            self._handle_simulate()
        elif path in ("/api/roi", "/roi"):
            self._handle_roi()
        elif path == "/api/fleet/command":
            self._handle_fleet_command()
        elif path == "/api/diagnostics/demo":
            self._handle_demo_start()
        elif path == "/api/integrations/status":
            self._handle_integrations_status()
        elif path == "/api/tasks/progress":
            self._handle_task_progress()
        elif path == "/api/charging":
            self._handle_charging_command()
        else:
            self._send_json({"error": "unknown endpoint"}, 404)

    def _read_payload(self):
        length  = int(self.headers.get("Content-Length", 0))
        return json.loads(self.rfile.read(length))

    def _handle_simulate(self):
        try:
            payload = self._read_payload()
        except Exception as e:
            self._send_json({"error": f"bad request: {e}"}, 400)
            return

        params         = payload.get("params", {})
        scenario_defs  = payload.get("scenarios", [])

        if not scenario_defs:
            self._send_json({"error": "no scenarios provided"}, 400)
            return

        try:
            base_cfg = load_yaml_with_local(CONFIG_FILE)
            cfg      = build_config_override(base_cfg, params)
            results  = run_scenarios(cfg, scenario_defs)
            # Record this successful run as the source of truth for ROI.
            ops = _store_ops_run(params, scenario_defs, cfg, results)
            self._send_json({"results": results, **ops})
        except Exception as e:
            import traceback
            self._send_json({"error": str(e), "trace": traceback.format_exc()}, 500)

    def _handle_fleet_command(self):
        """POST /api/fleet/command -- actuate the live fleet.

        Body: ``{"commands": [{"type": "...", "target_id": "...", "value": ...}]}``
        (the schema shared with the FIWARE FarmCommand entity and the ROS 2
        bridge).  Returns one ack per command.

        With ``"command_id": "<a name the sender chose>"`` the command is carried
        out ONCE however often it is delivered (harvest_integrations/commands.py):
        a repetition gets the first answer back with ``"duplicate": true`` and
        touches nothing.  Whoever may send a command twice -- a broker, a bridge,
        a client that tries again after a timeout -- must name it.  Answers then
        carry ``command_id`` and ``state``:

        200  ``done``           carried out now, or before (``duplicate``)
        400                     not a command; nothing was done, the name is free
        409  ``conflict``       the name was used for another command; nothing done
        409  ``failed`` / ``indeterminate``   (a repetition) what the first
                                delivery did is not known; it is not tried again
        500  ``failed``         the fleet raised an error just now: not known
        503  ``executing`` / ``unavailable``  still on its way, or the ledger
                                cannot be written: nothing done by THIS request,
                                try again with the same name
        """
        runtime = _get_fleet_runtime()
        if runtime is None:
            self._send_json({"error": "harvest_integrations not available"}, 501)
            return
        try:
            payload = self._read_payload()
        except Exception as e:
            self._send_json({"error": f"bad request: {e}"}, 400)
            return
        command_id = payload.get("command_id") if isinstance(payload, dict) else None
        named = {} if command_id is None else {"command_id": command_id}
        if command_id is not None and not (isinstance(command_id, str)
                                           and fleet_commands.ID.fullmatch(command_id)):
            self._send_json({"error": "command_id must be 1 to 128 characters of "
                                      "A-Z a-z 0-9 _ . : -", "state": "rejected"}, 400)
            return
        try:
            commands = fleet_codec.commands_from_payload(payload)
        except (ValueError, KeyError, TypeError, AttributeError) as e:
            self._send_json({"error": f"invalid command payload: {e}", **named,
                             **({"state": "rejected"} if named else {})}, 400)
            return
        if command_id is None:
            # Unnamed, as it always was: carried out as often as it is sent.
            try:
                acks = runtime.submit(commands)
                self._send_json(fleet_codec.acks_to_payload(acks))
            except Exception as e:
                self._send_json({"error": f"fleet command failed: {e}"}, 500)
            return
        try:
            outcome = _get_command_ledger().perform(
                command_id, [fleet_codec.command_to_dict(c) for c in commands],
                lambda: fleet_codec.acks_to_payload(runtime.submit(commands)))
        except fleet_commands.LedgerError as e:
            self._send_json({"error": f"the command ledger cannot be written, so nothing was "
                                      f"done: {e}", **named, "state": "unavailable"}, 503)
            return
        self._send_json(*_command_answer(outcome))

    def _handle_fleet_command_record(self):
        """GET /api/fleet/command?command_id=... -- what became of a named command.
        Without a name: the state of the ledger itself."""
        if not _FLEET_AVAILABLE:
            self._send_json({"error": "harvest_integrations not available"}, 501)
            return
        from urllib.parse import parse_qs, urlparse                 # noqa: PLC0415
        wanted = (parse_qs(urlparse(self.path).query).get("command_id") or [None])[0]
        ledger = _get_command_ledger()
        if wanted is None:
            self._send_json(ledger.status())
            return
        try:
            outcome = ledger.get(wanted)
        except fleet_commands.LedgerError as e:
            self._send_json({"command_id": wanted, "state": "unavailable",
                             "error": f"the command ledger cannot be read: {e}"}, 503)
            return
        if outcome is None:
            self._send_json({"command_id": wanted, "state": "unknown",
                             "error": "no command of this name is remembered"}, 404)
            return
        self._send_json(outcome.document())

    def _handle_demo_start(self):
        """POST /api/diagnostics/demo — start the cross-protocol demonstration.

        The demo runs on its own thread and drives the fleet only through the
        generic FleetInterface; poll GET /api/diagnostics/demo for the trace.
        """
        runtime = _get_fleet_runtime()
        if runtime is None:
            self._send_json({"error": "harvest_integrations not available"}, 501)
            return
        if fleet_diag.DEMO.start(runtime):
            self._send_json({"started": True})
        else:
            self._send_json({"error": "demo already running"}, 409)

    def _handle_charging_document(self):
        """GET /api/charging -- the charging policy: its settings, what it holds
        of every tractor and charger, who waits, and the reasons in words.
        Read-only, like /api/tasks."""
        service = _get_task_service()
        if service is None:
            self._send_json({"error": "task service unavailable"
                             + (f": {_TASK_SERVICE_ERROR}" if _TASK_SERVICE_ERROR else "")}, 501)
            return
        try:
            self._send_json(service.charging_document())
        except Exception as e:                                # noqa: BLE001
            self._send_json({"error": f"charging document failed: {e}"}, 500)

    def _handle_charging_command(self):
        """POST /api/charging -- what a person asks of the charging policy.

        ``{"enabled": true | false}`` switches it, ``{"settings": {...}}`` changes
        settings while the farm runs (all of them or none: one wrong value and
        nothing changes), ``{"tractor": id, "action": "auto" | "manual" | "charge"
        | "release", "charger": id}`` is for one tractor.  Nothing is written to
        a file, so a restart begins with the configuration again.

        Like ``/api/fleet/command`` it asks for no sign-in: who reaches the port
        is decided by where the launcher published it.  What it does refuse is a
        BROWSER that says the request comes from another site -- a page that is
        open in the same browser must not be able to switch this.  A client that
        is no browser (curl, a script) sends neither header and is not meant.

        200  accepted           403  from another site
        400  refused, with ``reason`` (also: not JSON, not an object)
        411 / 413  no length, or more than CHARGING_MAX_BODY_BYTES
        """
        service = _get_task_service()
        if service is None:
            self._send_private_json({"error": "task service unavailable"}, 501)
            return
        if (self.headers.get("Origin") or self.headers.get("Sec-Fetch-Site")) and not (
                _CONTROL_AVAILABLE and _PREVIEW_AVAILABLE
                and control_access.same_origin_mutation(
                    self.headers, preview_access.allowed_origins_from_env())):
            self._send_private_json({
                "accepted": False, "error": "cross_origin",
                "reason": "This request did not come from the HARVEST dashboard."}, 403)
            return
        try:
            length = int(self.headers.get("Content-Length", ""))
        except ValueError:
            self._send_private_json({"accepted": False, "error": "length_required"}, 411)
            return
        if length < 0 or length > CHARGING_MAX_BODY_BYTES:
            self._send_private_json({"accepted": False, "error": "too_large"}, 413)
            return
        try:
            payload = json.loads(self.rfile.read(length).decode("utf-8")) if length else None
        except (ValueError, UnicodeDecodeError) as e:
            self._send_private_json({"accepted": False, "reason": f"bad request: {e}"}, 400)
            return
        try:
            answer = service.charging_command(payload)
        except Exception as e:                                # noqa: BLE001
            self._send_private_json({"accepted": False,
                                     "error": f"charging command failed: {e}"}, 500)
            return
        self._send_private_json(answer, 200 if answer.get("accepted") else 400)

    def _handle_task_progress(self):
        """POST /api/tasks/progress — the simulator reports what physically happened.

        EVIDENCE, NOT INSTRUCTION.  A report says where a tractor is, whether it
        has reached its work zone and how far through the work it is; it cannot
        create, assign, reassign or cancel a task, and a report about a task the
        tractor was not given is ignored.  HARVEST still declares completion.
        """
        try:
            payload = self._read_payload()
        except Exception as e:
            self._send_json({"error": f"bad request: {e}"}, 400)
            return
        service = _get_task_service()
        if service is None:
            self._send_json({"error": "task service unavailable"}, 501)
            return
        # Only the engine of the CURRENT session may report.  A report from a
        # stopped engine, an earlier launch or out of order is refused before
        # it can touch a task (200 with accepted:false -- the reporter is not
        # broken, it is merely no longer the authority).
        if _SIM_STATE is not None:
            expected, enforce = _live_expectation()
            ok, reason = _SIM_STATE.check(payload, expected, enforce)
            if not ok:
                self._send_json({"accepted": False, "reason": reason,
                                 "detail": simstate.REFUSALS.get(reason)},
                                400 if reason == "malformed" else 200)
                return
            if _MOTION is not None:
                _MOTION.update(payload, (expected or {}).get("session")
                               or f"open:{payload.get('kind') or 'unknown'}")
        try:
            self._send_json(service.report_physical(payload))
        except Exception as e:
            self._send_json({"error": f"task progress failed: {e}"}, 500)

    def _handle_analytics(self, path: str) -> None:
        """GET /api/analytics/* -- stored history only.  It reads one file and
        can neither start anything nor command anything."""
        if not _ANALYTICS_AVAILABLE:
            self._send_private_json({"available": False, "reason": "not_installed",
                                     "error": "harvest_integrations not available"}, 501)
            return
        try:
            status, document = analytics_http.answer(path, self._query())
        except Exception as e:                                 # noqa: BLE001
            self._send_private_json({"available": False, "reason": "failed",
                                     "error": f"analytics failed: {type(e).__name__}"}, 500)
            return
        if not isinstance(document, analytics_http.Download):
            self._send_private_json(document, status)
            return
        with document.body as body:
            self.send_response(200)
            self.send_header("Content-Type", document.media_type)
            self.send_header("Content-Length", str(document.size))
            self.send_header("Content-Disposition",
                             f'attachment; filename="{document.filename}"')
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Cross-Origin-Resource-Policy", "same-origin")
            self.end_headers()
            shutil.copyfileobj(body, self.wfile)

    def _handle_runs_live(self) -> None:
        """GET /api/runs/live[?after=<event id>&limit=n&last=n] -- the current
        farm day's identity, per-tractor motion totals and the task events that
        follow ``after``; with ``last``, an unknown ``after`` starts with the
        newest n events instead of the oldest one held.  What the FIWARE sync
        and the ROS 2 node publish besides the snapshot; read-only, and free of
        commands."""
        if not _RUNS_AVAILABLE:
            self._send_json({"error": "harvest_integrations not available"}, 501)
            return
        service = _get_task_service()
        if service is None or _RUN_RECORDER is None:
            self._send_json({"error": "task service unavailable"}, 501)
            return
        query = self._query()
        cursor = query.get("after") or None
        try:
            limit, last = int(query.get("limit", "200")), int(query.get("last", "0"))
        except ValueError:
            limit = last = 0
        if limit < 1 or limit > 1000 or not 0 <= last <= 1000 or (cursor is not None and not (
                len(cursor) <= 80 and cursor.replace("-", "").isalnum())):
            self._send_json({"error": "bad request"}, 400)
            return
        run = _RUN_RECORDER.current()
        motion = _MOTION.document((run or {}).get("session_id")
                                  if (run or {}).get("engine") else None)
        _add_intents(motion, service, run)
        self._send_private_json({
            "schema": fleet_runs.SCHEMA, "server_time_unix": round(time.time(), 3),
            "run": run, "last_closed": _RUN_RECORDER.last_closed(),
            "motion": motion,
            "outbox": _RUN_RECORDER.outbox.after(cursor, limit, last or None),
        })

    def _handle_integrations_status(self):
        """POST /api/integrations/status — a daemon pushes its status blob.

        Body: ``{"client": "<label>", "status": {...}}``.  Generic by design:
        the server only stores the document (with a timestamp) in the client
        registry; what it means is interpreted by the diagnostics collector.
        """
        if _CLIENTS is None:
            self._send_json({"error": "harvest_integrations not available"}, 501)
            return
        try:
            payload = self._read_payload()
        except Exception as e:
            self._send_json({"error": f"bad request: {e}"}, 400)
            return
        client = payload.get("client") if isinstance(payload, dict) else None
        if not client or not isinstance(client, str):
            self._send_json({"error": "missing 'client' label"}, 400)
            return
        _CLIENTS.report(client, payload.get("status"))
        self._send_json({"ok": True})

    def _handle_roi(self):
        """POST /api/roi — long-term ROI, based strictly on the latest Operations run."""
        if not _ROI_AVAILABLE:
            self._send_json({"error": "ROI module not available on the server."}, 500)
            return
        try:
            payload = self._read_payload()
        except Exception as e:
            self._send_json({"error": f"bad request: {e}"}, 400)
            return

        run_id = payload.get("operations_run_id")
        run = _get_ops_run(run_id) if run_id else None
        if run is None:
            # Missing / unknown / expired identifier → 409 Conflict, clean message.
            self._send_json(
                {"error": "Run the Operations simulation before running ROI analysis."}, 409)
            return

        client_hash = payload.get("operations_hash")
        if client_hash and client_hash != run["hash"]:
            self._send_json(
                {"error": "Operations settings have changed. Run the Operations "
                          "simulation again before calculating ROI."}, 409)
            return

        # Operational parameters come from the SAVED run, never from ROI fields.
        request = dict(payload)
        request["operations"] = {
            "run_id": run["run_id"],
            "timestamp": run["timestamp"],
            "params": run["params"],
            "scenarios": run["scenarios"],
            "one_day": run["one_day"],
        }
        try:
            report = run_roi_analysis(run["cfg"], request)
            self._send_json(report)
        except ROIValidationError as e:
            self._send_json({"error": str(e)}, 400)
        except Exception as e:
            import traceback
            print("ROI error:\n" + traceback.format_exc(), file=sys.stderr)
            self._send_json({"error": f"ROI analysis failed: {e}"}, 500)


# ── Entry point ───────────────────────────────────────────────────────────────

# Bind/port are overridable for container use (Docker binds 0.0.0.0).
PORT = int(os.environ.get("HARVEST_PORT", "8765"))
HOST = os.environ.get("HARVEST_HOST", "127.0.0.1")

def main() -> None:
    # Threading so slow endpoints (diagnostics probes, long simulations) never
    # stall the dashboard's health/diagnostics polling.  All shared state is a
    # single-user run store + the lock-guarded FleetRuntime.
    server = ThreadingHTTPServer((HOST, PORT), Handler)
    url    = f"http://localhost:{PORT}"

    cfg_str = str(CONFIG_FILE)
    if len(cfg_str) > 36: cfg_str = "..." + cfg_str[-33:]
    print(f"""
╔══════════════════════════════════════════════╗
║   HARVEST  local simulation server           ║
╠══════════════════════════════════════════════╣
║   URL   : {url:<36}║
║   Config: {cfg_str:<36}║
║   Stop  : Ctrl+C                             ║
╚══════════════════════════════════════════════╝
""")

    # Open browser after 600 ms so the server is ready (suppressed in
    # containers / headless runs via HARVEST_NO_BROWSER=1)
    if not os.environ.get("HARVEST_NO_BROWSER"):
        threading.Timer(0.6, lambda: webbrowser.open(url)).start()

    control = _get_control()
    if control is not None and control.configured:
        threading.Thread(target=_live_sync_loop, name="live-sync", daemon=True).start()
        global _FLEET_DIGEST_THREAD
        _FLEET_DIGEST_THREAD = True
        threading.Thread(target=_fleet_digest_loop, name="fleet-digest", daemon=True).start()

    def _terminate(_signum, _frame):
        raise KeyboardInterrupt          # `docker stop`: leave through `finally`
    signal.signal(signal.SIGTERM, _terminate)

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nServer stopped.")
    finally:
        if _PREVIEW is not None:
            _PREVIEW.close()        # wakes every waiting viewer so its slot is released
        if _RUN_RECORDER is not None:
            _RUN_RECORDER.close()   # the open run gets its closing event on disk


if __name__ == "__main__":
    main()
