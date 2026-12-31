"""Record one bounded driving episode: engine states + onboard camera frames.

OFFLINE and LOCAL.  The engine (Lightweight or MuJoCo) is stepped here at a
fixed time step, with no dashboard, no network and no wall clock in the loop,
so an episode is reproducible from (scenario, seed, profile, engine).  Frames
are rendered from the recorded states by ``software_renderer`` -- the three
things a consumer must not confuse are stored separately in ``episode.json``:

* ``simulation_backend``  what moved the vehicles (and how);
* ``image_renderer``      what drew the pixels;
* ``control_source``      where the goals and control inputs came from.

TIMING.  The engine advances in ticks of ``1 / sim_hz`` seconds.  A sample is
taken every ``sim_hz / sample_hz`` ticks.  A record with tick ``k`` holds

* ``measured``:  the state AT the end of tick ``k`` (time ``k / sim_hz``);
* ``commanded``: the inputs the engine applied DURING tick ``k``, i.e. over
  the interval that ended at that state.

So the action that follows an observation is in the NEXT record;
``reader.aligned_pairs`` does that pairing.  All cameras of a sample are
rendered from the same tick, so their time offset is exactly zero.

BOUNDS.  ``max_seconds``, ``max_frames`` and ``max_bytes`` end the episode
(the reason is recorded); frames go through a bounded queue to one writer
thread, which applies back-pressure instead of growing; the output directory
must be new or empty.  There is no web entry point to any of this.
"""
from __future__ import annotations

import hashlib
import json
import math
import queue
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence

from harvest_integrations.farm import sensors
from harvest_integrations.simulators import adapter as adapters
from harvest_integrations.simulators.isaac import contract

from . import SCHEMA, scenario as scenarios

REPO = Path(__file__).resolve().parents[2]
DEFAULT_ROOT = REPO / "datasets"
ENGINES = ("lightweight", "mujoco")
#: Fields that no CPU engine simulates.  They are written as null and listed
#: here so nobody trains on a constant.
NOT_SIMULATED = {
    "measured.battery_soc_pct": "the offline engines have no battery model; the live stack's "
                                "state of charge is an estimate of HARVEST's device "
                                "simulation, not a measurement of the vehicle",
    "measured.pitch_roll_deg": "flat ground; not reported",
    "commanded.steering_angle_deg": "the vehicle is modelled with skid steering: there is no "
                                    "steering angle to command or to measure",
}
UNITS = {
    "pose_m": "metres, world frame (x east, y north, origin at the field's south-west corner)",
    "heading_deg": "degrees counter-clockwise from +x, (-180, 180]",
    "speed_mps": "m/s, magnitude of the chassis' planar velocity",
    "yaw_rate_dps": "deg/s, positive counter-clockwise; null where undefined",
    "hitch_angle_deg": "degrees, tractor heading - trailer yaw; positive in a left turn",
    "trailer_yaw_deg": "degrees counter-clockwise from +x",
    "forward_speed_mps": "m/s, controller target",
    "yaw_rate_rps": "rad/s, controller target, positive counter-clockwise",
    "wheel_speed_left_rps": "rad/s, set-point of the two left wheel servos",
    "wheel_speed_right_rps": "rad/s, set-point of the two right wheel servos",
    "sim_time_s": "seconds of simulated time since the episode began",
    "curvature_1pm": "1/m, yaw rate over speed (derived; null below 0.2 m/s)",
}


class RecordingError(RuntimeError):
    """The episode could not be recorded as asked (nothing was hidden)."""


def safe_output_dir(out: Optional[str], episode_id: str, root: Path = DEFAULT_ROOT) -> Path:
    """Where an episode goes.  Default: ``<repo>/datasets/<episode id>``.  An
    explicit directory must not exist yet or must be empty -- a recording
    never writes into, or over, anything that is already there."""
    target = Path(out).expanduser().resolve() if out else (root / episode_id)
    if target.exists():
        if not target.is_dir():
            raise RecordingError(f"{target} exists and is not a directory")
        if any(target.iterdir()):
            raise RecordingError(f"{target} is not empty; a recording never overwrites")
    return target


def _state_for_renderer(entities: Dict[str, Any]) -> Dict[str, Any]:
    return {"tractors": {tid: {"pose": row["pose"], "heading_deg": row.get("heading_deg"),
                               "implement": row.get("implement"), "trailer": row.get("trailer")}
                         for tid, row in entities.items() if row.get("kind") == "tractor"}}


def _png_bytes(image: Any) -> bytes:
    import io                                               # noqa: PLC0415
    from PIL import Image                                   # noqa: PLC0415
    buffer = io.BytesIO()
    Image.fromarray(image).save(buffer, format="PNG", optimize=False, compress_level=6)
    return buffer.getvalue()


def record_episode(*, layout: Dict[str, Any], scene: Dict[str, Any], profile: str,
                   engine: str = "lightweight", tractor: str = "tractor_1",
                   mounts: Sequence[str] = ("front_rgb", "rear_rgb"),
                   scenario: str = "orchard_tow", seed: int = 0,
                   out: Optional[str] = None, sim_hz: float = 30.0, sample_hz: float = 5.0,
                   max_seconds: float = 300.0, max_frames: int = 4000,
                   max_bytes: int = 512 * 1024 * 1024, scale: float = 1.0,
                   queue_size: int = 8, sensor_cfg: Optional[Dict[str, Any]] = None,
                   render: bool = True,
                   progress: Optional[Callable[[str], None]] = None) -> Dict[str, Any]:
    """Record one episode and return its ``episode.json`` document.

    ``layout`` and ``scene`` are the farm (``farm.build_layout`` and
    ``contract.scene_from_config``).  ``render=False`` records states only
    (tests; a dataset without images says so).
    """
    if engine not in ENGINES:
        raise RecordingError(f"engine must be one of {ENGINES}; Isaac Sim records natively "
                             "(see docs/onboard-cameras-and-datasets.md)")
    manifest = sensors.manifest(sensor_cfg)
    for mount in mounts:
        if mount not in manifest["mounts"]:
            raise RecordingError(f"unknown camera mount {mount!r}; known: {manifest['order']}")
    if not mounts:
        raise RecordingError("choose at least one camera mount")
    if not (0 < sample_hz <= sim_hz) or abs(sim_hz / sample_hz - round(sim_hz / sample_hz)) > 1e-9:
        raise RecordingError("sample_hz must divide sim_hz")
    every = int(round(sim_hz / sample_hz))
    dt = 1.0 / sim_hz
    episode_id = f"ep-{time.strftime('%Y%m%dT%H%M%S')}-{uuid.uuid4().hex[:8]}"
    session_id = f"offline-{uuid.uuid4().hex[:12]}"
    target = safe_output_dir(out, episode_id)
    say = progress or (lambda _text: None)

    plan = scenarios.build(scenario, layout, scene, tractor, seed)
    sim = adapters.create(engine)
    problems = sim.validate(layout, scene)
    if problems:
        raise RecordingError(f"the {engine} engine cannot run this farm: {problems}")
    if tractor not in {e["id"] for e in scene["entities"] if e["kind"] == "tractor"}:
        raise RecordingError(f"no tractor {tractor!r} in this farm")

    renderer = None
    renderer_doc: Dict[str, Any] = {"id": None, "available": False,
                                    "reason": "rendering was not requested (states only)"}
    if render:
        try:
            from .software_renderer import RENDERER_ID, SoftwareRenderer   # noqa: PLC0415
            renderer = SoftwareRenderer(layout, scale=scale)
            renderer_doc = {
                "id": RENDERER_ID, "available": True, "kind": "offline software rasteriser (CPU, numpy)",
                "driven_by": "the recorded authoritative engine states, one frame per sampled tick",
                "gpu": False, "opengl": False, "scale": scale,
                "limits": "flat colours, one light, no shadows, no lens model; not photorealistic"}
        except ImportError as exc:
            # Rendering is optional; the simulation is not.  Say so and go on.
            renderer_doc = {"id": None, "available": False,
                            "reason": f"image rendering is unavailable here ({exc.name} is not "
                                      "installed); states were recorded without frames"}
            say(f"NOTE: {renderer_doc['reason']}")

    target.mkdir(parents=True, exist_ok=True)
    for mount in mounts:
        (target / "frames" / mount).mkdir(parents=True, exist_ok=True)
    calibration = {**manifest, "mounts": {m: manifest["mounts"][m] for m in mounts},
                   "order": list(mounts), "image_scale": scale if renderer else None,
                   "note": "Intrinsics are for the mount's nominal image size; when image_scale "
                           "is not 1, fx, fy, cx, cy scale with it (frames.jsonl has the size)."}
    (target / "calibration.json").write_text(json.dumps(calibration, indent=1), encoding="utf-8")

    # ---- the writer: one thread, a bounded queue, back-pressure ---------------
    jobs: "queue.Queue[Any]" = queue.Queue(maxsize=max(1, queue_size))
    stats = {"bytes": 0, "frames": 0, "queue_high_water": 0, "write_errors": 0,
             "render_s": 0.0, "dropped_frames": 0}
    frames_file = open(target / "frames.jsonl", "w", encoding="utf-8")
    notes_file = open(target / "annotations.jsonl", "w", encoding="utf-8")

    def writer() -> None:
        while True:
            job = jobs.get()
            if job is None:
                return
            record, mount_id, state = job
            try:
                if renderer is not None:
                    started = time.perf_counter()
                    image = renderer.render(manifest["mounts"][mount_id], state, tractor)
                    data = _png_bytes(image)
                    stats["render_s"] += time.perf_counter() - started
                    path = Path("frames") / mount_id / f"{record['seq']:06d}.png"
                    (target / path).write_bytes(data)
                    record["image"] = {"path": str(path), "width_px": int(image.shape[1]),
                                       "height_px": int(image.shape[0]), "bytes": len(data),
                                       "sha256": hashlib.sha256(data).hexdigest()}
                    stats["bytes"] += len(data)
                else:
                    record["image"] = None
                line = json.dumps(record, separators=(",", ":")) + "\n"
                frames_file.write(line)
                stats["bytes"] += len(line)
                stats["frames"] += 1
            except Exception:                                # noqa: BLE001
                stats["write_errors"] += 1
            finally:
                jobs.task_done()

    thread = threading.Thread(target=writer, name="dataset-writer", daemon=True)
    thread.start()

    fingerprint = contract.scene_fingerprint(scene)
    sim.start(layout, scene, fingerprint)
    tick, seq, phases_log, termination = 0, 0, [], None
    started_wall = time.time()
    last_sample_tick: Optional[int] = None
    gaps = 0
    try:
        for phase in plan["phases"]:
            sim.apply_command({"schema": contract.SCHEMA_VERSION, "goals": {tractor: phase["goal"]},
                               "chargers": {}})
            entry = {"name": phase["name"], "start_tick": tick + 1, "goal": phase["goal"]["target"],
                     "implement": phase["goal"].get("implement"), "outcome": None}
            phases_log.append(entry)
            deadline = tick + int(phase["timeout_s"] * sim_hz)
            still = 0
            while True:
                sim.step(dt)
                tick += 1
                row = sim.entities()[tractor]
                if tick % every == 0:
                    if last_sample_tick is not None and tick - last_sample_tick != every:
                        gaps += 1
                    last_sample_tick = tick
                    controls = sim.controls().get(tractor) or {}
                    trailer = row.get("trailer") or {}
                    attached = trailer.get("attachment") == "attached"
                    measured = {
                        "pose_m": row["pose"], "heading_deg": row.get("heading_deg"),
                        "speed_mps": row.get("speed_mps"), "yaw_rate_dps": row.get("yaw_rate_dps"),
                        "moving": bool(row.get("moving")),
                        "hitch_angle_deg": trailer.get("hitch_angle_deg") if attached else None,
                        "trailer_yaw_deg": trailer.get("yaw_deg") if attached else None,
                        "trailer_attachment": trailer.get("attachment") if trailer else "none",
                        "trailer_source": trailer.get("source") if attached else None,
                        "blocked": bool(row.get("blocked")),
                        "blocked_reason": row.get("blocked_reason"),
                        "battery_soc_pct": None, "pitch_roll_deg": None,
                    }
                    commanded = {
                        "goal_xy_m": phase["goal"]["target"], "activity": phase["goal"]["activity"],
                        "implement": phase["goal"].get("implement"),
                        "forward_speed_mps": controls.get("forward_speed_mps"),
                        "yaw_rate_rps": controls.get("yaw_rate_rps"),
                        "wheel_speed_left_rps": controls.get("wheel_speed_left_rps"),
                        "wheel_speed_right_rps": controls.get("wheel_speed_right_rps"),
                        "steering_angle_deg": None,
                    }
                    missing = sorted([f"measured.{k}" for k, v in measured.items() if v is None]
                                     + [f"commanded.{k}" for k, v in commanded.items() if v is None])
                    speed, rate = row.get("speed_mps") or 0.0, row.get("yaw_rate_dps")
                    notes_file.write(json.dumps({
                        "tick": tick, "phase": phase["name"],
                        "derived": {
                            "curvature_1pm": (round(math.radians(rate) / speed, 5)
                                              if rate is not None and speed >= 0.2 else None),
                            "distance_to_goal_m": row.get("distance_to_target_m"),
                            "at_goal": bool(row.get("at_task")),
                        },
                        "privileged": {"planned_route": (sim.routes().get(tractor) or {}).get("points"),
                                       "note": "not visible to any camera; never a model input"},
                    }, separators=(",", ":")) + "\n")
                    state = _state_for_renderer(sim.entities())
                    # A sample is every mount or nothing: never half a pair.
                    for mount_id in (mounts if seq + len(mounts) <= max_frames else ()):
                        record = {
                            "schema": SCHEMA, "session_id": session_id, "episode_id": episode_id,
                            "seq": seq, "tick": tick, "sim_time_s": round(tick * dt, 6),
                            "sync_group": tick, "sync_offset_s": 0.0,
                            "tractor_id": tractor, "mount_id": mount_id,
                            "calibration_version": manifest["calibration_version"],
                            "phase": phase["name"], "task_id": phase["goal"].get("task_id"),
                            "measured": measured, "commanded": commanded, "missing": missing,
                        }
                        seq += 1
                        stats["queue_high_water"] = max(stats["queue_high_water"], jobs.qsize() + 1)
                        jobs.put((record, mount_id, state))      # blocks when the queue is full
                    if tick % (every * 25) == 0:
                        say(f"{phase['name']}: t={tick * dt:.0f} s, {seq} frames")
                arrived = bool(row.get("at_task")) or (
                    phase["goal"]["activity"] == "charging" and not row.get("moving")
                    and row.get("distance_to_target_m") is not None
                    and row["distance_to_target_m"] <= 1.2)
                still = still + 1 if (arrived and not row.get("moving")) else 0
                if still >= int(sim_hz * 1.0):               # a second at rest, at the goal
                    entry["outcome"] = "reached"
                    break
                if row.get("blocked"):
                    entry["outcome"] = f"blocked:{row.get('blocked_reason') or 'unknown'}"
                    termination = entry["outcome"]
                    break
                if tick >= deadline:
                    entry["outcome"] = termination = "phase_timeout"
                    break
                if tick * dt >= max_seconds:
                    entry["outcome"] = termination = "max_seconds"
                    break
                if seq + len(mounts) > max_frames:
                    entry["outcome"] = termination = "max_frames"
                    break
                if stats["bytes"] >= max_bytes:
                    entry["outcome"] = termination = "max_bytes"
                    break
            entry["end_tick"] = tick
            if termination:
                break
        termination = termination or "scenario_completed"
    finally:
        jobs.put(None)
        thread.join()
        frames_file.close()
        notes_file.close()
        capabilities = sim.capabilities()
        health = sim.health()
        sim.stop()

    document = {
        "schema": SCHEMA, "session_id": session_id, "episode_id": episode_id,
        "created_unix": round(started_wall, 3), "simulation_only": True,
        "seed": seed, "scenario": {"name": plan["name"], "choices": plan["choices"]},
        "profile": profile, "layout_fingerprint": layout.get("fingerprint"),
        "tractor_id": tractor, "mounts": list(mounts),
        "simulation_backend": {"id": engine, "motion_model": capabilities.get("motion_model"),
                               "motion_label": capabilities.get("motion_label"),
                               "timestep_s": capabilities.get("timestep_s"),
                               "approximations": capabilities.get("approximations"),
                               "trailer": capabilities.get("trailer")},
        "image_renderer": renderer_doc,
        "control_source": {
            "id": "scripted_goals+engine_route_follower",
            "goals": f"scenario '{plan['name']}' (seeded); the kind of goal HARVEST gives a simulator",
            "low_level": ("the engine's own route follower; its wheel-speed commands are recorded"
                          if engine == "mujoco" else
                          "none: a kinematic engine moves the pose along the route and commands "
                          "no actuator, so control inputs are missing"),
            "human_driver": False, "real_vehicle": False},
        "timing": {"sim_hz": sim_hz, "sample_hz": sample_hz, "ticks_per_sample": every,
                   "measured": "state at the END of the record's tick",
                   "commanded": "inputs applied DURING the record's tick (the interval ending "
                                "at that state); the action after an observation is in the next sample",
                   "sync": "all mounts of a sample are rendered from one tick: offset 0 s",
                   "sync_tolerance_s": 0.0},
        "units": UNITS, "not_simulated": NOT_SIMULATED,
        "limits": {"max_seconds": max_seconds, "max_frames": max_frames, "max_bytes": max_bytes,
                   "queue_size": queue_size, "queue_policy": "block (offline: nothing is dropped)"},
        "phases": phases_log, "termination_reason": termination,
        "counts": {"ticks": tick, "samples": seq // len(mounts),
                   "frames": stats["frames"], "dropped_frames": stats["dropped_frames"],
                   "gaps": gaps, "write_errors": stats["write_errors"],
                   "queue_high_water": stats["queue_high_water"]},
        "bytes": stats["bytes"], "sim_seconds": round(tick * dt, 3),
        "wall_seconds": round(time.time() - started_wall, 2),
        "render_seconds": round(stats["render_s"], 2),
        "engine_health": {"problems": health.get("problems"), "physics": (health.get("physics") or {}).get(tractor)},
        "files": {"frames": "frames.jsonl", "calibration": "calibration.json",
                  "annotations": "annotations.jsonl (derived labels and privileged route; optional)",
                  "images": "frames/<mount>/<seq>.png -- the scene only, no overlays or text"},
        "claims": "Simulation data. No trained or validated driver; not for use on a real vehicle.",
    }
    (target / "episode.json").write_text(json.dumps(document, indent=1), encoding="utf-8")
    document["path"] = str(target)
    return document


__all__ = ["DEFAULT_ROOT", "ENGINES", "NOT_SIMULATED", "RecordingError", "UNITS",
           "record_episode", "safe_output_dir"]
