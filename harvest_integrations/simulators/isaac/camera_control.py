"""Live Farm camera control, applied inside Isaac Sim.

Runs ONLY on the Kit simulation thread, from the main loop:

    director.on_stage_built(world)     after every stage build
    director.tick(world)               once per loop iteration

``tick`` never blocks and never waits: it looks (at most 20 times a second) for
a new command file left by the host controller, applies the operations in it to
the rig state, and writes ONE transform -- the spectator camera's, the same
``/World/HarvestFieldCamera`` whose viewport frames are encoded for the browser
(and which Kit's own WebRTC stream shows).  It touches no physics, no route, no
task and no sensor.

THE MAILBOX.  ``camera_cmd.json`` is a queue of exactly one: the controller
folds every accepted operation into a single pending command
(``visualization.camera.merge_command``: the latest preset plus the TOTAL
orbit, tilt and zoom since it) and replaces the file atomically.  This side
applies only the difference from what it has already applied, so re-reading
the file, or reading it between two merges, never applies a step twice.
``camera_state.json`` is the acknowledgement: the applied
state, the id it reflects, what the scene offers (real tractor and task ids),
and a notice when the view had to change by itself.

The arithmetic lives in ``harvest_integrations.visualization.camera`` and is
tested without a GPU; this module is the thin part that needs USD.
"""
from __future__ import annotations

import json
import math
import os
import time
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Tuple

from harvest_integrations.visualization import camera as rig

from . import streaming

DIR_ENV = "HARVEST_ISAAC_CAMERA_DIR"
COMMAND_FILE = "camera_cmd.json"
STATE_FILE = "camera_state.json"
_POLL_S = 0.05
_HEARTBEAT_S = 1.0
_GEOMETRY_S = 1.0
_MAX_COMMAND_BYTES = 16384
_LOG = "[harvest-camera]"


class CameraDirector:
    def __init__(self, session_id: Callable[[], str],
                 directory: Optional[os.PathLike] = None,
                 camera_path: str = streaming.SPECTATOR_CAMERA,
                 log: Optional[Callable[[str], None]] = None) -> None:
        explicit = directory or os.environ.get(DIR_ENV)
        self.directory: Optional[Path] = Path(explicit) if explicit else None
        self.camera_path = camera_path
        self._session_id = session_id
        self._log = log or (lambda line: print(line, flush=True))
        self.state = rig.RigState()
        self.applied_id = 0
        self._applied = rig.Applied()
        self.notice: Optional[str] = None
        self.scene: Optional[rig.SceneGeometry] = None
        self._follow: Optional[Tuple[float, float]] = None
        self._last_tick = time.monotonic()
        self._next_poll = 0.0
        self._next_heartbeat = 0.0
        self._next_geometry = 0.0
        self._command_stamp: Optional[Tuple[int, int]] = None
        self._written_pose: Any = None
        self._eye: Any = None
        self._target: Any = None
        self._up: Any = (0.0, 0.0, 1.0)
        self.operations_applied = 0
        self.operations_refused = 0

    @property
    def enabled(self) -> bool:
        return self.directory is not None

    # --------------------------------------------------- simulation thread --
    def on_stage_built(self, world: Any) -> None:
        """A new stage: new geometry, a new camera prim at its default pose."""
        if not self.enabled:
            return
        self.scene = self._geometry(world)
        self._written_pose = None
        self._follow = None
        if not self.state.is_default:
            # The camera prim was just recreated at the default view, and the
            # thing being looked at may no longer exist.
            self.state = rig.RigState()
            self.notice = "stage_changed"
            self._log(f"{_LOG} stage rebuilt - view returned to the whole farm")
        self._apply_pose(world)
        self._write_state(force=True)

    def tick(self, world: Any) -> None:
        if not self.enabled or self.scene is None:
            return
        now = time.monotonic()
        dt, self._last_tick = now - self._last_tick, now
        changed = False
        if now >= self._next_geometry:
            self._next_geometry = now + _GEOMETRY_S
            self.scene = self._geometry(world)
            changed |= self._check_target()
        if now >= self._next_poll:
            self._next_poll = now + _POLL_S
            changed |= self._read_commands()
        if self.state.preset == "follow_tractor":
            robot = world.robots.get(self.state.target_id)
            if robot is None:
                self.state, self.notice, changed = rig.RigState(), "target_gone", True
            elif self.state.following:
                self._follow = rig.smooth_follow(self._follow, tuple(robot.pose), dt)
        if changed or self.state.following:
            self._apply_pose(world)
        if changed or now >= self._next_heartbeat:
            self._write_state(force=changed)

    # ------------------------------------------------------------ internals --
    def _geometry(self, world: Any) -> rig.SceneGeometry:
        camera = world.camera or {}
        eye = tuple(camera.get("eye_exact") or camera.get("eye") or (50.0, -60.0, 80.0))
        target = tuple(camera.get("target_exact") or camera.get("target") or (50.0, 50.0, 0.0))
        field = world.field or {}
        origin = field.get("origin") or [0.0, 0.0]
        bounds = (float(origin[0]), float(origin[0]) + float(field.get("width", 100.0)),
                  float(origin[1]), float(origin[1]) + float(field.get("height", 100.0)))
        tasks: Dict[str, Tuple[float, float]] = {}
        for task_id in world.tasks:
            position = world.task_position(task_id)
            if position:
                tasks[str(task_id)] = (float(position[0]), float(position[1]))
        row = pan_bounds = depot_azimuth = None
        farm = getattr(world, "farm", None)
        if farm is not None:
            x0, y0, x1, y1 = farm.bounds
            pan_bounds = (x0, x1, y0, y1)
            row = _view_row(farm.layout)
            depot_azimuth = _depot_azimuth(farm.layout)
        return rig.SceneGeometry(
            default_eye=eye, default_target=target, bounds=bounds,
            row=row, pan_bounds=pan_bounds, depot_azimuth=depot_azimuth,
            tractors={str(rid): (float(r.pose[0]), float(r.pose[1]))
                      for rid, r in world.robots.items()},
            chargers={str(cid): (float(info["pose"][0]), float(info["pose"][1]))
                      for cid, info in world.chargers.items()},
            tasks=tasks)

    def _check_target(self) -> bool:
        """Back to the whole farm if what is being looked at has gone."""
        try:
            rig.base_view(self.state, self.scene)
        except rig.CameraError:
            self.state, self.notice, self._follow = rig.RigState(), "target_gone", None
            self._log(f"{_LOG} target gone - view returned to the whole farm")
            return True
        return False

    def _read_commands(self) -> bool:
        path = self.directory / COMMAND_FILE
        try:
            stat = path.stat()
        except OSError:
            return False
        stamp = (stat.st_mtime_ns, stat.st_ino)
        if stamp == self._command_stamp:
            return False
        self._command_stamp = stamp
        try:
            if stat.st_size > _MAX_COMMAND_BYTES:
                raise ValueError("command file too large")
            doc = json.loads(path.read_bytes().decode("utf-8"))
            command = doc["command"]
            if doc.get("session_id") != self._session_id():
                return False                           # for another session
        except (OSError, ValueError, KeyError, TypeError, UnicodeDecodeError):
            return False
        try:
            state, marks, notice, changed = rig.apply_command(
                self.state, self._applied, command, self.scene, self._follow)
        except rig.CameraError:
            self.operations_refused += 1
            return False
        if not changed:
            return False
        if state.preset != self.state.preset or state.target_id != self.state.target_id:
            self._follow = None
        self.state, self._applied, self.notice = state, marks, notice
        self.applied_id = marks.id
        if notice:
            self.operations_refused += 1
        else:
            self.operations_applied += 1
        return True

    def _apply_pose(self, world: Any) -> None:
        try:
            eye, target, up = rig.pose(self.state, self.scene, self._follow)
        except rig.CameraError:
            self.state, self.notice = rig.RigState(), "target_gone"
            eye, target, up = rig.pose(self.state, self.scene)
        self._eye, self._target, self._up = eye, target, up
        key = (eye, target, up)
        if key == self._written_pose:
            return
        try:
            import omni.usd                                      # noqa: PLC0415
            from pxr import Gf, UsdGeom                          # noqa: PLC0415
        except ImportError:
            return          # no Kit here (the CPU-only fixture): state only
        try:
            stage = omni.usd.get_context().get_stage()
            prim = stage.GetPrimAtPath(self.camera_path) if stage else None
            if not prim or not prim.IsValid():
                return
            operations = UsdGeom.Xformable(prim).GetOrderedXformOps()
            if not operations:
                return
            # The same construction scene.py used to author the camera, so the
            # default state reproduces the original transform exactly.
            look = Gf.Matrix4d().SetLookAt(Gf.Vec3d(*eye), Gf.Vec3d(*target),
                                          Gf.Vec3d(*up))
            operations[0].Set(look.GetInverse())
            self._written_pose = key
        except Exception as exc:                                 # noqa: BLE001
            self._log(f"{_LOG} could not move the camera: {type(exc).__name__}: {exc}")

    def _write_state(self, force: bool = False) -> None:
        now = time.monotonic()
        if not force and now < self._next_heartbeat:
            return
        self._next_heartbeat = now + _HEARTBEAT_S
        applied = self.state.to_dict()
        if self._eye is not None:
            applied["eye"] = [round(v, 3) for v in self._eye]
            applied["target"] = [round(v, 3) for v in self._target]
            applied["up"] = [round(v, 4) for v in self._up]
        doc = {"schema": "harvest-camera/1", "session_id": self._session_id(),
               "updated_unix": round(time.time(), 3), "applied_id": self.applied_id,
               "applied": applied, "notice": self.notice,
               "capabilities": self.scene.capabilities() if self.scene else None}
        path = self.directory / STATE_FILE
        tmp = path.with_name(f".{STATE_FILE}.{os.getpid()}.tmp")
        try:
            tmp.write_text(json.dumps(doc, separators=(",", ":")))
            os.replace(tmp, path)
        except OSError:
            pass

    def close(self) -> None:
        if self.enabled:
            try:
                (self.directory / STATE_FILE).unlink()
            except OSError:
                pass

    def stats(self) -> Dict[str, Any]:
        return {"enabled": self.enabled, **self.state.to_dict(),
                "applied_id": self.applied_id, "notice": self.notice,
                "operations_applied": self.operations_applied,
                "operations_refused": self.operations_refused}


def _depot_azimuth(layout: Dict[str, Any]) -> Optional[float]:
    """Look at the charging bays from the side the shed opens to (turned a
    little, so it is an oblique view), which keeps the shed BEHIND the bays."""
    side = ((layout.get("depot") or {}).get("shed") or {}).get("door_side")
    try:
        dx, dy = float(side[0]), float(side[1])
    except (TypeError, ValueError, IndexError):
        return None
    if abs(dx) + abs(dy) < 1e-6:
        return None
    return math.degrees(math.atan2(-dy, -dx)) + 25.0


def _view_row(layout: Dict[str, Any]) -> Optional[Tuple[Tuple[float, float], Tuple[float, float]]]:
    """The lane the orchard-row view looks along: beside a row in the middle of
    the block nearest the depot, entered from the end nearest the depot."""
    rows = layout.get("rows") or []
    if len(rows) < 2:
        return None
    pads = [c["pose"] for c in layout.get("chargers") or []] or [[0.0, 0.0]]
    dx = sum(float(p[0]) for p in pads) / len(pads)
    dy = sum(float(p[1]) for p in pads) / len(pads)
    parcel = min(rows, key=lambda r: abs((r["x0"] + r["x1"]) / 2.0 - dx) + abs(r["y"] - dy))["parcel"]
    block = sorted((r for r in rows if r["parcel"] == parcel), key=lambda r: r["y"])
    if len(block) < 2:
        return None
    a, b = block[len(block) // 2 - 1], block[len(block) // 2]
    y = (a["y"] + b["y"]) / 2.0
    near, far = (a["x0"], a["x1"]) if abs(a["x0"] - dx) <= abs(a["x1"] - dx) else (a["x1"], a["x0"])
    return ((float(near), float(y)), (float(far), float(y)))


__all__ = ["CameraDirector", "COMMAND_FILE", "STATE_FILE", "DIR_ENV"]
