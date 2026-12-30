"""The Live Farm camera rig: operations, limits and pose arithmetic.

Pure standard library, no USD and no Kit, so the same code validates a browser
request in ``server.py``, coalesces it in the host controller, and computes the
pose Isaac Sim applies -- and all of it is testable on a machine with no GPU.

THE MODEL.  One shared camera (the scene's ``/World/HarvestFieldCamera``, the
one whose frames are encoded) orbits a target::

    eye = target - forward(azimuth, elevation) * distance

A PRESET chooses the target and a base azimuth / elevation / distance from the
scene's real geometry; the viewer's ORBIT, TILT and ZOOM are offsets on top of
that base, so they survive a moving target (following a tractor keeps the zoom
you chose).  Choosing a preset clears the offsets.  ``whole_farm`` with no
offsets returns the scene's original eye and target UNCHANGED, bit for bit --
"Reset view" is therefore exact, not a recomputation that lands close.

Units are the scene's: metres, Z up, x east, y north.

ONE OPERATION PER REQUEST, each bounded:

    {"preset": "whole_farm" | "charging_depot" | "top_down"}
    {"preset": "follow_tractor" | "task_zone", "target_id": "<id from status>"}
    {"yaw": degrees}      relative, |yaw| <= 90
    {"pitch": degrees}    relative, |pitch| <= 45  (positive tilts the view up,
                          i.e. the camera comes down towards the horizon)
    {"zoom": factor}      relative distance multiplier, 0.5 .. 2.0 (< 1 is closer)
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field, replace
from typing import Any, Dict, List, Mapping, Optional, Tuple

Vec3 = Tuple[float, float, float]

PRESETS = ("whole_farm", "charging_depot", "follow_tractor", "task_zone", "top_down",
           "orchard_row")
TARGETED_PRESETS = ("follow_tractor", "task_zone")
DEFAULT_PRESET = "whole_farm"

#: Per-request limits (what one click, key press or wheel notch may ask for).
MAX_YAW_STEP_DEG = 90.0
MAX_PITCH_STEP_DEG = 45.0
ZOOM_STEP_RANGE = (0.5, 2.0)
#: One pan request moves the view target at most this far along the ground.
MAX_PAN_STEP_M = 400.0
#: The view target stays inside the farm plus this much margin.
PAN_PADDING_M = 15.0
#: A focus point further than this from anything is a mistake, not a place.
MAX_COORDINATE_M = 1.0e5

#: Limits on the resulting view.
ELEVATION_RANGE_DEG = (8.0, 90.0)
ZOOM_RANGE = (0.2, 3.0)            # cumulative distance multiplier
MIN_DISTANCE_M = 6.0
MIN_EYE_HEIGHT_M = 1.0
#: Above this elevation "Z up" stops being a usable up vector for a look-at
#: (it is parallel to the view direction straight down), so the horizontal
#: forward direction is used instead.  The two agree at the switch, so the
#: picture does not roll when a tilt crosses it.
STEEP_ELEVATION_DEG = 85.0

#: The spectator camera's lens.  Mirrors CAMERA_FOCAL_MM / CAMERA_APERTURE_MM in
#: simulators/isaac/scene.py (tests/test_camera_rig.py fails if they drift).
FOCAL_MM = 24.0
APERTURE_MM = (20.955, 20.955 * 9.0 / 16.0)
TAN_HALF_H = APERTURE_MM[0] / 2.0 / FOCAL_MM
TAN_HALF_V = APERTURE_MM[1] / 2.0 / FOCAL_MM

#: Preset framing, in the scene's metres and degrees.
DEPOT_ELEVATION_DEG = 38.0
DEPOT_APRON_M = 14.0               # pads and approach lanes around the chargers
FOLLOW_ELEVATION_DEG = 32.0
FOLLOW_DISTANCE_M = 26.0
FOLLOW_TARGET_HEIGHT_M = 1.0
TASK_ELEVATION_DEG = 42.0
TASK_DISTANCE_M = 34.0
TOP_DOWN_MARGIN = 1.10
#: Orchard row: standing in a lane, looking along it under the canopy.
ROW_ELEVATION_DEG = 9.0
ROW_DISTANCE_M = 13.0
ROW_TARGET_HEIGHT_M = 1.3
ROW_INSET_M = 16.0                 # how far into the row the view looks
#: Following: the target eases towards the tractor instead of copying every
#: physics sample (a skid-steer vehicle twitches when it turns on the spot).
FOLLOW_TIME_CONSTANT_S = 0.4
FOLLOW_SNAP_M = 60.0               # further than this is a teleport, not motion

_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.:-]{0,63}$")
_OPERATION_KEYS = ("preset", "yaw", "pitch", "zoom", "pan", "focus")
_ALLOWED_KEYS = frozenset(_OPERATION_KEYS) | {"session_id", "target_id"}

#: Why a request was refused, or why the view changed by itself.  A fixed
#: vocabulary: nothing free-form travels to a browser.
REASONS = {
    "bad_request": "The camera request was not understood.",
    "unknown_field": "The camera request contained a field that is not allowed.",
    "one_operation": "Send exactly one camera operation at a time.",
    "bad_number": "The camera value must be a finite number.",
    "out_of_range": "The camera value is outside the allowed range.",
    "unknown_preset": "That camera view does not exist.",
    "target_required": "Choose which tractor or task to look at.",
    "target_not_allowed": "That camera view does not take a target.",
    "bad_target": "That tractor or task is not in the scene.",
    "stale_session": "The simulator has restarted; the camera request was for the previous session.",
    "session_required": "The camera request did not say which simulator session it was for.",
    "target_gone": "The followed tractor or task is no longer in the scene, so the view returned to the whole farm.",
    "stage_changed": "The scene was rebuilt, so the view returned to the whole farm.",
    "no_chargers": "This scene has no charging depot to show.",
    "no_rows": "This scene has no orchard rows to look along.",
    "bad_point": "The camera point must be two finite numbers, in metres.",
}


class CameraError(ValueError):
    """A camera request that must be refused.  ``reason`` is a ``REASONS`` key."""

    def __init__(self, reason: str):
        super().__init__(REASONS.get(reason, reason))
        self.reason = reason


# --------------------------------------------------------------------------- #
#  Requests
# --------------------------------------------------------------------------- #
def _number(value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise CameraError("bad_number")
    number = float(value)
    if not math.isfinite(number):
        raise CameraError("bad_number")
    return number


def validate_operation(payload: Any) -> Dict[str, Any]:
    """Check one camera request; return it normalised or raise ``CameraError``.

    The result has ``session_id`` (str) and exactly one of ``preset`` (with
    ``target_id`` or None), ``yaw``, ``pitch`` or ``zoom``.  Whether a target
    actually exists is the scene's business and is checked where the scene is.
    """
    if not isinstance(payload, Mapping):
        raise CameraError("bad_request")
    if any(not isinstance(key, str) or key not in _ALLOWED_KEYS for key in payload):
        raise CameraError("unknown_field")
    session = payload.get("session_id")
    if not isinstance(session, str) or not _ID.match(session):
        raise CameraError("session_required")
    present = [key for key in _OPERATION_KEYS if key in payload]
    if len(present) != 1:
        raise CameraError("one_operation")
    kind = present[0]
    out: Dict[str, Any] = {"session_id": session}

    if kind == "preset":
        preset = payload["preset"]
        if not isinstance(preset, str) or preset not in PRESETS:
            raise CameraError("unknown_preset")
        target = payload.get("target_id")
        if preset in TARGETED_PRESETS:
            if target is None:
                raise CameraError("target_required")
            if not isinstance(target, str) or not _ID.match(target):
                raise CameraError("bad_target")
        elif target is not None:
            raise CameraError("target_not_allowed")
        out["preset"], out["target_id"] = preset, target
        return out

    if "target_id" in payload:
        raise CameraError("target_not_allowed")
    if kind in ("pan", "focus"):
        # pan:   [dx, dy] metres along the ground -- the view target moves by it,
        #        the eye with it, so orbit, tilt and zoom are untouched.
        # focus: [x, y] metres -- the ground point to centre, same angle and zoom.
        point = payload[kind]
        if isinstance(point, (str, bytes)) or not isinstance(point, (list, tuple)) \
                or len(point) != 2:
            raise CameraError("bad_point")
        try:
            x, y = _number(point[0]), _number(point[1])
        except CameraError:
            raise CameraError("bad_point") from None
        limit = MAX_PAN_STEP_M if kind == "pan" else MAX_COORDINATE_M
        if abs(x) > limit or abs(y) > limit or (kind == "pan" and x == 0.0 and y == 0.0):
            raise CameraError("out_of_range")
        out[kind] = [x, y]
        return out
    value = _number(payload[kind])
    if kind == "yaw":
        if abs(value) > MAX_YAW_STEP_DEG or value == 0.0:
            raise CameraError("out_of_range")
    elif kind == "pitch":
        if abs(value) > MAX_PITCH_STEP_DEG or value == 0.0:
            raise CameraError("out_of_range")
    else:
        if not ZOOM_STEP_RANGE[0] <= value <= ZOOM_STEP_RANGE[1] or value == 1.0:
            raise CameraError("out_of_range")
    out[kind] = value
    return out


def operation_kind(operation: Mapping[str, Any]) -> str:
    return next(key for key in _OPERATION_KEYS if key in operation)


def merge_command(command: Optional[Mapping[str, Any]], operation: Mapping[str, Any],
                  command_id: int, epoch: str) -> Dict[str, Any]:
    """Fold one validated operation into THE pending command (a queue of one).

    However fast input arrives, what waits for the simulation thread is a
    single small document: the latest preset, and the TOTAL orbit, tilt and
    zoom asked for since that preset.  Totals, not steps -- so reading the
    command twice, or reading it between two merges, can never apply a step
    twice (the reader applies only the difference from what it already has).

    Panning is a total too: the ground distance asked for since the last preset
    or focus.  A focus is an event like a preset (it carries its own id) and
    restarts the pan total, because it replaces where the view is centred.
    """
    if command is None or command.get("epoch") != epoch:
        command = {"epoch": epoch, "preset": None, "yaw": 0.0, "pitch": 0.0, "zoom": 1.0}
    pan = command.get("pan") or [0.0, 0.0]
    out = {"epoch": epoch, "id": int(command_id), "preset": command.get("preset"),
           "yaw": float(command["yaw"]), "pitch": float(command["pitch"]),
           "zoom": float(command["zoom"]),
           "pan": [float(pan[0]), float(pan[1])], "focus": command.get("focus")}
    kind = operation_kind(operation)
    if kind == "preset":
        out.update(preset={"id": int(command_id), "preset": operation["preset"],
                           "target_id": operation.get("target_id")},
                   yaw=0.0, pitch=0.0, zoom=1.0, pan=[0.0, 0.0], focus=None)
    elif kind == "focus":
        out.update(focus={"id": int(command_id), "point": [float(operation["focus"][0]),
                                                           float(operation["focus"][1])]},
                   pan=[0.0, 0.0])
    elif kind == "pan":
        limit = 100.0 * MAX_PAN_STEP_M
        out["pan"] = [max(-limit, min(limit, out["pan"][0] + operation["pan"][0])),
                      max(-limit, min(limit, out["pan"][1] + operation["pan"][1]))]
    elif kind == "yaw":
        out["yaw"] = (out["yaw"] + operation["yaw"]) % 360.0
    elif kind == "pitch":
        out["pitch"] = max(-1000.0, min(1000.0, out["pitch"] + operation["pitch"]))
    else:
        out["zoom"] = max(1e-3, min(1e3, out["zoom"] * operation["zoom"]))
    return out


@dataclass(frozen=True)
class Applied:
    """How much of the pending command the camera already reflects."""
    epoch: str = ""
    id: int = 0
    preset_id: int = 0
    yaw: float = 0.0
    pitch: float = 0.0
    zoom: float = 1.0
    pan_x: float = 0.0
    pan_y: float = 0.0
    focus_id: int = 0


def apply_command(state: "RigState", applied: Applied, command: Any,
                  scene: "SceneGeometry",
                  follow_point: Optional[Tuple[float, float]] = None
                  ) -> Tuple["RigState", Applied, Optional[str], bool]:
    """Bring ``state`` up to ``command``.  Returns the new state, the new
    marks, a notice (a ``REASONS`` key) if the preset had to be refused, and
    whether anything changed.  Idempotent; raises ``CameraError("bad_request")``
    for a document that is not a command."""
    try:
        epoch, number = str(command["epoch"]), int(command["id"])
        yaw, pitch, zoom = (_number(command["yaw"]), _number(command["pitch"]),
                            _number(command["zoom"]))
        preset = command.get("preset")
        if preset is not None:
            preset = {"id": int(preset["id"]), "preset": preset["preset"],
                      "target_id": preset.get("target_id")}
        raw_pan = command.get("pan") or [0.0, 0.0]
        pan_x, pan_y = _number(raw_pan[0]), _number(raw_pan[1])
        focus = command.get("focus")
        if focus is not None:
            focus = {"id": int(focus["id"]), "point": [_number(focus["point"][0]),
                                                      _number(focus["point"][1])]}
    except (KeyError, TypeError, ValueError, IndexError):
        raise CameraError("bad_request") from None
    if zoom <= 0.0:
        raise CameraError("bad_request")
    if epoch != applied.epoch:
        # A new command sequence (the controller restarted): its totals start
        # from nothing, whatever the previous sequence had reached.
        applied = Applied(epoch=epoch, id=applied.id)
    if number <= applied.id and epoch == applied.epoch and (
            preset is None or preset["id"] <= applied.preset_id) and (
            focus is None or focus["id"] <= applied.focus_id):
        return state, applied, None, False
    notice: Optional[str] = None
    marks = {"yaw": applied.yaw, "pitch": applied.pitch, "zoom": applied.zoom,
             "preset_id": applied.preset_id, "pan_x": applied.pan_x,
             "pan_y": applied.pan_y, "focus_id": applied.focus_id}
    if preset is not None and preset["id"] > applied.preset_id:
        marks.update(yaw=0.0, pitch=0.0, zoom=1.0, preset_id=preset["id"],
                     pan_x=0.0, pan_y=0.0)
        try:
            checked = validate_operation({"session_id": "x", "preset": preset["preset"],
                                          **({"target_id": preset["target_id"]}
                                             if preset["target_id"] is not None else {})})
            state = apply_operation(state, checked, scene)
        except CameraError as exc:
            # Refused next to the camera (the target went between the request
            # and now): say so, and ignore the nudges that were meant for it.
            return (RigState(), Applied(epoch, max(number, applied.id), preset["id"],
                                        yaw, pitch, zoom, pan_x, pan_y,
                                        max(marks["focus_id"], focus["id"] if focus else 0)),
                    exc.reason, True)
    if focus is not None and focus["id"] > marks["focus_id"]:
        marks.update(focus_id=focus["id"], pan_x=0.0, pan_y=0.0)
        if focus["id"] > marks["preset_id"]:
            state = apply_operation(state, {"focus": focus["point"]}, scene, follow_point)
    delta_pan = (pan_x - marks["pan_x"], pan_y - marks["pan_y"])
    if delta_pan[0] or delta_pan[1]:
        state = apply_operation(state, {"pan": list(delta_pan)}, scene, follow_point)
    delta_yaw = (yaw - marks["yaw"] + 180.0) % 360.0 - 180.0
    delta_pitch = pitch - marks["pitch"]
    ratio = zoom / marks["zoom"]
    if delta_yaw:
        state = apply_operation(state, {"yaw": delta_yaw}, scene)
    if delta_pitch:
        state = apply_operation(state, {"pitch": delta_pitch}, scene)
    if ratio != 1.0:
        state = apply_operation(state, {"zoom": ratio}, scene)
    return (state, Applied(epoch, max(number, applied.id), marks["preset_id"],
                           yaw, pitch, zoom, pan_x, pan_y, marks["focus_id"]),
            notice, True)


# --------------------------------------------------------------------------- #
#  Scene and state
# --------------------------------------------------------------------------- #
@dataclass
class SceneGeometry:
    """What the rig needs to know about the stage that is actually loaded."""
    default_eye: Vec3
    default_target: Vec3
    bounds: Tuple[float, float, float, float]          # x_min, x_max, y_min, y_max
    tractors: Dict[str, Tuple[float, float]] = field(default_factory=dict)
    chargers: Dict[str, Tuple[float, float]] = field(default_factory=dict)
    tasks: Dict[str, Tuple[float, float]] = field(default_factory=dict)
    #: A lane between two vine rows to look along: ((x, y) entrance, (x, y) far
    #: end), or None when the scene has no orchard.
    row: Optional[Tuple[Tuple[float, float], Tuple[float, float]]] = None
    #: Where the view target may be panned to (x_min, x_max, y_min, y_max);
    #: None = ``bounds``.  The farm itself, not the ground slab around it.
    pan_bounds: Optional[Tuple[float, float, float, float]] = None
    #: Direction (degrees, like a heading) the depot view looks in.  Given by a
    #: farm layout so the view comes from the open side of the yard and no
    #: building stands between the camera and the charging bays; ``None`` keeps
    #: the whole-farm direction.
    depot_azimuth: Optional[float] = None

    def capabilities(self) -> Dict[str, Any]:
        return {
            "presets": [p for p in PRESETS
                        if not (p == "charging_depot" and not self.chargers)
                        and not (p == "follow_tractor" and not self.tractors)
                        and not (p == "task_zone" and not self.tasks)
                        and not (p == "orchard_row" and self.row is None)],
            "tractors": sorted(self.tractors),
            "tasks": sorted(self.tasks),
            "operations": ["preset", "yaw", "pitch", "zoom", "pan", "focus"],
            "limits": {"yaw_step_deg": MAX_YAW_STEP_DEG,
                       "pitch_step_deg": MAX_PITCH_STEP_DEG,
                       "zoom_step": list(ZOOM_STEP_RANGE),
                       "pan_step_m": MAX_PAN_STEP_M},
            "lens": {"tan_half_h": round(TAN_HALF_H, 6), "tan_half_v": round(TAN_HALF_V, 6)},
        }

    def clamp(self, x: float, y: float) -> Tuple[float, float]:
        """The nearest point the view target may sit on."""
        x0, x1, y0, y1 = self.pan_bounds or self.bounds
        return (max(x0 - PAN_PADDING_M, min(x1 + PAN_PADDING_M, float(x))),
                max(y0 - PAN_PADDING_M, min(y1 + PAN_PADDING_M, float(y))))


@dataclass(frozen=True)
class RigState:
    preset: str = DEFAULT_PRESET
    target_id: Optional[str] = None
    yaw_deg: float = 0.0           # orbit offset from the preset's azimuth
    pitch_deg: float = 0.0         # tilt offset: positive = lower elevation
    zoom: float = 1.0              # distance multiplier
    #: Set by pan / focus: the ground point the view is centred on, replacing
    #: the preset's own target.  The preset still supplies angle and distance.
    #: A followed tractor is no longer followed once this is set.
    anchor: Optional[Tuple[float, float]] = None

    @property
    def is_default(self) -> bool:
        return (self.preset == DEFAULT_PRESET and self.yaw_deg == 0.0
                and self.pitch_deg == 0.0 and self.zoom == 1.0 and self.anchor is None)

    @property
    def following(self) -> bool:
        return self.preset == "follow_tractor" and self.anchor is None

    def to_dict(self) -> Dict[str, Any]:
        return {"preset": self.preset, "target_id": self.target_id,
                "yaw_deg": round(self.yaw_deg, 2), "pitch_deg": round(self.pitch_deg, 2),
                "zoom": round(self.zoom, 4), "is_default": self.is_default,
                "panned": self.anchor is not None, "following": self.following,
                "anchor": ([round(self.anchor[0], 2), round(self.anchor[1], 2)]
                           if self.anchor is not None else None)}


def _spherical(eye: Vec3, target: Vec3) -> Tuple[float, float, float]:
    """(azimuth, elevation, distance) of the view from ``eye`` to ``target``."""
    vx, vy, vz = target[0] - eye[0], target[1] - eye[1], target[2] - eye[2]
    distance = math.sqrt(vx * vx + vy * vy + vz * vz) or 1.0
    elevation = math.degrees(math.asin(max(-1.0, min(1.0, -vz / distance))))
    azimuth = math.degrees(math.atan2(vy, vx)) if (abs(vx) + abs(vy)) > 1e-9 else 90.0
    return azimuth, elevation, distance


def base_view(state: RigState, scene: SceneGeometry,
              follow_point: Optional[Tuple[float, float]] = None
              ) -> Tuple[Vec3, float, float, float]:
    """The preset's own target, azimuth, elevation and distance (no offsets).

    Raises ``CameraError("bad_target")`` when the preset's target is not in the
    scene, and ``"no_chargers"`` for a depot view of a scene without chargers.
    """
    azimuth, elevation, distance = _spherical(scene.default_eye, scene.default_target)
    if state.preset == "whole_farm":
        return scene.default_target, azimuth, elevation, distance

    if state.preset == "top_down":
        x0, x1, y0, y1 = scene.bounds
        span_x, span_y = max(1.0, x1 - x0), max(1.0, y1 - y0)
        # Long axis across the frame: the up vector is the horizontal forward
        # direction, so forward = +y puts x across a 16:9 picture.
        azimuth = 90.0 if span_x >= span_y else 0.0
        across, along = (span_x, span_y) if span_x >= span_y else (span_y, span_x)
        distance = TOP_DOWN_MARGIN * max(across / 2.0 / TAN_HALF_H,
                                         along / 2.0 / TAN_HALF_V)
        return ((x0 + x1) / 2.0, (y0 + y1) / 2.0, 0.0), azimuth, 90.0, distance

    if state.preset == "charging_depot":
        if not scene.chargers:
            raise CameraError("no_chargers")
        xs = [p[0] for p in scene.chargers.values()]
        ys = [p[1] for p in scene.chargers.values()]
        cx, cy = sum(xs) / len(xs), sum(ys) / len(ys)
        radius = max(math.hypot(x - cx, y - cy)
                     for x, y in scene.chargers.values()) + DEPOT_APRON_M
        if scene.depot_azimuth is not None:
            azimuth = float(scene.depot_azimuth)
        return (cx, cy, 0.0), azimuth, DEPOT_ELEVATION_DEG, radius / TAN_HALF_V

    if state.preset == "follow_tractor":
        point = follow_point or scene.tractors.get(state.target_id or "")
        if point is None or state.target_id not in scene.tractors:
            raise CameraError("bad_target")
        return ((point[0], point[1], FOLLOW_TARGET_HEIGHT_M), azimuth,
                FOLLOW_ELEVATION_DEG, FOLLOW_DISTANCE_M)

    if state.preset == "task_zone":
        point = scene.tasks.get(state.target_id or "")
        if point is None:
            raise CameraError("bad_target")
        return (point[0], point[1], 0.0), azimuth, TASK_ELEVATION_DEG, TASK_DISTANCE_M

    if state.preset == "orchard_row":
        if scene.row is None:
            raise CameraError("no_rows")
        (ax, ay), (bx, by) = scene.row
        length = math.hypot(bx - ax, by - ay) or 1.0
        inset = min(ROW_INSET_M, length / 2.0)
        ux, uy = (bx - ax) / length, (by - ay) / length
        return ((ax + ux * inset, ay + uy * inset, ROW_TARGET_HEIGHT_M),
                math.degrees(math.atan2(uy, ux)), ROW_ELEVATION_DEG, ROW_DISTANCE_M)

    raise CameraError("unknown_preset")


def _base_elevation(state: RigState, scene: SceneGeometry) -> float:
    if state.preset == "whole_farm":
        return _spherical(scene.default_eye, scene.default_target)[1]
    return {"top_down": 90.0, "charging_depot": DEPOT_ELEVATION_DEG,
            "follow_tractor": FOLLOW_ELEVATION_DEG,
            "task_zone": TASK_ELEVATION_DEG,
            "orchard_row": ROW_ELEVATION_DEG}[state.preset]


def apply_operation(state: RigState, operation: Mapping[str, Any],
                    scene: SceneGeometry,
                    follow_point: Optional[Tuple[float, float]] = None) -> RigState:
    """The state after one validated operation.  Raises ``CameraError`` for a
    target that is not in ``scene``; clamps a nudge that would leave the limits
    (a held key simply stops at the end of its travel)."""
    kind = operation_kind(operation)
    if kind == "preset":
        candidate = RigState(preset=operation["preset"],
                             target_id=operation.get("target_id"))
        base_view(candidate, scene)                    # raises for a bad target
        return candidate
    if kind == "focus":
        return replace(state, anchor=scene.clamp(*operation["focus"]))
    if kind == "pan":
        # From wherever the view is centred NOW -- for a followed tractor that
        # is its current (smoothed) position, which is how a manual pan leaves
        # follow without the picture jumping.
        if state.anchor is not None:
            cx, cy = state.anchor
        else:
            target = base_view(state, scene, follow_point)[0]
            cx, cy = target[0], target[1]
        return replace(state, anchor=scene.clamp(cx + operation["pan"][0],
                                                 cy + operation["pan"][1]))
    value = float(operation[kind])
    if kind == "yaw":
        yaw = (state.yaw_deg + value + 180.0) % 360.0 - 180.0
        return replace(state, yaw_deg=yaw)
    if kind == "pitch":
        base = _base_elevation(state, scene)
        elevation = max(ELEVATION_RANGE_DEG[0],
                        min(ELEVATION_RANGE_DEG[1], base - (state.pitch_deg + value)))
        return replace(state, pitch_deg=base - elevation)
    zoom = max(ZOOM_RANGE[0], min(ZOOM_RANGE[1], state.zoom * value))
    return replace(state, zoom=zoom)


def pose(state: RigState, scene: SceneGeometry,
         follow_point: Optional[Tuple[float, float]] = None
         ) -> Tuple[Vec3, Vec3, Vec3]:
    """``(eye, target, up)`` for a state.  ``follow_point`` is the (smoothed)
    current position of a followed tractor."""
    if state.is_default:
        return scene.default_eye, scene.default_target, (0.0, 0.0, 1.0)
    target, azimuth, elevation, distance = base_view(state, scene, follow_point)
    if state.anchor is not None:
        target = (state.anchor[0], state.anchor[1], target[2])
    azimuth += state.yaw_deg
    elevation = max(ELEVATION_RANGE_DEG[0],
                    min(ELEVATION_RANGE_DEG[1], elevation - state.pitch_deg))
    default_distance = _spherical(scene.default_eye, scene.default_target)[2]
    x0, x1, y0, y1 = scene.bounds
    farthest = 3.0 * max(default_distance, x1 - x0, y1 - y0)
    distance = max(MIN_DISTANCE_M, min(farthest, distance * state.zoom))
    az, el = math.radians(azimuth), math.radians(elevation)
    forward = (math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), -math.sin(el))
    eye = (target[0] - forward[0] * distance, target[1] - forward[1] * distance,
           max(MIN_EYE_HEIGHT_M, target[2] - forward[2] * distance))
    up = ((math.cos(az), math.sin(az), 0.0) if elevation > STEEP_ELEVATION_DEG
          else (0.0, 0.0, 1.0))
    return eye, target, up


def smooth_follow(previous: Optional[Tuple[float, float]],
                  actual: Tuple[float, float], dt_s: float) -> Tuple[float, float]:
    """Ease a followed target towards the tractor's measured position."""
    if previous is None or math.hypot(actual[0] - previous[0],
                                      actual[1] - previous[1]) > FOLLOW_SNAP_M:
        return (float(actual[0]), float(actual[1]))
    gain = 1.0 - math.exp(-max(0.0, dt_s) / FOLLOW_TIME_CONSTANT_S)
    return (previous[0] + (actual[0] - previous[0]) * gain,
            previous[1] + (actual[1] - previous[1]) * gain)


def look_at_rows(eye: Vec3, target: Vec3, up: Vec3) -> List[List[float]]:
    """The camera's local-to-world matrix, USD row-vector convention.

    Rows are the camera's right, up and back axes and its position: a USD camera
    looks down its own -Z with +Y up.  Equal to
    ``Gf.Matrix4d().SetLookAt(eye, target, up).GetInverse()``, written out so it
    can be checked without USD.
    """
    fx, fy, fz = target[0] - eye[0], target[1] - eye[1], target[2] - eye[2]
    norm = math.sqrt(fx * fx + fy * fy + fz * fz) or 1.0
    fx, fy, fz = fx / norm, fy / norm, fz / norm
    rx, ry, rz = (fy * up[2] - fz * up[1], fz * up[0] - fx * up[2],
                  fx * up[1] - fy * up[0])
    norm = math.sqrt(rx * rx + ry * ry + rz * rz) or 1.0
    rx, ry, rz = rx / norm, ry / norm, rz / norm
    ux, uy, uz = (ry * fz - rz * fy, rz * fx - rx * fz, rx * fy - ry * fx)
    return [[rx, ry, rz, 0.0], [ux, uy, uz, 0.0], [-fx, -fy, -fz, 0.0],
            [eye[0], eye[1], eye[2], 1.0]]


__all__ = [
    "Applied", "CameraError", "DEFAULT_PRESET", "PRESETS", "REASONS", "RigState",
    "SceneGeometry", "TARGETED_PRESETS", "apply_command", "apply_operation",
    "base_view", "look_at_rows", "merge_command", "operation_kind", "pose", "smooth_follow",
    "validate_operation",
]
