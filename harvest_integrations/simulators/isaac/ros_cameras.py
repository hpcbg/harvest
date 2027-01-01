"""Isaac Sim's onboard cameras on ROS 2: pictures, CameraInfo and their frames.

Runs ONLY on the Kit simulation thread, and never waits.

WHAT.  Per tractor and camera (``front``, ``rear``; ``farm/sensor_frames.py``)::

    /harvest/tractors/<id>/camera/<name>/image_raw     sensor_msgs/Image, rgb8
    /harvest/tractors/<id>/camera/<name>/camera_info   sensor_msgs/CameraInfo
    /tf          <id>/odom -> <id>/base_link
    /tf_static   map -> <id>/odom,
                 <id>/base_link -> <id>/camera_<name>_link
                                -> <id>/camera_<name>_optical_frame

The pictures are the RTX render products of the camera prims on the chassis
(``onboard.py``): what the data-set recorder stores.  The calibration is the
manifest of ``farm/sensors.py``, a simulation estimate.

WHERE.  This process's own ROS 2 node publishes them, so they live where Isaac
Sim's ROS 2 lives: on this computer's loopback (``HARVEST_DDS_SCOPE``), beside
``/harvest/sim/*``.  The other HARVEST topics, and Orion-LD with them, are on
the project's container network and do not meet these.  No picture is mapped
into the broker, and ``dds/manifest.py`` refuses a mapping that tries.

ON DEMAND.  A publisher costs nothing.  A camera is rendered while somebody is
subscribed to its ``image_raw`` (counted four times a second) and for
``LINGER_S`` afterwards; at most ``budget`` cameras at once.  With no
subscriber there is no render product and the GPU draws nothing for it.
``camera_info`` alone is answered once a second without rendering anything.

SYNCHRONISED.  A renderer shows a state that is some steps old.  Every frame
brings Isaac's own time of the state it shows (``ReferenceTime``); the pose of
the tractor was noted at every step; the two are joined, and the picture, its
CameraInfo and the transform ``<id>/odom -> <id>/base_link`` are sent with ONE
stamp: the clock time at which that step was read.  A lookup of the optical
frame at a picture's stamp therefore finds exactly the pose the picture shows,
with nothing interpolated.  Where Isaac does not say which state a frame shows,
the newest step is taken and the report says ``newest_step``.

CHECKED.  Isaac also says which camera the renderer used for the frame
(``CameraParams``).  Its pose is compared with the one the transforms above
give at the picture's stamp, for every picture sent, and the worst difference
is reported.  That is a check against Isaac's own pose at the same step, not
against this module's arithmetic.

TWO WRITERS.  ``harvest_telemetry`` publishes ``<id>/odom -> <id>/base_link``
on the project's network, from the poses HARVEST received.  The two networks
do not meet; where somebody joins them, ``HARVEST_ISAAC_ROS_TF=cameras`` leaves
that transform to the other node and publishes the camera frames only.

The arithmetic and the decisions need neither Kit nor ROS 2 and are tested
without them; ``RclpyWire`` is the only part that touches rclpy.
"""
from __future__ import annotations

import os
import re
import time
from collections import deque
from dataclasses import dataclass
from typing import Any, Callable, Deque, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from harvest_integrations.farm import sensor_frames as frames

SCHEMA = "harvest-isaac-ros-cameras/1"
#: The name under which this publisher claims cameras (``onboard.py``).
CONSUMER = "ros2"
ENV_ENABLED = "HARVEST_ISAAC_ROS_CAMERAS"
ENV_HZ = "HARVEST_ISAAC_ROS_CAMERA_HZ"
ENV_BUDGET = "HARVEST_ISAAC_ROS_CAMERA_STREAMS"
ENV_TF = "HARVEST_ISAAC_ROS_TF"
#: full: the whole chain from ``map``; cameras: only the camera frames on the
#: chassis; off: no transform at all.
TF_MODES = ("full", "cameras", "off")

POLL_S = 0.25                 # how often subscribers are counted
LINGER_S = 2.0                # rendered this long after the last subscriber left
INFO_ALONE_S = 1.0            # CameraInfo for somebody who wants only that
RETRY_S = 5.0                 # a camera that could not be rendered is tried again
UNKNOWN_STEPS = 10            # frames in a row of an unknown step before the newest is taken
HISTORY_STEPS = 240           # steps whose poses are kept for joining with frames
#: A frame whose camera, as the renderer used it, is further than this from the
#: pose of the step the frame is joined to is NOT SENT (``tf_check.withheld``):
#: the frame after it is taken instead.  One step of a tractor at working speed
#: is 20 to 60 mm and, while it turns, 0.2 to 0.5 degrees: a frame joined to the
#: step before or after the right one is far outside, rounding far inside.
#: Measured: about one frame in several thousand names, as its reference time,
#: the step AFTER the one its camera stands at (Isaac's annotators of one frame
#: are read one after the other and are, rarely, one frame apart).
CHECK_TOLERANCE_M, CHECK_TOLERANCE_DEG = 0.005, 0.05
#: So many frames of one camera in a row are withheld; then the check itself is
#: in doubt, the picture is sent and counted (``tf_check.outside``): a camera
#: that stays dark because of its own check would be the worse fault.
WITHHOLD_FRAMES = 5
OUTSIDE_KEPT = 3              # the last such frames, told with what would have fitted
MAP_FRAME = "map"
IMAGE, INFO = "image_raw", "camera_info"
ENCODING = "rgb8"
TYPES = {IMAGE: "sensor_msgs/msg/Image", INFO: "sensor_msgs/msg/CameraInfo"}
QOS = "reliable, volatile, keep last 1"

PUBLISHING, STARTING, IDLE, REFUSED, FAILED = "publishing", "starting", "idle", "refused", "failed"
EXACT, NEWEST = "reference_time", "newest_step"

Key = Tuple[str, str]                    # (tractor, camera name on ROS 2)
Stamp = Tuple[int, int]                  # (seconds, nanoseconds)


# --------------------------------------------------------------------------- #
#  Names.  harvest_ros.topics has the same rules; tests hold the two together.
# --------------------------------------------------------------------------- #
def safe_name(identifier: str) -> str:
    """A device id as a legal ROS name (usual ids are left as they are)."""
    name = re.sub(r"[^A-Za-z0-9_]", "_", str(identifier)) or "unnamed"
    return name if not name[0].isdigit() else f"t_{name}"


def topic(tractor: str, camera: str, leaf: str) -> str:
    return f"/harvest/tractors/{safe_name(tractor)}/camera/{camera}/{leaf}"


def frame(tractor: str, name: str) -> str:
    """A frame of one tractor: ``tractor_1/base_link``."""
    return f"{safe_name(tractor)}/{name}"


def stamp_of(unix_s: float) -> Stamp:
    seconds = int(unix_s // 1)
    nanoseconds = int(round((unix_s - seconds) * 1e9))
    if nanoseconds >= 1_000_000_000:
        seconds, nanoseconds = seconds + 1, nanoseconds - 1_000_000_000
    return seconds, nanoseconds


# --------------------------------------------------------------------------- #
#  Settings
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class Settings:
    enabled: bool = True
    rate_hz: float = 5.0
    budget: int = 6
    tf: str = "full"

    @classmethod
    def from_env(cls, env: Optional[Mapping[str, str]] = None) -> "Settings":
        """Raises ValueError with the variable's name: a wrong setting must
        fail before Kit is started, not be guessed at."""
        env = os.environ if env is None else env
        raw = str(env.get(ENV_ENABLED, "1")).strip().lower()
        if raw not in ("0", "1", "true", "false", "on", "off", "yes", "no", ""):
            raise ValueError(f"{ENV_ENABLED} must be 1 or 0, not '{raw}'")
        try:
            rate = float(env.get(ENV_HZ) or cls.rate_hz)
            budget = int(env.get(ENV_BUDGET) or cls.budget)
        except ValueError as exc:
            raise ValueError(f"{ENV_HZ} and {ENV_BUDGET} must be numbers: {exc}") from None
        if not 0.5 <= rate <= 30.0:
            raise ValueError(f"{ENV_HZ} must be between 0.5 and 30, not {rate:g}")
        if not 1 <= budget <= 16:
            raise ValueError(f"{ENV_BUDGET} must be between 1 and 16, not {budget}")
        mode = str(env.get(ENV_TF) or cls.tf).strip().lower()
        if mode not in TF_MODES:
            raise ValueError(f"{ENV_TF} must be one of {', '.join(TF_MODES)}, not '{mode}'")
        return cls(enabled=raw in ("1", "true", "on", "yes", ""), rate_hz=rate, budget=budget,
                   tf=mode)

    def describe(self) -> str:
        if not self.enabled:
            return f"off ({ENV_ENABLED}=0)"
        return (f"on demand, {self.rate_hz:g} Hz, at most {self.budget} cameras at once, "
                f"transforms: {self.tf}")


# --------------------------------------------------------------------------- #
#  Where the renderer had the camera
# --------------------------------------------------------------------------- #
def base_pose(position: Sequence[float], orientation_wxyz: Sequence[float],
              hull_m: float) -> frames.Pose:
    """``base_link`` in the world from the pose of the chassis body.

    The chassis body has its origin in the centre of the hull, ``hull_m`` above
    the ground under it; ``base_link`` is that point on the ground, and it is
    fixed to the body.  Nothing is flattened: if the chassis pitches or rolls,
    so does ``base_link``, and the cameras on it with it.
    """
    q = frames.from_wxyz(orientation_wxyz)
    down = frames.rotate(q, (0.0, 0.0, -float(hull_m)))
    return ((position[0] + down[0], position[1] + down[1], position[2] + down[2]), q)


def pose_from_view(view: Sequence[float], metres_per_unit: float = 1.0) -> frames.Pose:
    """The pose of the OPTICAL frame in the world from the renderer's view
    transform: 16 numbers, USD's row-major 4 x 4 for row vectors, that is
    ``p_camera = p_world * V``.  A USD camera looks along its -Z with +Y up.

    The camera stands where ``p_world * V`` is the origin.  That is solved
    with the INVERSE of the upper 3 x 3, not with its transpose: the axes of an
    authored camera are written with six digits and are orthogonal to about
    one part in a million, which the transpose would turn into a tenth of a
    millimetre for every hundred metres from the world's origin.
    """
    r = [[float(view[4 * row + col]) for col in range(3)] for row in range(3)]
    t = [float(view[12]), float(view[13]), float(view[14])]
    # The camera's axes in the world are the COLUMNS of r.
    columns = []
    for col in range(3):
        axis = [r[0][col], r[1][col], r[2][col]]
        length = sum(v * v for v in axis) ** 0.5 or 1.0
        columns.append([v / length for v in axis])
    right, up, back = columns
    # position * r = -t  ->  position = -t * r^-1 (cofactors; r is far from singular).
    cofactor = [[r[(i + 1) % 3][(j + 1) % 3] * r[(i + 2) % 3][(j + 2) % 3]
                 - r[(i + 1) % 3][(j + 2) % 3] * r[(i + 2) % 3][(j + 1) % 3]
                 for j in range(3)] for i in range(3)]
    determinant = sum(r[0][j] * cofactor[0][j] for j in range(3))
    if abs(determinant) < 1e-12:
        raise ValueError("the view transform has no inverse")
    # (r^-1)[j][k] = cofactor[k][j] / determinant
    position = tuple(-sum(t[j] * cofactor[k][j] for j in range(3)) / determinant * metres_per_unit
                     for k in range(3))
    optical = [[right[k], -up[k], -back[k]] for k in range(3)]
    return (position, frames.from_matrix(optical))            # type: ignore[return-value]


def pose_error(a: frames.Pose, b: frames.Pose) -> Tuple[float, float]:
    """(metres, degrees) between two poses."""
    return frames.distance(a[0], b[0]), frames.angle_deg(a[1], b[1])


# --------------------------------------------------------------------------- #
#  The steps of the simulation
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class Step:
    sim_s: Optional[float]                   # simulated seconds, as Isaac counts them
    wall_s: float                            # the clock when this state was read
    stamp: Stamp                             # the same, as a message carries it
    poses: Dict[str, frames.Pose]            # tractor -> base_link in the world


class StepHistory:
    """Where every tractor was at the last steps, to be joined with frames that
    show one of them."""

    def __init__(self, keep: int = HISTORY_STEPS) -> None:
        self._steps: Deque[Step] = deque(maxlen=keep)

    def __len__(self) -> int:
        return len(self._steps)

    def clear(self) -> None:
        self._steps.clear()

    def note(self, sim_s: Optional[float], wall_s: float,
             poses: Dict[str, frames.Pose]) -> Step:
        step = Step(sim_s, wall_s, stamp_of(wall_s), poses)
        last = self._steps[-1] if self._steps else None
        if last is not None and sim_s is not None and last.sim_s is not None:
            if sim_s < last.sim_s:           # the simulated clock began again
                self._steps.clear()
            elif sim_s == last.sim_s:        # time stood still: the same state, read again
                self._steps.pop()
        self._steps.append(step)
        return step

    def newest(self) -> Optional[Step]:
        return self._steps[-1] if self._steps else None

    def spacing_s(self) -> Optional[float]:
        """The usual simulated time between two steps (the smallest seen)."""
        times = [s.sim_s for s in self._steps if s.sim_s is not None]
        gaps = [b - a for a, b in zip(times, times[1:]) if b > a]
        return min(gaps) if gaps else None

    def at(self, sim_s: float) -> Optional[Tuple[Step, int]]:
        """The step with this simulated time and how many came after it; None
        when it is none of the remembered ones."""
        spacing = self.spacing_s()
        tolerance = 0.45 * spacing if spacing else 1e-4
        for behind, step in enumerate(reversed(self._steps)):
            if step.sim_s is None:
                continue
            if abs(step.sim_s - sim_s) <= tolerance:
                return step, behind
            if step.sim_s < sim_s - tolerance:
                return None
        return None

    def around(self, step: Step, reach: int = 2) -> Dict[int, Step]:
        """The steps before (negative) and after ``step``, for the check that
        the joined step is the right one and not a neighbour."""
        steps = list(self._steps)
        try:
            index = steps.index(step)
        except ValueError:
            return {}
        return {offset: steps[index + offset] for offset in range(-reach, reach + 1)
                if 0 <= index + offset < len(steps)}


# --------------------------------------------------------------------------- #
#  Who is subscribed
# --------------------------------------------------------------------------- #
class Demand:
    """Which cameras are wanted now: those with a subscriber, and for a short
    while those that had one.  Not more than the budget: a camera that is being
    rendered keeps its place, the others come in the order they were asked for.
    """

    def __init__(self, budget: int, linger_s: float = LINGER_S) -> None:
        self.budget, self.linger_s = int(budget), float(linger_s)
        self._since: Dict[Key, float] = {}           # first asked for
        self._last: Dict[Key, float] = {}            # last seen with a subscriber
        self.wanted: List[Key] = []
        self.refused: List[Key] = []

    def forget(self) -> None:
        self._since.clear()
        self._last.clear()
        self.wanted, self.refused = [], []

    def update(self, now: float, subscribers: Mapping[Key, int]) -> Tuple[List[Key], List[Key]]:
        for key, count in subscribers.items():
            if count > 0:
                self._since.setdefault(key, now)
                self._last[key] = now
        for key in list(self._last):
            if key not in subscribers or now - self._last[key] > self.linger_s:
                self._last.pop(key, None)
                self._since.pop(key, None)
        running = [key for key in self.wanted if key in self._last]
        waiting = sorted((key for key in self._last if key not in running),
                         key=lambda key: (self._since[key], key))
        ordered = running + waiting
        self.wanted, self.refused = ordered[:self.budget], ordered[self.budget:]
        return self.wanted, self.refused


class Rate:
    """How often something happened in the last seconds."""

    def __init__(self, window_s: float = 5.0) -> None:
        self.window_s, self.total = window_s, 0
        self._times: Deque[float] = deque()

    def tick(self, now: float) -> None:
        self.total += 1
        self._times.append(now)
        self._trim(now)

    def _trim(self, now: float) -> None:
        while self._times and now - self._times[0] > self.window_s:
            self._times.popleft()

    def hz(self, now: float) -> float:
        self._trim(now)
        if len(self._times) < 2:
            return 0.0
        return (len(self._times) - 1) / max(1e-6, self._times[-1] - self._times[0])


class Worst:
    """The last value and the largest one."""

    def __init__(self) -> None:
        self.count, self.last, self.max = 0, None, None

    def add(self, value: float) -> None:
        self.count += 1
        self.last = value
        self.max = value if self.max is None else max(self.max, value)

    def report(self, digits: int) -> Dict[str, Any]:
        return {"last": None if self.last is None else round(self.last, digits),
                "max": None if self.max is None else round(self.max, digits)}


# --------------------------------------------------------------------------- #
#  The publisher
# --------------------------------------------------------------------------- #
class RosCameras:
    """Decides what is rendered and sent.  ``wire`` sends it (``RclpyWire``);
    ``sensors`` renders it (``onboard.OnboardSensors``).

    ``sim_time_of(reference)``: Isaac's simulated seconds of a frame's
    reference time, or None.  ``clock``: seconds since 1970, as the stamps are.
    """

    def __init__(self, sensors: Any, wire: Any, settings: Settings, *, scale: float,
                 hull_m: float, network: Optional[Dict[str, Any]] = None,
                 sim_time_of: Optional[Callable[[Tuple[int, int]], Optional[float]]] = None,
                 clock: Callable[[], float] = time.time,
                 monotonic: Callable[[], float] = time.monotonic, trace: bool = False) -> None:
        self.sensors, self.wire, self.settings = sensors, wire, settings
        self.scale, self.hull_m = float(scale), float(hull_m)
        self.network = dict(network or {})
        self._sim_time_of = sim_time_of
        self._clock, self._monotonic = clock, monotonic
        self.history = StepHistory()
        self.demand = Demand(settings.budget)
        self._tractors: List[str] = []
        self._cameras: List[Key] = []                    # those that exist on the stage
        self._claimed: List[Key] = []                    # asked of the renderer
        self._rendered: List[Key] = []                   # granted by it
        self._failed: Dict[Key, float] = {}              # could not be rendered -> try again at
        self._subscribers: Dict[Key, Tuple[int, int]] = {}
        self._tf_listeners = 0
        self._next_poll = self._next_send = self._next_info = 0.0
        self._last_reference: Dict[Key, Any] = {}
        self._last_tf: Dict[str, Stamp] = {}
        self._rates: Dict[Key, Rate] = {}
        self._last_stamp: Dict[Key, float] = {}
        self.sent = {"images": 0, "camera_info": 0, "transforms": 0, "static": 0}
        self.skipped = {"not_ready": 0, "same_frame": 0, "no_pose": 0, "unknown_step": 0,
                        "disagrees": 0}
        self._withheld: Dict[Key, int] = {}              # frames in a row that were not sent
        self._again: List[Key] = []                      # cameras whose next frame is taken at once
        self._unknown = 0                                # frames in a row of an unknown step
        self.sync = {EXACT: 0, NEWEST: 0}
        self.lag_steps, self.lag_s = Worst(), Worst()
        self.check_m, self.check_deg = Worst(), Worst()
        self.checked = 0
        self.outside = 0
        self.outside_recent: Deque[Dict[str, Any]] = deque(maxlen=OUTSIDE_KEPT)
        self.intrinsics_px = Worst()
        self.problems: List[str] = []
        #: With ``trace``: one line per picture sent, for the self-test's report.
        self.trace: Optional[Deque[Dict[str, Any]]] = deque(maxlen=4000) if trace else None

    # ------------------------------------------------------------ the stage --
    def on_stage_built(self, tractors: Iterable[str]) -> None:
        """The stage is new: other camera prims, no render product left."""
        known = [str(t) for t in tractors]
        paths = getattr(self.sensors, "paths", {})
        cameras = [(t, camera) for t in known for camera, mount in frames.CAMERAS.items()
                   if (t, mount) in paths]
        for key in self._cameras:
            if key not in cameras:
                self._call(self.wire.withdraw, *key)
        for key in cameras:
            if key not in self._cameras:
                self._call(self.wire.advertise, *key)
        self._tractors, self._cameras = known, cameras
        self._claimed, self._rendered, self._failed = [], [], {}
        self._last_reference.clear()
        self._subscribers = {}
        self.demand.forget()
        self.history.clear()
        self._next_poll = 0.0
        self._send_static()

    def _send_static(self) -> None:
        if self.settings.tf == "off" or not self._tractors:
            return
        stamp = stamp_of(self._clock())
        transforms: List[Dict[str, Any]] = []
        for tractor in self._tractors:
            if self.settings.tf == "full":
                transforms.append({"parent": MAP_FRAME, "child": frame(tractor, "odom"),
                                   "translation": [0.0, 0.0, 0.0],
                                   "rotation": list(frames.IDENTITY)})
            if any(key[0] == tractor for key in self._cameras):
                transforms.extend(frames.fixed_transforms(
                    self.sensors.manifest, lambda name, t=tractor: frame(t, name), self.scale))
        if transforms and self._call(self.wire.send_static, stamp, transforms):
            self.sent["static"] += 1

    # --------------------------------------------------------- every update --
    def after_update(self, sim_s: Optional[float],
                     poses: Callable[[], Dict[str, Tuple[Sequence[float], Sequence[float]]]]
                     ) -> None:
        """Once per app update, right after it.  ``sim_s``: Isaac's simulated
        seconds now.  ``poses``: tractor -> (position, orientation w x y z) of
        the chassis body, read from the physics engine now; called only while
        somebody listens."""
        if not self.settings.enabled or not self._cameras:
            return
        now = self._monotonic()
        if now >= self._next_poll:
            self._next_poll = now + POLL_S
            self._count_subscribers(now)
        moving_tf = self.settings.tf == "full" and (self._tf_listeners > 0 or bool(self._rendered))
        if not self._rendered and not moving_tf:
            self._info_alone(now)
            return
        wall = self._clock()
        try:
            measured = poses()
        except Exception as exc:                                 # noqa: BLE001
            self._problem(f"poses not read: {type(exc).__name__}: {exc}")
            measured = {}
        self.history.note(sim_s, wall, {
            tractor: base_pose(position, orientation, self.hull_m)
            for tractor, (position, orientation) in measured.items()})
        if now < self._next_send:
            if self._again:
                # The frame after one that was withheld: not a period later.
                self._send(now, False, list(self._again))
            return
        period = 1.0 / self.settings.rate_hz
        self._next_send = self._next_send + period if now - self._next_send < period else now + period
        del self._again[:]
        self._send(now, moving_tf)
        self._info_alone(now)

    def _count_subscribers(self, now: float) -> None:
        counts: Dict[Key, Tuple[int, int]] = {}
        for key in self._cameras:
            try:
                counts[key] = tuple(int(n) for n in self.wire.subscribers(*key))   # type: ignore
            except Exception as exc:                             # noqa: BLE001
                self._problem(f"subscribers not counted: {type(exc).__name__}: {exc}")
                counts[key] = (0, 0)
        self._subscribers = counts
        try:
            self._tf_listeners = int(self.wire.tf_listeners())
        except Exception:                                        # noqa: BLE001
            self._tf_listeners = 0
        wanted, _ = self.demand.update(now, {key: n[0] for key, n in counts.items()})
        ask = [key for key in wanted if self._failed.get(key, 0.0) <= now]
        if ask == self._claimed and len(self._rendered) == len(ask):
            return
        granted = self.sensors.claim(
            CONSUMER, [(tractor, frames.CAMERAS[camera]) for tractor, camera in ask], extras=True)
        granted_keys = {(tractor, mount) for tractor, mount in granted}
        self._claimed = ask
        self._rendered = [key for key in ask if (key[0], frames.CAMERAS[key[1]]) in granted_keys]
        for key in ask:
            if key not in self._rendered:
                self._failed[key] = now + RETRY_S
                self._problem(f"{key[0]} {key[1]} camera could not be rendered")
            else:
                self._failed.pop(key, None)
        for key in list(self._last_reference):
            if key not in self._rendered:
                self._last_reference.pop(key, None)
                self._withheld.pop(key, None)

    def _send(self, now: float, moving_tf: bool, only: Optional[List[Key]] = None) -> None:
        """``only``: the cameras whose last frame was withheld, between two
        periods; a frame that is not there yet is then no event to count."""
        pictures = []
        for key in (self._rendered if only is None else [k for k in only if k in self._rendered]):
            tractor, camera = key
            picture = self.sensors.frame(tractor, frames.CAMERAS[camera])
            if picture is None:
                self.skipped["not_ready"] += only is None
                continue
            reference = picture.get("reference")
            if reference is not None and reference == self._last_reference.get(key):
                self.skipped["same_frame"] += only is None
                continue
            step, how, behind = self._join(reference)
            if step is None:
                self.skipped["unknown_step"] += 1
                continue
            if tractor not in step.poses:
                self.skipped["no_pose"] += 1
                continue
            self._last_reference[key] = reference
            fit = self._fit(key, picture, step)
            if fit is not None and not fit["inside"] \
                    and self._withheld.get(key, 0) < WITHHOLD_FRAMES:
                # The renderer's camera stands where another step had it: a
                # picture with the pose of another moment is not sent.
                self._withheld[key] = self._withheld.get(key, 0) + 1
                self.skipped["disagrees"] += 1
                self.outside_recent.append(self._outside(key, step, fit, behind, sent=False))
                if key not in self._again:
                    self._again.append(key)
                continue
            if fit is None or fit["inside"]:
                self._withheld.pop(key, None)
            if key in self._again:
                self._again.remove(key)
            pictures.append((key, picture, step, how, behind, fit))
        # The transforms first: whoever receives a picture finds its frame.
        transforms: Dict[Tuple[str, Stamp], Step] = {}
        for key, _, step, _, _, _ in pictures:
            transforms.setdefault((key[0], step.stamp), step)
        if moving_tf:
            newest = self.history.newest()
            pictured = {tractor for tractor, _ in transforms}
            if newest is not None:
                for tractor in newest.poses:
                    if tractor not in pictured:
                        transforms[(tractor, newest.stamp)] = newest
        if self.settings.tf == "full":
            self._send_transforms([(tractor, step) for (tractor, _), step in transforms.items()])
        for key, picture, step, how, behind, fit in pictures:
            self._send_picture(now, key, picture, step, how, behind, fit)

    def _join(self, reference: Any) -> Tuple[Optional[Step], str, Optional[int]]:
        """The step a frame shows: (step, how it was found, steps since then).

        Isaac names the state, and it is one that is remembered: that step.
        It names one that is not (rendered before anybody listened, or too long
        ago): no step, and the frame is not sent -- a picture with the pose of
        another moment would be worse than a picture less.  If that goes on,
        or Isaac names nothing at all, the newest step is taken and said.
        """
        if reference is not None and self._sim_time_of is not None:
            try:
                sim_s = self._sim_time_of(reference)
            except Exception as exc:                             # noqa: BLE001
                self._problem(f"reference time not read: {type(exc).__name__}: {exc}")
                sim_s = None
            if sim_s is not None:
                found = self.history.at(float(sim_s))
                if found is not None:
                    self._unknown = 0
                    return found[0], EXACT, found[1]
                self._unknown += 1
                if self._unknown <= UNKNOWN_STEPS:
                    return None, EXACT, None
                self._problem("the frames' reference times match no remembered step: "
                              "stamped with the newest step instead")
        return self.history.newest(), NEWEST, None

    def _send_transforms(self, transforms: List[Tuple[str, Step]]) -> None:
        messages = []
        for tractor, step in transforms:
            if self._last_tf.get(tractor) == step.stamp:          # never one stamp twice
                continue
            self._last_tf[tractor] = step.stamp
            position, rotation = step.poses[tractor]
            messages.append({"stamp": step.stamp, "parent": frame(tractor, "odom"),
                             "child": frame(tractor, frames.BASE_FRAME),
                             "translation": list(position), "rotation": list(rotation)})
        if messages and self._call(self.wire.send_tf, messages):
            self.sent["transforms"] += len(messages)

    def _send_picture(self, now: float, key: Key, picture: Dict[str, Any], step: Step,
                      how: str, behind: Optional[int],
                      fit: Optional[Dict[str, Any]] = None) -> None:
        tractor, camera = key
        mount = self.sensors.manifest["mounts"][frames.CAMERAS[camera]]
        optical = frame(tractor, frames.optical_frame(camera))
        if not self._call(self.wire.send_image, tractor, camera, step.stamp, optical,
                          picture["rgb"]):
            return
        self._call(self.wire.send_info, tractor, camera, step.stamp, optical,
                   frames.camera_info(mount))
        self.sent["images"] += 1
        self.sent["camera_info"] += 1
        self._rates.setdefault(key, Rate()).tick(now)
        self._last_stamp[key] = step.wall_s
        self.sync[how] += 1
        newest = self.history.newest()
        if behind is not None:
            self.lag_steps.add(float(behind))
            if newest is not None:
                self.lag_s.add(newest.wall_s - step.wall_s)
        line: Dict[str, Any] = {"tractor": tractor, "camera": camera, "stamp": step.wall_s,
                                "sync": how, "lag_steps": behind}
        self._check(key, picture, step, mount, line, fit, behind)
        if self.trace is not None:
            self.trace.append(line)

    def _fit(self, key: Key, picture: Dict[str, Any], step: Step) -> Optional[Dict[str, Any]]:
        """The optical frame these transforms give at the step's stamp, against
        the camera the renderer says it used for this very frame.  None where
        the renderer does not say."""
        view = picture.get("view")
        if view is None:
            return None
        try:
            mount = self.sensors.manifest["mounts"][frames.CAMERAS[key[1]]]
            seen = pose_from_view(view, float(picture.get("metres_per_unit") or 1.0))
            mounted = frames.optical_in_base(mount, self.scale)
            metres, degrees = pose_error(frames.compose(step.poses[key[0]], mounted), seen)
        except Exception as exc:                                 # noqa: BLE001
            self._problem(f"pose check failed: {type(exc).__name__}: {exc}")
            return None
        return {"metres": metres, "degrees": degrees, "seen": seen, "mounted": mounted,
                "inside": metres <= CHECK_TOLERANCE_M and degrees <= CHECK_TOLERANCE_DEG}

    def _check(self, key: Key, picture: Dict[str, Any], step: Step, mount: Dict[str, Any],
               line: Dict[str, Any], fit: Optional[Dict[str, Any]],
               behind: Optional[int]) -> None:
        """The account of a picture that was sent: how well its frame fits the
        renderer's camera."""
        if fit is None:
            return
        try:
            seen, mounted = fit["seen"], fit["mounted"]
            metres, degrees = fit["metres"], fit["degrees"]
            self.check_m.add(metres)
            self.check_deg.add(degrees)
            self.checked += 1
            line["check_m"], line["check_deg"] = round(metres, 5), round(degrees, 4)
            if not fit["inside"]:
                self.outside += 1
                self.outside_recent.append(self._outside(key, step, fit, behind, sent=True))
            if self.trace is not None:
                # Would a neighbouring step have fitted as well?  Then the join
                # proves nothing.  While the tractor turns, it does not.
                line["neighbours_deg"] = {
                    offset: round(pose_error(frames.compose(other.poses[key[0]], mounted),
                                             seen)[1], 4)
                    for offset, other in self.history.around(step).items()
                    if key[0] in other.poses}
                line["neighbours_m"] = {
                    offset: round(pose_error(frames.compose(other.poses[key[0]], mounted),
                                             seen)[0], 5)
                    for offset, other in self.history.around(step).items()
                    if key[0] in other.poses}
            aperture, focal = picture.get("aperture_mm"), picture.get("focal_mm")
            if aperture and focal:
                fx = mount["width_px"] * focal / aperture[0]
                self.intrinsics_px.add(abs(fx - mount["intrinsics"]["fx"]))
                line["fx_px"] = round(fx, 3)
        except Exception as exc:                                 # noqa: BLE001
            self._problem(f"pose check failed: {type(exc).__name__}: {exc}")

    def _outside(self, key: Key, step: Step, fit: Dict[str, Any], behind: Optional[int],
                 sent: bool) -> Dict[str, Any]:
        """A frame that does not fit the renderer's camera: how far off, how
        fast the tractor was, and whether the step before or after would have
        fitted (then the frame named a neighbour of its own step; if none fits,
        the renderer drew a state that no step had).  ``sent``: whether it went
        out all the same."""
        mounted, seen = fit["mounted"], fit["seen"]
        line = {"check_m": round(fit["metres"], 5), "check_deg": round(fit["degrees"], 4),
                "lag_steps": behind}
        around = self.history.around(step)
        fits = {offset: [round(value, 5 - index) for index, value in enumerate(pose_error(
                    frames.compose(other.poses[key[0]], mounted), seen))]
                for offset, other in around.items() if key[0] in other.poses}
        before = around.get(-1)
        speed = None
        if before is not None and key[0] in before.poses and step.sim_s is not None \
                and before.sim_s is not None and step.sim_s > before.sim_s:
            speed = round(frames.distance(step.poses[key[0]][0], before.poses[key[0]][0])
                          / (step.sim_s - before.sim_s), 3)
        return {"stamp": round(step.wall_s, 3), "tractor": key[0], "camera": key[1],
                "sent": sent, "metres": line["check_m"], "degrees": line["check_deg"],
                "lag_steps": line.get("lag_steps"), "speed_mps": speed,
                "step_s": None if before is None or step.sim_s is None or before.sim_s is None
                else round(step.sim_s - before.sim_s, 5),
                "other_steps_m_deg": fits}

    def _info_alone(self, now: float) -> None:
        """Somebody who asked for the calibration alone gets it; no picture is
        rendered for that."""
        if now < self._next_info:
            return
        self._next_info = now + INFO_ALONE_S
        stamp = stamp_of(self._clock())
        for key in self._cameras:
            if key in self._rendered or self._subscribers.get(key, (0, 0))[1] <= 0:
                continue
            tractor, camera = key
            mount = self.sensors.manifest["mounts"][frames.CAMERAS[camera]]
            if self._call(self.wire.send_info, tractor, camera, stamp,
                          frame(tractor, frames.optical_frame(camera)), frames.camera_info(mount)):
                self.sent["camera_info"] += 1

    # ------------------------------------------------------------- the rest --
    def _call(self, function: Callable[..., Any], *args: Any) -> bool:
        try:
            function(*args)
            return True
        except Exception as exc:                                 # noqa: BLE001
            self._problem(f"{getattr(function, '__name__', 'ros')}: {type(exc).__name__}: {exc}")
            return False

    def _problem(self, text: str) -> None:
        text = text[:200]
        if text not in self.problems:
            self.problems.append(text)
            del self.problems[:-8]

    def state_of(self, key: Key) -> str:
        if key in self._rendered:
            return PUBLISHING if key in self._rates and self._rates[key].total else STARTING
        if key in self.demand.refused:
            return REFUSED
        if key in self._claimed or self._failed.get(key):
            return FAILED if self._subscribers.get(key, (0, 0))[0] > 0 else IDLE
        return IDLE

    def stats(self) -> Dict[str, Any]:
        """This publisher's own account, for HARVEST's telemetry.  Counts and
        states; never a picture."""
        if not self.settings.enabled:
            return {"schema": SCHEMA, "enabled": False,
                    "reason": f"switched off ({ENV_ENABLED}=0)"}
        now = self._monotonic()
        streams: Dict[str, Dict[str, Any]] = {}
        for key in self._cameras:
            tractor, camera = key
            rate = self._rates.get(key)
            streams.setdefault(tractor, {})[camera] = {
                "state": self.state_of(key),
                "subscribers": self._subscribers.get(key, (0, 0))[0],
                "published": rate.total if rate else 0,
                "rate_hz": round(rate.hz(now), 2) if rate else 0.0,
                "last_stamp_unix": (round(self._last_stamp[key], 3)
                                    if key in self._last_stamp else None)}
        joined = self.sync[EXACT] + self.sync[NEWEST]
        return {
            "schema": SCHEMA, "enabled": True, "mode": "on_demand",
            "network": self.network, "rate_hz": self.settings.rate_hz,
            "budget": self.settings.budget, "tf": self.settings.tf, "encoding": ENCODING,
            "qos": QOS, "rendering": len(self._rendered), "streams": streams,
            "sent": dict(self.sent), "skipped": dict(self.skipped),
            "sync": {"mode": (None if not joined else EXACT if not self.sync[NEWEST] else
                              NEWEST if not self.sync[EXACT] else "mixed"),
                     **self.sync,
                     "lag_steps": self.lag_steps.report(0), "lag_s": self.lag_s.report(4)},
            "tf_check": {"frames": self.checked, "metres": self.check_m.report(5),
                         "degrees": self.check_deg.report(4),
                         "tolerance": {"metres": CHECK_TOLERANCE_M, "degrees": CHECK_TOLERANCE_DEG},
                         "outside": self.outside, "withheld": self.skipped["disagrees"],
                         "recent_outside": list(self.outside_recent),
                         "against": "the camera the renderer used for the frame (CameraParams)"},
            "intrinsics_check_px": self.intrinsics_px.report(3),
            "problems": list(self.problems[-3:]) + list(getattr(self.sensors, "problems", [])[-2:]),
        }

    def close(self) -> None:
        try:
            self.sensors.claim(CONSUMER, ())
        except Exception:                                        # noqa: BLE001
            pass
        self._rendered, self._claimed = [], []


# --------------------------------------------------------------------------- #
#  ROS 2
# --------------------------------------------------------------------------- #
class RclpyWire:
    """The messages, on Isaac's own rclpy.  Created after ``rclpy.init()``.

    RELIABLE, because a default subscriber (RViz2, ``ros2 topic echo``) asks
    for that and would get nothing from a best-effort writer; KEEP_LAST 1,
    because a picture that was not taken in time is not waited for.
    """

    def __init__(self, node: Any) -> None:
        from array import array                                  # noqa: PLC0415

        from geometry_msgs.msg import TransformStamped           # noqa: PLC0415
        from rclpy.qos import (DurabilityPolicy, HistoryPolicy,   # noqa: PLC0415
                               QoSProfile, ReliabilityPolicy)
        from sensor_msgs.msg import CameraInfo, Image            # noqa: PLC0415
        from tf2_msgs.msg import TFMessage                        # noqa: PLC0415
        self.node = node
        self._array, self._Image, self._CameraInfo = array, Image, CameraInfo
        self._TFMessage, self._Transform = TFMessage, TransformStamped
        self._qos = QoSProfile(reliability=ReliabilityPolicy.RELIABLE,
                               durability=DurabilityPolicy.VOLATILE,
                               history=HistoryPolicy.KEEP_LAST, depth=1)
        self._tf = node.create_publisher(TFMessage, "/tf", QoSProfile(
            reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.VOLATILE,
            history=HistoryPolicy.KEEP_LAST, depth=100))
        self._tf_static = node.create_publisher(TFMessage, "/tf_static", QoSProfile(
            reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.TRANSIENT_LOCAL,
            history=HistoryPolicy.KEEP_LAST, depth=1))
        self._publishers: Dict[Key, Dict[str, Any]] = {}

    def advertise(self, tractor: str, camera: str) -> None:
        if (tractor, camera) in self._publishers:
            return
        self._publishers[(tractor, camera)] = {
            IMAGE: self.node.create_publisher(self._Image, topic(tractor, camera, IMAGE),
                                              self._qos),
            INFO: self.node.create_publisher(self._CameraInfo, topic(tractor, camera, INFO),
                                             self._qos)}

    def withdraw(self, tractor: str, camera: str) -> None:
        for publisher in (self._publishers.pop((tractor, camera), None) or {}).values():
            self.node.destroy_publisher(publisher)

    def subscribers(self, tractor: str, camera: str) -> Tuple[int, int]:
        publishers = self._publishers[(tractor, camera)]
        return (publishers[IMAGE].get_subscription_count(),
                publishers[INFO].get_subscription_count())

    def tf_listeners(self) -> int:
        return self._tf.get_subscription_count()

    @staticmethod
    def _stamp(header: Any, stamp: Stamp, frame_id: str) -> None:
        header.stamp.sec, header.stamp.nanosec = int(stamp[0]), int(stamp[1])
        header.frame_id = frame_id

    def send_image(self, tractor: str, camera: str, stamp: Stamp, frame_id: str,
                   rgb: Any) -> None:
        message = self._Image()
        self._stamp(message.header, stamp, frame_id)
        message.height, message.width = int(rgb.shape[0]), int(rgb.shape[1])
        message.encoding, message.is_bigendian = ENCODING, 0
        message.step = message.width * 3
        message.data = self._array("B", rgb.tobytes())
        self._publishers[(tractor, camera)][IMAGE].publish(message)

    def send_info(self, tractor: str, camera: str, stamp: Stamp, frame_id: str,
                  info: Dict[str, Any]) -> None:
        message = self._CameraInfo()
        self._stamp(message.header, stamp, frame_id)
        message.width, message.height = info["width"], info["height"]
        message.distortion_model = info["distortion_model"]
        message.d, message.k, message.r, message.p = info["d"], info["k"], info["r"], info["p"]
        self._publishers[(tractor, camera)][INFO].publish(message)

    def _transforms(self, stamp: Optional[Stamp], transforms: List[Dict[str, Any]]) -> Any:
        message = self._TFMessage()
        for entry in transforms:
            transform = self._Transform()
            self._stamp(transform.header, entry.get("stamp") or stamp, entry["parent"])
            transform.child_frame_id = entry["child"]
            t, q = transform.transform.translation, transform.transform.rotation
            t.x, t.y, t.z = (float(v) for v in entry["translation"])
            q.x, q.y, q.z, q.w = (float(v) for v in entry["rotation"])
            message.transforms.append(transform)
        return message

    def send_tf(self, transforms: List[Dict[str, Any]]) -> None:
        self._tf.publish(self._transforms(None, transforms))

    def send_static(self, stamp: Stamp, transforms: List[Dict[str, Any]]) -> None:
        # All of them each time: a late subscriber receives the last message only.
        self._tf_static.publish(self._transforms(stamp, transforms))


def network_facts(env: Optional[Mapping[str, str]] = None) -> Dict[str, Any]:
    """On which ROS 2 network this process speaks, as its environment says."""
    env = os.environ if env is None else env
    return {"domain_id": str(env.get("ROS_DOMAIN_ID", "0")),
            "scope": str(env.get("HARVEST_DDS_SCOPE", "lan")),
            "rmw": str(env.get("RMW_IMPLEMENTATION", "<default>")),
            "where": "Isaac Sim's own ROS 2 node, on the host"}


__all__ = ["CONSUMER", "Demand", "ENCODING", "ENV_BUDGET", "ENV_ENABLED", "ENV_HZ", "ENV_TF",
           "EXACT", "FAILED", "IDLE", "IMAGE", "INFO", "LINGER_S", "MAP_FRAME", "NEWEST",
           "PUBLISHING", "QOS", "REFUSED", "Rate", "RclpyWire", "RosCameras", "SCHEMA",
           "STARTING", "Settings", "Step", "StepHistory", "TF_MODES", "TYPES", "base_pose",
           "frame", "network_facts", "pose_error", "pose_from_view", "safe_name", "stamp_of",
           "topic"]
