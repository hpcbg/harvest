"""Onboard cameras in Isaac Sim: real camera prims on the chassis, native RGB.

Runs ONLY on the Kit simulation thread.

* ``author(stage, world)`` -- on the stopped stage, one ``UsdGeom.Camera`` per
  mount (``farm/sensors.py``) as a CHILD OF THE CHASSIS rigid body, so PhysX
  moves it with the vehicle.  A camera prim costs nothing until it is rendered.
* ``request(tractor, mounts)`` -- allocate a render product and an RGB
  annotator for exactly those cameras.  ``release()`` frees them.  Nothing is
  rendered for a mount nobody asked for.
* ``frames()`` -- the newest RGB arrays of the requested mounts.
* ``claim(consumer, cameras)`` -- the same for somebody else at the same time:
  the operator's view (or the data-set recorder) is ``request``, the ROS 2
  publisher (``ros_cameras.py``) claims under its own name.  A camera two of
  them want is rendered once; one that nobody wants any more is freed.
* ``frame(tractor, mount)`` -- pixels together with ISAAC'S OWN account of the
  frame: the time of the state it shows and the camera it was rendered with.

The spectator camera, the viewport and the browser preview are not touched:
these are separate render products of separate cameras.

GEOMETRY.  The mounts are tractor-local metres for the modelled vehicle
(``farm/vehicle.py``).  The PhysX proxy is that vehicle scaled by
``model.wheel_radius / VEHICLE.wheel_radius_m`` (see ``robots.py``), so the
mount translation is scaled the same way and expressed in the chassis body's
frame, whose origin is the hull centre.  Orientation and intrinsics are not
scaled.  ``check_intrinsics`` compares what was authored in USD with the
manifest.

Mounts are authored for the procedural vehicle only; a USD vehicle model has
its own base-link frame and gets no cameras (reported, not guessed).
"""
from __future__ import annotations

import math
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from harvest_integrations.farm import sensors
from harvest_integrations.farm.vehicle import VEHICLE

_APERTURE_MM = 20.955
RENDERER_ID = "isaac-sim-rtx"
_LOG = "[harvest-onboard]"
#: (tractor, mount): one camera.
Key = Tuple[str, str]
#: Under this name ``request`` claims: the operator's view and the data-set
#: recorder, of which a process has one.
OPERATOR = "operator"
#: What a frame brings beside its pixels when asked to -> Isaac's annotator.
EXTRAS = {"reference": "ReferenceTime", "camera": "CameraParams"}


def vehicle_scale(model: Any) -> float:
    return float(model.wheel_radius) / float(VEHICLE["wheel_radius_m"])


def hull_z(model: Any) -> float:
    body = model.body
    return float(body.get("ground_clearance_m", 0.22)) + float(body.get("height_m", 1.0)) / 2.0


def usd_camera_params(mount: Dict[str, Any]) -> Dict[str, float]:
    """Pinhole parameters as USD stores them (mm apertures, focal length)."""
    focal = _APERTURE_MM / (2.0 * math.tan(math.radians(mount["hfov_deg"]) / 2.0))
    return {"focal_length": focal, "horizontal_aperture": _APERTURE_MM,
            "vertical_aperture": _APERTURE_MM * mount["height_px"] / mount["width_px"],
            "near": float(mount["near_m"]), "far": float(mount["far_m"])}


def chassis_transform(mount: Dict[str, Any], scale: float, hull: float
                      ) -> Tuple[List[List[float]], List[float]]:
    """(rows, translation) of the camera in the chassis frame, USD convention:
    a USD camera looks along -Z with +Y up, so its axes are (right, -down,
    -forward) of the mount's optical frame.  ``rows`` are those axes."""
    r = mount["rotation_body_from_camera"]
    col = lambda k: [r[0][k], r[1][k], r[2][k]]             # noqa: E731
    right, down, forward = col(0), col(1), col(2)
    rows = [right, [-v for v in down], [-v for v in forward]]
    t = mount["translation_m"]
    return rows, [t[0] * scale, t[1] * scale, t[2] * scale - hull]


class OnboardSensors:
    def __init__(self, model: Any, cfg: Optional[Dict[str, Any]] = None) -> None:
        self.model = model
        self.manifest = sensors.manifest(cfg)
        self.scale = vehicle_scale(model)
        self.paths: Dict[Tuple[str, str], str] = {}
        self.problems: List[str] = []
        #: What ``request`` asked for (the operator's view): (tractor, mounts).
        self.active: Optional[Tuple[str, Tuple[str, ...]]] = None
        self._claims: Dict[str, Tuple[Key, ...]] = {}       # consumer -> the cameras it wants
        self._streams: Dict[Key, Dict[str, Any]] = {}       # camera -> render product, annotators
        self.markers_hidden = False
        self.allocations = 0                                # render products made ...
        self.releases = 0                                   # ... and given back
        self.intrinsics_ok: Optional[bool] = None

    # ------------------------------------------------------------ authoring --
    def author(self, stage: Any, world: Any) -> None:
        """Stage stopped.  Any render product of the previous stage is released,
        whoever asked for it: its camera is gone."""
        from pxr import Gf, UsdGeom                              # noqa: PLC0415
        self.release_all()
        self.paths.clear()
        self.problems = []
        if self.model.provider != "procedural":
            self.problems.append("onboard cameras are authored for the procedural vehicle only")
            return
        hull = hull_z(self.model)
        worst = 0.0
        for rid, robot in world.robots.items():
            for mount_id in self.manifest["order"]:
                mount = self.manifest["mounts"][mount_id]
                path = f"{robot.base_link_path}/sensor_{mount_id}"
                camera = UsdGeom.Camera.Define(stage, path)
                rows, t = chassis_transform(mount, self.scale, hull)
                matrix = Gf.Matrix4d(rows[0][0], rows[0][1], rows[0][2], 0.0,
                                     rows[1][0], rows[1][1], rows[1][2], 0.0,
                                     rows[2][0], rows[2][1], rows[2][2], 0.0,
                                     t[0], t[1], t[2], 1.0)
                camera.AddTransformOp().Set(matrix)
                params = usd_camera_params(mount)
                camera.CreateFocalLengthAttr(params["focal_length"])
                camera.CreateHorizontalApertureAttr(params["horizontal_aperture"])
                camera.CreateVerticalApertureAttr(params["vertical_aperture"])
                camera.CreateClippingRangeAttr(Gf.Vec2f(params["near"], params["far"]))
                self.paths[(str(rid), mount_id)] = path
                # read back what USD holds and compare with the manifest
                fx = mount["width_px"] * camera.GetFocalLengthAttr().Get() \
                    / camera.GetHorizontalApertureAttr().Get()
                fy = mount["height_px"] * camera.GetFocalLengthAttr().Get() \
                    / camera.GetVerticalApertureAttr().Get()
                worst = max(worst, abs(fx - mount["intrinsics"]["fx"]),
                            abs(fy - mount["intrinsics"]["fy"]))
        self.intrinsics_ok = worst < 0.01
        if not self.intrinsics_ok:
            self.problems.append(f"authored intrinsics differ from the manifest by {worst:.3f} px")

    # ------------------------------------------------------------- capture --
    def claim(self, consumer: str, cameras: Iterable[Key], extras: bool = False) -> List[Key]:
        """``consumer`` wants exactly these (tractor, mount) cameras rendered
        from now on, and none else on its account.  Returns those that are.

        ``extras``: every frame also brings Isaac's reference time and the
        camera the renderer used (``frame``).  A camera somebody else renders
        already is shared, and gets them added.
        """
        want = tuple(dict.fromkeys((str(t), str(m)) for t, m in cameras))
        known = tuple(key for key in want if key in self.paths)
        for key in known:                       # the new ones first: the markers do not blink
            stream = self._streams.get(key)
            if stream is None:
                stream = self._allocate(key)
            if stream is not None and extras:
                self._add_extras(key, stream)
        if known:
            self._claims[consumer] = known
        else:
            self._claims.pop(consumer, None)
        wanted = {key for keys in self._claims.values() for key in keys}
        for key in [key for key in self._streams if key not in wanted]:
            self._free(key)
        self._show_task_markers(not self._streams)
        return [key for key in known if key in self._streams]

    def claimed(self, consumer: str) -> List[Key]:
        return [key for key in self._claims.get(consumer, ()) if key in self._streams]

    def request(self, tractor: str, mounts: Sequence[str]) -> bool:
        """Render exactly these mounts of this tractor from now on (the
        operator's view and the data-set recorder: one tractor at a time)."""
        want = (str(tractor), tuple(mounts))
        if self.active == want:
            return True
        keys = [(want[0], mount_id) for mount_id in want[1]]
        if not keys or any(key not in self.paths for key in keys):
            self.release()
            return False
        if len(self.claim(OPERATOR, keys)) != len(keys):
            self.release()
            return False
        self.active = want
        return True

    def release(self) -> None:
        """Free what ``request`` asked for.  Safe to call at any time.  What
        another consumer claimed goes on being rendered."""
        self.active = None
        if OPERATOR in self._claims:
            self.claim(OPERATOR, ())

    def release_all(self) -> None:
        """Free every render product, whoever asked for it (the stage is
        rebuilt, or the process ends)."""
        self.active = None
        self._claims.clear()
        for key in list(self._streams):
            self._free(key)
        self._show_task_markers(True)

    def _allocate(self, key: Key) -> Optional[Dict[str, Any]]:
        product = annotator = None
        try:
            import omni.replicator.core as rep                   # noqa: PLC0415
            mount = self.manifest["mounts"][key[1]]
            product = rep.create.render_product(
                self.paths[key], (mount["width_px"], mount["height_px"]))
            annotator = rep.AnnotatorRegistry.get_annotator("rgb")
            annotator.attach([product])
        except Exception as exc:                                 # noqa: BLE001
            self.problems.append(f"render product failed: {type(exc).__name__}: {exc}")
            for what, how in ((annotator, "detach"), (product, "destroy")):
                try:
                    getattr(what, how)()
                except Exception:                                # noqa: BLE001
                    pass
            return None
        self._streams[key] = {"product": product, "rgb": annotator, "extras": {}}
        self.allocations += 1
        return self._streams[key]

    def _add_extras(self, key: Key, stream: Dict[str, Any]) -> None:
        """Isaac's own account of a frame, read with its pixels.  Missing ones
        are said and not fatal: the pictures are still pictures."""
        for name, annotator_name in EXTRAS.items():
            if name in stream["extras"]:
                continue
            try:
                import omni.replicator.core as rep               # noqa: PLC0415
                annotator = rep.AnnotatorRegistry.get_annotator(annotator_name)
                annotator.attach([stream["product"]])
                stream["extras"][name] = annotator
            except Exception as exc:                             # noqa: BLE001
                stream["extras"][name] = None
                problem = f"{annotator_name} not available: {type(exc).__name__}: {exc}"
                if problem not in self.problems:
                    self.problems.append(problem)

    def _free(self, key: Key) -> None:
        stream = self._streams.pop(key, None)
        if stream is None:
            return
        self.releases += 1
        for annotator in [stream["rgb"], *stream["extras"].values()]:
            try:
                annotator.detach()
            except Exception:                                    # noqa: BLE001
                pass
        try:
            stream["product"].destroy()
        except Exception:                                        # noqa: BLE001
            pass

    def _show_task_markers(self, shown: bool) -> None:
        """Task discs, poles, flags and beams are observer aids, not part of
        the farm: a sensor picture must not contain them.  USD visibility is
        per stage, not per camera, so while a mount is being rendered the
        shared spectator view goes without them too.  Visibility only: no prim
        is created or removed.  A stage without markers (a dataset recording)
        is left alone."""
        if shown == (not self.markers_hidden):
            return
        try:
            import isaacsim.core.experimental.utils.stage as stage_utils  # noqa: PLC0415
            from pxr import UsdGeom                              # noqa: PLC0415
            root = stage_utils.get_current_stage().GetPrimAtPath("/World/Tasks")
            for prim in (root.GetChildren() if root else ()):
                UsdGeom.Imageable(prim).CreateVisibilityAttr("inherited" if shown else "invisible")
            self.markers_hidden = not shown
        except Exception as exc:                                 # noqa: BLE001
            problem = f"task markers not hidden: {type(exc).__name__}: {exc}"
            if not shown and problem not in self.problems:
                self.problems.append(problem)

    def _pixels(self, key: Key) -> Any:
        """RGB ``uint8`` (H, W, 3) of a complete frame, else None."""
        stream = self._streams.get(key)
        if stream is None:
            return None
        try:
            data = stream["rgb"].get_data()
            mount = self.manifest["mounts"][key[1]]
            if data is None or getattr(data, "ndim", 0) != 3 \
                    or data.shape[0] != mount["height_px"] or data.shape[1] != mount["width_px"]:
                return None
            return data[:, :, :3]
        except Exception:                                        # noqa: BLE001
            return None

    def frames(self) -> Dict[str, Any]:
        """mount id -> RGB ``uint8`` array (H, W, 3) of what ``request`` asked
        for; only complete frames."""
        out: Dict[str, Any] = {}
        for key in self._claims.get(OPERATOR, ()):
            pixels = self._pixels(key)
            if pixels is not None:
                out[key[1]] = pixels
        return out

    def frame(self, tractor: str, mount: str) -> Optional[Dict[str, Any]]:
        """The newest complete frame of one rendered camera, with what Isaac
        says about it (claimed with ``extras``; None where it says nothing):

        * ``reference`` -- (numerator, denominator) of the time of the state
          the frame shows, as Isaac counts frames;
        * ``view`` -- the 16 numbers of the view transform the renderer used,
          in stage units of ``metres_per_unit``;
        * ``aperture_mm``, ``focal_mm`` and ``resolution`` of that camera.
        """
        key = (str(tractor), str(mount))
        pixels = self._pixels(key)
        if pixels is None:
            return None
        out: Dict[str, Any] = {"rgb": pixels, "reference": None, "view": None,
                               "metres_per_unit": None, "aperture_mm": None, "focal_mm": None,
                               "resolution": None}
        extras = self._streams[key]["extras"]
        try:
            data = extras["reference"].get_data()
            out["reference"] = (int(data["referenceTimeNumerator"]),
                                int(data["referenceTimeDenominator"]))
        except Exception:                                        # noqa: BLE001
            pass
        try:
            data = extras["camera"].get_data()
        except Exception:                                        # noqa: BLE001
            data = None
        for name, key, read in (
                ("view", "cameraViewTransform", lambda v: [float(x) for x in v]),
                ("metres_per_unit", "metersPerSceneUnit", float),
                ("aperture_mm", "cameraAperture", lambda v: [float(x) for x in v]),
                ("focal_mm", "cameraFocalLength", float),
                ("resolution", "renderProductResolution", lambda v: [int(x) for x in v])):
            try:
                out[name] = read(data[key])
            except Exception:                                    # noqa: BLE001
                pass
        if out["view"] is not None and len(out["view"]) != 16:
            out["view"] = None
        return out

    def stats(self) -> Dict[str, Any]:
        users: Dict[Key, List[str]] = {}
        for consumer, keys in self._claims.items():
            for key in keys:
                users.setdefault(key, []).append(consumer)
        return {"renderer": RENDERER_ID, "cameras_authored": len(self.paths),
                "calibration_version": self.manifest["calibration_version"],
                "vehicle_scale": round(self.scale, 4), "intrinsics_ok": self.intrinsics_ok,
                "rendering": ({"tractor": self.active[0], "mounts": list(self.active[1])}
                              if self.active else None),
                "streams": [{"tractor": key[0], "mount": key[1], "for": sorted(users.get(key, []))}
                            for key in self._streams],
                "render_products": len(self._streams), "task_markers_hidden": self.markers_hidden,
                "allocations": self.allocations, "releases": self.releases,
                "problems": self.problems[-3:]}




# --------------------------------------------------------------------------- #
#  The live feed: one requested mount, published for the dashboard
# --------------------------------------------------------------------------- #
COMMAND_FILE = "onboard_cmd.json"
FRAME_FILE = "onboard.jpg"
META_FILE = "onboard.json"
FEED_SCHEMA = "harvest-onboard-feed/1"
_FEED_FPS = 5.0
_POLL_S = 0.2


class OnboardFeed:
    """Publishes the ONE mount an operator asked for, as JPEG files beside the
    spectator preview (a separate file: the shared spectator picture is not
    touched).  The request is a small file left by the host controller and
    carries a lease; when it expires, is withdrawn, names another session or
    the stage is rebuilt, the render product is released.  ``tick`` never waits.
    """

    def __init__(self, sensors_: "OnboardSensors", session_id: Any, command_dir: Any,
                 out_dir: Any) -> None:
        import os                                               # noqa: PLC0415
        from pathlib import Path                                # noqa: PLC0415
        self.sensors = sensors_
        self._session_id = session_id
        self.command_dir = Path(command_dir) if command_dir else None
        self.out_dir = Path(out_dir) if out_dir else None
        self._os = os
        self._next_poll = self._next_frame = 0.0
        self.request: Optional[Dict[str, Any]] = None
        self.seq = 0
        self.reason = "idle"

    @property
    def enabled(self) -> bool:
        return self.command_dir is not None and self.out_dir is not None

    def _read(self) -> Optional[Dict[str, Any]]:
        import json, time                                       # noqa: PLC0415,E401
        try:
            path = self.command_dir / COMMAND_FILE
            if path.stat().st_size > 4096:
                return None
            doc = json.loads(path.read_text(encoding="utf-8"))
            if doc.get("session_id") != self._session_id():
                self.reason = "other_session"
                return None
            if float(doc.get("expires_unix") or 0) < time.time():
                self.reason = "lease_expired"
                return None
            if (str(doc.get("tractor")), str(doc.get("mount"))) not in self.sensors.paths:
                self.reason = "unknown_camera"
                return None
            return {"tractor": str(doc["tractor"]), "mount": str(doc["mount"])}
        except (OSError, ValueError, TypeError, KeyError):
            self.reason = "idle"
            return None

    def tick(self) -> None:
        import time                                             # noqa: PLC0415
        if not self.enabled:
            return
        now = time.monotonic()
        if now >= self._next_poll:
            self._next_poll = now + _POLL_S
            want = self._read()
            if want != self.request:
                self.request = want
                if want is None:
                    self.sensors.release()
                    self._write_meta("idle")
                elif not self.sensors.request(want["tractor"], [want["mount"]]):
                    self.request, self.reason = None, "render_failed"
                    self._write_meta("idle")
                else:
                    self.reason = "rendering"
        if self.request is None or now < self._next_frame:
            return
        self._next_frame = now + 1.0 / _FEED_FPS
        frame = self.sensors.frames().get(self.request["mount"])
        if frame is None:
            return
        try:
            import io                                           # noqa: PLC0415
            from PIL import Image                               # noqa: PLC0415
            buffer = io.BytesIO()
            Image.fromarray(frame).save(buffer, format="JPEG", quality=82)
            tmp = self.out_dir / f".{FRAME_FILE}.tmp"
            tmp.write_bytes(buffer.getvalue())
            self._os.replace(tmp, self.out_dir / FRAME_FILE)
            self.seq += 1
            self._write_meta("live", frame.shape[1], frame.shape[0])
        except Exception as exc:                                 # noqa: BLE001
            self.reason = f"encode_failed:{type(exc).__name__}"

    def _write_meta(self, state: str, width: int = 0, height: int = 0) -> None:
        import json, time                                       # noqa: PLC0415,E401
        doc = {"schema": FEED_SCHEMA, "state": state, "reason": self.reason,
               "session_id": self._session_id(), "seq": self.seq,
               "updated_unix": round(time.time(), 3), "renderer": RENDERER_ID,
               "tractor": (self.request or {}).get("tractor"),
               "mount": (self.request or {}).get("mount"), "width_px": width, "height_px": height,
               "calibration_version": self.sensors.manifest["calibration_version"]}
        try:
            tmp = self.out_dir / f".{META_FILE}.tmp"
            tmp.write_text(json.dumps(doc, separators=(",", ":")), encoding="utf-8")
            self._os.replace(tmp, self.out_dir / META_FILE)
            if state != "live":
                (self.out_dir / FRAME_FILE).unlink(missing_ok=True)
        except OSError:
            pass

    def on_stage_built(self) -> None:
        """The stage (and every camera prim) is new: nothing is being rendered."""
        self.request = None
        self.reason = "stage_rebuilt"
        if self.enabled:
            self._write_meta("idle")

    def close(self) -> None:
        self.sensors.release()
        if self.enabled:
            for name in (FRAME_FILE, META_FILE):
                try:
                    (self.out_dir / name).unlink()
                except OSError:
                    pass


__all__ = ["COMMAND_FILE", "EXTRAS", "FEED_SCHEMA", "FRAME_FILE", "META_FILE", "OPERATOR",
           "OnboardFeed", "OnboardSensors", "RENDERER_ID", "chassis_transform", "hull_z",
           "usd_camera_params", "vehicle_scale"]
