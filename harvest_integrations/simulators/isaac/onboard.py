"""Onboard cameras in Isaac Sim: real camera prims on the chassis, native RGB.

Runs ONLY on the Kit simulation thread.

* ``author(stage, world)`` -- on the stopped stage, one ``UsdGeom.Camera`` per
  mount (``farm/sensors.py``) as a CHILD OF THE CHASSIS rigid body, so PhysX
  moves it with the vehicle.  A camera prim costs nothing until it is rendered.
* ``request(tractor, mounts)`` -- allocate a render product and an RGB
  annotator for exactly those cameras.  ``release()`` frees them.  Nothing is
  rendered for a mount nobody asked for.
* ``frames()`` -- the newest RGB arrays of the requested mounts.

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
from typing import Any, Dict, List, Optional, Sequence, Tuple

from harvest_integrations.farm import sensors
from harvest_integrations.farm.vehicle import VEHICLE

_APERTURE_MM = 20.955
RENDERER_ID = "isaac-sim-rtx"
_LOG = "[harvest-onboard]"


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
        self.active: Optional[Tuple[str, Tuple[str, ...]]] = None
        self._products: Dict[str, Any] = {}
        self._annotators: Dict[str, Any] = {}
        self.markers_hidden = False
        self.allocations = 0
        self.releases = 0
        self.intrinsics_ok: Optional[bool] = None

    # ------------------------------------------------------------ authoring --
    def author(self, stage: Any, world: Any) -> None:
        """Stage stopped.  Any render product of the previous stage is released."""
        from pxr import Gf, UsdGeom                              # noqa: PLC0415
        self.release()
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
    def request(self, tractor: str, mounts: Sequence[str]) -> bool:
        """Render exactly these mounts of this tractor from now on."""
        want = (str(tractor), tuple(mounts))
        if self.active == want:
            return True
        self.release()
        if any((want[0], m) not in self.paths for m in want[1]) or not want[1]:
            return False
        try:
            import omni.replicator.core as rep                   # noqa: PLC0415
            for mount_id in want[1]:
                mount = self.manifest["mounts"][mount_id]
                product = rep.create.render_product(
                    self.paths[(want[0], mount_id)], (mount["width_px"], mount["height_px"]))
                annotator = rep.AnnotatorRegistry.get_annotator("rgb")
                annotator.attach([product])
                self._products[mount_id], self._annotators[mount_id] = product, annotator
            self.active = want
            self.allocations += 1
            self._show_task_markers(False)
            return True
        except Exception as exc:                                 # noqa: BLE001
            self.problems.append(f"render product failed: {type(exc).__name__}: {exc}")
            self.release()
            return False

    def release(self) -> None:
        """Free every render product.  Safe to call at any time."""
        if self._products:
            self.releases += 1
            self._show_task_markers(True)
        for mount_id, annotator in list(self._annotators.items()):
            try:
                annotator.detach()
            except Exception:                                    # noqa: BLE001
                pass
        for product in list(self._products.values()):
            try:
                product.destroy()
            except Exception:                                    # noqa: BLE001
                pass
        self._products.clear()
        self._annotators.clear()
        self.active = None

    def _show_task_markers(self, shown: bool) -> None:
        """Task discs, poles, flags and beams are observer aids, not part of
        the farm: a sensor picture must not contain them.  USD visibility is
        per stage, not per camera, so while a mount is being rendered the
        shared spectator view goes without them too.  Visibility only: no prim
        is created or removed.  A stage without markers (a dataset recording)
        is left alone."""
        try:
            import isaacsim.core.experimental.utils.stage as stage_utils  # noqa: PLC0415
            from pxr import UsdGeom                              # noqa: PLC0415
            root = stage_utils.get_current_stage().GetPrimAtPath("/World/Tasks")
            for prim in (root.GetChildren() if root else ()):
                UsdGeom.Imageable(prim).CreateVisibilityAttr("inherited" if shown else "invisible")
            self.markers_hidden = not shown
        except Exception as exc:                                 # noqa: BLE001
            if not shown:
                self.problems.append(f"task markers not hidden: {type(exc).__name__}: {exc}")

    def frames(self) -> Dict[str, Any]:
        """mount id -> RGB ``uint8`` array (H, W, 3); only complete frames."""
        out: Dict[str, Any] = {}
        for mount_id, annotator in self._annotators.items():
            try:
                data = annotator.get_data()
                mount = self.manifest["mounts"][mount_id]
                if data is None or getattr(data, "ndim", 0) != 3 \
                        or data.shape[0] != mount["height_px"] or data.shape[1] != mount["width_px"]:
                    continue
                out[mount_id] = data[:, :, :3]
            except Exception:                                    # noqa: BLE001
                continue
        return out

    def stats(self) -> Dict[str, Any]:
        return {"renderer": RENDERER_ID, "cameras_authored": len(self.paths),
                "calibration_version": self.manifest["calibration_version"],
                "vehicle_scale": round(self.scale, 4), "intrinsics_ok": self.intrinsics_ok,
                "rendering": ({"tractor": self.active[0], "mounts": list(self.active[1])}
                              if self.active else None),
                "render_products": len(self._products), "task_markers_hidden": self.markers_hidden,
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


__all__ = ["COMMAND_FILE", "FEED_SCHEMA", "FRAME_FILE", "META_FILE", "OnboardFeed",
           "OnboardSensors", "RENDERER_ID", "chassis_transform", "hull_z",
           "usd_camera_params", "vehicle_scale"]
