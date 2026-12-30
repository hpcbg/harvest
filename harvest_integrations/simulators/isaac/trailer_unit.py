"""The bin trailer in Isaac Sim: rigid bodies on a PhysX yaw joint.

One unit per tractor, authored with the rest of the stage (never into a
playing one):

    <id>_trailer/body      rigid body: drawbar, frame and bin (380 kg, assumed)
    <id>_trailer/wheel_*   two free-rolling wheel bodies on revolute joints
    <id>_trailer/hitch     revolute joint about Z between the tractor's
                           chassis (at the tow pin) and the drawbar eye,
                           limited to the same fold limit as the other engines

The hitch joint is a plain (maximal-coordinate) PhysX joint, excluded from the
tractor's articulation, so the vehicle's articulation and its wheel drives are
exactly what they were.  It is DISABLED until the tractor is given a towed
implement.  Until then the trailer waits, invisible, on spare ground beyond
the farm; coupling moves it behind the tractor (in line, at rest) and enables
the joint, uncoupling disables the joint and puts it back.  From then on its
pose is whatever PhysX computes: nothing here writes the trailer's yaw.

Dimensions come from ``farm/vehicle.py`` (TRAILER), scaled like the vehicle's
visuals (see ``onboard.vehicle_scale``).
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

from harvest_integrations.farm.vehicle import TRAILER, VEHICLE

from .onboard import hull_z, vehicle_scale

_LOG = "[harvest-trailer]"


def _yaw_quat(yaw_deg: float) -> Tuple[float, float, float, float]:
    half = math.radians(yaw_deg) / 2.0
    return (math.cos(half), 0.0, 0.0, math.sin(half))


def _quat_yaw(w: float, x: float, y: float, z: float) -> float:
    return math.degrees(math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z)))


class TrailerUnit:
    def __init__(self, robot: Any, model: Any, index: int, park_origin: Tuple[float, float],
                 visual_layer: Optional[str] = None) -> None:
        self.robot = robot
        self.model = model
        self.scale = vehicle_scale(model)
        self.hull = hull_z(model)
        self.layer = visual_layer
        self.root = f"/World/{robot.id}_trailer"
        self.body_path = f"{self.root}/body"
        self.wheel_paths = [f"{self.root}/wheel_left", f"{self.root}/wheel_right"]
        self.joint_path = f"{self.root}/hitch"
        self.park = (park_origin[0], park_origin[1] + 5.0 * index)
        self.coupled = False
        self.view = None
        self.error = ""
        s = self.scale
        self.eye_z = float(VEHICLE["hitch_rear_local"][2]) * s
        self.pin_x = float(TRAILER["tow_pin_local"][0]) * s
        self.axle_x = float(TRAILER["axle_local"][0]) * s
        self.axle_z = float(TRAILER["axle_local"][2]) * s
        self.half_track = float(TRAILER["track_m"]) * s / 2.0
        self.yaw_deg = 0.0
        self.axle = (0.0, 0.0)
        self.eye = (0.0, 0.0)
        self.max_separation_m = 0.0
        self.max_angle_deg = 0.0

    # ------------------------------------------------------------ authoring --
    def build(self, stage: Any) -> None:
        from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, PhysxSchema   # noqa: PLC0415
        from .robots import _bind_material, _tyre_material                 # noqa: PLC0415
        s = self.scale
        UsdGeom.Xform.Define(stage, self.root)
        px, py = self.park
        body = UsdGeom.Xform.Define(stage, self.body_path)
        body.AddTranslateOp().Set(Gf.Vec3d(px, py, self.eye_z))
        body.AddOrientOp().Set(Gf.Quatf(1.0, 0.0, 0.0, 0.0))
        prim = body.GetPrim()
        UsdPhysics.RigidBodyAPI.Apply(prim)
        mass = UsdPhysics.MassAPI.Apply(prim)
        mass.CreateMassAttr(float(TRAILER["mass_kg"]))
        front, rear = float(TRAILER["body_front_m"]) * s, float(TRAILER["body_rear_m"]) * s
        mass.CreateCenterOfMassAttr(Gf.Vec3f((front + rear) / 2.0 + 0.12 * s, 0.0, -0.05))
        # the bin: the collider (visible only when the asset layer is missing)
        top = float(TRAILER["height_m"]) * s - self.eye_z
        bottom = (self.axle_z + 0.16 * s) - self.eye_z
        box = UsdGeom.Cube.Define(stage, f"{self.body_path}/bin")
        box.CreateSizeAttr(1.0)
        box.AddTranslateOp().Set(Gf.Vec3d((front + rear) / 2.0, 0.0, (top + bottom) / 2.0))
        box.AddScaleOp().Set(Gf.Vec3f(front - rear, float(TRAILER["deck_width_m"]) * s, top - bottom))
        box.CreateDisplayColorAttr([Gf.Vec3f(0.16, 0.27, 0.52)])
        UsdPhysics.CollisionAPI.Apply(box.GetPrim())
        dressed = False
        if self.layer:
            try:
                source = Usd.Stage.Open(self.layer, Usd.Stage.LoadNone)
                root = source.GetDefaultPrim().GetPath()
                if source.GetPrimAtPath(root.AppendChild("implement_trailer")):
                    visual = UsdGeom.Xform.Define(stage, f"{self.body_path}/visual")
                    visual.AddScaleOp().Set(Gf.Vec3f(s, s, s))
                    visual.GetPrim().GetReferences().AddReference(
                        self.layer, Sdf.Path(f"{root}/implement_trailer"))
                    UsdGeom.Imageable(box).CreateVisibilityAttr("invisible")
                    dressed = True
            except Exception:                                    # noqa: BLE001
                dressed = False
        material = _tyre_material(stage, self.model)
        radius = float(TRAILER["wheel_radius_m"]) * s
        for path, side in zip(self.wheel_paths, (1.0, -1.0)):
            wheel = UsdGeom.Xform.Define(stage, path)
            wheel.AddTranslateOp().Set(Gf.Vec3d(px + self.axle_x, py + side * self.half_track, self.axle_z))
            wheel.AddOrientOp().Set(Gf.Quatf(1.0, 0.0, 0.0, 0.0))
            wprim = wheel.GetPrim()
            UsdPhysics.RigidBodyAPI.Apply(wprim)
            UsdPhysics.MassAPI.Apply(wprim).CreateMassAttr(float(TRAILER["wheel_mass_kg"]))
            # A sphere collider, like the tractor's wheels (cylinder contacts
            # are unreliable on this PhysX build; see robot_models.yaml).
            ball = UsdGeom.Sphere.Define(stage, f"{path}/collider")
            ball.CreateRadiusAttr(radius)
            UsdGeom.Imageable(ball).CreateVisibilityAttr("invisible")
            UsdPhysics.CollisionAPI.Apply(ball.GetPrim())
            _bind_material(stage, f"{path}/collider", material)
            if dressed and self.layer:
                tyre = UsdGeom.Xform.Define(stage, f"{path}/tyre")
                tyre.AddScaleOp().Set(Gf.Vec3f(s, s, s))
                tyre.GetPrim().GetReferences().AddReference(
                    self.layer, Sdf.Path(f"{root}/trailer_wheel"))
            else:
                shape = UsdGeom.Cylinder.Define(stage, f"{path}/shape")
                shape.CreateRadiusAttr(radius)
                shape.CreateHeightAttr(float(TRAILER["wheel_width_m"]) * s)
                shape.CreateAxisAttr("Y")
            axle = UsdPhysics.RevoluteJoint.Define(stage, f"{path}_joint")
            axle.CreateBody0Rel().SetTargets([self.body_path])
            axle.CreateBody1Rel().SetTargets([path])
            axle.CreateAxisAttr("Y")
            axle.CreateLocalPos0Attr(Gf.Vec3f(self.axle_x, side * self.half_track, self.axle_z - self.eye_z))
            axle.CreateLocalPos1Attr(Gf.Vec3f(0.0, 0.0, 0.0))
            axle.CreateExcludeFromArticulationAttr(True)
        hitch = UsdPhysics.RevoluteJoint.Define(stage, self.joint_path)
        hitch.CreateBody0Rel().SetTargets([self.robot.base_link_path])
        hitch.CreateBody1Rel().SetTargets([self.body_path])
        hitch.CreateAxisAttr("Z")
        hitch.CreateLocalPos0Attr(Gf.Vec3f(self.pin_x, 0.0, self.eye_z - self.hull))
        hitch.CreateLocalPos1Attr(Gf.Vec3f(0.0, 0.0, 0.0))
        limit = float(TRAILER["max_hitch_angle_deg"])
        hitch.CreateLowerLimitAttr(-limit)
        hitch.CreateUpperLimitAttr(limit)
        hitch.CreateExcludeFromArticulationAttr(True)
        hitch.CreateJointEnabledAttr(False)
        # The trailer never collides with its own tractor (the drawbar passes
        # under the deck); everything else it can hit.
        pairs = UsdPhysics.FilteredPairsAPI.Apply(prim)
        pairs.CreateFilteredPairsRel().SetTargets([self.robot.prim_path])
        UsdGeom.Imageable(stage.GetPrimAtPath(self.root)).CreateVisibilityAttr("invisible")
        self.coupled = False
        self.view = None

    def attach(self) -> bool:
        """Stage playing: bind one view over the three bodies."""
        try:
            from isaacsim.core.experimental.prims import RigidPrim   # noqa: PLC0415
            self.view = RigidPrim([self.body_path] + self.wheel_paths)
            self.error = ""
            return True
        except Exception as exc:                                 # noqa: BLE001
            self.error = f"{type(exc).__name__}: {exc}"
            self.view = None
            return False

    # ------------------------------------------------------------ lifecycle --
    def _place(self, x: float, y: float, yaw_deg: float) -> None:
        import numpy as np                                       # noqa: PLC0415
        c, s = math.cos(math.radians(yaw_deg)), math.sin(math.radians(yaw_deg))
        positions = [[x, y, self.eye_z]]
        for side in (1.0, -1.0):
            lx, ly = self.axle_x, side * self.half_track
            positions.append([x + lx * c - ly * s, y + lx * s + ly * c, self.axle_z])
        quat = _yaw_quat(yaw_deg)
        self.view.set_world_poses(positions=np.array(positions, dtype=np.float32),
                                  orientations=np.array([quat] * 3, dtype=np.float32))
        zero = np.zeros((3, 3), dtype=np.float32)
        self.view.set_velocities(linear_velocities=zero, angular_velocities=zero)

    def _set(self, enabled: bool) -> None:
        import omni.usd                                          # noqa: PLC0415
        from pxr import UsdGeom, UsdPhysics                      # noqa: PLC0415
        stage = omni.usd.get_context().get_stage()
        UsdPhysics.Joint(stage.GetPrimAtPath(self.joint_path)).GetJointEnabledAttr().Set(enabled)
        UsdGeom.Imageable(stage.GetPrimAtPath(self.root)).GetVisibilityAttr().Set(
            "inherited" if enabled else "invisible")

    def couple(self) -> bool:
        """Put the trailer behind the tractor, in line, and close the hitch."""
        if self.view is None:
            return False
        try:
            heading = self.robot.heading_deg
            c, s = math.cos(math.radians(heading)), math.sin(math.radians(heading))
            x, y = self.robot.pose
            self._place(x + self.pin_x * c, y + self.pin_x * s, heading)
            self._set(True)
            self.coupled = True
            self.max_separation_m = self.max_angle_deg = 0.0
            return True
        except Exception as exc:                                 # noqa: BLE001
            self.error = f"couple failed: {type(exc).__name__}: {exc}"
            return False

    def uncouple(self) -> None:
        if self.view is None or not self.coupled:
            self.coupled = False
            return
        try:
            self._set(False)
            self._place(self.park[0], self.park[1], 0.0)
        except Exception as exc:                                 # noqa: BLE001
            self.error = f"uncouple failed: {type(exc).__name__}: {exc}"
        self.coupled = False

    # ---------------------------------------------------------- measurement --
    def measure(self) -> Optional[Dict[str, Any]]:
        """Read the trailer back out of PhysX (None while uncoupled)."""
        if self.view is None or not self.coupled:
            return None
        try:
            positions, orientations = self.view.get_world_poses()
            pos, quat = positions.numpy(), orientations.numpy()
            self.yaw_deg = _quat_yaw(*[float(q) for q in quat[0]])
            self.eye = (float(pos[0][0]), float(pos[0][1]))
            self.axle = ((float(pos[1][0]) + float(pos[2][0])) / 2.0,
                         (float(pos[1][1]) + float(pos[2][1])) / 2.0)
        except Exception as exc:                                 # noqa: BLE001
            self.error = f"pose read failed: {type(exc).__name__}: {exc}"
            return None
        heading = self.robot.heading_deg
        c, s = math.cos(math.radians(heading)), math.sin(math.radians(heading))
        pin = (self.robot.pose[0] + self.pin_x * c, self.robot.pose[1] + self.pin_x * s)
        separation = math.hypot(pin[0] - self.eye[0], pin[1] - self.eye[1])
        angle = (heading - self.yaw_deg + 180.0) % 360.0 - 180.0
        self.max_separation_m = max(self.max_separation_m, separation)
        self.max_angle_deg = max(self.max_angle_deg, abs(angle))
        limit = float(TRAILER["max_hitch_angle_deg"])
        return {"schema": "harvest-trailer/1", "implement": "trailer", "attachment": "attached",
                "source": "physics", "hitch": [round(pin[0], 3), round(pin[1], 3)],
                "axle": [round(self.axle[0], 3), round(self.axle[1], 3)],
                "yaw_deg": round(self.yaw_deg, 2), "hitch_angle_deg": round(angle, 2),
                "wheel_spin_rad": None, "at_limit": abs(angle) >= limit - 1.0,
                "hitch_separation_m": round(separation, 4)}


__all__ = ["TrailerUnit"]
