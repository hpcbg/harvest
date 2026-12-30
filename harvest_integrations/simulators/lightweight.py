"""Lightweight CPU engine: the kinematic simulation, as a local adapter.

The motion, goal handling and docking predicate are the ones the GPU-free
stand-in has always used (``isaac/motion.py`` + ``isaac/contract.py``); this
adapter runs them in-process, with no ROS, and adds route following on the
shared farm layout so a tractor uses lanes and headlands instead of sliding
through a vine row.

It is a KINEMATIC simulation and says so: constant speed, no inertia, no slip,
no contact.  Standard library only.
"""
from __future__ import annotations

from typing import Any, Dict, List

from harvest_integrations.farm.routes import RouteMap

from .adapter import SimulatorAdapter
from .isaac import contract
from .isaac.motion import FieldKinematics


class LightweightAdapter(SimulatorAdapter):
    engine_id = "lightweight"
    motion_label = "Kinematic simulation"
    motion_model = "kinematic"

    def __init__(self, speed_mps: float = contract.DEFAULT_SPEED_MPS) -> None:
        self.speed_mps = float(speed_mps)
        self.kin: FieldKinematics = FieldKinematics(speed_mps=self.speed_mps)
        self.route_map: RouteMap | None = None
        self._scene: Dict[str, Any] = {}

    def capabilities(self) -> Dict[str, Any]:
        out = super().capabilities()
        out.update({"approximations": [
            "constant travel speed, no acceleration or braking",
            "no wheel slip, no contact, no terrain",
            "headings change instantly at route corners",
        ]})
        return out

    def start(self, layout: Dict[str, Any], scene: Dict[str, Any], fingerprint: str) -> None:
        self.route_map = RouteMap(layout)
        self.kin = FieldKinematics(speed_mps=self.speed_mps, router=self.route_map.plan)
        self._scene = scene
        self.kin.apply_command({"scene": scene, "scene_fingerprint": fingerprint,
                                "goals": {}, "chargers": {}})

    def apply_command(self, command: Dict[str, Any]) -> None:
        self.kin.apply_command(command)

    def step(self, dt_s: float) -> None:
        self.kin.step(dt_s)

    def entities(self) -> Dict[str, Any]:
        return self.kin.telemetry_entities()

    def routes(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {}
        for ent in self.kin.entities.values():
            if ent.kind == "tractor" and ent.route and ent.target:
                out[ent.id] = {"ok": ent.route_ok, "reason": ent.route_reason,
                               "points": ent.route[max(0, ent.route_index - 1):],
                               "remaining_m": round(self.kin.route_remaining(ent), 1)}
        return out

    def health(self) -> Dict[str, Any]:
        problems: List[str] = [
            f"{ent.id}: {ent.route_reason}" for ent in self.kin.entities.values()
            if ent.kind == "tractor" and ent.target and not ent.route_ok]
        stats = self.kin.stats()
        return {"ok": True, "problems": problems, "sim_time_s": stats["sim_time_s"],
                "entities": stats["entities_synced"]}


__all__ = ["LightweightAdapter"]
