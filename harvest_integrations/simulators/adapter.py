"""The simulator adapter: the small surface every engine implements.

HARVEST decides the mission (tasks, deadlines, assignments, energy policy) and
publishes it as ``harvest-sim`` command messages.  An ENGINE executes the
physical part -- driving, arriving, working for a while, docking -- and reports
what its bodies did in the same telemetry shape.  The engines differ only in
how they move a tractor:

=============  ==========================  =================================
``lightweight``  Kinematic simulation        constant-speed route following
``mujoco``       MuJoCo CPU physics          wheel torques, contacts, inertia
``isaac``        Isaac Sim (PhysX, RTX)      its own process, reached over ROS 2
=============  ==========================  =================================

The first two implement :class:`SimulatorAdapter` and run inside
``simulators/runner.py``; Isaac Sim keeps its tested standalone app and ROS 2
bridge, which speak the same contract (``simulators/isaac/contract.py``).

Nothing here imports an engine: capability checks must not boot one.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional

from .. import sensor_streams


class SimulatorAdapter:
    """Capabilities, validation, start, goals, state, health and stop."""

    #: Stable engine id (also the ``kind`` of its telemetry).
    engine_id: str = ""
    #: What the UI calls the motion model.  Never "physics" for a kinematic one.
    motion_label: str = ""
    motion_model: str = ""            # "kinematic" | "physics"

    def capabilities(self) -> Dict[str, Any]:
        """Static facts about this engine: what it can execute and report."""
        return {"engine": self.engine_id, "motion_model": self.motion_model,
                "motion_label": self.motion_label, "contacts": False,
                "views": ["browser3d", "map"], "camera": "browser",
                # A CPU engine computes motion and renders nothing.  The pictures
                # an operator sees are drawn by the browser from the reported
                # poses: they are no sensor reading, and nothing of them goes to
                # ROS 2.  Said here, so that nobody has to infer it from a topic
                # that never appears.
                "renderer": None,
                "ros_cameras": sensor_streams.unavailable(sensor_streams.NO_RENDERER)}

    def validate(self, layout: Dict[str, Any], scene: Dict[str, Any]) -> List[str]:
        """Problems that make this farm unrunnable on this engine ([] = fine)."""
        return []

    def start(self, layout: Dict[str, Any], scene: Dict[str, Any],
              fingerprint: str) -> None:
        """Build the world.  May take seconds; the runner reports the stage."""
        raise NotImplementedError

    def apply_command(self, command: Dict[str, Any]) -> None:
        """Take HARVEST's goals (a ``harvest-sim`` command message)."""
        raise NotImplementedError

    def step(self, dt_s: float) -> None:
        """Advance simulated time by ``dt_s`` real seconds."""
        raise NotImplementedError

    def entities(self) -> Dict[str, Any]:
        """Per-entity measured state, in the telemetry ``entities`` shape."""
        raise NotImplementedError

    def controls(self) -> Dict[str, Any]:
        """tractor id -> the control inputs the engine applied in its LAST
        step, with units in the key names.  ``{}`` when the engine has none to
        observe (a kinematic engine moves poses; it commands no actuator) --
        a consumer must treat that as missing, never as zero."""
        return {}

    def routes(self) -> Dict[str, Any]:
        """tractor id -> ``{"points": [[x, y], ...], "ok": bool}`` planned routes."""
        return {}

    def health(self) -> Dict[str, Any]:
        """``{"ok": bool, "problems": [...], "sim_time_s": float, ...}``."""
        return {"ok": True, "problems": []}

    def stop(self) -> None:
        """Release everything.  Safe to call twice."""


def create(engine_id: str, **options: Any) -> SimulatorAdapter:
    """Build an adapter by id.  Imports the engine's module only now."""
    if engine_id == "lightweight":
        from .lightweight import LightweightAdapter              # noqa: PLC0415
        return LightweightAdapter(**options)
    if engine_id == "mujoco":
        from .mujoco_backend import MujocoAdapter                # noqa: PLC0415
        return MujocoAdapter(**options)
    raise ValueError(f"no local adapter for engine {engine_id!r}")


__all__ = ["SimulatorAdapter", "create"]
