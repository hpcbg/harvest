"""The dashboard server's side of simulator control.  Standard library only.

``SimulatorControl`` is what ``server.py`` holds: it knows whether control is
configured for this launch, who is an operator, how to reach the host
controller, and how to describe all of that in one status document.  It never
starts anything by itself -- only ``start`` / ``restart_day`` / ``camera``,
called from an authorised POST, send anything to the controller.
"""
from __future__ import annotations

import os
import threading
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from harvest_integrations.visualization import camera as rig

from . import access, client
from .engines import AUTO, ENGINE_IDS, LABELS
from .manager import CONTAINER_CONTROL_DIR, STAGES, TOKEN_NAME

#: What ``POST /api/simulator/start`` may name as ``backend``.
ENGINE_CHOICES = (AUTO,) + ENGINE_IDS

ENABLE_ENV = "HARVEST_SIMULATOR_CONTROL"
BIND_ENV = "HARVEST_PUBLISHED_BIND"
SCHEMA = "harvest-simulator/1"

#: The order stages are shown in.  A stage is "done" only when a later one has
#: been observed; nothing here is a timer or a percentage.
STAGE_ORDER = ("checking", "launching", "kit_loading", "preparing",
               "waiting_for_scene", "waiting_for_frames", "live")

CONTROL_REASONS = {
    "not_configured": "This launch has no browser control of the simulator.",
    "no_socket": "The simulator controller on the host is not running.",
    "not_listening": "The simulator controller on the host is not running.",
    "not_permitted": "The dashboard is not allowed to reach the simulator controller.",
    "timeout": "The simulator controller on the host did not answer.",
    "socket_error": "The simulator controller on the host cannot be reached.",
    "bad_reply": "The simulator controller on the host gave an unusable answer.",
}


def enabled_from_env() -> bool:
    return os.environ.get(ENABLE_ENV, "").strip() == "1"


class SimulatorControl:
    def __init__(self, *, configured: bool, control_dir: Optional[Path] = None,
                 operator_access: Optional[access.OperatorAccess] = None,
                 requester: Optional[Callable[..., Dict[str, Any]]] = None) -> None:
        self.configured = configured
        self.control_dir = Path(control_dir) if control_dir else None
        self.access = operator_access or access.OperatorAccess()
        self._request = requester or self._socket_request
        self._lock = threading.Lock()
        self._cached: Optional[Dict[str, Any]] = None
        self._cached_at = 0.0
        self._last_day_token: Optional[str] = None
        self._choices: Optional[Dict[str, Any]] = None
        self._choices_at = 0.0
        self._setup_step: Optional[str] = None
        #: What "Automatic" meant in the last status document handed out.
        self._shown_automatic: Optional[str] = None
        self.last_expectation: Optional[Dict[str, Any]] = None

    @classmethod
    def from_env(cls) -> "SimulatorControl":
        configured = enabled_from_env()
        in_container = os.path.exists("/.dockerenv")
        directory = None
        if configured:
            directory = Path(os.environ.get("HARVEST_CONTROL_DIR")
                             or (CONTAINER_CONTROL_DIR if in_container
                                 else client.socket_path().parent))
        token = None
        if directory is not None:
            try:
                token = (directory / TOKEN_NAME).read_text(encoding="ascii").strip()
            except (OSError, UnicodeDecodeError):
                token = None
        return cls(configured=configured, control_dir=directory,
                   operator_access=access.OperatorAccess(
                       published_bind=os.environ.get(BIND_ENV),
                       in_container=in_container,
                       gateway=access.container_gateway() if in_container else None,
                       operator_token=token))

    # ---------------------------------------------------------- controller --
    def _socket_request(self, operation: str, payload: Optional[Dict[str, Any]] = None,
                        timeout: float = 3.0) -> Dict[str, Any]:
        return client.request(operation, payload,
                              path=self.control_dir / client.SOCKET_NAME
                              if self.control_dir else None, timeout=timeout)

    def controller_status(self, max_age_s: float = 0.4) -> Dict[str, Any]:
        """``{"reachable": bool, "reason": ..., "status": {...}|None}``.

        An unreachable controller yields NO simulator state at all: unknown is
        never reported as stopped.
        """
        if not self.configured:
            return {"reachable": False, "reason": "not_configured", "status": None}
        with self._lock:
            if self._cached is not None and time.monotonic() - self._cached_at < max_age_s:
                return self._cached
        try:
            reply = self._request("status")
            if not reply.get("ok") or not isinstance(reply.get("status"), dict):
                raise client.ControllerUnavailable(
                    "not_permitted" if reply.get("reason") == "not_permitted"
                    else "bad_reply")
            result = {"reachable": True, "reason": None, "status": reply["status"]}
            status = reply["status"]
            if not status.get("day_ready"):
                self._last_day_token = None
            elif status.get("managed"):
                self._last_day_token = f"launch:{status.get('launch_id')}"
            else:
                self._last_day_token = f"external:{status.get('session_id')}"
        except client.ControllerUnavailable as exc:
            result = {"reachable": False, "reason": exc.reason, "status": None}
        with self._lock:
            self._cached, self._cached_at = result, time.monotonic()
            step = (result["status"] or {}).get("setup_step")
            if result["reachable"] and step != self._setup_step:
                self._setup_step, self._choices_at = step, float("-inf")
        return result

    @staticmethod
    def _choices_of(reply: Dict[str, Any]) -> Dict[str, Any]:
        return {"engines": reply.get("engines") or [], "automatic": reply.get("automatic"),
                "setup": reply.get("setup"), "preference": reply.get("preference") or []}

    def choices(self, max_age_s: float = 15.0) -> Optional[Dict[str, Any]]:
        """The engines that can run on the host and what Automatic means now
        (None when the controller cannot be asked)."""
        if not self.configured:
            return None
        with self._lock:
            if ((self._choices or {}).get("setup") or {}).get("active"):
                max_age_s = min(max_age_s, 1.0)        # MuJoCo is being prepared: follow it
            if self._choices is not None and time.monotonic() - self._choices_at < max_age_s:
                return self._choices
        try:
            reply = self._request("choices", timeout=40.0)
        except client.ControllerUnavailable:
            return self._choices
        if not reply.get("ok"):
            return self._choices
        result = self._choices_of(reply)
        with self._lock:
            self._choices, self._choices_at = result, time.monotonic()
        return result

    def day_ready(self) -> Optional[str]:
        """For the task layer: the identity of the simulator launch whose farm
        day may run, or None.  Keeps its last known answer while the controller
        cannot be asked (unknown is not "stopped")."""
        self.controller_status(max_age_s=0.8)
        return self._last_day_token

    def _forget(self) -> None:
        with self._lock:
            self._cached = None

    # -------------------------------------------------------------- status --
    def document(self, headers: Any, peer: str, *,
                 preview: Optional[Dict[str, Any]] = None,
                 tasks: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        role = self.access.role(headers, peer) if self.configured else access.ROLE_VIEWER
        operator = role != access.ROLE_VIEWER
        controller = self.controller_status()
        status = controller["status"]
        now = time.time()

        ros = dict((status or {}).get("ros") or {})
        simulator: Dict[str, Any] = {
            "process": "unknown", "managed": False, "stage": None, "stage_label": None,
            "stages": [], "elapsed_s": None, "session_id": None, "launch_id": None,
            "reason": None, "message": None, "next_action": None, "retryable": None,
            "engine": None, "engine_label": None, "motion": None, "requested_engine": None,
            "selection_reason": None, "profile": None, "views": [],
            "scene_fingerprint": None, "layout_fingerprint": None, "alternatives": [],
        }
        camera = None
        if status is not None:
            for key in ("process", "managed", "stage", "stage_label", "session_id",
                        "launch_id", "reason", "message", "next_action", "retryable",
                        "engine", "engine_label", "motion", "requested_engine",
                        "selection_reason", "profile", "scene_fingerprint",
                        "layout_fingerprint"):
                simulator[key] = status.get(key)
            simulator["views"] = list(status.get("views") or [])
            simulator["alternatives"] = list(status.get("alternatives") or [])
            started = status.get("started_unix") or status.get("stage_since_unix")
            if started and simulator["process"] in ("starting", "running"):
                simulator["elapsed_s"] = max(0, int(now - float(started)))
            order = status.get("stage_order") or [
                {"id": name, "label": STAGES[name]} for name in STAGE_ORDER]
            names = [entry["id"] for entry in order]
            if simulator["process"] == "starting" and simulator["stage"] in names:
                reached = names.index(simulator["stage"])
                simulator["stages"] = [
                    {"id": entry["id"], "label": entry["label"],
                     "state": ("done" if index < reached
                               else "active" if index == reached else "waiting")}
                    for index, entry in enumerate(order[:-1])]
            camera = status.get("camera")
            if camera and tasks:
                known = set((camera.get("capabilities") or {}).get("tasks") or [])
                camera["task_details"] = [
                    {"id": row["id"], "name": row.get("name"), "state": row.get("state")}
                    for row in tasks.get("tasks", []) if row.get("id") in known][:64]

        actions: List[str] = []
        process = simulator["process"]
        if operator and controller["reachable"]:
            if process in ("stopped", "failed"):
                actions.append("start")
                # Look again at what can run here (no farm day is started).
                actions.append("recheck")
            if camera and process == "running" and simulator["managed"]:
                actions.append("camera")
            if (process == "running" and simulator["managed"]
                    and status.get("can_reset_day")):
                actions.append("restart_day")
            # Stop belongs to a session HARVEST started, and to nothing else: an
            # external simulator is never offered it, whoever is asking.
            if process in ("running", "starting") and simulator["managed"] \
                    and simulator["launch_id"]:
                actions.append("stop")
            # Only where the launcher's services exist.
            if ros.get("supported"):
                actions.append("ros")
        choices = self.choices() if controller["reachable"] else None
        if choices:
            self._shown_automatic = (choices.get("automatic") or {}).get("engine")

        return {
            "schema": SCHEMA,
            "server_time_unix": round(now, 3),
            "control": {
                "configured": self.configured,
                "reachable": controller["reachable"],
                "reason": controller["reason"],
                "message": CONTROL_REASONS.get(controller["reason"] or ""),
            },
            "role": role,
            "can_control": operator,
            "sign_in_available": (self.configured and not operator
                                  and self.access.sign_in_available),
            "csrf": self.access.csrf_token(headers, peer) if operator else None,
            "actions": actions,
            "engines": None if not choices else {
                "choices": [{"id": AUTO, "label": LABELS[AUTO]}] + [
                    {"id": e["id"], "label": e["label"], "available": e["available"],
                     "motion": e.get("motion"), "message": e.get("message"),
                     "version": e.get("version"), "views": e.get("views"),
                     # Whether it renders, and so whether the onboard cameras
                     # can be on ROS 2 with it: a sentence, said before a start.
                     "renders": e.get("renders"), "ros_cameras": e.get("ros_cameras"),
                     # Why not, what to do about it and which environment was
                     # checked -- sentences and labels, never a path.
                     "reason": e.get("reason"), "repair": e.get("repair"),
                     "source": e.get("source"), "checked_unix": e.get("checked_unix")}
                    for e in choices["engines"]],
                "automatic": choices.get("automatic"),
                "selected": simulator["requested_engine"] or AUTO,
                # The launcher's one-time background setup of MuJoCo CPU.
                "setup": choices.get("setup"),
            },
            "simulator": simulator,
            "ros": ros or None,
            "camera": camera,
            "tasks": None if not tasks else {
                "held": bool(tasks.get("held")),
                "day_complete": bool(tasks.get("day_complete")),
                "day_serial": tasks.get("day_serial"),
                "execution": tasks.get("execution"),
                "counts": tasks.get("counts"),
            },
            "preview": preview,
        }

    # ------------------------------------------------------------- actions --
    def start(self, restart: bool = False, engine: Optional[str] = None,
              profile: Optional[str] = None) -> Dict[str, Any]:
        """Ask the controller to launch.  Returns its reply, or raises
        ``ControllerUnavailable``.

        "Automatic" starts only the engine it was last SHOWN to mean: when that
        has changed since (MuJoCo finished preparing a moment ago), nothing is
        started and the new choice is shown first."""
        if not restart and self._automatic_changed(engine):
            name = LABELS.get(self._shown_automatic or "", "another simulator")
            return {"accepted": False, "reason": "automatic_changed",
                    "message": f"Automatic now selects {name}. Nothing was started; "
                               "click Start simulation again to use it."}
        args: Dict[str, Any] = {"restart": True} if restart else {}
        if engine is not None:
            args["engine"] = engine
        if profile is not None:
            args["profile"] = profile
        reply = self._request("start", args, timeout=45.0)
        self._forget()
        return reply

    def _automatic_changed(self, engine: Optional[str]) -> bool:
        shown = self._shown_automatic
        if shown is None or engine not in (None, AUTO):
            return False
        if engine is None:
            status = self.controller_status().get("status") or {}
            if (status.get("requested_engine") or AUTO) != AUTO:
                return False
        now = ((self.choices(max_age_s=0.0) or {}).get("automatic") or {}).get("engine")
        if now is None or now == shown:
            return False
        self._shown_automatic = now
        return True

    def recheck(self) -> Dict[str, Any]:
        """Ask the host to look again at which engines can run (a bounded
        check; nothing is launched).  Refused while a session is running or
        starting -- its engine is already decided."""
        status = (self.controller_status(max_age_s=0.0).get("status") or {})
        if status.get("process") in ("running", "starting"):
            return {"ok": False, "reason": "session_active",
                    "message": "Stop the simulation before rechecking the engines."}
        reply = self._request("choices", {"refresh": True}, timeout=60.0)
        if reply.get("ok"):
            with self._lock:
                self._choices = self._choices_of(reply)
                self._choices_at = time.monotonic()
        return reply

    def stop(self, launch_id: str) -> Dict[str, Any]:
        """Stop ONE managed session, by its launch id."""
        reply = self._request("stop", {"launch_id": launch_id}, timeout=45.0)
        self._forget()
        return reply

    def camera(self, operation: Dict[str, Any]) -> Dict[str, Any]:
        reply = self._request("camera", operation, timeout=3.0)
        self._forget()
        return reply

    def ros(self, enabled: bool) -> Dict[str, Any]:
        """Switch HARVEST's ROS 2 node.  Answers at once; how it goes is in the
        next status."""
        reply = self._request("ros", {"enabled": enabled}, timeout=5.0)
        self._forget()
        return reply

    def onboard(self, operation: Dict[str, Any]) -> Dict[str, Any]:
        """Native onboard capture in Isaac Sim: request, release or renew."""
        return self._request("onboard", operation, timeout=3.0)


__all__ = ["BIND_ENV", "CONTROL_REASONS", "ENABLE_ENV", "ENGINE_CHOICES", "SCHEMA", "STAGE_ORDER",
           "SimulatorControl", "enabled_from_env"]
