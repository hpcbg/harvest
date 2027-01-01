"""The live simulation state, as the dashboard serves it to viewers.

Every engine reports through one door (``POST /api/tasks/progress``); this
module decides whether a report belongs to the CURRENT session and keeps the
newest accepted one, numbered and time-stamped, for ``GET /api/simulator/state``.

WHY REPORTS ARE REFUSED.  Only one thing may advance a task: the engine of the
session the controller says is running.  A report from a stopped engine that
has not noticed yet, from the previous launch, from an engine nobody selected,
or one that arrives out of order, is evidence about a farm that no longer
exists -- accepting it could complete a task twice.  So a report is accepted
only when its engine (and, for the engines HARVEST launches itself, its launch
id and a rising sequence number) matches what is expected.

Standard library only.
"""
from __future__ import annotations

import threading
import time
from typing import Any, Dict, List, Optional, Tuple

from . import sensor_streams

SCHEMA = "harvest-sim-state/1"
#: Viewers stop extrapolating and show "state is stale" beyond this.
STALE_AFTER_S = 3.0

#: What the engine id of a session expects in a report's ``kind``.
_KINDS = {"isaac": ("isaac",), "mujoco": ("mujoco",), "lightweight": ("lightweight",)}

#: Simulator processes of one session that are remembered as over.
_RETIRED_KEPT = 8

REFUSALS = {
    "no_session": "no simulation session is running",
    "wrong_engine": "the report is from an engine that is not the current session's",
    "stale_session": "the report is from an earlier launch, or from a simulator process that "
                     "another one has replaced",
    "out_of_order": "the report is older than one already accepted",
    "malformed": "expected {'tractors': {...}}",
}


def expectation(status: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """What a report must match, from the controller's status (None = nothing
    may report: there is no session)."""
    if not status:
        return None
    process = status.get("process")
    if process == "external":
        return {"engine": "isaac", "launch_id": None, "session": f"external:{status.get('session_id')}"}
    if process in ("starting", "running") and status.get("managed") and status.get("engine"):
        engine = status["engine"]
        # Isaac Sim reports through its ROS 2 bridge, which hands the launch id
        # on (harvest-sim/1.3): it is matched like that of the other engines.
        launch = status.get("launch_id")
        return {"engine": engine, "launch_id": launch, "session": f"launch:{launch}"}
    return None


_TRAILER_KEYS = ("schema", "implement", "attachment", "source", "hitch", "axle", "yaw_deg",
                 "hitch_angle_deg", "wheel_spin_rad", "at_limit", "reason", "ts")


def _trailer(block: Any) -> Optional[Dict[str, Any]]:
    """The reported trailer block, reduced to its known keys (None if absent)."""
    if not isinstance(block, dict) or block.get("attachment") not in (
            "attached", "aligning", "detached"):
        return None
    return {key: block.get(key) for key in _TRAILER_KEYS}


class SimStateStore:
    """The newest accepted report, and the rule for accepting one."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._session: Optional[str] = None
        self._engine: Optional[str] = None
        self._seq = 0                    # ours: rises with every accepted report
        self._reported_seq = -1          # the engine's own counter, when it sends one
        #: The simulator PROCESS whose reports are taken (its ``session_id``),
        #: and the ones that spoke before it in this session.
        self._reporter: Optional[str] = None
        self._retired: List[str] = []
        self._received = 0.0
        self._sim_ts: Optional[float] = None
        self._tractors: Dict[str, Any] = {}
        self._routes: Dict[str, Any] = {}
        #: What the engine of this session says about its camera topics on
        #: ROS 2 (``sensor_streams``): states and counts, checked, never a picture.
        self._cameras: Optional[Dict[str, Any]] = None
        self._refused: Dict[str, int] = {}
        self._last_refusal: Optional[str] = None

    def check(self, payload: Any, expected: Optional[Dict[str, Any]],
              enforce: bool) -> Tuple[bool, Optional[str]]:
        """Accept or refuse one report.  ``enforce`` is False on launches with
        no simulator control (the legacy modes), where any report is taken as
        it always was."""
        if not isinstance(payload, dict) or not isinstance(payload.get("tractors"), dict):
            return self._refuse("malformed")
        kind = str(payload.get("kind") or "unknown")
        if enforce:
            if expected is None:
                return self._refuse("no_session")
            if kind not in _KINDS.get(expected["engine"], ()):
                return self._refuse("wrong_engine")
            if expected["launch_id"] is not None and payload.get("launch_id") != expected["launch_id"]:
                return self._refuse("stale_session")
        session = (expected or {}).get("session") or f"open:{kind}"
        reporter = payload.get("session_id")
        reporter = reporter if isinstance(reporter, str) and reporter else None
        with self._lock:
            if session != self._session:
                self._session, self._engine = session, (expected or {}).get("engine") or kind
                self._reported_seq, self._tractors, self._routes = -1, {}, {}
                self._reporter, self._retired = None, []
                self._cameras = None
            if reporter is not None and reporter != self._reporter:
                # Another simulator process.  One that spoke before the present
                # one is over: what still arrives from it was held up.  A new one
                # takes over, and counts from its own beginning.
                if reporter in self._retired:
                    self._refused["stale_session"] = self._refused.get("stale_session", 0) + 1
                    self._last_refusal = "stale_session"
                    return (False, "stale_session")
                if self._reporter is not None:
                    self._retired = [*self._retired[-(_RETIRED_KEPT - 1):], self._reporter]
                self._reporter, self._reported_seq = reporter, -1
            seq = payload.get("seq")
            if isinstance(seq, int) and not isinstance(seq, bool):
                if seq <= self._reported_seq:
                    self._refused["out_of_order"] = self._refused.get("out_of_order", 0) + 1
                    self._last_refusal = "out_of_order"
                    return (False, "out_of_order")
                self._reported_seq = seq
            self._seq += 1
            self._received = time.time()
            ts = payload.get("ts")
            self._sim_ts = float(ts) if isinstance(ts, (int, float)) else self._received
            self._tractors = {str(k): dict(v) for k, v in payload["tractors"].items()
                              if isinstance(v, dict)}
            routes = payload.get("routes")
            self._routes = routes if isinstance(routes, dict) else {}
            # As said in THIS report: an engine that stops saying it is not
            # assumed to go on publishing.
            self._cameras = sensor_streams.of_report(payload)
        return (True, None)

    def _refuse(self, reason: str) -> Tuple[bool, str]:
        with self._lock:
            self._refused[reason] = self._refused.get(reason, 0) + 1
            self._last_refusal = reason
        return (False, reason)

    def clear(self) -> None:
        with self._lock:
            self._session, self._tractors, self._routes = None, {}, {}
            self._reported_seq = -1
            self._reporter, self._retired = None, []
            self._cameras = None

    def document(self, expected: Optional[Dict[str, Any]], enforce: bool) -> Dict[str, Any]:
        now = time.time()
        with self._lock:
            current = (not enforce and self._session is not None) or (
                expected is not None and expected["session"] == self._session)
            age = (now - self._received) if (current and self._received) else None
            entities = {}
            if current:
                for tid, row in self._tractors.items():
                    pose = row.get("pose")
                    if not (isinstance(pose, (list, tuple)) and len(pose) >= 2):
                        continue
                    entities[tid] = {
                        "pose": [float(pose[0]), float(pose[1])],
                        "heading_deg": row.get("heading_deg"),
                        "speed_mps": row.get("speed_mps"),
                        "moving": row.get("moving"),
                        "docked": row.get("docked"),
                        "charging": row.get("charging"),
                        "physical_state": row.get("physical_state"),
                        "activity": row.get("activity"),
                        "task_id": row.get("task_id"),
                        "at_task": bool(row.get("at_task")),
                        "blocked": bool(row.get("blocked")),
                        "blocked_reason": row.get("blocked_reason"),
                        "distance_to_task_m": row.get("distance_to_task_m"),
                        # Additive (harvest-sim/1.2): what the engine measured or
                        # computed in the SAME step as the pose above.
                        "yaw_rate_dps": row.get("yaw_rate_dps"),
                        "implement": row.get("implement"),
                        "state_ts": row.get("state_ts"),
                        "trailer": _trailer(row.get("trailer")),
                    }
            return {
                "schema": SCHEMA,
                "server_time_unix": round(now, 3),
                "session": self._session if current else None,
                "engine": self._engine if current else None,
                "seq": self._seq if current else None,
                "sim_time_unix": self._sim_ts if current else None,
                "received_unix": round(self._received, 3) if current and self._received else None,
                "age_s": round(age, 3) if age is not None else None,
                "stale": age is None or age > STALE_AFTER_S,
                "entities": entities,
                "routes": dict(self._routes) if current else {},
                # Additive: what the engine says about its camera topics (None
                # while no engine of this session has said anything).
                "sensors": {sensor_streams.KEY: self._cameras if current else None},
                "refused": dict(self._refused),
                "last_refusal": self._last_refusal,
            }


__all__ = ["REFUSALS", "SCHEMA", "STALE_AFTER_S", "SimStateStore", "expectation"]
