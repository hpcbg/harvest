"""One farm day over ROS 2 and DDS with three INJECTED faults.  Tests ONLY.

Each fault has another reader: a tractor that stands still on its way to work
(Analytics), messages that never arrive (Diagnostics, Communication) and a
tractor whose motion reports repeat one number (Diagnostics, Data quality and
sources).  The farm and its faults are invented here.  The alerts are not: the
real rules raise them, on what the real ingestor stored.
"""
from __future__ import annotations

import json
from typing import Any, Dict, List, Optional, Sequence

from harvest_integrations.analytics import rules
from tests.support.dds import Wire
from tests.support.history import ENERGY_MODEL, START_MS, FakeFarm, History

#: rule -> the one place where its alert belongs.
PLACES = {"tractor.stalled": "analytics", "dds.messages": "communication",
          "telemetry.frozen": "data_quality"}


class MixedDay:
    def __init__(self, history: History, start_ms: int = START_MS, **config: Any):
        self.history = history
        self.farm = FakeFarm(start_ms=start_ms, period_s=1.0,
                             **{"energy_model": ENERGY_MODEL, **config})
        self.wire = Wire(self.farm)
        self.engine = rules.Engine(history.store, now=lambda: self.farm.ms / 1000.0)
        self.broker = {"reachable": True, "since_ms": start_ms}
        self._stuck: Optional[int] = None
        self._take(self.wire.event("run.started", day="2026-06-01"))
        self._take(self.wire.event("task.assigned", "T1", "tractor_1", to="assigned",
                                   name="Mowing"))

    @property
    def run_id(self) -> str:
        return self.farm.run_id

    def _take(self, *entities: Dict[str, Any]) -> None:
        for entity in entities:
            self.engine.observe(self.history.take([entity], self.farm.ms + 30))

    def second(self) -> None:
        """The rules look at the services, as they do every second."""
        with self.history.store.transaction():
            self.engine.evaluate({
                "updated_ms": self.farm.ms + 50, "started_ms": self.farm.started_ms,
                "broker": self.broker, "rejected": {},
                "dds": {**self.history.ingestor.dds.status(), "switched_off_ms": None}})

    def play(self, seconds: int, lost: bool = False) -> "MixedDay":
        """Time passes.  ``lost``: everything is sent and nothing arrives."""
        for _ in range(seconds):
            messages = self.wire.cycle()
            if not lost:
                self._take(*messages)
                self.second()
            self.farm.tick()
            if self._stuck is not None:
                self.farm.motion["tractor_2"]["seq"] = self._stuck
        return self

    def faults(self) -> "MixedDay":
        """The three of them, one after the other; all are open at the end."""
        self.play(10)
        self.farm.drive("tractor_1", "T1", speed=0.0)              # sent, and does not move
        self._stuck = self.farm.motion["tractor_2"]["seq"]         # the same number from now on
        return self.play(75).play(4, lost=True).play(3)

    def recover(self) -> "MixedDay":
        self.farm.motion["tractor_1"]["speed_mps"] = 3.0
        self._stuck = None
        return self.play(75)

    def close(self) -> "MixedDay":
        self.farm.state, self.farm.closed = "closed", {
            "ended_unix": self.farm.ms / 1000.0, "closed_reason": "session_stopped",
            "outcome": "partial"}
        self._take(self.wire.event("run.closed", reason="session_stopped", outcome="partial"))
        for _ in range(9):                      # the services are watched beyond the end of a day
            self.farm.ms += 10_000
            self.second()
        return self

    def alerts(self) -> List[Dict[str, Any]]:
        return [dict(r) for r in self.history.store.db.execute(
            "SELECT * FROM alerts ORDER BY rule")]


def made_up_alerts(history: History, run_id: Optional[str], count: int = 1, *,
                   rule: str = "grid.over_cap", category: str = "operational",
                   severity: str = "warning", state: str = "resolved",
                   related: Sequence[str] = ("grid",), prefix: str = "made-up",
                   first_ms: int = START_MS) -> List[str]:
    """INJECTED rows, as many as no test could wait for.  Two begin at each moment."""
    ids = [f"{prefix}-{rule}-{severity}-{n:04d}" for n in range(count)]
    with history.store.transaction():
        for n, alert_id in enumerate(ids):
            at = first_ms + n // 2 * 100
            history.store.db.execute(
                "INSERT INTO alerts (alert_id, run_id, rule, rule_version, category, severity, "
                "method, asset_id, related, state, first_ms, last_ms, resolved_ms, title, "
                "updated_ms) VALUES (?, ?, ?, 1, ?, ?, 'rule', ?, ?, ?, ?, ?, ?, ?, 0)",
                (alert_id, run_id, rule, category, severity, related[0], json.dumps(list(related)),
                 state, at, at + 50, None if state == "open" else at + 50, f"Made up {n} {rule}"))
    return ids


__all__ = ["MixedDay", "PLACES", "made_up_alerts"]
