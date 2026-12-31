"""Which way each group of readings comes into the broker: one at a time.

The same meter is read by two programs.  The HTTP mirror writes what it read to
``FarmEnergySystem``, the ROS 2 node publishes what it read, and Orion-LD files
it under ``RosGridTelemetry``.  Kept side by side, every kilowatt would be there
twice.  So for each run, asset and family of metrics (``grid``, ``tractor``,
``motion``, ...) one way is the ORIGIN of the history, and the other's readings
are counted, not stored:

* until something arrives over DDS, it is the HTTP mirror;
* the first reading over DDS makes DDS the origin, also when the mirror was
  quicker with this one and has told it already;
* a run that begins while messages arrive over DDS waits a moment for them
  (``HOLD_MS``): the mirror is often the quicker one, and a day that DDS tells
  from its first second must not begin with somebody else's readings.  They are
  kept back, not dropped: what DDS turns out not to tell is stored after all;
* it stays that when DDS falls silent.  The mirror does NOT step in: a dead
  publisher is a gap and an alert, not a reason to change the source unseen;
* only when ROS 2 is switched off on purpose does the mirror take over again.

Every change is a row with its time and its reason.
"""
from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

from ..dds.observations import DDS_FAMILIES
from .store import DDS, HTTP, HistoryStore

#: The description of the run itself is treated the same way.
RUN_FAMILY = "run"
CONTESTED = DDS_FAMILIES | {RUN_FAMILY}
#: How long the mirror's first readings of a group wait, and how recent the last
#: message must be for it to be worth waiting.  Publishers send once a second.
HOLD_MS, DDS_LIVE_MS = 5_000, 10_000


class Origins:
    def __init__(self, store: HistoryStore):
        self.store = store
        self._groups: Dict[Tuple[int, str, str], Dict[str, Any]] = {}
        #: When ROS 2 was last reported to be switched off, by HARVEST itself.
        self.ros_off_ms: Optional[int] = None
        #: When an observation last came in over DDS, about whatever device.
        self.dds_heard_ms: Optional[int] = None
        self._open_since: Dict[Tuple[int, str, str], int] = {}

    def forget(self) -> None:
        self._groups.clear()

    def undecided(self, run_pk: int, asset: str, family: str, received_ms: int) -> bool:
        """Should the mirror's reading wait and see whether DDS tells it too?"""
        key = (run_pk, asset, family)
        if family not in CONTESTED or self.ros_off_ms is not None or self.dds_heard_ms is None \
                or received_ms - self.dds_heard_ms > DDS_LIVE_MS or self._group(*key) is not None:
            return False
        if len(self._open_since) > 5000:
            self._open_since.clear()
        return received_ms - self._open_since.setdefault(key, received_ms) < HOLD_MS

    def of(self, run_pk: int, asset: str, family: str) -> Optional[str]:
        group = self._group(run_pk, asset, family)
        return group["origin"] if group else None

    def admits(self, run_pk: int, asset: str, family: str, origin: str, ms: int) -> bool:
        """May a reading made at ``ms`` that came this way be stored?"""
        if family not in CONTESTED:
            return True
        group = self._group(run_pk, asset, family)
        if group is None:
            self._begin(run_pk, asset, family, origin, ms, "first")
            return True
        if group["origin"] == origin:
            group["last_ms"] = max(group["last_ms"], ms)
            return True
        told = ms <= group["last_ms"]               # the other way was quicker
        if origin == DDS:
            if self.ros_off_ms is not None and ms < self.ros_off_ms:
                return self._refuse(group)          # a leftover from before the switch
            if told:
                self._refuse(group)
                self.flush()                        # it is about to be replaced
            self._begin(run_pk, asset, family, DDS, max(ms, group["last_ms"] + 1), "dds_available")
            return not told
        if told or self.ros_off_ms is None or not group["last_ms"] < self.ros_off_ms <= ms:
            return self._refuse(group)
        self._begin(run_pk, asset, family, HTTP, ms, "ros_switched_off")
        return True

    @staticmethod
    def _refuse(group: Dict[str, Any]) -> bool:
        group["superseded"] += 1
        group["dirty"] = True
        return False

    def _begin(self, run_pk: int, asset: str, family: str, origin: str, ms: int, reason: str
               ) -> None:
        self.store.db.execute(
            "INSERT OR REPLACE INTO origins (run_pk, asset_id, family, since_ms, origin, reason) "
            "VALUES (?, ?, ?, ?, ?, ?)", (run_pk, asset, family, ms, origin, reason))
        self._groups[(run_pk, asset, family)] = {
            "origin": origin, "since_ms": ms, "last_ms": ms, "superseded": 0, "dirty": False}

    def _group(self, run_pk: int, asset: str, family: str) -> Optional[Dict[str, Any]]:
        key = (run_pk, asset, family)
        if key not in self._groups:
            row = self.store.db.execute(
                "SELECT since_ms, origin, superseded FROM origins WHERE run_pk = ? AND asset_id = ? "
                "AND family = ? ORDER BY since_ms DESC LIMIT 1", key).fetchone()
            if row is None:
                return None
            newest = self.store.db.execute(
                "SELECT MAX(m) FROM (SELECT (SELECT MAX(ms) FROM samples WHERE series_id = "
                "s.series_id) AS m FROM series s WHERE s.run_pk = ? AND s.asset_id = ? "
                "AND substr(s.metric, 1, instr(s.metric, '.') - 1) = ?)", key).fetchone()[0]
            if len(self._groups) > 5000:
                self.flush()
                self._groups.clear()
            self._groups[key] = {**dict(row), "last_ms": max(newest or 0, row["since_ms"]),
                                 "dirty": False}
        return self._groups[key]

    def flush(self) -> None:
        for (run_pk, asset, family), group in self._groups.items():
            if group["dirty"]:
                group["dirty"] = False
                self.store.db.execute(
                    "UPDATE origins SET superseded = ? WHERE run_pk = ? AND asset_id = ? "
                    "AND family = ? AND since_ms = ?",
                    (group["superseded"], run_pk, asset, family, group["since_ms"]))


__all__ = ["CONTESTED", "DDS_LIVE_MS", "HOLD_MS", "Origins", "RUN_FAMILY"]
