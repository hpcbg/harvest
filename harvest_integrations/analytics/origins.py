"""Which way each group of readings comes into the broker: one at a time.

The same meter is read by two programs.  The HTTP mirror writes what it read to
``FarmEnergySystem``, the ROS 2 node publishes what it read, and Orion-LD files
it under ``RosGridTelemetry``.  Kept side by side, every kilowatt would be there
twice.  So for each run, asset and family of metrics (``grid``, ``tractor``,
``motion``, ...) one way is the ORIGIN of the history, and the other's readings
are counted, not stored.

Ownership is a row of STRETCHES of time, each with one owner, and a reading is
stored exactly when the owner of ITS moment is the way it came.  That is decided
by the time of the reading alone, so every metric of one observation gets the
same answer, and one that arrives late still finds the stretch it belongs to:

* until something arrives over DDS, the owner is the HTTP mirror;
* the first reading over DDS makes DDS the owner of everything AFTER the newest
  reading the mirror has stored.  Was the mirror quicker with this very reading,
  it is not stored a second time -- none of its metrics;
* a run that begins while messages arrive over DDS waits a moment for them
  (``HOLD_MS``): the mirror is often the quicker one, and a day that DDS tells
  from its first second must not begin with somebody else's readings.  They are
  kept back, not dropped: what DDS turns out not to tell is stored after all;
* it stays that when DDS falls silent.  The mirror does NOT step in: a dead
  publisher is a gap and an alert, not a reason to change the source unseen;
* only when HARVEST reports that ROS 2 was switched off AND that its node has
  been stopped (``ros_off_ms``, the moment of that confirmation) does the mirror
  take over, from that moment or from DDS's last reading, whichever is later.
  What the node read before it stopped is still DDS's when it arrives late.
  While ROS 2 is off, nothing that comes over DDS takes a group back.

Every change is a row with its time and its reason.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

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
        #: Since when ROS 2 is known to be off: asked for by an operator and
        #: confirmed by the stop of its service.  None: in use, or not known --
        #: a publisher that merely fell silent never sets it.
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
        key = (run_pk, asset, family)
        group = self._group(*key)
        if group is None:
            self._begin(key, origin, ms, "first", ms)
            return True
        if ms < group["since_ms"]:
            # An earlier stretch: it belongs to whoever told the farm then.
            return _owner(group["stretches"], ms) == origin or self._refuse(group)
        if group["origin"] == origin:
            group["last_ms"] = max(group["last_ms"], ms)
            return True
        # The other way, about a moment the present owner has: only a change of
        # hands lets it in.  The boundary is fixed here, once, so the metrics
        # that follow in the same observation are judged by it and not by luck.
        if origin == DDS:
            if self.ros_off_ms is not None:
                return self._refuse(group)          # switched off: the mirror tells this farm
            boundary, reason = group["last_ms"] + 1, "dds_available"
        else:
            if self.ros_off_ms is None:
                return self._refuse(group)          # silent is not switched off
            boundary, reason = max(self.ros_off_ms, group["last_ms"] + 1), "ros_switched_off"
            if ms < boundary:
                return self._refuse(group)          # read before the node was stopped
        told = ms < boundary                        # the mirror was quicker with this one
        if told:
            self._refuse(group)
        self._begin(key, origin, boundary, reason, ms)
        return not told

    @staticmethod
    def _refuse(group: Dict[str, Any]) -> bool:
        group["superseded"] += 1
        group["dirty"] = True
        return False

    def _begin(self, key: Tuple[int, str, str], origin: str, since_ms: int, reason: str,
               ms: int) -> None:
        before = self._groups.get(key)
        if before is not None:
            self._write(key, before)                # its count is about to be replaced
        self.store.db.execute(
            "INSERT OR REPLACE INTO origins (run_pk, asset_id, family, since_ms, origin, reason) "
            "VALUES (?, ?, ?, ?, ?, ?)", (*key, since_ms, origin, reason))
        stretches = [s for s in (before["stretches"] if before else []) if s[0] < since_ms]
        self._groups[key] = {
            "origin": origin, "since_ms": since_ms, "last_ms": max(since_ms, ms), "superseded": 0,
            "dirty": False, "stretches": stretches + [(since_ms, origin)]}

    def _group(self, run_pk: int, asset: str, family: str) -> Optional[Dict[str, Any]]:
        key = (run_pk, asset, family)
        if key not in self._groups:
            rows = self.store.db.execute(
                "SELECT since_ms, origin, superseded FROM origins WHERE run_pk = ? AND asset_id = ? "
                "AND family = ? ORDER BY since_ms", key).fetchall()
            if not rows:
                return None
            newest = self.store.db.execute(
                "SELECT MAX(m) FROM (SELECT (SELECT MAX(ms) FROM samples WHERE series_id = "
                "s.series_id) AS m FROM series s WHERE s.run_pk = ? AND s.asset_id = ? "
                "AND substr(s.metric, 1, instr(s.metric, '.') - 1) = ?)", key).fetchone()[0]
            if len(self._groups) > 5000:
                self.flush()
                self._groups.clear()
            # Everything stored at or after the last change of hands is the
            # present owner's: nobody else was let in since.
            self._groups[key] = {**dict(rows[-1]), "last_ms": max(newest or 0, rows[-1]["since_ms"]),
                                 "dirty": False,
                                 "stretches": [(r["since_ms"], r["origin"]) for r in rows]}
        return self._groups[key]

    def _write(self, key: Tuple[int, str, str], group: Dict[str, Any]) -> None:
        if group["dirty"]:
            group["dirty"] = False
            self.store.db.execute(
                "UPDATE origins SET superseded = ? WHERE run_pk = ? AND asset_id = ? "
                "AND family = ? AND since_ms = ?", (group["superseded"], *key, group["since_ms"]))

    def flush(self) -> None:
        for key, group in self._groups.items():
            self._write(key, group)


def _owner(stretches: List[Tuple[int, str]], ms: int) -> str:
    """Whose moment ``ms`` is.  The first owner also has all the time before it
    began: nobody else told the farm then."""
    owner = stretches[0][1]
    for since_ms, origin in stretches:
        if since_ms > ms:
            break
        owner = origin
    return owner


__all__ = ["CONTESTED", "DDS_LIVE_MS", "HOLD_MS", "Origins", "RUN_FAMILY"]
