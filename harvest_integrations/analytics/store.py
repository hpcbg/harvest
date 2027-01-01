"""The history database: schema, migrations, bounded writes, retention.

One SQLite file in WAL mode.  ONE process writes it (the collector); any number
read it, each through its own read-only connection.  Nothing else in HARVEST
needs it: with the file missing, locked or full, the farm runs on and only its
history has a hole -- which is then recorded as one.

Layout.  A RUN owns SERIES (one asset, one metric), a series owns SAMPLES.  A
sample is identified by its series, its observation time AND the message that
brought it: the SOURCE (a publisher on one ROS 2 topic; 0 for HARVEST's own
mirror, which writes one state per time) and that publisher's number for it.  Two
readings of one millisecond stay two; storing one twice is impossible, and
storing it late is ordinary.  Words are kept once, in ``labels``; a sample of a
word holds its number.  When a run's samples expire, its levels survive as
15-minute summaries and its states as their changes.

Times are integers, UTC milliseconds, of the OBSERVATION; the farm's own clock
is kept beside them in minutes since the run's midnight.
"""
from __future__ import annotations

import contextlib
import json
import os
import sqlite3
import time
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Optional, Sequence, Tuple

DB_ENV = "HARVEST_HISTORY_DB"

# Quality of a sample: 0 is an ordinary one.
LATE = 1              # arrived after a newer sample of its series
RECONCILED = 2        # read back from the broker, not notified
FINAL = 4             # from the record a run is closed with

#: Samples per transaction.  A write never holds the database longer.
WRITE_CHUNK = 5000

MIGRATIONS: Tuple[Tuple[int, str, str], ...] = (
    (1, "runs, series, samples, events and gaps", """
        CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT NOT NULL) WITHOUT ROWID;
        CREATE TABLE runs (
            run_pk INTEGER PRIMARY KEY,
            run_id TEXT NOT NULL UNIQUE,
            source_kind TEXT NOT NULL DEFAULT 'unknown',
            time_base TEXT NOT NULL DEFAULT 'farm',
            farm_id TEXT, farm_name TEXT, profile TEXT, engine TEXT, backend TEXT,
            session_id TEXT, farm_day TEXT, day_serial INTEGER, segment INTEGER,
            state TEXT NOT NULL DEFAULT 'active',
            outcome TEXT, start_reason TEXT, closed_reason TEXT,
            started_ms INTEGER, ended_ms INTEGER,
            farm_start REAL, farm_end REAL, work_completed REAL,
            config TEXT, config_hash TEXT, mirror_period_s REAL,
            first_ms INTEGER, last_ms INTEGER,
            first_seen_ms INTEGER NOT NULL, last_seen_ms INTEGER NOT NULL,
            finalized INTEGER NOT NULL DEFAULT 0,
            raw_expired_ms INTEGER);
        CREATE INDEX runs_by_start ON runs (started_ms);
        CREATE TABLE series (
            series_id INTEGER PRIMARY KEY,
            run_pk INTEGER NOT NULL REFERENCES runs (run_pk) ON DELETE CASCADE,
            asset_id TEXT NOT NULL, metric TEXT NOT NULL,
            UNIQUE (run_pk, metric, asset_id));
        CREATE TABLE labels (label_id INTEGER PRIMARY KEY, text TEXT NOT NULL UNIQUE);
        CREATE TABLE samples (
            series_id INTEGER NOT NULL, ms INTEGER NOT NULL, farm REAL,
            value REAL NOT NULL, quality INTEGER NOT NULL DEFAULT 0, delay_ms INTEGER,
            PRIMARY KEY (series_id, ms)) WITHOUT ROWID;
        CREATE TABLE events (
            event_id TEXT PRIMARY KEY, stream_id TEXT NOT NULL, seq INTEGER NOT NULL,
            run_id TEXT, kind TEXT NOT NULL, ms INTEGER NOT NULL, farm REAL,
            subject TEXT, tractor_id TEXT, data TEXT, received_ms INTEGER NOT NULL
        ) WITHOUT ROWID;
        CREATE INDEX events_by_run ON events (run_id, ms);
        CREATE INDEX events_by_stream ON events (stream_id, seq);
        CREATE TABLE streams (
            stream_id TEXT PRIMARY KEY, first_seq INTEGER NOT NULL, delivered_seq INTEGER,
            last_seq INTEGER, lost INTEGER NOT NULL DEFAULT 0, durable INTEGER,
            updated_ms INTEGER NOT NULL) WITHOUT ROWID;
        CREATE TABLE gaps (
            gap_id INTEGER PRIMARY KEY, scope TEXT NOT NULL, asset_id TEXT, run_id TEXT,
            start_ms INTEGER NOT NULL, end_ms INTEGER, farm_start REAL, farm_end REAL,
            reason TEXT NOT NULL, detail TEXT);
        CREATE INDEX gaps_by_time ON gaps (start_ms);
    """),
    (2, "alerts, run summaries and 15-minute rollups", """
        CREATE TABLE alerts (
            alert_id TEXT PRIMARY KEY, run_id TEXT, rule TEXT NOT NULL,
            rule_version INTEGER NOT NULL, category TEXT NOT NULL, severity TEXT NOT NULL,
            method TEXT NOT NULL, asset_id TEXT NOT NULL, related TEXT, state TEXT NOT NULL,
            first_ms INTEGER NOT NULL, last_ms INTEGER NOT NULL,
            first_farm REAL, last_farm REAL, resolved_ms INTEGER, resolved_farm REAL,
            resolution TEXT, occurrences INTEGER NOT NULL DEFAULT 1, title TEXT NOT NULL, detail TEXT,
            evidence TEXT, limits TEXT, updated_ms INTEGER NOT NULL) WITHOUT ROWID;
        CREATE INDEX alerts_by_run ON alerts (run_id, first_ms);
        CREATE INDEX alerts_by_time ON alerts (first_ms);
        CREATE TABLE summaries (
            run_pk INTEGER PRIMARY KEY REFERENCES runs (run_pk) ON DELETE CASCADE,
            version INTEGER NOT NULL, computed_ms INTEGER NOT NULL, body TEXT NOT NULL);
        CREATE TABLE segments (
            run_pk INTEGER NOT NULL REFERENCES runs (run_pk) ON DELETE CASCADE,
            from_ms INTEGER NOT NULL, to_ms INTEGER NOT NULL, body TEXT NOT NULL,
            PRIMARY KEY (run_pk, from_ms)) WITHOUT ROWID;
        CREATE TABLE rollups (
            series_id INTEGER NOT NULL, bucket INTEGER NOT NULL, n INTEGER NOT NULL,
            vmin REAL NOT NULL, vmax REAL NOT NULL, vfirst REAL NOT NULL, vlast REAL NOT NULL,
            ms_min INTEGER NOT NULL, ms_max INTEGER NOT NULL,
            ms_first INTEGER NOT NULL, ms_last INTEGER NOT NULL,
            farm_min REAL, farm_max REAL, farm_first REAL, farm_last REAL,
            covered_min REAL NOT NULL, integral REAL NOT NULL,
            PRIMARY KEY (series_id, bucket)) WITHOUT ROWID;
    """),
    (3, "ROS 2 publishers as sources, unfinished days, time of detection", """
        CREATE TABLE sources (
            source_id INTEGER PRIMARY KEY, topic TEXT NOT NULL, stream TEXT NOT NULL,
            kind TEXT NOT NULL, participant TEXT, first_seq INTEGER, last_seq INTEGER,
            received INTEGER NOT NULL DEFAULT 0, duplicates INTEGER NOT NULL DEFAULT 0,
            missing INTEGER NOT NULL DEFAULT 0, withheld INTEGER NOT NULL DEFAULT 0,
            holes TEXT, first_ms INTEGER NOT NULL, last_ms INTEGER NOT NULL,
            UNIQUE (topic, stream));
        CREATE TABLE origins (
            run_pk INTEGER NOT NULL REFERENCES runs (run_pk) ON DELETE CASCADE,
            asset_id TEXT NOT NULL, family TEXT NOT NULL, since_ms INTEGER NOT NULL,
            origin TEXT NOT NULL, reason TEXT NOT NULL, superseded INTEGER NOT NULL DEFAULT 0,
            PRIMARY KEY (run_pk, asset_id, family, since_ms)) WITHOUT ROWID;
        CREATE TABLE samples_by_message (
            series_id INTEGER NOT NULL, ms INTEGER NOT NULL,
            source INTEGER NOT NULL DEFAULT 0, seq INTEGER NOT NULL DEFAULT 0, farm REAL,
            value REAL NOT NULL, quality INTEGER NOT NULL DEFAULT 0, delay_ms INTEGER,
            PRIMARY KEY (series_id, ms, source, seq)) WITHOUT ROWID;
        INSERT INTO samples_by_message (series_id, ms, farm, value, quality, delay_ms)
            SELECT series_id, ms, farm, value, quality, delay_ms FROM samples;
        DROP TABLE samples;
        ALTER TABLE samples_by_message RENAME TO samples;
        ALTER TABLE events ADD COLUMN origin TEXT NOT NULL DEFAULT 'http';
        ALTER TABLE runs ADD COLUMN continues TEXT;
        ALTER TABLE runs ADD COLUMN unfinished TEXT;
        ALTER TABLE alerts ADD COLUMN detected_ms INTEGER;
        ALTER TABLE alerts ADD COLUMN detected_farm REAL;
    """),
    # NULL: the record is whole.  Otherwise JSON: the parts it came without
    # ("parts"), and the gap that says so for as long as they are missing ("gap").
    (4, "events of which only the outline arrived", """
        ALTER TABLE events ADD COLUMN incomplete TEXT;
    """),
    # How many of a summary's ``n`` samples came over DDS.  NULL: summarised
    # before this was counted, and nobody knows any more.
    (5, "which way the samples of a rollup came", """
        ALTER TABLE rollups ADD COLUMN n_dds INTEGER;
    """),
)
SCHEMA_VERSION = MIGRATIONS[-1][0]

_RUN_COLUMNS = (
    "source_kind", "time_base", "farm_id", "farm_name", "profile", "engine", "backend",
    "session_id", "farm_day", "day_serial", "segment", "state", "outcome", "start_reason",
    "closed_reason", "started_ms", "ended_ms", "farm_start", "farm_end", "work_completed",
    "config", "config_hash", "mirror_period_s", "first_ms", "last_ms", "last_seen_ms",
    "finalized", "raw_expired_ms", "continues", "unfinished")

# How a reading came into the broker.
HTTP, DDS = "http", "dds"
# What a summary of several readings, or a reader that cannot tell, says instead.
MIXED, UNKNOWN_ORIGIN = "mixed", "unknown"


class NewerSchema(RuntimeError):
    """The file was written by a newer HARVEST; this one must not touch it."""


class OlderSchema(RuntimeError):
    """The collector, which alone may upgrade the file, has not done so yet."""


class NotHistory(RuntimeError):
    """The file is not a history database (or has none of its tables yet)."""


# --------------------------------------------------------------------------- #
#  Connections
# --------------------------------------------------------------------------- #
def connect_writer(path: Path) -> sqlite3.Connection:
    path.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(str(path), timeout=10.0, isolation_level=None,
                         check_same_thread=False)
    db.execute("PRAGMA auto_vacuum=INCREMENTAL")     # takes effect on a new file only
    db.execute("PRAGMA journal_mode=WAL")
    # NORMAL: a power cut may cost the last transactions, never the database.
    db.execute("PRAGMA synchronous=NORMAL")
    db.execute("PRAGMA foreign_keys=ON")
    db.execute("PRAGMA wal_autocheckpoint=1000")
    db.execute("PRAGMA journal_size_limit=33554432")
    db.row_factory = sqlite3.Row
    return db


def connect_reader(path: Path, *, max_steps: int = 0) -> sqlite3.Connection:
    """A read-only connection: SQLite itself refuses every write through it.

    ``max_steps`` bounds the work of one statement (virtual-machine steps, in
    thousands); beyond it the statement is interrupted.
    """
    if not path.exists():
        raise FileNotFoundError(str(path))
    db = sqlite3.connect(f"file:{path}?mode=ro", uri=True, timeout=3.0, isolation_level=None,
                         check_same_thread=False)
    db.execute("PRAGMA query_only=ON")
    db.row_factory = sqlite3.Row
    if max_steps:
        budget = [max_steps]

        def spent() -> int:
            budget[0] -= 1
            return 1 if budget[0] < 0 else 0
        db.set_progress_handler(spent, 1000)
    try:
        version = schema_version(db)
        if version == 0:
            raise NotHistory(str(path))
        if version > SCHEMA_VERSION:
            raise NewerSchema(f"history schema {version}, this HARVEST reads up to "
                              f"{SCHEMA_VERSION}")
        if version < SCHEMA_VERSION:
            raise OlderSchema(f"history schema {version}, this HARVEST reads {SCHEMA_VERSION}")
    except BaseException:
        db.close()
        raise
    return db


def schema_version(db: sqlite3.Connection) -> int:
    known = db.execute("SELECT 1 FROM sqlite_master WHERE type='table' "
                       "AND name='schema_migrations'").fetchone()
    if not known:
        return 0
    return int(db.execute("SELECT COALESCE(MAX(version), 0) FROM schema_migrations")
               .fetchone()[0])


def migrate(db: sqlite3.Connection, target: int = SCHEMA_VERSION) -> List[int]:
    """Bring the schema up to ``target``; each step is all or nothing."""
    db.execute("CREATE TABLE IF NOT EXISTS schema_migrations ("
               "version INTEGER PRIMARY KEY, description TEXT NOT NULL, applied_ms INTEGER NOT NULL)")
    current = schema_version(db)
    if current > SCHEMA_VERSION:
        raise NewerSchema(f"history schema {current}, this HARVEST writes {SCHEMA_VERSION}")
    done = []
    for version, description, script in MIGRATIONS:
        if version <= current or version > target:
            continue
        db.execute("BEGIN IMMEDIATE")
        try:
            for statement in _statements(script):
                db.execute(statement)
            db.execute("INSERT INTO schema_migrations VALUES (?, ?, ?)",
                       (version, description, int(time.time() * 1000)))
            db.execute("COMMIT")
        except BaseException:
            db.execute("ROLLBACK")
            raise
        done.append(version)
    return done


def _statements(script: str) -> Iterator[str]:
    for part in script.split(";"):
        if part.strip():
            yield part


# --------------------------------------------------------------------------- #
#  The writer
# --------------------------------------------------------------------------- #
class HistoryStore:
    """The single writer.  Not thread-safe: one thread owns it."""

    def __init__(self, path: Path, now=time.time):
        self.path, self._now = Path(path), now
        self.db = connect_writer(self.path)
        try:
            self.migrated = migrate(self.db)
        except BaseException:
            self.db.close()
            raise
        self._series: Dict[Tuple[int, str, str], int] = {}
        self._labels: Dict[str, int] = {}
        if self.meta("history_started_ms") is None:
            self.set_meta("history_started_ms", int(self._now() * 1000))

    def close(self) -> None:
        try:
            self.db.execute("PRAGMA optimize")
        except sqlite3.Error:
            pass
        self.db.close()

    @contextlib.contextmanager
    def transaction(self) -> Iterator[None]:
        self.db.execute("BEGIN IMMEDIATE")
        try:
            yield
            self.db.execute("COMMIT")
        except BaseException:
            with contextlib.suppress(sqlite3.Error):
                self.db.execute("ROLLBACK")
            # Ids handed out in the transaction may never have existed.
            self._series.clear()
            self._labels.clear()
            raise

    # -- meta -------------------------------------------------------------------
    def meta(self, key: str) -> Optional[Any]:
        return read_meta(self.db, key)

    def set_meta(self, key: str, value: Any) -> None:
        self.db.execute("INSERT INTO meta (key, value) VALUES (?, ?) "
                        "ON CONFLICT (key) DO UPDATE SET value = excluded.value",
                        (key, json.dumps(value, separators=(",", ":"))))

    # -- runs, series, labels -----------------------------------------------------
    def run(self, run_id: str) -> Optional[Dict[str, Any]]:
        row = self.db.execute("SELECT * FROM runs WHERE run_id = ?", (run_id,)).fetchone()
        return dict(row) if row else None

    def ensure_run(self, run_id: str, seen_ms: int) -> Dict[str, Any]:
        """The run's row; a stub when its own description has not arrived yet."""
        self.db.execute("INSERT OR IGNORE INTO runs (run_id, first_seen_ms, last_seen_ms) "
                        "VALUES (?, ?, ?)", (run_id, seen_ms, seen_ms))
        return self.run(run_id)

    def update_run(self, run_pk: int, **fields: Any) -> None:
        unknown = set(fields) - set(_RUN_COLUMNS)
        if unknown:
            raise KeyError(f"not a run column: {sorted(unknown)}")
        if fields:
            # Column names come from the fixed tuple above, never from data.
            self.db.execute(f"UPDATE runs SET {', '.join(f'{k} = ?' for k in fields)} "
                            "WHERE run_pk = ?", (*fields.values(), run_pk))

    def series_id(self, run_pk: int, metric: str, asset_id: str) -> int:
        key = (run_pk, metric, asset_id)
        found = self._series.get(key)
        if found is None:
            self.db.execute("INSERT OR IGNORE INTO series (run_pk, metric, asset_id) "
                            "VALUES (?, ?, ?)", key)
            found = self._series[key] = int(self.db.execute(
                "SELECT series_id FROM series WHERE run_pk = ? AND metric = ? AND asset_id = ?",
                key).fetchone()[0])
            if len(self._series) > 20000:
                self._series = {key: found}
        return found

    def label_id(self, text: str) -> int:
        found = self._labels.get(text)
        if found is None:
            self.db.execute("INSERT OR IGNORE INTO labels (text) VALUES (?)", (text,))
            found = self._labels[text] = int(self.db.execute(
                "SELECT label_id FROM labels WHERE text = ?", (text,)).fetchone()[0])
            if len(self._labels) > 20000:
                self._labels = {text: found}
        return found

    def last_ms(self, series_id: int) -> Optional[int]:
        row = self.db.execute("SELECT MAX(ms) FROM samples WHERE series_id = ?",
                              (series_id,)).fetchone()
        return row[0]

    def add_sample(self, series_id: int, ms: int, farm: Optional[float], value: float,
                   quality: int, delay_ms: Optional[int], source: int = 0, seq: int = 0) -> bool:
        """Store one observation; False when that very message is already there."""
        return self.db.execute(
            "INSERT OR IGNORE INTO samples (series_id, ms, source, seq, farm, value, quality, "
            "delay_ms) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (series_id, ms, source, seq, farm, value, quality, delay_ms)).rowcount > 0

    # -- gaps ---------------------------------------------------------------------
    def add_gap(self, scope: str, reason: str, start_ms: int, end_ms: Optional[int] = None, *,
                asset_id: Optional[str] = None, run_id: Optional[str] = None,
                farm_start: Optional[float] = None, farm_end: Optional[float] = None,
                detail: Optional[str] = None) -> int:
        return int(self.db.execute(
            "INSERT INTO gaps (scope, asset_id, run_id, start_ms, end_ms, farm_start, farm_end, "
            "reason, detail) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (scope, asset_id, run_id, start_ms, end_ms, farm_start, farm_end, reason, detail)
        ).lastrowid)

    def open_gap(self, scope: str, reason: str, *, asset_id: Optional[str] = None,
                 run_id: Optional[str] = None) -> Optional[Dict[str, Any]]:
        row = self.db.execute(
            "SELECT * FROM gaps WHERE end_ms IS NULL AND scope = ? AND reason = ? "
            "AND asset_id IS ? AND run_id IS ? ORDER BY gap_id DESC LIMIT 1",
            (scope, reason, asset_id, run_id)).fetchone()
        return dict(row) if row else None

    def close_gap(self, gap_id: int, end_ms: int, farm_end: Optional[float] = None) -> None:
        self.db.execute("UPDATE gaps SET end_ms = MAX(start_ms, ?), farm_end = ? "
                        "WHERE gap_id = ?", (end_ms, farm_end, gap_id))

    # -- size and retention ---------------------------------------------------------
    def size_bytes(self) -> int:
        return database_size(self.path)

    def live_bytes(self) -> int:
        """Bytes the content needs (the file keeps freed pages for a while)."""
        page = self.db.execute("PRAGMA page_size").fetchone()[0]
        pages = self.db.execute("PRAGMA page_count").fetchone()[0]
        free = self.db.execute("PRAGMA freelist_count").fetchone()[0]
        return int(page * (pages - free))

    def expire(self, *, raw_days: float, rollup_days: float, max_bytes: int,
               compact) -> Dict[str, int]:
        """Apply retention.  Whole runs, oldest first, never the open one.

        ``compact(run_pk)`` must have summarised a run before its samples go;
        it returns False when it could not, and the samples then stay.
        """
        now_ms = int(self._now() * 1000)
        removed = {"samples_expired_runs": 0, "runs_removed": 0}
        old = now_ms - int(rollup_days * 86_400_000)
        for (run_pk,) in self.db.execute(
                "SELECT run_pk FROM runs WHERE state = 'closed' AND last_seen_ms < ?",
                (old,)).fetchall():
            self.remove_run(run_pk)
            removed["runs_removed"] += 1
        horizon = now_ms - int(raw_days * 86_400_000)
        candidates = [r[0] for r in self.db.execute(
            "SELECT run_pk FROM runs WHERE state = 'closed' AND raw_expired_ms IS NULL "
            "AND last_seen_ms < ? ORDER BY last_seen_ms", (horizon,)).fetchall()]
        for run_pk in candidates:
            if compact(run_pk):
                self.drop_samples(run_pk)
                removed["samples_expired_runs"] += 1
        while max_bytes > 0 and self.live_bytes() > max_bytes:
            row = self.db.execute(
                "SELECT run_pk FROM runs WHERE state = 'closed' AND raw_expired_ms IS NULL "
                "ORDER BY last_seen_ms LIMIT 1").fetchone()
            if row is None or not compact(row[0]):
                break
            self.drop_samples(row[0])
            removed["samples_expired_runs"] += 1
        self.db.execute("DELETE FROM events WHERE run_id IS NOT NULL AND run_id NOT IN "
                        "(SELECT run_id FROM runs) AND received_ms < ?", (old,))
        self.db.execute("DELETE FROM alerts WHERE run_id IS NULL AND last_ms < ?", (old,))
        self.db.execute("DELETE FROM gaps WHERE end_ms IS NOT NULL AND end_ms < ?", (old,))
        self.db.execute("DELETE FROM sources WHERE last_ms < ? AND source_id NOT IN "
                        "(SELECT DISTINCT source FROM samples)", (old,))
        self.db.execute("PRAGMA incremental_vacuum(2000)")
        return removed

    def drop_samples(self, run_pk: int) -> None:
        """Expire a run's samples: levels go (their rollups stay), states keep
        the samples at which they changed."""
        from . import catalog                                  # noqa: PLC0415
        with self.transaction():
            for series_id, metric in self.db.execute(
                    "SELECT series_id, metric FROM series WHERE run_pk = ?", (run_pk,)).fetchall():
                kind = catalog.BY_NAME[metric].kind if metric in catalog.BY_NAME else "gauge"
                if kind in ("gauge", "counter"):
                    self.db.execute("DELETE FROM samples WHERE series_id = ?", (series_id,))
                else:
                    self.db.execute("""
                        DELETE FROM samples WHERE series_id = ? AND (ms, source, seq) IN (
                            SELECT ms, source, seq FROM (
                                SELECT ms, source, seq, value, LAG(value) OVER w AS before,
                                       LEAD(value) OVER w AS after
                                FROM samples WHERE series_id = ?
                                WINDOW w AS (ORDER BY ms, source, seq))
                            WHERE before = value AND after = value)""", (series_id, series_id))
            self.db.execute("UPDATE runs SET raw_expired_ms = ? WHERE run_pk = ?",
                            (int(self._now() * 1000), run_pk))

    def remove_run(self, run_pk: int) -> None:
        with self.transaction():
            row = self.db.execute("SELECT run_id FROM runs WHERE run_pk = ?", (run_pk,)).fetchone()
            if row is None:
                return
            for table in ("samples", "rollups"):
                self.db.execute(f"DELETE FROM {table} WHERE series_id IN "
                                "(SELECT series_id FROM series WHERE run_pk = ?)", (run_pk,))
            for table in ("events", "alerts", "gaps"):
                self.db.execute(f"DELETE FROM {table} WHERE run_id = ?", (row[0],))
            self.db.execute("DELETE FROM runs WHERE run_pk = ?", (run_pk,))
        self._series.clear()


# --------------------------------------------------------------------------- #
#  Shared by the writer and the readers
# --------------------------------------------------------------------------- #
def read_meta(db: sqlite3.Connection, key: str) -> Optional[Any]:
    row = db.execute("SELECT value FROM meta WHERE key = ?", (key,)).fetchone()
    return json.loads(row[0]) if row else None


def database_size(path: Path) -> int:
    """Bytes on disk, the write-ahead log included."""
    total = 0
    for suffix in ("", "-wal", "-shm"):
        with contextlib.suppress(OSError):
            total += os.stat(f"{path}{suffix}").st_size
    return total


def path_from_env() -> Optional[Path]:
    value = os.environ.get(DB_ENV, "").strip()
    return Path(value) if value else None


def load_samples(db: sqlite3.Connection, series_id: int, start_ms: Optional[int] = None,
                 end_ms: Optional[int] = None, limit: Optional[int] = None
                 ) -> List[Tuple[int, Optional[float], float, int]]:
    """``(ms, farm, value, quality)`` in time order."""
    where, args = "series_id = ?", [series_id]
    if start_ms is not None:
        where, args = where + " AND ms >= ?", args + [start_ms]
    if end_ms is not None:
        where, args = where + " AND ms <= ?", args + [end_ms]
    sql = f"SELECT ms, farm, value, quality FROM samples WHERE {where} ORDER BY ms, source, seq"
    if limit is not None:
        sql, args = sql + " LIMIT ?", args + [int(limit)]
    return [tuple(r) for r in db.execute(sql, args)]


def labels_of(db: sqlite3.Connection, ids: Iterable[int]) -> Dict[int, str]:
    wanted: Sequence[int] = sorted({int(i) for i in ids})
    out: Dict[int, str] = {}
    for start in range(0, len(wanted), 500):
        part = wanted[start:start + 500]
        out.update({int(k): v for k, v in db.execute(
            f"SELECT label_id, text FROM labels WHERE label_id IN ({','.join('?' * len(part))})",
            part)})
    return out


__all__ = ["DB_ENV", "DDS", "FINAL", "HTTP", "HistoryStore", "LATE", "MIGRATIONS", "MIXED",
           "NewerSchema", "NotHistory", "RECONCILED", "SCHEMA_VERSION", "UNKNOWN_ORIGIN",
           "WRITE_CHUNK", "connect_reader", "connect_writer", "database_size", "labels_of",
           "load_samples", "migrate", "path_from_env", "read_meta", "schema_version"]
