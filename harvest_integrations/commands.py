"""One command, one effect: the ledger at the actuation boundary.

A command that reaches HARVEST through a broker, a bridge or a client that tries
again can arrive more than once: the answer to its first delivery was lost, the
program that passed it on was restarted before it had written down that it did,
or a notification was sent a second time.  HARVEST cannot tell a repetition from
a new wish by the contents -- "start charging" twice may be meant twice -- so the
SENDER names each command (``command_id``), and this ledger remembers what
became of every name:

    executing      written down BEFORE the fleet is touched
    done           with the acknowledgements, word for word as they were answered
    failed         the fleet raised an error half way: what it did is not known
    indeterminate  it was "executing" when HARVEST stopped: not known either

A name that comes again gets the stored answer and touches nothing.  The same
name with other contents is refused (``conflict``).  A name whose outcome is not
known is never carried out a second time: whoever sent it decides, and sends a
new name if the wish still stands.

With ``$HARVEST_STATE_DIR`` the ledger is a small SQLite file there and survives
a restart of HARVEST; without it, it lives as long as the process (``durable``
says which).  If the file cannot be written, a named command is refused rather
than carried out unrecorded.

WHAT IT CAN VOUCH FOR.  A ledger forgets: the oldest names go when it is full,
and one in memory is empty after a restart.  ``known_since()`` is the moment
from which nothing was forgotten -- the later of its creation and the newest
name it dropped.  A receiver whose commands are good for a limited time
(``dds/sandbox.py``) asks for ``keep_s``: a name younger than that is never
dropped, and a ledger full of such names takes no new one (:class:`LedgerFull`)
rather than forget one that may still come again.

Standard library only.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import sqlite3
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Optional

SCHEMA = "harvest-command/1"
STATE_DIR_ENV = "HARVEST_STATE_DIR"
LEDGER_FILE = "commands.sqlite3"

#: A name a sender may give: no spaces, nothing a URL or a log line would mangle.
ID = re.compile(r"[A-Za-z0-9_.:\-]{1,128}")
#: Retention, whichever is reached first.  Beyond it a name is new again; a
#: sender that repeats a command after a month means it.
MAX_COMMANDS = 5000
MAX_AGE_S = 30 * 86400.0
#: How long a second delivery waits for the first one, still being carried out.
WAIT_S = 20.0
#: Stored with a command at most; longer answers keep their verdict and lose the detail.
MAX_RESULT_BYTES = 60_000

DONE, EXECUTING, FAILED, INDETERMINATE, CONFLICT = (
    "done", "executing", "failed", "indeterminate", "conflict")
#: States in which nobody knows what the fleet did.
UNKNOWN_OUTCOME = (FAILED, INDETERMINATE)

_STOPPED = ("HARVEST stopped while this command was being carried out. What it did is not "
            "known, and it is not carried out again under this id.")


class LedgerError(RuntimeError):
    """The ledger could not be written: nothing may be carried out under a name."""


class LedgerFull(LedgerError):
    """Every name it holds may still come again: there is no room for another."""


@dataclass
class Outcome:
    """What became of a command: ``state`` as above or ``conflict``;
    ``duplicate`` when this call touched nothing."""
    command_id: str
    state: str
    duplicate: bool
    result: Optional[Dict[str, Any]] = None
    received_unix: Optional[float] = None
    completed_unix: Optional[float] = None

    def document(self) -> Dict[str, Any]:
        return {"command_id": self.command_id, "state": self.state, "duplicate": self.duplicate,
                "received_unix": self.received_unix, "completed_unix": self.completed_unix,
                "result": self.result}


def digest_of(commands: Any) -> str:
    """What makes two deliveries the same command: their contents, key order aside."""
    text = json.dumps(commands, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(text.encode()).hexdigest()


class CommandLedger:
    def __init__(self, path: Optional[Path] = None, *, max_commands: int = MAX_COMMANDS,
                 max_age_s: float = MAX_AGE_S, now: Callable[[], float] = time.time,
                 wait_s: float = WAIT_S, keep_s: float = 0.0):
        self.path = Path(path) if path else None
        self.max_commands, self.max_age_s = int(max_commands), float(max_age_s)
        #: A name is never dropped while it is younger than this.
        self.keep_s = float(keep_s)
        self._now, self._wait_s = now, wait_s
        self._cond = threading.Condition()
        #: Being carried out in THIS process, right now.
        self._running: set = set()
        self.error = ""
        self.durable = False
        self.executed = self.repeated = self.refused = 0
        self._db = self._open(self.path)

    # -- storage ------------------------------------------------------------------
    def _open(self, path: Optional[Path]) -> sqlite3.Connection:
        db = None
        if path is not None:
            try:
                path.parent.mkdir(parents=True, exist_ok=True)
                db = sqlite3.connect(str(path), timeout=5.0, check_same_thread=False,
                                     isolation_level=None)
                db.execute("PRAGMA journal_mode=WAL")
                db.execute("PRAGMA synchronous=FULL")
                self._create(db)
                self.durable = True
            except (sqlite3.Error, OSError) as exc:
                self.error = f"{type(exc).__name__}: {exc}"
                db = None
        if db is None:
            db = sqlite3.connect(":memory:", check_same_thread=False, isolation_level=None)
            self._create(db)
        db.row_factory = sqlite3.Row
        # Whatever was being carried out when the last HARVEST stopped: nobody
        # is carrying it out now, and nobody saw how far it got.
        db.execute("UPDATE commands SET state = ?, completed_unix = ?, result = ? WHERE state = ?",
                   (INDETERMINATE, self._now(), json.dumps({"error": _STOPPED}), EXECUTING))
        return db

    def _create(self, db: sqlite3.Connection) -> None:
        db.execute("""CREATE TABLE IF NOT EXISTS commands (
            command_id TEXT PRIMARY KEY, digest TEXT NOT NULL, state TEXT NOT NULL,
            received_unix REAL NOT NULL, completed_unix REAL, result TEXT) WITHOUT ROWID""")
        db.execute("CREATE INDEX IF NOT EXISTS commands_by_time ON commands (received_unix)")
        # created_unix: since when this ledger exists.  forgotten_unix: when the
        # newest name it has dropped was received.
        db.execute("CREATE TABLE IF NOT EXISTS ledger (key TEXT PRIMARY KEY, value REAL) "
                   "WITHOUT ROWID")
        db.execute("INSERT OR IGNORE INTO ledger (key, value) VALUES ('created_unix', ?)",
                   (self._now(),))

    def _row(self, command_id: str) -> Optional[sqlite3.Row]:
        return self._db.execute("SELECT * FROM commands WHERE command_id = ?",
                                (command_id,)).fetchone()

    def _trim(self) -> None:
        now = self._now()
        self._forget("received_unix < ? AND state != ?", (now - self.max_age_s, EXECUTING))
        # Room for the one that is about to be written.
        extra = (self._db.execute("SELECT COUNT(*) FROM commands").fetchone()[0] + 1
                 - self.max_commands)
        if extra > 0:
            # Without keep_s any name may go, whatever the clock says of its age.
            young = ("AND received_unix <= ? ", (now - self.keep_s,)) if self.keep_s > 0 \
                else ("", ())
            self._forget(
                f"command_id IN (SELECT command_id FROM commands WHERE state != ? {young[0]}"
                "ORDER BY received_unix LIMIT ?)", (EXECUTING, *young[1], extra))
            if self._db.execute("SELECT COUNT(*) FROM commands").fetchone()[0] \
                    >= self.max_commands:
                raise LedgerFull(
                    f"all {self.max_commands} remembered commands are younger than "
                    f"{self.keep_s:g} s or still being carried out")

    def _forget(self, where: str, arguments: tuple) -> None:
        """Drop names, and remember up to when names have been dropped."""
        newest = self._db.execute(f"SELECT MAX(received_unix) FROM commands WHERE {where}",
                                  arguments).fetchone()[0]
        if newest is None:
            return
        self._db.execute(f"DELETE FROM commands WHERE {where}", arguments)
        self._db.execute(
            "INSERT INTO ledger (key, value) VALUES ('forgotten_unix', ?) "
            "ON CONFLICT (key) DO UPDATE SET value = MAX(value, excluded.value)", (newest,))

    def known_since(self) -> float:
        """From when on this ledger has every name it was given: a name it does
        not hold was not carried out if it was first received after this."""
        with self._cond:
            try:
                marks = dict(self._db.execute("SELECT key, value FROM ledger").fetchall())
            except sqlite3.Error as exc:
                self.error = f"{type(exc).__name__}: {exc}"
                raise LedgerError(self.error) from exc
        return max(float(marks.get("created_unix") or 0.0),
                   float(marks.get("forgotten_unix") or 0.0))

    def _outcome(self, row: sqlite3.Row, duplicate: bool) -> Outcome:
        try:
            result = json.loads(row["result"]) if row["result"] else None
        except ValueError:
            result = None
        return Outcome(row["command_id"], row["state"], duplicate, result, row["received_unix"],
                       row["completed_unix"])

    # -- the one way in -----------------------------------------------------------
    def perform(self, command_id: str, commands: Any,
                execute: Callable[[], Dict[str, Any]]) -> Outcome:
        """Carry ``commands`` out under ``command_id`` unless that was done
        before; either way, say what became of them.

        ``execute`` touches the fleet and returns its answer (a JSON object).
        It is called at most once per name, ever -- also when it raises.
        """
        if not isinstance(command_id, str) or not ID.fullmatch(command_id):
            raise ValueError("command_id must be 1 to 128 characters of A-Z a-z 0-9 _ . : -")
        digest = digest_of(commands)
        with self._cond:
            deadline = time.monotonic() + self._wait_s
            try:
                row = self._row(command_id)
                while row is not None and row["state"] == EXECUTING \
                        and command_id in self._running:
                    # The same command, on its way through another request: its
                    # answer is this one's answer.
                    left = deadline - time.monotonic()
                    if left <= 0 or not self._cond.wait(left):
                        break
                    row = self._row(command_id)
                if row is not None:
                    self.repeated += 1
                    if row["digest"] != digest:
                        self.refused += 1
                        return Outcome(command_id, CONFLICT, True, None, row["received_unix"],
                                       row["completed_unix"])
                    return self._outcome(row, True)
                self._trim()
                self._db.execute(
                    "INSERT INTO commands (command_id, digest, state, received_unix) "
                    "VALUES (?, ?, ?, ?)", (command_id, digest, EXECUTING, self._now()))
            except sqlite3.Error as exc:
                # Not read or not written: either way nobody can say afterwards
                # whether this name was carried out, so it is not.
                self.error = f"{type(exc).__name__}: {exc}"
                raise LedgerError(self.error) from exc
            self._running.add(command_id)
        try:
            result = execute()
        except Exception as exc:                                # noqa: BLE001
            return self._finish(command_id, FAILED,
                                {"error": f"{type(exc).__name__}: {exc}"[:500]})
        self.executed += 1
        return self._finish(command_id, DONE, result)

    def _finish(self, command_id: str, state: str, result: Dict[str, Any]) -> Outcome:
        text = json.dumps(result, separators=(",", ":"), default=str)
        if len(text.encode()) > MAX_RESULT_BYTES:
            kept = {k: result[k] for k in ("schema", "accepted", "error") if k in result}
            text = json.dumps({**kept, "truncated": True}, separators=(",", ":"), default=str)
        with self._cond:
            try:
                self._db.execute(
                    "UPDATE commands SET state = ?, completed_unix = ?, result = ? "
                    "WHERE command_id = ?", (state, self._now(), text, command_id))
            except sqlite3.Error as exc:
                # It stays "executing" on disk, and is "indeterminate" after a
                # restart: that is the truth of what is on record.
                self.error = f"{type(exc).__name__}: {exc}"
            self._running.discard(command_id)
            self._cond.notify_all()
            try:
                row = self._row(command_id)
            except sqlite3.Error:
                row = None
        outcome = self._outcome(row, False) if row is not None else Outcome(
            command_id, state, False, result)
        outcome.result = result if state == DONE and outcome.state == DONE else outcome.result
        return outcome

    # -- reading ------------------------------------------------------------------
    def get(self, command_id: str) -> Optional[Outcome]:
        """What is on record about a name, or None."""
        if not isinstance(command_id, str) or not ID.fullmatch(command_id):
            return None
        with self._cond:
            try:
                row = self._row(command_id)
            except sqlite3.Error as exc:
                self.error = f"{type(exc).__name__}: {exc}"
                raise LedgerError(self.error) from exc
        return self._outcome(row, True) if row is not None else None

    def status(self) -> Dict[str, Any]:
        with self._cond:
            try:
                counts = {state: count for state, count in self._db.execute(
                    "SELECT state, COUNT(*) FROM commands GROUP BY state")}
            except sqlite3.Error as exc:
                self.error, counts = f"{type(exc).__name__}: {exc}", {}
        try:
            since: Optional[float] = self.known_since()
        except LedgerError:
            since = None
        return {"schema": SCHEMA, "durable": self.durable, "error": self.error or None,
                "remembered": sum(counts.values()), "by_state": counts,
                "executed": self.executed, "repeated": self.repeated, "refused": self.refused,
                "known_since_unix": since,
                "retention": {"max_commands": self.max_commands, "max_age_s": self.max_age_s,
                              "keep_s": self.keep_s}}

    def close(self) -> None:
        with self._cond:
            try:
                self._db.close()
            except sqlite3.Error:
                pass


def ledger_from_env() -> CommandLedger:
    """The ledger under ``$HARVEST_STATE_DIR``, or one in memory without it."""
    root = os.environ.get(STATE_DIR_ENV, "").strip()
    return CommandLedger(Path(root) / LEDGER_FILE if root else None)


__all__ = ["CONFLICT", "CommandLedger", "DONE", "EXECUTING", "FAILED", "ID", "INDETERMINATE",
           "LEDGER_FILE", "LedgerError", "LedgerFull", "MAX_AGE_S", "MAX_COMMANDS", "Outcome",
           "SCHEMA", "UNKNOWN_OUTCOME", "digest_of", "ledger_from_env"]
