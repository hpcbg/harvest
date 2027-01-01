"""
FIWARE context synchronisation daemon.

    python -m harvest_integrations.fiware.sync \
        [--harvest http://127.0.0.1:8765] [--broker http://127.0.0.1:1026] \
        [--period 2.0] [--listen-port 8766] [--notify-url http://host:8766/notify] \
        [--once]

Outbound: polls the HARVEST fleet API (``/api/fleet/snapshot``) and batch-
upserts the NGSI-LD mirror entities into the context broker every ``period``
seconds.  Readings carry the time their device was really read, and the run
(farm day) they belong to.

A mirror only samples, so what must not be missed travels separately: the run
and task TRANSITIONS recorded at their source (``/api/runs/live``,
harvest_integrations/runs.py) are delivered in order, each as an entity under
its own stable id, and re-delivered until the broker has taken them.  How far
delivery has got is kept in the broker itself, next to the events, so a broker
that lost its data is given all of them again.  Delivered events are removed
from the broker after ``HARVEST_FIWARE_EVENT_RETENTION_H`` hours (24).

What ROS 2 publishes is not this daemon's business: Orion-LD receives it over
DDS itself and writes it into entities of its own (harvest_integrations/dds/),
which are never written here.  Where the broker has such an entity about the
same device, the mirror's entity names it in the relationship ``rosTelemetry``.

Inbound: external systems PATCH the ``command`` attribute of
``urn:ngsi-ld:FarmCommand:main``.  Commands reach the daemon two ways:

* an NGSI-LD *subscription* notification (registered when ``--notify-url`` is
  given and served by the built-in listener) -- none is lost when several come
  within one cycle;
* a *poll* of the command entity every cycle -- the fallback that also works
  when the broker cannot reach the daemon (NAT, container networking).

A command is carried out once per ``nonce``, whichever way it comes and however
often, so running both together is safe.  The nonce is the name its sender gives
the command, and a command without one is refused: nothing else tells a
repetition from a new wish.  It travels on as HARVEST's ``command_id``
(``fiware:<nonce>``), and it is HARVEST that remembers what became of every name
(harvest_integrations/commands.py) -- so the answer to "was this done?" does not
depend on this daemon's memory, and each of these ends in one effect:

* the daemon is restarted: an old command that comes again gets its old answer;
* HARVEST carried the command out and its answer was lost: the daemon offers it
  again under the same name and is told what happened the first time;
* the broker could not take the acknowledgement (``lastNonce``, ``lastResult``):
  it is written again in the next cycle, by itself, without touching the fleet;
* HARVEST does not answer: the command waits, ahead of newer ones, and is given
  up after ``COMMAND_WAIT_S`` -- an old wish is not carried out late.

Commands are forwarded to ``POST /api/fleet/command`` -- the broker never
touches HARVEST state directly, keeping the semantic device-agent model
authoritative.
"""
from __future__ import annotations

import argparse
import collections
import datetime as _dt
import json
import os
import queue
import re
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from http.server import BaseHTTPRequestHandler, HTTPServer
from typing import Any, Deque, Dict, List, Optional, Set

from ..dds import manifest
from .client import ContextBrokerClient, ContextBrokerError
from .entities import (
    COMMAND_ENTITY_ID,
    EVENT_ENTITY_TYPE,
    EVENT_STREAM_ENTITY_ID,
    RUN_ENTITY_TYPE,
    command_entity,
    engine_entity,
    event_entity,
    event_stream_entity,
    integration_entity,
    motion_entities,
    of_session,
    parse_command_value,
    read_in,
    run_entity,
    running_engines,
    task_board_entity,
    telemetry_entities,
    snapshot_to_entities,
)

SUBSCRIPTION_ID = "urn:ngsi-ld:Subscription:harvest-fleet-command"

#: Events per request, and requests per cycle: a backlog drains at 1000 events
#: a cycle without ever holding up the mirror for long.
EVENT_PAGE, EVENT_PAGES_PER_CYCLE = 200, 5
#: An event the broker REFUSES (not: cannot be reached for) this often is given
#: up, visibly: its number stays missing from the stream.
EVENT_REFUSALS_MAX = 5
EVENT_RETENTION_H = 24.0
#: How often the delivery mark is checked against the broker, expired entities
#: are removed, and the daemon's own status is posted.
MARK_CHECK_S, EXPIRE_EVERY_S, STATUS_EVERY_S = 30.0, 600.0, 5.0
#: How many more cycles the ROS 2 health is written after it was switched off.
ROS_OFF_CYCLES = 10
#: Commands this daemon has seen settled, by nonce, with the answer they got.
#: Only a shortcut: HARVEST's ledger is what decides (commands.py).
REMEMBERED_COMMANDS = 256
#: A nonce: the name a sender gives its command.
NONCE = re.compile(r"[A-Za-z0-9_.:\-]{1,120}")
#: ... and that name on HARVEST's side.
COMMAND_ID_PREFIX = "fiware:"
#: How long a command is offered to a HARVEST that does not answer, and how
#: many may wait.  After that it is given up: a wish from a minute ago is not
#: carried out when HARVEST returns an hour later.
COMMAND_WAIT_S, COMMANDS_WAITING = 60.0, 32
#: The longest answer written back to the broker (it travels in notifications).
MAX_RESULT_BYTES = 8000
NO_NONCE = ("A command needs a nonce: a name of its own (1 to 120 of A-Z a-z 0-9 _ . : -) by "
            "which a repetition is recognised. Nothing was done.")


# --------------------------------------------------------------------------- #
#  HARVEST fleet API client
# --------------------------------------------------------------------------- #
class HarvestApiClient:
    def __init__(self, base_url: str, timeout_s: float = 10.0):
        self.base_url = base_url.rstrip("/")
        self.timeout_s = timeout_s

    def _json(self, method: str, path: str, payload: Any = None) -> Any:
        data = json.dumps(payload).encode() if payload is not None else None
        req = urllib.request.Request(
            f"{self.base_url}{path}", data=data, method=method,
            headers={"Content-Type": "application/json",
                     # Liveness signal for the server's diagnostics view.
                     "X-Harvest-Client": "fiware-sync"})
        with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
            return json.loads(resp.read().decode())

    def snapshot(self) -> Dict[str, Any]:
        return self._json("GET", "/api/fleet/snapshot")

    def submit_commands(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        """HARVEST's answer about a command.  An answer that says for good what
        became of it is returned also when it came as an HTTP error -- not a
        command (400), a name used twice, an outcome nobody knows (``state``).
        "Ask again" and no answer at all are raised."""
        try:
            return self._json("POST", "/api/fleet/command", payload)
        except urllib.error.HTTPError as exc:
            if exc.code in (400, 409, 500):
                try:
                    body = json.loads(exc.read().decode())
                except (ValueError, OSError):
                    body = None
                if isinstance(body, dict) and (exc.code == 400 or body.get("state")):
                    return {**body, "accepted": False, "http_status": exc.code}
            raise

    def command_record(self, command_id: str) -> Optional[Dict[str, Any]]:
        """What HARVEST remembers of a named command; None: nothing."""
        try:
            return self._json("GET", "/api/fleet/command?command_id="
                              + urllib.parse.quote(command_id, safe=""))
        except urllib.error.HTTPError as exc:
            if exc.code == 404:
                return None
            raise

    def integrations_status(self) -> Dict[str, Any]:
        return self._json("GET", "/api/integrations/status")

    def tasks(self):
        """HARVEST's live task document, or None when the service is absent."""
        return self._json("GET", "/api/tasks")

    def telemetry(self):
        """The real-telemetry document (state 'inactive' when no source is set)."""
        return self._json("GET", "/api/telemetry")

    def runs_live(self, after: Optional[str] = None, limit: int = EVENT_PAGE) -> Dict[str, Any]:
        """The current farm day, motion totals and the events after ``after``."""
        query = {"limit": limit, **({"after": after} if after else {})}
        return self._json("GET", "/api/runs/live?" + urllib.parse.urlencode(query))

    def report_status(self, status: Dict[str, Any]) -> None:
        """What this daemon knows about itself, for the Diagnostics view."""
        self._json("POST", "/api/integrations/status",
                   {"client": "fiware-sync", "status": status})


# --------------------------------------------------------------------------- #
#  Subscription notification listener
# --------------------------------------------------------------------------- #
class _NotificationHandler(BaseHTTPRequestHandler):
    inbox: "queue.Queue[Dict[str, Any]]" = queue.Queue()

    def log_message(self, fmt, *args):
        pass

    def do_POST(self):
        length = int(self.headers.get("Content-Length", 0))
        body = self.rfile.read(length)
        # 204, not 200: Orion-LD counts a 200 without a Content-Length as failed
        # and pauses the subscription after three of them.
        self.send_response(204)
        self.end_headers()
        try:
            payload = json.loads(body)
        except json.JSONDecodeError:
            return
        for entity in payload.get("data", []):
            attr = entity.get("command")
            value = attr.get("value") if isinstance(attr, dict) else attr
            parsed = parse_command_value(value)
            if parsed:
                self.inbox.put(parsed)


def start_listener(host: str, port: int) -> HTTPServer:
    server = HTTPServer((host, port), _NotificationHandler)
    threading.Thread(target=server.serve_forever, daemon=True,
                     name="fiware-notify").start()
    return server


# --------------------------------------------------------------------------- #
#  The sync engine
# --------------------------------------------------------------------------- #
class ContextSync:
    def __init__(self, harvest: HarvestApiClient, broker: ContextBrokerClient,
                 period_s: float = 2.0):
        self.harvest = harvest
        self.broker = broker
        self.period_s = period_s
        #: The nonce the broker shows as answered (``lastNonce``).
        self.last_nonce: Optional[str] = None
        #: Commands HARVEST has answered for good in this life of the daemon:
        #: nonce -> the answer.  One arrives twice, as a notification and by
        #: polling, and others may have come in between.
        self._settled: "collections.OrderedDict[str, str]" = collections.OrderedDict()
        #: Commands HARVEST has not answered yet, oldest first.
        self._waiting: Deque[Dict[str, Any]] = collections.deque()
        #: The acknowledgement the broker has not taken yet: (nonce, answer).
        self._unacked: Optional[tuple] = None
        #: The command without a nonce that was last refused, not to say so every cycle.
        self._refused_text: Optional[str] = None
        self.commands = {"executed": 0, "repeated": 0, "refused": 0, "given_up": 0,
                         "ack_failures": 0, "handover_failures": 0}
        self._clock = time.monotonic
        self.cycles = 0
        self.errors = 0
        self.last_error = ""
        self.last_success: Optional[float] = None
        self.entities_refused = 0
        #: Parts of a cycle that were read under another farm day, by their name.
        self.left_out: Dict[str, int] = {}
        # -- event delivery
        self.events_delivered = 0
        self.events_refused = 0
        self.event_retention_s = 3600.0 * float(
            os.environ.get("HARVEST_FIWARE_EVENT_RETENTION_H", "") or EVENT_RETENTION_H)
        self._cursor: Optional[str] = None
        self._cursor_known = False
        self._refusals: Dict[str, int] = {}
        self._mark: Dict[str, Any] = {}
        self._mark_checked = 0.0
        self._outbox: Dict[str, Any] = {}
        self._expired_at = time.monotonic()
        self._status_at = 0.0
        # -- runs (entity ids) and engines already written in their final state,
        #    and those this cycle is about to write
        self._closed_runs: Set[str] = set()
        self._closing: Set[str] = set()
        self._engines: Optional[Set[str]] = None
        self._engines_now: Optional[Set[str]] = None
        #: Cycles in a row that ROS 2 has been reported as not in use, with nothing
        #: new to say about its switch.
        self._ros_off = 0
        self._ros_said: Optional[tuple] = None
        #: When the broker was last asked which entities its DDS module writes.
        self._dds_asked: Optional[float] = None

    # -- setup ----------------------------------------------------------------
    def ensure_command_entity(self) -> None:
        existing = self.broker.get_entity(COMMAND_ENTITY_ID)
        if existing is None:
            self.broker.upsert_entities([command_entity()])
        else:
            # Resume nonce tracking across restarts so old commands don't replay.
            self.last_nonce = str(existing.get("lastNonce") or "") or None

    def register_subscription(self, notify_url: str) -> None:
        self.broker.ensure_subscription({
            "id": SUBSCRIPTION_ID,
            "type": "Subscription",
            "entities": [{"id": COMMAND_ENTITY_ID, "type": "FarmCommand"}],
            "watchedAttributes": ["command"],
            "notification": {
                "endpoint": {"uri": notify_url, "accept": "application/json"},
                "attributes": ["command"],
            },
        })

    # -- one cycle ------------------------------------------------------------
    def sync_once(self) -> int:
        """Push one snapshot; returns the number of entities upserted."""
        from harvest_integrations.codec import snapshot_from_dict
        snap = self.harvest.snapshot()
        live = self._live_document()
        board = self._task_document()
        # A server that knows about runs says so, even when no day is running.
        run = snap["run"] if "run" in snap else False
        # The farm day first: what follows belongs to it.
        entities = self._run_entities(live)
        # The three documents were read one after the other.  A part that names
        # another farm day, or another simulator session, than the snapshot is
        # left out of this cycle and read again for the next (same_farm_day).
        day = run or None
        assigned = board if read_in(day, board) else None
        tractors = snapshot_to_entities(
            snapshot_from_dict(snap), run=run, assignments=(assigned or {}).get("assignments"))
        if board is not None and assigned is None:
            self._left_out("tasks")
            for entity in tractors:             # not known this time is not "none"
                entity.pop("currentTask", None)
        entities.extend(tractors)
        motion = (live or {}).get("motion") or {}
        if motion.get("tractors") and not (read_in(day, live)
                                           and of_session(day, motion.get("session"))):
            motion = self._left_out("motion")
        entities.extend(motion_entities(motion, day))
        integrations = self._integrations()
        entities.extend(self._simulation_entities({"motion": motion}, day, integrations))
        entities.extend(self._ros_entities(integrations, day))
        # The board says itself which day it is of.
        entities.extend(self._task_entities(board))
        telemetry = self._telemetry_document()
        if telemetry is not None:
            if telemetry.get("run"):
                entities.extend(self._final(run_entity(telemetry["run"], self.period_s)))
            entities.extend(self._telemetry_entities(telemetry))
        self._relate(entities)
        refused = self._upsert(entities)
        # Final states count as written only now that the broker has them.
        self._closed_runs |= {i for i in self._closing if i not in refused}
        self._engines = self._engines_now
        if live is not None:
            self._deliver_events(live)
        self.cycles += 1
        self.last_success = time.time()
        return len(entities)

    def _left_out(self, part: str) -> Dict[str, Any]:
        """A part of this cycle that was read under another farm day."""
        self.left_out[part] = self.left_out.get(part, 0) + 1
        return {}

    def _relate(self, entities: List[Dict[str, Any]]) -> None:
        """Point to what ROS 2 says about the same device, where it does.  Now
        and then is enough: an update removes no attribute."""
        if self._dds_asked is not None and time.monotonic() - self._dds_asked <= MARK_CHECK_S:
            return
        written = {t["entityId"] for t in (self.broker.dds_topics() or {}).values()}
        self._dds_asked = time.monotonic()
        for entity in entities:
            twin = manifest.counterpart(entity["id"])
            if twin in written:
                entity["rosTelemetry"] = {"type": "Relationship", "object": twin}

    def _upsert(self, entities: List[Dict[str, Any]]) -> Set[str]:
        """Upsert; the ids the broker refused (reported, never swallowed)."""
        errors = self.broker.upsert_entities(entities) or []
        refused = {str(e.get("entityId")) for e in errors if e.get("entityId")}
        if refused:
            self.entities_refused += len(refused)
            detail = (errors[0].get("error") or {}) if isinstance(errors[0], dict) else {}
            self.last_error = (f"broker refused {len(refused)} of {len(entities)} entities, e.g. "
                               f"{sorted(refused)[0]}: {detail.get('title') or detail}")[:300]
            print(f"[fiware-sync] {self.last_error}", flush=True)
        return refused

    # -- runs, motion and events ------------------------------------------------
    def _live_document(self) -> Optional[Dict[str, Any]]:
        """``/api/runs/live``, or None from a HARVEST that has no run record."""
        try:
            if not self._cursor_known:
                self._load_cursor()
            document = self.harvest.runs_live(after=self._cursor)
        except Exception:                                      # noqa: BLE001
            return None
        return document if isinstance(document, dict) and "outbox" in document else None

    def _load_cursor(self) -> None:
        """Resume where the BROKER says delivery stopped."""
        mark = self.broker.get_entity(EVENT_STREAM_ENTITY_ID) or {}
        self._cursor = str(mark.get("deliveredEventId") or "") or None
        self._cursor_known, self._mark_checked = True, time.monotonic()

    def _run_entities(self, live: Optional[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """The open run every cycle; a closed one until it has been written."""
        self._closing = set()
        return [entity for key in ("last_closed", "run") if (live or {}).get(key)
                for entity in self._final(run_entity(live[key], self.period_s))]

    def _final(self, entity: Dict[str, Any]) -> List[Dict[str, Any]]:
        """A run entity to write: nothing more once its end has been written."""
        if entity["id"] in self._closed_runs:
            return []
        if (entity.get("state") or {}).get("value") == "closed":
            self._closing.add(entity["id"])
        return [entity]

    def _deliver_events(self, live: Dict[str, Any]) -> None:
        """Deliver what is on offer, in order, then write down how far it got.

        The mark follows the events and never precedes them, so a crash in
        between repeats events (harmless: same ids) and loses none.
        """
        if time.monotonic() - self._mark_checked > MARK_CHECK_S:
            before = self._cursor
            self._load_cursor()
            if before and not self._cursor:
                print("[fiware-sync] the broker no longer has the event mark; "
                      "delivering every retained event again", flush=True)
                self._mark = {}
                live = self.harvest.runs_live(after=None)
        outbox = live["outbox"]
        for _ in range(EVENT_PAGES_PER_CYCLE):
            events = outbox.get("events") or []
            if not events:
                break
            refused = self._upsert([event_entity(e) for e in events])
            last = None
            for event in events:
                if event_entity(event)["id"] in refused:
                    tries = self._refusals.get(event["event_id"], 0) + 1
                    self._refusals[event["event_id"]] = tries
                    if tries < EVENT_REFUSALS_MAX:
                        break                                  # again next cycle, in order
                    self.events_refused += 1
                else:
                    self.events_delivered += 1
                self._refusals.pop(event["event_id"], None)
                last = event
            if last is not None:
                self._cursor = last["event_id"]
                self._write_mark(outbox, last)
            if last is not events[-1] or not outbox.get("more"):
                break
            outbox = self.harvest.runs_live(after=self._cursor)["outbox"]
        self._outbox = {k: v for k, v in outbox.items() if k != "events"}
        self._write_mark(outbox, None)

    def _write_mark(self, outbox: Dict[str, Any], delivered: Optional[Dict[str, Any]]) -> None:
        entity = event_stream_entity(outbox, delivered)
        facts = {k: v["value"] for k, v in entity.items() if isinstance(v, dict)}
        if all(self._mark.get(k) == v for k, v in facts.items()):
            return
        self.broker.upsert_entities([entity])
        self._mark.update(facts)

    def expire(self) -> int:
        """Remove delivered events and closed runs the broker has kept long
        enough.  Returns how many went."""
        horizon = time.time() - self.event_retention_s
        old: List[str] = []
        for kind, attr in ((EVENT_ENTITY_TYPE, "occurredAt"), (RUN_ENTITY_TYPE, "endedAt")):
            for row in self.broker.query_entities(kind, attrs=attr, key_values=True):
                stamp = _epoch(row.get(attr))
                if stamp is not None and stamp < horizon:
                    old.append(row["id"])
        for start in range(0, len(old), EVENT_PAGE):
            self.broker.delete_entities(old[start:start + EVENT_PAGE])
        return len(old)

    def housekeeping(self) -> None:
        """What need not happen every cycle, and must not fail one."""
        now = time.monotonic()
        if now - self._expired_at > EXPIRE_EVERY_S:
            self._expired_at = now
            try:
                self.expire()
            except Exception as exc:                           # noqa: BLE001
                print(f"[fiware-sync] expiry failed: {exc}", flush=True)
        if now - self._status_at > STATUS_EVERY_S:
            self._status_at = now
            try:
                self.harvest.report_status(self.status())
            except Exception:                                  # noqa: BLE001
                pass

    def status(self) -> Dict[str, Any]:
        return {
            "period_s": self.period_s, "cycles": self.cycles, "errors": self.errors,
            "last_error": self.last_error or None, "last_success_unix": self.last_success,
            "entities_refused": self.entities_refused, "left_out": dict(self.left_out),
            "commands": {**self.commands, "waiting": len(self._waiting),
                         "unacknowledged": self._unacked[0] if self._unacked else None},
            "events": {"delivered": self.events_delivered, "refused": self.events_refused,
                       "stream_id": self._outbox.get("stream_id"),
                       "last_seq": self._outbox.get("last_seq"),
                       "waiting": bool(self._outbox.get("more")),
                       "durable": self._outbox.get("durable"),
                       "trimmed": self._outbox.get("trimmed"),
                       "retention_h": round(self.event_retention_s / 3600.0, 2)},
        }

    def _telemetry_document(self) -> Optional[Dict[str, Any]]:
        """``/api/telemetry``, or None while no tractor has reported."""
        try:
            document = self.harvest.telemetry()
        except Exception:                                      # noqa: BLE001
            return None
        return document if isinstance(document, dict) and document.get("tractors") else None

    def _telemetry_entities(self, document: Optional[Dict[str, Any]] = None) -> list:
        """Mirror the real ZETRABOT telemetry, when a source is configured.

        Optional like the other two: with no source HARVEST answers state
        'inactive' and nothing is mirrored -- no stale TractorTelemetry
        entity may claim a robot is reporting when nothing is.
        """
        document = document or self._telemetry_document()
        return telemetry_entities(document) if document else []

    def _integrations(self) -> Optional[Dict[str, Any]]:
        try:
            return self.harvest.integrations_status() or {}
        except Exception:                                      # noqa: BLE001
            return None

    def _ros_entities(self, integrations: Optional[Dict[str, Any]],
                      run: Optional[Dict[str, Any]] = None) -> list:
        """The health of the ROS 2 integration, while it is in use.

        Switched off it is written for a few cycles more, so that the broker
        does not go on claiming it runs, and then left alone.
        """
        health = (integrations or {}).get("ros")
        if not isinstance(health, dict):
            return []
        # What it says about the switch, apart from the time: a stop that is
        # confirmed only later, or fails, is news and is written like any other.
        said = (health.get("state"), health.get("desired"), health.get("disabled_unix"))
        if health.get("expected") or said != self._ros_said:
            self._ros_off = 0
        else:
            self._ros_off += 1
        self._ros_said = said
        return [] if self._ros_off > ROS_OFF_CYCLES else [integration_entity("ros2", health, run)]

    def _simulation_entities(self, live: Optional[Dict[str, Any]] = None,
                             run: Optional[Dict[str, Any]] = None,
                             integrations: Optional[Dict[str, Any]] = None) -> list:
        """Mirror the running engine, whichever it is.

        Isaac Sim reports through its ROS bridge, Lightweight and MuJoCo
        directly.  With no engine there is nothing to mirror -- except that an
        engine that WAS mirrored is written once more as disconnected: the
        broker keeps the last state for ever, and must not go on claiming that
        a stopped simulator is running.
        """
        self._engines_now = self._engines
        integrations = self._integrations() if integrations is None else integrations
        if integrations is None:
            return []
        if self._engines is None:
            self._engines = self._engines_now = self._mirrored_engines()
        out, current = running_engines(integrations, (live or {}).get("motion"), run)
        for gone in sorted(self._engines - current):
            if gone != "isaac" or not any(e["id"].endswith(":isaac") for e in out):
                out.append(engine_entity(gone, None, {}, False))
        self._engines_now = current
        return out

    def _mirrored_engines(self) -> Set[str]:
        """Engines an earlier life of this daemon left as connected."""
        try:
            rows = self.broker.query_entities("FarmSimulation", key_values=True)
        except Exception:                                      # noqa: BLE001
            return set()
        return {str(row["id"]).rsplit(":", 1)[-1] for row in rows if row.get("connected")}

    def _task_document(self) -> Optional[Dict[str, Any]]:
        """``/api/tasks``, or None from a HARVEST without the task service."""
        try:
            document = self.harvest.tasks()
        except Exception:                                      # noqa: BLE001
            return None
        return document if isinstance(document, dict) and "counts" in document else None

    def _task_entities(self, document: Optional[Dict[str, Any]]) -> list:
        """Mirror HARVEST's task board, when the task service is running.

        Optional like the simulator layer: without the task service this
        mirrors nothing, rather than leaving a stale board in the broker
        claiming work that no longer exists.
        """
        if document is None:
            return []
        return [task_board_entity(document,
                                  run=document["run"] if "run" in document else False)]

    def poll_inbound(self) -> None:
        self.flush_ack()
        entity = self.broker.get_entity(COMMAND_ENTITY_ID)
        # What the entity held before this one came as notifications: older first.
        self.drain_notifications()
        if entity is not None:
            parsed = parse_command_value(entity.get("command"))
            if parsed:
                self.process_command(parsed, current=True)
        self._hand_over()                   # whatever still waits for HARVEST

    def process_command(self, parsed: Dict[str, Any], current: bool = False) -> bool:
        """Pass one command on to HARVEST; True when THIS call had it carried out.

        ``current``: it is what the command entity holds now (and not an older
        notification), so its sender is looking at ``lastNonce`` for an answer.
        """
        nonce = parsed.get("nonce")
        if not isinstance(nonce, str) or not NONCE.fullmatch(nonce):
            self._refuse_unnamed(parsed)
            return False
        if nonce in self._settled:
            # Answered before.  The broker may still not show it: the PATCH
            # failed, or it was not this command's turn to be shown.
            if current and nonce != self.last_nonce and (self._unacked or ("",))[0] != nonce:
                self._acknowledge(nonce, self._settled[nonce])
            return False
        if nonce == self.last_nonce:
            return False
        for waiting in self._waiting:
            if waiting["nonce"] == nonce:
                waiting["current"] = waiting["current"] or current
                return False
        if len(self._waiting) >= COMMANDS_WAITING:
            self.commands["refused"] += 1
            self._settle({"nonce": nonce, "current": current, "tries": 2}, {
                "accepted": False, "state": "refused", "command_id": COMMAND_ID_PREFIX + nonce,
                "error": f"{COMMANDS_WAITING} commands are waiting for HARVEST to answer. "
                         "This one was not taken and will not be carried out."})
            return False
        self._waiting.append({"nonce": nonce, "commands": parsed.get("commands", []),
                              "since": self._clock(), "current": current, "tries": 0})
        return nonce in self._hand_over()

    def _hand_over(self) -> List[str]:
        """Offer HARVEST what waits, oldest first; the nonces it carried out now.

        It stops at the first command HARVEST does not answer: a newer one must
        not overtake it.  Offering one again is safe, because HARVEST knows it
        by its name."""
        executed: List[str] = []
        while self._waiting:
            entry = self._waiting[0]
            command_id = COMMAND_ID_PREFIX + entry["nonce"]
            if self._clock() - entry["since"] > COMMAND_WAIT_S:
                self._waiting.popleft()
                self.commands["given_up"] += 1
                self._settle(entry, self._given_up(command_id))
                continue
            entry["tries"] += 1
            try:
                result = self.harvest.submit_commands(
                    {"command_id": command_id, "commands": entry["commands"]})
            except Exception as exc:                           # noqa: BLE001
                self.commands["handover_failures"] += 1
                self.last_error = f"command {entry['nonce']}: {exc}"[:300]
                break
            self._waiting.popleft()
            if not isinstance(result, dict):
                result = {"accepted": False, "error": "HARVEST's answer was not a document"}
            fresh = not result.get("duplicate") and "http_status" not in result
            self.commands["executed" if fresh else "repeated"] += 1
            if fresh:
                executed.append(entry["nonce"])
            self._settle(entry, result)
        return executed

    def _given_up(self, command_id: str) -> Dict[str, Any]:
        """The last word on a command HARVEST never answered: what HARVEST
        remembers of it, if it can be asked now."""
        try:
            known = self.harvest.command_record(command_id)
        except Exception:                                      # noqa: BLE001
            return {"accepted": False, "state": "indeterminate", "command_id": command_id,
                    "error": f"HARVEST did not answer for {COMMAND_WAIT_S:.0f} s. The command is "
                             "not offered again. Whether its first delivery was carried out is "
                             f"not known; GET /api/fleet/command?command_id={command_id} on "
                             "HARVEST tells."}
        if known is None:
            return {"accepted": False, "state": "expired", "command_id": command_id,
                    "error": f"HARVEST did not take this command within {COMMAND_WAIT_S:.0f} s. "
                             "It was not carried out and is not offered again."}
        return {**(known.get("result") or {}), "command_id": command_id,
                "state": known.get("state"), "duplicate": True}

    def _settle(self, entry: Dict[str, Any], result: Dict[str, Any]) -> None:
        text = json.dumps(result)
        if len(text.encode()) > MAX_RESULT_BYTES:
            short = {k: v for k, v in result.items() if k != "acks"}
            short["acks_omitted"] = len(result.get("acks") or ())
            text = json.dumps(short)[:MAX_RESULT_BYTES]
        self._settled[entry["nonce"]] = text
        while len(self._settled) > REMEMBERED_COMMANDS:
            self._settled.popitem(last=False)
        # A repetition that is neither what the entity holds now nor this
        # daemon's own second try is an old notification: its sender has its
        # answer, and the one shown belongs to somebody else.
        if not result.get("duplicate") or entry["current"] or entry["tries"] > 1:
            self._acknowledge(entry["nonce"], text)

    def _refuse_unnamed(self, parsed: Dict[str, Any]) -> None:
        text = json.dumps(parsed, sort_keys=True, default=str)[:2000]
        if text == self._refused_text:
            return
        self._refused_text = text
        self.commands["refused"] += 1
        self._acknowledge("", json.dumps({"accepted": False, "state": "refused",
                                          "error": NO_NONCE}))

    def _acknowledge(self, nonce: str, text: str) -> None:
        """Tell the broker; if it does not listen now, in a later cycle."""
        self._unacked = (nonce, text)
        self.flush_ack()

    def flush_ack(self) -> bool:
        """Write the acknowledgement that is due.  Never touches the fleet."""
        if self._unacked is None:
            return True
        nonce, text = self._unacked
        try:
            self.broker.patch_attrs(COMMAND_ENTITY_ID, {
                "lastNonce": {"type": "Property", "value": nonce},
                "lastResult": {"type": "Property", "value": text},
            })
        except Exception as exc:                               # noqa: BLE001
            self.commands["ack_failures"] += 1
            self.last_error = f"acknowledging command {nonce or '(no nonce)'}: {exc}"[:300]
            return False
        if self._unacked == (nonce, text):
            self._unacked = None
        if nonce:
            self.last_nonce = nonce
        return True

    def drain_notifications(self) -> None:
        while True:
            try:
                parsed = _NotificationHandler.inbox.get_nowait()
            except queue.Empty:
                return
            self.process_command(parsed)


def _epoch(stamp: Any) -> Optional[float]:
    try:
        return _dt.datetime.fromisoformat(str(stamp).replace("Z", "+00:00")).timestamp()
    except ValueError:
        return None


# --------------------------------------------------------------------------- #
#  Entry point
# --------------------------------------------------------------------------- #
def main() -> None:
    parser = argparse.ArgumentParser(description="HARVEST FIWARE context sync")
    parser.add_argument("--harvest",
                        default=os.environ.get("HARVEST_URL", "http://127.0.0.1:8765"))
    parser.add_argument("--broker",
                        default=os.environ.get("ORION_URL", "http://127.0.0.1:1026"))
    parser.add_argument("--period", type=float,
                        default=float(os.environ.get("HARVEST_FIWARE_PERIOD", "2.0")))
    parser.add_argument("--listen-host", default="0.0.0.0")
    parser.add_argument("--listen-port", type=int,
                        default=int(os.environ.get("HARVEST_FIWARE_LISTEN_PORT", "8766")))
    parser.add_argument("--notify-url",
                        default=os.environ.get("HARVEST_FIWARE_NOTIFY_URL", ""),
                        help="URL the broker uses to reach this daemon; empty "
                             "disables the subscription (poll-only inbound)")
    parser.add_argument("--once", action="store_true",
                        help="push a single snapshot and exit (used by validation)")
    args = parser.parse_args()

    harvest = HarvestApiClient(args.harvest)
    broker = ContextBrokerClient(args.broker)
    sync = ContextSync(harvest, broker, period_s=args.period)

    # Bounded wait for the broker (WISEPACK-style checked health gate).
    deadline = time.time() + float(os.environ.get("HARVEST_FIWARE_READY_TIMEOUT", "90"))
    while not broker.is_alive():
        if time.time() > deadline:
            raise SystemExit(f"context broker at {args.broker} not reachable")
        print(f"[fiware-sync] waiting for broker at {args.broker} ...", flush=True)
        time.sleep(2.0)

    sync.ensure_command_entity()
    if args.once:
        n = sync.sync_once()
        print(f"[fiware-sync] pushed {n} entities to {args.broker}", flush=True)
        return

    if args.notify_url:
        start_listener(args.listen_host, args.listen_port)
        try:
            sync.register_subscription(args.notify_url)
            print(f"[fiware-sync] subscription -> {args.notify_url}", flush=True)
        except ContextBrokerError as exc:
            print(f"[fiware-sync] subscription failed ({exc}); poll-only", flush=True)

    print(f"[fiware-sync] {args.harvest} -> {args.broker} every {args.period}s", flush=True)
    while True:
        started = time.time()
        try:
            sync.drain_notifications()
            sync.sync_once()
            sync.poll_inbound()
        except Exception as exc:
            sync.errors += 1
            sync.last_error = str(exc)[:300]
            print(f"[fiware-sync] cycle failed: {exc}", flush=True)
        sync.housekeeping()
        time.sleep(max(0.2, sync.period_s - (time.time() - started)))


if __name__ == "__main__":
    main()
