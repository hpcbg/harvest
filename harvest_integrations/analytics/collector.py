"""The history collector: what Orion-LD publishes, kept.

    python -m harvest_integrations.analytics.collector \
        --broker http://orion:1026 --db /var/lib/harvest-history/history.sqlite3 \
        --notify-url http://history:8767/notify

HOW DATA ARRIVES.  Over NGSI-LD subscriptions.  One covers every entity type
HARVEST writes itself (``catalog.py``).  Two more cover what the broker's DDS
module writes (``dds/manifest.py``): the documents, and the plain values.  Those
two name the ATTRIBUTE they want.  Without that every message would send the
whole entity along, and Orion-LD 1.13.0-PRE-1835 dies when such a notification
grows beyond 61 817 bytes.  Each notification carries a key only this
installation knows; the receiver accepts nothing without it, stores nothing that
is not in one of the two lists, and has no way to act on anything.

Next to it the broker's state is READ BACK every half minute: that seeds a new
history, fills in what a lost notification left out, and notices when
notifications have stopped.  Orion-LD pauses a subscription after three failed
deliveries and never resumes it, so the collector does.  While notifications
stay silent it polls at the writers' own pace, and says that it is polling: the
broker keeps the LAST value only, so what came and went between two polls is
lost, and is counted from the numbers of the messages.

WHAT DEPENDS ON IT.  Nothing.  The farm, its scheduler and its simulators do
not know it exists; when the broker, the disk or this process is gone, the
history has a gap with a reason, and everything else goes on.

Threads: the HTTP receiver only validates and queues; the broker thread only
talks to the broker and queues; one worker owns the database.
"""
from __future__ import annotations

import argparse
import hmac
import json
import os
import secrets
import signal
import sqlite3
import threading
import time
import urllib.parse
from collections import Counter, deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional, Tuple

from harvest_integrations.fiware.client import ContextBrokerClient, ContextBrokerError

from ..dds import manifest
from . import catalog, kpis, settings as settings_module, summary
from .ingest import Ingestor, Result
from .store import HistoryStore, load_samples

SUBSCRIPTION_ID = "urn:ngsi-ld:Subscription:harvest-history"
DDS_SUBSCRIPTION_ID = SUBSCRIPTION_ID + "-dds"
DDS_VALUES_SUBSCRIPTION_ID = SUBSCRIPTION_ID + "-dds-values"
#: subscription -> (entity types, the only attributes it watches and sends)
SUBSCRIPTIONS: Dict[str, Tuple[Tuple[str, ...], Tuple[str, ...]]] = {
    SUBSCRIPTION_ID: (catalog.ENTITY_TYPES, ()),
    DDS_SUBSCRIPTION_ID: (manifest.HISTORY_TYPES, manifest.DOCUMENTS),
    DDS_VALUES_SUBSCRIPTION_ID: (manifest.HISTORY_TYPES, manifest.PLAIN),
}
#: How often a DDS document changes, and is polled for while nobody notifies.
DDS_PERIOD_S = 1.0
KEY_HEADER = "X-Harvest-History-Key"

MAX_BODY_BYTES = 4 * 1024 * 1024
MAX_ENTITIES = 5000
#: Notifications waiting for the database.  At one every two seconds this is
#: more than ten minutes of a stalled disk.
QUEUE_LIMIT = 400
#: Late samples are still expected for this long after a run has closed.
FINALIZE_GRACE_S = 10.0
HEARTBEAT_S, RETENTION_EVERY_S, SUBSCRIPTION_CHECK_S = 2.0, 900.0, 10.0
#: An open run nobody has mentioned for this long gives way to a newer one.
SUPERSEDE_AFTER_S = 15.0
WRITE_RETRIES = 3


# --------------------------------------------------------------------------- #
#  Receiver
# --------------------------------------------------------------------------- #
class Inbox:
    """A bounded queue between the network and the database."""

    def __init__(self, limit: int = QUEUE_LIMIT):
        self._items: Deque[Tuple[str, int, List[Any]]] = deque()
        self._ready = threading.Condition()
        self.limit, self.dropped = limit, 0

    def put(self, source: str, received_ms: int, entities: List[Any]) -> None:
        with self._ready:
            if len(self._items) >= self.limit:
                self._items.popleft()       # the newest state matters most
                self.dropped += 1
            self._items.append((source, received_ms, entities))
            self._ready.notify()

    def take(self, timeout: float, most: int = 20) -> List[Tuple[str, int, List[Any]]]:
        with self._ready:
            if not self._items:
                self._ready.wait(timeout)
            return [self._items.popleft() for _ in range(min(most, len(self._items)))]

    def __len__(self) -> int:
        with self._ready:
            return len(self._items)


class Receiver:
    """The HTTP endpoint the broker notifies.  Validates, queues, answers."""

    def __init__(self, inbox: Inbox, key: str, *, tenant: str = "", health=lambda: {}):
        self.inbox, self.key, self.tenant, self.health = inbox, key, tenant, health
        self.accepted = 0
        self.refused: Counter = Counter()
        self.last_ms: Optional[int] = None
        self.last_by: Dict[str, int] = {}       # subscription -> when it last notified
        self._lock = threading.Lock()
        self._server: Optional[ThreadingHTTPServer] = None

    def check(self, path: str, headers: Any, body: bytes) -> Tuple[int, str, List[Any]]:
        """``(http status, reason or subscription, entities)`` for one POST."""
        url = urllib.parse.urlsplit(path)
        if url.path != "/notify":
            return 404, "path", []
        if not hmac.compare_digest(str(headers.get(KEY_HEADER) or ""), self.key):
            return 403, "key", []
        tenant = str(headers.get("NGSILD-Tenant") or headers.get("Fiware-Service") or "")
        if tenant != self.tenant:
            return 403, "tenant", []
        try:
            document = json.loads(body)
        except (ValueError, RecursionError):
            return 400, "json", []
        if not isinstance(document, dict) or document.get("type") != "Notification":
            return 400, "not_a_notification", []
        subscription = document.get("subscriptionId")
        if not isinstance(subscription, str) or subscription not in SUBSCRIPTIONS:
            return 403, "subscription", []
        entities = document.get("data")
        if not isinstance(entities, list) or len(entities) > MAX_ENTITIES:
            return 400, "data", []
        return 200, subscription, entities

    def start(self, host: str, port: int) -> int:
        receiver = self

        class Handler(BaseHTTPRequestHandler):
            timeout = 15

            def log_message(self, *_args: Any) -> None:
                pass

            def _answer(self, status: int, document: Optional[Dict[str, Any]] = None) -> None:
                body = json.dumps(document or {}).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Connection", "close")
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self) -> None:                          # noqa: N802
                if urllib.parse.urlsplit(self.path).path == "/health":
                    self._answer(200, receiver.health())
                else:
                    self._answer(404)

            def do_POST(self) -> None:                         # noqa: N802
                self.close_connection = True
                try:
                    length = int(self.headers.get("Content-Length", ""))
                except ValueError:
                    length = -1
                if length < 0 or length > MAX_BODY_BYTES:
                    receiver.count("size")
                    self._answer(413 if length > 0 else 411)
                    return
                body = self.rfile.read(length)
                status, reason, entities = receiver.check(self.path, self.headers, body)
                if status == 200:
                    receiver.accept(entities, reason)
                else:
                    receiver.count(reason)
                self._answer(status)

        class Server(ThreadingHTTPServer):
            daemon_threads = True

        self._server = Server((host, port), Handler)
        threading.Thread(target=self._server.serve_forever, args=(0.1,), name="history-receiver",
                         daemon=True).start()
        return self._server.server_address[1]

    def accept(self, entities: List[Any], subscription: str = SUBSCRIPTION_ID) -> None:
        now = int(time.time() * 1000)
        with self._lock:
            self.accepted += 1
            self.last_ms = self.last_by[subscription] = now
        self.inbox.put("notification", now, entities)

    def count(self, reason: str) -> None:
        with self._lock:
            self.refused[reason] += 1

    def stop(self) -> None:
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()


# --------------------------------------------------------------------------- #
#  Broker side
# --------------------------------------------------------------------------- #
class Channel:
    """One writer's data on their way here: by notification, or by polling.

    ONE SUBSCRIPTION EACH.  A channel is "notified" while its subscription
    delivers.  Two subscriptions in one channel hide each other: the plain DDS
    values went on being notified, the documents beside them did not, and the
    documents were read back twice a minute as if nothing were wrong.
    """

    def __init__(self, name: str, subscriptions: Tuple[str, ...], period_s: float,
                 attributes: Tuple[str, ...] = ()):
        self.name, self.subscriptions, self.period_s = name, subscriptions, period_s
        #: Of the DDS entities, the attributes that come this way.
        self.attributes = attributes
        self.polling = False
        self.polling_since_ms: Optional[int] = None     # since when, without a break
        self.polled = self.advanced = float("-inf")
        self.newest: Any = None                 # the newest thing any poll has shown

    def saw(self, newest: Any) -> None:
        if newest and newest != self.newest:
            self.newest, self.advanced = newest, time.monotonic()

    def read_back(self, polling: bool) -> None:
        if polling and not self.polling:
            self.polling_since_ms = int(time.time() * 1000)
        elif not polling:
            self.polling_since_ms = None
        self.polling = polling

    def mode(self, subscription: str) -> str:
        return "polling" if self.polling else "notifications" if subscription == "active" \
            else "none"


class BrokerWatch:
    """Keeps the subscriptions alive and reads the broker back."""

    def __init__(self, broker: ContextBrokerClient, inbox: Inbox, receiver: Receiver, *,
                 notify_url: str, key: str, reconcile_s: float = 30.0):
        self.broker, self.inbox, self.receiver = broker, inbox, receiver
        self.notify_url, self.key, self.reconcile_s = notify_url, key, reconcile_s
        self.reachable: Optional[bool] = None
        self.since_ms: Optional[int] = None
        self.subscription = "unknown"           # active | disabled | unknown
        self.created = self.resumed = self.polls = 0
        self.last_poll_ms: Optional[int] = None
        self.last_error = ""
        self.mirror = Channel("mirror", (SUBSCRIPTION_ID,), 2.0)
        # The two forms of what comes over DDS (dds/manifest.py), each with its
        # subscription and each judged on its own.
        self.dds = Channel("dds", (DDS_SUBSCRIPTION_ID,), DDS_PERIOD_S, manifest.DOCUMENTS)
        self.dds_values = Channel("dds-values", (DDS_VALUES_SUBSCRIPTION_ID,), DDS_PERIOD_S,
                                  manifest.PLAIN)
        self.resumed_by: Counter = Counter()    # subscription -> how often it had to be resumed
        #: How often a subscription of ours was found delivering to ANOTHER
        #: address and taken back, to which address, and when last.  The ids are
        #: fixed (one history for one broker); two collectors on one broker
        #: take them from each other at every check.
        self.taken = 0
        self.other_endpoint: Optional[str] = None
        self.taken_ms: Optional[int] = None
        #: stream id -> highest event number below which none is missing, as the
        #: worker last counted them.  Only what lies above it is read back.
        self.watermarks: Dict[str, int] = {}
        self._seeded = False
        self._checked = float("-inf")
        self._stop = threading.Event()

    @property
    def polling(self) -> bool:
        return self.mirror.polling

    # -- subscriptions --------------------------------------------------------------
    def definition(self, sub_id: str = SUBSCRIPTION_ID) -> Dict[str, Any]:
        kinds, attributes = SUBSCRIPTIONS[sub_id]
        out = {
            "id": sub_id, "type": "Subscription",
            "description": "HARVEST history collector (read-only)",
            "entities": [{"type": kind} for kind in kinds],
            "notification": {"endpoint": {
                "uri": self.notify_url, "accept": "application/json",
                "receiverInfo": [{"key": KEY_HEADER, "value": self.key}]}},
        }
        if attributes:
            out["watchedAttributes"] = list(attributes)
            out["notification"]["attributes"] = list(attributes)
        return out

    def _matches(self, sub_id: str, current: Dict[str, Any]) -> bool:
        notification = current.get("notification") or {}
        endpoint = notification.get("endpoint") or {}
        kinds, attributes = SUBSCRIPTIONS[sub_id]
        have = {e.get("type") for e in current.get("entities") or [] if isinstance(e, dict)}
        info = {i.get("key"): i.get("value") for i in endpoint.get("receiverInfo") or []
                if isinstance(i, dict)}
        return (endpoint.get("uri") == self.notify_url and have == set(kinds)
                and set(notification.get("attributes") or ()) == set(attributes)
                and set(current.get("watchedAttributes") or ()) == set(attributes)
                and info.get(KEY_HEADER) == self.key)

    def ensure_subscription(self) -> str:
        """Exactly one of each, ours, delivering here."""
        if not self.notify_url:
            self.subscription = "disabled"
            return self.subscription
        for sub_id in SUBSCRIPTIONS:
            current = self.broker.get_subscription(sub_id)
            if current is not None and not self._matches(sub_id, current):
                self._notice_other(current)
                self.broker.delete_subscription(sub_id)
                current = None
            if current is None:
                self.created += self.broker.create_subscription(self.definition(sub_id))
            elif current.get("isActive") is False or current.get("status") in ("paused", "expired"):
                self.broker.resume_subscription(sub_id)
                self.resumed += 1
                self.resumed_by[sub_id] += 1
        self.subscription = "active"
        return self.subscription

    def _notice_other(self, current: Dict[str, Any]) -> None:
        """A subscription under our id that delivers somewhere else belongs to
        another collector (or to this one before it was moved): remembered, so
        that two histories on one broker are named and not only suffered."""
        uri = ((current.get("notification") or {}).get("endpoint") or {}).get("uri")
        if isinstance(uri, str) and uri and uri != self.notify_url:
            self.taken += 1
            self.other_endpoint = uri.partition("?")[0][:200]
            self.taken_ms = int(time.time() * 1000)

    # -- reading back -----------------------------------------------------------------
    def _events(self, streams: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Events worth reading back: all of them once, later only the numbers
        above the last one known to be complete."""
        if not self._seeded:
            return self.broker.query_entities(catalog.EVENT_TYPE)
        out: List[Dict[str, Any]] = []
        for stream in streams:
            delivered = {name: (stream.get(name) or {}).get("value")
                         for name in ("deliveredStreamId", "deliveredSeq")}
            stream_id, last = delivered["deliveredStreamId"], delivered["deliveredSeq"]
            if not isinstance(stream_id, str) or not stream_id.isalnum() \
                    or not isinstance(last, (int, float)):
                continue
            seen = self.watermarks.get(stream_id, 0)
            if last > seen:
                out.extend(self.broker.query_entities(
                    catalog.EVENT_TYPE, q=f'streamId=="{stream_id}";seq>{int(seen)}'))
        return out

    def _read_mirror(self) -> List[Dict[str, Any]]:
        entities: List[Dict[str, Any]] = []
        for kind in catalog.ENTITY_TYPES:
            if kind != catalog.EVENT_TYPE:
                entities.extend(self.broker.query_entities(kind))
        entities.extend(self._events([e for e in entities
                                      if e.get("type") == catalog.STREAM_TYPE]))
        self._seeded = True
        self.mirror.saw(max((_newest_observation(e) for e in entities), default=0))
        return entities

    def _read_dds(self) -> List[Dict[str, Any]]:
        """One question for both forms: an entity holds them side by side."""
        entities = self.broker.query_entities(",".join(manifest.HISTORY_TYPES))
        for channel in (self.dds, self.dds_values):
            # Which message each attribute holds; its publisher's stamp tells.
            channel.saw(json.dumps(sorted(
                [str(e.get("id")), name, found.get("participantId"), found.get("publishedAt")]
                for e in entities for name, found in e.items()
                if name in channel.attributes and isinstance(found, dict)
                and found.get("participantId")), sort_keys=True, default=str))
        return entities

    def poll(self, *channels: Channel) -> int:
        """Queue the broker's current state; returns how many entities."""
        channels = channels or (self.mirror, self.dds, self.dds_values)
        entities: List[Dict[str, Any]] = []
        if self.mirror in channels:
            entities.extend(self._read_mirror())
        if self.dds in channels or self.dds_values in channels:
            entities.extend(self._read_dds())
        self.polls += 1
        self.last_poll_ms = int(time.time() * 1000)
        if entities:
            self.inbox.put("poll", self.last_poll_ms, entities)
        return len(entities)

    def _notified_recently(self, channel: Channel) -> bool:
        last = max((self.receiver.last_by.get(s, 0) for s in channel.subscriptions), default=0)
        return time.time() - last / 1000.0 < max(10.0, 4.0 * channel.period_s)

    def _due(self, channel: Channel, now: float) -> bool:
        # Silent notifications while the broker's data moves on: read it at the
        # writer's pace.  If nothing moves, nobody is writing, and an ordinary
        # slow check is enough.
        notified, moving = self._notified_recently(channel), now - channel.advanced < 20.0
        channel.read_back(not notified and moving)
        interval = channel.period_s if channel.polling else self.reconcile_s
        if not notified and not moving:
            interval = min(interval, 10.0)
        return now - channel.polled >= interval

    def step(self) -> None:
        """One turn of the broker thread; never raises."""
        now = time.monotonic()
        try:
            if now - self._checked >= SUBSCRIPTION_CHECK_S or self.reachable is not True:
                self._checked = now
                if not self.broker.is_alive():
                    raise ContextBrokerError("the context broker does not answer")
                self._reached(True)
                self.ensure_subscription()
            due = [c for c in (self.mirror, self.dds, self.dds_values) if self._due(c, now)]
            for channel in due:
                channel.polled = now
            if due:
                self.poll(*due)
        except (ContextBrokerError, OSError, ValueError) as exc:
            self.last_error = str(exc)[:300]
            if self.broker_down():
                self._reached(False)

    def broker_down(self) -> bool:
        return not self.broker.is_alive()

    def _reached(self, reachable: bool) -> None:
        if reachable != self.reachable:
            self.reachable, self.since_ms = reachable, int(time.time() * 1000)
            if not reachable:
                self.subscription = "unknown"
        if reachable:
            self.last_error = ""

    def run(self) -> None:
        while not self._stop.is_set():
            self.step()
            self._stop.wait(1.0)

    def stop(self) -> None:
        self._stop.set()


def _newest_observation(entity: Dict[str, Any]) -> int:
    from .ingest import parse_time                             # noqa: PLC0415
    clock = entity.get("farmMin") or entity.get("runId") or {}
    return parse_time(clock.get("observedAt")) or 0 if isinstance(clock, dict) else 0


# --------------------------------------------------------------------------- #
#  The collector
# --------------------------------------------------------------------------- #
class Collector:
    """Owns the database; everything else hands it work through the inbox."""

    def __init__(self, store: HistoryStore, config: settings_module.Settings, *,
                 inbox: Optional[Inbox] = None, now=time.time):
        self.store, self.config, self._now = store, config, now
        self.inbox = inbox if inbox is not None else Inbox()
        self.ingestor = Ingestor(store)
        self.receiver: Optional[Receiver] = None
        self.watch: Optional[BrokerWatch] = None
        self.engine: Any = None                 # the rule engine (rules.py), when enabled
        self.started_ms = int(now() * 1000)
        self.totals: Counter = Counter()
        self.rejected: Counter = Counter()
        self.lags: Deque[int] = deque(maxlen=120)
        self.last_write_ms: Optional[int] = None
        self.write_errors = 0
        self.last_error = ""
        self.events_lost = 0                    # of the newest event stream
        self._told: set = set()                 # rules whose failure is in the log
        self._gaps: Dict[str, int] = {}         # open device gaps: asset -> gap id
        self._broker_gap: Optional[int] = None
        self._heartbeat = self._finalized = self._ruled = self._settled = float("-inf")
        self._expired = time.monotonic()
        self._stop = threading.Event()
        self._recover()

    def _recover(self) -> None:
        """What happened while nobody was collecting."""
        last = self.store.meta("collector_heartbeat_ms")
        now = int(self._now() * 1000)
        with self.store.transaction():
            for (gap_id,) in self.store.db.execute(
                    "SELECT gap_id FROM gaps WHERE end_ms IS NULL AND scope IN ('device', 'broker')"
            ).fetchall():
                self.store.close_gap(gap_id, last or now)
            if last and now - last > kpis.GAP_FLOOR_MS:
                self.store.add_gap("collector", "collector_stopped", last, now,
                                   detail="The history collector was not running.")
            self.store.set_meta("collector_started_ms", now)
            # Figures of another version of summary.py are worked out again, for
            # as long as the samples they came from are kept.
            self.store.db.execute(
                "UPDATE runs SET finalized = 0 WHERE raw_expired_ms IS NULL AND run_pk IN "
                "(SELECT run_pk FROM summaries WHERE version != ?)", (summary.SUMMARY_VERSION,))
            outdated = {run_pk for run_pk, body in self.store.db.execute(
                "SELECT run_pk, body FROM segments")
                if json.loads(body).get("version") != summary.SUMMARY_VERSION}
            for run_pk in outdated:                 # all of a run's: no hole may be left
                self.store.db.execute("DELETE FROM segments WHERE run_pk = ?", (run_pk,))

    # -- one batch --------------------------------------------------------------------
    def process(self, batch: List[Tuple[str, int, List[Any]]]) -> Result:
        """Store a batch in one transaction, with a few retries: a lock or a
        full disk may pass.  What still cannot be stored is dropped, counted
        and shows as a gap."""
        for attempt in range(WRITE_RETRIES):
            combined = Result()
            try:
                with self.store.transaction():
                    for source, received_ms, entities in batch:
                        self._combine(combined, self.ingestor.due(received_ms)
                                      if source == "clock" else self.ingestor.apply(
                                          entities, received_ms, reconciled=source == "poll"))
                    self.ingestor.flush()
                    self._devices(combined)
                    if combined.runs:
                        self._supersede(combined)
            except (sqlite3.Error, OSError) as exc:
                self.ingestor.forget()
                self._reload_gaps()
                self.write_errors += 1
                self.last_error = f"{type(exc).__name__}: {exc}"[:300]
                if self._stop.wait(0.2 * 4 ** attempt):
                    break
                continue
            if combined.entities or combined.stored:
                self.last_write_ms = int(self._now() * 1000)
            self._count(combined, batch)
            return combined
        self.totals["batches_lost"] += len(batch)
        return Result()

    _COUNTED = ("entities", "stored", "duplicates", "late", "outside_run", "superseded", "withheld",
                "events", "completed")

    @classmethod
    def _combine(cls, total: Result, part: Result) -> None:
        for name in cls._COUNTED:
            setattr(total, name, getattr(total, name) + getattr(part, name))
        total.rejected.update(part.rejected)
        total.observations.extend(part.observations)
        total.new_events.extend(part.new_events)
        total.reachable.extend(part.reachable)
        total.runs |= part.runs

    def _count(self, result: Result, batch: List[Tuple[str, int, List[Any]]]) -> None:
        for name in self._COUNTED:
            self.totals[name] += getattr(result, name)
        self.rejected.update(result.rejected)
        received = max((r for source, r, _ in batch if source == "notification"), default=None)
        if received is not None and result.observations:
            newest = max(o.ms for o in result.observations)
            self.lags.append(max(0, received - newest))

    def _reload_gaps(self) -> None:
        """After a rollback, only what the database holds is true."""
        try:
            self._gaps = {row["asset_id"]: row["gap_id"] for row in self.store.db.execute(
                "SELECT gap_id, asset_id FROM gaps WHERE end_ms IS NULL AND scope = 'device'")}
        except sqlite3.Error:
            self._gaps = {}

    def _devices(self, result: Result) -> None:
        """A device that stopped answering is a gap of its own, with a start."""
        for asset, at_ms, reachable in result.reachable:
            known = self._gaps.get(asset)
            if not reachable and known is None:
                row = self.store.open_gap("device", "device_unreachable", asset_id=asset)
                self._gaps[asset] = row["gap_id"] if row else self.store.add_gap(
                    "device", "device_unreachable", at_ms, asset_id=asset,
                    detail="The device did not answer; its last values were repeated.")
            elif reachable and known is not None:
                self.store.close_gap(self._gaps.pop(asset), at_ms)

    def _supersede(self, result: Result) -> None:
        """A run that never got its closing event (the producer was killed) is
        presumed over once a newer run of the same farm is under way."""
        horizon = int(self._now() * 1000) - int(SUPERSEDE_AFTER_S * 1000)
        for run_id in result.runs:
            newer = self.store.run(run_id)
            if not newer or newer["state"] == "closed" or not newer["started_ms"]:
                continue
            for row in self.store.db.execute(
                    "SELECT run_pk, last_ms, last_seen_ms FROM runs WHERE state != 'closed' "
                    "AND run_id != ? AND farm_id IS ? AND time_base = ? AND source_kind = ? "
                    "AND last_seen_ms < ? AND COALESCE(started_ms, 0) < ?",
                    (run_id, newer["farm_id"], newer["time_base"], newer["source_kind"], horizon,
                     newer["started_ms"])).fetchall():
                self.store.update_run(row["run_pk"], state="closed", outcome="partial",
                                      closed_reason="superseded",
                                      ended_ms=row["last_ms"] or row["last_seen_ms"])
                self.ingestor.forget()

    # -- closing runs -------------------------------------------------------------------
    def finalize_due(self) -> int:
        """Summarise runs that closed a while ago (or got late data since)."""
        horizon = int((self._now() - FINALIZE_GRACE_S) * 1000)
        due = self.store.db.execute(
            "SELECT run_pk FROM runs WHERE state = 'closed' AND finalized = 0 "
            "AND raw_expired_ms IS NULL AND last_seen_ms < ? LIMIT 5", (horizon,)).fetchall()
        return sum(1 for (run_pk,) in due if self.finalize(run_pk))

    def finalize(self, run_pk: int) -> bool:
        """Store a run's summary and its rollups.  True when both are current."""
        row = self.store.db.execute("SELECT * FROM runs WHERE run_pk = ?", (run_pk,)).fetchone()
        if row is None:
            return False
        run = dict(row)
        if run["finalized"]:
            return True
        try:
            body = summary.summarise(self.store.db, run)
            data = summary.RunData(self.store.db, run)
            width = kpis.ROLLUP_MINUTES[run["time_base"]]
            with self.store.transaction():
                self.store.db.execute(
                    "INSERT INTO summaries (run_pk, version, computed_ms, body) VALUES (?, ?, ?, ?) "
                    "ON CONFLICT (run_pk) DO UPDATE SET version = excluded.version, "
                    "computed_ms = excluded.computed_ms, body = excluded.body",
                    (run_pk, summary.SUMMARY_VERSION, int(self._now() * 1000),
                     json.dumps(body, separators=(",", ":"))))
                for (metric, asset), series_id in data.series.items():
                    known = catalog.BY_NAME.get(metric)
                    if known is None or known.kind not in ("gauge", "counter"):
                        continue
                    samples = load_samples(self.store.db, series_id)
                    # Which way each came, in the same order: once the samples
                    # are gone, the summaries are all that can still say so.
                    over_dds = [bool(r[0]) for r in self.store.db.execute(
                        "SELECT source != 0 FROM samples WHERE series_id = ? "
                        "ORDER BY ms, source, seq", (series_id,))]
                    self.store.db.execute("DELETE FROM rollups WHERE series_id = ?", (series_id,))
                    self.store.db.executemany(
                        "INSERT INTO rollups (series_id, bucket, n, vmin, vmax, vfirst, vlast, "
                        "ms_min, ms_max, ms_first, ms_last, farm_min, farm_max, farm_first, "
                        "farm_last, covered_min, integral, n_dds) VALUES (:series_id, :bucket, "
                        ":n, :vmin, :vmax, :vfirst, :vlast, :ms_min, :ms_max, :ms_first, "
                        ":ms_last, :farm_min, :farm_max, :farm_first, :farm_last, :covered_min, "
                        ":integral, :n_dds)",
                        [{**bucket, "series_id": series_id} for bucket in kpis.rollup(
                            samples, data.timeline(samples), width,
                            over_dds if len(over_dds) == len(samples) else None)])
                self.store.update_run(run_pk, finalized=1)
            self.ingestor.forget()
            return True
        except (sqlite3.Error, OSError) as exc:
            self.write_errors += 1
            self.last_error = f"{type(exc).__name__}: {exc}"[:300]
            return False

    def add_up(self) -> int:
        """Measure the finished stretches of runs that are still open, so that
        looking at a long run never means reading all of it."""
        done = 0
        for row in self.store.db.execute(
                "SELECT * FROM runs WHERE state != 'closed' AND last_ms IS NOT NULL").fetchall():
            run = dict(row)
            last = self.store.db.execute("SELECT MAX(to_ms) FROM segments WHERE run_pk = ?",
                                         (run["run_pk"],)).fetchone()[0]
            start = last if last is not None else summary.run_bounds(run)[0]
            if start is None or run["last_ms"] < start + summary.SEGMENT_MS + 60_000:
                continue
            end = start + summary.SEGMENT_MS
            body = summary.measure(summary.RunData(
                self.store.db, run, start_ms=last, end_ms=end))
            with self.store.transaction():
                self.store.db.execute(
                    "INSERT OR REPLACE INTO segments (run_pk, from_ms, to_ms, body) "
                    "VALUES (?, ?, ?, ?)",
                    (run["run_pk"], start, end, json.dumps(body, separators=(",", ":"))))
            done += 1
        return done

    # -- status ---------------------------------------------------------------------------
    def status(self) -> Dict[str, Any]:
        watch, receiver = self.watch, self.receiver
        lags = sorted(self.lags)
        out: Dict[str, Any] = {
            "updated_ms": int(self._now() * 1000), "started_ms": self.started_ms,
            "queue_depth": len(self.inbox), "queue_limit": self.inbox.limit,
            "queue_dropped": self.inbox.dropped, "batches_lost": self.totals["batches_lost"],
            "samples": {k: self.totals[k] for k in ("stored", "duplicates", "late", "outside_run",
                                                    "superseded")},
            "events": self.totals["events"], "events_completed": self.totals["completed"],
            "rejected": dict(self.rejected),
            "lag_ms": {"median": lags[len(lags) // 2], "max": lags[-1]} if lags else None,
            "last_write_ms": self.last_write_ms, "write_errors": self.write_errors,
            "last_error": self.last_error or None, "size_bytes": self.store.size_bytes(),
            "retention": self.config.describe(), "config_problems": self.config.problems,
        }
        if receiver is not None:
            out["notifications"] = {"accepted": receiver.accepted, "last_ms": receiver.last_ms,
                                    "refused": dict(receiver.refused)}
        if watch is not None:
            out["broker"] = {"reachable": watch.reachable, "since_ms": watch.since_ms,
                             "error": watch.last_error or None}
            out["subscription"] = {"id": SUBSCRIPTION_ID, "count": len(SUBSCRIPTIONS),
                                   "state": watch.subscription,
                                   "created": watch.created, "resumed": watch.resumed,
                                   # Taken back from another receiver: see BrokerWatch.
                                   "taken": watch.taken, "taken_ms": watch.taken_ms,
                                   "other_endpoint": watch.other_endpoint}
            out["mode"] = ("polling" if watch.polling else "notifications"
                           if watch.subscription == "active" else "none")
            out["polls"], out["last_poll_ms"] = watch.polls, watch.last_poll_ms
            out["resolution_s"] = watch.mirror.period_s
        dds = out["dds"] = {
            **self.ingestor.dds.status(), "withheld": self.totals["withheld"],
            "switched_off_ms": self.ingestor.origins.ros_off_ms, "mode": None,
            "resolution_s": DDS_PERIOD_S, "updated_ms": out["updated_ms"]}
        if watch is not None:
            # Each form on its own: one that is still notified says nothing
            # about the other.
            ways = {"documents": watch.dds, "values": watch.dds_values}
            for name, channel in ways.items():
                dds["forms"][name].update(
                    mode=channel.mode(watch.subscription),
                    polling_since_ms=channel.polling_since_ms,
                    resumed=sum(watch.resumed_by[s] for s in channel.subscriptions))
            dds["mode"] = "polling" if any(c.polling for c in ways.values()) \
                else watch.dds.mode(watch.subscription)
        if self.engine is not None:
            out["rules"] = self.engine.status()
        return out

    def _watch_broker(self) -> None:
        if self.watch is None or self.watch.reachable is None:
            return
        now = int(self._now() * 1000)
        if self.watch.reachable is False and self._broker_gap is None:
            self._broker_gap = self.store.add_gap(
                "broker", "broker_unreachable", self.watch.since_ms or now,
                detail="The context broker did not answer.")
        elif self.watch.reachable and self._broker_gap is not None:
            self.store.close_gap(self._broker_gap, self.watch.since_ms or now)
            self._broker_gap = None

    def heartbeat(self) -> None:
        try:
            with self.store.transaction():
                self._watch_broker()
                self.store.set_meta("collector_heartbeat_ms", int(self._now() * 1000))
                self.store.set_meta("collector_status", self.status())
        except (sqlite3.Error, OSError) as exc:
            self._broker_gap = None
            self.write_errors += 1
            self.last_error = f"{type(exc).__name__}: {exc}"[:300]

    def count_events(self) -> None:
        """Per stream: up to which number nothing is missing, and how many
        delivered events never arrived.  A number the producer reports as
        delivered but the broker no longer has is a loss, and is stated."""
        db = self.store.db
        marks: Dict[str, int] = {}
        with self.store.transaction():
            for row in db.execute("SELECT * FROM streams ORDER BY updated_ms").fetchall():
                first, delivered = row["first_seq"], row["delivered_seq"] or 0
                have = db.execute(
                    "SELECT COUNT(*) FROM events WHERE stream_id = ? AND seq BETWEEN ? AND ?",
                    (row["stream_id"], first, delivered)).fetchone()[0]
                lost = self.events_lost = max(0, delivered - first + 1 - have)
                if lost:
                    hole = db.execute(
                        "SELECT MIN(e.seq) FROM events e WHERE e.stream_id = ? AND e.seq >= ? "
                        "AND NOT EXISTS (SELECT 1 FROM events n WHERE n.stream_id = e.stream_id "
                        "AND n.seq = e.seq + 1)", (row["stream_id"], first)).fetchone()[0]
                    marks[row["stream_id"]] = int(hole if hole is not None else first - 1)
                else:
                    marks[row["stream_id"]] = delivered
                if lost != row["lost"]:
                    db.execute("UPDATE streams SET lost = ? WHERE stream_id = ?",
                               (lost, row["stream_id"]))
        if self.watch is not None:
            self.watch.watermarks = marks

    # -- the loop ---------------------------------------------------------------------------
    def step(self, timeout: float = 0.5) -> None:
        batch = self.inbox.take(timeout)
        if time.monotonic() - self._settled >= 1.0:
            self._settled = time.monotonic()
            batch.append(("clock", int(self._now() * 1000), []))
        if batch:
            result = self.process(batch)
            if self.engine is not None:
                self.engine.observe(result)
            self._learn_period(result)
        now = time.monotonic()
        if self.engine is not None and now - self._ruled >= 1.0:
            self._ruled = now
            self._evaluate()
        if now - self._heartbeat >= HEARTBEAT_S:
            self._heartbeat = now
            self.heartbeat()
        if now - self._finalized >= 5.0:
            self._finalized = now
            try:
                self.count_events()
                self.add_up()
            except (sqlite3.Error, OSError) as exc:
                self.last_error = f"{type(exc).__name__}: {exc}"[:300]
            self.finalize_due()
        if now - self._expired >= RETENTION_EVERY_S:
            self._expired = now
            self.expire()

    def _evaluate(self) -> None:
        try:
            with self.store.transaction():
                self.engine.evaluate({**self.status(), "events_lost": self.events_lost})
            for name in sorted(set(self.engine.failures) - self._told):
                self._told.add(name)
                print(f"[history] alert rule {name} failed and watches nothing: "
                      f"{self.engine.failures[name]['error']}", flush=True)
        except (sqlite3.Error, OSError) as exc:
            self.write_errors += 1
            self.last_error = f"{type(exc).__name__}: {exc}"[:300]

    def _learn_period(self, result: Result) -> None:
        if self.watch is None:
            return
        for run_id in result.runs:
            period = (self.store.run(run_id) or {}).get("mirror_period_s")
            if period and 0.2 <= period <= 600.0:
                self.watch.mirror.period_s = float(period)

    def expire(self) -> Dict[str, int]:
        try:
            return self.store.expire(raw_days=self.config.raw_days,
                                     rollup_days=self.config.rollup_days,
                                     max_bytes=self.config.max_bytes, compact=self.finalize)
        except (sqlite3.Error, OSError) as exc:
            self.write_errors += 1
            self.last_error = f"{type(exc).__name__}: {exc}"[:300]
            return {}

    def run(self) -> None:
        while not self._stop.is_set():
            self.step()
        while len(self.inbox):              # what already arrived is still stored
            self.process(self.inbox.take(0.0))
        self.heartbeat()

    def stop(self) -> None:
        self._stop.set()


# --------------------------------------------------------------------------- #
#  Entry point
# --------------------------------------------------------------------------- #
def installation_key(store: HistoryStore) -> str:
    """The secret this installation's notifications carry; made once, kept in
    the database, never sent anywhere but to the broker."""
    key = store.meta("notification_key")
    if not key:
        key = secrets.token_urlsafe(32)
        store.set_meta("notification_key", key)
    return key


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="HARVEST history collector")
    parser.add_argument("--broker", default=os.environ.get("ORION_URL", "http://127.0.0.1:1026"))
    parser.add_argument("--db", default=os.environ.get("HARVEST_HISTORY_DB", "history.sqlite3"))
    parser.add_argument("--listen-host", default="0.0.0.0")
    parser.add_argument("--listen-port", type=int,
                        default=int(os.environ.get("HARVEST_HISTORY_LISTEN_PORT", "8767")))
    parser.add_argument("--notify-url", default=os.environ.get("HARVEST_HISTORY_NOTIFY_URL", ""),
                        help="URL under which the broker reaches this receiver; empty: poll only")
    parser.add_argument("--tenant", default=os.environ.get("HARVEST_HISTORY_TENANT", ""))
    args = parser.parse_args(argv)

    config = settings_module.load()
    for problem in config.problems:
        print(f"[history] {problem}", flush=True)
    store = HistoryStore(Path(args.db))
    if store.migrated:
        print(f"[history] schema migrated to {store.migrated[-1]}", flush=True)
    key = installation_key(store)
    collector = Collector(store, config)
    receiver = Receiver(collector.inbox, key, tenant=args.tenant,
                        health=lambda: {"ok": True, "started_ms": collector.started_ms,
                                        "last_write_ms": collector.last_write_ms})
    port = receiver.start(args.listen_host, args.listen_port)
    watch = BrokerWatch(ContextBrokerClient(args.broker), collector.inbox, receiver,
                        notify_url=args.notify_url, key=key, reconcile_s=config.reconcile_s)
    collector.receiver, collector.watch = receiver, watch
    try:
        from . import rules                                    # noqa: PLC0415
        collector.engine = rules.Engine(store, config.rules)
        for problem in collector.engine.problems:
            print(f"[history] {problem}", flush=True)
    except ImportError:
        pass

    def stop(_signum: int, _frame: Any) -> None:
        collector.stop()
        watch.stop()
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)

    print(f"[history] {args.broker} -> {args.db}, listening on port {port}, "
          f"{'notified at ' + args.notify_url if args.notify_url else 'polling only'}", flush=True)
    threading.Thread(target=watch.run, name="history-broker", daemon=True).start()
    try:
        collector.run()
    finally:
        receiver.stop()
        store.close()
    print("[history] stopped", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
