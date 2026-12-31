"""A stand-in for Orion-LD, for tests that must run without Docker.

It speaks just enough NGSI-LD for HARVEST's mirror and history collector, and
copies the behaviour MEASURED on the real broker (1.13.0-PRE-1835):

* a batch upsert merges attributes and answers 207 naming the entities it
  refused (a JSON null in a value);
* one upsert gives one notification per subscription, with every matching
  entity in full, whether or not anything changed;
* ``receiverInfo`` pairs are sent as headers and ``?subscriptionId=`` is
  appended to the address;
* after three failed deliveries in a row a subscription is paused and stays
  paused until it is patched ``isActive: true``; an answer without a
  Content-Length counts as failed unless it is a 204;
* creating a subscription under an id that exists is a 409;
* ``GET /entities`` returns 20 by default and at most 1000;
* a subscription with ``watchedAttributes`` fires for those only, and one with
  ``notification.attributes`` sends no others.

Its DDS module (``mapping`` given) does what the real one was seen to do: mapped
attributes exist from the start as ``"uninitialized"``; :meth:`publish` stands
for a message that arrived over DDS; a notification tells its time in steps of
10 microseconds, a query only the low 32 bits of the nanoseconds; a text above
65 500 characters is replaced; and a notification above 61 817 bytes would have
killed the real broker, so here it is an error (:attr:`crashed`).
"""
from __future__ import annotations

import json
import re
import threading
import urllib.parse
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Dict, List, Optional


class FakeOrion:
    def __init__(self, mapping: Optional[Dict[str, Dict[str, str]]] = None) -> None:
        self.mapping, self.crashed = mapping, 0
        self.entities: Dict[str, Dict[str, Any]] = {}
        self.subscriptions: Dict[str, Dict[str, Any]] = {}
        self.failures: Dict[str, int] = {}
        self.requests: List[str] = []           # "METHOD path", for "who wrote what"
        self.lock = threading.RLock()
        self._server: Optional[ThreadingHTTPServer] = None
        for target in (mapping or {}).values():
            entity = self.entities.setdefault(target["entityId"], {
                "id": target["entityId"], "type": target["entityType"],
                "ddsType": {"type": "Property", "value": "fastdds"}})
            entity[target["attribute"]] = {"type": "Property", "value": "uninitialized"}

    # -- the DDS module --------------------------------------------------------------
    def publish(self, topic: str, data: Any, *, at_ms: float, participant: str = "01.0f.aa",
                message: str = "String_") -> None:
        """A message on ROS 2 ``topic`` has reached the broker over DDS."""
        target = self.mapping["rt/" + topic.lstrip("/")]
        if isinstance(data, str) and len(data) > 65_465:
            data = "too big string"
        with self.lock:
            entity = self.entities[target["entityId"]]
            entity[target["attribute"]] = {
                "type": "Property", "value": {"data": data}, "_ns": int(at_ms * 1_000_000),
                "participantId": {"type": "Property", "value": participant},
                "ddsDataType": {"type": "Property", "value": f"std_msgs::msg::dds_::{message}"}}
            stored, subscriptions = dict(entity), [dict(s) for s in self.subscriptions.values()]
        for subscription in subscriptions:
            self._notify(subscription, [stored], changed=target["attribute"])

    # -- life ------------------------------------------------------------------
    def start(self, port: int = 0) -> str:
        fake = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *_args: Any) -> None:
                pass

            def _run(self) -> None:
                length = int(self.headers.get("Content-Length") or 0)
                body = json.loads(self.rfile.read(length)) if length else None
                status, answer = fake.handle(self.command, self.path, body)
                data = b"" if answer is None else json.dumps(answer).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            do_GET = do_POST = do_PATCH = do_DELETE = _run

        class Server(ThreadingHTTPServer):
            daemon_threads = True
            allow_reuse_address = True

        self._server = Server(("127.0.0.1", port), Handler)
        threading.Thread(target=self._server.serve_forever, args=(0.02,), daemon=True).start()
        self.port = self._server.server_address[1]
        self.url = f"http://127.0.0.1:{self.port}"
        return self.url

    def stop(self) -> None:
        """The broker goes away; its data stay (as with a restarted container)."""
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
            self._server = None

    # -- the API ------------------------------------------------------------------
    def handle(self, method: str, path: str, body: Any) -> Any:
        url = urllib.parse.urlsplit(path)
        query = {k: v[-1] for k, v in urllib.parse.parse_qs(url.query).items()}
        with self.lock:
            self.requests.append(f"{method} {url.path}")
        if url.path == "/version":
            return 200, {"orionld version": "fake"}
        if url.path == "/ngsi-ld/ex/v1/dds/topics":
            return (200, self.mapping) if self.mapping is not None else (
                501, {"title": "DDS is not enabled"})
        name = url.path.replace("/ngsi-ld/v1/", "", 1)
        if name == "entityOperations/upsert":
            return self._upsert(body)
        if name == "entityOperations/delete":
            with self.lock:
                for entity_id in body:
                    self.entities.pop(entity_id, None)
            return 204, None
        if name == "entities" and method == "GET":
            return 200, self._query(query)
        if name.startswith("entities/"):
            return self._entity(method, urllib.parse.unquote(name[len("entities/"):]), body,
                                "keyValues" in query.get("options", ""))
        if name == "subscriptions" and method == "POST":
            with self.lock:
                if body["id"] in self.subscriptions:
                    return 409, {"title": "Subscription already exists"}
                self.subscriptions[body["id"]] = {**body, "isActive": True, "status": "active"}
            return 201, None
        if name == "subscriptions":
            return 200, list(self.subscriptions.values())
        if name.startswith("subscriptions/"):
            return self._subscription(method, urllib.parse.unquote(name[len("subscriptions/"):]),
                                      body)
        return 404, {"title": "Service not found"}

    def _entity(self, method: str, target: str, body: Any, plain: bool) -> Any:
        entity_id, _, rest = target.partition("/")
        with self.lock:
            entity = self.entities.get(entity_id)
            if entity is None:
                return 404, {"title": "Entity Not Found"}
            if method == "PATCH" and rest.startswith("attrs"):
                entity.update(body)
                changed = dict(entity)
            else:
                return 200, _plain(entity) if plain else _stamped(entity, full=False)
            subscriptions = [dict(s) for s in self.subscriptions.values()]
        for subscription in subscriptions:
            for name in body:
                self._notify(subscription, [changed], changed=name)
        return 204, None

    def _subscription(self, method: str, sub_id: str, body: Any) -> Any:
        with self.lock:
            found = self.subscriptions.get(sub_id)
            if found is None:
                return 404, {"title": "Subscription Not Found"}
            if method == "DELETE":
                del self.subscriptions[sub_id]
                return 204, None
            if method == "PATCH":
                found.update(body)
                found["status"] = "active" if found.get("isActive") else "paused"
                self.failures[sub_id] = 0
                return 204, None
            return 200, found

    def _upsert(self, batch: List[Dict[str, Any]]) -> Any:
        stored, errors = [], []
        with self.lock:
            for entity in batch:
                if any(isinstance(a, dict) and "value" in a and _has_null(a["value"])
                       for a in entity.values()):
                    errors.append({"entityId": entity["id"], "error": {"title": "null"}})
                    continue
                self.entities.setdefault(entity["id"], {}).update(entity)
                stored.append(dict(self.entities[entity["id"]]))
            subscriptions = [dict(s) for s in self.subscriptions.values()]
        for subscription in subscriptions:
            self._notify(subscription, stored)
        if errors:
            return 207, {"success": [e["id"] for e in stored], "errors": errors}
        return 204, None

    def _query(self, query: Dict[str, str]) -> List[Dict[str, Any]]:
        limit, offset = min(1000, int(query.get("limit", 20))), int(query.get("offset", 0))
        with self.lock:
            kinds = str(query.get("type")).split(",")
            rows = [_stamped(e, full=False) for e in self.entities.values() if e["type"] in kinds]
        for term in filter(None, query.get("q", "").split(";")):
            name, operator, wanted = re.fullmatch(r"(\w+)(==|<=|>=|<|>)(.+)", term).groups()
            wanted = json.loads(wanted)
            rows = [e for e in rows if name in e and {
                "==": lambda v: v == wanted, "<": lambda v: v < wanted, ">": lambda v: v > wanted,
                "<=": lambda v: v <= wanted, ">=": lambda v: v >= wanted}[operator](
                    e[name]["value"])]
        if "keyValues" in query.get("options", "") or query.get("format") == "simplified":
            rows = [_plain(e) for e in rows]
        return rows[offset:offset + limit]

    # -- notifications ---------------------------------------------------------------
    def _notify(self, subscription: Dict[str, Any], stored: List[Dict[str, Any]],
                changed: Optional[str] = None) -> None:
        watched = subscription.get("watchedAttributes")
        if not subscription.get("isActive") or (watched and not (
                changed in watched if changed else any(w in e for w in watched for e in stored))):
            return
        kinds = {e.get("type") for e in subscription["entities"]}
        ids = {e.get("id") for e in subscription["entities"] if e.get("id")}
        matching = [e for e in stored if e["type"] in kinds and (not ids or e["id"] in ids)]
        if not matching:
            return
        endpoint, sub_id = subscription["notification"]["endpoint"], subscription["id"]
        only = subscription["notification"].get("attributes")
        matching = [_stamped({k: v for k, v in e.items() if not only or k in ("id", "type", *only)},
                             full=True) for e in matching]
        body = json.dumps({"id": "urn:ngsi-ld:Notification:x", "type": "Notification",
                           "subscriptionId": sub_id, "data": matching}).encode()
        if len(body) > 61_905:
            self.crashed += 1
            return
        request = urllib.request.Request(
            f"{endpoint['uri']}?subscriptionId={sub_id}", method="POST", data=body,
            headers={"Content-Type": "application/json",
                     **{i["key"]: i["value"] for i in endpoint.get("receiverInfo", [])}})
        try:
            with urllib.request.urlopen(request, timeout=2) as answer:
                if answer.status != 204 and answer.headers.get("Content-Length") is None:
                    raise OSError("Content-Length not found but the status code is not a 204")
            self.failures[sub_id] = 0
        except OSError:
            self.failures[sub_id] = self.failures.get(sub_id, 0) + 1
            with self.lock:
                if self.failures[sub_id] >= 3 and sub_id in self.subscriptions:
                    self.subscriptions[sub_id].update(isActive=False, status="paused")


def _stamped(entity: Dict[str, Any], full: bool) -> Dict[str, Any]:
    """With ``publishedAt`` the way a notification, or a query, tells it."""
    out = {}
    for name, found in entity.items():
        if isinstance(found, dict) and "_ns" in found:
            found = dict(found)
            ns = found.pop("_ns")
            low = ns & 0xFFFFFFFF
            found["publishedAt"] = {"type": "Property", "value": ns // 10_000 if full
                                    else low - (1 << 32) if low >= 1 << 31 else low}
        out[name] = found
    return out


def _plain(entity: Dict[str, Any]) -> Dict[str, Any]:
    return {k: v.get("value", v.get("object")) if isinstance(v, dict) else v
            for k, v in entity.items()}


def _has_null(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, dict):
        return any(_has_null(v) for v in value.values())
    return isinstance(value, list) and any(_has_null(v) for v in value)


__all__ = ["FakeOrion"]
