"""
Minimal NGSI-LD context-broker client.

Standard library only (``urllib``), matching HARVEST's no-framework server
philosophy: the broker API surface we need is small (batch upsert, get, patch,
subscriptions), and keeping ``requests`` out of the core dependency set means
the FIWARE layer adds *zero* mandatory third-party packages.

Tested against Orion-LD (the broker shipped in docker-compose.yml); the calls
are plain NGSI-LD 1.x, so other brokers (Scorpio, Stellio) should work
unchanged.
"""
from __future__ import annotations

import http.client
import json
import urllib.error
import urllib.parse
import urllib.request
from typing import Any, Dict, List, Optional

CORE_CONTEXT = "https://uri.etsi.org/ngsi-ld/v1/ngsi-ld-core-context-v1.8.jsonld"


class ContextBrokerError(RuntimeError):
    def __init__(self, message: str, status: Optional[int] = None, body: str = ""):
        super().__init__(message)
        self.status = status
        self.body = body


#: Orion-LD 1.13.0-PRE-1835 ends with a segmentation fault when the body of one
#: notification exceeds this (scripts/validate_dds.py, part ``sizes``: 61,905
#: bytes pass for an entity written over DDS, 61,909 over HTTP).  A
#: subscriber gets every matching entity of a batch, whole, in ONE notification,
#: so what is written together decides, whoever has subscribed.
MAX_NOTIFICATION_BYTES = 61_905
#: Written together at most, leaving room for attributes the broker adds from
#: earlier writes; and the largest entity that is written at all.
BATCH_BYTES, MAX_ENTITY_BYTES = 40_000, 56_000
#: And no more entities than this: for every PAIR in a batch that one
#: subscription covers, this version prints a line to its log.  25 at once, every
#: two seconds, were 3.5 GB of log a day.
BATCH_ENTITIES = 6


def _size(entity: Dict[str, Any]) -> int:
    return len(json.dumps(entity, ensure_ascii=False).encode()) + 100


def parts_of(entities: List[Dict[str, Any]]) -> List[List[Dict[str, Any]]]:
    """The batch in pieces that one notification each may carry."""
    parts: List[List[Dict[str, Any]]] = []
    room = 0
    for entity in entities:
        size = _size(entity)
        if not parts or size > room or len(parts[-1]) >= BATCH_ENTITIES:
            parts.append([])
            room = BATCH_BYTES
        parts[-1].append(entity)
        room -= size
    return parts


class ContextBrokerClient:
    def __init__(self, base_url: str, timeout_s: float = 5.0):
        self.base_url = base_url.rstrip("/")
        self.timeout_s = timeout_s

    # -- low-level ------------------------------------------------------------
    def _request(
        self,
        method: str,
        path: str,
        payload: Any = None,
        headers: Optional[Dict[str, str]] = None,
    ) -> Any:
        url = f"{self.base_url}{path}"
        data = None
        hdrs = {"Accept": "application/json"}
        if payload is not None:
            data = json.dumps(payload).encode("utf-8")
            hdrs["Content-Type"] = "application/json"
            # Terms expand under the NGSI-LD default vocabulary; the Link
            # header keeps payloads in plain application/json.
            hdrs["Link"] = (
                f'<{CORE_CONTEXT}>; '
                'rel="http://www.w3.org/ns/json-ld#context"; '
                'type="application/ld+json"'
            )
        if headers:
            hdrs.update(headers)
        req = urllib.request.Request(url, data=data, headers=hdrs, method=method)
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                body = resp.read().decode("utf-8", "replace")
                return json.loads(body) if body.strip() else None
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", "replace")
            raise ContextBrokerError(
                f"{method} {path} -> HTTP {exc.code}: {body[:300]}",
                status=exc.code, body=body,
            ) from exc
        except (OSError, http.client.HTTPException) as exc:
            # Refused, timed out while answering, cut off half way: to a caller
            # it is all the same, the broker did not answer.
            raise ContextBrokerError(
                f"{method} {path} -> {getattr(exc, 'reason', None) or exc or type(exc).__name__}"
            ) from exc

    # -- broker surface -------------------------------------------------------
    def version(self) -> Dict[str, Any]:
        return self._request("GET", "/version") or {}

    def is_alive(self) -> bool:
        try:
            self.version()
            return True
        except ContextBrokerError:
            return False

    def dds_topics(self) -> Optional[Dict[str, Dict[str, str]]]:
        """The topic mapping Orion-LD has loaded; None when it runs without its
        DDS module (or is a broker that has none)."""
        try:
            return self._request("GET", "/ngsi-ld/ex/v1/dds/topics") or {}
        except ContextBrokerError as exc:
            if exc.status is not None:
                return None
            raise

    def upsert_entities(self, entities: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Batch create-or-update (attribute values replaced).

        Returns the entities the broker REFUSED, ``[{"entityId", "error"}]``.
        A batch with one bad entity is answered 207, not an error status: the
        rest was stored, and without looking at the body the loss is silent.

        A large batch is written in parts (:func:`parts_of`), in order.
        """
        errors: List[Dict[str, Any]] = []
        for part in parts_of(entities):
            if len(part) == 1 and _size(part[0]) > MAX_ENTITY_BYTES:
                errors.append({"entityId": part[0].get("id"), "error": {
                    "title": f"not sent: {_size(part[0])} bytes, and Orion-LD dies when it has to "
                             f"notify more than {MAX_NOTIFICATION_BYTES}"}})
                continue
            reply = self._request(
                "POST", "/ngsi-ld/v1/entityOperations/upsert?options=update", part)
            found = reply.get("errors") if isinstance(reply, dict) else None
            if isinstance(found, list):
                errors.extend(e for e in found if isinstance(e, dict))
        return errors

    def delete_entities(self, entity_ids: List[str]) -> None:
        """Batch delete.  Ids that are already gone are not an error."""
        if not entity_ids:
            return
        try:
            self._request("POST", "/ngsi-ld/v1/entityOperations/delete", entity_ids)
        except ContextBrokerError as exc:
            if exc.status not in (404, 207):
                raise

    def get_entity(self, entity_id: str) -> Optional[Dict[str, Any]]:
        try:
            return self._request(
                "GET", f"/ngsi-ld/v1/entities/{entity_id}?options=keyValues")
        except ContextBrokerError as exc:
            if exc.status == 404:
                return None
            raise

    def list_entities(self, entity_type: str) -> List[Dict[str, Any]]:
        return self._request(
            "GET", f"/ngsi-ld/v1/entities?type={entity_type}&options=keyValues") or []

    def query_entities(self, entity_type: str, *, q: str = "", key_values: bool = False,
                       attrs: str = "", page: int = 500, max_entities: int = 10000
                       ) -> List[Dict[str, Any]]:
        """Every entity of a type, page by page (a broker answers only 20 when
        no limit is given).  ``q`` is an NGSI-LD query."""
        out: List[Dict[str, Any]] = []
        while len(out) < max_entities:
            query = {"type": entity_type, "limit": page, "offset": len(out)}
            if q:
                query["q"] = q
            if attrs:
                query["attrs"] = attrs
            if key_values:
                query["options"] = "keyValues"
            rows = self._request("GET", "/ngsi-ld/v1/entities?" + urllib.parse.urlencode(query)) or []
            out.extend(rows)
            if len(rows) < page:
                break
        return out

    def patch_attrs(self, entity_id: str, attrs: Dict[str, Any]) -> None:
        """Write attributes of one entity.

        Measured like a batch (:func:`upsert_entities`): the broker notifies the
        whole entity after a PATCH too, so what is too large for one
        notification is not sent, and the caller is told (status 413, which no
        broker answered: nothing reached it)."""
        size = _size(attrs)
        if size > MAX_ENTITY_BYTES:
            raise ContextBrokerError(
                f"PATCH {entity_id} not sent: {size} bytes, and Orion-LD dies when it has to "
                f"notify more than {MAX_NOTIFICATION_BYTES}", status=413)
        self._request("PATCH", f"/ngsi-ld/v1/entities/{entity_id}/attrs", attrs)

    # -- subscriptions --------------------------------------------------------
    def ensure_subscription(self, subscription: Dict[str, Any]) -> None:
        """Create the subscription, replacing any previous one with this id."""
        sub_id = subscription["id"]
        try:
            self._request("DELETE", f"/ngsi-ld/v1/subscriptions/{sub_id}")
        except ContextBrokerError as exc:
            if exc.status not in (404, None):
                raise
        self._request("POST", "/ngsi-ld/v1/subscriptions", subscription)

    def create_subscription(self, subscription: Dict[str, Any]) -> bool:
        """Create a subscription; False when one with this id already exists."""
        try:
            self._request("POST", "/ngsi-ld/v1/subscriptions", subscription)
            return True
        except ContextBrokerError as exc:
            if exc.status != 409:
                raise
            return False

    def get_subscription(self, sub_id: str) -> Optional[Dict[str, Any]]:
        try:
            return self._request("GET", f"/ngsi-ld/v1/subscriptions/{sub_id}")
        except ContextBrokerError as exc:
            if exc.status == 404:
                return None
            raise

    def list_subscriptions(self, page: int = 100) -> List[Dict[str, Any]]:
        out: List[Dict[str, Any]] = []
        while True:
            rows = self._request(
                "GET", f"/ngsi-ld/v1/subscriptions?limit={page}&offset={len(out)}") or []
            out.extend(rows)
            if len(rows) < page:
                return out

    def resume_subscription(self, sub_id: str) -> None:
        """Re-activate a subscription.  Orion-LD pauses one after three failed
        notifications in a row and never resumes it by itself."""
        self._request("PATCH", f"/ngsi-ld/v1/subscriptions/{sub_id}", {"isActive": True})

    def delete_subscription(self, sub_id: str) -> None:
        try:
            self._request("DELETE", f"/ngsi-ld/v1/subscriptions/{sub_id}")
        except ContextBrokerError as exc:
            if exc.status != 404:
                raise
