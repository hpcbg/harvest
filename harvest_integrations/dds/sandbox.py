"""The reverse direction, shown with a command that can do no harm.

A client writes a command into the broker (an NGSI-LD PATCH), Orion-LD
publishes it on ROS 2, one node carries it out and answers on another topic,
and the answer becomes an attribute again.  All there is to command is a LAMP
that exists only as a variable of that node: no tractor, charger or load is
reachable from here, and only the test stack maps these two topics at all.

A broker delivers "at least once", and it checks nobody's rights.  Both are
therefore settled at the receiving end:

* AUTHORIZED: a command carries an HMAC made with a key only the test stack
  has.  Without it, or with a changed field, nothing happens.
* ONCE: a command has an id chosen by its sender and kept across retries.  The
  same id is answered again and never carried out again, whether the message is
  the same or was signed anew; the same id with another action is refused.  The
  time of a command identifies nothing, it only limits how long it is good for,
  and one issued before the node started is refused: the node cannot know
  whether it was carried out before.
* NO LOOP: the answer goes to an entity of its own, which the broker does not
  publish back.

Standard library only.
"""
from __future__ import annotations

import hashlib
import hmac
import json
import re
import time
import uuid
from collections import OrderedDict
from typing import Any, Callable, Dict, Optional

COMMAND_SCHEMA, ACK_SCHEMA = "harvest-sandbox-command/1", "harvest-sandbox-ack/1"
ACTIONS = ("lamp_on", "lamp_off")
#: A command is good for this long; the clocks of the two computers may differ.
LIFETIME_S, CLOCK_SLACK_S = 30.0, 5.0
KEY_ENV = "HARVEST_DDS_SANDBOX_KEY"
MIN_KEY = 16

_ID = re.compile(r"[A-Za-z0-9\-]{8,64}")
_SIGNED = ("command_id", "action", "issued_at", "expires_at")


def _signature(key: str, command: Dict[str, Any]) -> str:
    text = json.dumps([command.get(name) for name in _SIGNED], separators=(",", ":"))
    return hmac.new(key.encode(), text.encode(), hashlib.sha256).hexdigest()


def command(key: str, action: str, *, command_id: Optional[str] = None,
            now: Optional[float] = None) -> Dict[str, Any]:
    """A signed command.  Give a retry the ``command_id`` of the first try."""
    now = time.time() if now is None else now
    out = {"schema": COMMAND_SCHEMA, "command_id": command_id or str(uuid.uuid4()),
           "action": action, "issued_at": round(now, 3), "expires_at": round(now + LIFETIME_S, 3)}
    return {**out, "signature": _signature(key, out)}


class Lamp:
    """Everything a sandbox command can change."""

    def __init__(self) -> None:
        self.on, self.switched = False, 0

    def switch(self, on: bool) -> None:
        self.on, self.switched = on, self.switched + 1


class Desk:
    """Takes commands, carries each one out at most once, answers every delivery."""

    def __init__(self, key: str, lamp: Optional[Lamp] = None,
                 now: Callable[[], float] = time.time, remember: int = 1000):
        if len(key) < MIN_KEY:
            raise ValueError(f"the sandbox key needs at least {MIN_KEY} characters")
        self._key, self.lamp, self._now = key, lamp or Lamp(), now
        self._started, self._remember = now(), remember
        self._done: "OrderedDict[str, Dict[str, Any]]" = OrderedDict()

    def receive(self, text: Any) -> Optional[Dict[str, Any]]:
        """The answer to one delivery, or None for something that is no command
        (an empty or uninitialized attribute, for instance)."""
        now = self._now()
        try:
            order = json.loads(text) if isinstance(text, str) else None
        except (ValueError, RecursionError):
            order = None
        if not isinstance(order, dict) or order.get("schema") != COMMAND_SCHEMA:
            return None
        command_id = order.get("command_id")
        if not isinstance(command_id, str) or not _ID.fullmatch(command_id):
            return None
        reason = self._objection(order, now)
        if reason:
            return self._answer(command_id, "refused", now, reason=reason)
        known = self._done.get(command_id)
        if known is not None:
            known["deliveries"] += 1
            if known["action"] != order["action"]:
                return self._answer(command_id, "refused", now, reason="id_used_before")
            return self._answer(command_id, "duplicate", now, deliveries=known["deliveries"],
                                executed_at=known["at"])
        self.lamp.switch(order["action"] == "lamp_on")
        self._done[command_id] = {"at": round(now, 3), "deliveries": 1,
                                  "action": order["action"]}
        while len(self._done) > self._remember:
            self._done.popitem(last=False)
        return self._answer(command_id, "executed", now, deliveries=1, executed_at=round(now, 3))

    def _objection(self, order: Dict[str, Any], now: float) -> Optional[str]:
        signature = order.get("signature")
        if not isinstance(signature, str) or not hmac.compare_digest(
                signature, _signature(self._key, order)):
            return "not_authorized"
        issued, expires = order.get("issued_at"), order.get("expires_at")
        if not all(isinstance(t, (int, float)) and not isinstance(t, bool)
                   for t in (issued, expires)) or expires - issued > LIFETIME_S + 1.0:
            return "lifetime"
        if now > expires + CLOCK_SLACK_S:
            return "expired"
        if issued > now + CLOCK_SLACK_S:
            return "issued_in_the_future"
        if issued <= self._started:                     # no slack: rather once too few
            return "issued_before_start"
        return None if order.get("action") in ACTIONS else "unknown_action"

    def _answer(self, command_id: str, result: str, now: float, **more: Any) -> Dict[str, Any]:
        return {"schema": ACK_SCHEMA, "command_id": command_id, "result": result,
                "lamp": "on" if self.lamp.on else "off", "lamp_switched": self.lamp.switched,
                "answered_at": round(now, 3), **more}


__all__ = ["ACK_SCHEMA", "ACTIONS", "COMMAND_SCHEMA", "CLOCK_SLACK_S", "Desk", "KEY_ENV", "LIFETIME_S",
           "Lamp", "command"]
