"""The reverse direction, shown with a command that can do no harm.

A client writes a command into the broker (an NGSI-LD PATCH), Orion-LD
publishes it on ROS 2, one node carries it out and answers on another topic,
and the answer becomes an attribute again.  All there is to command is a LAMP
that exists only as a variable of that node: no tractor, charger or load is
reachable from here, and only the test stack maps these two topics at all.

A broker delivers "at least once", it may deliver not at all, and it checks
nobody's rights.  All three are therefore settled at the two ends:

* AUTHORIZED: a command carries an HMAC made with a key only the test stack
  has.  Without it, or with a changed field, nothing happens.
* ONE ENVELOPE, SENT UNTIL ANSWERED: a signed command is written once and
  never changed.  Its sender writes the SAME envelope again until an answer
  with its id is there or the envelope is no longer good (:func:`deliver`); it
  does not sign a new one to try again.  A first delivery that was lost, or an
  answer that was, costs a repetition and nothing else.
* ONCE: the receiver keeps a ledger of what became of every id
  (``harvest_integrations/commands.py``): written down BEFORE the lamp is
  touched, and kept in a file when it is given one (``HARVEST_DDS_SANDBOX_LEDGER``).
  An id that comes again is answered again and never carried out again, whether
  the envelope is the same, was signed anew or is no longer good by now; the
  same id with another action is refused.  With the file that holds across a
  restart of the node.  An id is not forgotten while its envelope is good: a
  ledger full of such ids takes no new command (``busy``).
* NEVER ON A GUESS: where the receiver cannot know whether a command was
  carried out, it says so and does nothing (``indeterminate``): a command that
  was issued before its record begins (a node without a ledger file was
  restarted, or the file is new), or one it was carrying out when it stopped.
  The sender then knows that it does not know, and a person decides.
* NO LOOP: the answer goes to an entity of its own, which the broker does not
  publish back.

WHAT IS NOT PROMISED.  The ledger holds the last ``remember`` ids.  An id older
than that, sent in a NEW envelope, is a new command: ids are not to be used
twice, and only within the ledger's memory can the receiver hold a sender to
it.  A node without a ledger file forgets everything when it stops; a command
signed after its restart under an id of before is carried out again.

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
from pathlib import Path
from typing import Any, Callable, Dict, Optional

from .. import commands as ledgers

COMMAND_SCHEMA, ACK_SCHEMA = "harvest-sandbox-command/1", "harvest-sandbox-ack/1"
ACTIONS = ("lamp_on", "lamp_off")
#: A command is good for this long; the clocks of the two computers may differ.
LIFETIME_S, CLOCK_SLACK_S = 30.0, 5.0
#: From its first delivery an envelope can be accepted for at most this long
#: (issued up to CLOCK_SLACK_S "ahead", good for LIFETIME_S and a second, and
#: CLOCK_SLACK_S more), so for this long its id is never forgotten.
KEEP_S = LIFETIME_S + 1.0 + 2 * CLOCK_SLACK_S + 4.0
KEY_ENV = "HARVEST_DDS_SANDBOX_KEY"
#: Where the receiving node keeps its ledger; without it, in memory.
LEDGER_ENV = "HARVEST_DDS_SANDBOX_LEDGER"
MIN_KEY = 16
#: What an answer says became of a command.
EXECUTED, DUPLICATE, REFUSED, INDETERMINATE = "executed", "duplicate", "refused", "indeterminate"
#: The answers after which the command has been carried out, exactly once.
DONE = (EXECUTED, DUPLICATE)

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
                 now: Callable[[], float] = time.time, remember: int = 1000,
                 ledger: Optional[Path] = None):
        if len(key) < MIN_KEY:
            raise ValueError(f"the sandbox key needs at least {MIN_KEY} characters")
        self._key, self.lamp, self._now = key, lamp or Lamp(), now
        self._started = now()
        #: What became of every id.  In a file it outlives this process.
        self.ledger = ledgers.CommandLedger(ledger, max_commands=remember, now=now, wait_s=0.0,
                                            keep_s=KEEP_S)
        #: How often each id was delivered to THIS process (a count, no record).
        self._deliveries: "OrderedDict[str, int]" = OrderedDict()

    @property
    def durable(self) -> bool:
        return self.ledger.durable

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
        signature = order.get("signature")
        if not isinstance(signature, str) or not hmac.compare_digest(
                signature, _signature(self._key, order)):
            return self._answer(command_id, REFUSED, now, reason="not_authorized")
        deliveries = self._deliveries[command_id] = self._deliveries.pop(command_id, 0) + 1
        while len(self._deliveries) > 4096:
            self._deliveries.popitem(last=False)
        try:
            # What is on record is answered first, also for an envelope that is
            # no longer good: its sender may be asking what became of it.
            known = self.ledger.get(command_id)
            if known is not None:
                return self._known(command_id, known, order, deliveries, now)
            reason = self._objection(order, now)
            if reason == "issued_before_start":
                return self._answer(command_id, INDETERMINATE, now, reason=reason)
            if reason:
                return self._answer(command_id, REFUSED, now, reason=reason)
            outcome = self.ledger.perform(
                command_id, {"action": order["action"]}, lambda: self._switch(order["action"]))
        except ledgers.LedgerFull:
            # Nothing was carried out, and nothing was written: free to come again.
            return self._answer(command_id, REFUSED, now, reason="busy")
        except ledgers.LedgerError:
            # Not read or not written: this desk cannot say what became of the
            # id before, and carries nothing out that it cannot record.
            return self._answer(command_id, INDETERMINATE, now, reason="ledger_unavailable")
        if outcome.duplicate:           # recorded between the look and the deed
            return self._known(command_id, outcome, order, deliveries, now)
        if outcome.state != ledgers.DONE:
            return self._answer(command_id, INDETERMINATE, now, reason="failed")
        return self._answer(command_id, EXECUTED, now, deliveries=deliveries,
                            executed_at=outcome.result["executed_at"])

    def _switch(self, action: str) -> Dict[str, Any]:
        self.lamp.switch(action == "lamp_on")
        return {"action": action, "executed_at": round(self._now(), 3)}

    def _known(self, command_id: str, known: "ledgers.Outcome", order: Dict[str, Any],
               deliveries: int, now: float) -> Dict[str, Any]:
        """An id that is on record: never carried out a second time."""
        if known.state == ledgers.DONE:
            result = known.result or {}
            if result.get("action") != order.get("action"):
                return self._answer(command_id, REFUSED, now, reason="id_used_before")
            return self._answer(command_id, DUPLICATE, now, deliveries=max(2, deliveries),
                                executed_at=result.get("executed_at"))
        # Being carried out when this node stopped, or its lamp raised an error
        # half way: what it did is not known, here or anywhere.
        return self._answer(command_id, INDETERMINATE, now, reason={
            ledgers.INDETERMINATE: "interrupted", ledgers.FAILED: "failed"}.get(
                known.state, "in_progress"))

    def _objection(self, order: Dict[str, Any], now: float) -> Optional[str]:
        issued, expires = order.get("issued_at"), order.get("expires_at")
        if not all(isinstance(t, (int, float)) and not isinstance(t, bool)
                   for t in (issued, expires)) or expires - issued > LIFETIME_S + 1.0:
            return "lifetime"
        if now > expires + CLOCK_SLACK_S:
            return "expired"
        if issued > now + CLOCK_SLACK_S:
            return "issued_in_the_future"
        if order.get("action") not in ACTIONS:
            return "unknown_action"
        # Not on record, and issued when the record did not yet begin (or what
        # the ledger has dropped since): it may have been carried out then.  The
        # sender's clock may be ahead by CLOCK_SLACK_S, so that much later too:
        # rather once too few.
        if issued <= self.ledger.known_since() + CLOCK_SLACK_S:
            return "issued_before_start"
        return None

    def vouches_from(self) -> Optional[float]:
        """A command issued after this moment and not on record was never
        carried out here.  None: the ledger cannot be read."""
        try:
            return round(self.ledger.known_since() + CLOCK_SLACK_S, 3)
        except ledgers.LedgerError:
            return None

    def _answer(self, command_id: str, result: str, now: float, **more: Any) -> Dict[str, Any]:
        return {"schema": ACK_SCHEMA, "command_id": command_id, "result": result,
                "lamp": "on" if self.lamp.on else "off", "lamp_switched": self.lamp.switched,
                "answered_at": round(now, 3),
                # Whether the record of this desk outlives it, and from which
                # moment of issue on it can vouch for a command it does not know.
                "durable": self.ledger.durable, "vouches_from": self.vouches_from(), **more}


# --------------------------------------------------------------------------- #
#  The sending end
# --------------------------------------------------------------------------- #
def deliver(order: Dict[str, Any], write: Callable[[Dict[str, Any]], None],
            read: Callable[[], Optional[Dict[str, Any]]], *, wait_s: float = LIFETIME_S,
            every_s: float = 1.0, poll_s: float = 0.05, now: Callable[[], float] = time.time,
            sleep: Callable[[float], None] = time.sleep) -> Dict[str, Any]:
    """Send one envelope until it is answered or no longer good.

    ``write(order)`` puts it into the broker; ``read()`` returns the answer the
    broker holds at the moment (any command's), or None.  The envelope is
    written again every ``every_s`` and never signed anew, so however often it
    arrives, it is one command to its receiver.

    Returns ``{"outcome", "ack", "writes", "waited_s"}``.  ``outcome`` is the
    receiver's word (``executed``, ``duplicate``, ``refused``,
    ``indeterminate``), or ``indeterminate`` without an ``ack`` when no answer
    came: the command may have been carried out, and nobody here can say.
    """
    began = now()
    until = min(began + wait_s, float(order["expires_at"]))
    try:
        before = read()                 # an answer to this id from an earlier try
    except Exception:                                           # noqa: BLE001
        before = None
    writes, last_write, error = 0, float("-inf"), ""
    while True:
        moment = now()
        if moment - last_write >= every_s and (moment <= until or not writes):
            try:
                write(order)
                writes, last_write = writes + 1, moment
            except Exception as exc:                            # noqa: BLE001
                error, last_write = f"{type(exc).__name__}: {exc}"[:200], moment
        try:
            ack = read()
        except Exception as exc:                                # noqa: BLE001
            ack, error = None, f"{type(exc).__name__}: {exc}"[:200]
        if isinstance(ack, dict) and ack.get("command_id") == order["command_id"] \
                and ack != before and ack.get("result") in (*DONE, REFUSED, INDETERMINATE):
            return {"outcome": ack["result"], "ack": ack, "writes": writes,
                    "waited_s": round(now() - began, 3)}
        if now() >= until:
            return {"outcome": INDETERMINATE, "ack": None, "writes": writes,
                    "waited_s": round(now() - began, 3), **({"error": error} if error else {})}
        sleep(poll_s)


__all__ = ["ACK_SCHEMA", "ACTIONS", "COMMAND_SCHEMA", "CLOCK_SLACK_S", "DONE", "DUPLICATE", "Desk",
           "EXECUTED", "INDETERMINATE", "KEEP_S", "KEY_ENV", "LEDGER_ENV", "LIFETIME_S", "Lamp",
           "REFUSED", "command", "deliver"]
