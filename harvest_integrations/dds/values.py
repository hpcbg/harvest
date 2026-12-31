"""Reading an NGSI-LD attribute that Orion-LD's DDS module has written.

A mapped attribute exists from the moment the broker starts, before anything
was published, with the VALUE ``"uninitialized"``.  That, and a value left over
from yesterday, are the two ways to mistake a dead topic for a live one; the
first is ruled out here, the second by the time in the message.  States:

=================  ==========================================================
``missing``        the attribute does not exist: not mapped, or another broker
``uninitialized``  mapped, and no publisher has been discovered
``untyped``        a publisher was discovered, but not the type of its message:
                   it runs a Fast DDS that does not announce types (plain ROS 2
                   Jazzy does not, Vulcanexus does), so no value can be read
``oversized``      a message arrived whose text was too long for the broker
                   (above 65 465 characters); it kept none of it
``real``           a value came in over DDS
=================  ==========================================================

(HARMONY's validation distinguishes the first two and the last.)  A real value
is ``{"data": ...}``: every ``std_msgs`` message has the one field ``data``.

WHEN a value was published, this broker says in full only in a notification
(``publishedAt`` in steps of 10 microseconds since 1970).  The answer to a query
has the low 32 bits of the nanoseconds, which repeat every 4.3 seconds: they
tell one message from the next, and nothing about its age.  A value of
yesterday looks exactly like one of just now.  So a queried value has no time
here; who needs one takes it from the message (``observations.py``), or looks
twice (:func:`recent_ms`).
"""
from __future__ import annotations

import json
import math
import struct
from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

MISSING, UNINITIALIZED, UNTYPED, OVERSIZED, REAL = (
    "missing", "uninitialized", "untyped", "oversized", "real")
STATES = (MISSING, UNINITIALIZED, UNTYPED, OVERSIZED, REAL)

_WORD = "uninitialized"             # what the broker writes for "nothing yet",
_TOO_BIG = "too big string"         # and in place of a text it could not take
_DEFAULT_CONTEXT = "https://uri.etsi.org/ngsi-ld/default-context/"
_FULL_STAMP = 1e13                  # above it: 10-microsecond steps since 1970
#: How far apart two looks may be for :func:`recent_ms`.
RECENT_MS = 4_000
_WRAP = 1 << 32


@dataclass(frozen=True)
class Sample:
    """One message, as the broker holds it."""
    data: Any                       # a number, a bool or a string
    published_ms: Optional[int]     # by the publisher's DDS writer; None: not told in full
    participant: Optional[str]      # the DDS participant that wrote it
    #: In steps of 10 microseconds, where the broker gave it in full: with the
    #: participant it tells two messages of one millisecond apart.
    stamp: Optional[int] = None
    #: Otherwise the low 32 bits of the nanoseconds.
    low: Optional[int] = None


def attribute(entity: Any, name: str) -> Optional[Dict[str, Any]]:
    found = None
    if isinstance(entity, dict):
        found = entity.get(name)
        if found is None:
            found = entity.get(_DEFAULT_CONTEXT + name)
    return found if isinstance(found, dict) and "value" in found else None


def _part(found: Dict[str, Any], name: str) -> Any:
    """A sub-attribute, whether the broker sent it bare or as a Property."""
    part = found.get(name)
    return part.get("value") if isinstance(part, dict) else part


def state(found: Optional[Dict[str, Any]]) -> str:
    if found is None:
        return MISSING
    value = found["value"]
    if isinstance(value, dict) and "data" in value:
        return OVERSIZED if value["data"] == _TOO_BIG else REAL
    if value == _WORD:
        return UNTYPED if _part(found, "ddsTypeName") else UNINITIALIZED
    return MISSING                  # written by something that is not DDS


def read(found: Optional[Dict[str, Any]]) -> Optional[Sample]:
    """The message, or None when there is none."""
    if state(found) != REAL:
        return None
    data = found["value"]["data"]
    kind = str(_part(found, "ddsDataType") or "")
    if isinstance(data, float) and "Float32" in kind:
        data = float32(data)
    participant, full, low = _origin(found)
    return Sample(data, full // 100 if full is not None else None, participant, full, low)


def _origin(found: Dict[str, Any]) -> Tuple[Optional[str], Optional[int], Optional[int]]:
    participant, stamp = _part(found, "participantId"), _part(found, "publishedAt")
    if isinstance(stamp, bool) or not isinstance(stamp, (int, float)) or not math.isfinite(stamp):
        stamp = None
    full = int(stamp) if stamp is not None and stamp > _FULL_STAMP else None
    low = int(stamp) % _WRAP if stamp is not None and full is None else None
    return str(participant) if participant else None, full, low


def same(found: Dict[str, Any], before: Optional[Dict[str, Any]]) -> bool:
    """Is this the message that was there before, in whichever of the two ways
    the broker told its time?"""
    if before is None or state(found) != state(before):
        return False
    (who, full, low), (who0, full0, low0) = _origin(found), _origin(before)
    if who != who0:
        return False
    if full is not None and full0 is not None:
        return full == full0
    a = low if low is not None else full * 10_000 % _WRAP if full is not None else None
    b = low0 if low0 is not None else full0 * 10_000 % _WRAP if full0 is not None else None
    if a is None or b is None:
        return a == b and found["value"] == before["value"]
    apart = (a - b) % _WRAP
    return min(apart, _WRAP - apart) < 20_000           # the full form is cut to 10 us


def float32(value: float) -> float:
    """The shortest number with the same 32 bits: 5.400000095 is 5.4 again."""
    if not math.isfinite(value):
        return value
    try:
        bits = struct.pack("<f", value)
    except OverflowError:
        return value
    for digits in range(1, 10):
        short = float(f"{value:.{digits}g}")
        if struct.pack("<f", short) == bits:
            return short
    return value


def recent_ms(low: Optional[int], received_ms: int) -> Optional[int]:
    """UTC milliseconds of a queried message THAT CAME WITHIN THE LAST 4 SECONDS.

    The caller must know that: it looked no longer than ``RECENT_MS`` ago, and
    another message was there.
    """
    if low is None:
        return None
    # The two clocks may differ a little: allow for a stamp 0.2 s ahead.
    latest = (received_ms + 200) * 1_000_000
    return (latest - ((latest - low) % _WRAP)) // 1_000_000


def document(data: Any) -> Optional[Dict[str, Any]]:
    """The JSON object in a String message, or None."""
    if not isinstance(data, str):
        return None
    try:
        parsed = json.loads(data)
    except (ValueError, RecursionError):
        return None
    return parsed if isinstance(parsed, dict) else None


__all__ = ["MISSING", "OVERSIZED", "REAL", "RECENT_MS", "STATES", "Sample", "UNINITIALIZED",
           "UNTYPED", "attribute", "document", "float32", "read", "recent_ms", "same", "state"]
