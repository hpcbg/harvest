"""Which link between ROS 2 and the history works, each on evidence of its own.

    broker     it answers
    mapping    it has loaded the mapping this installation generated
    types      the publishers it found announce their message types
    samples    a message came in over DDS, and how long ago
    history    the collector has stored one

A later link is never inferred from an earlier one: a broker that answers says
nothing about its mapping, a mapped attribute exists before anything was
published, and a value may be from yesterday.  So "uninitialized" is no sample,
and the age of one is known in two ways only: from the time inside the message,
or because this program saw it replace another (:class:`Memory`).

Nor is one PART taken for the whole.  The newest message on any topic says
nothing about the others, a plain value that was stored says nothing about the
farm day, and a subscription that delivers says nothing about the one beside
it.  So the history is asked three things of its own (``recorder``): when a
reading of the FARM DAY was last stored, how far it is behind the broker on
each topic (:func:`behind`), and which of the two forms it is no longer told of
and has to read back.  Messages that arrive and are stored, but not all of them
or not the way they should be, are ``degraded``, which is neither ``recorded``
nor ``not_recorded``.

Standard library only.
"""
from __future__ import annotations

import time
from typing import Any, Dict, List, Optional, Tuple

from ..fiware.client import ContextBrokerClient, ContextBrokerError
from . import manifest, mapping, observations, values

SCHEMA = "harvest-dds-health/1"
LINKS = ("broker", "mapping", "types", "samples", "history")
STATES = ("off", "broker_unreachable", "dds_not_enabled", "mapping_differs", "no_sample",
          "no_type_information", "stale", "arriving", "not_recorded", "degraded", "recorded")
#: Readings are published every second, a run every ten, a description every thirty.
FRESH_S = {manifest.OBSERVATION: 6.0, manifest.RUN: 25.0, manifest.SENSORS: 75.0}
PLAIN_FRESH_S, RECORDED_S = 12.0, 12.0
#: A form the broker does not notify of is read back instead.  For a moment
#: that is how every collector starts; for longer than this it is a finding.
READ_BACK_S = 12.0
#: The collector's account is a few seconds old, and so many messages of a
#: topic may be newer than it without anything being wrong.
_BEHIND_SLACK = 2
_FORM_WORDS = {"documents": "the documents", "values": "the plain values"}
#: Something is published every second, and the run every ten seconds: with no
#: message at all for longer than this, none arrive.
ALIVE_S = 12.0

_MESSAGES = {
    "off": "ROS 2 is switched off. HARVEST's HTTP mirror supplies the data.",
    "broker_unreachable": "The context broker does not answer.",
    "dds_not_enabled": "This context broker runs without its DDS module.",
    "mapping_differs": "The context broker has loaded another topic mapping than this farm needs.",
    "no_sample": "The broker is ready. No message has arrived over DDS yet.",
    "no_type_information": "Publishers were found, but they do not announce their message types, "
                           "so the broker cannot read them.",
    "stale": "Messages arrived over DDS before and do not arrive now.",
    "arriving": "Messages arrive in the context broker over DDS.",
    "not_recorded": "Messages arrive in the context broker, but the history does not store them.",
    "degraded": "Messages arrive over DDS and the history stores them, but not all of them the "
                "way it should.",
    "recorded": "Messages go from ROS 2 over DDS into the context broker and into the history.",
}
_ACTIONS = {
    "broker_unreachable": "Read its log: ./run_harvest_dashboard.sh logs orion",
    "dds_not_enabled": "Start HARVEST with ./run_harvest_dashboard.sh; an Orion-LD started by "
                       "other means needs -wip dds and the generated mapping.",
    "mapping_differs": "Start HARVEST again: the mapping is generated from the configuration, and "
                       "the broker reads it only when it starts.",
    "no_sample": "Publisher and broker need the same ROS_DOMAIN_ID and network "
                 "(docs/ros2-integration.md).",
    "no_type_information": "Publish from Vulcanexus Jazzy; plain ROS 2 Jazzy does not announce "
                           "types (docs/ros2-integration.md).",
    "stale": "Check that the publisher is running and uses the broker's ROS_DOMAIN_ID.",
    "not_recorded": "Read the collector's log: ./run_harvest_dashboard.sh logs history",
    "degraded": "Read the logs of the collector and the broker (./run_harvest_dashboard.sh logs "
                "history, logs orion). Diagnostics, Communication, lists what was lost.",
}


# --------------------------------------------------------------------------- #
#  The mapping the broker really uses
# --------------------------------------------------------------------------- #
def loaded_mapping(broker_url: str, timeout_s: float = 3.0) -> Tuple[str, Dict[str, Any]]:
    """``(state, topics)``: ``loaded``, ``dds_not_enabled`` or ``unreachable``."""
    return _loaded(ContextBrokerClient(broker_url, timeout_s=timeout_s))


def _loaded(broker: ContextBrokerClient) -> Tuple[str, Dict[str, Any]]:
    try:
        topics = broker.dds_topics()
    except ContextBrokerError:
        return "unreachable", {}
    return ("dds_not_enabled", {}) if topics is None else ("loaded", topics)


def compare(expected: Dict[str, Any], loaded: Tuple[str, Dict[str, Any]]) -> Tuple[str, str]:
    """``("ok" | "differs" | "dds_not_enabled" | "unreachable", explanation)``"""
    state, topics = loaded
    if state != "loaded":
        return state, ("The broker does not answer." if state == "unreachable"
                       else "The broker runs without -wip dds.")
    if topics == expected:
        return "ok", f"{len(topics)} topics, digest {mapping.digest(topics)}"
    missing = sorted(set(expected) - set(topics))
    extra = sorted(set(topics) - set(expected))
    moved = sorted(name for name in set(topics) & set(expected) if topics[name] != expected[name])
    parts = [f"{word} {len(names)} ({', '.join(names[:3])}{', ...' if len(names) > 3 else ''})"
             for word, names in (("missing", missing), ("unexpected", extra), ("different", moved))
             if names]
    return "differs", "; ".join(parts)


# --------------------------------------------------------------------------- #
#  What the attributes hold
# --------------------------------------------------------------------------- #
class Memory:
    """When each topic last held something new, as far as anybody looked.

    The broker cannot tell the age of a plain value (``values.py``).  Seeing
    another message than last time proves that one came in between.
    """

    def __init__(self) -> None:
        self._seen: Dict[str, Tuple[Dict[str, Any], int, Optional[int]]] = {}

    def look(self, topic: str, found: Dict[str, Any], sample: values.Sample, now_ms: int
             ) -> Optional[int]:
        """The message's time, at worst the time of the look before it; None
        when it was already there at the first look."""
        before = self._seen.get(topic)
        if before is None:
            came = sample.published_ms
        elif values.same(found, before[0]):
            came = before[2]
        elif now_ms - before[1] <= values.RECENT_MS:
            came = sample.published_ms or values.recent_ms(sample.low, now_ms)
        else:
            came = sample.published_ms or before[1]
        self._seen[topic] = (found, now_ms, came)
        return came


def rows_of(entities: List[Dict[str, Any]], topics: Dict[str, Any], now_ms: int,
            memory: Optional[Memory] = None) -> List[Dict[str, Any]]:
    """One row per mapped topic: its attribute's state, and its newest message."""
    memory = memory if memory is not None else Memory()
    by_id = {str(e.get("id")): e for e in entities if isinstance(e, dict)}
    out = []
    for name, target in topics.items():
        entry = manifest.BY_ATTRIBUTE.get((target["entityType"], target["attribute"]))
        found = values.attribute(by_id.get(target["entityId"]), target["attribute"])
        row: Dict[str, Any] = {
            "topic": "/" + name[3:], "entity": target["entityId"], "attribute": target["attribute"],
            "content": entry.content if entry else None, "state": values.state(found),
            "published_ms": None, "age_s": None}
        sample = values.read(found)
        if sample is not None:
            row["participant"] = sample.participant
            came = memory.look(name, found, sample, now_ms)
            document = values.document(sample.data)
            if document is None:
                row["value"] = sample.data if not isinstance(sample.data, str) else sample.data[:80]
            else:
                sent = document.get("sent_at")
                if isinstance(sent, (int, float)) and not isinstance(sent, bool):
                    came = int(sent * 1000)
                row.update({k: document[k] for k in ("schema", "stream", "seq", "run_id")
                            if isinstance(document.get(k), (str, int))})
                row["bytes"] = observations.wire_bytes(sample.data)
                if isinstance(document.get("withheld"), dict):
                    row["withheld"] = True
            if came is not None:
                row.update(published_ms=came, age_s=round(max(0, now_ms - came) / 1000.0, 1))
        out.append(row)
    return out


def _fresh(row: Dict[str, Any]) -> bool:
    limit = FRESH_S.get(row["content"], PLAIN_FRESH_S)
    return row["state"] == values.REAL and row["age_s"] is not None and row["age_s"] <= limit


def behind(rows: List[Dict[str, Any]], recorder: Optional[Dict[str, Any]], now_ms: int
           ) -> List[Dict[str, Any]]:
    """The topics on which the history lags the broker, each on its own.

    For every topic of numbered documents that holds a current message, the
    collector's account of the SAME publisher is compared with it: the time of
    the newest message it has (both are the publisher's ``sent_at``, so no two
    clocks meet), and how many numbers lie between.  The account is a few
    seconds old; that age, and the messages it allows for, are no lag.

    A topic of which the collector has nothing yet, or has another publisher's
    messages, is not judged here: lost messages and second publishers are
    counted where they happen.
    """
    if not isinstance(recorder, dict):
        return []
    known = {(t.get("topic"), t.get("stream")): t for t in recorder.get("topics") or ()
             if isinstance(t, dict)}
    told = recorder.get("updated_ms")
    age_s = max(0.0, now_ms - told) / 1000.0 if _is_number(told) else 0.0
    out: List[Dict[str, Any]] = []
    for row in rows:
        if row["content"] not in (manifest.OBSERVATION, manifest.RUN) or not _fresh(row):
            continue
        have = known.get((row["topic"], row.get("stream")))
        if have is None or not _is_number(have.get("last_ms")) \
                or not _is_number(have.get("last_seq")) or not _is_number(row.get("seq")):
            continue
        late = (row["published_ms"] - have["last_ms"]) / 1000.0 - age_s
        numbers = row["seq"] - have["last_seq"]
        if late > RECORDED_S and numbers > _BEHIND_SLACK + age_s:
            out.append({"topic": row["topic"], "behind_s": round(late, 1), "seq": row["seq"],
                        "stored_seq": have["last_seq"]})
    return out


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _read_back(recorder: Dict[str, Any], now_ms: int) -> List[str]:
    """The forms the broker has not notified the collector of for a while."""
    out = []
    for name in _FORM_WORDS:
        form = (recorder.get("forms") or {}).get(name)
        since = form.get("polling_since_ms") if isinstance(form, dict) else None
        if isinstance(form, dict) and form.get("mode") == "polling" and _is_number(since) \
                and now_ms - since >= READ_BACK_S * 1000:
            out.append(name)
    return out


def document(broker: ContextBrokerClient, expected: Dict[str, Any], *,
             wanted: Optional[bool] = None, stopped_ms: Optional[int] = None,
             recorder: Optional[Dict[str, Any]] = None, memory: Optional[Memory] = None,
             now_ms: Optional[int] = None) -> Dict[str, Any]:
    """The chain as it stands.

    ``expected``: ``mapping.topics_of(...)``.  ``wanted``: whether ROS 2 is
    switched on (None: not known).  ``stopped_ms``: since when HARVEST's node is
    known to have stopped; what it sent before says nothing about now.  ``recorder``: the ``dds`` part of the history
    collector's status, or None when it does not report.  ``memory``: kept by the
    caller from one look to the next.
    """
    now_ms = int(time.time() * 1000) if now_ms is None else now_ms
    links = {name: {"name": name, "ok": None, "detail": "not known"} for name in LINKS}
    rows: List[Dict[str, Any]] = []

    def say(name: str, ok: Optional[bool], detail: str) -> None:
        links[name].update(ok=ok, detail=detail)

    loaded = _loaded(broker)
    reachable = loaded[0] != "unreachable"
    say("broker", reachable, "answers" if reachable else "does not answer")
    verdict, detail = compare(expected, loaded)
    if reachable:
        say("mapping", verdict == "ok", detail)
    newest: Optional[int] = None
    if reachable and loaded[1]:
        kinds = sorted({t["entityType"] for t in loaded[1].values()})
        try:
            rows = rows_of(broker.query_entities(",".join(kinds)), loaded[1], now_ms, memory)
        except ContextBrokerError:
            say("broker", False, "does not answer")
            verdict = "unreachable"
    readings = [r for r in rows if r["content"] in (manifest.OBSERVATION, manifest.RUN)
                or "." in str(r["content"])]
    untyped = [r["topic"] for r in rows if r["state"] == values.UNTYPED]
    oversized = [r["topic"] for r in rows if r["state"] == values.OVERSIZED]
    real = [r for r in rows if r["state"] == values.REAL]
    if rows:
        say("types", False if untyped else True if real or oversized else None,
            f"no type information for {len(untyped)}: {', '.join(untyped[:3])}" if untyped
            else "announced" if real or oversized else "no publisher found yet")
        newest = max((r["published_ms"] for r in real if r["published_ms"]), default=None)
        fresh = [r for r in readings if _fresh(r)]
        age = None if newest is None else max(0, now_ms - newest) / 1000.0
        alive = bool(fresh) and age is not None and age <= ALIVE_S \
            and (stopped_ms is None or newest > stopped_ms + 1000)
        undated = sum(r["state"] == values.REAL and r["age_s"] is None for r in readings)
        say("samples", alive if real else None,
            f"{len(fresh)} of {len(readings)} topics have a current message"
            + (f", {undated} more hold one of unknown age" if undated else "") if alive
            else f"the newest is {_words(age)} old" if newest is not None
            else "values are there, of unknown age" if real else "none received")
        if oversized:
            say("samples", False, "a message was too large for the broker and is lost: "
                                  + ", ".join(oversized[:3]))
    lagging: List[Dict[str, Any]] = []
    concerns: List[str] = []
    if recorder is not None:
        # The farm day, if one is being made of documents: what was stored of
        # anything else (plain values, kept as a recording of their own) is
        # not a reading of it.
        day = next((run for run in recorder.get("runs") or () if isinstance(run, dict)
                    and run.get("form") == "documents"), None)
        kept = recorder.get("stored_ms") if day is None else day.get("stored_ms")
        old, heard = (None if at is None else max(0, now_ms - at) / 1000.0
                      for at in (kept, recorder.get("received_ms")))
        of_the_day = " of the farm day" if day is not None else ""
        idle = heard is not None and heard <= RECORDED_S and not recorder.get("recording")
        if old is not None and old <= RECORDED_S:
            say("history", True, f"last stored {_words(old)} ago")
        elif idle:
            say("history", None, "messages arrive; no farm day is running, so there is nothing to store")
        else:
            say("history", False if links["samples"]["ok"] else None,
                f"nothing{of_the_day} stored yet" if old is None
                else f"last reading{of_the_day} stored {_words(old)} ago")
        lagging = behind(rows, recorder, now_ms)
        if lagging:
            worst = max(lagging, key=lambda row: row["behind_s"])
            concerns.append(
                f"the history is behind on {len(lagging)} of {len(readings)} topics "
                f"({', '.join(row['topic'] for row in lagging[:3])}"
                f"{', ...' if len(lagging) > 3 else ''}), by up to {_words(worst['behind_s'])}")
        for name in _read_back(recorder, now_ms):
            concerns.append(f"the broker does not notify the history of {_FORM_WORDS[name]}, "
                            "which are read back from it instead")

    if verdict == "unreachable":
        state = "broker_unreachable"
    elif verdict == "dds_not_enabled":
        state = "dds_not_enabled"
    elif wanted is False and not links["samples"]["ok"]:
        state = "off"
    elif verdict == "differs":
        state = "mapping_differs"
    elif links["samples"]["ok"]:
        state = {True: "recorded", False: "not_recorded"}.get(links["history"]["ok"], "arriving")
        if concerns and state != "not_recorded":
            state = "degraded"
            links["history"]["detail"] += "; " + "; ".join(concerns)
    elif untyped and not real:
        state = "no_type_information"
    else:
        state = "stale" if real or oversized else "no_sample"
    message = _MESSAGES[state]
    if state == "degraded":
        text = "; ".join(concerns)
        message = f"{message} {text[0].upper()}{text[1:]}."
    return {
        "schema": SCHEMA, "state": state, "message": message,
        "next_action": _ACTIONS.get(state), "links": [links[name] for name in LINKS],
        "newest_ms": newest, "digest": mapping.digest(loaded[1]) if loaded[1] else None,
        "topics": rows, "behind": lagging, "concerns": concerns if state == "degraded" else [],
        "recorder": recorder}


def _words(seconds: Optional[float]) -> str:
    if seconds is None:
        return "?"
    for size, word in ((86400.0, "days"), (3600.0, "h"), (60.0, "min")):
        if seconds >= 2 * size:
            return f"{seconds / size:.0f} {word}"
    return f"{seconds:.0f} s"


__all__ = ["FRESH_S", "LINKS", "Memory", "READ_BACK_S", "SCHEMA", "STATES", "behind", "compare",
           "document", "loaded_mapping", "rows_of"]
