# ROS 2 to FIWARE over DDS: experimental validation

What was tested, how, and what came out, when HARVEST's ROS 2 topics were connected to FIWARE
without a program in between: Orion-LD itself takes part in DDS. Everything here was measured on
2026-12-31 on one workstation, with the images named below, in Docker stacks made for the test.
The farm behind it is simulated; no real tractor, charger or meter was involved.

**In short**

- Values published by an independent ROS 2 program were read from Orion-LD, in order, zeros and
  repeated values included, while HARVEST's HTTP mirror was stopped.
- From publishing on ROS 2 to the broker's notification: median 1.0 ms, 95 % within 1.4 ms. From a
  write in the broker to the ROS 2 subscriber: median 0.6 ms, 95 % within 0.9 ms.
- Every message is stored once, or named as lost with its number. Short outages of the broker lose
  nothing; longer ones, and outages of the history collector, do ([Data loss](#8-what-can-be-lost)).
- In the other direction the broker keeps nothing. A command is lost for a receiver that is away, and for up
  to three seconds after a start also for one that everybody already sees. Repeated under its id it is
  carried out once ([the way back](#9-the-way-back-one-harmless-command)).
- This Orion-LD version ends with a crash when one notification grows above about 61.9 kB, and
  it replaces a single text above 65,465 characters by a remark. These are two separate limits,
  and neither belongs to DDS. HARVEST stays below both and reports what it had to hold back.
- Two more things to know about it: one subscriber that hangs stops everything the broker takes in over
  DDS, for up to 15 s; and a write over HTTP to a mapped attribute in the first milliseconds after a start
  ends it ([section 12](#12-more-about-this-broker-version)). HARVEST does neither by itself.

- Camera pictures never reach the broker. Isaac Sim publishes them on ROS 2 since Phase 4B; the broker
  asks for no picture, CameraInfo or transform, even when they are published on its own network
  ([section 11](#11-large-sensor-streams), measured on 2027-01-01).

The evidence behind the tables, as the tool wrote it, is in
[`evidence/dds-fiware-validation.json`](evidence/dds-fiware-validation.json); that of section 11 in
[`evidence/dds-pictures-4b.json`](evidence/dds-pictures-4b.json).

## 1. The architecture under test

```text
HARVEST's nodes (harvest_fleet_bridge, harvest_telemetry), or any ROS 2 program
    │  Fast DDS topics, with their type information
    ▼
Orion-LD, option "-wip dds" (its built-in DDS Enabler; the mapping file is generated)
    │  NGSI-LD attributes, notifications
    ▼
history collector ─► SQLite ─► /api/analytics ─► Analytics tab
```

No program reads ROS 2 in order to write to the broker. Beside this path the older HTTP mirror
goes on: it writes devices, tasks and real telemetry, on entities of its own
([ros2-integration.md](ros2-integration.md#two-ways-into-the-broker)).

**One writer per attribute.** The entities written over DDS have their own types (`RosGridTelemetry`,
`RosTractorTelemetry`, `RosChargerTelemetry`, `RosFarmTelemetry`, `RosFarmRun`, `RosFarmEvents`,
`RosSensorSet`). No HARVEST program writes them over HTTP. That is required by the broker and not
only tidy: it republishes **all** mapped attributes of an entity on ROS 2 as soon as any part of
that entity is written over HTTP.

**What goes to FIWARE and what does not.** The broker receives plain numbers, one numbered document
per device and second, farm days, events, and a description of each tractor's sensor streams (topic,
type, frame, rate, whether it is published, and for cameras size, field of view and mounting).
Poses at engine rate, transforms, paths and images stay on ROS 2. The mapping has an allowlist, so
topics that are not in it never reach the broker.

## 2. Environment

| Part | Version |
| --- | --- |
| Context broker | `fiware/orion-ld:1.13.0-PRE-1835`, digest `sha256:947f2ed731910ed46e52de9d85fd767b20cc60de8cfe5818a5e69f14423119ab`. It calls itself `orionld post-v1.12.0`, `orion 1.15.0-next`, and contains Fast DDS 3.3 |
| Broker options | `-dbhost mongodb -wip dds -mongocOnly -logLevel ERR -disableFileLog`, mapping mounted at `/root/.orionld` |
| ROS 2 | `eprosima/vulcanexus:jazzy-desktop`, digest `sha256:f81742b65a07217f2e6dd70963fcae4f82f3526585ec3b89969a4d8640ee63d9`: Vulcanexus 4.4.1, Fast DDS 3.4.2, `rmw_fastrtps_cpp`, Python 3.12.3 |
| Database of the broker | `mongo:7.0`, digest `sha256:8ecb514b00bdcc0bde67ef4e6c330385377a9dc68e24ee94e28c07c891647348` |
| Network | a private Docker bridge network, UDP only. No host network, no shared memory, no privileges |
| DDS domain | the stack's own `ROS_DOMAIN_ID`, a different one for each test (never 0) |
| Computer | x86-64, 24 cores, 62 GB, Linux 7.0, Docker 29.9.2, Compose 5.6.1 |

The architecture, the broker options and parts of the method come from HARMONY and WISEPACK. The
revisions, what was adapted and the licences are in
[`harvest_integrations/dds/NOTICE.md`](../harvest_integrations/dds/NOTICE.md).

## 3. How to repeat it

```bash
python3 scripts/validate_dds.py                       # every part, about 5 minutes
python3 scripts/validate_dds.py --parallel            # a stack for each part, about 2 minutes;
                                                      # latency alone, when the others have gone
python3 scripts/validate_dds.py native outage         # only some parts
python3 scripts/validate_dds.py pictures              # section 11 alone, about 40 s
python3 scripts/validate_dds.py --report result.json  # and keep the evidence
```

Every run is a Compose project of its own (`harvest-ddstest-…`) with its own network, volumes,
domain and ports on 127.0.0.1. It touches nothing else, starts no simulation engine, and removes
what it created. It needs the images of a HARVEST launch with ROS 2 (`--build` builds them).

"Independent program" below means [`tests/support/dds_node.py`](../tests/support/dds_node.py): a
ROS 2 node that imports nothing from HARVEST and runs in the plain Vulcanexus image.

## 4. The direct path

### 4.1 With the HTTP mirror stopped (part `native`)

Running: broker, database, farm-device simulator, HARVEST, history collector. Stopped: the HTTP
mirror (`fiware-sync`). Not running: any ROS 2 node of HARVEST.

| What was done | What was found |
| --- | --- |
| The independent program published 3.5, 0, 7.25, 7.25, 12, 0 and 0.1 as `Float32` on `/harvest/grid/draw_kw` | The same seven values, in this order, by `GET` from Orion-LD, and in the history |
| It published the tariff `valle`, then `punta`, as `String` | Both read from the broker |
| It published the seven values again as numbered observations | In the history with origin `dds`, the publisher's identity and the numbers 1 to 7 |
| The request that the chart makes (`/api/analytics/series`) | Returns the seven values unchanged and says `dds: 7` |
| The mirror's own entity `FarmEnergySystem` | Kept its old time stamp: nothing wrote it meanwhile |

What a `GET` returns for a mapped `Float32`, here 5.4 kW from HARVEST's own node:

```json
{"id": "urn:ngsi-ld:RosGridTelemetry:main", "type": "RosGridTelemetry",
 "drawKw": {"type": "Property",
            "value": {"data": 5.400000095},
            "instanceHandleId": {"type": "Property", "value": "0.0.0.0.0.0.0.0.0.0.0.0.0.0.0.0"},
            "participantId": {"type": "Property", "value": "01.0f.55.d3.35.00.c1.32.00.00.00.00"},
            "ddsDataType": {"type": "Property", "value": "std_msgs::msg::dds_::Float32_"},
            "publishedAt": {"type": "Property", "value": -389702965}}}
```

The number is in `value.data`, as in HARMONY. A `Float32` is written with ten digits, so 5.4 comes
out as 5.400000095. The history stores the shortest number that has the same 32 bits: 5.4.

### 4.2 With HARVEST's own node (part `harvest`)

| Checked | Result |
| --- | --- |
| Time from the start of the node to the first stored message | 5 s |
| Grid power in the broker, and on the farm's meter at the same moment; another program had published on that topic before | 5.40 kW and 5.40 kW |
| Publishers per mapped topic | exactly one on each of 16 topics (`harvest_fleet_bridge`); the three `sensors` topics have none until a simulation runs |
| HTTP mirror started as well: readings of the farm day taken from it | none of 1,792 |
| Readings stored twice | none |
| Messages lost | none of 245 |
| From reading the device to the history, n = 1,792 | median 11 ms, 95 % within 17 ms, at most 32 ms, while other test stacks ran |

When both paths are available, the history takes a run's readings from one of them. DDS has
precedence from its first message on, and the mirror does not take over by itself when DDS falls
silent: that is reported as a fault. Only a person switching ROS 2 off gives the readings back to
the mirror.

### 4.3 Type information (part `types`)

Orion-LD can only read a topic whose publisher announces the message's type over DDS. A publisher
without it was imitated by Fast DDS's own setting (`fastdds.type_propagation=disabled`):

- the publisher was found and matched,
- the attribute kept the value `"uninitialized"`,
- HARVEST's Diagnostics showed `no_type_information`, not a healthy link.

The Fast DDS of plain ROS 2 Jazzy (2.14) behaves the same towards this broker. This is why
HARVEST's ROS 2 image is based on Vulcanexus. An RMW setting alone does not show it.

Mapped attributes exist in the broker before anything was published, with the text
`"uninitialized"`. HARVEST never takes that for a value.

## 5. Latency and delivery

Measured by [`scripts/measure_dds_latency.py`](../scripts/measure_dds_latency.py): one process
publishes on ROS 2, receives the broker's notification, polls the broker and writes to it. All
times come from **one monotonic clock in that process**, so no clocks are compared. A message has
1,000 bytes; five warm-up messages are left out; n = 100 for each row.

| Way | Median | 95 % | Longest |
| --- | --- | --- | --- |
| ROS 2 → Orion-LD → notification received | 1.02 ms | 1.44 ms | 1.57 ms |
| ROS 2 → Orion-LD → readable by `GET` (asked every 5 ms) | 6.30 ms | 7.03 ms | 7.21 ms |
| `PATCH` in Orion-LD → ROS 2 subscriber | 0.62 ms | 0.87 ms | 1.08 ms |

The second row contains the waiting time between two polls. A burst of 500 numbered messages at
50 per second arrived complete, once each and in order.

These are times on one computer over loopback and a Docker bridge. They say nothing about a farm
network with radio links.

## 6. Identity: a message is not its time stamp

A time stamp cannot tell a repeated measurement from a repeated delivery. Two readings may carry
the same millisecond; one reading may be delivered twice after a restart. HARVEST's messages
therefore carry an identity that has nothing to do with time:

```text
(topic, stream, seq)      stream = this start of this publisher, seq = 1, 2, 3 ... without holes
```

| Case | Result |
| --- | --- |
| The same message delivered three times (part `faults`) | received 4, duplicates 2, stored once |
| Two equal values with different numbers (7.25, 7.25) | both stored |
| A number that never arrives | counted as missing and shown with its number |
| 33 messages delivered again after a broker restart (part `outage`) | none stored twice |

Plain `Float32` topics have no number. For them the history uses the publisher's DDS identity and
the broker's `publishedAt`, which has steps of 10 µs; it can store them, but it cannot know whether
one is missing. This is one reason why the numbered documents exist beside the plain values.

**The broker's own time stamps need care.** In a notification `publishedAt` counts steps of 10 µs
since 1970. In the answer to a `GET`, and in the first notification after a start of the broker, the same field
has only the lower 32 bits of the nanoseconds, which is no usable time. HARVEST recognises by them that a message
is the one it has already, and takes no new reading from it. HARVEST takes the time of a measurement from inside the message.

## 7. The two size limits of this broker

Both were found with this image only: `fiware/orion-ld:1.13.0-PRE-1835` (digest above). They are
separate, and only one of them is harmless. Part `sizes` finds them by halving, down to one byte. More
than twenty runs gave the same numbers.

| | What counts | Passes | One more | What happens then |
| --- | --- | --- | --- | --- |
| **One message** | the characters of a single text, sent over DDS or written over HTTP | 65,465 | 65,466 | The broker survives. It stores the words `too big string` in place of the text |
| **One notification** | the bytes of the whole JSON body that Orion-LD sends to a subscriber | 61,909, entity written over HTTP; 61,905, over DDS | 61,910; 61,906 | **The broker process ends** (exit code 139, a segmentation fault) |

A single text is therefore dangerous between the two limits, and only if somebody has subscribed to it.
Above the first limit it is lost but harmless: the notification carries the remark (306 bytes).

The second limit is reached in more ways than by a large message, because a notification holds
every attribute it was asked for, whichever of them changed:

- **Many small messages.** Three attributes with 15,000 characters each passed (a body of 47,140
  bytes); the fourth ended the broker. *
- **A small change of a large entity.** With one subscription to a whole entity of 101 kB, a change
  of four bytes in another attribute ended the broker (part `limits`).
- **Many entities at once, without any DDS.** A batch upsert of 127 entities (60,656 bytes in the
  notification) passed, 130 entities (about 62 kB) ended it. *
- **Escaping counts.** 60,040 characters that JSON writes as `\u…` sequences ended the broker. In
  a JSON document inside a string every quotation mark counts twice. *

Without a subscription, entities of 150 kB in several attributes were stored and read without trouble. *
The size of an **aggregate entity** by itself is therefore not limited in this range; what one
notification collects from it is.

\* Measured once by hand in stacks of the same kind; the tool does not repeat it. This holds for every *
in this document.

**A stored oversized message is a trap.** The broker writes the message to its database before it
sends the notification that ends it. After its restart it ends again as soon as it **finds a publisher on that
topic**, even one that sends nothing (part `limits`). So a small message cannot repair it: the broker is gone
before it arrives. Docker starts it again and again, each time after twice the wait, up to a minute.

| After the first crash | Further crashes |
| --- | --- |
| The publisher keeps running, reliable or best effort | 7 within 22 s, then ever more slowly (5 runs of 5) * |
| The publisher is removed | none (3 of 3) * |
| Then a new publisher on the topic that never sends anything | 5 within 8 s (3 of 3) * |
| Then a publisher on another topic | none (1 of 1) * |

What helps: first stop every publisher on that topic (for HARVEST's own nodes: "Disable ROS 2" in Diagnostics),
then delete the entity (`DELETE /ngsi-ld/v1/entities/<id>`, part `limits`) or overwrite the attribute over
HTTP with a small value (3 of 3) *. The next DDS message creates a deleted entity again.

**What passed once can still end it later.** When the broker starts and finds the publisher of a text it
holds, it notifies that text again, with one field more (`ddsTypeName`). The notification is then 67 to 69 bytes
longer. So the largest one that passed, 61,905 bytes, ends the broker at its **next start** (part `sizes`). Of
17 sizes tried, each with a reliable and a best-effort publisher, all up to 61,842 bytes survived a start,
and none from 61,845 *. With 69 bytes more, 61,840 is the largest one can count on. Anyone who sets a limit of
their own should leave a margin; HARVEST's is 56,000 bytes.

**The place of the crash.** The computer's kernel log names it. Every crash of this kind that it holds for
that day, more than 600, happened at the same instruction, `orionld` at file offset 0x43a885, writing to
address 0. Why it gets there was not investigated.

### What HARVEST does about it

| Measure | Value | Where |
| --- | --- | --- |
| Largest message a HARVEST node publishes on a mapped topic | 16,384 bytes, counted as the broker will write them | `dds/manifest.py`, `MAX_TEXT` |
| Largest sum of all attributes of one entity; the mapping generator refuses more | 56,000 bytes | `dds/manifest.py`, `MAX_ENTITY` |
| History subscriptions name single attributes, never a whole DDS entity | – | `analytics/collector.py` |
| One HTTP batch of the mirror | at most 40,000 bytes and 6 entities | `fiware/client.py`, `BATCH_BYTES`, `BATCH_ENTITIES` |
| One entity of the mirror; larger ones are refused and named | 56,000 bytes | `fiware/client.py`, `MAX_ENTITY_BYTES` |
| The broker is started again after a crash | `restart: on-failure` | `docker-compose.yml` |

HARVEST's real messages are far below: a grid observation has about 600 bytes, a tractor 1,000, a
charger 400, the farm 1,850, a run 1,600, an event 600 and a tractor's sensor description 2,800.

### What happens to an oversized reading

It is not cut, and it does not disappear without a word (part `faults`):

1. HARVEST's publisher holds the reading back and sends a notice under the reading's own number.
   Tested with a reading of 20,151 bytes: three messages received, none missing, one named as
   withheld, the two others stored.
2. The history keeps a gap with the reason `too_large`, the tractor and the sizes ("The publisher
   held back 20151 bytes; the broker takes 16384."). Diagnostics shows it for the stored run, and the alert
   rule for lost DDS messages counts it.
3. If a foreign program sends 70 kB, the broker's remark `too big string` is recognised, stored as
   a gap and not as a value, and the next message arrives as usual.

## 8. What can be lost

Part `outage`: 120 numbered messages, ten per second, while one side is away.

| Away | Publisher keeps | Stored | Lost | Delivered again | Reported as |
| --- | --- | --- | --- | --- | --- |
| Broker, 3.1 s | 120 messages | 120 | 0 | 33 | – |
| Broker, 4.7 s | 10 messages | 81 | 39 | 1 | "39 messages never arrived (number 33 to 71)." |
| History collector, 4.6 s | 120 messages | 75 | 45 | 0 | "45 messages never arrived (number 34 to 78)." |
| History collector hangs, 8.1 s | 120 messages | 120 | 0 | 0 | – |

What this means for a running farm:

| What fails | What is lost | Why |
| --- | --- | --- |
| Broker, for less than the publisher keeps: 120 messages per device, which is two minutes of readings; 500 events; 10 runs | nothing | The writers are reliable and transient-local: Fast DDS hands the kept messages to the broker when it is back |
| Broker, for longer | all but the newest 120 readings of each device | A bounded queue. The numbers show which are missing |
| History collector is stopped | readings during its absence | The broker keeps only the newest value of an attribute, and Orion-LD does not queue notifications |
| History collector, or any other subscriber, hangs | nothing for up to about 15 s, then readings until it is back | See below |
| ROS 2 node | readings during its absence, about 3 s: the launch file starts a node that crashed again | Nobody else publishes them. The HTTP mirror does not step in on its own |
| A message before the first one that ever arrived | cannot be noticed | There is no earlier number to compare with |
| Network between publisher and broker, plain `Float32` topics | possibly values | Only the newest one is kept, and they have no numbers |
| The ROS 2 receiver of a command, or it has just started | commands written meanwhile | The broker's writer keeps nothing for latecomers. No answer comes, and the sender has to repeat ([section 9](#9-the-way-back-one-harmless-command)) |

**A subscriber that hangs stops the broker's intake.** The collector's container was frozen, so that
connections to it were accepted and never answered. The broker waited 5 s for each notification, and
during that time it took in **nothing over DDS, not even topics that nobody had subscribed to**. HTTP requests
were answered within 2 ms all the while, so a health check over HTTP notices nothing. After three failures the
broker suspends the subscription and catches up.

| The collector hangs for | Sent | Lost |
| --- | --- | --- |
| 5 s, 8 s, 12 s (two runs each) * | 190, 220, 260 | none; everything arrived afterwards |
| 20 s (two runs) * | 340 | 197 |
| 25 s (two runs) * | 390 | 247 |

HARVEST's collector answers a notification before it stores anything, so a slow disk does not cause this. But
**any** subscriber can: with a foreign one that accepted connections and never answered, the healthy
collector got its messages up to 13.3 s late (3 runs of 3, nothing lost); with one that answered, within
6 ms *. A program that may be slow should answer first and work afterwards.

The same mechanism explains an exception. Usually everything is lost that is sent while the collector is
stopped, 43 to 46 messages in 4.5 s. In 2 of 107 runs it was a single one: the broker was still waiting for a
connection, had taken in nothing meanwhile, and delivered the rest, up to 5 s late, when the collector was
back. Do not count on it.

**Task events have a second way.** A task that starts and ends between two readings must not
depend on any of this. HARVEST writes each event to a durable outbox at its source; the mirror
delivers the outbox to the broker, repeats what was not confirmed, and the history stores each
event id once, whichever way it came first.

A gap in the readings stays a gap: lines in the charts are interrupted, energy is not integrated
across it, and the coverage of a day shows how much was really measured.

## 9. The way back: one harmless command

Part `command` writes into the broker and receives on ROS 2. The only thing that can be commanded
is a lamp that exists as a variable in the test's own node. The two topics are mapped only in the
test stack; HARVEST's real command path (`FarmCommand`, over HTTP) was not used.

| Checked | Result |
| --- | --- |
| `PATCH` of the attribute with `{"data": …}` | one message on ROS 2, carried out, answered under the command's id after 6.6 ms |
| The same `PATCH` three times more | delivered three times, switched once in all |
| The command signed anew, with a new time, under the **same id** | not carried out again: the id decides, not the time |
| The same id with another action | refused, `id_used_before` |
| Without a valid signature | refused, `not_authorized` |
| Older than 30 s | refused, `expired` |
| Broker restarted | nothing is delivered again |
| Written while the receiver is away | published once, and not delivered when the receiver is back |

The broker checks nobody's rights, and it may deliver a command more than once or not at all. All of it has
to be settled by the two ends, as here: the receiver checks the signature and remembers the ids, the sender
repeats a command **under the same id** until it has the answer. A `PATCH` with a plain value instead of
`{"data": …}` does not reach ROS 2.

**Across a restart of the receiver** (Phase 4B, [stored run](evidence/dds-command-validation-4b.json), 18 of
18 checks, 31 December 2026). In Phase 4A the receiver remembered its ids in memory. After a restart it
refused the old envelope (`issued_before_start`) but carried out the same id when it was signed anew: the
promise "an id is carried out once" ended with the process. Now the receiver keeps what it did in a small
file (`HARVEST_DDS_SANDBOX_LEDGER`), and the sender writes one unchanged envelope until it is answered.

| Checked | Result |
| --- | --- |
| The answer says whether the record outlives the node | `durable: true`, and from when it can vouch (`vouches_from`) |
| Node restarted; the envelope of before, and the same id signed anew | `duplicate` twice, with the time it was carried out; the lamp of the new node switched 0 times |
| The command it missed while it was away, written again **unchanged** | `executed` once, then `duplicate`: a node that knows what it did knows what it did not |
| First delivery lost; the sender writes the same envelope once a second | `executed` after 4 writes and 3.1 s, switched once |
| A node **without** a ledger file, restarted | `indeterminate`, `issued_before_start`: neither carried out nor called new |
| A ledger that was just created | vouches 5 s after its start, the tolerance for the two clocks; an existing one at once |
| The farm's own `FarmCommand` | never written |

`indeterminate` is an answer of its own: the sender's program ends with 2, not with 0 or 1, and whoever
sent the command decides. What is not promised: a ledger remembers the last 1,000 commands, and a **new**
envelope under an id older than that is a new command.

### Seen is not yet reached (part `reach`)

In one run of this proof the first command was lost, although the receiver had been listed on the topic for
a second. So the broker was started again many times, something was written into it every 50 ms, and the
time was taken until each receiver heard the first of it (36 runs of the part, nine stacks at a time):

| Receiver | n | Within 0.5 s | Later |
| --- | --- | --- | --- |
| Was there before; time since the broker answers again | 216 | 202 | 14, after 0.9 to 3.1 s |
| Starts together with the broker; time since its own start | 324 | 298 | 26, after 1.8 to 2.8 s |

Part `command` therefore begins by repeating an order that is refused, until it is heard; in the stored run that
took 2.8 s. From its first message on no receiver missed one. While it waits, nothing is reported: the broker accepts
the `PATCH`, other programs see the receiver, and the command is gone. Three seconds is the interval in
which Fast DDS announces itself again; that this is the cause is an interpretation, not a measurement.

The other direction is not affected: HARVEST's publishers keep their messages and hand them over once the
broker is found.

## 10. Faults

| Fault | Result |
| --- | --- |
| Publisher stops, broker keeps running | `stale` after 13 s. The broker still shows the last value; the history gets no new readings |
| Publisher returns | recorded again 2.0 s after its first message; nothing else was restarted |
| Publisher in another DDS domain | 0 subscribers matched, state stays `stale` |
| Publisher that offers a weaker QoS than the first one on that topic did | 0 subscribers matched, the broker keeps the old value ([section 12](#12-more-about-this-broker-version)) |
| Broker answers, but without its DDS module or with another mapping | reported as `dds_not_enabled` or `mapping_differs` |
| Broker restarts | The publishers hand over what they kept ([section 8](#8-what-can-be-lost)). It notifies the old values once more; they are recognised and not stored again. Commands may be lost for up to three seconds ([section 9](#9-the-way-back-one-harmless-command)) |
| A subscriber at the broker hangs | Nothing comes in over DDS for up to 15 s ([section 8](#8-what-can-be-lost)) |

Diagnostics shows five links: broker, mapping, types, samples, history. Each has its own evidence;
none is inferred from the one before it.

## 11. Large sensor streams

A camera picture is 921,600 bytes (640 × 480, `rgb8`). One of them in a notification would be fifteen
times the size at which this broker version ends ([section 7](#7-the-two-size-limits-of-this-broker)),
so pictures must not get near it. Three things keep them away, and the third is measured:

1. **The mapping is a closed list.** The broker's DDS configuration is written from
   [`manifest.py`](../harvest_integrations/dds/manifest.py), and its allowlist holds the mapped topics
   only. Without an allowlist the broker would collect every topic it sees in an entity
   `urn:ngsi-ld:dds:default`.
2. **A name rule.** A mapping whose topic name says that it is a raw sensor stream (`image_raw`,
   `camera_info`, `tf`, `points`, …) is refused when the configuration is written
   (`tests/test_dds_farm.py`).
3. **The broker does not ask** (part `pictures`). In DDS a publisher sends to whoever subscribed. An
   independent program publishes a camera the way Isaac Sim does – `image_raw`, `camera_info` and
   `/tf` with one stamp – **on the broker's own network and domain**, and counts its subscribers after
   every message:

| Check | Result |
| --- | --- |
| The broker's list of DDS topics (`GET /ngsi-ld/ex/v1/dds/topics`) names no picture, CameraInfo or transform | 21 topics, none of them |
| Control: the same program is asked for a topic that is mapped (`/harvest/grid/pv_kw`) | 1 subscriber: the broker |
| 40 pictures of 144 bytes with CameraInfo and `/tf`, 8 s | 0 subscribers on each of the three topics |
| 40 pictures of the real size, 921,600 bytes | 0 subscribers; nothing is sent to anybody |
| The broker's entities before and after | 35 and 35; 22,659 and 22,967 bytes in all, no entity grew by 4 kB |
| The broker's list of DDS topics afterwards | unchanged |
| The broker | kept running |

The small pictures come first on purpose: had the broker asked for them, the run would have ended
there, before a picture of a size that could harm it was sent.

In a HARVEST launch the pictures are not even on that network: Isaac Sim's own ROS 2 node publishes them
on the computer's loopback, the broker listens on the stack's Docker network
([Camera images](ros2-integration.md#camera-images-isaac-sim)). With a real Isaac Sim session and six
cameras publishing, the broker's topic list was the same 19 topics as before, and the largest of its 81
entities had 4,107 bytes: the description of a tractor's sensors, which says `publishing` instead of
carrying a picture.

An earlier measurement (2026-12-31): 640 × 480 pictures at about 18 a second beside the mapped topics;
the subscriber received 393 of 393, the broker took no part (0.08 % CPU, 23 MiB).

## 12. More about this broker version

Observed on the same image, each worth knowing before relying on it:

- **The first publisher on a topic decides who is heard on it.** The broker's reader copies that
  publisher's QoS and keeps it until the broker restarts. A later publisher that offers less is not
  matched, and nothing reports it. After a reliable one, a best-effort `Float32` publisher was never
  heard, although `ros2 topic info` listed both sides; after a restart of the broker it was.
  HARVEST's plain numbers were best effort at first. They are reliable and transient local now, like
  everything else that is mapped, so they are heard whoever came before.
- **It accepts HTTP before its DDS module is ready.** A write over HTTP to a *mapped* attribute in that moment
  ends the broker, at another place than the size limit: in `libddsenabler.so.1` at offset 0x11f00, reading
  address 0x278, always the same (more than 110 crashes in the kernel log of that day).

  | First write after a start | Starts | Crashes |
  | --- | --- | --- |
  | Mapped attribute, by a client in the same network that waits for the broker (part `early`) | 60 | 60 |
  | The same with an attribute that is not mapped | 60 | 0 |
  | Mapped, sent when the first request was answered | 72 | 2 * |
  | Mapped, sent 5 to 250 ms after that | 432 | 0 * |

  Neither `/version` nor the list of topics says when it is safe. Docker starts the broker again, and the
  repeated write was accepted every time, after 3 s at the latest. So: wait a moment after a start, and repeat
  what was not answered. HARVEST's programs never write mapped attributes over HTTP. It
  concerns whoever builds commands on [the way back](#9-the-way-back-one-harmless-command).
- `Int64` is cut to 32 bits. 1798710276605123456 arrived as 1927584640. HARVEST does not map it.
- An attribute named `status` is never filled from DDS.
- `-logLevel ERROR`, as the help text names it, is refused; `ERR` is accepted. With the default
  level the broker wrote 73 MB in 28 minutes to a file inside its container.
- A database name (`-db`) longer than ten characters ends the broker at its start.
- A subscription is paused after three failed deliveries and stays paused until it is activated
  again. The history collector does that. An answer `200` without a `Content-Length` counts as failed;
  `204` does not. HARVEST's receiver for `FarmCommand` answered `200`, so its subscription was paused
  after three commands and only polling was left. It answers `204` now.
- `GET /ngsi-ld/ex/v1/dds/topics` returns the mapping the broker has really loaded; without the DDS
  module it answers 501.
- For ROS 2 the broker is a bare DDS participant with a reader **and a writer** on every mapped topic.
  A check for "exactly one publisher" has to leave it out.

## 13. Limits of this validation

- One computer, one broker version, one database version. Other versions may have other limits.
- One subscriber and one publisher per topic; no load test with many farms.
- Latency was measured without packet loss and without load from other programs.
- The time from a device to the history compares clocks of two containers on one computer, which is
  one kernel clock. On separate computers it would contain their difference.
- The absence of a second publisher rests on discovery at the time of the check. DDS has no
  access control here: whoever is on the same network and domain can publish.
- The two crashes were observed from outside, by exit code and kernel log. The sources of Orion-LD were not
  examined, and its developers have not been told yet.
- Measurements marked with * were made once by hand, in stacks of the same kind; the tool does not repeat them.
