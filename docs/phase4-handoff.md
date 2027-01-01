# Phase 4 handoff: Analytics, ROS 2 and FIWARE

As of 2026-12-31, branch `feature/ros2-fiware-analytics`.

- **Sections 1 to 16** are the record of Phase 4A, committed as `705bb04`. Where a later change made a
  statement wrong, a note says so.
- **[Section 17](#17-phase-4a1-batteries-that-react-farm-events-apart-from-technical-ones)** is
  Phase 4A.1, the follow-up on top of that commit (committed as `d94fb3a`).
- **Sections 18 to 20** are Phase 4B, on top of `d94fb3a`: the independent review (18), simulated
  tractor operations (19), camera pictures on ROS 2, RViz2, rosbag2 and monitoring (20). They are in
  the working tree, **not committed and not staged**.

This document is for whoever continues. It says what exists, why it is built that way, what was
measured, what is still wrong, and what comes next. Details that have a manual of their own are linked:

| Topic | Document |
| --- | --- |
| The Analytics tab, formulas, alert rules, API, storage, recovery | [analytics.md](analytics.md) |
| ROS 2: switch, topics, frames, clocks, mapping, visibility | [ros2-integration.md](ros2-integration.md) |
| Experiments on ROS 2 → DDS → Orion-LD: delivery, latency, limits, losses | [dds-fiware-experimental-validation.md](dds-fiware-experimental-validation.md) |
| Case study: a tractor that never finished its day | [case-study-tractor3-stall.md](case-study-tractor3-stall.md) |
| What was taken over from HARMONY and WISEPACK, with revisions and licence | [`harvest_integrations/dds/NOTICE.md`](../harvest_integrations/dds/NOTICE.md) |

1. [Where it stands](#1-where-it-stands)
2. [See it yourself](#2-see-it-yourself)
3. [Architecture](#3-architecture)
4. [Decisions and their reasons](#4-decisions-and-their-reasons)
5. [What was asked, and what there is](#5-what-was-asked-and-what-there-is)
6. [History database](#6-history-database)
7. [API and data contracts](#7-api-and-data-contracts)
8. [ROS 2 and DDS](#8-ros-2-and-dds)
9. [Measurements](#9-measurements)
10. [The Tractor 3 stall](#10-the-tractor-3-stall)
11. [Tests](#11-tests)
12. [Screenshots](#12-screenshots)
13. [Files](#13-files)
14. [Limits and open defects](#14-limits-and-open-defects)
15. [Next: Phase 4B](#15-next-phase-4b)
16. [Advice for the next agent](#16-advice-for-the-next-agent)
17. [Phase 4A.1: batteries that react, farm events apart from technical ones](#17-phase-4a1-batteries-that-react-farm-events-apart-from-technical-ones)
18. [Phase 4B, part 1: the independent review](#18-phase-4b-part-1-the-independent-review)
19. [Phase 4B, part 2: simulated tractor operations](#19-phase-4b-part-2-simulated-tractor-operations)
20. [Phase 4B, part 3: camera pictures on ROS 2, RViz2 and rosbag2, monitoring](#20-phase-4b-part-3-camera-pictures-on-ros-2-rviz2-and-rosbag2-monitoring)

## 1. Where it stands

Phase 4A is implemented and was run end to end with all three engines, Isaac Sim 6.0.1 included.

| | Result |
| --- | --- |
| Unit, integration and browser tests | 1,262 in 57 modules: all passed, 1 skipped (before Phase 4: 796, the same one skipped) |
| ROS 2 → FIWARE over DDS, real broker, isolated stacks | 84 of 84 checks |
| `validate_harvest_stack.sh`, mode `isaac-demo` with the mission replay | 29 passed, 0 failed, 0 skipped |
| `validate_harvest_stack.sh`, normal mode with Lightweight CPU | 20 passed, 0 failed, 2 skipped (no replay, no Isaac) |
| Full farm days through the real broker | Lightweight, MuJoCo and Isaac Sim: 6 of 6 tasks each, at least 99.8 % of the day observed |
| ROS 2 publish → notification from Orion-LD | median 1.02 ms, 95 % within 1.44 ms |

**Know this before you rely on it**

- Everything ran with simulated farms and one replayed real recording. No tractor, charger or meter
  was connected.
- The tested broker version ends with a crash when one notification grows above about 61.9 kB. HARVEST
  stays below that and says what it had to hold back ([section 9](#9-measurements)).
- Everything the broker takes in over DDS stops for up to 15 s when **one** subscriber hangs, whoever it is.
  And a write over HTTP to a mapped attribute in the first milliseconds after a start ends the broker. HARVEST
  causes neither, a new program next to it can ([section 16](#16-advice-for-the-next-agent)).
- When the broker is away longer than the publishers keep their messages, or when the history service
  is down, readings are lost. The loss is counted, shown and never filled in.
- Neither the broker nor DDS checks who writes. Both are therefore open to this computer only.
- Camera images are not on ROS 2 yet. *Since Phase 4B Isaac Sim publishes its front and rear cameras
  on its own ROS 2 network, on demand ([section 20](#camera-pictures-on-ros-2-isaac-sim)).*

**From when is history available?** From the first start of this version on your computer; nothing
earlier exists. Diagnostics shows that moment ("History since"). The history of the test
stack began on 2026-12-31 at 08:32:41 UTC with the first event and at 08:48:38 UTC with the first
reading. It was deleted with that stack.

## 2. See it yourself

```bash
./run_harvest_dashboard.sh
```

1. **Live Farm**: choose *Lightweight CPU* and *Pilot 6 · grid*, click **Start simulation**. A farm day
   takes 24 minutes.
2. **Analytics**: the running day is already selected. Click a tractor, drag to zoom, click an alert.
3. **Diagnostics**: "ROS 2" with its switch, and "ROS 2 to FIWARE" with the state of each link.
4. Stop HARVEST, start it again: the day is still under **Run**. **Compare** puts two days side by side.

The first start builds `harvest:ros2-vulcanexus`. If the base image `eprosima/vulcanexus:jazzy-desktop`
is not on the computer, ROS 2 stays off until somebody switches it on (about 1.5 GB to download).

| Command | Shows | Takes |
| --- | --- | --- |
| `python3 scripts/validate_dds.py --parallel` | ROS 2 and FIWARE talk directly, with every fault and limit | 2 min |
| `.venv/bin/python scripts/reproduce_tractor3_stall.py` | the stall, its cause and its detection | 0.5 min |
| `.venv/bin/python -m unittest tests.test_fault_demonstration` | a charger fault, a broker outage and silent devices in one day, one alert each | seconds |
| `./validate_harvest_stack.sh` | the running stack, end to end. Sends test commands to its simulated devices | 1 min |

## 3. Architecture

### Before Phase 4

Nothing was DDS-native. Orion-LD ran with `-mongocOnly` alone and no mapping, the ROS 2 image was plain
Jazzy, and every value in the broker came from the HTTP mirror `fiware-sync`. The ROS nodes existed only
in `full` mode and with Isaac Sim. The broker kept the newest value; nothing kept a history.

### Now

```text
 devices (Modbus, OPC-UA), scheduler, engine (Lightweight | MuJoCo | Isaac Sim)
                                │
                     HARVEST (server.py) ── keeps the run's identity and an outbox of task events
                    │                      │
      HARVEST's own API, read only         │ HARVEST's own API
                    ▼                      ▼
     ROS 2 nodes (Vulcanexus Jazzy)     fiware-sync (HTTP mirror)
          │            │                   │  NGSI-LD upserts, entities of its own
          │            └─ odom, tf, joints, path, battery ──► any ROS 2 program (never the broker)
          │ Fast DDS: numbers, numbered documents
          ▼                                ▼
     ┌─────────────────── Orion-LD, with its own DDS module ───────────────────┐
     └───────────────┬────────────────────────────────────────┬────────────────┘
        notifications│                 read back every 30 s   │
                     ▼                                        │
              history service (one writer) ◄──────────────────┘
                     │ SQLite (WAL), rules, summaries
                     ▼
        /api/analytics/* in server.py (read only) ──► Analytics tab
```

Between a published DDS message and its attribute in the broker there is no HARVEST program and no
HTTP. Before that point there is: the ROS nodes are the producers' adapter and read HARVEST's API,
because scheduler, devices and engines know no ROS.

| Service (Compose) | Network, port | Does | May write |
| --- | --- | --- | --- |
| `harvest` | project; dashboard on port 8765, in the normal mode for this computer only | API, scheduler, run identity, event outbox (volume `harvest_state`), reads the history | fleet, tasks |
| `orion` | project; 127.0.0.1:1026 | context broker, takes part in DDS | its database |
| `mongodb` | project, no port | database of the broker | – |
| `dds-mapping` | none | writes the broker's mapping before the broker starts, then ends | volume `harvest_orionld` |
| `fiware-sync` | project | HTTP mirror; the way of commands from the broker (`FarmCommand`) | broker; fleet commands, as before |
| `history` | project, port 8767 inside only | receives notifications, writes the history, judges the rules | volume `harvest_history` |
| `ros2-telemetry` | project | nodes `harvest_fleet_bridge`, `harvest_telemetry`, `harvest_ros_probe`; with every engine; the switch in Diagnostics starts and stops it | ROS 2 topics; its state to Diagnostics |
| `ros2-bridge-isaac` | host, loopback only | Isaac Sim's goals and poses; starts with Isaac | ROS 2 topics; fleet commands, as in earlier releases |
| `ros2-bridge` | project | mode `full` only, in place of `ros2-telemetry`: the same nodes, and `/harvest/fleet/command` is heard | ROS 2 topics; fleet commands, as in earlier releases |
| `farm-sim` | project | the simulated meter, chargers, tractors and loads, over Modbus and OPC-UA | its own registers |
| `isaac-sim-stub` | host, loopback only | mode `isaac-demo` only: stands in for Isaac Sim, without a GPU | ROS 2 topics |

### One writer for each value

- Entities written over DDS have types of their own (`Ros…`). No HARVEST program writes them over HTTP.
- `ros2-telemetry` (in mode `full`: `ros2-bridge`) is the only publisher of a mapped topic;
  `ros2-bridge-isaac` publishes none of them.
  A probe counts publishers, and a second one is reported.
- The same meter reaches the broker on both ways, in two entities. The history takes a run's readings
  from **one** of them: DDS from its first message on, otherwise HTTP. It records which, and why.
- If DDS falls silent, that is a fault and is reported as one. HTTP takes over only if somebody
  switches ROS 2 off.

## 4. Decisions and their reasons

| Decision | Reason |
| --- | --- |
| One SQLite file with one writing process | Orion-LD's temporal option needs a PostgreSQL that this deployment does not have; one workstation does not need another database server |
| Run identity is made by HARVEST and travels with every reading | Tractor names and dates repeat. A history that infers the run from them mixes days |
| Task events are numbered at the source and kept in a durable outbox | The mirror samples every 2 s, in which two farm minutes pass. A short task would be missed |
| Numbered documents (`observation`) beside plain numbers on ROS 2 | A plain `Float32` says neither when it was measured, nor which day it belongs to, nor whether one is missing |
| A message is identified by (topic, stream, seq), never by its time | Two readings can share a time stamp, one reading can arrive twice |
| Separate entities for DDS | The broker republishes **all** mapped attributes of an entity as soon as any part of it is written over HTTP |
| Private Docker network and UDP for ROS 2, instead of the host network of HARMONY and WISEPACK | The broker and the nodes find each other there, and nobody else does |
| Mapped topics are reliable and transient local | The broker's reader copies the QoS of the first publisher and hears nobody who offers less |
| A rule answers yes, no or "cannot be judged" | Missing data must open no alert and close none |
| Silence on a shared path never counts against what lies behind it | Otherwise one broker outage alarms every tractor |
| A comparison gives a verdict only under listed conditions | A day must not win by doing less work or by starting with full batteries. The first version did that |
| The day is closed by the recorder, not by the scheduler | A stuck tractor must not keep the record open, and nothing may intervene on the farm |
| New runs wait up to 5 s before their first readings are stored | Until then it is not known whether DDS or HTTP will tell the day; before this, every run was "mixed" |

## 5. What was asked, and what there is

| Asked | State | Where |
| --- | --- | --- |
| Persistent history from Orion-LD data | done | `analytics/collector.py`, `ingest.py`, `dds_intake.py`, `store.py` |
| Time stamps, run identity, data quality | done | `runs.py`, `ingest.py`, `origins.py` |
| Analytics API: filter, aggregate, thin out, export | done | `analytics/http.py`, `queries.py` |
| Analytics tab: live, history, comparison, tractors, battery, energy, solar, chargers, activity, tasks, export, data quality (since 4A.1 in Diagnostics) | done | `web/analytics.js`, `dashboard.html` |
| ROS 2 with all three engines, switch, telemetry, diagnostics in the browser | done | `control/ros.py`, `harvest_ros/`, `ros_health.py` |
| Configurable alerts, extensible framework | done, 17 rules (18 since 4A.1) | `analytics/rules.py` |
| Direct ROS 2 → DDS → Orion-LD, as in HARMONY and WISEPACK | done | `harvest_integrations/dds/`, `docker-compose.yml` |
| The same without the HTTP mirror, and a harmless command back | shown | `scripts/validate_dds.py`, parts `native`, `command` |
| Compact sensor description in FIWARE, large streams on ROS 2 only | done | `dds/describe.py` (`RosSensorSet`) |
| Size limits of message and entity, oversized readings | measured, guarded, reported | [validation, section 7](dds-fiware-experimental-validation.md#7-the-two-size-limits-of-this-broker) |
| Command deduplication by a stable id | shown, and corrected for `FarmCommand` | section 9 of the same; `fiware/sync.py` |
| Broker restart, recovery, data loss | measured | sections 8 and 10 of the same |
| The stall as a reproducible case study | done | [case study](case-study-tractor3-stall.md) |
| A stuck tractor cannot keep a farm day open | done | `runs.py`; [section 10](#10-the-tractor-3-stall) |
| Camera frames, RViz2, rosbag2, full TF validation, statistical anomalies, independent review | deferred to 4B by the assignment | [section 15](#15-next-phase-4b) |
| Collision avoidance, deadlock recovery | not touched, as asked | – |

What the brief's list of anomalies became:

| Brief | Rules |
| --- | --- |
| Telemetry stale or frozen | `telemetry.stale`, `telemetry.frozen` |
| Charging without delivery | `charging.no_delivery` |
| Battery inconsistency | `battery.inconsistent`, `battery.constant` |
| Grid or profile violation | `grid.over_cap`, `grid.offgrid_import` |
| Tractor stalled | `tractor.stalled` |
| Task or charger conflict | `task.missed`, `assignment.conflict`, `charger.occupancy` |
| ROS or FIWARE degradation | `fiware.degraded`, `history.dropped`, `events.lost`, `dds.interrupted`, `dds.messages`, `ros.degraded` |

Limits, exclusions and settings of each: [rule catalogue](analytics.md#rule-catalogue).

## 6. History database

`/var/lib/harvest-history/history.sqlite3` in the volume `harvest_history`. WAL mode, one writing
process (the collector); `server.py` reads through connections that cannot write. The definition is in
[`store.py`](../harvest_integrations/analytics/store.py), `MIGRATIONS`.

| Table | One row is | Key |
| --- | --- | --- |
| `meta` | a setting of this installation: schema version, `history_started_ms`, heartbeat, the key notifications must carry | `key` |
| `runs` | a farm day of a session, or a recording: source, farm, engine, configuration, begin, end, outcome, `closed_reason`, `continues`, `unfinished` | `run_pk`, `run_id` unique |
| `series` | one metric of one asset in one run | `series_id`; (run, metric, asset) unique |
| `samples` | one reading: observation time in ms, farm minute, value, quality, delay | (`series_id`, `ms`, `source`, `seq`) |
| `labels` | a word that a state metric can take; `samples.value` holds its number | `label_id` |
| `sources` | a ROS 2 publisher on a topic: first and last number, received, duplicates, missing, withheld | (`topic`, `stream`) unique |
| `origins` | from when a group of readings is taken from DDS or HTTP, and why | (run, asset, family, since) |
| `events` | a task or run event, once, whichever way it came first | `event_id` |
| `streams` | an event outbox: what was delivered, what is lost | `stream_id` |
| `gaps` | a stretch without data, with scope, asset and reason | `gap_id` |
| `alerts` | an episode: rule and version, asset, begin, last, `detected_ms`, evidence, limits, state | `alert_id` |
| `summaries`, `segments` | the figures of a closed run, and of the parts of a running one | run (and begin) |
| `rollups` | 15 farm minutes of a series: count, lowest, highest, first, last, integral, observed time | (`series_id`, `bucket`) |

- `quality` is a sum: 1 arrived late, 2 read back from the broker, 4 from the closing record.
  0 is an ordinary reading. `source` 0 means HTTP.
- **Migrations** run at the start of the collector, each in one transaction: 1 runs, series, samples,
  events, gaps; 2 alerts, summaries, segments, rollups; 3 sources, origins, unfinished days, time of
  detection, and `samples` with a key per message. Number 3 was tried on a copy of a real test history:
  251,833 readings before and after, the same sum, 0.11 s. A file from a newer version is refused, not
  touched.
- **A new migration** is appended to `MIGRATIONS`. Never change one that exists.
- **Summaries** are recomputed when `SUMMARY_VERSION` (5) in `summary.py` rises, as long as the single
  readings are still there.
- About 35 bytes per reading, rollups included: 5 MB for a farm day over DDS, 3 MB over HTTP.
  Retention: readings 14 days, summaries 365 days, at most 2 GB
  ([settings, backup, deletion](analytics.md#storage-retention-backup-deletion)).

## 7. API and data contracts

`GET /api/analytics/{runs,summary,series,events,alerts,compare,catalog,health,export}`, schema
`harvest-analytics/1`, same origin, read only. Parameters: [analytics.md](analytics.md#api).
Errors: 400 `bad_query`, 404 for an unknown run, 413 for an export that is too large, 503 without a
history.

**Changed since `fd8a4b4`. All HTTP and NGSI-LD changes are additions unless noted.**

| Contract | Change |
| --- | --- |
| `GET /api/runs/live` (`harvest-run/1`) | new: the running day, the last closed one, motion, events not yet delivered |
| `GET /api/fleet/snapshot` | additional `observed` (when each device was read, whether it answered) and `run` |
| `GET /api/diagnostics`, `/api/integrations/status`, `/api/simulator/status` | additional `ros`; the first also `dds` |
| `POST /api/simulator/ros` `{"enabled": true}` | new; same rules as starting a simulator: operator, same origin, CSRF token |
| Controller socket | additional operation `ros` |
| Existing entities | additional `runId`, `reachable`, `rosTelemetry`; `FarmSimulation` exists for every engine, before only for Isaac Sim |
| `observedAt` in existing entities | **changed meaning**: when the device was read. Before, when the mirror ran |
| New entities over HTTP | `FarmRun`, `FarmEvent`, `FarmEventStream`, `TractorMotion`, `IntegrationHealth` |
| New entities over DDS | `RosGridTelemetry`, `RosTractorTelemetry`, `RosChargerTelemetry`, `RosFarmTelemetry`, `RosFarmRun`, `RosFarmEvents`, `RosSensorSet` |
| `FarmCommand` | **stricter**: a nonce is carried out once, the last 256 are remembered. Before, only an immediate repetition was recognised |
| `Float32` topics | **changed QoS**: reliable, transient local instead of best effort, volatile. Every earlier subscriber still matches |
| Port of Orion-LD | **changed**: 127.0.0.1 in every mode. `ORION_BIND_ADDRESS=0.0.0.0` restores the earlier behaviour |
| ROS 2 channel of Isaac Sim | **changed**: loopback in every mode. `HARVEST_DDS_SCOPE=lan` restores it |
| ROS image | `harvest:ros2` → `harvest:ros2-vulcanexus`. The old image is no longer used |
| Launcher | additional `HARVEST_ROS=auto\|on\|off`, `ros <ros2 arguments>`, `clean --history`. `clean` keeps the history |
| `config.yaml` | additional section `analytics`; may be left out |

## 8. ROS 2 and DDS

Topics, types, rates, stamps, frames, signs and QoS: [ros2-integration.md](ros2-integration.md#topics).
In short:

- `/harvest/fleet/…`, `/harvest/grid/…` and `/harvest/tractors/<id>/soc_pct` keep names and types.
- New per tractor: `odom`, `battery_state`, `joint_states`, `path`, `diagnostics`, `sensors`,
  `observation`, and `/tf`. All stamps are real time; there is no `/clock`.
- 19 topics are mapped into the broker for three tractors and two chargers. The list is
  [`dds/manifest.py`](../harvest_integrations/dds/manifest.py); nodes, mapping, history and tests use it.
  `python3 -m harvest_integrations.dds show` prints it.
- The mapping is generated for the active farm and the stack's own `ROS_DOMAIN_ID` (42 unless set).
  Tests used 60 to 99.
- `python3 -m harvest_integrations.dds health` tells which link works: broker, mapping, types,
  samples, history. Each has evidence of its own.

| Image | Digest |
| --- | --- |
| `fiware/orion-ld:1.13.0-PRE-1835`, options `-wip dds -mongocOnly -logLevel ERR -disableFileLog` | `sha256:947f2ed731910ed46e52de9d85fd767b20cc60de8cfe5818a5e69f14423119ab` |
| `eprosima/vulcanexus:jazzy-desktop` (Vulcanexus 4.4.1, Fast DDS 3.4.2) | `sha256:f81742b65a07217f2e6dd70963fcae4f82f3526585ec3b89969a4d8640ee63d9` |
| `mongo:7.0` | `sha256:8ecb514b00bdcc0bde67ef4e6c330385377a9dc68e24ee94e28c07c891647348` |

What the broker holds during a day with Isaac Sim, read directly from it (shortened):

```json
{"id": "urn:ngsi-ld:RosTractorTelemetry:tractor_3", "type": "RosTractorTelemetry",
 "observation": {"type": "Property", "value": {"data":
   "{\"schema\":\"harvest-observation/1\",\"stream\":\"646ce3ab…\",\"seq\":941,\"sent_at\":1798722834.777,
     \"run_id\":\"3b3c2438-…\",\"farm_min\":608.0,\"readings\":[{\"asset\":\"tractor_3\",
     \"observed_at\":1798722834.774,\"metrics\":{\"tractor.soc_pct\":30.0,\"tractor.energy_kwh\":13.2,…}}]}"},
   "ddsDataType": {"type": "Property", "value": "std_msgs::msg::dds_::String_"}}}
```

## 9. Measurements

One workstation (24 cores, 62 GB, RTX 4090), everything on it. Method, tables and limits of the DDS part:
[dds-fiware-experimental-validation.md](dds-fiware-experimental-validation.md); its raw evidence is in
[`evidence/dds-fiware-validation.json`](evidence/dds-fiware-validation.json).

### ROS 2 ↔ FIWARE

| | |
| --- | --- |
| ROS 2 → notification from Orion-LD, n = 100, one monotonic clock | median 1.02 ms, 95 % 1.44 ms, longest 1.57 ms |
| ROS 2 → readable by `GET` (asked every 5 ms), n = 100 | 6.30, 7.03, 7.21 ms |
| `PATCH` in Orion-LD → ROS 2 subscriber, n = 100 | 0.62, 0.87, 1.08 ms |
| 500 messages at 50 per second | 500 arrived, once each, in order |
| HARVEST's own node, device read → history, n = 1,792 | median 11 ms, 95 % 17 ms, longest 32 ms |
| The same node's messages | 245 received, 0 missing, 0 stored twice; one publisher on each topic |
| Broker away 3.1 s, publisher keeps 120 | 120 of 120 stored, 33 delivered again, none stored twice |
| Broker away 4.7 s, publisher keeps 10 | 81 stored, 39 lost and named |
| History service away 4.6 s | 75 stored, 45 lost and named |
| History service hangs for 8 s / 20 s | nothing lost / 197 of 340 lost and named |
| One text | 65,465 characters pass, one more and it is replaced by `too big string` |
| One notification | 61,905 bytes pass, one more ends the broker (exit code 139). Written over HTTP, without any DDS: 61,909. To survive the broker's next start as well: 61,840 |
| Harmless command: written into the broker, carried out on ROS 2, answered | 6.6 ms; carried out once, however often it was repeated |
| A receiver that starts together with the broker hears it | within 0.5 s in 298 of 324 cases, otherwise after 1.8 to 2.8 s. What was written before is lost for it |

### Farm days (`pilot6_grid`)

| Engine | Way | Tasks | Observed | Import, peak | Warnings |
| --- | --- | --- | --- | --- | --- |
| Lightweight | HTTP | 6 of 6 | 99.8 % | 116.9 kWh, 10.5 kW | none |
| Lightweight | DDS | 6 of 6 | 99.9 % | 116.8 kWh, 10.5 kW | none |
| MuJoCo | DDS | 6 of 6 | 99.8 % | 116.8 kWh, 10.5 kW | none |
| Isaac Sim 6.0.1, headless | DDS | 6 of 6 | 99.9 % | 63.5 kWh, 5.4 kW (nobody was sent to charge) | none |

The first two days had the same plan; one was told over HTTP, the other over DDS: 19.48 and 19.47 kWh per
task. Notes, which are no warnings: every one of these days says that the battery level stands still during
work, because the simulated devices had no consumption before Phase 4A.1. The days with Lightweight over DDS
and with MuJoCo also note twice that a charger still reported a tractor that had driven away
(`charger.occupancy`).

With Isaac Sim, for three tractors together: `odom` 13.8, `/tf` 14, `joint_states` 4.6 and
`battery_state` 2.8 messages per second. The node missed 389 of 10,125 engine reports, because it asks
ten times a second instead of being told.

### Cost

| | With history and ROS 2 | Without |
| --- | --- | --- |
| CPU of all services, MuJoCo day, 2 × 120 s each | 23.7 and 25.6 % of one core | 15.3 and 15.5 % |
| Memory of all services | 671 MiB (history 42, ROS 2 209) | 424 MiB |
| Engine reports per second; speed of the simulation | 4.98; 0.9995 to 1.0005 of real time | the same |

| API request, 27 runs stored (47 MB), n = 40 | Median | 95 % |
| --- | --- | --- |
| Figures of a finished day / of the running one | 1.2 / 5.8 ms | 2.3 / 9.3 ms |
| Power chart of a whole day | 7.7 ms | 10.0 ms |
| Three batteries, whole day | 8.1 ms | 16.3 ms |
| Comparison of two days | 1.4 ms | 2.9 ms |

From notification to stored reading: median 9 ms, longest 28 ms. Motion is 2 to 100 ms old when a ROS 2
subscriber gets it (median 41 ms).

### Recovery

| Event | Afterwards |
| --- | --- |
| One ROS 2 node killed / all three | delivering all the time / again after 6.4 s; at most 3.3 s without a reading |
| ROS 2 switched off and on during a day | "disabled" after 1.1 s, delivering after 6.1 s; same session, same run |
| Engine changed with ROS 2 on | new run in the history 16 s after the click, no reading lost, still one publisher per topic |
| HARVEST, history and mirror restarted under a running Isaac Sim | all recover; the day so far is closed as `service_stopped`, the rest is a run of its own |
| Any number of restarts | exactly three history subscriptions and one for commands |

## 10. The Tractor 3 stall

Found by the monitoring during an ordinary test day; nothing was injected. Tractor 3 stood at a charger,
was given a task with a trailer and could not couple it there, because the trailer would have overlapped
the charger's cabinet by up to 0.8 m. Nothing makes a tractor drive away first, so it stood until the
end.

| | |
| --- | --- |
| Noticed after | 45.2 to 46.5 s in six live repeats (median 46.3 s), limit 45 s |
| Why 45 s | on 24 simulated days a tractor that was fine never stood longer than 16 s, a stuck one stood 42 s or more |
| Work | 5 of 6 tasks. The sixth is neither done nor missed |
| The end of the day before | never: the scheduler waited for the last task |
| Now | at midnight if the work in hand has stood still for 60 farm minutes, otherwise as soon as it has, at the latest 360 minutes after midnight: the day is closed as `work_unfinished`, outcome partial. The open tasks are listed with their progress. The next run says which one it continues |

The farm itself is not touched: the tractor still stands there, and the scheduler still waits for it.
The cause was left as it is, on request. Evidence:
[`evidence/tractor3-stall.json`](evidence/tractor3-stall.json),
[`evidence/standstills.json`](evidence/standstills.json); test: `tests/test_case_tractor3_stall.py`.

## 11. Tests

```bash
.venv/bin/python -m unittest discover -s tests              # everything; the browser tests need Playwright
python3 scripts/validate_dds.py --parallel                  # needs Docker and the two images
./validate_harvest_stack.sh                                 # a running stack
```

1,262 tests: 813 in the 39 modules that existed (796 before) and 449 in 18 new ones. The one that is
skipped, `test_canopy_clearance`, wants MuJoCo in the same Python. The complete run was repeated after
the last change of code.

**Real integration, on running stacks of their own:** Orion-LD, MongoDB, Vulcanexus, the device
simulator over Modbus and OPC-UA, all three engines, Chromium. One reading was followed from the meter
through the broker's answer and the history row to the API: 5.4 kW, observed at 08:32:57.203 UTC,
identical at each step.

**Fixtures, marked as such:** `tests/support/history.py` and `dds.py` (invented farm days for rules,
arithmetic and pages), `fake_orion.py` (behaviour measured on the real broker), `faulty_farm.py` and
`tests/fixtures/faulty_farm.yaml` (a charger that fails; farm name "TEST FIXTURE"),
`virtual_farm.py` (the real parts with a clock of its own).

**Not tested:** real tractors, chargers or meters; more than one computer; more than three tractors and
two chargers with the real broker; uninterrupted operation for more than a few hours; Windows and macOS.

## 12. Screenshots

| Picture | Shows |
| --- | --- |
| [`images/analytics-farm-day.png`](../images/analytics-farm-day.png) | the Analytics tab with a finished day (also in the README; renewed in 4A.1) |
| [`media/analytics/tractor3-stall-closed-day.jpg`](media/analytics/tractor3-stall-closed-day.jpg) | the stalled day as it was closed |
| [`media/analytics/compare-two-days.jpg`](media/analytics/compare-two-days.jpg) | a comparison without a verdict, with the reasons |
| [`media/analytics/test-fixture-charger-fault.jpg`](media/analytics/test-fixture-charger-fault.jpg) | **simulated fault**: the charger of the test fixture |

The three pictures in `media/analytics/` show the page as it was in Phase 4A, with farm events and technical
ones in one list. Pictures of both states: [section 17](#before-and-after).

## 13. Files

### New

| Files | Purpose |
| --- | --- |
| `harvest_integrations/analytics/` | `catalog` which attributes are kept, `collector` the service, `ingest` and `dds_intake` from entities to rows, `origins` one way per reading, `store` database, `kpis` arithmetic, `summary` figures of a run, `rules` alerts, `queries` and `http` the API, `settings` |
| `harvest_integrations/dds/` | `manifest` topic ↔ attribute, `mapping` generator, `farm` what the node says, `observations` message format and identity, `values` reading what the broker holds, `health` the five links, `describe` sensors, `sandbox` harmless command, `NOTICE.md` |
| `harvest_integrations/{runs,motion,ros_health}.py`, `control/ros.py` | run identity and outbox; odometer and activity; the ROS 2 verdict; the switch |
| `ros2_ws/src/harvest_ros/harvest_ros/{telemetry,telemetry_core,probe,sandbox,repo}.py` | nodes, and their decisions without ROS |
| `web/analytics.js` | the tab |
| `scripts/{validate_dds,measure_dds_latency,reproduce_tractor3_stall,measure_standstills}.py` | proof, latency, case study, calibration |
| `docker/fastdds/`, `docker/ros2-entry.sh`, `examples/ros2_subscriber.py` | who sees Isaac's topics; container start; a program of your own |
| `docs/` | the documents above, `evidence/`, `media/analytics/` |
| `tests/` | 18 modules, 6 helpers, 2 fixtures |

### Changed

| Files | Change |
| --- | --- |
| `server.py` | `/api/runs/live`, `/api/analytics/*`, `/api/simulator/ros`, `ros` and `dds` in Diagnostics |
| `dashboard.html`, `web/farmview.js` | Analytics tab, ROS 2 and DDS in Diagnostics, links; the farm map goes on after a restart of the server |
| `harvest_integrations/tasks.py`, `runtime.py`, `codec.py`, `harvest_control/interface.py` | tell the recorder about days and tasks; what kind of source a farm is; `observed` |
| `harvest_integrations/fiware/{client,entities,sync}.py` | new entities, bounded batches, delivery of events, commands executed once |
| `harvest_integrations/devices/{fleet_backend,opcua_io}.py` | a silent device server delays nobody; a refused connection leaks nothing |
| `harvest_integrations/control/*`, `diagnostics.py` | the ROS 2 switch; a stopped Isaac Sim is inactive, not failed |
| `harvest_integrations/telemetry/service.py`, `simulators/{mujoco_backend,runner}.py`, `simulators/isaac/{stub.py,README.md}` | a replay is a run of its own; what a tractor touches is reported |
| `ros2_ws/…/{bridge,isaac_bridge,topics,qos}.py`, `bridge.launch.py`, `package.xml`, `setup.py` | documents for the broker, a read-only form, new topics |
| `docker-compose.yml`, `docker/Dockerfile.ros2`, `run_harvest_dashboard.sh`, `scripts/run_isaac_sim.sh` | services, volumes, Vulcanexus, visibility, launcher commands |
| `scripts/validate_stack.py`, `config.yaml`, `.gitignore`, other tests and documents | four more stack checks, settings, database files are ignored |

## 14. Limits and open defects

**Limits by design** are listed in the manuals: [Analytics](analytics.md#limits),
[ROS 2](ros2-integration.md#what-is-not-published), [validation](dds-fiware-experimental-validation.md#13-limits-of-this-validation).
The ones that decide most:

- Between two readings (1 s over DDS, 2 s over HTTP) up to two farm minutes pass. Task events are exact.
- **Batteries.** In Phase 4A driving and work drew nothing from a simulated battery. Since 4A.1 they do, as
  an estimate from configured values ([section 17](#limits-of-this-phase)). Energy per hectare or per task is
  still not given: no engine models soil, implement or load.
- ROS 2 topics of HARVEST are on the project's Docker network, Isaac Sim's on the host's loopback. A
  program sees the one or the other.
- The broker keeps only the newest value of an attribute. A broker with a stored text above its limit ends
  again as soon as it finds a publisher on that topic. HARVEST's nodes send nothing that large; a foreign
  program in the same network can. Repair: "Disable ROS 2" in Diagnostics, delete the entity, enable it again.

**Defects found in existing code and fixed**

- `/api/fleet/snapshot` waited more than 60 s when a device server hung, and with it scheduler and page.
- The OPC-UA client left a thread and sockets behind at every refused connection.
- The mirror answered notifications in a way that Orion-LD counts as failed; the subscription for
  `FarmCommand` was paused after three commands, and only polling was left.
- A farm day with one stuck tractor never ended.
- Diagnostics called an Isaac Sim that somebody had stopped "failed".
- The farm map stood still after a restart of the server under a running engine.
- The broker wrote 73 MB of log in 28 minutes into its container.

**Known and left alone**

| Defect | Effect |
| --- | --- |
| Trailers are coupled where the tractor stands | the stall of [section 10](#10-the-tractor-3-stall) |
| The engine starts a few seconds before the simulated devices are reset | the first seconds of a day show yesterday's values; a charging request sent then is lost |
| The tasks of `pilot6_*` have fixed dates (2026-06-01) | on every later day all tasks are overdue at once |
| A server restarted under a running engine starts at 2026-06-01 again | the rest of the day is a run of its own with that label |
| "Run another farm day" directly after a start | leaves a run of zero length |
| The answer to `restart-day` shows `engine_error` for a moment | cosmetic (`control/manager.py`) |
| A `FarmCommand` without a nonce | was carried out again every 2 s while it stood in the broker. Refused since Phase 4B ([section 18](#one-command-one-effect)) |
| Isaac Sim's ROS 2 channel stays after Isaac has stopped | until another engine starts or HARVEST stops. It accepts fleet commands from this computer |
| On the `default` farm, tractors in MuJoCo block each other or stand at a charger's cabinet | tasks stay undone; the monitoring reports it. The way into and out of a charging bay was mended in Phase 4B and measured on the Pilot 6 farm ([section 19](#the-charging-bays-in-mujoco)); nothing coordinates traffic yet |

## 15. Next: Phase 4B

*Items 1 to 4 were done in Phase 4B, see
[section 20](#20-phase-4b-part-3-camera-pictures-on-ros-2-rviz2-and-rosbag2-monitoring); item 6 in
[section 18](#18-phase-4b-part-1-the-independent-review). Items 5 and 7 are open.*

In the order I would take them.

1. **Camera images on ROS 2.** Isaac Sim already renders real frames without a browser:
   `simulators/isaac/onboard.py`, `request()` and `frames()`, used by the data-set recorder. What is missing
   is a publisher for `camera/{front,rear}/image_raw` and `camera_info`. Render only while somebody
   subscribes; stamp with the physics step; take the calibration from `farm/sensors.py`. First decide on
   which network: Isaac's ROS 2 is on the host's loopback, all other topics are on the project's network.
   The CPU engines have no renderer; their cameras stay "not published". Then change the state in
   `dds/describe.py`. Images must never be mapped into the broker.
2. **TF and calibration.** `map → <id>/odom → base_link, trailer_link` exists; signs of a left turn and of
   the hitch are tested without ROS. Missing: camera and optical frames, and a check against Isaac Sim's own
   poses at the same step.
3. **RViz2 and rosbag2.** Both are in the image already. Record `odom`, `/tf`, `/tf_static`, `joint_states`,
   `battery_state` and `path`. **Play a recording only in another domain**: in the stack's own domain the
   broker would take in its mapped topics as if they were live.
4. **Statistical deviations.** Subclass `Rule` with `method = "statistical"`; the page shows such alerts
   apart. Compare equal with equal: engine, `config_hash`, source and activity. Median and median absolute
   deviation need a least number of readings, a rule for zero deviation, and no readings beside gaps.
   Good first candidates: power of a delivering charger, travel time per metre, time from assignment to
   start, delay of messages. The battery only with real tractors: a simulated one follows a formula, so a
   deviation would show an error in the formula, not in a battery.
5. **Commands through the broker**, only if they are wanted: `dds/sandbox.py` has the pattern (signature, id,
   answer). The sender must repeat a command under the same id until it is answered, because the broker keeps
   none for a receiver it has not found. Today's `FarmCommand` goes another way and is not concerned.
6. **Independent review.** Worth a second pair of eyes: two ways into the broker side by side
   (`origins.py`, `dds_intake.py`), the size of `rules.py` and `server.py`, polling of the engine's state by
   the ROS node, everything on `FarmCommand`.
7. **Before anything but this computer is involved:** DDS security, a login in front of the broker, and
   alert limits from a real tractor.

For the project to decide: whether to report the two crashes to the developers of Orion-LD and its DDS
Enabler. `python3 scripts/validate_dds.py sizes early` reproduces both; the places from the kernel log are in the
[validation document](dds-fiware-experimental-validation.md#12-more-about-this-broker-version).

Phase 5, as agreed: general README, animated pictures, promotional material, release.

## 16. Advice for the next agent

**Work beside the user's stack, never in it.** Set all of these before any launcher or Compose command.
`clean` and `stop` act on whatever project the environment names, and without these on the user's own.

```bash
export COMPOSE_PROJECT_NAME=harvest-mine HARVEST_PORT=28765 ORION_PORT=21026 ROS_DOMAIN_ID=77
export HARVEST_APP_IMAGE=harvest-mine:app HARVEST_ROS_IMAGE=harvest-mine:ros2
export HARVEST_CONTROL_DIR=/tmp/mine/control HARVEST_ISAAC_RUN_DIR=/tmp/mine/run
export HARVEST_ISAAC_PREVIEW_DIR=/tmp/mine/preview HARVEST_MUJOCO_AUTOSETUP=0 HARVEST_NO_BROWSER=1
export HARVEST_ISAAC_SIGNAL_PORT=49177 HARVEST_ISAAC_STREAM_PORT=47977 PYTHONDONTWRITEBYTECODE=1
```

**What applies a change**

- The repository is mounted into the containers. `docker restart <project>-<service>-1` is enough for
  code; a change of `docker-compose.yml` needs `docker compose … up -d <service>`; one of `control/` needs
  the launcher's `stop` and a new start. Restarting `harvest` ends the running day.
- A farm day is 24 minutes. `tests/support/virtual_farm.py` plays one in seconds, with the real parts.

**Orion-LD, this version**

- Answer notifications with 204. A 200 without `Content-Length` counts as failed, and three failures pause
  the subscription.
- A `GET` with a `Content-Type` is answered 400. `-logLevel` takes `ERR`, not `ERROR`. A database name has at
  most ten characters. An attribute named `status` is never filled over DDS.
- The first publisher on a topic decides which QoS the broker asks for, until the broker restarts.
- One subscriber that hangs stops the whole intake over DDS: 5 s per notification, up to three times. Answer a
  notification first and work afterwards. `/version` answers all the while and proves nothing.
- Do not write mapped attributes over HTTP right after a start. Wait a second, and repeat what got no answer.
- A receiver that everybody sees may still be unheard for three seconds after a start.
- `publishedAt` is usable in notifications only. In a `GET`, and in the first notification after a start of the
  broker, it is cut to 32 bits.
- Mapped attributes exist with the value `"uninitialized"` before anything was published.
- To see what it really loaded: `GET /ngsi-ld/ex/v1/dds/topics`.

**Docker and DDS**

- `docker events --since` remembers 256 events of **all** containers: 28 s with two idle stacks. To count
  crashes, watch live. Afterwards the kernel log still knows them, with the place: `journalctl -k | grep segfault`.
- Topics are listed but no data arrives: shared memory between different users. Everything here is pinned
  to UDP; keep it so.
- A process or a list of topics proves nothing. Only a received sample does.

**Tests and Git**

- `.agent-status/` holds the status log of this phase: `progress.md` as it ended, `events.jsonl` with its times.
  It is excluded in `.git/info/exclude`, so it exists only in this working copy.
- `.gitignore` swallows `*config.py`, `runs/`, `models/`, `outputs/`, `*.csv`, `*.png` and `*.sqlite3`.
  Pictures belong in `images/*.png` or `docs/media/**/*.jpg`. Check new files with
  `git status --ignored`.
- `.venv` has no Playwright. Without it the browser tests are skipped, not failed: look at the number of
  skipped tests.
- `config.local.yaml` belongs to the user and overrides `config.yaml`, also in tests.
- When a check passes at once, ask what it saw. "HARVEST's own node is heard" once passed on the messages of
  the test before it. When a check fails once in many runs, look for the cause and do not just repeat it:
  that is how the receivers came to light that the broker reaches three seconds late.

## 17. Phase 4A.1: batteries that react, farm events apart from technical ones

Two things were reported after Phase 4A: three battery lines that stayed at 80, 55 and 30 % through hours of
driving and work, and an Analytics tab in which technical alerts hid what happened on the farm. A third,
minor question was whether tractors can drive on every track the map draws.

| | Phase 4A | Now |
| --- | --- | --- |
| Battery of a simulated tractor | changed by charging and V2L only | also pays for accepted metres, PTO work and standby. One balance for every engine |
| An empty battery | had no effect | at 2 % the tractor stops and keeps its task, from 3 % it goes on. Live Farm and the new alert `battery.empty` say so |
| Analytics | farm events and technical ones in one list | farm events only, and one small link when data is incomplete |
| Diagnostics | the live state of the services | that, and for every stored run *Communication* and *Data quality and sources* |
| `battery.constant` | noted on every day that the level stands still | speaks only if distance, PTO work and charge must have moved the level. Older days keep their old explanation |

The manuals say how it works: [batteries](live-farm-simulation.md#tractor-batteries),
[alerts and their places](analytics.md#alerts), [Diagnostics](integrations.md#diagnostics-view).

**To use it**, stop HARVEST and start it again. A farm that is already running keeps the old device
simulator, and Diagnostics then says so. Stored days stay as they are.

### Before and after

| | Phase 4A | Now |
| --- | --- | --- |
| Battery in Analytics, one Lightweight day | 80, 55 and 30 % until somebody charges | falls with driving, work and standby ([both in one picture](media/analytics/battery-before-after.jpg)) |
| Battery in Live Farm | "driving is not drawn from it" | level, energy left and where the day's energy went ([both](media/analytics/live-farm-battery-before-after.jpg)) |
| Analytics, a day with two technical faults | [9 events, one of them from the farm](media/analytics/analytics-phase4a.jpg) | [1 event: tractor 3 makes no progress](media/analytics/analytics-phase4a1.jpg) |
| Diagnostics, the same day | [live state only](media/analytics/diagnostics-phase4a.jpg) | [also the stored run, with the other two events once each](media/analytics/diagnostics-phase4a1.jpg) |

The two technical faults were injected into isolated test stacks: the broker away for 40 s, and all
devices silent for 40 s. Tractor 3 stood for the known reason of [section 10](#10-the-tractor-3-stall).

### One farm day on each engine

Farm `pilot6_grid`, 08:04 to midnight, on isolated container stacks. Tractor 3 was asked to charge at
13:00, the others not at all. Every engine finished 6 of 6 tasks.

| Engine, tractor | Battery | Driven | Driving, kWh | PTO work, kWh | Standby, kWh | Time at work | Received, kWh | Unexplained, kWh |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Lightweight, 1 | 80.00 → 65.12 % | 169.9 m | 0.085 | 1.968 | 4.488 | 21 min | – | −0.0001 |
| Lightweight, 2 | 55.00 → 44.46 % | 168.0 m | 0.084 | – | 4.549 | 20 min | – | 0.0000 |
| Lightweight, 3 | 30.00 → 98.91 % | 265.4 m | 0.133 | – | 4.228 | 19 min | 34.686 | 0.0000 |
| MuJoCo, 1 | 80.00 → 65.54 % | 174.0 m | 0.087 | 2.000 | 4.276 | 20 min | – | +0.0001 |
| MuJoCo, 2 | 55.00 → 44.91 % | 172.9 m | 0.086 | – | 4.352 | 19 min | – | −0.0005 |
| MuJoCo, 3 | 30.00 → 98.90 % | 269.8 m | 0.135 | – | 3.948 | 19 min | 34.398 | +0.0001 |
| Isaac Sim, 1 | 80.00 → 65.11 % | 170.6 m | 0.085 | 1.994 | 4.469 | 21 min | – | +0.0004 |
| Isaac Sim, 2 | 55.00 → 44.51 % | 174.1 m | 0.087 | – | 4.523 | 18 min | – | +0.0002 |
| Isaac Sim, 3 | 30.00 → 98.93 % | 259.7 m | 0.130 | – | 4.265 | 19 min | 34.729 | 0.0000 |

- *Unexplained* is the last level minus what start, charge and use add up to. The readings are rounded to
  0.001 kWh, and there are six of them.
- The charge was checked against another device. The chargers delivered 36.47, 36.17 and 36.51 kWh; times
  0.95 that is 34.65, 34.36 and 34.68 kWh. The batteries took 0.1 % more, because the chargers report their
  power cut to 0.1 kW.
- Driving costs little here: 170 m are 0.085 kWh. Most of a day goes into standby and, for tractor 1, twelve
  minutes of mowing at 10 kW.
- On MuJoCo tractor 3 got stuck behind its charger (see the findings below). From then until the end of the
  day, ten farm hours, its odometer stayed at 269.77 m. On the next day its stall was one open alert.

**One reading at every station.** Level and energy were read at the same time from the device simulator, Live
Farm's API, ROS 2, Orion-LD and the stored history: 110 s on Lightweight, 75 s on MuJoCo, 120 s on Isaac
Sim, three tractors each. Between 219 and 577 readings per station were compared. The largest difference
was 0.

**An empty battery on the road** (MuJoCo, driving at 150 instead of 0.5 kWh/km, on the test stack only):
tractor 2 drove 2.8 m/s when its level fell below 2 %. It stood still 1.4 s and 2.8 m later, kept its task,
could be used again at 3 % after a charge was asked for, and drove on.

### Why it is built this way

| Decision | Reason | Not chosen |
| --- | --- | --- |
| The balance is kept in the device simulator | Every battery reading comes from there: OPC UA, Live Farm, ROS 2, FIWARE and Analytics read one battery | A second battery in the server, or one per engine |
| The server tells it running totals, over the OPC UA connection that is there anyway | The engine's reports end at the server. A total that is lost, late or repeated changes nothing | Increments; a new port |
| Farm minutes come from a counter of the device simulator that only rises | The clock is a time of day. After a restart it can look like hours of work | Differences of the clock |
| What no report covers costs nothing | No invented discharge curve | Going on with the last speed |
| The device states its own energy values, and the run records those | It reads its settings at every start of an engine, the server only when it starts itself | The server's configuration |
| A level is judged against distance, work and charge | Not against itself. Standing still proves nothing, and use that a charge makes up for cancels out | Counting busy minutes, as version 1 did |
| One function decides where an alert is shown, inside the database query | Lists, counts, filters and pages agree, also beyond 200 alerts. Unknown rules stay visible | Sorting in the browser |

### Defects found on the way, and fixed

Caused by the new consumption, and found on the running stacks:

- A tractor that had been charged once stayed connected while it worked, was topped up from a distance and
  called back from its task. Now the charge is over when a full tractor is given work.

Older than this phase:

- After a broker outage, "charging without delivery" was raised by mistake: missed readings come in device by
  device, and a rule compared two of different moments.
- When all devices came back after a joint outage, each that answered a second later raised an alert of its
  own.
- A service failure that went on into the next farm day was shown for the first day only.
- The simulated devices passed over `config.local.yaml`, which HARVEST applies.
- The odometer counted a blocked tractor that only rocked on the spot: about 6 m in 10 farm hours against
  a charger cabinet on MuJoCo. That is little energy, but it closed the stall alert again and again while the
  tractor was still stuck. Now only what takes it away from there counts.

### Tracks on the map

On the pilot farms both drawn tracks can be driven along their whole length, in both directions and with a
trailer; at the crossing at least 4.6 m are free. Of the 36 possible ways between the three parking places
and the six tasks, 21 use the main track, and without it they get up to 234 m longer. The planner knows no
list of lanes: it searches all free ground, so a drawn track cannot be missing from it.

Driven paths follow the drawn routes. Distance between the two on the farm day above, five positions per
second, 08:04 to 13:34:

| | Tractors 1 and 2, 99 % of the way | Tractor 3 with and without its trailer |
| --- | --- | --- |
| Lightweight | 0.01 m | within 0.02 m |
| MuJoCo | 1.6 m, in bends | middle 0.23 m; up to 3.8 m at the charging bay, see the findings below |
| Isaac Sim | 1.0 m, while turning | middle 0.04 m; up to 5.4 m for two seconds, until the path for the trailer replaces the drawn one |

Something fixed was touched twice: a trellis by tractor 2 on Isaac Sim, which turned on the spot in its lane,
and the charger by tractor 3 on MuJoCo.

The large `default` farm has no cross track. Between its blocks the row anchors leave 1.2 m, and the tractor
is 1.36 m wide, so tractors go around. The way from the depot to its 20 tasks adds up to 23.1 km; one cross
track of 8 m would make it 11.4 km. A small test farm shows this
(`tests/test_farm_model.py`, `CrossTrackTests`). No farm was changed.

### What was exercised, and what was not

| | Really run | Only in tests with fixtures |
| --- | --- | --- |
| Engines | Lightweight, MuJoCo and Isaac Sim 6.0.1, each in containers with Orion-LD, ROS 2 over DDS and the history | – |
| Consumption | driving, standby, PTO work, charging, an empty battery (MuJoCo) | V2L and its limit of 5 %, restarts of each process, a counter that was reset, late and repeated documents |
| Farm profile | `pilot6_grid` | the other profiles, their settings only |
| Technical alerts | broker outage, silent devices | a frozen signal, lost DDS messages, more than 200 alerts |

Tests: the complete suite, 60 modules with 1,403 tests, has no failure; one is skipped as before
(`test_canopy_clearance`). A browser went through all five tabs on each of the three stacks, light and dark,
1440 and 390 px wide, and through a stored day from Analytics to Diagnostics and back: 30 of 30 checks each.
The stack check of the project (`./validate_harvest_stack.sh`) passes on each as well. The browser tests of
both tabs also pass when every answer of the history takes a random time of up to 0.9 s.

### Limits of this phase

- **An estimate, not a measurement.** 0.5 kWh/km and 0.3 kWh/h are configured values, the PTO power is the
  task's own. Slopes, soil, a towed load, temperature, ageing and solar panels on a tractor are not modelled.
  Against the only recorded real mission the same formula gives 37 % too much energy in all: +48 % for PTO
  work, −65 % for driving (from 1 km of data), −21 % for standing
  ([telemetry.md](telemetry.md#real-vs-harvest-model)).
- Standby runs at night too, 7.2 kWh in 24 farm hours. A real tractor is switched off.
- **Nothing charges a tractor by itself.** Without a request, tractor 3 (30 % at the start) is empty on its
  second farm day. The page says so.
- A charge begins with the request, not when the tractor arrives: the simulated charger connects at once.
- What tractors do while HARVEST itself is down is not billed. A minute without reports costs nothing.
- Replays, real telemetry and the calculations of Operations are untouched, so Operations and Live Farm can
  differ: one plans distances, the other counts them.
- A day's closing record grows with the number of tractors. Over DDS it fits for up to 39; for more, its
  details reach the broker over HTTP only.

### Findings outside this change

Not fixed here, each for a decision or a phase of its own.

| Finding | Where it shows |
| --- | --- |
| No traffic coordination: tractors block each other, most often with MuJoCo on the `default` farm | `tractor.stalled` reports it; the stall is kept as evidence |
| Live Farm never sends a tractor to charge | an empty battery on the second farm day |
| On MuJoCo a tractor can roll past its charging bay and get stuck behind the charger. In a bend the vehicle is about 0.6 m/s faster than told, then slides up to 2.4 m while it turns to face the charger | on all three farm days on which tractor 3 was sent to charge after its last task. It is charged all the same, but cannot leave: `tractor.stalled` |
| The `default` farm lacks a cross track | trips of twice the length |
| The six tasks of the pilot farms have fixed dates | from the second farm day on, work begins at midnight |
| The scheduler sometimes moves a task back and forth between two tractors | both turn for a new goal ([manual](live-farm-simulation.md#when-tractors-meet)) |
| Two crashes of Orion-LD, known since Phase 4A | not reported to its developers yet |

### Files of this phase

| New | Purpose |
| --- | --- |
| `harvest_integrations/activity.py` | what each tractor did, as running totals; the writer that delivers them |
| `harvest_integrations/simulators/battery.py` | the energy balance and its limits |
| `harvest_integrations/analytics/energy.py` | what stored readings say a battery should have done |
| `web/diagnostics.js`, `web/stored.js` | stored runs in Diagnostics; the event list both tabs share |
| `tests/test_live_energy.py`, `test_live_energy_days.py`, `test_diagnostics_browser.py`, `support/mixed_day.py` | reference cases and wire tests; farm days in virtual time; the split of the tabs in a browser |

| Changed | What |
| --- | --- |
| `simulators/{farm_state,opcua_server,farm_sim}.py` | uses the balance, publishes it, reads the same settings as HARVEST |
| `motion.py`, `tasks.py`, `runtime.py`, `runs.py`, `server.py` | time by activity, PTO given, delivery to the devices, energy model in the run |
| `devices/{base,opcua_io,fleet_backend}.py`, `harvest_control/interface.py`, `codec.py` | optional points, one request per device, `energy_use` in the snapshot |
| `simulators/isaac/contract.py` | an empty tractor gets no goal; used by all three engines |
| `analytics/{rules,queries,summary,http}.py` | places of alerts, whole-run counts, reworked battery rules |
| `diagnostics.py`, `dashboard.html`, `web/analytics.js`, `web/farmview.js` | battery card, stored runs in Diagnostics, battery rows in Live Farm |
| `farm/profiles.py`, `dataset/recorder.py` | a helper made public; a text about batteries |
| `README.md`, `docs/`, other tests | manuals, this section, adapted and added cases |

`harvest_integrations/` is left out where a path begins with `simulators/`, `devices/`, `analytics/` or a file
name of that folder.

## 18. Phase 4B, part 1: the independent review

An independent review of Phase 4A listed ten defects and four smaller notes. It was made by reading the
code at `fd8a4b4`. Here each was checked against the code as it stands (`d94fb3a`), shown by a test that
fails on that code, and then fixed. **All ten were confirmed.** Nothing was tried on a live fleet and no
broker was ended on purpose: where the real broker dies, the stand-in of the tests
(`tests/support/fake_orion.py`) counts a notification above the limit.

### The ten findings

| | Reported | What the tests showed on `d94fb3a` | Now |
| --- | --- | --- | --- |
| 1 | A farm command can act twice | A `FarmCommand` without a nonce was carried out at every poll. A lost answer, an acknowledgement the broker did not take before a restart, and an old command that came again after another one each carried it out a second time | The sender names a command. HARVEST writes the name down **before** it touches the fleet and answers every repetition from that record ([below](#one-command-one-effect)) |
| 2 | Readings double when DDS takes over from the HTTP mirror | The first metric of an observation the mirror had told was refused, its siblings were stored beside the mirror's | Who owns the readings of an asset is kept as stretches of time, per farm day, asset and kind of reading. One reading has one owner, whichever way was heard first |
| 3 | An event too large for DDS displaces the complete record | The outline that travels over DDS took the place of the whole record; the summary of the day lost its details | An outline is stored as one (`events.incomplete`). The whole record fills it in by its event id, in either order and however often, and the summary says that details are missing until they come |
| 4 | A publisher that failed passes for "ROS 2 switched off" | No controller, no heartbeat, or any exit code of the stop counted as "off", and the mirror took the farm day over unseen | "Off" is what Docker confirms after a stop that was asked for, with its time (`desired`, `disabledAt`). A node that only fell silent is an interruption, and the mirror does not step in |
| 5 | Readings of two farm days mix at a run transition | One cycle reads HARVEST four times, the task board and the engines every other second. A day that ended in between got the other day's figures, over DDS and over HTTP | Every document names its farm day **and** simulator session. A part read under another day is left out of that cycle, counted (`left_out`) and read again |
| 6 | A relaunched Isaac Sim is not told from the one before | A frame of the launch before changed a task; two frames in the wrong order were both applied | Contract `harvest-sim/1.3`: every frame carries `launch_id`, `session_id` and a rising `seq`. HARVEST hears the launch its controller named, and the newer of two frames |
| 7 | Reconciliation discards messages that came earlier | In the order 3, 1, 2, 3 the numbers 1 and 2 were thrown away as old, also after a restart of the collector | The numbers seen are kept as ranges with their holes. A late number fills its hole; what lies between an early number and the first one heard is a loss and counted as that |
| 8 | A subscription that fails alone is not noticed | Documents and plain values shared one "last heard". While plain values went on, `dds.interrupted` was *closed* and health said `recorded` for a farm day that got no readings | Each of the two forms has its own subscription, its own reception and storage time and its own read-back. Health knows the state `degraded` and names the form and the topic ([below](#two-forms-over-dds)) |
| 9 | The sandbox promises more than it keeps | After a restart of the receiver a command under the same id was carried out again; the sender wrote once and did not repeat | One signed envelope is written until it is answered. The receiver keeps what it did in a ledger, and says `indeterminate` where it cannot know ([below](#the-way-back-the-sandbox-command)) |
| 10 | Exports call everything "http" that they cannot look up | A day told over DDS alone was exported as `http` once its samples had expired, and its closing readings always | The export says `dds`, `http`, `mixed` or `unknown`. Summaries count how many of their readings came over DDS; older ones say that they do not know |

### One command, one effect

- `POST /api/fleet/command` takes `"command_id"`, a name the sender chooses. The first delivery is carried
  out, every later one gets the first answer back with `"duplicate": true` and touches nothing. The same
  name with other contents is refused (409). A command whose outcome is not known, because the fleet
  raised an error or HARVEST stopped half way, is **never tried a second time** under that name.
- `GET /api/fleet/command?command_id=…` says what became of a name; without a name, the state of the ledger.
- With `HARVEST_STATE_DIR` the ledger is `commands.sqlite3` there and survives a restart. If it cannot be
  written, a named command is refused rather than carried out unrecorded.
- A `FarmCommand` is named by its nonce (`fiware:<nonce>`). One **without a nonce is refused**, with the
  reason in `lastResult`; it used to be carried out again every 2 s. The answer to the broker is repeated
  on its own until it is taken, without touching the fleet.
- A command without `command_id`, sent to the API directly, behaves as before: as often as it is sent.

### Two forms over DDS

What HARVEST's node publishes comes in two forms: numbered **documents** (readings, the farm day, events),
which the history is built from, and **plain values** beside them. The broker notifies the history of each
through a subscription of its own, and either can fail alone.

- The collector now reads back only the form that is not notified, and says for each form when it last
  came, when it last added something, and whether it is notified or read back.
- `dds.interrupted` (version 2) judges the form the farm day is made of. Plain values that go on no longer
  close it.
- Health has a sixth state, `degraded`: samples arrive and are recorded, but one form is only read back
  (after 12 s), or one topic is fresh in the broker and several numbers behind in the history. The topic is
  named. Diagnostics shows it as failed.

### The way back: the sandbox command

Only in test stacks, as before. What changed is what is promised.

- `python -m harvest_integrations.dds --lamp on` writes **the same signed envelope** once a second until
  it is answered or no longer good (`--wait`, `--every`). It ends with 0 when the command was carried out,
  now or by an earlier try, with 1 when it was refused, and with **2 when nobody knows**.
- The receiver answers `executed`, `duplicate`, `refused` or `indeterminate`. With
  `HARVEST_DDS_SANDBOX_LEDGER=<file>` it remembers across a restart. Without it, a restarted receiver
  answers `indeterminate` to every command signed before it started, instead of carrying it out again.
- A new envelope under an id the ledger has forgotten (more than 1,000 commands later) is a new command.

### Changes somebody else may notice

| What | Before | Now |
| --- | --- | --- |
| Simulator contract | `harvest-sim/1.2` | `harvest-sim/1.3`: `launch_id`, `session_id`, `seq`. A simulator that says none of them is heard as before where no controller named a launch; where one did, it is not that launch |
| History database | schema 3 | schema 5 (`events.incomplete`, `rollups.n_dds`). It is migrated when the collector starts; an older HARVEST cannot read it afterwards |
| Stored summaries | version 6 | version 7, worked out again by themselves |
| Export of samples | `origin`: `http` or `dds` | also `mixed` and `unknown`; a new column `missing` for events |
| `GET /api/analytics/health`, `collector.dds` | one time for all | `forms`, `runs`, and per form `mode`, `polling_since_ms`, `resumed` |
| `collector.subscription` | `created`, `resumed` | also `taken`, `taken_ms`, `other_endpoint` |
| DDS health (`GET /api/diagnostics`, `dds`) | five states | `degraded`, with `behind` and `concerns` |
| ROS 2 switch (`IntegrationHealth` in the broker) | `expected` | also `desired`, and `disabledAt` once a stop is confirmed |

### The four smaller notes

| Note | Verdict | What was done |
| --- | --- | --- |
| The plain tariff text is published without the size check of the documents | confirmed, not reachable with the farms as configured (a tariff is one word) | measured like a document; one that is too long is left out and counted as `too_large` |
| An HTTP `PATCH` is not measured | confirmed, not reachable today: both callers write bounded texts | `patch_attrs` refuses what no notification could carry, before it is sent (status 413) |
| The collector's subscription ids are fixed | **kept on purpose**: fixed ids are what makes "exactly one of each, however often it starts" possible; ids per instance would leave dead subscriptions behind | two collectors on one broker take the subscriptions from each other every 10 s. That is now counted and named, in `collector.subscription` and in Diagnostics ("contested") |
| One place for all size checks | **not moved** | there are two measures, one per way into the broker: `observations.wire_bytes` for every text over DDS, `client._size` for every write over HTTP. Each is now used by every writer of its way |

### Deferred, with the reason

- **A farm day's own document** has the same weakness as the closing event had: for a very large farm its
  `config` part alone could exceed one text. The farms that exist are far from it. Not changed.
- **More than 200 holes** per publisher and topic are no longer followed one by one (finding 7): the
  oldest are counted as lost for good.
- **`behind`** judges only a topic whose publisher the history already knows. A topic of an unknown
  publisher is reported by the rules for lost messages and second publishers instead.
- Times of "last stored" are not taken back when a database transaction fails afterwards (as before).

### How it was checked

- For each finding the new tests fail on `d94fb3a` and pass now. Counted for the last three: finding 8,
  2 failures and 4 errors of 7; finding 9, a command carried out twice after a restart, and 22 errors of
  the new interface; finding 10, 4 failures and 1 error of 7.
- `python3 scripts/validate_dds.py command --domain 67` on an isolated stack with the real broker and
  real nodes: 18 of 18 checks. Among them: a command lost on its first delivery was carried out once after
  4 writes and 3.1 s; after a restart of the receiver both the old envelope and the same id signed anew
  were answered `duplicate`, with the lamp untouched; a receiver without a ledger file answered
  `indeterminate`.
- The parts `limits`, `sizes` and `early` of that script end the test broker on purpose and were **not**
  run in this phase. Their results of Phase 4A stand.

## 19. Phase 4B, part 2: simulated tractor operations

Four things were asked for and are done: a policy that sends simulated tractors back to charge, the
charging bays in MuJoCo, the gap between the estimated and the measured consumption with an optional
calibration, and an evaluation of cross-tracks on the large farm. Everything is **off or optional as
shipped**: a farm that changes nothing behaves as at `d94fb3a`, except where a defect was mended
(listed [below](#defects-found-on-the-way-and-mended)).

### Return to charge

- [`harvest_integrations/charging.py`](../harvest_integrations/charging.py) (`harvest-charging/1.0`),
  described in [live-farm-simulation.md](live-farm-simulation.md#return-to-charge). It decides when a
  tractor goes back (reserve plus the cost of the way, with a margin), to which charger (`nearest` or
  `first`), who waits (`need` or `fifo`), and when a tractor may work again. The scheduler still
  decides which tractor does which task; an interrupted task goes back to it as deferred and keeps
  its progress, so only the rest is done.
- **Shipped switched off.** On: the page (*Return to charge → Switch on*), `HARVEST_AUTO_CHARGE=1`,
  `integrations.charging_policy.enabled`, or `POST /api/charging`. A person can leave a tractor alone
  (*manual*), send it to a charger, or end a charge; ending the charge of a tractor at its return level
  is refused with the reason. It is not active for real field devices unless
  `allow_field_devices: true` is set.
- Its decisions are farm events (`charging.*`), kept apart from technical alerts as in Phase 4A.1.
  **A history service that was started before this update refuses them**: restart it before the
  policy is switched on.
- Measured on whole farm days (Pilot 6 farm, Lightweight, virtual time) and in MuJoCo with physics:
  [`evidence/charging-operations-4b.json`](evidence/charging-operations-4b.json),
  `scripts/measure_charging.py`. The reserve is kept: a mower at 10 kW sent back at 10.9 % stands at
  its charger with 10.4 %; three tractors on two chargers queue without anyone running empty.

### The charging bays in MuJoCo

The overshoot and the stuck departure were three things together: the tractor turned on the pad, slid
on spinning tyres, and had no room to couple a trailer where it stood. The controller now enters a bay
along its own axis through a gate, calms the wheels, keeps a parked tractor parked, and leaves a bay
backwards before it turns or couples. Before and after, same run: touching the cabinet (0.11 m into
it) against 1.29 m clear; 573° of turning on the pad against 6°; blocked for good against out after
31 s with the trailer coupled 4.4 m out of the bay
([table](live-farm-simulation.md#charging-bays-in-mujoco), `MujocoChargerTests`). Lightweight and the
motion code Isaac Sim shares got the pull-out before coupling (`COUPLE_REACH_M`). Approach, charge and
departure were watched in a real Isaac Sim session afterwards
([section 20](#seen-live-on-an-isolated-stack)); the coupling of a trailer next to a bay was not.

### The 37 % and the calibration

- **Where it comes from** ([telemetry.md](telemetry.md#why-the-model-is-37--high)): of +7.44 kWh,
  +8.51 kWh is the PTO term (the model bills 10 kW for every PTO hour; the mission measured 7.37 kW
  moving and 5.52 kW standing, traction included), −0.94 kWh is driving with the PTO off (1.44 against
  0.5 kWh/km, at 2.8 km/h), −0.13 kWh is standing. The tractor being switched off at night is a
  difference of structure outside the 37 %.
- **A calibration is a setting of its own** (`tractors.model.calibration`, shipped switched off and
  neutral; [`energy_calibration.py`](../harvest_integrations/energy_calibration.py)). It is all or
  nothing: a block with a fault is refused and the nominal model stays. Batch runs, the live devices,
  the charging policy, run records, `/api/tasks` and Diagnostics name a calibration that changes a
  number; the comparison with the nominal model is never replaced by it.
- **How one is made, and what it is worth**
  (`python -m harvest_integrations.telemetry.calibration <csv>`): the fit in sample is not a
  validation and is labelled so. Held out within mission 63 (leave one day out) a PTO factor of 0.66
  is 9.5 % off where the nominal model is 37.4 % off. **No independent mission exists**, so nothing
  is called independently validated; `--check other.csv` refuses the same file or mission. The tool
  never writes a configuration. Report:
  [`evidence/energy-calibration-4b.json`](evidence/energy-calibration-4b.json).

### Cross-tracks on the large farm

- `default_cross_tracks` is an optional profile: the launch configuration plus two 10 m tracks across
  the rows, placed from the farm itself (`farm.layout.cross_tracks`), so it fits a launch farm that a
  `config.local.yaml` made smaller. **`default` is unchanged**, and nothing selects the new profile by
  itself. Evaluation: [live-farm-simulation.md](live-farm-simulation.md#cross-tracks-on-the-large-farm),
  `scripts/evaluate_cross_track.py`,
  [`evidence/cross-track-evaluation-4b.json`](evidence/cross-track-evaluation-4b.json).
- On the shipped farm: ways from the depot to the day's 20 tasks 23.13 → 11.37 km, between tasks 808 →
  412 m on average, 2.3 % of the row length given up; a farm day completes 15 tasks instead of 9
  (Lightweight, policy off); every task becomes reachable with the trailer (19 of 20 before); MuJoCo
  drives the shortened way (1845 m → 417 m) and the trailer way without contact.
- A track through rows has to be **10 m** wide: an 8 m one leaves the planner a strip narrower than one
  of its 1 m cells and is not found when centred on a whole metre.

### Defects found on the way, and mended

| Defect | Where | Now |
| --- | --- | --- |
| With no simulator connected, a transit never ended: the live task service had no time to count from (0 of 20 tasks in twelve farm hours on the default profile) | `tasks.py`, `_note_departures` | the start of a transit is noted when the scheduler decides it |
| A tractor at PTO work reached its charger below the reserve (9.6 % instead of 10 %) | `charging.py`, `REACTION_MIN` | the policy acts two farm minutes ahead of the level |
| The history refused events of a new family | `analytics`, `EVENT_KIND` | `charging.*` is known |
| A track rectangle outside the farm was kept with its sides reversed | `farm/layout.py` | left out |
| The tests of the Tractor 3 case and of the energy days asserted the stuck departure | `tests/test_case_tractor3_stall.py`, `tests/test_live_energy_days.py` | they assert the recorded case as recorded, and that the engine now gets away |

### Limits, and what was left for a decision

- **Block C of the large farm is not driven.** Its rows lie half a metre out of step with the other
  blocks, and on the planner's 1 m cells (farms above 6 ha) none of its 85 lanes has a free cell in the
  middle. A goal there is approached from the nearest free point. Older than this phase and unchanged
  by the tracks; mending it moves rows of the original farm or changes the planner for every engine.
- **No traffic coordination**, as before. The planner's strip on a 10 m track is one vehicle wide.
- The whole-day measurements are Lightweight and MuJoCo. In Isaac Sim the policy was watched for one
  charging sequence with a queue ([section 20](#seen-live-on-an-isolated-stack)), not for a whole day.
- The policy-on day on the large farm completes fewer tasks than the policy-off day (11 against 15 with
  the tracks): the farm clock runs sixty times as fast as a tractor drives, so a walk to the charger
  costs farm hours. No battery falls below 10.7 % with it, against 9.2 % at night without.
- The pilot's static tasks are all due at 00:00 after a midnight roll (older, documented).
- A device simulator image built before the calibration goes on with the nominal rates; Diagnostics
  says so ("the devices do not follow the calibration").
- `POST /api/fleet/command` has no access check (older; the charging routes have one).

## 20. Phase 4B, part 3: camera pictures on ROS 2, RViz2 and rosbag2, monitoring

The three things section 15 asked for next are there, each with tests and a measurement on an isolated
stack. The fourth item of that section (statistical deviations) is delivered as **experimental**.
Nothing of it acts on a tractor, and the one-command launch, the manual start of the browser and the
split between Analytics and Diagnostics are as they were.

### Camera pictures on ROS 2 (Isaac Sim)

Described in [ros2-integration.md](ros2-integration.md#camera-images-isaac-sim) and in the Isaac
[README](../harvest_integrations/simulators/isaac/README.md#onboard-cameras-on-ros-2).

- `/harvest/tractors/<id>/camera/<front|rear>/image_raw` and `camera_info`, `rgb8` 640 × 480, five a
  second, from Isaac Sim's own node. **On demand**: a camera is rendered only while somebody subscribes
  to its picture, and for two seconds after; at most six at once.
- **One stamp.** The picture, its CameraInfo and the transform `odom → base_link` carry the time of the
  physics step the picture shows. Every frame is compared, before it is sent, with the camera the
  renderer used (tolerance 5 mm, 0.05°). A frame outside is withheld and the frame after it is sent;
  the count is reported, not hidden.
- Frames and CameraInfo come from one place
  ([`farm/sensor_frames.py`](../harvest_integrations/farm/sensor_frames.py), from the mounts in
  `farm/sensors.py`); the publisher is
  [`simulators/isaac/ros_cameras.py`](../harvest_integrations/simulators/isaac/ros_cameras.py).
- **What an engine can do is stated** (`harvest-ros-cameras/1`,
  [`sensor_streams.py`](../harvest_integrations/sensor_streams.py)): from the engine through
  `GET /api/simulator/state`, the telemetry node and the sensor description to Diagnostics. Lightweight
  and MuJoCo say "renders nothing"; no page subscribes to a picture to find out.
- **No picture reaches FIWARE.** Three guards: the list of mapped topics is closed
  (`dds/manifest.py`), the generator refuses a topic whose name says it is a picture, a CameraInfo or a
  transform, and `scripts/validate_dds.py pictures` publishes 921,600-byte pictures beside the real
  broker and shows that it asks for none ([validation, §11](dds-fiware-experimental-validation.md#11-large-sensor-streams)).

| Measured (Isaac Sim 6.0.1, RTX 4090) | Result |
| --- | --- |
| Self-test in a ROS domain of its own | 150 pictures at 5.0 a second per camera; none without CameraInfo and transform of exactly its stamp; nothing rendered before a subscriber came or 2 s after it left; at most 0.1 mm and 0.005° from the renderer's camera; a neighbouring step would be 28 mm off |
| Farm day, six cameras, and a subscriber that comes and goes 21 times | 22,464 pictures checked, at most 0.47 mm and 0.024°, none outside the tolerance |
| The same with the publisher that withholds (self-test again, then a farm day with six cameras) | self-test passed, nothing withheld; 8,971 pictures received in 300 s at 4.98 a second per camera, 9,157 checked, at most 0.52 mm and 0.027°, none outside, none withheld; in a recording 420 of 420 pictures have a CameraInfo and a transform of exactly their stamp |
| Pictures beside the broker | 8 of 8 checks; no entity grows |

Evidence: [`isaac-ros-cameras-4b.json`](evidence/isaac-ros-cameras-4b.json),
[`isaac-ros-cameras-farm-day-4b.json`](evidence/isaac-ros-cameras-farm-day-4b.json),
[`dds-pictures-4b.json`](evidence/dds-pictures-4b.json),
[`ros-camera-chain-4b.json`](evidence/ros-camera-chain-4b.json) (what every stage says without a
subscriber and with one), [`rosbag-cameras-isaac-withhold-4b.json`](evidence/rosbag-cameras-isaac-withhold-4b.json).

### RViz2 and rosbag2

[`scripts/ros_tools.py`](../scripts/ros_tools.py) starts RViz2, a recording or the `ros2` command in a
container of the stack's own ROS image, beside the node whose topics it is about; no ROS installation
is needed ([ros2-integration.md](ros2-integration.md#rviz2-and-rosbag2)). Two layouts are shipped
(`ros2_ws/src/harvest_ros/rviz/`): the farm map with paths and trailers, and the Isaac cameras.

A recording is **played only where nothing can hear it**: in a container without a network and with a
ROS domain of its own, where [`scripts/ros/replay_bag.py`](../scripts/ros/replay_bag.py) counts what
comes out against what went in.

| Recorded | Messages | Played back |
| --- | --- | --- |
| Telemetry while a trailer was towed: `odom`, `battery_state`, `path`, `joint_states`, `/tf`, `/tf_static` | 631 | 631, identical |
| Isaac cameras: pictures, CameraInfo, `/tf`, `/tf_static` | 963 | 963, identical; 444 of 444 pictures with CameraInfo and transform of their stamp |

Evidence: [`rosbag-telemetry-isaac-4b.json`](evidence/rosbag-telemetry-isaac-4b.json),
[`rosbag-cameras-isaac-4b.json`](evidence/rosbag-cameras-isaac-4b.json). Pictures of both layouts are
in `docs/media/ros2/`.

### Monitoring: waiting or stalled, missing is not zero, what is unusual

Built on the history and the rules of Phase 4A; no new service and no new database
([analytics.md](analytics.md#waiting-or-stalled)).

- **Intent.** HARVEST says for each tractor what it is meant to do (`idle`, `travel`, `work`,
  `charge`, `wait`, `stopped`) and why it stands still (`charger_queue`, `charging`, `charger_power`,
  `battery_empty`): [`harvest_integrations/intent.py`](../harvest_integrations/intent.py), from the
  scheduler's assignment, the charging policy's plan and the engine's report. One place for all
  engines. It travels with the motion summary (`TractorMotion.intent`, `waitReason`, `waitUntilMin`),
  over HTTP and over DDS alike.
- **`tractor.stalled` (version 2)** alerts only for a tractor that is meant to travel and does not,
  now also on its way to a charger. A source that never reports an intent is judged as before; an
  intent that was reported and is missing now proves nothing, and nothing is concluded.
- **A missing reading is never taken for zero.** `charging.no_delivery` (version 2) concludes nothing
  while the supply readings are stale, and says so in the alert where a source never reports them.
  `charging.supply_limited` (information) tells a charge that is held back by the supply from a fault.
- **New rules:** `pv.below_expected` (less than 20 % of the plan for ten farm minutes),
  `power.balance` (what comes in against what goes out; simulated farm only), `telemetry.delayed`
  (readings arrive later than they used to). `telemetry.stale` says whether readings are *missing* or
  the device is *unreachable*.
- **Statistical, experimental:** `stat.charger_power`, `stat.travel_pace`, `stat.reading_delay`
  compare with the median and spread (MAD) of earlier comparable farm days
  ([`analytics/baselines.py`](../harvest_integrations/analytics/baselines.py)): same farm, profile,
  engine and clock speed; at least 5 days and 20 episodes; days with less than 90 % coverage, with a
  fault of that kind or with doubtful readings are left out, and the alert says how many and why. Each
  shows the usual range, what was observed, the number of episodes and the period they come from.
  Without enough days they say nothing. **They were never checked against a real fault.**

### Seen live, on an isolated stack

One stack of its own (Compose project, ports, ROS domain 67, simulated devices only), the pilot farm,
one farm day per engine. A watcher read `GET /api/runs/live` once a second; the alerts are those the
history raised for the day ([`evidence/monitoring-live-4b.json`](evidence/monitoring-live-4b.json)).

| Engine | Watched | What HARVEST said the tractors were meant to do | Alerts of the day |
| --- | --- | --- | --- |
| Lightweight | 300 s | an intent on each of 900 tractor rows: idle, travel, work | none |
| MuJoCo | 960 s, into the next farm day | 2,880 rows; 141 s of `wait` / `charger_queue` | 2 × `charging.supply_limited` (information) |
| Isaac Sim | 840 s | 2,520 rows; 145 s of `wait` / `charger_queue` | 1 × `charging.supply_limited` (information) |

- On the MuJoCo and the Isaac Sim day the return-to-charge policy was switched on after the six tasks.
  Two tractors drove to the two chargers and charged, a third was sent to charge by an operator and
  **stood in the queue for more than two minutes: no stall alert**. An operator then ended one charge:
  that tractor left its bay, the queued one drove in and charged. With that, approach, charge and
  departure were watched in Isaac Sim as well (section 19 still said they were not).
- Both chargers got 2.6 of 6.6 kW on the 10.5 kW connection. That was told as information
  ("8.1 kW of charging is held back by the supply", with the chargers it concerns) and **not** as
  `charging.no_delivery`.
- The history took the intent over DDS, 100 % of the day covered (`motion.intent`, `origins: dds`).
- `power.balance`, `telemetry.delayed`, `telemetry.stale` and `pv.below_expected` stayed silent on
  all three days, also across the day roll.
- **The statistical rules said nothing, as they should**: the stack had four completed Isaac Sim days,
  and a baseline needs five ("there are 24 episodes from 4"). The extractors were run over those
  recorded days, read only: six trips a day on every engine; the readings are in the evidence file.
- rosbag2 on MuJoCo, while the trailer was towed: 819 of 819 messages came back identical
  ([`rosbag-telemetry-mujoco-4b.json`](evidence/rosbag-telemetry-mujoco-4b.json)). For the two CPU
  engines every stage says "renders nothing", from the engine to the broker's description.

Two things were found by these runs and mended:

| Found | Now |
| --- | --- |
| For one second after the policy gave a queued tractor its charger, the intent said "at the charger" while the tractor still stood at its waiting place: "arrived" was judged by the distance the engine reported for its old goal | judged against the place the policy named (`charging.plans()` carries it); a returning tractor is at its charger when the engine says docked or the policy has asked for the charge |
| One picture of 128 was sent 55 mm from the renderer's camera. Its description named the cause: the frame gave, as its reference time, the step after the one its camera stood at ([`isaac-ros-cameras-outlier-4b.json`](evidence/isaac-ros-cameras-outlier-4b.json)) | a frame outside the tolerance is withheld and the frame after it is sent; counted as `tf_check.withheld`, shown in Diagnostics |

### Changes somebody else may notice

| Change | Where |
| --- | --- |
| `TractorMotion` has `intent`, `waitReason` and sometimes `waitUntilMin`; the motion rows of `GET /api/runs/live` have `intent`, `wait_reason`, `wait_until_min` | `server.py`, `fiware/entities.py` |
| Seven rules more; `tractor.stalled`, `charging.no_delivery` and `telemetry.stale` are version 2 (an alert stored by version 1 keeps its own text). `charging.no_delivery` is a warning, not critical, where the source never reports whether the supply holds charging back | `analytics/rules.py` |
| A day with a small grid connection now has informational alerts `charging.supply_limited` | the fixture day of `tests/test_fault_demonstration.py` has two |
| The run record has `pv_profile`: a day started by the new code has another `config_hash` than the same farm before | `runs.py` |
| A rule of the catalogue says `experimental`; an alert of such a rule carries `evidence.context.baseline` | `GET /api/analytics/catalog`, `web/stored.js` |
| `GET /api/simulator/state` has `sensors.ros_cameras`; the ROS health document has `cameras` where it had `unsupported` | `simstate.py`, `ros_health.py` |
| `scripts/validate_dds.py` has a part `pictures`, run by default | |
| A control folder whose socket path would be longer than 107 bytes is refused with its reason (exit 2) | `control/controller.py` |
| A failing Isaac self-test ends with exit code 1 (it ended with 0 before) | `scripts/run_isaac_sim.sh` |
| The camera state's `tf_check` has `withheld`; the publisher's `skipped` has `disagrees` | `sensor_streams.py`, `simulators/isaac/ros_cameras.py` |
| `charging.plans()` (new) names the place a tractor was sent to; `LiveTaskService.intents()` (new) | `charging.py`, `tasks.py` |

### Limits

- **Pictures exist on Isaac Sim's own network only** (this computer, loopback). The telemetry node and
  the broker are on HARVEST's Docker network; the two meet only with `HARVEST_DDS_SCOPE=lan`. Then two
  nodes would send `odom → base_link`: set `HARVEST_ISAAC_ROS_TF=cameras` for that case.
- The hitch camera is not on ROS 2, and the trailer's frame is not on Isaac Sim's network. Pictures are
  upscaled by the renderer (DLSS) from a smaller internal size. CameraInfo assumes the optical centre
  in the middle of the picture; it was compared with the renderer's projection, not with a calibration
  target.
- HARVEST's pages never subscribe to a picture. That pictures arrive is shown only by a subscriber
  (`scripts/ros_tools.py`). A Python subscriber sees about 3 pictures a second of the 5 that are sent:
  the topic keeps one.
- About one frame in several thousand names the step after the one its camera stands at (seen twice:
  one of 4,261 pictures and one of 128; not once in 22,464). Such a frame is withheld now. That its
  pixels belong to the earlier step is concluded from the renderer's camera for that frame; it was
  not read from the picture itself.
- The RViz2 layouts fit the 180 × 120 m pilot farm; on the large farm the view has to be moved.
- **`pv.below_expected` compares with the farm's own plan**, which knows neither weather nor season,
  and the simulated array follows that plan: on a simulated day it cannot fire. `power.balance` is
  judged for the simulated farm only, where every term is reported.
- **The statistical rules are experimental.** They were exercised with invented farm days and against
  the days an isolated stack recorded, never against a real fault. A stack needs five comparable
  completed days before they say anything; the readings of the engine group need seven. On Isaac Sim
  the pace of a tractor in farm minutes depends on how fast the simulator runs: days with cameras
  subscribed were two to four times slower than days without, and a baseline over both is wide.
- Two candidates of the plan are not built: the delay from assignment to the start of a task, and PV
  against comparable daylight. Both need days that this repository does not have.
- The end of a wait (`waitUntilMin`) is given only where HARVEST itself has set one: the patience of
  the charging policy. A tractor in the queue waits until a charger is free.
- A tractor in the queue that stops more than 3 m short of its waiting place is meant to travel, and
  would be called stalled after 45 s. That is the intention, and it was not seen.
- The word in `TractorMotion.activity` (`idle`, `travelling`, `working`, `charging`) still names the
  errand, not the motion: an assigned tractor that stands still is `travelling` there. The plan called
  that a defect; it is kept, because stored days and the page read it, and `intent` says the rest.

### Tests at the end of Phase 4B

1,934 tests in 72 modules: all passed, the same one skipped (`test_canopy_clearance`). At `d94fb3a`
there were 1,403 in 60. The complete run was repeated after the last change of code, from the main
checkout, one module at a time (`.venv/bin/python -m unittest tests.<module>`), with
`HARVEST_MUJOCO_PYTHON` pointing at `.venv-mujoco` and Chromium through Playwright.

Twelve modules are new: `test_command_idempotency` and `test_sandbox_delivery`
([section 18](#18-phase-4b-part-1-the-independent-review)); `test_charging_policy`,
`test_charging_service`, `test_charging_api`, `test_charging_days`, `test_charging_browser`,
`test_energy_calibration`, `test_telemetry_calibration` and `test_cross_track`
([section 19](#19-phase-4b-part-2-simulated-tractor-operations)); `test_isaac_ros_cameras` and
`test_monitoring` (this section). 23 of the modules that existed were extended or adapted.

**On running stacks of their own**, with the real broker, real ROS 2 nodes and all three engines:
`validate_dds.py command` 18 of 18 and `validate_dds.py pictures` 8 of 8 checks, the camera self-test
in a real Isaac Sim, rosbag2 record and replay on both networks, and one farm day per engine
([above](#seen-live-on-an-isolated-stack)).

**Not tested**, beyond what [section 11](#11-tests) names: the parts `limits`, `sizes` and `early` of
`validate_dds.py` end the test broker on purpose and were not run again; no command was sent to a
real device; the statistical rules have not met a real fault; a farm day with a tractor that is really
stuck was not run live (the stall alert is shown by the tests and by the recorded case).

### Advice

- Keep `HARVEST_CONTROL_DIR` short. A Unix socket path may have 107 bytes, and a scratch folder is
  quickly longer; a symbolic link with a short name helps.
- Each simulator session begins a farm day of its own at 08:00, with the first tasks at 09:00: one
  minute after the engine connects there is something to watch.
- Do not take `ros2 topic hz` for the rate of a picture topic; record it.
- A patch script that cuts a file between two markers can take a class with it. That happened once to
  `TelemetryFrozen` in `rules.py`; the suite named it at once, and the class was put back as it was.
