# Analytics: what happened on the farm, and how we know

The **Analytics** tab answers three questions about a farm day: what happened, which tractor or
charger needs attention, and which measurements support that. **Diagnostics** answers two others: are
the services connected, and can the readings of a day be trusted?

It shows only what was stored from **FIWARE**. The context broker (Orion-LD) tells a small history
service about every new reading; the service keeps them in one file; the page reads that file. It
cannot start a simulator, switch ROS 2 or send a command.

- [First use](#first-use)
- [What the page shows](#what-the-page-shows)
- [Where the data come from](#where-the-data-come-from)
- [Figures and their formulas](#figures-and-their-formulas)
- [Alerts](#alerts)
- [API](#api) and [export](#export)
- [Storage, retention, backup, deletion](#storage-retention-backup-deletion)
- [After a failure](#after-a-failure)
- [Limits](#limits)

## First use

1. `./run_harvest_dashboard.sh`, open the page, choose *Lightweight CPU* and *Pilot 6 · grid*, and click
   **Start simulation**.
2. Open **Analytics**. The running day is already selected: tasks done, energy imported, peak demand,
   charging time and open alerts, with a power chart, the tractors' battery levels, a timeline of what
   each tractor did, and the chargers.
3. Click a tractor. Battery, motion, tasks and charging are drawn under each other on the same time
   axis; the pointer reads all of them at once. Drag to zoom, double-click to go back.
4. Click an alert. It shows the measured value, the limit, how long it lasted and what to check, and
   marks that stretch in every chart. **View on farm** leads to the tractor if that day still runs.
5. Stop HARVEST and start it again: the day is still there, under **Run**.
6. **Compare** puts two days side by side.

`#analytics` opens the tab directly; `#analytics?run=<id>` a certain day.

## What the page shows

**Three modes.** *Live* follows the running day, *History* shows a stored one, *Compare* shows two. The
page follows new data without moving a range you zoomed to.

**Two clocks.** The simulated farm runs 60 times faster than real time, so a day takes 24 minutes. The
page says which clock an axis uses (farm time or UTC). Energy and durations of the farm are computed
in farm time; delays of services in real time.

**Coverage.** Every figure is accompanied by the share of the day it was measured over:

| Shown as | Means |
| --- | --- |
| a plain number | measured over at least 90 % of the day |
| "partial" | 50 to 90 %. The number stands only for the observed part |
| "n/a", too little observed | less than 50 %. No number is shown |
| "n/a", not supported | nobody measures it on this farm |

Lines in the charts are interrupted where nothing was measured. A gap is never filled in and never
counted, and an unknown value is never shown as zero.

**Incomplete data.** If something was missing that matters for the figures (gaps, lost messages, readings
that stood still, a silent broker), a small link says "Incomplete data · View diagnostics". It opens
Diagnostics for the same run and tractor, and a button there leads back.

**The source** is always named: simulation, replay of a real recording, real telemetry, field devices,
or plain ROS 2 values. "Into Orion-LD by" says whether the readings came over ROS 2 and DDS or over
HTTP. Scenario forecasts stay in the Operations tab.

## Where the data come from

```text
devices, simulator, scheduler
   ├─ ROS 2 nodes ── Fast DDS ──┐
   └─ HTTP mirror ──────────────┴─► Orion-LD ─ notifications ─► history service ─► history.sqlite3
                                        ▲                             │                  │
                                        └── read back every 30 s ─────┘       /api/analytics ─► page
```

- Notifications carry a key of this installation; the receiver has no port on the computer, refuses
  everything else and has no way to act on anything. Commands (`FarmCommand`) are not subscribed to.
- Only attributes in the [catalogue](../harvest_integrations/analytics/catalog.py) are stored, with their
  units checked. Poses, images and camera views never are.
- Which way the readings take is described in [ros2-integration.md](ros2-integration.md#two-ways-into-the-broker).

### A run

A **run** is one farm day of one simulator session. It has an id made where the day begins, and every
reading and event carries it, so equal dates or tractor names never mix two days. A run records its
farm, engine, source, time scale and configuration, and why it ended:

| Ended because | Outcome |
| --- | --- |
| midnight; all work done, or none in hand | complete, or partial if something was left |
| `work_unfinished`: midnight has passed and the work in hand stands still | partial; the tasks are listed, and the next run continues them |
| "Run another farm day", engine stopped, service stopped | partial, unless the work was done |
| the end was never reported (power cut) | shown as interrupted, closed at its last reading |

A paused farm keeps its run, and the pause is not counted.

### Field inventory

Checked against the producers and the broker's answers. "Period" is that of HTTP; over DDS it is 1 s.

| Chart | Entity, attribute | Unit | Made by | Period | To know |
| --- | --- | --- | --- | --- | --- |
| Grid import | `FarmEnergySystem.gridDrawKw` | kW | meter (Modbus) | 2 s | resolution 0.1 |
| Grid cap | `gridCapKw` | kW | the farm's configuration, in the meter | 2 s | 10.5 on `pilot6_grid` |
| Solar | `pvKw`, `pvUsedKwh`, `pvCurtailedKw` | kW, kWh | meter | 2 s | output is not self-consumption |
| Price, tariff | `priceEurPerKwh`, `tariff` | €/kWh | meter | 2 s | holds until it changes |
| Import meter | `gridImportKwh` | kWh | meter, counts up | 2 s | returns to 0 at farm midnight |
| Unserved demand | `unmetKw`, `unmetKwh`, `unmetChargingKw` | kW, kWh | meter | 2 s | charging held back by the cap included |
| Battery level | `ElectricTractor.socPct` | % | tractor (OPC-UA) | 2 s | reported in steps of 0.01 %. In a simulation an [estimate](live-farm-simulation.md#tractor-batteries) from driving, PTO work, standby and charging |
| Battery energy | `energyKwh` | kWh | tractor | 2 s | energy **left**, not energy used |
| Charger power | `ChargingStation.powerKw` | kW | charger (Modbus) | 2 s | power **delivered**, not the rating |
| Charger occupied by | `occupiedBy` | – | charger | 2 s | stays set until the charge request ends |
| Loads | `EnergyConsumer.powerKw`, `shed` | kW | load (Modbus) | 2 s | measured consumption |
| Motion | `TractorMotion.speedMps`, `distanceM`, `activity`, `blockedReason`, … | m/s, m | simulator engine, 5 per second | 2 s | odometer over reported poses |
| Intent | `TractorMotion.intent`, `waitReason`, `waitUntilMin` | –, farm min | HARVEST: scheduler and charging policy, with the engine's report | 2 s | [what it is meant to do](#waiting-or-stalled), not what it does; absent from days recorded before |
| Task numbers | `FarmTaskBoard.taskCounts` | tasks | scheduler | 2 s | a snapshot; never counted as events |
| Task events | `FarmEvent` | – | scheduler | once each | numbered at the source, kept until delivered |
| Charging decisions | `FarmEvent` | – | charging policy | once each | only while [Return to charge](live-farm-simulation.md#return-to-charge) is on; each carries its reason in words |
| Real recording | `TractorTelemetry.*` | as recorded | ZETRABOT export | as recorded | original time stamps kept |

Each reading has the time its device was read (`observedAt`). A fresh time stamp of the entity alone
is not taken for a fresh measurement.

## Figures and their formulas

An interval between two readings counts only if it is at most 2.5 periods long (5 s at least), is not
inside a pause, and the farm clock moved plausibly. Between two readings a level is taken as a straight
line. 6 kW over 30 farm minutes is 3 kWh, however fast the farm clock runs.

| Figure | Formula |
| --- | --- |
| Energy imported | differences of the import meter, resets handled. Without a meter: Σ max(0, power) × farm time |
| Energy exported | Σ max(0, −power) × farm time |
| Cost | Σ imported energy of each interval × the price in force |
| Peak demand | highest measured import. Charts keep peaks when they are thinned out |
| Time above the cap | farm minutes with import > cap + 0.1 kW |
| Solar output / solar used | Σ output × time / the meter's own counter. Never equated |
| Charging time | farm minutes with more than 0.05 kW delivered, all chargers |
| Charger: delivered, occupied, utilisation | Σ power × time; minutes with a tractor; delivering ÷ observed time |
| Tractor: activity | minutes working, travelling, charging, waiting, blocked, idle, from the engine's reports |
| Tractor: utilisation | (working + travelling) ÷ observed time |
| Distance | odometer over reported positions. Never the planned route, nor the rocking of a blocked tractor |
| Battery change by activity | change of energy during each activity. Not shown for a constant signal |
| Charge received | Σ power × time of the chargers that reported this tractor, before the losses of charging |
| PTO work | farm minutes in which the engine reported work on a task that uses the PTO |
| Change of energy in the batteries | last − first energy of all tractors, plus last − first level × capacity of a stationary battery |
| Tasks completed, missed | events, each counted once by its id |
| Travel, charging and waiting before a task | what the tractor did between assignment and start |
| Energy per task | imported energy ÷ completed tasks, always beside the completion rate |

**Comparing.** Two days get a verdict only if

- farm, tractors, chargers, loads, cap, solar, storage, batteries, tariffs, tasks and source agree;
- they began with the same battery levels (within 2 points) and cover the same hours (within 15 minutes);
- both have ended, both were observed for at least 90 %, and both completed the same number of tasks;
- they left the same energy in the batteries (within 2 % of the import).

Otherwise the figures stand side by side with the reasons why no day is called better. A day never wins
by doing less, nor by starting full: on two days in a row the second one needs less, only because the
first has already charged the tractors.

![Two days in a row, side by side. No day is called better, because the second began with the batteries that the first had charged and covers other hours](media/analytics/compare-two-days.jpg)

## Alerts

An alert states what was measured, the limit, since when, on which equipment, and what to check. It
is a statement for a person: nothing on the farm changes because of one.

**One place for every event.** One table in
[`rules.py`](../harvest_integrations/analytics/rules.py) (`destination`) decides where an event is shown,
and every count, list, chart and filter uses it:

| Shown in | What |
| --- | --- |
| **Analytics** | the farm: stalls, missed deadlines, charging without delivery or held back by the supply, grid limits, PV far below the plan, an empty battery, a battery that does not follow its charge, a charge or a trip that is unusual for this farm |
| **Diagnostics → Communication** | the ways between the services: ROS 2, DDS, the broker, the history service, messages and task events that never arrived |
| **Diagnostics → Data quality and sources** | the readings: gaps, silent, late or frozen signals, power readings that do not add up, conflicting assignments, a battery level that stands still, and any rule this version does not know |

Counts are those of the whole run, not of the events loaded so far. Exports hold all events, wherever
they are shown. "Right now" in Diagnostics is the live state of the services; "In a stored run" is what
was recorded during the chosen day. `#diag?run=<id>` opens it for a certain day.

How all rules work:

- The condition must **hold** for a while before there is an alert, and be gone for a while (**clear**)
  before it is resolved.
- The same condition coming back soon (**rejoin**) continues the old alert with one more occurrence.
- Missing data opens nothing and resolves nothing. When the broker or the ROS 2 path fails, there is
  **one** alert about it and none about the equipment behind it.
- **A reading that is missing is never taken for zero.** A rule that needs it waits. Where a source
  does not carry a reading at all, the rule either does not judge or says in the alert what it could
  not know.
- An alert's id follows from run, rule, equipment and beginning, so a restart does not repeat it.
- Conditions of the farm are timed in farm minutes, motion and services in real seconds.

### Rule catalogue

| Rule | Severity | Raised when | Limits (default) | Not when |
| --- | --- | --- | --- | --- |
| `charging.no_delivery` | critical | a tractor is connected, asks for charge, and nothing is delivered. A source that does not report whether the supply holds charging back gets a **warning** that says so | `power_kw` 0.05 kW, `full_pct` 99.5 %, `hold` 5 farm min | battery full, charger switched off (tariff delay, operator). While the grid cap or missing power holds charging back, nothing is concluded: a charger without a share looks like a dead one (`charging.supply_limited` tells it). Neither when the supply's readings came before and are late now, nor when the readings of tractor and charger are of different moments, as while an outage is caught up |
| `charging.supply_limited` | info | the supply reports charging power that it holds back: the grid cap or, without a grid, PV and the stationary battery leave less than the chargers would deliver. The note names the chargers and what each delivers | `held_kw` 0.5 kW, `floor_kw` 0.05 kW, `hold` 10 farm min | the supply does not report it |
| `grid.offgrid_import` | critical | import on a farm without grid | `import_kw` 0.3 kW, `hold` 3 farm min | unserved demand, which is reported apart |
| `grid.over_cap` | warning | import above the active cap | `tolerance_kw` 0.2 kW, `hold` 2 farm min | – |
| `pv.below_expected` | warning | PV gives less than a fifth of what the farm's own plan expects for the hour (installed peak × configured hourly profile) | `expected_kw` 1 kW, `share_pct` 20 %, `hold` 10 farm min | the plan expects less than `expected_kw`; the run does not record its plan. The plan does not know the weather: a dull day and a fault look the same |
| `tractor.stalled` | warning | meant to travel – to its task, a charger or its waiting place – and the odometer stands still | `stalled_s` 45 s, `progress_m` 1 m, `arrived_m` 3 m | [waiting on purpose](#waiting-or-stalled): in the charger queue, charging, at work, no errand, battery empty; arriving, old position, pause; an intent that was reported and is not any more |
| `task.missed` | warning | the scheduler gave up tasks | – | – |
| `battery.empty` | warning | a battery is too empty to drive or work | `empty_pct` 2 %, `usable_pct` 3 % | – |
| `battery.inconsistent` | warning | over one charge the battery rose much less or more than delivered, its own use taken into account | `min_kwh` 2 kWh, `ratio_low` 0.6, `ratio_high` 1.25, `jump_kwh` 5 kWh | too little energy to judge, battery swapped |
| `assignment.conflict` | warning | one tractor at two chargers, or two tractors on one task | `together_ms` 1500 ms, `hold` 8 s | reports of different moments |
| `charger.occupancy` | info | a charger reports a tractor that the engine sees elsewhere | `floor_kw` 0.05 kW, `hold` 10 farm min | it still delivers; the two readings are of different moments |
| `power.balance` | warning | on HARVEST's own simulated farm, whose loads are all known: grid + PV − curtailed + storage differs from what loads and chargers take | `residual_kw` 0.5 kW, `share_pct` 5 %, `hold` 5 farm min | a real farm (the difference is what is not metered); a reading of the sum is missing or of another moment; a flow the farm has and does not report |
| `telemetry.stale` | warning | some equipment is silent while HARVEST is alive. The alert says which [kind of silence](#kinds-of-telemetry-trouble): `unavailable` or `missing` | `after_s` 15 s | the common path is down or came back less than `after_s` ago, pause |
| `telemetry.delayed` | info | readings arrive, each of them older than the quickest of this farm day by `late_s` or more. One note per source when all its devices are late | `late_s` 10 s, `hold` 20 s | two computers whose clocks disagree; silence |
| `telemetry.frozen` | warning | readings arrive with a clock or number that stands still | `after_s` 30 s | a value that merely repeats |
| `battery.constant` | warning | the level did not move at all, although driving, PTO work or a charge must have changed it | `change_pct` 0.1 %, `readings` 5; older days `busy_min` 60 farm min | standing still, with or without a task; use that a charge made up for; an empty or a full battery; missing inputs. [Older days](#days-from-before-the-batteries-reacted) are judged as before |
| `stat.charger_power` | info | [statistical, experimental](#what-is-unusual-statistical-experimental): a charge's mean power lies `deviation` spreads below what was usual for that charger and level | `deviation` 4, `min_min` 5 farm min | no baseline; the supply holds charging back or does not say; the first `min_min` of a charge |
| `stat.travel_pace` | info | statistical, experimental: a trip to a task took `deviation` spreads more time per metre than usual. Written on arrival, shown for `shown_min` | `deviation` 4, `shown_min` 30 farm min | no baseline; trips shorter than 20 m; a trip with a gap in its readings |
| `stat.reading_delay` | info | statistical, experimental: the readings of a source take `deviation` spreads longer to arrive than on earlier days | `deviation` 6, `hold` 30 s | no baseline; fewer than 10 readings of a device so far |
| `events.lost` | warning | a numbered event never arrived | `hold` 30 s | – |
| `fiware.degraded` | warning | the broker is silent, or nothing reaches it | `after_s` 20 s | no farm day runs |
| `history.dropped` | warning | the service had to drop data or could not write | `clear` 60 s | – |
| `dds.interrupted` | warning | this day's readings come over DDS and stopped. Judged on the form the day is made of: plain values that go on do not hide that the numbered documents stopped | `after_s` 10 s | ROS 2 was switched off, and Docker confirmed the stop |
| `dds.messages` | warning | messages lost, too large, or from a second publisher | `clear` 60 s | a number that arrives late fills its hole; an event too large for DDS whose whole record follows over HTTP |
| `ros.degraded` | warning | ROS 2 is wanted and does not deliver | `hold` 20 s | switched off; `dds.interrupted` already says it |

`GET /api/analytics/catalog` lists every limit with its permitted range. In `config.yaml`:

```yaml
analytics:
  rules:
    tractor.stalled: {stalled_s: 60}
    grid.over_cap: {severity: critical}
    battery.constant: {enabled: false}
```

A setting that makes no sense is ignored and named in Diagnostics, under "History service and context
broker". A rule that fails with an error is named there as well.

Why 45 s for a stall: on 24 simulated days a tractor that was fine never stood longer than 16 s, one that
was stuck stood 42 s or more ([case study](case-study-tractor3-stall.md#5-how-long-it-took-to-notice)).
Real tractors need their own measurement.

**A new rule** is a class with a `judge()` method in
[`rules.py`](../harvest_integrations/analytics/rules.py); persistence, recovery, identity and storage
are common to all.

### Waiting or stalled

A tractor that stands still away from its task is either stuck or waiting, and its pose cannot tell
which. HARVEST can: the scheduler knows the assignment, the charging policy knows who is queued. So
HARVEST says what every tractor is **meant** to be doing
([`intent.py`](../harvest_integrations/intent.py)), once for every engine, and the motion summary
carries it (`TractorMotion`: `intent`, `waitReason`, `waitUntilMin`; metrics `motion.intent`,
`motion.wait_reason`, `motion.wait_until_min`).

| `intent` | Meaning | `wait_reason` |
| --- | --- | --- |
| `idle` | nothing to do | `none` |
| `travel` | has somewhere to go: its task, a charger, its waiting place | `none` |
| `work` | at its task's work area | `none` |
| `charge` | at a charger | `charging`, or `charger_power`: asked for charge, none delivered yet |
| `wait` | stands still on purpose | `charger_queue`: needs a charge and no charger can be had |
| `stopped` | cannot go on by itself | `battery_empty` |

Only `travel` can be a stall. `tractor.stalled` therefore also finds a tractor that is stuck on its way
to a charger, without a task, which it could not before. A source that never reports an intent (an
older recording) is judged as before: assigned to a task and away from it counts as travelling.

`wait_until_min` is the farm minute at which a wait is due to end, and it is there only where HARVEST
itself has set that end: a request for charge is repeated after five farm minutes without delivery. No
end is ever estimated. A tractor in the queue waits until a charger is free, and nobody knows when.
In the broker the attribute `waitUntilMin` stays on the entity after that wait is over, with its old
`observedAt`; it counts only while `waitReason` is `charger_power`. The history takes no reading from
an old time stamp, so its series simply ends there.

A tractor with a full battery that still stands on its charger is `charge` / `charging` as long as the
charging policy keeps it there: the words say where it is meant to be, and the charger's own readings
say whether energy flows.

The engines' own word `activity` keeps its meaning: what a tractor was sent to do. "travelling" there
does not mean that it moves; the history never read it that way (the activity chart calls a tractor
with a task that stands still "waiting").

Measured on the invented farm of the tests: a tractor that stops gets **one** alert, 46 s after it
stopped (limit 45 s, readings every 2 s), however long it stands; six kinds of standing still on
purpose get none in five minutes.

Seen on live farm days of an isolated stack, one per engine
([`monitoring-live-4b.json`](evidence/monitoring-live-4b.json)): every motion row carried an intent;
with the charging policy on, a tractor stood in the charger queue for 141 s (MuJoCo) and 145 s (Isaac
Sim) and got no stall alert; the only alerts of those days were `charging.supply_limited`, as
information. No live day had a tractor that was really stuck, so the alert itself was seen in the
tests and in the recorded [Tractor 3 case](case-study-tractor3-stall.md) only.

### Kinds of telemetry trouble

| Kind | What happens | Where it shows |
| --- | --- | --- |
| delayed | readings arrive, but late | `telemetry.delayed`; the delay of every reading is stored with it |
| missing | nothing arrives and nobody says why | `telemetry.stale`, `class: missing` |
| unavailable | nothing arrives, and HARVEST reports that it cannot reach the device | `telemetry.stale`, `class: unavailable`; a gap `device_unreachable` |
| frozen | readings arrive with a clock or number that stands still | `telemetry.frozen` |
| recovered | the readings are back | the alert is resolved (`cleared`) at the moment they came back; the gap has its end |

### What is unusual (statistical, experimental)

The rules above check a limit. Three rules compare with **what was usual on this farm**
([`baselines.py`](../harvest_integrations/analytics/baselines.py)). They are marked
`method: statistical` and `experimental: true` in the catalogue and in every alert, their alerts are
notes (`info`), and they say what is unusual, not what is wrong.

- **Compared with:** completed farm days of the same farm, profile, engine and source at the same speed
  of the farm clock; the 20 newest at most.
- **Left out, and counted in the alert:** days observed for less than 90 % of their time or without a
  summary, days with an alert that casts doubt on their readings, days with a fault of the kind that
  is judged (a dead charger is no example of a usual charge), days whose raw readings have expired.
- **Needed:** at least 20 episodes from at least 5 farm days. With less nothing is judged;
  the reason names the numbers.
- **Measure:** the median and the median absolute deviation (MAD), which a few odd episodes do not
  move. The spread is 1.4826 × MAD and never less than an engineering tolerance, because figures that
  were all equal have a MAD of zero.

| Figure | An episode | Tolerance |
| --- | --- | --- |
| delivered power of a charge | one charge at one charger and one level, its first and last reading left out, at least five farm minutes long, the supply holding nothing back | 0.2 kW or 5 % |
| time per distance on the way to a task | one trip, from the first report that names the task to the first one at it, at least 20 m; all tractors together | 0.05 farm min per 100 m or 10 % |
| delay of readings | one device's median delay over a farm day, readings caught up after an outage left out | 250 ms or 20 % |

An alert shows the range it was held against, what was observed, the number of episodes and farm days,
the period they come from, what was left out, and the deviation in spreads and in per cent:

```json
"context": {"baseline": {"of": "delivered power of a charge", "key": "charger_1|full", "unit": "kW",
    "median": 6.1, "mad": 0.05, "spread": 0.305, "expected_range": [4.88, 7.32],
    "episodes": 20, "farm_days": 5, "period": {"from_ms": 1779861600000, "to_ms": 1780207200000},
    "left_out": {}, "experimental": true},
  "deviation_spreads": -10.16, "deviation_pct": -50.8}
```

Not claimed: nothing is fitted or tuned on outcomes, and no rule has been checked against faults that
really happened. Assignment-to-start delay and PV against comparable daylight are not judged this
way: one episode per task or hour and day would need twenty comparable days first
(`pv.below_expected` compares PV with the plan instead).

### Days from before the batteries reacted

Until Phase 4A.1 a simulated battery changed only by charging and vehicle-to-load. A run therefore
records the energy model of its devices, as they state it themselves (`energy_model` in its
configuration), and every day is judged by its own:

| The run recorded | What the battery chart says | When `battery.constant` speaks |
| --- | --- | --- |
| an energy model | that the lines are an estimate, and the values used | a warning, if the distance, PTO work and charge stored in the same run must have changed the level by at least 0.1 %, and five more readings still show the old one |
| none (every day up to Phase 4A) | that only charging and V2L changed a battery, so a flat line is what to expect | a note, after 60 farm minutes of driving and work without a change, as before |

An assigned tractor that does not move is no evidence, and neither is a level that a charge kept up. Stored
alerts keep the explanation of the rule version that raised them.

### Showing a fault

Faults are never put into a normal farm. A marked variant of the device simulator has one built in:
charger 1 delivers nothing from 09:20 to 10:40. Its farm is called "TEST FIXTURE", and that name
stands on every day it leaves behind.

In seconds, without Docker:

```bash
.venv/bin/python -m unittest tests.test_fault_demonstration
```

That day also has a charger that is switched off on purpose, 40 s without the broker and 40 s without
any device. Each fault raises one alert, the intended pause none, and nothing else is alarmed. The
fixture's grid connection is small on purpose, so every charge of that day gets less than it asks for:
that is told as information (`charging.supply_limited`, once for each stretch of it), not as a fault.

In the browser, in a stack beside your own:

```bash
export COMPOSE_PROJECT_NAME=harvest-faults HARVEST_PORT=8775 ORION_PORT=1036 ROS_DOMAIN_ID=61
export HARVEST_CONTROL_DIR=/tmp/harvest-faults/control HARVEST_ISAAC_RUN_DIR=/tmp/harvest-faults/run
export HARVEST_ISAAC_PREVIEW_DIR=/tmp/harvest-faults/preview
export HARVEST_CONFIG_PROFILE=tests/fixtures/faulty_farm.yaml
export COMPOSE_FILE=docker-compose.yml:tests/fixtures/faulty_farm.compose.yml
./run_harvest_dashboard.sh              # http://localhost:8775, farm profile "Launch configuration"
```

Start *Lightweight CPU*, wait until the tractors are there, and send tractor 3 to charge before 09:20.
An earlier request is lost, because the day begins with new devices:

```bash
curl -X POST http://localhost:8775/api/fleet/command -H 'Content-Type: application/json' \
     -d '{"commands": [{"type": "request_charge", "target_id": "tractor_3"}]}'
docker compose --profile fiware stop -t 2 orion      # an outage of the broker, if you want one
docker compose --profile fiware start orion
docker compose --profile devices pause farm-sim      # all devices hang
docker compose --profile devices unpause farm-sim
./run_harvest_dashboard.sh stop                      # in the same terminal, when done
```

![The marked fixture day: charger 1 delivers nothing from 09:20 to 10:40. One critical alert highlights that time in every chart and lists the readings behind it. The two later warnings are the broker outage and the silent devices](media/analytics/test-fixture-charger-fault.jpg)

*Simulated fault, not a real one: the farm in the picture is called "TEST FIXTURE". The picture is
older than the informational alerts about the limited supply, which the list shows as well now.*

## API

`GET` only, same origin, JSON with `"schema": "harvest-analytics/1"`. Unknown parameters, runs and
metrics are refused.

| Path | Parameters | Returns |
| --- | --- | --- |
| `/api/analytics/runs` | `limit`, `cursor`, `source`, `profile`, `engine`, `state` | runs, newest first, in pages |
| `/api/analytics/summary` | `run_id` | all figures of a run, coverage, data quality; `reliability` (`complete`, `reasons`) and `losses` (messages and readings that never arrived) |
| `/api/analytics/series` | `run_id`, `metric`, `asset_id`, `start`, `end`, `clock`, `max_points` | time series with unit, gaps and origin, thinned on the server with peaks kept |
| `/api/analytics/events` | `run_id`, `kind`, `subject`, `asset_id`, `limit`, `cursor` | task, run and charging events |
| `/api/analytics/alerts` | `run_id`, `destination`, `state`, `severity`, `category`, `asset_id`, `tractor`, `alert_id`, `order`, `limit`, `cursor` | alerts with evidence, limits, `seconds_to_detect` and `destination`; `counts` of the whole run |
| `/api/analytics/compare` | `run_id`, `with` | two summaries, the differences, `stored_kwh` (the energy each day added to the batteries), and whether a verdict is fair |
| `/api/analytics/catalog` | – | metrics with units and origin; rules with limits |
| `/api/analytics/health` | – | service, broker, subscriptions, DDS sources, gaps, storage |
| `/api/analytics/export` | `run_id`, `what`, `format`, `metric`, `asset_id`, `start`, `end`, `clock` | a file |

`destination` is `analytics`, `communication` or `data_quality`; it, `state`, `severity` and `category`
take several values with commas. `order=open_first` puts open alerts before resolved ones. `counts`
follow `destination`, `asset_id` and `tractor`, but not `state`, `severity` or the page.

Without `run_id` the running day is meant, else the newest. `clock` is `farm` (minutes since the
day's midnight) or `utc` (milliseconds or ISO time) for `start` and `end`. An answer that cannot be given
has `"available": false`, a `reason` and a sentence for people.

```bash
curl -s "http://localhost:8765/api/analytics/series?metric=grid.draw_kw,grid.cap_kw&max_points=300"
```

### Export

`what` is `samples`, `events`, `alerts` or `summary`; `format` is `csv` or `json`. Every row has the run,
equipment, unit, UTC time, farm time, quality, the FIWARE entity and attribute, and how it came
(`origin`: `http` or `dds`, with publisher and number). Two more values are possible, and neither is ever
replaced by a guess:

- `mixed`: a 15-minute value made of readings of both ways. Single readings expire after `raw_days`
  (below); what is left of a day then says for each value which way its readings came.
- `unknown`: a summary made before this was counted (before Phase 4B), or a reading whose message is no
  longer known.

An event of which only the outline arrived, because it was too large for one DDS message and its whole
record has not come over HTTP yet, names in the column `missing` what it lacks.

Text that a spreadsheet would run as a formula gets an
apostrophe in front, and so does text that begins with one: removing the first apostrophe gives the
original back. The CSV is UTF-8 without a byte order mark; Excel has to be told so when it imports it.

## Storage, retention, backup, deletion

One SQLite file in the Docker volume `harvest_history`, written by one process. It survives
`./run_harvest_dashboard.sh stop`, new containers and new versions; the schema is upgraded at the start.

| Setting in `config.yaml`, `analytics.retention` | Default | Environment |
| --- | --- | --- |
| `raw_days`: every reading | 14 | `HARVEST_HISTORY_RAW_DAYS` |
| `rollup_days`: 15-minute values (mean, lowest, highest), figures, events, alerts | 365 | `HARVEST_HISTORY_ROLLUP_DAYS` |
| `max_size_mb`: above this the oldest days give up their single readings early | 2048 | `HARVEST_HISTORY_MAX_MB` |

Measured on `pilot6_grid`: a farm day needs about 5 MB with readings over ROS 2 (every second) and about
3 MB over HTTP (every two seconds). Running without a pause is 60 farm days in 24 hours, about 320 or
160 MB. At that pace the 2 GB last for six days or more; then the oldest days keep their 15-minute
values. The page shows the current size.

```bash
# a copy, also while HARVEST runs
docker compose --profile fiware exec history python -c \
  "import sqlite3; a = sqlite3.connect('file:/var/lib/harvest-history/history.sqlite3?mode=ro', uri=True); \
   b = sqlite3.connect('/tmp/copy.sqlite3'); a.backup(b)"
docker compose --profile fiware cp history:/tmp/copy.sqlite3 ./history-copy.sqlite3

./run_harvest_dashboard.sh clean             # deletes the broker's entities, keeps the history
./run_harvest_dashboard.sh clean --history   # deletes the history too, for good
```

## After a failure

| What fails | The farm | The history | Afterwards |
| --- | --- | --- | --- |
| Orion-LD | runs on | a gap, one alert | resumes by itself. Events are delivered later from their outbox; readings are not made up. Over DDS a short outage loses nothing ([measured](dds-fiware-experimental-validation.md#8-what-can-be-lost)) |
| History service | runs on | a gap | restarts by itself, renews its subscriptions without doubling them, reads the current state back |
| HTTP mirror | runs on | goes on over DDS; without ROS 2 a gap | resumes; events follow |
| A ROS 2 node crashes | runs on | about 3 s without readings, too short for a gap or an alert | it is started again by itself; the same day goes on |
| ROS 2 stays away | runs on | a gap, one alert. The mirror does not step in unasked: a node that fell silent is not a node that was switched off | resumes; or switch ROS 2 off in Diagnostics. Once Docker confirms the stop, the mirror supplies the readings from that moment on |
| The broker stops notifying the history of one of the two forms over DDS (documents, plain values) | runs on | that form is read back every second; what came in between two readings counts as missing. Diagnostics: `degraded`, with the form | the subscription is renewed by itself |
| A second history service uses the same broker | runs on | each takes the other's subscriptions every 10 s, so both are read back half of the time | Diagnostics names the other receiver ("contested"). Give each its own broker, or stop one |
| Devices are off, hang or are cut off | runs on with their last state. A command to them is refused within 1.5 s, and they hold up nobody else | a gap for these devices, one alert that names them | resumes by itself |
| HARVEST itself | the simulator goes on with its last goals | a gap; the day so far is closed as "HARVEST was stopped" | the rest of the day is a run of its own |
| Disk full | runs on | writing stops, alert when it works again | resumes |

Events are numbered at their source and kept there until delivered: at most 5,000 of them and at most
7 days. Older ones are lost, and the hole in the numbers says so. A power cut can lose the events of the
last milliseconds.

The history keeps three families of events: of the run (`run.started`, …), of tasks
(`task.completed`, …) and, since Phase 4B, of the charging policy (`charging.needs_charge`,
`charging.returning`, `charging.queued`, `charging.asks_for_charge`, `charging.charging`,
`charging.yields`, `charging.released_for_work`, … : the tractor, the charger and the reason). They
are listed with the run's other events and are in its exports; no figure and no alert is computed
from them yet. An event of a family the history does not know is refused, and its number then
counts as lost. A history service that was started before the update therefore has to be started
again with it (the launcher does that) before Return to charge is switched on.

The history begins when the service first ran. "History since" in Diagnostics shows that
moment; nothing before it is available, and nothing is filled in from elsewhere.

## Limits

- Between two readings (1 s over DDS, 2 s over HTTP) up to two farm minutes pass. Task events are exact;
  a short peak between two readings is not seen.
- The energy a simulated tractor uses is an estimate from configured values per kilometre, hour and
  task. It is good for comparing days of one farm, not for the consumption of a real tractor.
- Alerts compare with fixed limits. Three experimental rules compare with earlier comparable days of
  the same farm ([What is unusual](#what-is-unusual-statistical-experimental)); they were never checked
  against a real fault, and nothing else is learnt from earlier days.
- Everything here was tested with simulated farms and with a replayed real recording, never with a
  tractor connected.

## Tests

```bash
.venv/bin/python -m unittest tests.test_analytics_kpis tests.test_analytics_rules tests.test_analytics_api \
    tests.test_history_store tests.test_history_collector tests.test_run_history tests.test_dds_history
.venv/bin/python -m unittest tests.test_monitoring tests.test_fault_demonstration   # waiting or stalled, gaps, PV, balance, what is unusual
.venv/bin/python -m unittest tests.test_live_energy tests.test_live_energy_days
.venv/bin/python -m unittest tests.test_analytics_browser tests.test_diagnostics_browser   # need Playwright and Chromium
.venv/bin/python scripts/validate_stack.py                      # a running stack, end to end; sends test commands
```
