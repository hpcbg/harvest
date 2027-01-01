# External integrations and Docker deployment

Fleet control interface, DeviceIO (Modbus / OPC-UA), FIWARE / NGSI-LD, ROS 2, Isaac Sim, the launcher and the Diagnostics view. Real ZETRABOT telemetry has its own page: [telemetry.md](telemetry.md).

## Fleet Control Interface

The `harvest_control/` package provides the **transport-agnostic boundary** between the decision layer (scheduler / MARL agents) and the plant — the pilot6 simulation today, the real ZETRABOT tractors in Stage 3.

```
decision layer  -->  FleetInterface  -->  { SimulationFleetInterface  (now)
                                         { Ros2FleetInterface          (Stage 3)
```

The decision layer only ever calls three methods, so the control logic validated here carries over to the September field deployment **without modification**:

| Method | Direction | Description |
|---|---|---|
| `snapshot()` | plant → decision | Returns `FleetSnapshot`: grid state, all tractor/charger/load states |
| `submit(cmds)` | decision → plant | Issues a batch of `Command` objects; returns one `CommandAck` per command |
| `advance(minutes)` | — | Steps a simulation backend forward (no-op on real hardware) |

### Command types

| Command | Effect |
|---|---|
| `Command.request_charge(tractor_id)` | Dock a tractor and start drawing power |
| `Command.request_charge(tractor_id, charger_id)` | The same at a named charger (`"value": "charger_2"` on the wire). A charger that is taken is waited for; it is not exchanged for another one |
| `Command.release_charge(tractor_id)` | Stop charging / undock |
| `Command.set_charger_level(charger_id, level)` | `OFF` / `HALF` (~50 % rated) / `FULL` |
| `Command.assign_task(tractor_id, task_id)` | Begin a new farm task |
| `Command.preempt_task(tractor_id)` | Interrupt the current task |
| `Command.shed_load(load_id)` | Suppress a deferrable consumer |
| `Command.restore_load(load_id)` | Re-enable a previously shed consumer |

### TPI2 demo — 100 % autonomous control

```bash
# from the repo root
python -m harvest_control.demo_autonomous_control            # nominal day
python -m harvest_control.demo_autonomous_control --events   # with 4 mid-day plan changes
```

The demo drives a full simulated day with a tariff/PV/headroom-aware policy — no human in the loop. Output:

```
decisions executed              : 31
without manual intervention     : 100.0 %   (TPI2 target >= 70 %)
peak grid draw                  : 10.53 kW (cap 10.5 kW)
final state of charge           : {'T1': 85.5, 'T2': 88.1, 'T3': 85.7}
execution log written           : execution_log.csv
```

With `--events`, all four mid-day disruptions (urgent task injection, tractor breakdown, grid cap reduction, grid cap restore) are handled autonomously:

```
dynamic events handled          :
   - 10:00 emergency task injected
   - 13:30 Tractor 2 breakdown
   - 16:00 grid cap -> 7 kW
   - 18:00 grid cap restored
```

`execution_log.csv` (written to the current directory) is the TPI2 evidence file: one row per actuation command, with `manual_intervention: false` on every row.

### Wiring to the pilot6 engine

`SimulationFleetInterface` uses a compact built-in reference sim when constructed with no arguments. To wrap the real pilot6 engine instead, pass it and a set of `Adapters` callables:

```python
from harvest_control import SimulationFleetInterface, Adapters, TractorState, GridState

iface = SimulationFleetInterface(env=my_pilot6_env, adapters=Adapters(
    read_tractors = lambda env: [TractorState(t.id, t.soc_pct, t.kwh, t.online,
                                               t.charging, t.task) for t in env.tractors],
    read_chargers = lambda env: [...],
    read_loads    = lambda env: [...],
    read_grid     = lambda env: GridState(env.clock, env.grid_kw, env.cap,
                                          env.pv, env.tariff, env.price),
    apply_command = lambda env, c: env.handle(c),
    step          = lambda env, mins: env.step(mins),
))
```

### ROS 2 (Stage 3)

HARVEST's ROS 2 nodes live in `ros2_ws/src/harvest_ros` and run in a container, so
ROS never needs to be installed on the host.  They publish the live farm on
`/harvest/*` topics for every simulation engine; Orion-LD takes the mapped topics
in over DDS.  Topics, types, frames, clocks and the switch in Diagnostics are
described in **[ros2-integration.md](ros2-integration.md)**.  Custom
`harvest_msgs` remain deferred until the ZETRABOT signal set is confirmed.

`harvest_control/ros2_bridge.py` remains as the in-process skeleton variant
for a future `Ros2FleetInterface` running *inside* a ROS-native deployment;
the containerised nodes are the recommended path today.

## External Integrations & Docker Deployment

The `harvest_integrations` package connects HARVEST to industrial/agricultural
field devices (Modbus TCP, OPC-UA), to FIWARE (NGSI-LD context broker) and to
ROS 2 — while keeping HARVEST's semantic device-agent model
(`harvest_control`) the single authoritative domain model.  Everything in this
section is **optional**: `python main.py`, `python server.py`, MARL, the
predictor and ROI run unchanged without any of it.

Architecture (protocol abstraction adapted from TEMPO's adapter seam; Docker
orchestration, single-command startup and the state-mirror broker pattern
adapted from WISEPACK):

```
   external FIWARE apps     history + Analytics        other ROS 2 programs
        │ NGSI-LD (HTTP)          ▲ notifications             │ DDS
        v                         │                           v
  +---------------------------------+      DDS      +---------------------+
  | Orion-LD with its DDS module    | <------------ |  HARVEST's ROS 2    |
  | + MongoDB                       |  19 topics    |  nodes (optional)   |
  +---------------------------------+               +----------+----------+
        ▲ mirror          │ PATCH FarmCommand                  │ GET /api/*
        │ (HTTP)          v                                    │   docker compose
  +---------------------------------+                          │   profiles:
  |  fiware-sync daemon             |                          │     fiware
  +---------------+-----------------+                          │     ros2-telemetry
                  │ /api/fleet/*                               │     devices
                  └──────────────────┬─────────────────────────┘
                          +----------+----------+
                          |  server.py          |
                          |  FleetRuntime       |
                          +----------+----------+
                                     │ FleetInterface (harvest_control)
                 +-------------------+--------------------+
                 v                                        v
     SimulationFleetInterface                DeviceFleetInterface
     (reference sim, zero deps)              (DeviceIO seam: Modbus / OPC-UA /
                                              fake / register_protocol(...))
                                                          │
                                             farm-sim container *or* real
                                             chargers, loads, tractor BMS
```

### One-command startup

```bash
./run_harvest_dashboard.sh
```

That is the whole startup: open the URL it prints and click **Start simulation** on
the Live Farm tab when you want the simulator.  The explicit modes below remain for
automation and compatibility (`./run_harvest_dashboard.sh <mode>`); nothing in the
dashboard or the onboarding needs them.  The `dashboard` and `isaac` modes also prepare
the MuJoCo CPU engine in the background on the first launch
([how, and how to switch it off](live-farm-simulation.md#how-mujoco-is-set-up)).

| Mode | What runs | Fleet backend |
|---|---|---|
| `dashboard` *(default)* | Dashboard, farm-device simulator, Orion-LD/MongoDB/NGSI-LD sync, the history behind the Analytics tab, HARVEST's ROS 2 node if its image is there ([switch](ros2-integration.md)), and the **host controller** — with every simulator left **stopped** until Start simulation is clicked. Published on `127.0.0.1` only | `devices` |
| `lite` | `server.py` on the host, no Docker (original behaviour) | lazy `sim` |
| `core` | Dashboard/API container only | `sim` |
| `devices` | + farm-device simulator (real Modbus TCP + OPC-UA on the wire) | `devices` |
| `fiware` | + Orion-LD, MongoDB, NGSI-LD sync daemon, history (the default before `dashboard` existed) | `devices` |
| `full` | + HARVEST's ROS 2 nodes, which here also accept fleet commands from ROS 2 programs on the project's network | `devices` |
| `isaac` | the `dashboard` services with real Isaac Sim started at once through the same controller, published on all interfaces as before (`HARVEST_ISAAC_AUTOSTART=0` leaves it stopped) | `devices` |
| `isaac-demo` | isaac + a GPU-free simulator stand-in — the full HARVEST→ROS 2→simulator loop with no Isaac install | `devices` |
| `replay --file <csv> [--speed N] [--stack <mode>]` | **Real ZETRABOT telemetry** replayed on its original timestamps (see [telemetry.md](telemetry.md)); `lite` unless `--stack` names a mode above | as per stack |

`./run_harvest_dashboard.sh stop` tears everything down; `status` and
`logs [service]` are also available.  After every successful start the
launcher prints (and, if the stack is already up, re-prints) the
`HARVEST is up` summary box with the dashboard URL and the stop/logs/validate
commands.  Then validate the running stack end-to-end (exit code = number of
failed checks):

```bash
./validate_harvest_stack.sh
```

### Live fleet API

`server.py` gains three endpoints (created lazily — plain dashboard usage
starts no background fleet):

| Endpoint | Description |
|---|---|
| `GET /api/fleet/snapshot` | Current fleet state as `harvest-fleet/1.0` JSON |
| `POST /api/fleet/command` | `{"commands": [{"type": "shed_load", "target_id": "...", "value": ...}]}` → one ack per command |
| `GET /api/fleet/status` | Active backend (`sim` \| `devices`) |

The same JSON schema (`harvest_integrations/codec.py`) is used on the FIWARE
command entity and the ROS topics, so the three transports cannot drift apart.

### Return to charge

The policy that sends simulated tractors back to a charger
([what it does](live-farm-simulation.md#return-to-charge)) is read and steered here.
It is shipped switched off.

| Endpoint | Description |
|---|---|
| `GET /api/charging` | `harvest-charging/1.0`: `enabled`, `active` and `inactive_reason`, the `settings` in use, every tractor (`state`, `mode`, `need`, `charger`, `reason`, `return_at_pct`, `queue_position`), every charger (`occupied_by`, `kept_for`, `being_left_by`), the `queue`, the last 60 `events` and the tasks that wait to be continued |
| `POST /api/charging` | `{"enabled": true}` switches it. `{"settings": {"reserve_pct": 12}}` changes settings while the farm runs: all of them or, if one value is wrong, none. `{"tractor": "tractor_2", "action": "charge", "charger": "charger_1"}` is for one tractor; actions are `charge`, `release`, `manual` and `auto` |
| `GET /api/tasks`, `GET /api/tasks/goals` | carry it too: the first as the Live Farm page shows it (`charging`), the second as the places the engine is to drive to |

```bash
curl -s http://localhost:8765/api/charging | python3 -m json.tool | head -30
curl -s -X POST http://localhost:8765/api/charging -H 'Content-Type: application/json' \
     -d '{"enabled": true}'
curl -s -X POST http://localhost:8765/api/charging -H 'Content-Type: application/json' \
     -d '{"tractor": "tractor_3", "action": "manual"}'
```

A request is answered `200` with `accepted: true` and the new document, or `400` with
`accepted: false` and the `reason` in words. Nothing moves at once: the policy acts at its next
look at the farm, once a second. Nothing is written to a file, so a restart begins with the
configuration (`integrations.charging_policy`) or `HARVEST_AUTO_CHARGE` again.

**Who may ask.** Like `/api/fleet/command`, `POST /api/charging` asks for no sign-in: who reaches
the port is decided by where the launcher published it (this computer only, in the default
mode). A browser that says the request comes from another site is refused (`403`), and a
cross-origin preflight is given no permission. The Live Farm page itself sends
`POST /api/simulator/charging`, which needs an operator like every other action on that page.

**It stays in the simulation.** With real field devices as the fleet the policy reports
`active: false` and commands nothing, unless `allow_field_devices: true` is configured. What it
decides reaches the devices as ordinary `request_charge` and `release_charge` commands, so the
command ledger, FIWARE and ROS 2 see them like anybody else's. Each decision is also an event of
the run (`charging.<name>`, [analytics.md](analytics.md)).

### Device / protocol abstraction (Modbus, OPC-UA)

`harvest_integrations/devices` adapts TEMPO's `CellIO` pattern: the single
seam is `DeviceIO` (`read() -> {point: value}`, `write(point, value)`), and
*where* a point lives on the wire is configuration (`PointSpec`: register
address / node name, scale, writability), not code.  Protocol backends are
looked up in a registry:

```python
from harvest_integrations.devices import register_protocol
register_protocol("mqtt", MyMqttDeviceIO.from_endpoint)   # no core changes
```

`DeviceFleetInterface` composes one `DeviceIO` per endpoint into the standard
`FleetInterface` contract — the decision layer cannot tell it apart from the
simulation.  Device identity/count derive from `config.yaml`'s existing
`tractors.fleet` / `charging.stations` / `energy_consumers` sections; hosts
and ports live under `integrations.fleet` (env overrides
`HARVEST_FLEET_BACKEND`, `HARVEST_MODBUS_HOST`, `HARVEST_MODBUS_PORT`,
`HARVEST_OPCUA_ENDPOINT`).

The bundled simulator (`python -m harvest_integrations.simulators.farm_sim`)
serves **both protocols from one farm state** — chargers/loads/grid meter as
Modbus holding registers, tractor BMS as OPC-UA nodes — so a charge request
written over OPC-UA becomes charger power on the Modbus side within a tick.
The simulated tractor takes the request back itself when it is full and is given a
task ([batteries](live-farm-simulation.md#tractor-batteries)).
A charge at a named charger is one more writable node of the tractor, `Charge_Target`
(the charger's number, 0 for "the first free one"), written before `Charge_Request`. It
is optional: a device server without it is not asked, and takes the first free charger as
before.
Register/node maps are documented in
`harvest_integrations/simulators/modbus_server.py` and `opcua_server.py`.

A device server that does not answer for 1.5 s holds up nobody: its devices count
as unreachable (Diagnostics says so), the others go on, and commands to it are
refused at once until it answers again.

### FIWARE / NGSI-LD

The `fiware-sync` daemon mirrors each fleet snapshot into Orion-LD as NGSI-LD
entities (SAREF-aligned, documented in `harvest_integrations/fiware/entities.py`):

| Entity | Content |
|---|---|
| `urn:ngsi-ld:ElectricTractor:<id>` | SoC, energy, availability, charging/V2L state, position |
| `urn:ngsi-ld:ChargingStation:<id>` | level, power, occupancy |
| `urn:ngsi-ld:EnergyConsumer:<id>` | name, shed state, power |
| `urn:ngsi-ld:FarmEnergySystem:main` | grid draw/cap, PV, tariff, price |
| `urn:ngsi-ld:FarmCommand:main` | **inbound**: `command` attr; `lastNonce`/`lastResult` write-back |
| `urn:ngsi-ld:TractorMotion:<id>` | speed, odometer, activity, whether it is blocked and why, as the running engine reported it; and what HARVEST means it to do and why it stands still (`intent`, `waitReason`, `waitUntilMin`, see [analytics.md](analytics.md#waiting-or-stalled)) |
| `urn:ngsi-ld:FarmTaskBoard:main` | the day's tasks by state, who works on what |
| `urn:ngsi-ld:FarmRun:<run id>`, `FarmEvent:<event id>`, `FarmEventStream:<id>` | the farm day the data belong to, and its task events, each once and numbered |
| `urn:ngsi-ld:IntegrationHealth:<name>` | whether an integration is wanted, and whether it works |
| `urn:ngsi-ld:TractorTelemetry:<id>` | a replayed or live real tractor ([telemetry.md](telemetry.md)) |
| `urn:ngsi-ld:RosGridTelemetry:…`, `RosTractorTelemetry:…` and others | written by the broker itself from ROS 2 topics ([ros2-integration.md](ros2-integration.md#from-a-topic-to-an-attribute)); never by the daemon |
| `urn:ngsi-ld:FarmSimulation:isaac` | optional Isaac Sim layer: simulator kind/state, synced entities, per-tractor physical state, which tractors physically docked, robot model, whether a live view is being served (mirrored only while its bridge is alive) |

Telemetry attributes carry `observedAt` (when the device was read) and
`unitCode`; the broker holds *current state*.  Its history is kept by a service of
its own, which the broker notifies ([analytics.md](analytics.md)).  External systems actuate the farm by PATCHing
the command entity:

```bash
curl -X PATCH http://localhost:1026/ngsi-ld/v1/entities/urn:ngsi-ld:FarmCommand:main/attrs \
  -H 'Content-Type: application/json' \
  -d '{"command": {"type": "Property", "value":
        "{\"nonce\": \"n42\", \"commands\": [{\"type\": \"shed_load\", \"target_id\": \"workshop_tools\"}]}"}}'
```

The daemon receives it via an NGSI-LD subscription (plus a polling fallback
that survives broker-cannot-reach-daemon topologies), forwards it to
`POST /api/fleet/command`, and writes the acks back into `lastResult`.
Each nonce is executed once, however often and on whichever way it arrives, so
give every command a new one.  The broker never touches HARVEST state directly.

**One command, one effect.**  A broker, a bridge or a client that tries again
can deliver a command twice, and "start charging" twice may also be meant
twice.  So the sender names it:

```bash
curl -X POST http://localhost:8765/api/fleet/command -H 'Content-Type: application/json' \
  -d '{"command_id": "shed-2026-06-01-a", "commands": [{"type": "shed_load", "target_id": "workshop_tools"}]}'
curl "http://localhost:8765/api/fleet/command?command_id=shed-2026-06-01-a"   # what became of it
```

| Answer | `state` | Meaning |
| --- | --- | --- |
| 200 | `done` | carried out now, or before (`"duplicate": true`, with the first answer) |
| 400 | `rejected` | not a command, or not a name (1 to 128 characters of `A-Z a-z 0-9 _ . : -`). Nothing was done |
| 409 | `conflict` | the name was used for another command. Nothing was done |
| 409 | `failed`, `indeterminate` | a repetition of a command whose first delivery ended with an error, or during which HARVEST stopped. What it did is not known, and it is **not tried again** under this name |
| 500 | `failed` | the fleet raised an error just now |
| 503 | `executing`, `unavailable` | still being carried out, or the record cannot be written. Nothing was done by this request; send it again under the same name |

HARVEST writes the name down before it touches the fleet.  The record is kept
in `commands.sqlite3` under `HARVEST_STATE_DIR` (set in the containers) and
survives a restart: the newest 5,000 names, for 30 days.  Without that folder it
lives as long as the process, and `GET /api/fleet/command` says which
(`durable`).  A command without `command_id` is carried out as often as it is
sent, as before.

A `FarmCommand` is named by its nonce (`fiware:<nonce>`).  One **without a
nonce is refused**, and `lastResult` says why.  If HARVEST does not answer, the
daemon offers the command again under the same name for 60 s and then stops;
the acknowledgement to the broker is repeated on its own, without the fleet.

### ROS 2 topics

They have their own page: **[ros2-integration.md](ros2-integration.md)** (topics, types,
units, frames, clocks, QoS, how they reach Orion-LD over DDS, how to write a
subscriber).  The topics that existed before keep their names and types:

| Topic | Type | QoS |
|---|---|---|
| `/harvest/fleet/snapshot` | `String` (fleet JSON) | reliable, latched |
| `/harvest/fleet/command` | `String` (command JSON, inbound, `full` and `isaac` modes only) | reliable |
| `/harvest/fleet/ack` | `String` (acks) | reliable, latched |
| `/harvest/grid/draw_kw`, `/harvest/grid/pv_kw`, `/harvest/grid/price_eur_per_kwh` | `Float32` | reliable, latched (before Phase 4: best-effort) |
| `/harvest/grid/tariff` | `String` | reliable, latched |
| `/harvest/tractors/<id>/soc_pct` | `Float32` | reliable, latched (before Phase 4: best-effort) |

### Simulator control

> Phase 2 added engine and farm-profile choices, a Stop action, the Browser 3D and
> Farm map views and camera panning. Those are described in
> [live-farm-simulation.md](live-farm-simulation.md); this section covers the
> controller, access rules and the Isaac Sim path, which are unchanged.

The dashboard runs in a container; Isaac Sim runs on the GPU host.  Start
simulation and the camera controls cross that boundary on one narrow path:

```text
browser ──HTTPS/HTTP──► server.py (container)                 host
  click                  authorises: operator? same origin?    ┌──────────────────────────────┐
                         JSON? CSRF token? size? rate?         │ harvest_integrations.control │
                              │ fixed operations only          │  controller (your user,      │
                              └── Unix socket ─────────────────►  no privileges)              │
                                  /run/harvest-control (ro)    │    │ fixed argv + env,       │
                                                               │    ▼ own process group      │
 /run/harvest-preview (ro) ◄── frames ─────────────────────────│  scripts/run_isaac_sim.sh   │
                                                               └──────────────────────────────┘
```

* **The controller** (`python3 -m harvest_integrations.control serve`, standard library
  only) is started by the launcher *before* Compose, as you.  It listens on a Unix
  socket in a `0700` directory (`/tmp/harvest-control-<uid>`, `HARVEST_CONTROL_DIR`)
  that is bind-mounted, read-only, into the `harvest` service and nowhere else — the
  directory rather than the socket file, so a restarted controller's new socket is
  visible without recreating the container.  Every connection's peer credentials are
  checked (your uid, or root, which is what the container process is).  There is no
  Docker socket, no privileged container, no extra listening port and no shell.
* **A few fixed operations**: `status`, `choices`, `start`, `stop`, `camera`, `onboard`
  and `ros` (switches the optional ROS 2 node on or off).  Command lines and environment
  are fixed when the controller starts; a request carries none.
* **One owner.**  The launcher's `isaac`, `isaac-stop` and `isaac-restart` and the
  browser's button all call the same `SimulatorManager` under one interprocess lock
  (`flock`), and identify the simulator by pid **and** kernel start time.  Racing
  clicks, a click racing a launcher call and retried requests converge on one
  simulator; a recycled pid, another project's Isaac Sim or a simulator you started by
  hand is never signalled.  A simulator the controller did not start is shown
  ("external") and attached to, not owned.
* **Startup stages are evidence, not a timer**: the launch thread is in preflight
  (`checking`), the process is being spawned (`launching`), it is alive with no
  heartbeat (`kit_loading`), its heartbeat appeared and the farm day is being reset
  (`preparing`), the producer says `waiting_for_scene` / `waiting_for_first_frame`,
  frames are published (`live`).  A failure carries a fixed reason
  (`isaac_not_installed`, `no_gpu`, `port_in_use`, `bad_settings`,
  `prepare_failed`, `exited_during_startup`, `exited_unexpectedly`, …) with its next
  action; raw log text never reaches a browser.
* **The farm day waits.**  With control configured, `LiveTaskService` holds the day
  while no simulator reports: nothing is assigned, progressed or allowed to expire, and
  its clock stands still.  A launch restarts the device simulator (which owns the farm
  clock and batteries) once Kit has loaded — not before, so shader compilation does not
  burn farm hours — and the schedule is regenerated for each new launch.  "Run another
  farm day" is exactly that, after confirmation.  A process restart alone is never
  assumed to have reset the mission.
* **Camera commands** are validated three times (server, controller, simulation
  thread) with the same pure code (`harvest_integrations/visualization/camera.py`),
  folded into a single pending command — a queue of one holding the latest preset and
  the *total* orbit / tilt / zoom since it, so rapid input can neither grow a queue nor
  be applied twice — and applied by the simulation thread to
  `/World/HarvestFieldCamera`, the one camera whose frames are encoded.  The applied
  state comes back in `GET /api/simulator/status`; a command for an earlier simulator
  session is refused as stale.

**Who is an operator.**  The all-interface port and the same-origin checks say where a
request came from, not who sent it, so authorisation is decided at the server:

| launch | watching | starting / camera |
|---|---|---|
| default (`HARVEST_BIND_ADDRESS=127.0.0.1`) | anyone who can open the page — that is, users of this computer (or of an SSH tunnel to it) | the same people: a *local operator* is a request that arrived through the loopback port mapping (peer = the container's gateway, as Docker's NAT presents it), with a loopback `Host` (defeats DNS rebinding) and **no** forwarding header |
| published (`HARVEST_BIND_ADDRESS=0.0.0.0`, or the legacy `isaac` mode) | anyone who can reach the port | only after *Operator sign-in* with the token in `$HARVEST_CONTROL_DIR/operator.token` (created `0600`, never printed or logged); the browser then holds an `HttpOnly`, `SameSite=Strict` session cookie |

A client-supplied `Host` or `X-Forwarded-For` never grants anything: forwarding
headers only ever *remove* local-operator status.  Every mutation must also come from
the dashboard's own origin (`Origin` required), be `application/json`, carry the CSRF
token from the status document (bound to the session), fit in 1 KiB and pass a rate
limit; `OPTIONS` on these routes grants nothing.  The bridges' own `POST`s
(`/api/tasks/progress`, `/api/integrations/status`) and the read-only picture routes
are unchanged.  With rootless Docker or user-namespace remapping the container's root
cannot open the `0700` directory; the page then reports that control is unavailable.

### Isaac Sim (optional physical/3D layer)

NVIDIA Isaac Sim can act as an optional physical simulation layer for
entities HARVEST already models — tractors driving to chargers, docking,
charger activity — following WISEPACK's proven Isaac architecture adapted to
farm mobility.  HARVEST remains authoritative for energy management,
scheduling and semantic state; the simulator only *executes/visualises*
physical behaviour and reports the measured result back:

```text
HARVEST agents / scheduler → FleetInterface/DeviceIO → ROS 2 → Isaac bridge
      → Isaac Sim (host) or GPU-free stub — telemetry flows back the same way
```

```bash
./run_harvest_dashboard.sh isaac-demo   # whole loop, no GPU/Isaac needed

# Real Isaac Sim 6.0.1, started and watched in any browser:
./run_harvest_dashboard.sh
# then open http://localhost:8765 and click Start simulation on the Live Farm tab

# The same, additionally served over NVIDIA's native WebRTC stream (optional):
HARVEST_ISAAC_VIEW_MODE=webrtc HARVEST_ISAAC_STREAMING=1 \
HARVEST_ISAAC_HEADLESS=1 ./run_harvest_dashboard.sh isaac
# then open the NVIDIA Isaac Sim WebRTC Streaming Client on http://127.0.0.1:49100
python3 examples/isaac_sim_demo.py      # command a charge, watch the tractor drive & dock
./run_harvest_dashboard.sh isaac-restart   # restart only Isaac; HARVEST keeps running
```

In Isaac each tractor is a **PhysX articulation** (chassis, four wheels, four
revolute joints with velocity drives), so it reaches a charger — or a task —
because its wheels turn against the ground.  Nothing is teleported, and the
poses HARVEST receives are measured from the simulated bodies.

**HARVEST's agricultural tasks are drawn in the field** as work zones with poles,
signs and assignment flags, colour-coded pending / assigned / active / completed
/ deferred / missed.  The assigned tractor drives there, works for as long as
HARVEST said the work takes, and reports arrival and progress back; HARVEST
declares completion and decides what the tractor does next.  Task creation,
assignment, priorities, deadlines and completion stay with HARVEST — the live
task service (`harvest_integrations/tasks.py`) *calls* `main.Scheduler`, so there
is no second scheduler and none at all inside Isaac.  `GET /api/tasks` is the
whole schedule, `GET /api/tasks/goals` is the subset the simulator is told, and
Diagnostics summarises it in three lines
(`tractor_2 -> task_018, travelling, 248 m remaining`).  Which body represents a
tractor is isolated in
[`robot_models.yaml`](../harvest_integrations/simulators/isaac/robot_models.yaml):
the default is a procedurally built compact utility vehicle (ZETRABOT class, no
asset download), and a real ZETRABOT USD model replaces it by editing that file
alone — no HARVEST change.

Isaac Sim itself runs **on the host, never in Docker** (its bundled Python +
GPU stack); the `isaac` profile puts the two bridge nodes on the host network
because Fast DDS discovery does not cross a bridged Docker network, and both
ends pin `FASTDDS_BUILTIN_TRANSPORTS=UDPv4` because Fast DDS's shared-memory
transport silently delivers nothing between a host process and a root
container (discovery succeeds, data never arrives — measured; see the layer
README).  The wire contract (`harvest-sim/1.0`, two latched JSON topics
`/harvest/sim/command` / `/harvest/sim/telemetry`), the robot-model registry,
the WebRTC setup and the full demonstrator walkthrough are documented in
[`harvest_integrations/simulators/isaac/README.md`](../harvest_integrations/simulators/isaac/README.md).
The Isaac bridge pushes its state to `POST /api/integrations/status`
(readable at `GET /api/integrations/status`), which feeds the Diagnostics
`Isaac Sim` component and the `FarmSimulation` NGSI-LD mirror.  Computer
vision and manipulation are deliberately out of scope.

**Browser view (Live Farm).**  The simulator's farm camera is relayed to the
dashboard as an MJPEG preview over read-only routes: Isaac encodes each frame once and
replaces a file in a private directory (`HARVEST_ISAAC_PREVIEW_DIR`, default
`/dev/shm/harvest-preview-<uid>`), mounted read-only into the `harvest`
container at `/run/harvest-preview`.  Three GET-only, same-origin routes serve
it on the existing dashboard port — no new port is published:

| route | returns |
|---|---|
| `GET /api/visualization` | always JSON: `mode` (`isaac` / `stand-in` / `replay` / `none` / `unknown` / `test-fixture`), `preview` (`state` = `disabled` / `starting` / `live` / `stale` / `unavailable` / `error`, a fixed `reason`, `session_id`, `sequence`, `age_ms`, `width`, `height`; unknown values are `null`), relative `stream_path` and `snapshot_path`, and `native` (whether NVIDIA's WebRTC stream is configured) |
| `GET /api/visualization/stream.mjpg` | `multipart/x-mixed-replace; boundary=harvestframe`; newest frame first, then only newer ones; `503` + `Retry-After` without a fresh frame or when `HARVEST_PREVIEW_MAX_VIEWERS` (8) are connected |
| `GET /api/visualization/frame.jpg` | the current frame, `Cache-Control: no-store`; `503` + `Retry-After` without a fresh one |

A frame is *fresh* for 5 s or three frame intervals, whichever is longer,
counted at the relay from when it first saw that frame; reading the status
never refreshes it.  Requests from another origin are refused (`403`).
Settings, measured cost, proxy notes and troubleshooting:
[Isaac README](../harvest_integrations/simulators/isaac/README.md#watching-it-in-a-browser-the-live-farm-tab).

### Diagnostics view

The dashboard's **Diagnostics** tab (modelled on WISEPACK's diagnostics page)
is the operational/debug/demo surface for everything in this section — served
by `GET /api/diagnostics`, read-only and allowlisted (no environment dumps, no
Docker socket).

* **Service health** — HARVEST API, fleet backend, Modbus/OPC-UA adapters,
  Orion-LD, MongoDB, FIWARE sync, the ROS 2 bridge and the Isaac Sim layer,
  each in one of five
  honest states: `healthy`, `simulated` (deliberate simulation never reads as
  a failure), `inactive` (optional component not started — with the launcher
  command that starts it), `failed` (expected but not answering), `unknown`.
  The sync daemon is detected from its own API polling (an `X-Harvest-Client`
  header), so "running container" is never confused with "actually working".  For
  ROS 2 even that is not enough: a second process subscribes to the topics, and the
  card is healthy only when messages arrive there.  A panel below it follows the
  messages into Orion-LD, link by link ([ros2-integration.md](ros2-integration.md)).  The `Isaac Sim` card distinguishes: not enabled
  (`inactive`, optional), bridge up but waiting for a simulator (`inactive`,
  with the start command), the GPU-free stand-in (`simulated`), real Isaac
  connected (`healthy` — with sim state, synced entity count and telemetry
  age), and a lost connection or simulator error (`failed`).
* **In a stored run** — what the history recorded during a farm day you choose:
  *Communication* (ROS 2, DDS, the broker, the history service, lost messages) and
  *Data quality and sources* (coverage, gaps, silent or frozen signals, conflicting
  readings).  It is read from `/api/analytics/*`, works without opening Analytics first,
  and is labelled apart from the live state.  `#diag?run=<id>&tractor=<id>` links to it.
* **Simulated batteries** — a card that checks for each tractor that its energy
  balance adds up and that the activity reports reach the device simulator
  ([how the batteries work](live-farm-simulation.md#tractor-batteries)).
* **Devices** — one row per endpoint from the `DeviceIO` layer: protocol,
  connection target, reachability, latest values and their age.  In `sim`
  mode the same rows appear tagged `sim`; a replayed real tractor appears
  tagged `csv-replay` (it is never counted as a field device or an adapter).
* **Real ZETRABOT mission — KPIs & model validation** — headline KPI cards
  with provenance badges, the real-vs-HARVEST-model table, rule-based
  validation findings, calibration proposals (never applied) and the
  explicit limitations, with JSON/CSV export — see
  [telemetry.md](telemetry.md#mission-kpis-and-model-validation).
* **Real telemetry** — the `Real telemetry` service card (`inactive` with the
  replay command when no source is configured, `failed` with the reason when
  the source cannot deliver — a missing file, the AWS scaffold — and
  `healthy` while a replay runs or a live feed is fresh) plus the **Real
  telemetry (ZETRABOT)** panel: mission and tractor ids, replay/live state and
  progress, source type, latest telemetry timestamp, SOC, voltage/current,
  derived power, cumulative discharged energy, temperatures, PTO/drive state
  and every other canonical field, with `n/a` for anything the data never
  carried (position included).
* **Cross-protocol demonstration** — a scripted, observable proof of the
  abstraction (button in the sidebar, or `POST /api/diagnostics/demo`):
  a charge command is issued through the generic fleet interface (written via
  **OPC-UA** to the tractor BMS in devices mode), the resulting charger power
  and grid-draw change are read back via the **Modbus** grid meter, and the
  same state change is shown mirrored as **NGSI-LD** in Orion-LD when the
  fiware profile is up (the step reports `skip` when it isn't).  The UI never
  touches a protocol — it only renders the server-side trace.

`./validate_harvest_stack.sh` runs the same demonstration headlessly as part
of the end-to-end validation, and — when a simulator is connected (`isaac` /
`isaac-demo` modes) — the physical charge loop as well: a charge command
issued over the fleet API must end with the simulator reporting the tractor
physically docked at its charger.

### Examples & tests

Client examples live in `examples/` (HTTP, NGSI-LD, direct `DeviceIO`).  All
integration-layer tests are stdlib `unittest` and run with the rest of the
suite:

```bash
python -m unittest discover tests            # protocol tests auto-skip
pip install -r requirements-integrations.txt # enables live Modbus/OPC-UA loopback tests
python -m unittest tests.test_telemetry -v   # real-telemetry layer: parsing, normalisation,
                                             # ordering, replay, FIWARE mapping, analysis
python -m unittest tests.test_telemetry_kpi -v  # mission KPIs: provenance, missing data,
                                             # async timestamps, real vs model, export, API/UI
```

`tests/test_telemetry.py` runs on `tests/fixtures/zetrabot_mission_fixture.csv`
(432 rows copied verbatim from the mission export, deliberately scrambled,
plus ten synthetic edge rows: unknown signal/message, empty/invalid/null
signals, a non-numeric value, a row without a timestamp, a second tractor);
the cross-checks against the Zetrack report run only when the full export is
present.

