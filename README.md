# HARVEST

**Hybrid Agricultural Renewable Via Energy Storage** — a cooperative energy-management
and decision-support framework for electrified agriculture.

> O-CEI 1st Open Call · Challenge P6C1 · High Performance Creators (HPC Bulgaria)

HARVEST decides **when electric tractors work, where they go and when and how they
charge**, so that farm work gets done at the lowest energy cost without breaking the
farm's grid connection. It coordinates an electric tractor fleet (ZETRABOT class), PV
generation, the grid tariff and farm loads. It evaluates those decisions over a
simulated farm day and over a multi-year investment horizon.

[![The whole simulated kiwi plantation seen from above: four blocks of trellised rows around a yard with a shed and charging bays, three labelled tractors and six task markers](docs/media/live-farm/whole-orchard-mujoco.jpg)](docs/media/live-farm/whole-orchard-mujoco.jpg)

*The representative Pilot 6 kiwi plantation during a running day. Engine: MuJoCo CPU;
picture: Browser 3D; farm profile: Pilot 6 grid.*

```bash
./run_harvest_dashboard.sh        # needs Docker + Compose; open the URL it prints, click Start simulation
```

Nothing is simulated until you click. Two choices on the page are independent: the
**simulator** (Lightweight CPU, MuJoCo CPU or Isaac Sim) moves the tractors, and the
**view** (Browser 3D, Farm map, onboard cameras or the Isaac camera) draws them. More
under [Live Farm](#live-farm-kiwi-plantation-zetrabot-and-three-simulation-engines) and
[Quick start](#quick-start).

The same decision layer reaches field devices over Modbus TCP and OPC-UA, publishes
semantic digital twins in FIWARE / NGSI-LD, speaks ROS 2, drives a physical NVIDIA
Isaac Sim digital twin, and is validated against real ZETRABOT field telemetry.

| Area | What HARVEST provides |
|---|---|
| **Energy management** | Renewable- and tariff-aware smart charging under a grid-power cap, battery swaps, tractor-roof PV, load shedding, vehicle-to-load (V2L) backup, scenario comparison |
| **Farm operations** | Agricultural task scheduling with priorities, deadlines, transit, PTO work, preemption and delay handling |
| **Decision architecture** | Multi-agent control (tractor / charger / load agents), forecasting, autonomous replanning under disruptions |
| **Interoperability** | `FleetInterface` control boundary, Modbus / OPC-UA `DeviceIO`, FIWARE / NGSI-LD, ROS 2 topics that Orion-LD receives directly over DDS |
| **History and monitoring** | Farm days recorded from FIWARE, with energy, charging and task figures, comparisons, data quality and explained alerts |
| **Physical simulation** | A kiwi plantation on three engines (kinematic CPU, MuJoCo CPU physics, NVIDIA Isaac Sim 6.0.1) that executes HARVEST's schedule, with onboard tractor cameras, an articulated trailer and simulation-only driving datasets |
| **Field validation** | Real ZETRABOT mission replay, KPI analysis with data provenance, real-vs-model energy comparison |
| **Economics** | Long-term ROI: electric vs diesel, farm PV, roof PV, charging infrastructure, reliability; NPV / IRR / payback |
| **Deployment** | Host Python or one-command Docker stacks, interactive Operations / Live Farm / Analytics / ROI / Diagnostics dashboard, end-to-end validation |

The Operations view below is the entry point: the farm is configured on the left, and
every selected charging strategy is simulated over the same day and ranked side by side.
Notice how the coordinated strategies cut cost and grid energy per task compared with
naive charging while completing more tasks.

[![HARVEST Operations dashboard: farm-parameter sliders and scenario pills on the left; KPI summary cards, a scenario comparison table and energy-cost, task-completion and energy-source charts on the right](./images/dashboard-overview.png)](./images/dashboard-overview.png)

*Figure 1 — Operations dashboard: parameter sidebar, KPI summary cards, scenario comparison with cost, PV share, tasks done, downtime and kWh per task, and per-scenario charts (a 30-task run).*

## Headline features

### Cooperative energy optimisation

HARVEST allocates charging power across the fleet at each 15-minute step. It works
within the headroom left by the grid cap once farm PV and farm loads are accounted
for (`grid cap + PV − farm load`). Strategies range from naive immediate charging,
through off-peak-tariff charging, to smart charging on PV surplus and grid headroom —
optionally combined with swapping half of the battery modules, tractor-roof PV,
shedding of non-critical farm loads during grid stress, or per-agent (MARL) decisions.
During a grid outage or overload, tractors can also act as **vehicle-to-load (V2L)**
batteries for the farm (up to 6.6 kW each, never below 35 % SOC). Every strategy runs
as a scenario on the same farm day, so cost, peak grid draw, task completion and PV use
can be compared directly (see [Simulation capabilities](#simulation-capabilities)).

The day profile of the `full_smart` scenario shows these mechanisms working together:

- overnight charging is held exactly at the 10.5 kW grid cap;
- around midday, farm and roof PV cover demand and grid draw falls to almost zero;
- the teal V2L area around 06:30 is the tractors supplying the farm through a grid
  outage;
- the lower panels show fleet SOC with working / charging / idle tractors, and cost
  rising slowly while completed tasks climb.

[![full_smart scenario day profile: power flows with farm PV, roof PV, grid draw, demand and V2L discharge; fleet average SOC with tractor states; cumulative energy cost and completed and missed tasks](./images/full_smart_detail.png)](./images/full_smart_detail.png)

*Figure 2 — `full_smart` day profile: power flows (top), fleet SOC and tractor states (middle), cumulative cost and task completion (bottom).*

### Agricultural task scheduling

Farm tasks such as spraying, harvest and transport have a priority, a time window /
deadline, a location, a duration and optionally PTO work. The scheduler assigns
each task to a tractor using its state of charge, location and availability. The
tractor then drives to the task (**transit**) and performs the work (**execution**,
PTO engaged). An urgent task can **preempt** a tractor still in transit (the displaced
task is re-queued); a task whose window expires is marked **delayed**, given an
extended deadline and kept in the queue rather than silently dropped.

The end-of-day farm map places this on the 800 × 500 m farm: tractors with their
routes, the charging depot, and every task marker by type and outcome. A fleet panel
shows each tractor's SOC and state.

[![Top-down farm map at end of day: task markers coloured by status and shaped by task type, tractors with routes to the charging depot, and a fleet status panel with per-tractor SOC](./images/marl_farm_map.png)](./images/marl_farm_map.png)

*Figure 3 — Farm map (`marl` scenario): task locations, types and outcomes, tractor positions and routes, depot chargers and fleet status.*

### Multi-agent (MARL) architecture

The `marl/` engine replaces central charging allocation with per-agent decisions: a
`TractorAgent` per tractor (idle / request charge), a `ChargingStationAgent` per
charger (off / half / full) and a `LoadAgent` per deferrable consumer (on / off).
Agents observe SOC, tasks, tariff, PV and net power, and receive per-step rewards
(cost, peak, task completion, battery stress). **All agents are currently rule-based.**
`act()`, `learn()` and the reward pipeline are wired so that a learned (e.g. PPO)
policy can be dropped in later; HARVEST does not yet ship trained agents.

The agent log makes every decision inspectable:

- the heatmap shows, per 15-minute step, what each tractor, charger and load agent
  chose;
- the SOC panel shows the batteries responding;
- the reward decomposition splits each step into cost, peak and task terms;
- the last panel checks grid draw against the cap.

[![MARL agent dashboard: agent-decision heatmap for tractors, chargers and loads over the day, tractor SOC traces, per-step reward decomposition and grid power with PV irradiance](./images/marl_marl_dashboard.png)](./images/marl_marl_dashboard.png)

*Figure 4 — MARL agent log: decisions over time, tractor SOC, reward decomposition and grid power.*

Compare the resulting power profile with Figure 2. Under per-agent control, more
charging shifts into the afternoon (grid draw of about 7–8 kW between 15:00 and
18:00), and the draw still stays within the 10.5 kW cap.

[![marl scenario day profile: power flows with farm and roof PV, grid draw, demand and V2L discharge; fleet average SOC; cumulative cost and completed tasks](./images/marl_detail.png)](./images/marl_detail.png)

*Figure 5 — `marl` scenario day profile: power flows, fleet SOC and cumulative cost / tasks under per-agent control.*

Details: [docs/prediction-and-marl.md](docs/prediction-and-marl.md).

### Prediction module

`predictor/` forecasts **PV generation** and **farm load** behind one interface,
with four backends:

| Backend | What it is |
|---|---|
| `static` (default) | Hourly profile from `config.yaml` |
| `stub` | Offline seasonal bell curve (Jan ≈ 1 kW, Jun ≈ 5 kW peak) |
| `openmeteo` | Live Open-Meteo weather forecast (no API key, needs internet) |
| `nn` | Feed-forward neural network predicting PV shape and farm load |

The `nn` backend is trained on data from the **synthetic data generator**
(`predictor/synthetic.py`). The selected PV backend drives the simulator's PV profile.

`ForecastBundle` turns forecasts into **forward-looking charging headroom** and the
**best charging window** of a day. It is the interface intended for pro-active
scheduling and learned agents; the current rule-based scheduler does not consume it
yet.

The overview figure shows what the module produces:

- PV output varies about 5× between winter and summer (seasonal stub vs static
  profile);
- the stacked farm load comes from nine scheduled consumers;
- the backends are compared against noisy synthetic training samples;
- `ForecastBundle` charging headroom (`grid cap + PV − load`) is plotted with the best
  two-hour window highlighted against the tariff bands.

[![Prediction overview: seasonal PV generation by month, stacked farm load profile, predictor backend comparison against synthetic samples, and ForecastBundle charging headroom with the best charging window and tariff bands](./images/prediction_overview.png)](./images/prediction_overview.png)

*Figure 6 — Prediction module: seasonal PV, farm load, backend comparison and forecast charging headroom.*

Details: [docs/prediction-and-marl.md](docs/prediction-and-marl.md).

### Dynamic plan-change events

With `dynamic_events_enabled: true` (the committed default), the simulated day is
disrupted mid-run by six events that HARVEST must absorb without human input:

| Time | Event | Expected response |
|---|---|---|
| 06:30 | **Grid outage** | Tractors switch to V2L and power the critical farm loads |
| 07:30 | Grid restored | Normal charging resumes |
| 10:00 | **Urgent task injected** (emergency spraying) | Replanning; may preempt a tractor in transit |
| 13:30 | **Tractor breakdown** (tractor 2 offline) | Its work is redistributed to the rest of the fleet |
| 16:00 | **Grid-cap reduction** to 7 kW | Charging and deferrable loads squeezed under the new cap |
| 18:00 | Grid cap restored | Deferred loads and charging recover |

These events test resilience and autonomous replanning (the TPI2 evidence; the
standalone autonomous-control demo exercises the last four). On the farm map, the
plan-change log lists each event with its time. The broken-down tractor is marked
*Offline*, and the injected urgent task stands out with a purple halo.

[![Farm map with dynamic events: tractor 2 shown offline after its breakdown, the injected urgent spraying task highlighted with a purple halo, and a plan-change log listing the outage, restore, task injection, breakdown and grid-cap events](./images/marl_farm_map_dynamic_events.png)](./images/marl_farm_map_dynamic_events.png)

*Figure 7 — Farm map with plan changes: outage and restore, urgent task injection, tractor-2 breakdown and grid-cap changes, handled autonomously.*

In the agent dashboard, dashed markers show exactly when each disruption hits. Notice
the V2L discharge during the outage, tractor 2's SOC freezing after the breakdown, and
grid draw held down while the cap is reduced to 7 kW (16:00–18:00).

[![MARL agent dashboard with plan-change markers: agent decisions, tractor SOC, reward decomposition and grid power, each annotated with dashed vertical lines at the six disruption times](./images/marl_marl_dashboard_dynamic_events.png)](./images/marl_marl_dashboard_dynamic_events.png)

*Figure 8 — MARL agent log with plan changes: every panel annotated with the disruption times, showing how agents respond.*

### Fleet control interface

`harvest_control.FleetInterface` is the transport-independent boundary between
HARVEST's decisions and the plant. `snapshot()` returns the grid, tractor, charger and
load state; `submit(commands)` returns one acknowledgement per command. Commands cover
**charging requests** (request / release charge, charger level), **task assignment**
(assign / preempt), **load shedding** (shed / restore) and V2L start / stop. Backends
are the reference simulation and `DeviceFleetInterface` over Modbus / OPC-UA devices;
the live fleet is exposed as an HTTP API (`/api/fleet/*`) for FIWARE and ROS 2. The
decision layer cannot tell the backends apart. **The real ZETRABOT is not
directly controlled in the current deployment**; the device path runs against the
bundled farm-device simulator.

### DeviceIO — Modbus TCP / OPC-UA

`harvest_integrations/devices` reduces every protocol to one seam —
`DeviceIO.read()` / `write(point, value)` — with register addresses and node names in
configuration (`PointSpec`), not code; new protocols plug in with
`register_protocol(...)`. A bundled farm-device simulator serves **both protocols from
one farm state**: chargers, loads and grid meter as Modbus registers, the tractor BMS
as OPC-UA nodes.

The **cross-protocol demonstration** (Diagnostics tab, or
`POST /api/diagnostics/demo`) shows the abstraction end to end: a charge command
issued through `FleetInterface` is written to the tractor over **OPC-UA**, the
resulting charger power and grid-draw change are read back through the **Modbus** grid
meter, and the same state change appears as **NGSI-LD** entities in Orion-LD.

Each step in the recorded run carries the evidence observed on the other protocol.
Tractor 3's charge command was accepted over OPC-UA; the grid meter, read over Modbus,
moved from 3.60 to 10.20 kW; the broker then showed the tractor charging.

[![Cross-protocol demonstration trace with five passed steps: baseline Modbus read, OPC-UA charge command, cross-protocol grid-draw effect observed over Modbus, FIWARE NGSI-LD reflection, and release](./images/diagnostics-cross-protocol-demo.png)](./images/diagnostics-cross-protocol-demo.png)

*Figure 9 — Cross-protocol demonstration (live Docker stack): one command over OPC-UA, effect observed over Modbus, state mirrored to NGSI-LD.*

### FIWARE / NGSI-LD

A sync daemon mirrors HARVEST's state into **Orion-LD** as SAREF-aligned NGSI-LD
entities: `ElectricTractor`, `ChargingStation`, `EnergyConsumer`, `FarmEnergySystem`
(grid, PV, tariff), `FarmTaskBoard` (task schedule), `FarmSimulation` (Isaac state)
and `TractorTelemetry` (real ZETRABOT data), with `observedAt` and `unitCode` on each
attribute. External systems can also **command the farm**: they PATCH the
`FarmCommand` entity, and the daemon forwards the commands to HARVEST (de-duplicated
by nonce) and writes the acknowledgements back.

### ROS 2

HARVEST's ROS 2 nodes (`ros2_ws/src/harvest_ros`, Vulcanexus Jazzy in a container, no host
ROS install) publish the running farm for every simulation engine: odometry, battery state,
joint states, planned path and TF per tractor, grid and battery values, and numbered
documents that carry the farm day and the time of measurement.

**Orion-LD receives the mapped topics itself, over DDS**, with the same architecture as
HARMONY and WISEPACK; no program copies them over HTTP. ROS 2 is optional and only
publishes: it is switched on and off in Diagnostics while a farm day runs, and without it the
same readings reach the broker over HTTP. Topics, frames, clocks and QoS:
[docs/ros2-integration.md](docs/ros2-integration.md). Measured delivery, latency, size limits
and behaviour during outages:
[docs/dds-fiware-experimental-validation.md](docs/dds-fiware-experimental-validation.md).

With Isaac Sim, the front and the rear camera of every tractor are ROS 2 topics too
(`sensor_msgs/Image`, `CameraInfo`, the optical frames on TF), rendered only while somebody
subscribes, each picture stamped with the physics step it shows. The two CPU engines say
that they render nothing. Pictures stay on ROS 2 and are never mapped into FIWARE.
`scripts/ros_tools.py` opens RViz2 or records and replays a rosbag2 beside a running stack,
without a ROS installation
([Camera images](docs/ros2-integration.md#camera-images-isaac-sim),
[RViz2 and rosbag2](docs/ros2-integration.md#rviz2-and-rosbag2)).

### Live Farm: kiwi plantation, ZETRABOT and three simulation engines

The Live Farm tab opens **stopped**, with a preview of the configured plantation, and
one click starts a simulation on the engine this computer can run:

| Engine | Shown as | Needs |
|---|---|---|
| **Lightweight CPU** | Kinematic simulation | nothing beyond `requirements.txt` — no GPU, ROS 2, Isaac or MuJoCo |
| **MuJoCo CPU** | CPU rigid-body physics (headless) | nothing by hand: the first launch prepares it in the background |
| **Isaac Sim** | PhysX vehicle physics, RTX camera | NVIDIA GPU + Isaac Sim 6 |

**Automatic** picks Isaac Sim, then MuJoCo, then Lightweight, and says why before
launch; an explicit choice is never silently replaced. All three drive the same
**representative Pilot 6 kiwi plantation** (trellised blocks, tracks, depot with
charging bays; a reconstruction from design assumptions, not surveyed data) with an
original **ZETRABOT-inspired vehicle model** (an approximation, not validated CAD),
from one shared layout, route planner and asset bundle. Three farm profiles — grid
baseline (10.5 kW, no PV or storage), off-grid solar and an agrivoltaics *study* —
change the drawn equipment and the energy inputs together. *Launch configuration*
keeps the farm of `config.yaml` as it is; an optional *study* profile draws two
cross-tracks through its vine rows, which halves the routed ways to the day's tasks
(23.1 → 11.4 km on the shipped farm,
[evaluation](docs/live-farm-simulation.md#cross-tracks-on-the-large-farm)).

The picture is separate from the engine: **Browser 3D**, a **Farm map** that works
without WebGL, and the shared **Isaac camera**, all with orbit, pan, zoom,
double-click-to-centre and follow. HARVEST remains the single authority for task
progress and farm time on every engine. There is no traffic coordination between
tractors yet: they can overlap in Lightweight CPU and can block each other in MuJoCo and
Isaac Sim ([details](docs/live-farm-simulation.md#when-tractors-meet)). Details, the engine comparison, sources and
assumptions: [docs/live-farm-simulation.md](docs/live-farm-simulation.md).

| | |
|---|---|
| [![View along a trellised kiwi row in Browser 3D](docs/media/live-farm/kiwi-row-browser3d.jpg)](docs/media/live-farm/kiwi-row-browser3d.jpg)<br>*Kiwi row. Browser 3D.* | [![Close-up of the ZETRABOT-inspired tractor with a mower](docs/media/live-farm/zetrabot-closeup-browser3d.jpg)](docs/media/live-farm/zetrabot-closeup-browser3d.jpg)<br>*ZETRABOT-inspired model with a mower. Lightweight CPU, Browser 3D.* |
| [![The depot with its shed and charging bays](docs/media/live-farm/depot-browser3d.jpg)](docs/media/live-farm/depot-browser3d.jpg)<br>*Charging depot. Browser 3D.* | [![The plantation with elevated solar panels over part of one block](docs/media/live-farm/agrivoltaics-browser3d.jpg)](docs/media/live-farm/agrivoltaics-browser3d.jpg)<br>*Agrivoltaics study profile. Lightweight CPU, Browser 3D.* |
| [![Two-dimensional farm map with rows, tracks, tractors and tasks](docs/media/live-farm/farm-map.jpg)](docs/media/live-farm/farm-map.jpg)<br>*Farm map, for browsers without WebGL. MuJoCo CPU.* | [![Follow view of a tractor in Isaac Sim](docs/media/live-farm/isaac-zetrabot.jpg)](docs/media/live-farm/isaac-zetrabot.jpg)<br>*Follow view. Isaac Sim 6.0.1, RTX camera.* |
| [![The Live Farm page during a session; the simulator selector and the line above the picture both read MuJoCo CPU](docs/media/live-farm/mujoco-session-browser3d.jpg)](docs/media/live-farm/mujoco-session-browser3d.jpg)<br>*A MuJoCo CPU day on the Live Farm page; view and engine are named above the picture.* | [![Live Farm looking through a tractor's front camera down the middle of a kiwi lane](docs/media/live-farm/onboard-selector.jpg)](docs/media/live-farm/onboard-selector.jpg)<br>*Onboard view of a tractor in its lane. MuJoCo CPU, Browser 3D.* |

These are captures of real sessions, not mock-ups.

#### Return to charge

Switched on (Live Farm, under the task list; `HARVEST_AUTO_CHARGE=1`; or the
configuration), simulated tractors go back to a charger by themselves: before the battery
reaches a configurable reserve plus what the way costs, to the nearest free charger, in a
queue when both are taken, and back to work from a configurable level. A task that is
interrupted for it keeps the work that was done, HARVEST's scheduler still assigns every
task, and an operator can leave a tractor alone, send it to a charger of their choice or end
its charge. It is **shipped switched off** and never commands real field devices unless that
is configured. On the pilot farm a day with it ends with batteries at 65, 99 and 99 %
instead of 65, 45 and 20 %, with the same six tasks done. In MuJoCo the charging bays are
now entered along their axis and left backwards: the tractor that used to end up against the
charger's cabinet and stay there docks 0.3 m from the pad and leaves with its trailer.
[What it does, its settings, measurements and limits](docs/live-farm-simulation.md#return-to-charge).

#### MuJoCo prepares itself

The first `./run_harvest_dashboard.sh` looks for a working MuJoCo and, if there is none,
installs it in the background into `.venv-mujoco` inside the project. The dashboard is
usable at once; the simulator list says *Preparing MuJoCo CPU…* and offers it when it is
tested, without a reload or restart. Nothing is installed system-wide, your own `.venv`
is left alone, and later launches reuse what works without the network. If it cannot be
prepared, the page says why and Lightweight CPU still runs. For offline computers set
`HARVEST_MUJOCO_AUTOSETUP=0`, or name a prepared interpreter with
`HARVEST_MUJOCO_PYTHON`
([details and troubleshooting](docs/live-farm-simulation.md#how-mujoco-is-set-up)).

#### Onboard cameras and the articulated trailer

Choose **Camera → Onboard camera (on the tractor)**, or **Onboard** beside a tractor in
the fleet list, then the tractor and the mount: front RGB, rear RGB or a hitch close-up.
The mounts are fixed to the chassis; their calibration is an estimate, not a factory one.
*Follow tractor* remains the external chase view. Leaves are never hidden or cut away in
an onboard picture: they fill it when a tractor turns round inside a lane.

| Front RGB | Rear RGB |
|---|---|
| [![Front camera looking down a kiwi row between two trellises](docs/media/live-farm/onboard-front-browser3d.jpg)](docs/media/live-farm/onboard-front-browser3d.jpg)<br>*Browser 3D rendering of MuJoCo CPU state.* | [![Rear camera over the deck; the bin trailer behind is turned at an angle](docs/media/live-farm/onboard-rear-browser3d.jpg)](docs/media/live-farm/onboard-rear-browser3d.jpg)<br>*Browser 3D rendering of MuJoCo CPU state, in a turn.* |
| [![Front camera rendered by Isaac Sim, looking down a kiwi lane](docs/media/live-farm/onboard-front-isaac.jpg)](docs/media/live-farm/onboard-front-isaac.jpg)<br>*Native Isaac Sim 6.0.1 capture (RTX), chassis-mounted camera.* | [![Rear camera rendered by Isaac Sim, looking over the deck and the coupled bin trailer down a kiwi lane](docs/media/live-farm/onboard-rear-isaac.jpg)](docs/media/live-farm/onboard-rear-isaac.jpg)<br>*Native Isaac Sim 6.0.1 capture (RTX), trailer coupled.* |

The bin trailer pivots on the tractor's tow pin. MuJoCo and Isaac Sim compute it with a
physics joint, Lightweight with a rolling-constraint model:

[![Four moments of a right turn, from above and from the rear camera: the trailer stays behind while the tractor turns, and the angle between them grows](docs/media/live-farm/trailer-turn-mujoco.jpg)](docs/media/live-farm/trailer-turn-mujoco.jpg)

*A right turn into a row, from above and through the rear camera at the same moments.
Engine: MuJoCo CPU; picture: Browser 3D; profile: Pilot 6 grid.*

#### Driving datasets (simulation only)

```bash
./scripts/setup_mujoco.sh --dataset                                    # once: also installs the recorder's packages
PY=.venv-mujoco/bin/python
$PY -m harvest_integrations.dataset record --engine mujoco --seed 7   # writes under datasets/ (git-ignored)
$PY -m harvest_integrations.dataset validate datasets/<episode>
$PY -m harvest_integrations.dataset sheet    datasets/<episode> --out sheet.jpg
```

An episode holds synchronized front/rear PNG frames, a JSONL manifest with measured
state, commanded inputs and hitch angle in separate groups, and the calibration. The CPU
path renders in software, without a GPU or OpenGL; Isaac Sim records with its own
cameras. No driver has been trained or validated with it. Format, options and gaps:
[docs/onboard-cameras-and-datasets.md](docs/onboard-cameras-and-datasets.md).

### NVIDIA Isaac Sim digital twin

HARVEST drives an optional physical layer: **real NVIDIA Isaac Sim 6.0.1** on the
host (started from the dashboard's Live Farm tab with **Start simulation**, and
watched there **in any browser** with camera controls, or over NVIDIA's native
**WebRTC** client), or a **GPU-free stand-in** (`isaac-demo`) that exercises the same
loop anywhere. Tractors are PhysX
vehicles (chassis, four wheels, velocity-driven joints) that **physically drive** to
chargers and to task work zones drawn in the field, reporting measured poses and
progress back over ROS 2 (`harvest-sim/1.3` contract).

Task creation, assignment, progression and completion stay in HARVEST: the live task
service calls HARVEST's own scheduler, and **Isaac contains no second scheduler**. The
vehicle is a **functional ZETRABOT-style proxy**, not an exact CAD model; a real
ZETRABOT USD can replace it by editing `robot_models.yaml` only.

Whichever farm is running, the division of responsibilities is the same:

- **HARVEST remains authoritative** for scheduling and for energy decisions (SOC,
  charger allocation, charging power).
- **Isaac Sim contains no independent task scheduler.** It is told a location, a work
  radius and a duration, and reports back where the tractor actually is.
- **ROS 2 carries the goals and the physical telemetry**: `/harvest/sim/command` out,
  `/harvest/sim/telemetry` back.

Figures 10 and 11 are stills from real Isaac Sim 6.0.1 sessions on the `pilot6_grid`
plantation, taken by its spectator camera and shown in the browser like any other view.

**One task.** At 09:00 farm time HARVEST assigns *Mowing · Block A* to `tractor_1`,
which leaves the yard, turns off the track into its lane and stops at the work zone.
When Isaac Sim reports the arrival, HARVEST makes the task *active* and the zone turns
bright green; when the work time is over the zone turns dark green and the tractor gets
its next task. This one took 38 s from assignment to completion. The zone's colour is
HARVEST's task state arriving back over ROS 2, not something Isaac Sim decides.

[![Four stills of one task in Isaac Sim: the tractor in the yard beside the water tank; driving off the farm track towards the vine rows; standing between two rows beside a bright green work zone; leaving the zone, which is now dark green](docs/media/live-farm/isaac-task-cycle.jpg)](docs/media/live-farm/isaac-task-cycle.jpg)

*Figure 10 — One orchard task in NVIDIA Isaac Sim, from assignment to completion: assigned (top left), on the way (top right), working (bottom left), completed and leaving (bottom right).*

Task-state colours, as authored in `scene.py` (the render shades them slightly):

| Pending | Assigned | Active / working | Completed | Deferred | Missed |
|---|---|---|---|---|---|
| grey `#8C949E` | amber `#FA9E0D`, with beam | green `#26F24D`, with beam | dark green `#1A4D24` | orange `#D9731A` | red `#E61F1F` |

The small beacon on each tractor shows what it is doing: amber travelling, green
working, blue charging, grey idle.

**Charging.** A `request_charge` command goes through the normal fleet API. HARVEST
allocates the charger; the tractor drives to it and Isaac Sim measures the docking
(stopped within 1.5 m of the bay centre) and reports it back. SOC and charging power are
HARVEST's own.

[![Three stills of the charging depot in Isaac Sim: a tractor crosses the yard, turns towards the right-hand charging bay in front of the shed, and stands in the bay](docs/media/live-farm/isaac-charging.jpg)](docs/media/live-farm/isaac-charging.jpg)

*Figure 11 — Charger approach and docking in Isaac Sim (cropped from the spectator camera): `tractor_2` crosses the yard, turns into the bay and stops 1.3 m from its centre, where Isaac Sim reports it docked and HARVEST charging.*

```bash
curl -X POST localhost:8765/api/fleet/command \
  -d '{"commands":[{"type":"request_charge","target_id":"tractor_2"}]}'
```

**The whole plantation.** Four trellised blocks, the tracks and the depot, with three
ZETRABOT-inspired tractors:

[![The whole kiwi plantation rendered by Isaac Sim: four blocks of vine rows around the farm tracks and the depot](docs/media/live-farm/isaac-whole-farm.jpg)](docs/media/live-farm/isaac-whole-farm.jpg)

*Figure 12 — The Pilot 6 plantation in Isaac Sim 6.0.1, rendered by its own RTX camera.*

**Through the tractors' own cameras.** The same moments drawn by the three renderers
HARVEST has. They use one camera definition, and they agree:

[![Six pictures: the front camera looking down the middle of a kiwi lane and the rear camera looking over the deck and the coupled bin trailer, each drawn by Isaac Sim, by the browser and by the offline renderer; the lane is clear in all of them](docs/media/live-farm/onboard-same-pose.jpg)](docs/media/live-farm/onboard-same-pose.jpg)

*Figure 13 — Front RGB of `tractor_1` (top) and rear RGB of `tractor_3` with the bin trailer (bottom) in the same reported pose. Left: native Isaac Sim capture (RTX). Middle: Browser 3D. Right: the offline dataset renderer. How the lane stays in view: [onboard cameras](docs/onboard-cameras-and-datasets.md#why-the-leaves-used-to-fill-the-picture).*

**The native WebRTC client** is optional. It shows the complete Isaac Sim application
frame in NVIDIA's own **Isaac Sim WebRTC Streaming Client**, connected to the address
the launcher prints (`http://127.0.0.1:49100` by default; signalling on `49100/TCP`,
media on `47998/UDP`). A browser cannot display that stream; Live Farm uses its own
MJPEG preview instead.

#### Watching the farm in a browser — Live Farm

```bash
./run_harvest_dashboard.sh        # the only command; then open the URL it prints
```

The dashboard opens on **Live Farm** with a **Start simulation** button. Nothing heavy
is running yet: Isaac Sim is stopped, no GPU memory is in use and the farm day has not
begun (its tasks wait, unconsumed), so Operations, ROI and Diagnostics can be explored
first, on a machine with or without a GPU. Reloading, opening more tabs or running the
launcher again never starts the simulator. One click does:

[![Live Farm before the simulation is started: a Browser 3D preview of the configured plantation labelled Preview, simulation stopped, with the simulator and farm selectors and a Start simulation button](docs/media/live-farm/stopped-preview-browser3d.jpg)](docs/media/live-farm/stopped-preview-browser3d.jpg)

*Stopped: a preview of the configured farm, labelled as one, and the one action that
matters.*

[![Live Farm while Isaac Sim is starting: the card lists the startup stages, with Checking this computer and Starting Isaac Sim ticked, Isaac Sim is loading in progress with the elapsed seconds, and the remaining stages waiting; it says You can leave this tab open.](images/live-farm-starting.png)](images/live-farm-starting.png)

*Starting: each stage is shown only when it has been observed — the process exists,
Kit's heartbeat appeared, the farm day was reset, the scene was built, a frame arrived
— with the elapsed time and no invented percentage. The page switches to the camera by
itself.*

| the page says | because |
|---|---|
| **Start the farm simulation** · Start simulation | the controller is ready and the simulator is stopped |
| **Starting the farm simulation** · stage · elapsed time | your click was accepted (the button is disabled at once; a second click, a second tab or a retried request joins the same launch) |
| the live picture, the camera selector and the task list | frames are arriving |
| **Camera reconnecting** · last frame *n* s ago | the simulator process is running but frames stopped; nothing is restarted |
| **The simulation did not start** / **stopped** · cause · next step · Try again | the launch failed or the simulator exited (no Isaac install, no GPU, a busy port, a crash …); Try again appears only when retrying can help |
| **Simulation control is unavailable** | the host controller cannot be reached; whether the simulator runs is *not known*, so no Start button is offered until it reconnects |
| *You are watching. An operator can start the simulation or change the shared view.* | you opened the dashboard from another computer without signing in as operator |
| **Farm day complete** · Run another farm day | every task is completed or missed, from HARVEST's task state; a confirmed click restarts the simulator, the farm's devices and the schedule together |

**Camera controls.** There is one farm camera, and every viewer sees it — the page
says so next to the selector. Choose **Whole farm** (the original framing, restored
exactly by **Reset view**), **Charging depot**, **Top down**, **Follow** a tractor by
its real id, or a **Task zone**; then orbit, tilt and zoom with the buttons, the arrow
/ `+` / `-` / `0` keys while the picture has focus, or by dragging. Changes are applied
to the actual Isaac Sim camera on the simulation thread — not by scaling the image —
and each is shown as *Applying…* until the simulator acknowledges it. Pause, Snapshot
and Fullscreen stay local to your own screen.

**Who may start it.** By default the dashboard is published on this computer only
(`127.0.0.1`), and whoever can open it may start the simulation and move the camera.
Published to a network (`HARVEST_BIND_ADDRESS=0.0.0.0 ./run_harvest_dashboard.sh`),
everyone can watch, and control needs the operator token from the file the launcher
names (*Operator sign-in* on the page). The browser never talks to the host directly:
the dashboard forwards a few fixed operations over a Unix socket to a small
unprivileged controller on the host — no Docker socket, no extra port, no shell. See
[docs/integrations.md](docs/integrations.md#simulator-control).

Beside the picture the tab explains *why a tractor moved and whether its task
finished*: a five-step "follow one task" guide, the task colour key (the scene's own
colours, with a symbol and a word for each), what the beams and the tractor colours
mean, and the current task assigned to each tractor.

**How the picture gets there.** Isaac Sim runs on the host; the dashboard usually runs
in a container. The simulator captures its own viewport about five times a second,
encodes each frame **once** as a JPEG on a worker thread, and replaces a small file in
a private memory-backed directory. That directory is mounted read-only into the
dashboard, whose relay serves the newest frame to every viewer:

```
 Isaac Sim (host, GPU) ──frames──► /dev/shm/harvest-preview-<uid> ──read-only──► HARVEST API ──HTTP──► browsers
   simulation thread: capture          frame.bin + status.json                    /api/visualization          Live Farm
   worker thread: JPEG, once           (atomic replace, heartbeat)                 …/stream.mjpg  …/frame.jpg   (same origin)
 Isaac Sim ◄──── ROS 2 goals / telemetry ────► ROS 2 bridge ◄──► HARVEST API        (unchanged; the bridge carries no pixels)
 Isaac Sim ──── ROS 2 camera topics, on demand ► subscribers on this computer      (separate; see docs/ros2-integration.md)
 Isaac Sim ──── NVIDIA WebRTC, optional ─────► NVIDIA's native client               (separate; never proxied or embedded)
```

| route | what it does |
|---|---|
| `GET /api/simulator/status` | read-only: your role, whether control is reachable, the simulator's process state and observed startup stage, session id, the actions you may take, the applied camera state and what the scene offers (tractor and task ids) |
| `POST /api/simulator/start` | body `{}` only. `202` for a new launch, `200` with the current state for a duplicate, a reason when unavailable; never waits for Isaac |
| `POST /api/simulator/camera` | the session id and exactly one operation (`preset` [+ `target_id`], `yaw`, `pitch` or `zoom`); `202` + a command id, confirmed by the next status |
| `POST /api/simulator/recheck` | body `{}`: refresh which engines are available, only while stopped; starts nothing |
| `POST /api/simulator/onboard` | Isaac Sim only: ask for, or release, one native onboard capture (known tractor and mount ids) |
| `GET /api/simulator/onboard`, `…/onboard.jpg` | the newest native onboard frame and what it shows; reading never starts a capture |
| `POST /api/simulator/restart-day` | body `{"confirm": "new_farm_day"}`: Run another farm day |
| `GET /api/visualization` | JSON, always: mode, preview state and reason, session, sequence, age, size, the two relative paths below, and whether a native viewer is configured |
| `GET /api/visualization/stream.mjpg` | `multipart/x-mixed-replace`: the newest frame at once, then each newer one; `503` + `Retry-After` when there is no fresh frame |
| `GET /api/visualization/frame.jpg` | the current frame as one JPEG, `no-store` |

The picture routes are read-only and unchanged. The `POST` routes need an operator,
the dashboard's own origin, `Content-Type: application/json` and the CSRF token from
the status document; they are size- and rate-limited and answer no cross-origin
preflight.

**The view never blurs what it is showing.** Each kind of content is
labelled where it appears:

| what | where | how it is labelled |
|---|---|---|
| **Live image** | Live Farm picture | "Live · 0.4 s ago" — only after this browser has received a frame *and* the source is fresh; otherwise "Last frame · 12 s old" over a greyed frame |
| **Preview** | the stopped view | "Preview · simulation stopped": the configured farm, drawn in your browser |
| **Browser 3D / Farm map** | the view selector | "View: … · Engine: …": drawn in your browser from the state the engine reports |
| **Stand-in telemetry** | Live Farm task list in `isaac-demo` | "GPU-free stand-in · telemetry only." — tasks and tractors are live, there is no camera |
| **Calculated scenario results** | Operations and ROI tabs | computed by the HARVEST simulator from the sliders; never sent to the running farm |

Without a GPU, use **Lightweight CPU** with Browser 3D or the Farm map: the same farm,
tasks and controls. If an engine cannot start, the page gives the cause.

Settings (`HARVEST_ISAAC_PREVIEW`, `_FPS`, `_QUALITY`, `_SIZE`; on by default, `=0`
opts out), the measured cost, reverse-proxy notes, the GPU smoke test and
troubleshooting are in the
[Isaac README](harvest_integrations/simulators/isaac/README.md#watching-it-in-a-browser-the-live-farm-tab).
NVIDIA's native WebRTC stream remains available and independent
(`HARVEST_ISAAC_VIEW_MODE=webrtc`); Live Farm lists its connection details under
*Advanced viewing* when it is running, as text for NVIDIA's client.

Details: [harvest_integrations/simulators/isaac/README.md](harvest_integrations/simulators/isaac/README.md).

### Real ZETRABOT telemetry

HARVEST ingests real ZETRABOT data through an inbound-only **`TelemetrySource`**
abstraction. Today's source is a Zetrack V2 mission export — asynchronous messages
from 14 message types, each signal at its own rate — **replayed** on its original
timestamps. A normaliser maps it onto a canonical per-tractor telemetry model (per-field
observation times, unknown signals preserved), and the real tractor joins the fleet
snapshot, Diagnostics and FIWARE (`TractorTelemetry`). A future **AWS** live source
implements the same interface (scaffold only today). Telemetry never travels on the
control path. Details: [docs/telemetry.md](docs/telemetry.md).

### KPI / model validation

Each mission is reduced to KPIs labelled **MEASURED**, **DERIVED**, **CONFIGURED**,
**ESTIMATED** or **MISSING**, and HARVEST's energy model is applied to the measured
operating profile. For mission 63 the tractor used **19.93 kWh** (measured V × I) where
the model predicts **27.37 kWh — about 37 % over-prediction**. The configured
**44.8 kWh** battery capacity is **broadly consistent** with the ≈ **43.3 kWh**
effective capacity the mission implies (an estimate, not a ZETRABOT specification), so
the mismatch lies mainly in the **operational-consumption assumptions**, above all
`pto_power_kw`: the model charges the rated 10 kW for every hour the PTO is on, and that
term alone is 8.5 kWh too high, while driving and standing are 1.1 kWh too low
([why](docs/telemetry.md#why-the-model-is-37--high)). One mission is not enough for final
calibration; suggested parameter values are shown for review and never written to
`config.yaml`. A calibration is an optional setting of its own
(`tractors.model.calibration`, switched off as shipped), and
`python -m harvest_integrations.telemetry.calibration <mission.csv>` makes one and says
what it is worth: held out inside mission 63 it is about 10 % off where the nominal model
is 37 % high, and **no independent mission exists to validate it**
([details](docs/telemetry.md#calibrating-the-consumption-model)). See
[Real telemetry validation](#real-telemetry-validation).

### ROI & investment analysis

`roi/` turns the latest Operations run into a **long-term economic analysis** over a
configurable horizon (typically 5–20 years). The operating year is simulated exactly
or with representative days per month, including seasonal PV.

| Investment | Compared against |
|---|---|
| Electric fleet + **charging infrastructure** | An equivalent **diesel** fleet doing the same work |
| **Fixed farm PV** / **tractor-roof PV** | Paired simulations differing only in that asset |
| **Backup / islanding** | Grid-tied system, expected-value outage model |
| **Combined portfolio** | Sequential stages, overlapping savings counted once |

Outputs are net CAPEX, annual net benefit, **NPV**, **IRR**, simple and discounted
**payback**, **ROI**, yearly cash flows and a one-way **sensitivity** analysis
(diesel price, electricity escalation, CAPEX, discount rate, outage assumptions).
Results are available in the dashboard, via `POST /api/roi` and from the CLI. **ROI
outputs are estimates based on user-supplied assumptions**: the shipped financial
values are demonstration figures, not supplier quotations.

In the investment table, every investment is evaluated per Operations scenario (net
CAPEX, annual benefit, payback, NPV, IRR, ROI), and "N/A" is shown honestly where an
investment never pays back. The combined portfolio below it counts overlapping savings
once.

[![ROI investment analysis table listing electric fleet, farm PV and roof PV per scenario with net CAPEX, annual benefit, payback, NPV, IRR and ROI, followed by combined-portfolio KPI cards](./images/roi-investments.png)](./images/roi-investments.png)

*Figure 14 — Investment analysis per source scenario and the combined HARVEST portfolio (shipped demonstration assumptions, not quotations).*

The cumulative and discounted cash-flow curves show when each investment crosses zero.
The tornado chart shows which assumptions move the portfolio NPV most under ±20 %;
here diesel price, tractor CAPEX and discount rate dominate.

[![Cumulative and discounted cash-flow charts for electric fleet, fixed farm PV and the portfolio over ten years, and a one-way sensitivity tornado chart of portfolio NPV for plus and minus 20 percent changes in each assumption](./images/roi-cashflow-sensitivity.png)](./images/roi-cashflow-sensitivity.png)

*Figure 15 — Cash flows over the 10-year horizon and one-way NPV sensitivity (±20 %).*

Details: [docs/roi.md](docs/roi.md).

## Dashboard

`http://localhost:8765` — one self-contained page (no internet needed) with five views:
Operations, Live Farm, Analytics, ROI & Investment and Diagnostics. The page talks to whichever
server served it, so a custom `HARVEST_PORT`, a remote hostname or an HTTPS reverse
proxy need no configuration (opened as a file it falls back to `http://localhost:8765`).

**Operations** — configure grid cap, farm PV and roof-panel size, tractors, chargers,
charger power, battery capacity, task count and seed, pick the scenarios, and run the
real simulator. Results: KPI summary cards (lowest cost, best PV self-use, most tasks
done, lowest peak, best grid efficiency), a scenario comparison table, cost and
completion charts, and a per-scenario **task status** table (phase, progress, tractor,
delay reason) — see Figure 1 and Figure 19.

**Start here.** Operations opens with a short guide built around one question — *can
the farm finish today's work without overloading the grid?* — and two paths: compare
strategies here, or watch the running farm. Three exercises (**A tight grid
connection**, **Make use of midday solar**, **A busy farm day**) each show the settings
they would change, apply them only when asked, and can be undone; none of them starts a
run or touches the ROI assumptions. After a run, the page lists what that run actually
returned for the exercise — completed and missed tasks, peak grid power, downtime, PV
share, cost — as observed differences with units, never as a promised improvement. The
guide can be hidden; **Show guide** under the run button brings it back.

[![Operations view with the Start here guide: the question Can the farm finish today's work without overloading the grid, two paths labelled Compare strategies and Watch the farm, a note that the two are separate, and three exercise cards — A tight grid connection, Make use of midday solar, A busy farm day — each with a Load example button](./images/operations-guide.png)](./images/operations-guide.png)

*The Start-here guide on Operations, with the three guided exercises.*

**Live Farm** — the running simulator's camera in the browser, with the colour key, a
"follow one task" guide and the current task of each tractor; truthful when there is no
camera (default stack, GPU-free stand-in, simulator still starting, preview switched
off, camera lost). It only reads: it sends no command and never changes Operations or
ROI results. See [Watching the farm in a browser](#watching-the-farm-in-a-browser--live-farm).

**Analytics** — what happened on a farm day, which tractor or charger needs attention, and
which measurements support that. Everything here was published through the context broker
and stored; a day is still there after a restart.

1. Start a simulation on Live Farm and open **Analytics**. The running day is already selected:
   tasks done, energy imported, peak demand, charging time, open alerts, and all charts on one
   time axis.
2. Choose a tractor, drag across a chart to zoom, and read every chart at one moment.
3. Click an alert to see the measured value, the limit, how long it lasted and what to check.
   Analytics shows what happened on the farm. Lost messages, silent services and doubtful readings
   are in Diagnostics; if they matter for the day you look at, a link says so.
4. **Compare** two days. The page says which conditions differ, also that a day began with fuller
   batteries, and calls no day better when the figures do not allow it. **Export** gives CSV or JSON.

[![Analytics tab with a completed farm day: five figures, grid import that stays within the 10.5 kW cap, battery levels that fall with driving, work and standby and rise with a charge, what each tractor did with its tasks, both chargers, and the events of the farm](./images/analytics-farm-day.png)](./images/analytics-farm-day.png)

*A completed simulated farm day in Analytics.*

Formulas, alert rules, API, storage and recovery: [docs/analytics.md](docs/analytics.md). A
real finding of the monitoring, a tractor that could never move again, is kept as a
[reproducible case study](docs/case-study-tractor3-stall.md). The alerts tell a tractor that
waits (for a charger, for power) from one that is stuck, take no missing reading for zero,
and say when charging is merely held back by the supply
([Waiting or stalled](docs/analytics.md#waiting-or-stalled)). Three **experimental** rules
compare a day with earlier comparable days of the same farm and show the usual range they
compare with; they stay silent until five such days exist.

**ROI & Investment** — built strictly on the latest successful Operations run: fleet,
PV, tasks, seed and scenarios carry over read-only, and ROI is disabled or marked stale
when Operations changes. You set the period, horizon and financial assumptions; it
shows the long-term operational comparison, per-scenario investments, the combined
portfolio, reliability and sensitivity panels, and CSV / JSON export traceable to the
Operations run.

The operational-basis card at the top ties the analysis to one Operations run (run id,
fleet, PV, tasks, scenarios). Below it, the one-day scenarios are extended across a
whole year: 182 simulations with representative days per month and seasonal PV. The
charts compare annual cost, grid energy, tasks and PV use per scenario.

[![ROI & Investment view: period and financial-assumption sidebar, operational-basis card linked to the Operations run, long-term annualised comparison table and charts of annual cost, grid energy, tasks and PV per scenario](./images/roi-overview.png)](./images/roi-overview.png)

*Figure 16 — ROI & Investment view: operational basis, one-year long-term comparison and annual charts per scenario.*

**Diagnostics** — live view of the integration stack, refreshed every 3 s:

- **Service health** for the HARVEST API, fleet backend, Modbus and OPC-UA adapters,
  Orion-LD, MongoDB, FIWARE sync, ROS 2 bridge, Isaac Sim, farm tasks and real
  telemetry. Each is healthy, simulated, inactive, failed or unknown; an inactive
  service shows the command that starts it.
- **In a stored run**: for any recorded farm day, what went wrong between the services
  (*Communication*) and which readings to doubt (*Data quality and sources*). This is
  history, and it is labelled apart from the live state above it.
- **DeviceIO devices** with protocol, endpoint, reachability, latest values and age.
- **Real ZETRABOT mission KPIs & real-vs-model validation** (provenance badges,
  comparison table, rule-based findings, calibration proposals, limitations, JSON / CSV
  export), above the low-level real-telemetry signals.
- **Cross-protocol demo** (OPC-UA → Modbus → NGSI-LD) — Figure 9.

The screenshot below was taken with the `isaac-demo` stack running and the ZETRABOT
mission replaying. Ten services report *healthy*, and the Isaac layer honestly reports
*simulated* because the GPU-free stand-in is active. Several cards carry live facts, for
example the physical state of each simulated tractor, the task each tractor is
executing, and the replayed ZETRABOT's SOC, power and energy.

[![Diagnostics service health grid: HARVEST API, fleet backend, Modbus and OPC-UA adapters, Orion-LD, MongoDB, FIWARE sync, ROS 2 bridge, farm tasks and real telemetry all healthy; Isaac Sim simulated, with live fact lines](./images/diagnostics-service-health.png)](./images/diagnostics-service-health.png)

*Figure 17 — Diagnostics — service health of the full integration stack with live facts.*

The Devices table is read through the common DeviceIO abstraction, with one row per
field endpoint:

- the grid meter, chargers and farm loads are read over **Modbus**;
- the three tractor BMS endpoints are read over **OPC-UA**;
- the replayed ZETRABOT appears as a separate **csv-replay** telemetry row.

[![Diagnostics devices table: grid, chargers and farm loads over Modbus, three tractors over OPC-UA and the replayed ZETRABOT over csv-replay, each online with endpoint, latest values and age](./images/diagnostics-devices.png)](./images/diagnostics-devices.png)

*Figure 18 — Diagnostics — DeviceIO devices: protocol, endpoint, status, latest values and age.*

## Simulation capabilities

`main.py` simulates one farm day in 15-minute steps: 3 tractors (44.8 kWh, 4 of 8
battery modules swappable), 2 × 6.6 kW chargers, a 10.5 kW grid cap, farm PV, a
three-band tariff (valle / llano / punta) and nine farm consumers (fence, irrigation,
workshop, HVAC, lighting …) with priorities from *critical* to *low*.

| Scenario | Charging strategy | Roof PV | Load shedding | MARL |
|---|---|---|---|---|
| `naive` | Charge immediately at full power | ✗ | ✗ | ✗ |
| `night_only` | Only in the cheap valle window (00–08 h) | ✗ | ✗ | ✗ |
| `smart` | PV surplus + grid headroom | ✗ | ✗ | ✗ |
| `smart_with_swap` | Smart + battery-module swaps | ✗ | ✗ | ✗ |
| `pv_roof` | Smart + tractor-roof panels | ✓ | ✗ | ✗ |
| `pv_roof_swap` | Smart + swaps + roof panels | ✓ | ✗ | ✗ |
| `pv_roof_shed` | Smart + roof panels + shedding of non-critical loads | ✓ | ✓ | ✗ |
| `full_smart` | All optimisations | ✓ | ✓ | ✗ |
| `marl` | Per-agent decisions (rule-based agents) | ✓ | ✓ | ✓ |

**Task lifecycle**

```
PENDING → TRANSIT → EXECUTING → DONE
             │
             └→ INTERRUPTED  (preempted by an urgent task while in transit; re-queued)
PENDING → DELAYED            (window expired; deadline extended; re-queued)
```

TRANSIT is interruptible; EXECUTING (PTO work) is not. The task-status table in the
Operations view shows the lifecycle per scenario: here `full_smart` completed 27
tasks, with one *interrupted* task (preempted, then re-queued) and two *delayed* ones
whose window closed. Every row shows priority, phase, progress, tractor, time window
and the delay reason.

[![Task status table for the full_smart scenario: counts of delayed, interrupted and done tasks, and per-task priority, phase badge, progress bar, assigned tractor, time window, duration and delay reason](./images/task-status.png)](./images/task-status.png)

*Figure 19 — Task status by scenario: lifecycle phases, progress, assignment and delay reasons.*

**Operational KPIs** per scenario: total energy cost, peak grid draw, task
completion %, PV self-use share and PV utilisation, grid kWh per completed task,
tractor downtime % and cost per completed task — plus distances, operating / PTO /
charging hours and per-tractor breakdowns. Outputs go to `outputs/`: scenario summary
CSV, time series, task schedules and power / farm-map / MARL charts.

The scenario KPI comparison shows the trade-offs at a glance:

- `naive` has the highest cost and peak grid draw;
- `night_only` is cheap but completes the fewest tasks and leaves tractors idle;
- every coordinated strategy holds the peak at the cap;
- `full_smart` gives the lowest cost per completed task with top completion.

The chart comes from a 30-task run; the [Key results](#key-results) table quotes the
committed 21-task configuration.

[![Scenario KPI comparison bar charts for all nine scenarios: grid energy, PV energy used, PV self-use share, total energy cost, cost per completed task, peak grid draw, task completion counts and rate, and tractor downtime](./images/kpi_comparison.png)](./images/kpi_comparison.png)

*Figure 20 — Scenario KPI comparison across all nine strategies (30-task run).*

Details: [docs/simulation-model.md](docs/simulation-model.md).

## Real telemetry validation

The supplied **mission 63** covers one ZETRABOT tractor on three working days in May
2026: 56 428 asynchronous records, 4.5 h powered on, 3.70 km, 2.50 h of PTO work, SOC
64 → 18 %. It can be **replayed** into the running system (`replay --file …`), where it
becomes a live fleet member, or **analysed** offline or from the dashboard.

The Diagnostics tab turns this mission into a KPI panel. Each card shows its value,
its provenance badge (green MEASURED, blue DERIVED, grey CONFIGURED, amber ESTIMATED,
red MISSING), its formula and any quality flags. Examples:

- *Estimated remaining energy* is explicitly amber, because it depends on the
  configured capacity;
- *Discharged energy* notes the 14 rejected 0 V dropouts.

[![Real ZETRABOT mission KPI panel: mission, energy, model-validation and thermal/operational KPI cards, each with a provenance badge, formula and quality flags, plus export buttons and an operating-state share bar](./images/diagnostics-mission-kpis.png)](./images/diagnostics-mission-kpis.png)

*Figure 21 — Mission 63 KPIs with provenance, formulas and quality flags, and JSON / CSV export.*

**Provenance** keeps field measurements, derived figures and assumptions apart:

| Class | Examples |
|---|---|
| MEASURED | SOC, peak current (295 A), temperature maxima |
| DERIVED | V × I energy, ΔSOC, mean / peak power, energy per km / per hour, moving and PTO time |
| CONFIGURED | battery capacity from `config.yaml` |
| ESTIMATED | effective capacity; remaining energy (SOC × *configured* capacity); the `DischEnrgActualSesion` session-counter total, whose semantics are unconfirmed; HARVEST model predictions |
| MISSING | GPS position, charging state |

**Real vs HARVEST model** (difference = model − real):

| Metric | Real | Model | Error |
|---|---|---|---|
| Total energy | 19.93 kWh | 27.37 kWh | +37 % |
| SOC decrease | 46 pts | 61.1 pts | +15 pts |
| PTO-active consumption | 17.87 kWh | 26.38 kWh | +48 % |
| Idle (powered, stationary, PTO off) | 0.62 kWh | 0.49 kWh | −21 % |
| Battery capacity | ≈ 43.3 kWh (estimate) | 44.8 kWh (configured) | +3.4 % |

The same comparison appears live in the dashboard. It shows the real-vs-model table
with provenance on both sides, "unavailable" where the model cannot predict a metric
(peak power, charging), and the rule-based validation summary. The summary uses fixed
bands, with *ok / info / warning / limitation* levels, and no generated prose.

[![Real vs HARVEST model table for mission 63 with real and model values, provenance badges, differences and colour-coded errors, followed by the rule-based validation summary with ok, info, warning and limitation findings](./images/diagnostics-real-vs-model.png)](./images/diagnostics-real-vs-model.png)

*Figure 22 — Real vs HARVEST model comparison and rule-based validation summary for mission 63.*

**Main findings:** the measured energy with the configured capacity reproduces the SOC
drop within 1.5 points, so capacity is not the problem; the configured PTO power
(10 kW) is ≈ 40 % above the measured PTO-active battery power (7.1 kW, traction
included); while switched off (42.9 h) the SOC fell by at most 5 points where HARVEST's
idle drain predicts 28.7; peak power (26.9 kW) stayed at 59 % of the configured
maximum.

**Export.** KPIs export as JSON or CSV — `python -m harvest_integrations.telemetry.kpi …`,
or the dashboard's export buttons. Every value carries its formula, source signals,
provenance, the input file's SHA-256 and the analysis version.

**Future live data.** The CSV replay is one implementation of the `TelemetrySource`
abstraction that a live AWS source will use once its interface is known.

## Architecture

```
  ┌──────────────────────────────── HARVEST core ─────────────────────────────────┐
  │  Task scheduler · charging strategies · 15-min farm simulator     (main.py)    │
  │  MARL agents (marl/) · Prediction (predictor/) · ROI & investment (roi/)       │
  │  Live task service (reuses the scheduler) · Mission KPIs & model validation    │
  └───────────┬─────────────────────────────────────────────────────▲──────────────┘
              │ FleetInterface: snapshot() / submit(commands)       │ canonical telemetry
     ┌────────┴─────────┐                                   TelemetryNormalizer
  Simulation     DeviceFleetInterface                                │
  backend              │ DeviceIO                             TelemetrySource
  (reference)    Modbus TCP · OPC-UA                    CSV replay ✓ · AWS (scaffold)
                       │                                             │
            farm-device simulator                        ZETRABOT mission export
            (or real field devices)

  server.py — HTTP API + dashboard (Operations · Live Farm · Analytics · ROI · Diagnostics)
     ├─ /api/fleet/* ◄──► fiware-sync ◄──► Orion-LD / MongoDB   (NGSI-LD entities,
     │                                       ▲       │            inbound FarmCommand)
     ├─ /api/* ──► ROS 2 nodes ── DDS ───────┘       └─ notifications ──► history (SQLite)
     │             (/harvest/*, every engine)                                  │
     ├─ /api/analytics/* ◄─────────────────────────── reads ───────────────────┘
     └─ /api/fleet/*, /api/tasks ◄──► ROS 2 bridge of Isaac Sim (/harvest/sim/*)
                                         └──► Isaac Sim 6.0.1 or GPU-free stub
                                              (physical execution, measured poses back)
```

- Prediction, MARL, ROI and KPI validation are HARVEST modules, not external
  integrations.
- The FIWARE, ROS 2 and Isaac layers consume the same HTTP fleet API and share one
  JSON schema.
- Telemetry is inbound only, and control goes out only through `FleetInterface`.

## Quick start

**Host Python** — the simulator and dashboard, without Docker:

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python main.py        # simulate all scenarios -> outputs/ (CSVs + charts)
python server.py      # dashboard on http://localhost:8765
python -m roi --config config.yaml --start 2026-01-01 --end 2026-12-31 --horizon 10   # ROI CLI
```

**Docker stacks** — the integration layers. Needs Linux, Docker with Compose and
Python 3.10+ (on Debian/Ubuntu with `python3-venv`), and access to PyPI on the first
launch for MuJoCo CPU:

```bash
./run_harvest_dashboard.sh              # everything: open the printed URL, click Start simulation
./run_harvest_dashboard.sh stop         # tear everything down (also: status, logs [service])
```

That one command starts the dashboard, the Modbus/OPC-UA device simulator, FIWARE and a
small host controller, and leaves the simulation **stopped** until someone clicks
**Start simulation** on the Live Farm tab. *Automatic* then runs Isaac Sim if this
computer has it, otherwise MuJoCo once it is prepared, otherwise the built-in Lightweight CPU
engine — so a standard CPU computer works with no GPU, NVIDIA driver or ROS 2 installation.
HARVEST's ROS 2 node starts by itself if its image is already there; otherwise **Enable ROS 2**
in Diagnostics prepares it once. No mode, environment variable or second terminal is needed.

For automation and compatibility the explicit modes remain:

```bash
./run_harvest_dashboard.sh fiware       # dashboard + devices + FIWARE and history only
./run_harvest_dashboard.sh full         # + ROS 2 nodes that also accept fleet commands
./run_harvest_dashboard.sh ros topic list   # any ros2 command, inside the ROS 2 container
./run_harvest_dashboard.sh isaac        # the default stack, with Isaac Sim started at once
./run_harvest_dashboard.sh isaac-demo   # the same loop with the GPU-free simulator stand-in
./run_harvest_dashboard.sh replay --file telemetry/telemetria_mision_63.csv --speed 20
                                        # replay the ZETRABOT mission (add --stack fiware for NGSI-LD)
./run_harvest_dashboard.sh isaac-stop   # stop only Isaac Sim; the page offers Start simulation again
./validate_harvest_stack.sh             # end-to-end check of what is running (exit code = failures)
```

**Local overrides.** Put personal settings in `config.local.yaml` (git-ignored,
deep-merged over `config.yaml` at every start), for example a predictor backend, task
count or seed. Start from `config.local.yaml.example`; delete the file to return to
the defaults.

Tests: `python -m unittest discover tests`. Protocol, ROS and real-mission tests skip
themselves when their prerequisites are absent.

```bash
python -m unittest tests.test_preview tests.test_dashboard_static   # browser preview: format, relay, routes (no GPU, no browser)
pip install playwright && python -m playwright install chromium     # once, optional
python -m unittest tests.test_dashboard_browser                     # the real page in headless Chromium (skipped without Playwright)
HARVEST_ISAAC_VIEW_MODE=none ./scripts/run_isaac_sim.sh --self-test-preview   # GPU host: real Isaac capture smoke test
python -m tests.support.fake_preview_producer --dir /dev/shm/harvest-preview-$(id -u)   # labelled TEST FIXTURE frames for UI work
```

The fake producer draws flat colours stamped "TEST FIXTURE - not Isaac Sim"; Live Farm
shows them as *Test fixture*, never as *Live*. They exercise the relay and the page,
not Isaac Sim.

## Key results

| Result | Evidence |
|---|---|
| **Grid-cap compliance** — every coordinated strategy (`smart` … `marl`) peaks at the 10.5 kW cap; `naive` reaches 14.4 kW and `night_only` 14.0 kW | `python main.py` (committed config) |
| **Cost at equal service** — `full_smart` vs `naive`: energy cost −28 % (€22.38 vs €31.18), grid kWh per completed task −26 %, same task completion (95.2 %). `night_only` is cheapest in absolute terms but completes only 71 % of tasks | `outputs/scenario_summary.csv` |
| **Autonomous control** — 100 % of decisions executed without manual intervention (target ≥ 70 %); all four plan-change events handled; peak 10.53 kW against a 10.5 kW cap | `python -m harvest_control.demo_autonomous_control [--events]` |
| **Forecasting** — farm-load MAPE 22.98 % (target ≤ 25 %), reported at Stage 2 | [docs/project-status.md](docs/project-status.md) |
| **Cross-protocol operation** — OPC-UA command → Modbus-observed charger / grid effect → NGSI-LD mirror | Diagnostics demo, `validate_harvest_stack.sh` |
| **Physical execution** — a tractor commanded by HARVEST physically drives to its charger and docks (real Isaac Sim 6.0.1 and the stub); task progress flows back to HARVEST | `isaac` / `isaac-demo` + validation |
| **Real field data** — ZETRABOT mission 63 replayed through the canonical telemetry model and mirrored to NGSI-LD | `replay` + validation |
| **Model validation** — HARVEST over-predicts mission energy by ≈ 37 % (19.93 vs 27.37 kWh); capacity assumption broadly consistent | [docs/telemetry.md](docs/telemetry.md) |
| **ROS 2 ↔ FIWARE without a bridge** — Vulcanexus Jazzy and Orion-LD talk over DDS: a reading is in the broker 1.0 ms after it was published (median), a command on ROS 2 after 0.6 ms; every message is stored or named as lost | [measurements](docs/dds-fiware-experimental-validation.md), `scripts/validate_dds.py` |
| **Explained alerts** — a tractor that stood still by itself in a simulated day was reported with its evidence; the day ended with its open work named, not counted as done | [case study](docs/case-study-tractor3-stall.md) |

Current validation on this branch (2026-12-31, uncommitted state): the unit suite passes
(1,262 tests, 1 skipped); `validate_harvest_stack.sh` passes 29 / 29 on the `isaac-demo` stack
with the mission replay running, and 20 with Lightweight, where the replay and Isaac checks are
skipped; `scripts/validate_dds.py --parallel` passes 84 / 84. All of it ran with simulated
farms and one replayed recording, not with a connected tractor.

The Stage-2 TPI table ([docs/project-status.md](docs/project-status.md))
reports ≈ 40 % peak and ≈ 42 % cost reduction for TPI1 from the Stage-2 study; the
numbers above are what the currently committed configuration reproduces.

## Limitations

- **Field validation:** there is currently **one** real ZETRABOT mission. The
  single-mission calibration candidates are proposals, not final model parameters. A
  calibration fitted to it has only been checked against held-out days of that same
  mission; neither the nominal nor a calibrated consumption model is independently
  validated.
- **Telemetry content:** the supplied CSV has **no GPS stream** and **no charging
  state or charging cycle**, so charging behaviour cannot yet be validated.
- **AWS:** the live AWS telemetry source is **not implemented** pending the ZETRABOT
  AWS interface details; only a scaffold exists behind `TelemetrySource`.
- **No direct control:** the real ZETRABOT is **not directly controlled** in this
  deployment; Modbus / OPC-UA control runs against the bundled device simulator.
- **Isaac Sim** uses a **functional proxy vehicle**, not an exact ZETRABOT model.
- **Live Farm** is a **preview**: about 5 frames a second at 960×540, no sound, and
  **one shared Isaac camera** — a camera change is seen by everyone watching. Browser 3D,
  the Farm map and their onboard views are per viewer. The task list is refreshed on its own and is not frame-locked to
  the picture. Watching needs **no authentication** — anyone who can reach the port can
  watch, which is why the default launch publishes it on this computer only; starting
  the simulator and moving the camera need a local or signed-in operator. The operator
  token is a single shared secret, not per-user accounts, and travels in clear text
  unless you put TLS in front of the dashboard. Full-rate viewing remains NVIDIA's
  native WebRTC client.
- **Onboard cameras and datasets** are simulation only: estimated calibration, flat
  ground, no reversing, and no battery level in the recordings (it is exported as missing,
  not as a label). In Isaac Sim the time offset between a recorded state and its image is
  not measured.
- **Tractor batteries on Live Farm** are an estimate from configured values per kilometre,
  hour and task, the same with every engine. Slopes, soil, a towed load, temperature and
  ageing are not modelled, and as shipped nothing charges a tractor by itself: Return to
  charge has to be switched on, and is for simulated tractors
  ([details](docs/live-farm-simulation.md#tractor-batteries)).
- **Towing**: a few sequences of trailer tasks leave the pair where it cannot turn; the
  tractor then stops and says why, and the task stays open.
- **Analytics** covers simulated days and one replayed recording. The energy a simulated
  tractor uses is an estimate, good for comparing days of one farm and not for the
  consumption of a real tractor. Alerts use fixed limits; a real tractor needs its own.
- **ROS 2 over DDS**: Orion-LD keeps only the newest message of a topic, so what it could not pass
  on in time is lost, and counted. The tested version crashes when a single notification exceeds
  about 61.9 kB; HARVEST stays below that. Camera images are not published yet.
- **MARL** agents are **rule-based**. The learned-policy (PPO) hooks exist, but no
  trained policy is shipped.
- **Forecasting:** `ForecastBundle` headroom forecasts are available but not yet used
  by the rule-based scheduler.
- **Semantics:** capacity estimates and the `DischEnrgActualSesion` interpretation
  need confirmation from the ZETRABOT team and the official battery specification.
- **ROI** outputs depend entirely on the financial assumptions supplied; the shipped
  values are demonstration figures.

## Documentation

| Topic | Document |
|---|---|
| Installation, CLI, dashboard usage, configuration, dependencies | [docs/getting-started.md](docs/getting-started.md) |
| Launcher modes, fleet API, FleetInterface, DeviceIO, FIWARE, Isaac, Diagnostics | [docs/integrations.md](docs/integrations.md) |
| Analytics: figures, alerts, API, export, storage, recovery | [docs/analytics.md](docs/analytics.md) |
| ROS 2: topics, frames, clocks, switch, how they reach Orion-LD over DDS | [docs/ros2-integration.md](docs/ros2-integration.md) |
| Measured: delivery, latency, limits and outages of ROS 2 → DDS → Orion-LD | [docs/dds-fiware-experimental-validation.md](docs/dds-fiware-experimental-validation.md) |
| Case study: the Tractor 3 stall | [docs/case-study-tractor3-stall.md](docs/case-study-tractor3-stall.md) |
| Phase 4 handoff: architecture, schema, tests, open work | [docs/phase4-handoff.md](docs/phase4-handoff.md) |
| Real ZETRABOT telemetry: replay, signal dictionary, KPIs, provenance, validation, AWS | [docs/telemetry.md](docs/telemetry.md) · [AWS scaffold](harvest_integrations/aws/README.md) |
| Live Farm: simulation engines, kiwi plantation, ZETRABOT model, farm profiles, views and controls, assets | [docs/live-farm-simulation.md](docs/live-farm-simulation.md) |
| Onboard cameras, trailer hitch, driving datasets: calibration, format, validation, gaps | [docs/onboard-cameras-and-datasets.md](docs/onboard-cameras-and-datasets.md) |
| Isaac Sim layer: contract, robot models, WebRTC, walkthrough | [harvest_integrations/simulators/isaac/README.md](harvest_integrations/simulators/isaac/README.md) |
| Simulation model: scenarios, consumers, task lifecycle, KPIs | [docs/simulation-model.md](docs/simulation-model.md) |
| Prediction module (backends, NN training, ForecastBundle), MARL engine, dynamic events | [docs/prediction-and-marl.md](docs/prediction-and-marl.md) |
| ROI & investment analysis: methods, formulas, dashboard, CLI | [docs/roi.md](docs/roi.md) |
| Project status (TPIs) and target architecture | [docs/project-status.md](docs/project-status.md) |
| Repository structure | [docs/repository-structure.md](docs/repository-structure.md) |

## Contact

**Simeon Tsvetanov** · set@hpc.bg
High Performance Creators Ltd · Sofia, Bulgaria · [hpc.bg](https://hpc.bg)
O-CEI Challenge P6C1 · Application ID: 691486e3b5fba953e852532f
