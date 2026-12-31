# Live Farm: plantation, vehicle and simulation engines

One command starts HARVEST; the simulation itself starts only when an operator
clicks **Start simulation**.

```bash
./run_harvest_dashboard.sh          # then open http://localhost:8765 (Live Farm tab)
./run_harvest_dashboard.sh stop
```

The page opens with the simulation **stopped**, the farm clock **held** and a
drawing of the configured plantation labelled *Preview · simulation stopped*.
Loading, refreshing, opening another tab, switching views and polling never
start a simulator. Pick a simulator and a farm, click once, and the page shows
the stages the launch actually reaches and then switches to live by itself.

```
Simulator [Automatic ▾]   Farm [Pilot 6 · grid ▾]   [Start simulation]
Automatic selected Lightweight CPU · Isaac Sim is unavailable
View [Browser 3D ▾]   Camera [Whole farm ▾]   [Reset view] [Fullscreen]
```

**Stop simulation** ends a session HARVEST started (it asks first when tasks are
unfinished) and returns to the stopped preview. The simulator and the farm can
only be changed while stopped. Starting begins a **new farm day** with the
chosen farm's tasks, tractor positions and energy inputs; your view, camera,
selection and the Operations / ROI results carry over. *Run another farm day*
restarts the day inside the running session.

| | |
|---|---|
| ![Stopped preview, Browser 3D](media/live-farm/stopped-preview-browser3d.jpg) Stopped preview (Browser 3D, grid profile) | ![ZETRABOT model](media/live-farm/zetrabot-closeup-browser3d.jpg) ZETRABOT-inspired model with a mower, Lightweight CPU session |
| ![Kiwi row](media/live-farm/kiwi-row-browser3d.jpg) Orchard-row view | ![Depot](media/live-farm/depot-browser3d.jpg) Charging depot |
| ![Farm map](media/live-farm/farm-map.jpg) Farm map (no WebGL needed) | ![Isaac Sim](media/live-farm/isaac-whole-farm.jpg) The same farm in the real Isaac Sim camera |
| ![MuJoCo session](media/live-farm/mujoco-session-browser3d.jpg) MuJoCo CPU day, Browser 3D | ![Agrivoltaics](media/live-farm/agrivoltaics-browser3d.jpg) Agrivoltaics study profile, Lightweight CPU, Browser 3D |
| ![Isaac row](media/live-farm/isaac-kiwi-row.jpg) Isaac Sim, orchard-row preset | ![Isaac vehicle](media/live-farm/isaac-zetrabot.jpg) Isaac Sim, follow view |

These are screenshots of real sessions on the development machine (the Isaac ones
from Isaac Sim 6.0.1 on an RTX 4090), not generated illustrations. Phone-width
captures: [map](media/live-farm/mobile-farm-map.jpg),
[Browser 3D](media/live-farm/mobile-browser3d.jpg).

## Simulation engines

| | Lightweight CPU | MuJoCo CPU | Isaac Sim |
|---|---|---|---|
| Shown as | Kinematic simulation | CPU rigid-body physics | PhysX vehicle physics, RTX camera |
| Needs | nothing beyond `requirements.txt` | prepared by the first launch (headless, no OpenGL) | NVIDIA GPU, Isaac Sim 6, the ROS 2 bridge container |
| Motion | positions advanced along planned routes at a set speed | rigid chassis on four driven wheels; contact with ground and obstacles | PhysX wheeled vehicle driven by the same goals |
| What HARVEST sets | the pose (it is kinematic, and says so) | bounded wheel-velocity commands only | drive commands; routes from the shared planner |
| What is read back | — | position, heading, velocity, contacts | pose, speed, docking, from PhysX |
| Blocked route | stops when the planner finds no way (trailer clearance, goal off the tracks); it does not simulate contact | tractor stays blocked; the task cannot complete | tractor stops with a reason while towing; without a trailer it stops but has no `blocked` flag yet; the task does not complete either way |
| Views | Browser 3D, Farm map | Browser 3D, Farm map | Browser 3D, Farm map, Isaac camera |

**Automatic** prefers Isaac Sim, then MuJoCo, then Lightweight, using cheap
checks (is the install there, is there a GPU, does a tiny MuJoCo model step) and
says which engine it chose and why the others were not chosen — before launch.
An explicit choice is never substituted: if it cannot start, the session is
marked failed with the cause and offers *Try again* or *Start with … instead*.
The engine never changes during a run.

**One authority.** HARVEST's task service owns task progress and farm time. An
engine reports through one endpoint (`POST /api/tasks/progress`), and a report
is accepted only from the engine and launch of the current session, in order.
Reports from a stopped, superseded or different engine are refused and counted
(`refused` in `/api/simulator/state`); a failed session is suspended rather than
continued on a clock.

### How MuJoCo is set up

You do nothing. `./run_harvest_dashboard.sh` starts a check in the background, as you,
and the dashboard does not wait for it:

| State | What happens | What the page shows |
|---|---|---|
| checking | The interpreters below are tried. One that works is used as it is: no pip, no network. | nothing, or *Preparing MuJoCo CPU…* |
| installing | Only if none works: `.venv-mujoco` is created in the project and `requirements-mujoco.txt` installed there, once. | *Preparing MuJoCo CPU…*; its Start is disabled, the other engines are not |
| validating | MuJoCo is imported, a model stepped and the real HARVEST worker run offline, without touching a session. | the same |
| ready | The engine becomes selectable without a reload or restart. If Automatic now means MuJoCo, the line says so before you start. | *MuJoCo CPU is ready.* |
| failed | Nothing is retried until the next launch. | the reason and what to do; Lightweight CPU and Isaac Sim work |

It needs Python 3.10+ with venv support (Debian/Ubuntu: `apt install python3-venv`) and
access to a Python package index, once. It never uses sudo, never changes another
environment or a `.venv-mujoco` it did not make, never rebuilds one by itself and is
never started by a page, `status` or `stop` (`stop` ends one that is running; the next
launch continues it). The log is `mujoco_setup.log` in the run directory
(`/tmp/harvest-isaac-<uid>`).

**Offline or managed computers.** `HARVEST_MUJOCO_AUTOSETUP=0 ./run_harvest_dashboard.sh`
installs nothing; an environment that already works is still used. Or name a prepared
interpreter with `HARVEST_MUJOCO_PYTHON`, which also switches the setup off. pip's own
settings (`PIP_INDEX_URL`, `pip.conf`, proxies) are honoured, so an internal package
index works too.

The interpreter is looked for on the **host**, in this order: `HARVEST_MUJOCO_PYTHON`,
`.venv-mujoco`, `.venv`, the interpreter running the controller. The first that passes
is used for both the check and the worker. A wrong `HARVEST_MUJOCO_PYTHON` is an error,
not a reason to try the next one.

The page distinguishes a bad interpreter, missing permission, a timeout, MuJoCo or one
of its dependencies not installed, an unsupported version, a native library that does
not load and a failed physics step. Results are cached, so status polling runs no
checks; **Recheck availability** (operators, only while stopped) refreshes them without
starting anything. The controller keeps the environment variables it was started with:
after changing one, run `./run_harvest_dashboard.sh stop` and launch again.

### MuJoCo approximations

Skid steering on four equal wheels; rigid wheels and chassis, no suspension and
no tyre model; flat ground; trellis rows, buildings, tanks, cabinets and other
vehicles as boxes and cylinders from the shared inventory (not the display
meshes — the high-detail orchard is never loaded into physics). Wheel commands
are velocity targets limited in speed and torque. With a wheelbase longer than
the track, skid steering scrubs: the measured yaw authority is about 0.30 rad/s,
so the controller stops and pivots at corners sharper than 30°. A tractor that
is told to move and makes neither 0.25 m nor 8° of progress in 5 s is reported
`blocked`, and a blocked tractor cannot report arrival.

### When tractors meet

There is **no traffic coordination**: no right of way, no route reservation, no
replanning around another moving tractor. What happens depends on the engine.

- **Lightweight CPU** is kinematic and has no contact between vehicles. Two tractors
  can be drawn overlapping (up to 1.4 m deep in our runs). An overlap there is not a
  collision, and must not be counted as one.
- **MuJoCo CPU and Isaac Sim** have contact. Tractors that meet head-on push against
  each other and can block for the rest of the day; one can also push another off its
  line until it stands against a trellis. HARVEST keeps such a task unfinished, and a
  blocked tractor is reported as `blocked`. Nothing completes it artificially.

It is rare on the Pilot 6 profiles (three tractors, six tasks) and common on the
larger default farm: MuJoCo completed 12, 16 and 17 of its 20 tasks in three seeded
days, where Lightweight completed all 20. For a complete day on a CPU use Lightweight
or a Pilot 6 profile. The reported positions, speeds and `blocked_reason` are enough to
detect a standstill later without changing how the vehicles drive.

Separately, HARVEST's scheduler sometimes moves a task back and forth between two
tractors from one second to the next. Each then turns for its new goal. This is older
than the physical engines and is not corrected here.

### Isaac Sim

The launcher, controller, ROS 2 bridge, MJPEG preview, camera commands and the
optional native WebRTC stream are unchanged. When the session's farm profile
matches the scene the bridge sends, Isaac loads the orchard as a generated USD
layer of instanced assets and dresses the driveable proxy with the ZETRABOT
visual model; otherwise it logs why and uses the plain field. Vehicle motion is
PhysX-driven (wheel torques on a rigid body); the vines, posts and canopy are
static colliders/visuals, and task "work" is a timed dwell at the task — no
cutting, pruning or harvesting process is simulated in any engine.

## Views are separate from engines

| View | What draws it | Camera |
|---|---|---|
| Browser 3D | this browser (WebGL, packaged three.js) from the positions the engine reports | yours alone |
| Farm map | this browser (Canvas 2D) — used automatically when WebGL is unavailable, lost or disabled; includes an HTML fleet and task list | yours alone |
| Isaac camera | Isaac Sim's RTX camera, relayed as MJPEG | **shared**: one camera, every viewer sees it; pause, snapshot and fullscreen are local |

The line above the picture names both, e.g. *View: Farm map · Engine: MuJoCo CPU*.
Switching views keeps the mission, the selection and the session.

Live Farm shows no recording and no example image. Without a GPU, Isaac Sim or
WebGL the supported fallback is the **Lightweight CPU** engine with the
**Farm map**; while stopped, the picture area shows a preview of the configured
plantation. If no engine can start, the page states the cause the controller
reported instead of substituting a picture.

### Controls

| Action | Browser 3D / Isaac camera | Farm map |
|---|---|---|
| Left drag | orbit | pan |
| Right drag, middle drag, Shift + left drag | pan without rotating | pan |
| Wheel | zoom | zoom |
| Double-click the ground | centre there (angle and zoom kept) | centre there |
| Shift + arrow keys | pan | pan |
| Reset view | whole farm; follow and pan cleared | same |

Presets: Whole farm, Charging depot, Top down, Orchard row, Follow tractor,
Task zone. Panning leaves *Follow tractor* at the current pose; orbit and zoom
keep following. In the Isaac camera a pan moves eye and target together so the
grabbed ground point stays under the pointer (letterboxing and fullscreen are
accounted for), the target is clamped to the farm plus 15 m, and each gesture is
sent as bounded `pan` / `focus` commands through the same validated camera
pipeline and applied on the Kit thread. Only operators can move the shared
camera.

**Onboard cameras** look through fixed mounts on a tractor, in Browser 3D or as a
native Isaac capture; the towed bin trailer articulates in every engine and view. See
[onboard-cameras-and-datasets.md](onboard-cameras-and-datasets.md).

The **battery** percentage comes from the farm's device simulation, which changes it
only while a tractor charges or supplies power. Driving and field work draw nothing
from it, so a constant value during a drive is expected, and is not a measurement.

## Farm profiles

A profile changes the drawn equipment **and** the simulation inputs together.
`config.yaml` is untouched and remains available as *Launch configuration*.

| Profile | Grid | PV | Storage | Drawn |
|---|---|---|---|---|
| `pilot6_grid` (default for the launcher) | 10.5 kW connection (distinct from the 6.6 kW per charger) | none | none | orchard, depot, two charging bays |
| `pilot6_offgrid_solar` | none (0 kW; imports stay zero) | 20 kWp ground array for charging and irrigation | only if configured (none by default) | + ground PV array; unmet demand is reported when energy runs out |
| `pilot6_agrivoltaics` | 10.5 kW | 12 kWp elevated panels over rows 3–6 of Block B | none | + panel tables over those rows; labelled *Study scenario* |

The agrivoltaics profile is a study input. HARVEST models no shading or crop
effect and claims no energy saving from it.

### Sources and assumptions

| Item | Value | Basis |
|---|---|---|
| Grid connection | 10.5 kW, no installed PV or stationary storage | O-CEI Pilot 6 description |
| Tractor battery (pilot preset) | 44 kWh nominal, 96 V, four 11 kWh 24 V packs in series | O-CEI Pilot 6 description; configurable in the profile |
| ZETRABOT published figures | 4 motors, 25.6 kW nominal / 45.2 kW peak, 18 km/h, 44.8 kWh in eight 5.6 kWh modules, 6.6 kW AC, 10 kW PTO | Zetrack specification; kept separately in `farm/vehicle.py` (`published`) |
| Field 180 × 120 m, four blocks, tracks, yard | design assumption | **not surveyed** |
| Row, vine and post spacing 5 m; T-bar trellis | design assumption typical of pergola/T-bar kiwi | **not surveyed** |
| Depot: shed, two bays, cabinets, grid cabinet, weather station, pump house, tank | design assumption | shed, weather station, tank are decorative; chargers, grid, pump are simulated |
| Six tasks of the demonstration day | design assumption | task markers are point goals with a work radius, not parcel boundaries |
| PV sizes in the off-grid and agrivoltaics profiles | scenario inputs | not an installation |

The plantation is a **representative reconstruction** of a kiwi plantation of
the kind GARAIA manages in Spain. It is not a survey of a real site.

## ZETRABOT model

ZETRABOT is made by **Zetrack**; **MyZetrack** is its application. The model
here is an original, ZETRABOT-*inspired* **approximation**: dimensions were
estimated from the manufacturer's published photographs, no CAD was available,
and no manufacturer artwork or logo is used.

| Estimated | Value | | Physics estimate | Value |
|---|---|---|---|---|
| Length × width | 2.60 × 1.36 m | | Mass | 1450 kg |
| Deck / frame height | 1.02 / 2.28 m | | Wheel mass | 38 kg |
| Wheelbase / track | 1.46 / 1.06 m | | Work / top speed | 2.8 / 5.0 m/s |
| Wheel radius / width | 0.40 / 0.30 m | | Accel / brake | 1.2 / 2.5 m/s² |
| Ground clearance | 0.34 m | | Route clearance radius | 1.6 m |

A low flat deck on four equal tyres, an open driving position inside a tubular
frame, a sensor bar with two GNSS domes, lights, tread, a charging inlet and a
fleet number. Three levels of detail (detailed, medium, low-cost). Wheels turn
with distance travelled and the body turns with the reported heading. A mower,
pruning platform or bin trailer is drawn when the assigned task names one.

## Shared farm model and assets

`harvest_integrations/farm/` is the one description every engine and view uses.

* **Frame:** metres; origin at the field's south-west corner; **Z up**; x east,
  y north; heading in degrees counter-clockwise from +x; quaternions `(w, x, y, z)`.
  Browser (three.js, Y up): `(X, Y, Z) = (x, z, −y)`. The tests use an
  asymmetric layout so a mirrored axis fails.
* **Layout** (`layout.py`): rows, posts, vines, tracks, yard, bays, equipment and
  camera targets with stable IDs and a fingerprint, computed from the profile.
* **Inventory** (`inventory.py`): what is simulated vs decorative, and the coarse
  collision shapes used by MuJoCo, the route planner and Isaac.
* **Routes** (`routes.py`): one grid planner (obstacles inflated by the vehicle's
  clearance), used by all three engines.
* **Assets** (`assets.py`, `export.py`): procedural meshes exported once to a
  versioned bundle — `farm/assets/farm_assets.glb` (1.2 MB) + `manifest.json`
  for the browser and `farm_assets.usda` for OpenUSD. Assets are **placed at
  run time** from the layout (instanced), so changing a task list or a profile
  rebuilds no USD. Dynamic poses and task state are never baked into a layer.

```bash
python -m harvest_integrations.farm build       # regenerate the bundle (authoring only)
python -m harvest_integrations.farm check       # bundle matches the generator; IDs, scale, transforms
python -m harvest_integrations.farm layout --profile pilot6_grid
python -m harvest_integrations.farm inventory --profile pilot6_grid
```

The bundle is committed; nothing is downloaded or built at run time, and
OpenUSD tooling is not needed to run HARVEST. Provenance: all geometry is
generated by this repository (same licence), with no third-party assets.

**REHEARSE.** The structure above (shared layout, reusable USD layers with
instanced scenery and simplified collision, compact GLB + JSON browser bundle,
versioned fingerprints) follows the architecture the assignment describes.
REHEARSE's flattened USD-to-MJCF converter was **not evaluated**: no REHEARSE
checkout was available where this was built. MuJoCo models come from a small
deterministic direct exporter (`simulators/mujoco_backend.build_mjcf`) fed by
the shared inventory.

## API additions

* `POST /api/simulator/start` — `{}` still works (Automatic, current farm).
  Optional `backend` (`auto`, `isaac`, `mujoco`, `lightweight`) and `profile`
  (a known profile ID). Anything else is refused. Concurrent starts make one
  session.
* `POST /api/simulator/stop` — `{"session_id": "<launch id>"}`; operators only;
  only the session HARVEST manages.
* `GET /api/simulator/status` — adds `engines` (choices, availability, reasons,
  what Automatic resolves to), `farm` (profiles), `actions`, session and launch
  IDs, `views`, stage, scene and layout fingerprints, safe messages.
* `GET /api/farm/layout[?profile=]` — the plantation, once per fingerprint.
* `GET /api/simulator/state` — time-stamped dynamic state with a sequence number.
* `POST /api/simulator/camera` — adds `{"pan": [dx, dy]}` (ground metres) and
  `{"focus": [x, y]}`, and the `orchard_row` preset.
* `POST /api/simulator/recheck` — `{}`; operators, only while stopped.
* `POST /api/simulator/onboard` — `{"session_id", "tractor", "mount"}` or
  `{"session_id", "release": true}`; operators, Isaac sessions only.
  `GET /api/simulator/onboard` and `…/onboard.jpg` read the newest frame.

Loopback binding by default, operator sign-in for remote access, CSRF checks,
the private controller socket and process-ownership checks are unchanged. Engine
command lines are fixed in `control/engines.py`; no request carries a path or a
command.

**External simulator.** If a simulator HARVEST did not start is running, the page
shows *External simulator · view only*, offers no Stop, and never terminates or
adopts it. Stop it where it was started; Start returns when it exits. This is
shown differently from an unreachable controller ("Simulation control is
unavailable").

## Removed / deprecated

The **Recorded example** panel (a GIF with Play / Stop), the *EXAMPLE IMAGE*
still behind the start and failure cards, and the "See a recorded example"
buttons were removed from Live Farm. With them went:

- `GET /media/isaac-sim-task-cycle.gif` and `GET /media/isaac-sim-farm-overview.jpg`
  — now `404`, like any unknown path. The dashboard was their only consumer.
- the `recorded_example` object (`available`, `animation_path`, `still_path`)
  in `GET /api/visualization`. It was never part of the documented response
  (see [integrations.md](integrations.md)) and only the dashboard read it, so
  it was removed without a deprecation period; a client that read it should
  treat a missing key as "not available". The schema id stays
  `harvest-visualization/1.0`; every documented field is unchanged.

The image files themselves remain in `images/` for the README. Telemetry
replay, the Snapshot button and dataset export are unrelated and unchanged.

## Troubleshooting

| Symptom | Cause / what to do |
|---|---|
| Automatic chose Lightweight CPU | The line under the selector says why (no GPU, Isaac Sim not found, MuJoCo not installed). |
| MuJoCo is "unavailable here" | The page gives the reason and the repair; `mujoco_setup.log` has the detail. After repairing it, run `./run_harvest_dashboard.sh` again (a running stack is left as it is). |
| MuJoCo has to be checked or repaired by hand | `./scripts/setup_mujoco.sh --check` diagnoses and installs nothing; without an option it does what the launcher does; `--recreate` rebuilds an environment it made. `python3 -m harvest_integrations.control mujoco-check` lists every interpreter tried. |
| A tractor with the trailer stops | The selection card gives the reason, for example no clearance or a turn too tight for the pair. The task stays open. |
| Start is disabled | The chosen engine cannot run here; choose another or Automatic. |
| No engine can start | Choose Lightweight CPU (it needs no GPU, Isaac Sim or MuJoCo). If that fails too, the card gives the actual cause and Diagnostics has the detail; no recording is shown in its place. |
| Farm map instead of Browser 3D | WebGL is unavailable or was lost; the note on the view says so. The map shows the same live farm. |
| Isaac shows a plain field | The Isaac log line `farm: …` gives the reason (profile unknown, or the scene does not match the layout). |
| Clock stays held ~15 s after Start | Normal: the device simulator is recreated for a clean farm day before tasks may advance. |
| "External simulator · view only" | Another Isaac process is running; HARVEST will not stop it. |
