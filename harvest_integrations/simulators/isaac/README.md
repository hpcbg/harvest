# HARVEST × NVIDIA Isaac Sim (optional physical/3D layer)

Isaac Sim provides an **optional** physical simulation layer for entities
HARVEST already models: tractors driving across the farm, docking at charging
stations, charger activity. HARVEST remains authoritative for energy
management, scheduling, agent decisions and semantic state; Isaac only
*executes and visualises* the physical behaviour and reports the measured
result back. The architecture follows WISEPACK's proven Isaac integration,
adapted from manipulation to farm mobility.

```text
HARVEST agents / scheduler
        |
   FleetInterface / DeviceIO           (unchanged; single seam for all backends)
        |
   /api/fleet/* HTTP API  ──►  ros2-bridge (fleet)  ──►  /harvest/fleet/* topics
                                                              |
                                                      isaac-bridge (ROS 2 node)
                                                              |  /harvest/sim/command
                                                              |  /harvest/sim/telemetry
                                                              ▼
                                     Isaac Sim (host)  or  GPU-free stub (isaac-demo)
```

The bridge derives motion **goals** from the semantic fleet state (a tractor
with a charger assignment gets that charger's field coordinates as its drive
target); the simulator *drives* the tractor there, detects docking physically
and publishes measured poses back.

In Isaac each tractor is a **PhysX articulation** — a chassis rigid body, four
wheel rigid bodies, four revolute joints with angular velocity drives — so it
reaches a charger because its wheels turn against the ground and the body
accelerates, steers and rolls to a stop. Nothing is teleported, and the poses
HARVEST receives are *measured* from the simulated bodies, which is what makes
arrival and docking observations rather than assertions. (The GPU-free stub
instead interpolates in a straight line; Diagnostics always says which of the
two is connected.) Telemetry surfaces in the Diagnostics tab
(`Isaac Sim` component), in `GET /api/integrations/status`, and — when the
FIWARE profile is up — as the `urn:ngsi-ld:FarmSimulation:isaac` NGSI-LD
entity.

## The orchard scene and the ZETRABOT visuals

When a session runs a farm profile (the launcher's default is `pilot6_grid`) and the
scene the bridge sends matches that profile's layout, Isaac loads the plantation as a
generated USD layer (`farm_<fingerprint>.usda`, written beside the preview files) that
references the packaged, instanced assets in `harvest_integrations/farm/assets/`, and
dresses the driveable proxy with the ZETRABOT-inspired visual model. Colliders are the
coarse shapes of the shared inventory; the visual meshes carry no physics. Tractors
follow routes from the shared planner (`farm_scene.WaypointGuide`: project onto the
route, steer at a point 2.5 m ahead) through the unchanged drive controller, so they
go round the vine rows. If the profile is unknown or the scene does not match, the
log line `[harvest-isaac] farm: …` says why and the plain field is used. See
[docs/live-farm-simulation.md](../../../docs/live-farm-simulation.md).

The camera accepts `pan` (ground metres), `focus` (a ground point) and the
`orchard_row` preset in addition to the earlier operations; all are validated by
`visualization/camera.py` and applied on the Kit thread.

## Running

### Without Isaac installed (recommended first)

```bash
./run_harvest_dashboard.sh isaac-demo
```

Starts the whole stack plus a **GPU-free stand-in** (`stub.py`) driven by the
same `contract.py` + `motion.py` code the real Isaac app runs — the full
HARVEST → ROS 2 → simulator → HARVEST loop, end to end, on any machine.
Diagnostics shows the component as `SIMULATED` (honesty rule: a stand-in never
pretends to be Isaac).

### Watching it in a browser: the Live Farm tab

```bash
./run_harvest_dashboard.sh        # then open http://localhost:8765 and click Start simulation
```

The bare command leaves Isaac Sim **stopped**; the Live Farm tab's **Start simulation**
button launches it through the host controller
([how, and who may](../../../docs/integrations.md#simulator-control)), shows each
observed startup stage, and switches to the camera when frames arrive.
`./run_harvest_dashboard.sh isaac` remains for automation: the same stack with the
simulator started at once.

**Camera controls** (operators): a selector — *Whole farm*, *Charging depot*,
*Top down*, *Follow tractor_N*, *Task zone task_NNN* — plus Reset view, orbit, tilt
and zoom (buttons; arrow keys, `+`, `-`, `0` with the picture focused; drag; the wheel
while focused or fullscreen).  They move the real `/World/HarvestFieldCamera` prim on
the simulation thread, so every viewer — and NVIDIA's native stream, which shows the
same camera — sees the change; the page says so and shows each change as pending until
the simulator acknowledges it.  Physics, routes, task scheduling and the telemetry
contract are untouched: the camera code reads tractor poses and writes one transform.

| preset | framing |
|---|---|
| Whole farm | the scene's original eye and target, bit for bit; *Reset view* returns here and cancels a follow |
| Charging depot | the chargers' centroid with a 14 m apron for pads and approach lanes |
| Follow tractor | 26 m from the tractor's measured pose at 32°, eased (0.4 s time constant) so a pivoting vehicle does not shake the picture; your zoom and orbit are kept |
| Task zone | a task's work zone, from its real coordinates; absent from the list when a task has none |
| Top down | straight down over the field's bounds with a 10 % margin and a horizontal up vector (never the degenerate Z-up) |

Orbit, tilt and zoom are bounded (elevation 8°–90°, distance multiplier 0.2–3, at
least 6 m from the target, at least 1 m above the ground).  If a followed tractor or
task disappears, or the stage is rebuilt, the view returns to *Whole farm* and the page
says why.

```bash
HARVEST_ISAAC_VIEW_MODE=none ./scripts/run_isaac_sim.sh --self-test-camera
# passes with:  [harvest-isaac] self-test-camera ok
```

boots Isaac Sim, follows a driving tractor through the real command mailbox, applies
top-down + orbit + tilt, resets, and requires the camera prim's transform to equal the
original in all 16 values.

No client to install. The dashboard's **Live Farm** tab shows the simulator's own
spectator camera (`/World/HarvestFieldCamera`) as an **MJPEG preview** over read-only routes: about
5 frames a second at 960×540. It is on by default for the real Isaac launcher and
works in every view mode (`desktop`, `webrtc`, `none`), because it does not use Kit's
livestream at all. It is **not** a second simulation, a desktop mirror or an animation:
every frame is the running application's viewport.

```
 HOST (GPU)                                          DOCKER bridge network
┌────────────────────────────────────────┐         ┌──────────────────────────────┐
│ Isaac Sim 6.0.1  (harvest_isaac.py)    │         │ harvest  (server.py)         │
│  simulation thread                     │         │  PreviewRelay thread         │
│   └ every 1/fps s (monotonic clock):   │         │   └ polls frame.bin (stat),  │
│     capture_viewport_to_buffer         │         │     validates, keeps the     │
│      └ copy RGBA → 1-slot hand-off     │         │     newest JPEG in memory    │
│  worker thread "harvest-preview"       │  tmpfs  │  GET /api/visualization      │
│   └ Pillow: resize, RGB, JPEG q75      │ ──────► │  GET …/stream.mjpg           │
│     write frame.bin (atomic replace)   │  :ro    │  GET …/frame.jpg             │
│     write status.json (1 s heartbeat)  │  mount  │        │ published port 8765 │
└────────────────────────────────────────┘         └────────┼─────────────────────┘
   /dev/shm/harvest-preview-<uid>   ──►   /run/harvest-preview        ▼
                                                        any browser, same origin
 ROS 2 (DDS, UDPv4) carries commands out and telemetry back. This preview puts no
 pixels on ROS; the tractors' own cameras are a separate matter, see "Onboard
 cameras on ROS 2" below.
 NVIDIA WebRTC (49100/TCP + 47998/UDP), when enabled, is a separate path from Kit
 to NVIDIA's own client; the dashboard never proxies or embeds it.
```

**Why a shared directory and not a loopback HTTP relay.** Isaac runs on the host; the
dashboard runs in a container on a bridged network. Loopback in the container is the
container, not the host, so a producer listening on the host's `127.0.0.1` is
unreachable from it — and making it reachable would mean a new listening port on a
wider interface. A private directory (`0700`, memory-backed where `/dev/shm` exists)
mounted **read-only** into the container needs no port, works identically in `lite`
mode (both processes on the host), and lets either side start first.

**What is in it** (`harvest-preview/1`, `harvest_integrations/visualization/frames.py`):
`frame.bin` — a magic line, a one-line JSON header (session id, sequence, size, capture
time, source) and the JPEG, replaced atomically so a reader never sees half a frame —
and `status.json`, the producer's heartbeat, state and a reason from a fixed vocabulary.
Nothing else is read from the directory, and no path in it comes from a request.

| variable | default | accepted | meaning |
|---|---|---|---|
| `HARVEST_ISAAC_PREVIEW` | `1` | `0`/`1` (also `off`/`on`, `false`/`true`) | `0` switches the browser preview off for this simulator run |
| `HARVEST_ISAAC_PREVIEW_FPS` | `5` | 0.2 – 30 | capture rate, throttled on the monotonic wall clock |
| `HARVEST_ISAAC_PREVIEW_QUALITY` | `75` | 30 – 95 | JPEG quality |
| `HARVEST_ISAAC_PREVIEW_SIZE` | `960x540` | 160x90 – 1920x1080 | bounding box; the viewport's proportions are kept |
| `HARVEST_ISAAC_PREVIEW_DIR` | `/dev/shm/harvest-preview-<uid>` (else `/tmp/…`) | a directory | where frames are exchanged; both launchers compute the same default |
| `HARVEST_PREVIEW_RELAY` | `1` | `0`/`1` | dashboard side: `0` disables the relay and its routes' content |
| `HARVEST_PREVIEW_MAX_VIEWERS` | `8` | 1 – 64 | concurrent stream connections; the next one gets `503` + `Retry-After` |
| `HARVEST_PREVIEW_ALLOWED_ORIGINS` | empty | comma-separated origins | extra origins allowed to read the preview (normally none) |

An invalid value stops the launcher before Kit boots (exit code 9) and says which
variable. `HARVEST_ISAAC_VIEW_MODE` and `HARVEST_ISAAC_AUTOSTART` behave as before.
Pillow, the only dependency, ships inside Isaac Sim's own Python (12.2.0 in 6.0.1), which
is the environment that encodes; the dashboard never decodes or re-encodes an image and
`server.py` imports nothing from Isaac.

**What it costs** — measured on this project's host (RTX 4090, Isaac Sim 6.0.1,
headless, `--self-test-drive` / `--self-test-preview`, one tractor driving 334 m):

| | loop rate | frames | encode + write |
|---|---|---|---|
| preview off | 156.5 updates/s | — | — |
| preview on (5 fps, 960×540, q75) | 154.3 updates/s | 284 of 284 captures published, 0 dropped, 4.93 fps | ≈ 8 ms on the worker thread |

In the full stack, Kit's CPU use (≈ 515 % of one core) and GPU use (≈ 46 %, 2.86 GB)
were the same with the preview off, on with no viewer, and on with two viewers; the
dashboard container used ≈ 3 % of a core in all cases. Two simultaneous viewers received
byte-identical streams: frames are encoded once, in Isaac, however many people watch.

**Failure behaviour.** The farm never waits for the preview. A capture that does not
return is abandoned after 2 s; a frame that arrives while the encoder is busy replaces
the waiting one (counted as *superseded*); an encoder error is logged at most once every
30 s and reported as a state. The dashboard distinguishes: *starting* (simulator up, no
frame yet), *live*, *stale* (frames stopped — last frame kept, labelled, greyed), *disabled*
(switched off, with the fix), *error* (capture or encoder), *unavailable* (no simulator,
or a stopped one). A frame left by a previous session is never shown: the producer
deletes it on start and on stop, and the relay only calls a frame live after watching it
arrive. `./run_harvest_dashboard.sh isaac-restart` is recovered automatically by an open
page (measured: back to *Live* 19 s after the restart command, on a new session id).

**Access.** The preview routes are served by the dashboard on its existing port and
binding; no new port is opened. They are same-origin only — no CORS grant,
`Cross-Origin-Resource-Policy: same-origin`, and requests whose `Sec-Fetch-Site`,
`Origin` or `Referer` name another site get `403`. Like the rest of the dashboard they
carry **no authentication**: whoever can reach port 8765 can watch. Keep the port on
loopback or a network you trust, or put an authenticating reverse proxy in front.

**Behind a reverse proxy.** The page calls the API relative to its own address, so a
custom `HARVEST_PORT`, a remote hostname, HTTPS termination and a path prefix all work
unconfigured; pass the original host as `X-Forwarded-Host`. Turn response buffering
**off** for the stream route or frames arrive in bursts (the server already sends
`X-Accel-Buffering: no`, which nginx honours):

```nginx
location /api/visualization/stream.mjpg {
    proxy_pass http://127.0.0.1:8765;
    proxy_buffering off;
    proxy_read_timeout 1h;
    proxy_set_header X-Forwarded-Host $host;
}
```

**GPU smoke test** — the proof that capture works on a given machine; it needs no
HARVEST stack and no browser:

```bash
HARVEST_ISAAC_VIEW_MODE=none ./scripts/run_isaac_sim.sh --self-test-preview
# passes with:  [harvest-isaac] self-test-preview ok      (exit code 0)
```

It boots Isaac Sim, drives a tractor under physics with the preview running, then reads
the published file back and requires at least five frames, a decodable non-blank image,
a frame no older than 5 s and at least half the target rate. `--self-test-drive` is the
same run with the preview off, for comparing the printed loop rates.

| what you see in Live Farm | cause | fix |
|---|---|---|
| *Start the farm simulation* | the simulator is stopped | click **Start simulation** |
| *The simulation did not start* · a cause | the launch failed; the card names the cause and the next step | follow it; the simulator's own log is `/tmp/harvest-isaac-<uid>/isaac.log` |
| *Simulation control is unavailable* | the host controller is not reachable from the dashboard | `./run_harvest_dashboard.sh` (starts it again, touches nothing else); its log is `/tmp/harvest-isaac-<uid>/controller.log`. With rootless Docker the container cannot open the private socket directory |
| no Start button, *You are watching…* | the dashboard is published to a network and you are not signed in | *Operator sign-in* with the token in `$HARVEST_CONTROL_DIR/operator.token` |
| *No live camera is connected.* | a launch mode without browser control, and no simulator has written to the preview directory | use the default launch; on a custom setup check both sides agree on `HARVEST_ISAAC_PREVIEW_DIR` |
| *GPU-free stand-in · telemetry only.* | `isaac-demo` — the stand-in renders nothing | expected; use `isaac` on a GPU host for a picture |
| *Waiting for the first camera frame.* for more than a minute | Isaac still booting, or the scene not applied yet | `tail -f /tmp/harvest-isaac-<uid>/isaac.log`; the Diagnostics tab shows the simulator's state |
| *The browser preview was switched off…* | `HARVEST_ISAAC_PREVIEW=0` | restart Isaac without it (`isaac-restart`) |
| *…cannot encode images* | Pillow missing from the Python running `harvest_isaac.py` | use Isaac Sim's own `python.sh` (the launcher does) |
| *Camera reconnecting · last frame N s ago* | frames stopped while the simulator process is still running | automatic; nothing is restarted. If it persists, `./run_harvest_dashboard.sh isaac-restart` |
| picture arrives in bursts through a proxy | proxy buffering | `proxy_buffering off` on the stream route |
| `503` from the stream | no fresh frame, or `HARVEST_PREVIEW_MAX_VIEWERS` reached | wait (`Retry-After`), or raise the limit |
| the dashboard stops answering after about a minute in `isaac` / `isaac-demo`, logs say *Too many open files* | an image built with `asyncua` 3 before the `opcua_io.py` fix in this change | rebuild/restart from this revision |

### With Isaac Sim, watched over WebRTC

Optional, and independent of the browser view above: NVIDIA's native stream, for
full frame rate and resolution in NVIDIA's own client.

One command starts everything — the stack, the bridges and Isaac Sim itself:

```bash
HARVEST_ISAAC_VIEW_MODE=webrtc \
HARVEST_ISAAC_STREAMING=1 \
HARVEST_ISAAC_HEADLESS=1 \
./run_harvest_dashboard.sh isaac
```

Then **open the NVIDIA Isaac Sim WebRTC Streaming Client** and connect it to the
URL the launcher prints (`http://127.0.0.1:49100` by default). A browser cannot
show this stream: the installed Isaac Sim 6.0.1 livestream package ships no
in-browser client at all, and an HTTP GET to the signal port returns 501. The
client needs **both** ports — `49100/TCP` for signalling and `47998/UDP` for
media — so a TCP-only SSH tunnel negotiates a connection and then shows no
picture. From another machine:

```bash
ssh -L 49100:127.0.0.1:49100 <user>@<this-host>   # plus UDP 47998, see below
```

Isaac takes a minute or two on a cold start (shader compilation). The launcher
does **not** block on it: `tail -f /tmp/harvest-isaac-$(id -u)/isaac.log` and
wait for `[harvest-isaac] READY`, or watch the Diagnostics tab go from
`inactive` to `healthy`. `./run_harvest_dashboard.sh stop` stops the stack *and*
Isaac; `status` reports whether Isaac is running.

To run Isaac yourself instead (a second terminal, a debugger, a different
model):

```bash
HARVEST_ISAAC_AUTOSTART=0 ./run_harvest_dashboard.sh isaac
./scripts/run_isaac_sim.sh                       # GUI if a display exists
```

#### How you watch it: one variable

`HARVEST_ISAAC_VIEW_MODE` settles the whole viewing configuration, because the
individual switches interact — WebRTC needs headless, a desktop window needs a
display, and telemetry-only needs neither. Setting them separately is how you
end up asking for a GUI stream on a machine with no display and getting neither.

| mode | what happens | how you watch |
|---|---|---|
| `desktop` | a window on the host display | your own NoMachine / Sunshine+Moonlight / VNC session |
| `webrtc` | headless + Isaac's WebRTC livestream | NVIDIA Isaac Sim WebRTC Streaming Client |
| `none` | headless, no stream | telemetry only (Diagnostics, `/api/integrations/status`) |

In **every** mode the dashboard's Live Farm tab also shows the farm camera in a
browser (see above), unless `HARVEST_ISAAC_PREVIEW=0`. The view mode decides only
the *native* way of watching.

Streaming knobs, all optional: `HARVEST_ISAAC_STREAM_HOST` (the **advertised**
address, not the bind address — Kit binds `0.0.0.0` regardless, so this cannot
restrict access), `HARVEST_ISAAC_SIGNAL_PORT` (49100/TCP),
`HARVEST_ISAAC_STREAM_PORT` (47998/UDP), `HARVEST_ISAAC_STREAM_URL` (for a
reverse proxy), `HARVEST_ISAAC_STREAM_FPS`.

**The stream has no authentication and no encryption.** Advertising loopback
does not restrict who can reach the port; that is a firewall decision. Prefer
loopback plus an SSH forward, a firewall rule scoped to one client address, or
an authenticated reverse proxy.

#### Why the launcher scrubs the environment

Isaac Sim runs **on the host in its own bundled Python, never in Docker**
(WISEPACK rule: it needs the GPU, its own Python ABI and its own ROS 2 build).
`scripts/run_isaac_sim.sh` is a port of WISEPACK's proven
`scripts/run_wisepack_isaac.sh`. It locates the installation (`ISAAC_SIM_ROOT`
overrides auto-detection), **scrubs the ROS environment** — sourcing a host
`/opt/ros` puts an ABI-incompatible `rclpy` ahead of Isaac's internal ROS 2 and
crashes its C extension — then sources Isaac's *own* `setup_ros_env.sh` to put
Isaac's ROS libraries back (without it `librmw_implementation.so` fails to load
and `import rclpy` raises), keeps only `ROS_DOMAIN_ID` (default 42), and pins
`RMW_IMPLEMENTATION=rmw_fastrtps_cpp` on both ends. The `isaac`-mode containers
run with `network_mode: host` because DDS discovery does not cross a bridged
Docker network.

#### DDS transport: UDPv4, and why it is pinned

Both ends set `FASTDDS_BUILTIN_TRANSPORTS=UDPv4`
(`scripts/run_isaac_sim.sh` and the `ros2-bridge-isaac` / `isaac-sim-stub`
services). This is a fix for a measured failure, not a preference.

Fast DDS prefers **shared memory** between participants on one host. Isaac runs
on the host as the invoking user; the ROS 2 containers run as root with
`ipc: host`, so their SHM segments are root-owned mode `0644` and the host user
cannot map them read-write. Fast DDS does not then fall back to UDP for a pair
it has already matched on a SHM locator, so the failure mode is the worst
possible one: **discovery succeeds and no data ever arrives.** `ros2 topic list`
shows `/harvest/sim/telemetry`, `ros2 topic echo` times out forever, and nothing
anywhere logs an error.

Measured on this machine (host Isaac `rclpy` ↔ `harvest:ros2`, domain 42, both
Fast DDS 2.14.6 at the time):

| configuration | discovery | data |
|---|---|---|
| default transports (SHM + UDP) | topic visible | **never delivered** |
| container as `--user 1000:1000` | topic visible | delivered |
| `FASTDDS_BUILTIN_TRANSPORTS=UDPv4` | topic visible | delivered |

UDPv4 is what HARVEST uses because it does not couple the container's user to
whoever happens to run Isaac. The traffic is two latched JSON strings at 2 Hz,
so loopback UDP costs nothing measurable. `HARVEST_DDS_TRANSPORT=DEFAULT`
restores Fast DDS's own preference on both ends if you want to re-test this.

The containers have since moved to Vulcanexus Jazzy (Fast DDS 3.4), which
Orion-LD needs ([docs/ros2-integration.md](../../../docs/ros2-integration.md)).
Isaac Sim keeps its own Fast DDS 2.14, and the two exchange these messages over
UDPv4: 42,878 of 42,879 commands and 42,878 of 42,929 telemetry messages arrived
in a test of both directions at once.

Stale segments from a killed participant hang every later `ros2` command with no
error at all, so `scripts/clean_dds_shm.sh` (ported from WISEPACK) is run before
Isaac starts and after it stops.

#### Useful flags

`--headless`, `--self-test` (validate the Isaac + ROS 2 boot without HARVEST),
`--self-test-drive` (build a local scene and prove a tractor *physically*
drives, reporting measured displacement — the test that catches a vehicle whose
wheels spin without traction), `--self-test-preview` (the same drive with the
browser preview running, then a check of the frames it actually published),
`--self-test-ros-cameras` (one tractor that drives and turns while a subscriber of
its own listens to the front and rear camera: on demand, rate, one stamp for picture,
CameraInfo and transform, and the pose against the renderer's own camera; exit 1 on
any problem, `--self-test-report FILE` keeps the figures), `--list-models`,
`--robot-model ID`, `--max-runtime S`, `--speed M_PER_S`, `--dock-radius M`.

#### Onboard cameras on ROS 2

The simulator's ROS 2 node publishes each tractor's front and rear camera as
`sensor_msgs/Image` and `CameraInfo`, with the frames down to the optical frame
(`ros_cameras.py`). What a subscriber gets, how it is kept in step with the
physics, and what was measured is in
[docs/ros2-integration.md](../../../docs/ros2-integration.md#camera-images-isaac-sim).
Three things matter here:

- **On demand.** A render product is made when a program subscribes to
  `image_raw`, and released two seconds after the last one left. Without a
  subscriber the cameras cost nothing. The operator's onboard view and the
  data-set recorder share the same render products (`onboard.py`).
- **One stamp.** Replicator names the simulation time a frame shows; the step
  history turns it into the wall time of that step, and the picture, its
  CameraInfo and `odom -> base_link` are sent with it. A frame whose step is not
  known is not sent (`skipped.unknown_step`).
- **Checked before it is sent.** For every frame the pose the transforms give is
  compared with the camera the renderer used (`CameraParams`). The three
  annotators of a frame (pixels, camera, reference time) are, about once in
  several thousand frames, one frame apart: such a frame names the step after
  the one its camera stands at. A frame beyond 5 mm or 0.05 degrees is withheld
  (`skipped.disagrees`, `tf_check.withheld`) and the next one is sent at once;
  after `WITHHOLD_FRAMES` in a row the pictures go out and are counted
  (`tf_check.outside`). `simulator.ros_cameras.tf_check` in the telemetry names
  the last such frames with the step that would have fitted; Diagnostics shows
  the largest difference and both counts.

`HARVEST_ISAAC_ROS_CAMERAS=0` switches the topics off; `HARVEST_ISAAC_ROS_CAMERA_HZ`,
`HARVEST_ISAAC_ROS_CAMERA_STREAMS` and `HARVEST_ISAAC_ROS_TF` are described in the
document above. Limits: front and rear only (the hitch camera is not published);
the principal point is the picture's centre; with DLSS the renderer upscales, which
the 640 x 480 picture shows as slightly soft edges; the trailer's frame is
published by HARVEST's own node on the other network.

## Which robot represents a tractor

Isaac needs a *body* for something HARVEST models only as an id, a position and
a state of charge. That choice is isolated in
[`robot_models.yaml`](robot_models.yaml) + [`robots.py`](robots.py), and
**nothing above the simulator knows what a tractor looks like** — the
`harvest-sim/1.0` contract, the bridge, FleetInterface, Diagnostics and FIWARE
address tractors by HARVEST id and field coordinates only.

```bash
./scripts/run_isaac_sim.sh --list-models
HARVEST_ISAAC_ROBOT_MODEL=proxy_utility_tractor ./scripts/run_isaac_sim.sh
```

| model | provider | what it is |
|---|---|---|
| `proxy_utility_tractor` (default) | procedural | a 2.6 × 1.35 m four-wheel skid-steer vehicle with a cab and a load bed, built in the stage. Approximately a compact electric agricultural utility vehicle (ZETRABOT class) |
| `zetrabot_usd` | usd | **the seam for the real model** — disabled until a `zetrabot.usd` exists on this machine |
| `nova_carter` | usd | a stock NVIDIA AMR, for checking that the integration is not proxy-specific |

The proxy is the default deliberately: it needs no asset download, no Omniverse
Nucleus connection and no network, so on any machine with Isaac Sim installed it
always works. It is **not** a ZETRABOT CAD model and does not pretend to be one.

**Replacing the proxy with a real ZETRABOT model** is an edit to
`robot_models.yaml` and nothing else: point `asset_path_candidates` at the USD
file, name its articulation root, base link and per-side wheel joints, set
`enabled: true`, and select it with `HARVEST_ISAAC_ROBOT_MODEL=zetrabot_usd`. No
HARVEST code, no bridge change, no contract change.

## HARVEST's tasks in the field

The demonstrator shows the farm's actual work, not just its vehicles.  Every
task HARVEST has scheduled for the day is drawn where it is, and the tractor
assigned to it drives there, works for as long as HARVEST said the work takes,
and reports back.

**The division of labour is the point, so it is worth stating plainly.**

| decision | who |
|---|---|
| what work exists, where, with what priority and deadline | HARVEST (`main.build_simulation_config` → `task_generator`) |
| which tractor gets which task, in what order, and when | HARVEST (`main.Scheduler.assign_tasks` — *called*, not reimplemented) |
| whether a task is finished | HARVEST (`harvest_integrations/tasks.py`) |
| where the tractor actually is, whether it reached the work zone, how far through the work it is | Isaac Sim (reported as evidence) |

Isaac Sim has no scheduler, no queue and no priorities.  It is told a location,
a work radius and a number of seconds; a report about a task a tractor was not
given is ignored, and no report can create, reassign or cancel anything.

```text
HARVEST task scheduler ─► FleetInterface/DeviceIO ─► ROS 2 ─► Isaac Sim
pose / arrival / progress / completion ─► ROS 2 ─► HARVEST ─► FIWARE + Diagnostics
```

### What you see on the stream

**The view is fixed and automatic.** `scene.py` authors a spectator camera
(`/World/HarvestFieldCamera`) fitted to the tractors, the chargers and every task
marker, and `harvest_isaac.py` points the viewport at it after every stage build
(`streaming.select_spectator_camera`). The desktop window and the WebRTC stream
therefore open on the same framed view of the whole farm, and the same farm always
gives the same picture; nothing has to be positioned by hand. A client can still
navigate away, and the next stage build brings the view back. The framing is pure
arithmetic (`scene.frame_points`, covered by `tests/test_isaac_scene.py`): it looks
across the short axis of the scene at 48° below the horizon and stands as close as
the outermost marker allows.

**The exposure is two numbers.** Every surface is a plain display colour, so
`SKY_INTENSITY` and `SUN_INTENSITY` in `scene.py` are the scene's exposure. They
were measured against the rendered frame: at the original 1200 / 2600 the field
rendered near-white and the task colours were indistinguishable pastels; at
250 / 600 each state in the table below reads as itself.

Each task is a **work zone** (a disc of exactly the work radius HARVEST sent), a
**pole and sign**, an **assignment flag** and, for the task being travelled to
or worked, a **tall beam** visible across the field.  Colour carries the state:

| state | colour | meaning |
|---|---|---|
| pending | grey | known, not due or not yet assigned |
| assigned | amber | a tractor is on its way |
| active | green | being worked, right now |
| completed | dark green | done — deliberately dim, so the eye stops counting it |
| deferred | orange | was due, preempted or its window slipped; waiting again |
| missed | red | the window closed |

Only `assigned` and `active` tasks get the beam, so an 800 m field with twenty
markers still answers "where is the action?" at a glance.

**Which tractor is going to which task** needs no caption: every tractor carries
an identity colour as a roof stripe (blue, magenta, yellow, … in tractor-id
order) on an off-white body, and its task's flag is painted the same colour.  **What a tractor is busy with** is its beacon: amber travelling, green
working, blue charging, grey idle.

`integrations.tasks` in `config.yaml` tunes this: `work_radius_m` (6),
`seconds_per_work_minute` (1.0 — matching the 60x farm clock, so a 30-minute
task takes 30 s to watch), `max_visualised_tasks` (24 — the rest are still
scheduled, just not drawn).

### Charging still wins

Charging is not special-cased anywhere in the task layer.  HARVEST's scheduler
already refuses to hand work to a charging tractor below 40 % (and may take a
well-charged one off a charger as a last resort, releasing it properly), and the
fleet backend already refuses to send a tractor with live work to a charger.
Where a charger assignment and a task assignment overlap for the moment of a
transition, the simulator drives to the charger — see `goals_from_snapshot`.

### The task day

Task windows are datetimes on the configured day; the live farm clock is a
time-of-day that runs at 60x and wraps at midnight.  The service anchors one to
the other, so windows open and close while you watch, and **rolls the day over**
when the last deadline passes — regenerating the day's work through the same
authoritative builder.  A stack left running therefore keeps having work to do
instead of becoming a museum piece.  A freshly started stack begins at 08:00,
which is when the first windows open.

### Watching it

```bash
curl -s localhost:8765/api/tasks | python3 -m json.tool     # the whole schedule
curl -s localhost:8765/api/tasks/goals                      # what the simulator is told
```

and the Diagnostics **Farm tasks** row, which is deliberately three or four
lines:

```text
tractor_2 -> task_018, travelling, 248 m remaining
tractor_1 -> task_003, working, 62%
tractor_3 -> charger_1, charging
```

It also states which layer is executing: `physical` when Isaac is reporting
progress, `clock` when HARVEST is advancing the work itself because no simulator
is connected.  A clock-driven task must never read as a physically executed one.

## The fast documentation demo

On the normal farm one task takes two to three minutes to reach and work, which is
right for the scenario and useless for a recording or a five-minute review.
[`examples/isaac_fast_demo.yaml`](../../../examples/isaac_fast_demo.yaml) is a
**profile** for that: the same three tractors and two chargers on a compact farm,
with six short jobs laid out along three straight tracks.

```bash
HARVEST_ISAAC_VIEW_MODE=webrtc ./scripts/run_isaac_sim.sh          # wait for READY
HARVEST_CONFIG_PROFILE=examples/isaac_fast_demo.yaml \
HARVEST_ISAAC_AUTOSTART=0 ./run_harvest_dashboard.sh isaac
```

Isaac goes first so that it is already listening: the work opens at 09:00 farm time,
one minute after the stack starts, and a simulator that connects later finds the
tasks already advanced by HARVEST's clock. Measured on this machine, from the 09:00
assignment: arrival after 4 s, all six tasks completed (`completed_by: physical`)
after 26 s; then a `request_charge` for `tractor_3` docks it on `charger_1` about
20 s later. A recording of an earlier session, on the plain field, is kept for reference
([docs/media/isaac-fast-demo.mp4](../../../docs/media/isaac-fast-demo.mp4)).

What the profile changes is the farm, not the machinery. `HARVEST_CONFIG_PROFILE`
names one YAML file that is deep-merged over `config.yaml` (after
`config.local.yaml`); unset, nothing changes, and `config.yaml` — the scenario the
KPIs are quoted from — is never edited. The tasks are a static list instead of the
generated day, but `main.Scheduler` still assigns them; driving speed, the dock
radius and the one-second-per-task-minute work timer are the defaults.

The layout is tracks converging on the chargers for a measured reason. A tractor is
built facing the charging area, and the skid-steer proxy is only fast when it is
pointed at its target (see the notes at the end of this file): a first version with
parallel rows left the outer tractor 17° off its row, 25 s late, and every tractor
then drew a task in somebody else's row. `tests/test_config_profile.py` checks that
every task lies on its tractor's track and that the scheduler keeps it there.

## The initial world

Deliberately simple, and built from HARVEST's own `config.yaml` (via
`contract.scene_from_config`) so there is no second list of farm structure: a
flat field with crop rows sized to contain everything, **three tractors**
(`tractor_1`, `tractor_2`, `tractor_3` at their configured field coordinates,
clearly separated), **two charging stations** (`charger_1`, `charger_2` — a
bright pad, a post, and a head that turns green while the station is delivering
power), **HARVEST's scheduled tasks** as work zones with poles and signs (see
above), sky and sun lighting, and a fixed spectator camera framing the tractors,
the chargers and the work, selected in the viewport automatically. Deliberately absent: buildings, terrain, obstacles, crops
as geometry, vehicle cameras, and perception of any kind.

## The demonstrator

1. Start `./run_harvest_dashboard.sh isaac` (with the WebRTC variables above),
   or `isaac-demo` for the GPU-free stand-in.
2. Open the dashboard's **Diagnostics** tab → the `Isaac Sim` card shows the
   connection, simulator state and telemetry age, and beneath it a few live
   lines: the robot model, the WebRTC endpoint, the ROS 2/DDS domain and
   transport, how many tractors are synchronised and driveable, and one line per
   tractor with its pose, heading, speed, physical state, assigned charger,
   distance to it and whether it has docked. Deliberately a handful of lines:
   this stays an operational diagnostics view, not a simulation monitor.
3. Command a charge through the normal abstraction (any of these):
   - press **RUN CROSS-PROTOCOL DEMO** in Diagnostics;
   - `python3 examples/isaac_sim_demo.py`;
   - `curl -X POST localhost:8765/api/fleet/command -d '{"commands":[{"type":"request_charge","target_id":"tractor_1"}]}'`
4. HARVEST assigns a charger (semantic, instant, from its own energy model).
   The bridge turns that assignment into a physical goal; Isaac turns the goal
   into wheel velocities, and the tractor **visibly drives** across the field,
   turns toward the pad and rolls to a stop on it. Watch
   `distance_to_charger_m` fall and `docked` flip in
   `GET /api/integrations/status`, and watch the charger head turn green when
   HARVEST reports the station delivering power.
5. Isaac reports the arrival; HARVEST moves the tractor's operational state on
   from *its* side. Charging power and grid behaviour continue to come from the
   existing Modbus/OPC-UA devices and the HARVEST energy model — Isaac computes
   no SOC, no energy and no schedule.
6. With FIWARE up, the same state appears at
   `http://localhost:1026/ngsi-ld/v1/entities/urn:ngsi-ld:FarmSimulation:isaac`.

`./validate_harvest_stack.sh` runs this loop automatically when a simulator is
connected (skipped otherwise).

## Wire contract (`harvest-sim/1.0`)

Defined once in [`contract.py`](contract.py) — pure stdlib, imported by the
bridge, the stub and Isaac's interpreter alike, so the ends cannot drift.
Two `std_msgs/String` topics carrying versioned JSON (no custom message
package: Isaac's interpreter cannot import colcon-built packages, same as the
fleet bridge's rationale):

| topic | writer | QoS | payload |
|---|---|---|---|
| `/harvest/sim/command` | isaac-bridge | RELIABLE, TRANSIENT_LOCAL, depth 1 | scene spec (until acknowledged) + per-tractor goals + charger state |
| `/harvest/sim/telemetry` | simulator | RELIABLE, TRANSIENT_LOCAL, depth 1 | simulator identity/state + measured entity poses + stats |

Latching matters: Isaac takes tens of seconds to boot and must not miss the
scene command; a message with a mismatched schema MAJOR is refused, never
best-effort parsed. The scene carries a fingerprint computed identically on
both ends; telemetry acknowledges the fingerprint of the scene *as applied*,
never echoes the request, and the bridge keeps re-sending the scene until the
acknowledgement matches.

The schema is now `harvest-sim/1.3`; every step since 1.0 only added fields, so
an older reader still works.  1.3 says **who is speaking**: every telemetry
message carries `launch_id` (the name HARVEST's controller gave this launch,
`HARVEST_LAUNCH_ID`), `session_id` (this start of the simulator) and `seq` (1,
2, 3, …).  HARVEST hears only the launch its controller named, and of two
messages the newer one, so a simulator left over from the launch before, or a
message that arrives late, cannot touch a task.  A simulator started by hand,
where no controller named a launch, is told from the one before it by its
session.

## Files

| file | runs where | role |
|---|---|---|
| `contract.py` | everywhere | topics, schema, scene/goal derivation, fingerprints |
| `motion.py` | stub | straight-line kinematics + work stopwatch (the stand-in's physics) |
| `../../tasks.py` | HARVEST API | the live task service — HARVEST's scheduler, driven |
| `stub.py` | Docker (`isaac-demo`) | GPU-free stand-in simulator |
| `robot_models.yaml` | host | **the only robot list** — the ZETRABOT seam |
| `robots.py` | host, Isaac's `python.sh` | registry, the procedural vehicle, skid-steer control |
| `scene.py` | host, Isaac's `python.sh` | the demonstration world (field, chargers, camera) |
| `streaming.py` | host, Isaac's `python.sh` | WebRTC livestream configuration |
| `preview.py` | host, Isaac's `python.sh` | browser preview: throttled viewport capture on the simulation thread |
| `onboard.py` | host, Isaac's `python.sh` | the tractors' camera sets: render products shared by the operator view, the data-set recorder and ROS 2 |
| `ros_cameras.py` | host, Isaac's `python.sh` | front and rear camera on ROS 2: on demand, one stamp, the check against the renderer |
| `../../sensor_streams.py` | everywhere | the camera-state document (`harvest-ros-cameras/1`): what an engine publishes, or why not |
| `../../farm/sensor_frames.py` | everywhere | camera link and optical frames from the calibration in `farm/sensors.py` |
| `../../visualization/producer.py` | host, Isaac's `python.sh` | preview settings, bounded JPEG worker, atomic publish, heartbeat |
| `../../visualization/frames.py` | everywhere | the `harvest-preview/1` file format (stdlib only) |
| `../../visualization/relay.py`, `access.py` | HARVEST API | newest-frame relay, freshness, viewer slots; same-origin rule |
| `harvest_isaac.py` | host, Isaac's `python.sh` | the Isaac Sim app and its loop |
| `../../../scripts/run_isaac_sim.sh` | host | env-scrubbing, view-mode-settling launcher |
| `../../../scripts/clean_dds_shm.sh` | host | removes orphaned Fast DDS segments |
| `../../../ros2_ws/src/harvest_ros/harvest_ros/isaac_bridge.py` | Docker | HARVEST ↔ simulator bridge node |

Tests: `tests/test_isaac_contract.py` (wire contract + kinematics),
`tests/test_isaac_robots.py` (registry, steering arithmetic, streaming
configuration, Diagnostics facts), `tests/test_isaac_scene.py` (spectator-camera
framing, task-state colours), `tests/test_config_profile.py` (the fast demo
profile), `tests/test_live_tasks.py` (task assignment
through the fleet interface, physical execution, and the rule that a simulator
report is evidence and never instruction). `tests/test_preview.py` covers the browser
preview end to end short of Kit (file format, settings, the publishing worker, relay
states, the HTTP routes) with a labelled fake camera, `tests/test_dashboard_static.py`
pins the Live Farm colour key to `scene.py`, and `tests/test_dashboard_browser.py`
drives the real page in headless Chromium when Playwright is installed.
`tests/test_isaac_ros_cameras.py` covers the camera publisher short of Kit: demand,
budget, stamps, frames, the check against the renderer and what is reported.
All run without Isaac, a GPU or ROS.
Anything that needs PhysX is covered by `--self-test-drive`, which measures
actual displacement rather than asserting that a command was sent.

## Notes for the next person

Three failures cost real time here, all with the same signature — the wheels
turn at exactly their commanded velocity, with no load and no error, and the
vehicle does not move:

* **A scaled rigid body carrying joints.** A joint's `localPos` is expressed in
  its body's own space, and that space carries the prim's scale, so an anchor of
  0.775 m on a chassis scaled 2.6 becomes 2.0 m. Bodies that carry joints are
  unscaled Xforms with a scaled child holding the collider.
* **Wheel gprim colliders.** `UsdGeom.Cylinder` + `CollisionAPI` produced no
  usable contact on this install: the vehicle settled onto its hull (chassis z
  0.72 → 0.50 = `height/2`) with the wheels turning in the air. Same-radius
  sphere colliders, with the cylinders kept as visuals, carry it.
* **Instrumentation that breaks what it measures.** Adding a rigid body to a
  *playing* stage, and wrapping articulation links in a separate `RigidPrim`
  view, each invalidated every PhysX tensor view in the process: reads and drive
  commands then failed with `Failed to get ... from backend` and a whole test run
  was meaningless. If a prim is part of an articulation, ask the articulation.
  To change the stage: stop, author, play, re-bind.

The single most useful number when a vehicle will not move is the **root
height**: authored `ground_clearance + height/2` means the wheels are carrying
it; `height/2` means they are not.

Then three more, from making the tractors actually *arrive* somewhere:

* **Cap the turn by the speed, never the speed by the turn.** A skid-steer
  vehicle cannot turn tightly at speed, so `drive_towards` pivots on the spot
  beyond 20° of misalignment and otherwise clamps the yaw to
  `degrees(v / MIN_TURN_RADIUS)`.  The inverse (`v ≤ ω·R`) looks equally
  plausible and is a lower bound, not an upper one: it clamped a 5° heading
  error to 0.55 m/s and crawled across an 800 m farm.
* **The minimum turn radius is a measurement.** 6 m is fine on paper (0.27 g at
  4 m/s) and skidded in PhysX — forward speed collapsed from 3.0 to 0.6 m/s
  mid-corner with the wheels still turning at 10 rad/s.  That was with the speed
  held; the controller now slows for a heading error first (a quarter of the speed
  from 9° on), and 6 m stays inside the grip.
* **The instantaneous linear velocity is noisy.** A tractor making steady 3 m/s
  progress reported 0.8, 0.8, 3.5, 1.9, 0.5 m/s on consecutive samples, so
  "it has stopped" needs several consecutive frames (`_ARRIVAL_FRAMES`), not one
  low reading — otherwise a tractor starts "working" while driving through the
  zone.  Judge progress from the *position*, not from the speed.

* **Four equally gripping fixed wheels hardly turn, and an open loop cannot tell.**
  The wheelbase (1.55 m) is longer than the track (1.16 m), and tyre friction has a
  dead band: 6°/s asked on the spot delivered 0.1, 13°/s asked at 3.5 m/s delivered
  0.2. In the vineyard the tractor therefore ran parallel to its line, 0.83 m to one
  side (median), with the front camera 0.02 m from the leaves. Two changes, measured
  on the same seeded drive: the yaw rate is a closed loop on the measured rate, for
  driving and for pivots; and the front tyres grip less (`front_*_friction` in
  `robot_models.yaml`), so the chassis turns about its rear axle. Afterwards: 0.04 m
  (median), nearest leaf 0.65 m, and the drive took 48 s where it had not finished
  after 90 s. Either change alone was worse. The front-tyre value stands in for a
  steered or castering front axle; it is not a tyre measurement.
* **A charger's post is in the way from the north.** The post stands on the +y side
  of the pad and is a collider; a tractor arriving from that side can stop against
  it, 3.5 m from the pad centre, and never count as docked. Approaches from the
  south, east or west are clear.

The regression test for all of this is `--self-test-drive`: 334 m with the
target BEHIND the vehicle, which must pivot, cross the field and stop.  The
short forward hop it used to do passed happily while the controller could not
turn at all.

Richer agricultural simulation (field paths, implements, terrain, more device
types) extends `robots.py`/`scene.py` behind the same contract — the bridge,
Diagnostics and the HARVEST core need no changes. Computer vision, pose
estimation, cameras and manipulation are deliberately out of scope.
