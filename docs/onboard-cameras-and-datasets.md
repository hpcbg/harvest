# Onboard cameras, articulated trailers and driving datasets

Everything on this page is **simulation only**. Nothing here reads from or
commands a real tractor, no driver has been trained or validated with it, and
the camera calibration is an estimate, not a factory calibration.

- [Onboard cameras](#onboard-cameras)
- [The trailer hitch](#the-trailer-hitch)
- [Recording a dataset](#recording-a-dataset)
- [Dataset format](#dataset-format)
- [Reading, validating and splitting](#reading-validating-and-splitting)
- [What is missing before closed-loop training or real-world use](#what-is-missing-before-closed-loop-training-or-real-world-use)

## Onboard cameras

*Follow tractor* is an external chase view. The **Onboard** views look through
fixed camera mounts on the tractor itself.

In Live Farm choose **Camera → Onboard camera (on the tractor)**, or click
**Onboard** beside *Select* and *Follow* in the fleet list. Two compact
selectors then pick the tractor and the mount, so the camera menu does not
grow with the fleet. *Reset view* returns to the whole farm. The choice is
local to your browser; other viewers keep their own cameras, and nothing is
sent to the server.

[![Live Farm looking through a tractor's front camera, with the tractor and mount selectors above the picture](media/live-farm/onboard-selector.jpg)](media/live-farm/onboard-selector.jpg)

*Front RGB of `tractor_1` in a kiwi row. Engine: MuJoCo CPU; picture: Browser 3D.*

| Mount | Looks at | Position (tractor-local m) | Orientation | Image | Use |
|---|---|---|---|---|---|
| `front_rgb` | forward, down the row | 1.24, 0, 1.94 | yaw 0°, 8° down | 640×480, 90° horizontal | training |
| `rear_rgb` | back over the deck to the drawbar and trailer | 0.16, 0, 2.22 | yaw 180°, 32° down | 640×480, 100° horizontal | training |
| `hitch_cam` | close-up of the tow pin and drawbar eye | −1.27, 0.32, 1.24 | yaw 205°, 47° down | 640×480, 100° horizontal | inspection only |

The mounts are defined once, in `harvest_integrations/farm/sensors.py`, and
served to the browser and to Isaac Sim as the manifest
`harvest-sensor-manifest/1`:

- **Frames.** Tractor-local metres: +x forward, +y left, +z up, origin on the
  ground under the middle of the wheelbase (the same frame as
  `farm/vehicle.py`). The camera frame is the OpenCV optical frame: +x right,
  +y down, +z forward. The manifest gives `translation_m`,
  `rotation_body_from_camera` (3×3), the same rotation as a quaternion,
  `width_px`, `height_px`, `hfov_deg`, the pinhole `intrinsics`
  (fx, fy, cx, cy; no distortion), `near_m`, `far_m` and `calibration_version`.
- **Estimates.** The positions were chosen on HARVEST's own procedural
  ZETRABOT mesh (front hoop, top bar, rear frame) so that the housings sit on
  visible structure and nothing clips through the body. They are not measured
  on a vehicle. `calibration_version` is `sim-estimate-…`; a profile can
  override any mount under `integrations.sensors.mounts` in `config.yaml`,
  which appends `+profile-overrides` to the version.
- **Pose.** A camera's world pose is computed from the tractor's reported
  chassis pose at that state's timestamp (`sensors.camera_pose`), never from a
  goal or from a smoothed observer camera.
- **What a sensor picture contains.** The scene: tractor parts in view,
  leaves, posts, other vehicles. It never contains observer aids: floating
  labels, selection rings, task discs, planned routes and trails are hidden,
  and the canopy cut-away used by the chase view is off.

### Who draws the picture

| | Browser 3D rendering | Native Isaac capture |
|---|---|---|
| Engines | Lightweight CPU, MuJoCo CPU, Isaac Sim | Isaac Sim only |
| Renderer | your browser (WebGL), from the engine's reported state | Isaac Sim's RTX renderer, a camera prim parented to the chassis rigid body |
| Who sees it | only you | everyone who opens it (one shared capture) |
| Cost | none for the simulator | one extra render product while it is on |
| Started by | choosing the view | an operator clicking **Native Isaac capture** |

The line above the picture always says which one you are looking at. It is never
drawn on the picture. On the
**Farm map** an onboard selection is drawn as the camera's field of view on
the map, with a note that a camera picture needs Browser 3D. A map is never
presented as a camera image.

Native capture in Isaac Sim:

- every tractor gets a `UsdGeom.Camera` per mount under its chassis body
  (`simulators/isaac/onboard.py`). The focal length and apertures are derived
  from the manifest and read back from USD when the stage is built;
- **nothing is rendered until a mount is requested.** A request allocates one
  render product for that camera; changing the mount or tractor, stopping,
  resetting the day (a stage rebuild) and a request for another session
  release it. A capture nobody fetches for 90 s is released too;
- the spectator camera, its MJPEG preview and the optional WebRTC stream are
  separate and are not moved or re-used;
- **task markers are hidden while a mount is rendered.** The coloured discs, poles
  and beams are drawn for people and do not belong in a sensor picture. USD has one
  visibility for the whole stage, so the shared spectator view goes without them
  too until the capture is released. A dataset recording has no markers at all;
- Isaac's proxy vehicle is the modelled vehicle scaled by 0.9 (wheel radius
  0.36 m against 0.40 m). Mount translations are scaled with it; orientation
  and intrinsics are not;
- free-look and zoom are not offered on a mount. The fixed mounts are what a
  dataset records, and the observer cameras cannot change them.

If the tractor you are looking through stops being reported, the view closes
and says so; it never switches to another tractor.

### Why the leaves used to fill the picture

A kiwi pergola carries its leaves at 1.4–2.2 m, the height of the cameras, and a
lane between two rows is 5 m wide with leaves reaching up to 1.45 m into it from
each side. Whether a camera sees the lane depends on where the tractor drives:

| Camera off the lane middle | 0 m | 0.25 m | 0.5 m | 0.75 m | 1.0 m | 1.25 m |
|---|---|---|---|---|---|---|
| Front camera: nearest leaf, full detail | 0.64 m | 0.56 m | 0.32 m | 0.15 m | 0.02 m | 0.00 m |
| Rear camera: nearest leaf, full detail | 0.66 m | 0.56 m | 0.33 m | 0.16 m | 0.06 m | 0.01 m |

*The smaller of the default farm and `pilot6_grid`; medium and far detail leave more.*

The mounts, the projection and the low-detail meshes were checked and are not the
cause (the low-detail vines are slightly *narrower*, and the three renderers agree
in the same pose, see below). The tractors were driving up to 0.9 m or more off the
lane middle, for three reasons that have been corrected:

1. the route planner's grid did not have a cell on the lane middle, and it allowed
   a path as close to the canopy as to a building (`farm/routes.py`);
2. MuJoCo's yaw control was slow, so the tractor weaved about its line
   (`simulators/mujoco_backend.py`);
3. Isaac Sim's tractor ran parallel to its line, because its tyres absorbed the
   steering correction
   ([details](../harvest_integrations/simulators/isaac/README.md)).

Measured against the leaf triangles in world coordinates, driving in a lane, profile
`pilot6_grid`:

| | Off the lane middle, median, before → after | Nearest leaf to the front camera, before → after | …to the rear camera, after |
|---|---|---|---|
| Lightweight CPU | 0.6 → 0.00 m | 0.01 → 0.45 m | 0.36 m |
| MuJoCo CPU | 0.65 → 0.02 m | 0.00 → 0.02 m, only in U-turns inside a lane | 0.25 m |
| Isaac Sim | 0.83 → 0.04 m | 0.02 → 0.65 m | 0.78 m |

*Lightweight and MuJoCo "before" figures are from the larger default farm; the
Isaac figures are from one seeded drive (row, headland turn, next row).*

The camera positions and `calibration_version` are therefore **unchanged**. Nothing is
hidden, thinned or clipped to improve a picture. **Leaves still cover the view when
they really are in front of the camera**, above all when a tractor turns round inside
a lane: the front camera then swings 1.24 m ahead of the vehicle's centre towards the
canopy, and its nearest leaf is then at 0–0.04 m on MuJoCo and Isaac Sim. The front
camera was closer than 0.3 m to a leaf in 7–8 % of the in-lane samples on MuJoCo with
Pilot 6, 2–3 % on the default farm, 5 % of a full Isaac Sim recording, and 20 % of the
moving in-lane samples of a short live Isaac Sim day, where three tractors each turned
round in a lane. `tests/test_canopy_clearance.py` checks the clearance for every mount
and level of detail, and that the routes and tractors keep to the lane middle.

[![Six pictures: front camera and rear camera, each drawn by Isaac Sim, the browser and the offline renderer in the same pose](media/live-farm/onboard-same-pose.jpg)](media/live-farm/onboard-same-pose.jpg)

*The same reported pose in the three renderers. Left: native Isaac Sim (RTX); middle:
Browser 3D; right: the offline dataset renderer. Top: front RGB, `tractor_1`, 0.04 m off
the lane middle, nearest leaf 0.89 m. Bottom: rear RGB, `tractor_3` towing, 0.01 m off,
nearest leaf 1.13 m. The mower of `tractor_1` is absent in Isaac Sim, which models the
trailer but no mounted tools.*

## The trailer hitch

The bin trailer is a towed implement. It pivots on the tractor's tow pin; it
is not bolted to the tractor. Mounted tools (the mower on the rear linkage)
and deck loads (the platform) stay rigid.

Geometry (`TRAILER` in `harvest_integrations/farm/vehicle.py`, read from the
procedural mesh; mass and the fold limit are assumptions):

| | |
|---|---|
| Tow pin on the tractor | 1.42 m behind the reference point, 0.44 m up |
| Drawbar eye to axle | 1.70 m |
| Drawbar (eye to deck) | 0.75 m |
| Track / overall width | 1.44 m / 1.60 m |
| Wheel radius | 0.27 m |
| Fold limit (hitch angle) | ±55° |
| Minimum turn radius when towing | 4.0 m (steady hitch angle 43°) |

Every engine reports the trailer with the tractor's state (contract
`harvest-sim/1.2`, additive):

```json
"implement": "trailer",
"trailer": {"schema": "harvest-trailer/1", "attachment": "attached",
            "source": "physics", "hitch": [x, y], "axle": [x, y],
            "yaw_deg": -18.2, "hitch_angle_deg": 12.4,
            "wheel_spin_rad": [l, r], "at_limit": false, "reason": null, "ts": 1798650000.1}
```

`hitch_angle_deg` is the tractor's heading minus the trailer's yaw: positive
in a left turn driving forwards. All viewers draw the trailer from this block
(about the drawbar eye, at the reported yaw), so Browser 3D, the map, the
rear camera and a reloaded page agree; there is no browser-side easing.

| Engine | How the trailer moves | `source` |
|---|---|---|
| Lightweight CPU | constrained single-axle model: the axle follows the moving, offset hitch under the no-side-slip rolling constraint, integrated in bounded substeps (`farm/trailer.py`) | `constrained_model` |
| MuJoCo CPU | a trailer body on a passive yaw hinge (±55°, damped) with a small pitch hinge, two free-rolling wheels, contact excluded against its own tractor; the pose is read from physics | `physics` |
| Isaac Sim | trailer and wheel rigid bodies on a PhysX revolute joint between the chassis and the drawbar eye (±55°), excluded from the tractor's articulation; the pose is read from PhysX | `physics` |

Driving with a trailer:

- a tractor turns to face its route **before** it couples (alone it may turn
  on the spot); coupled, it never does. It follows a path with bounded
  curvature whose swept outline (tractor and trailer) has been checked
  against vine posts, depot bays and buildings;
- if no such path exists the tractor stops and reports why
  (`trailer_turn_too_tight`, `trailer_no_clearance`, `trailer_fold_limit`,
  `trailer_no_room_to_couple`, `trailer_jackknife`, `trailer_off_path`; in Isaac Sim
  also `no_progress`). A tractor that stops short
  of any goal reports `goal_out_of_reach`. A blocked tractor is not at its
  task and the task is not completed;
- no engine reverses. The constrained model integrates reverse motion
  correctly and is tested for it, but no controller commands it.

Known approximations: flat ground; the trailer's mass and inertia are assumed;
in Isaac Sim the uncoupled trailers wait, invisible, on spare ground west of
the farm and are moved behind the tractor when it couples; the browser does
not spin the trailer wheels for Isaac (PhysX rolls them, but the spin angle is
not reported).

## Recording a dataset

Recording is opt-in and local. There is no web endpoint for it, the dashboard
never starts it, and viewing costs the same whether or not you ever record.

```bash
# one-time, into the environment you record with
pip install -r requirements-dataset.txt          # numpy, Pillow, PyYAML
# (for the MuJoCo engine: scripts/setup_mujoco.sh --dataset, then use
#  .venv-mujoco/bin/python below)

# CPU: Lightweight engine + software renderer, no GPU and no OpenGL
python -m harvest_integrations.dataset record --engine lightweight --seed 7

# CPU physics: MuJoCo engine + the same software renderer
.venv-mujoco/bin/python -m harvest_integrations.dataset record --engine mujoco --seed 7

# native: Isaac Sim physics + RTX cameras (no ROS, no dashboard)
./scripts/run_isaac_sim.sh --record-dataset datasets/isaac-seed7 --dataset-seed 7
```

Options of the CPU recorder: `--tractor`, `--cameras front_rgb,rear_rgb`,
`--profile`, `--sample-hz` (must divide `--sim-hz`, default 5 of 30),
`--scale` (image size), `--max-seconds`, `--max-frames`, `--max-mb`, `--out`
(a new or empty directory; default `datasets/<episode id>`), `--no-images`.
The same is available as `recorder.record_episode(...)` in Python.

**The scenario** (`orchard_tow`, seeded): follow a vine row to its far end,
turn at the headland into the next lane, drive a manoeuvre with the bin
trailer coupled, approach a charging bay. The seed picks the parcel, the
lanes and the charger; the same seed, profile and engine give the same goals.
There is no reversing in it because no engine reverses.

**Three things are recorded separately** in `episode.json` and must not be
confused:

| Field | CPU recording | Isaac recording |
|---|---|---|
| `simulation_backend` | `lightweight` (kinematic) or `mujoco` (rigid-body physics) | `isaac` (PhysX) |
| `image_renderer` | `harvest-software-rasterizer/1` | `isaac-sim-rtx` |
| `control_source` | scripted goals + the engine's route follower | scripted goals + Isaac's drive controller |

The CPU renderer (`dataset/software_renderer.py`) draws the packaged farm
assets through the same mounts with numpy: flat colours, one light, no
shadows, no lens model. It needs no GPU, no OpenGL and no display, and
ordinary MuJoCo physics never needs OpenGL either. If numpy or Pillow is
missing the recorder says so and records states without frames; the
simulation itself is unaffected.

**Bounds.** An episode ends at the first of: scenario completed, a phase
timeout, a blocked tractor, `--max-seconds`, `--max-frames`, `--max-mb`. The
reason is stored. Frames pass through a bounded queue to one writer thread
that applies back-pressure; a recording never writes into a directory that
already has content; `datasets/` is git-ignored.

## Dataset format

```
<episode>/
  episode.json        who made it, how, with what limits, and how it ended
  calibration.json    the sensor manifest for the recorded mounts
  frames.jsonl        one line per image
  annotations.jsonl   one line per sample: derived labels and privileged data
  frames/<mount>/<seq>.png   raw RGB, the scene only
```

One line of `frames.jsonl` (schema `harvest-drive-dataset/1`):

| Field | Meaning |
|---|---|
| `session_id`, `episode_id`, `seq` | identity; `seq` is 0…n−1 in file order |
| `tick`, `sim_time_s` | the state tick and simulated seconds since the episode began |
| `sync_group`, `sync_offset_s` | images with the same group belong together; offset between them |
| `tractor_id`, `mount_id`, `calibration_version` | which camera |
| `phase`, `task_id` | scenario phase and the task id of the goal |
| `image` | `path`, `width_px`, `height_px`, `bytes`, `sha256` |
| `measured` | `pose_m`, `heading_deg`, `speed_mps`, `yaw_rate_dps`, `moving`, `hitch_angle_deg`, `trailer_yaw_deg`, `trailer_attachment`, `trailer_source`, `blocked`, `blocked_reason`, `battery_soc_pct`, `pitch_roll_deg` |
| `commanded` | `goal_xy_m`, `activity`, `implement`, `forward_speed_mps`, `yaw_rate_rps`, `wheel_speed_left_rps`, `wheel_speed_right_rps`, `steering_angle_deg` |
| `missing` | every `measured.*` / `commanded.*` key that is null in this record |

Units are in the key names and repeated in `episode.json → units`.
Intrinsics and the camera-to-body transform are in `calibration.json`
(per mount), the seed, profile, backend and renderer in `episode.json`.

Rules the recorder follows:

- **Commanded, measured and derived are separate.** `measured` is engine
  state. `commanded` is what was asked of the vehicle. Derived labels
  (`curvature_1pm`, `distance_to_goal_m`) and the privileged planned route
  are only in `annotations.jsonl`, never in the images and never a model
  input.
- **Missing means null, never zero.** The Lightweight engine moves poses and
  commands no actuator, so its `forward_speed_mps`, `yaw_rate_rps` and wheel
  speeds are null and listed in `missing`. The vehicle is skid-steered, so
  `steering_angle_deg` is always null: there is no steering angle to label,
  and none is inferred from a waypoint or a browser poll. `battery_soc_pct`
  is null in every recording (see [gaps](#what-is-missing-before-closed-loop-training-or-real-world-use)).
- **Timing.** `measured` is the state at the end of the record's tick.
  `commanded` is what was applied during the interval that ended at that
  state. The action that follows an observation is therefore in the next
  sample, which is how `reader.aligned_pairs` pairs them.
- **Camera sync.** All mounts of a sample come from the same tick
  (`sync_offset_s` 0). A sample that lacks a mount is counted and never
  written as a pair. In Isaac recordings the offset between a state and its
  image is **not measured** (`state_image_offset_s` is null): a frame is the
  newest completed render when the state is read and may be one or two app
  updates older.

## Reading, validating and splitting

```bash
python -m harvest_integrations.dataset validate datasets/<episode>          # add --hash to verify every image
python -m harvest_integrations.dataset sheet datasets/<episode> --out sheet.jpg
python -m harvest_integrations.dataset split datasets/* --validation 0.25
```

`reader.py` is the example consumer:

- `load(path)` reads an episode;
- `validate(episode)` checks the calibration (intrinsics against the field of
  view, a proper rotation, a unit quaternion, ordered clipping planes),
  sequence numbers, strictly increasing timestamps per mount, complete and
  in-tolerance camera pairs, image files and sizes, and reports gaps, dropped
  frames, the termination reason, which labels are present and any label that
  is constant for the whole episode;
- `aligned_pairs(episode)` returns observation → following action → resulting
  state, and does not pair across a gap;
- `contact_sheet(episode, out)` lays out synchronized front/rear pairs with
  their labels in a margin beside the pictures, never on them;
- `split(paths, validation_fraction)` splits by **episode**. Episodes with the same
  scenario, profile and seed drive the same route on any engine, so they stay
  together. The side is decided by a hash of that identity, so adding episodes
  never moves an existing one, and a handful of episodes may all land on one side.

[![Contact sheet of an Isaac Sim episode: six moments, each with a front and a rear picture and the state and commands written beside them](media/live-farm/dataset-sheet-isaac.jpg)](media/live-farm/dataset-sheet-isaac.jpg)

*Contact sheet of one episode: Isaac Sim 6.0.1, native RTX cameras, seed 7. The labels
are beside the pictures, never on them.*

## Measured

One development machine (24 CPU threads, RTX 4090), one run each, 2026-12-31;
the three recordings ran at the same time.
Seed 7, profile `pilot6_grid`, all four phases reached.

| | Lightweight CPU | MuJoCo CPU | Isaac Sim 6.0.1 |
|---|---|---|---|
| Renderer | software, no GPU | software, no GPU | RTX |
| Images | 320×240, 2 Hz | 320×240, 2 Hz | 640×480, 1 Hz |
| Simulated / wall time | 133 s / 143 s | 256 s / 251 s | 212 s / 242 s with start-up |
| Same drive without images, wall time | 0.4 s | 4.1 s | not measured |
| Frames, dropped, gaps | 530, 0, 0 | 1022, 0, 0 | 420, 0, 0 |
| Front/rear offset | 0 (same tick) | 0 (same tick) | 0 (same tick) |
| Size | 8.0 MB | 15 MB | 91 MB |
| Largest hitch separation, earlier runs (2026-12-30, before the steering change) | 7 mm | 17 mm | 0.4 mm |

Recording renders inside the recording process, so it costs nothing when it is not
running, and the CPU drives are identical with and without images. In a live Isaac
session one native onboard capture ran at 4.9 frames/s; the simulation stayed at real
time (0.99–1.02) and the spectator camera at 4.9 frames/s with it on or off, for about
150 MB more GPU memory.

## What is missing before closed-loop training or real-world use

- **Commanded is not achieved.** Skid steering scrubs, so the commanded yaw rate can be
  far from the measured one. Isaac commands (always) and MuJoCo commands (while towing)
  also include a correction from the measured yaw rate. Use `measured` for what the vehicle did.
- **No trained or validated driver.** This is a recorder and a reader.
- **No closed loop.** A learned policy cannot yet be placed in the loop; the
  engines accept goals, not wheel commands, from outside.
- **Unvalidated vehicle and camera models.** Dimensions, mass, tyre contact
  and all camera extrinsics and intrinsics are estimates; there is no lens
  distortion, rolling shutter, exposure, noise or motion blur.
- **Visual domain gap.** The CPU renderer is flat-shaded; Isaac's RTX frames
  are of low-polygon procedural assets. Neither resembles field imagery.
- **Skid-steer proxy.** There is no steering angle, and the Lightweight
  engine has no control inputs at all. Only MuJoCo and Isaac recordings carry
  commanded wheel speeds.
- **No battery in the recordings.** The offline engines have no battery
  model. In the live stack the tractors' state of charge is an estimate that
  HARVEST's device simulation makes from the distance driven, the work and the
  charge ([how](live-farm-simulation.md#tractor-batteries)). It is not
  measured and says nothing about the effort of the vehicle, so it must not
  be used as a driving label.
- **Flat ground, static scene, no people or animals, daylight only, one
  scripted scenario family, no reversing.**
- **Isaac image latency is unmeasured** (see Camera sync above).
- **Small.** Episodes are minutes long; nothing here is a benchmark.
