# ROS 2 and FIWARE over DDS

HARVEST publishes its farm on ROS 2 while any of the three simulators runs. Orion-LD, the FIWARE
context broker, listens to the same topics itself: it takes part in DDS, so no program translates
between ROS 2 and FIWARE.

```text
HARVEST and its simulators ─► harvest_fleet_bridge, harvest_telemetry   (ROS 2 nodes, Vulcanexus Jazzy)
                                        │  Fast DDS
              ┌─────────────────────────┼──────────────────────────┐
              ▼                         ▼                          ▼
     Orion-LD (DDS module)     harvest_ros_probe          your own ROS 2 program
              │ NGSI-LD          (says what arrives)
              ▼
     history ─► Analytics
```

ROS 2 is optional. Without it the farm runs, and FIWARE and Analytics take the same readings over
HTTP. Nothing has to be installed on the computer except Docker.

Tests, measurements and limits of the direct path are in
[dds-fiware-experimental-validation.md](dds-fiware-experimental-validation.md).

## Switching it on and off

`./run_harvest_dashboard.sh` starts ROS 2 by itself if the image is already there. If not, the switch
**Enable ROS 2** in the Diagnostics tab builds it once (about 1.5 GB to download). The switch does not
touch the farm: the day goes on, with the same run in Analytics.

| Setting | Effect |
| --- | --- |
| `HARVEST_ROS=auto` (default) | on, if it needs no download |
| `HARVEST_ROS=on` / `off` | always / never when the stack starts |
| `ROS_DOMAIN_ID` (42) | the DDS domain of nodes **and** broker |
| `VULCANEXUS_IMAGE` | another Vulcanexus Jazzy base image |

Diagnostics shows what each part really does. "Delivering" needs evidence: `harvest_ros_probe`, a
subscriber in a process of its own, must have received current messages. A running container or a
listed topic is not enough.

| State | Meaning |
| --- | --- |
| delivering | everything that is due arrives at the subscriber |
| waiting | it works; no simulation is running, so there is no motion |
| disabled | switched off. Not a fault |
| starting | being built or started |
| silent, interrupted | published, but nothing arrives; or not any more |
| unverified | it runs, and nothing confirms delivery |
| failed | could not be started, with the command that shows why |

Below it, "From ROS 2 into FIWARE" shows the way through the broker, link by link: broker, mapping,
message types, samples, history.

## Topics

All of them are published by HARVEST. `<id>` is a tractor (`tractor_1`), `<c>` a charger.

### Farm and fleet (`harvest_fleet_bridge`, once a second)

| Topic | Type | Content | QoS |
| --- | --- | --- | --- |
| `/harvest/fleet/snapshot` | String (JSON `harvest-fleet/1.0`) | the whole fleet, as `GET /api/fleet/snapshot` | state |
| `/harvest/grid/draw_kw`, `/pv_kw` | Float32 | grid import and solar output, kW | state |
| `/harvest/grid/price_eur_per_kwh` | Float32 | price, € per kWh | state |
| `/harvest/grid/tariff` | String | `valle`, `llano` or `punta` | state |
| `/harvest/tractors/<id>/soc_pct` | Float32 | battery, **0 to 100** | state |
| `/harvest/grid/observation`, `/harvest/farm/observation`, `/harvest/tractors/<id>/observation`, `/harvest/chargers/<c>/observation` | String (JSON `harvest-observation/1`) | numbered readings with time and farm day | mapped, 120 |
| `/harvest/farm/run` | String (JSON `harvest-farm-run/1`) | the farm day; on change and every 10 s | mapped, 10 |
| `/harvest/farm/event` | String (JSON `harvest-event/1`) | task events, once each | mapped, 500 |
| `/harvest/fleet/command`, `/harvest/fleet/ack` | String (JSON) | only in the launcher's `full` mode, see [Commands](#commands) | command, state |

### Measurements of each tractor (`harvest_telemetry`)

Under `/harvest/tractors/<id>/`. Published only while a simulation runs, and each state once.

| Topic | Type | Rate | Time stamp | Content |
| --- | --- | --- | --- | --- |
| `odom` | nav_msgs/Odometry | 5 Hz | the engine's step | pose in `<id>/odom`, velocity in `<id>/base_link`; m, m/s, rad/s |
| `battery_state` | sensor_msgs/BatteryState | 1 Hz | the device was read | `percentage` **0 to 1**; charging status; everything not measured is NaN |
| `joint_states` | sensor_msgs/JointState | 5 Hz | the trailer's step | only while a trailer is coupled |
| `path` | nav_msgs/Path | on change | the plan was first seen | the **planned** route in `map`; empty when there is none |
| `diagnostics` | diagnostic_msgs/DiagnosticArray | 1 Hz | now | is each source valid, how many states were missed, what is not supported |
| `sensors` | String (JSON `harvest-sensors/1`) | on change, every 30 s | now | describes the streams above and the cameras, for FIWARE |
| `/tf`, `/tf_static` | tf2_msgs/TFMessage | 5 Hz | as `odom` | see [Frames](#frames-units-and-signs) |

### QoS

| Name | Reliability | Durability | Keeps | For |
| --- | --- | --- | --- | --- |
| state | reliable | transient local | 1 | snapshot, plain numbers, tariff, path: a late subscriber gets the current one |
| measurement | reliable | volatile | 10 | odometry, battery, joints, diagnostics |
| mapped | reliable | transient local | as listed | what Orion-LD stores: an outage shorter than the queue loses nothing |
| command | reliable | volatile | 10 | commands |

## Frames, units and signs

Metres, seconds, radians. `map` has x to the east, y to the north, z up, its origin at the farm's
south-west corner. Headings count counter-clockwise from east.

```text
map ── (static, identical) ──► <id>/odom ──► <id>/base_link      ground point under the wheelbase, x forward, y left
                                         └──► <id>/trailer_link   while a trailer is coupled
```

- Frame names contain the tractor (`tractor_1/base_link`), so all tractors fit into one tree.
- Every frame has one parent and one publisher, `harvest_telemetry`. The trailer hangs under `odom`,
  not under the tractor, because the engine reports its pose independently, at the same step.
- `map` and `odom` coincide: a simulator's odometry does not drift.
- Joints: `trailer_hitch_joint`, `trailer_left_wheel_joint`, `trailer_right_wheel_joint`. The hitch
  joint is the rotation of the trailer against the tractor about +z. In a **left** turn it is negative.
  HARVEST's own `hitch_angle_deg` is the same angle with the other sign.
- Steering and wheel joints of the tractor are not published: no engine reports them yet.
- `odom` has no covariance: it is zero, which here means "not stated".

## Time

- All stamps are real time (UTC): the moment of the engine's step or of the reading, never of the
  arrival in a browser. On the same computer motion was 2 to 100 ms old when it arrived (median 41 ms),
  because the node asks HARVEST for the engine's state ten times a second. Batteries were 1 ms old.
- The farm clock runs 60 times faster and is **never** used as a sensor time. It is in the
  documents as `farm_min` and in `diagnostics` as `farm_time`.
- HARVEST publishes no `/clock`. Leave `use_sim_time` off.
- A new farm day or a restarted engine starts again: positions jump to the start, and an empty `path`
  replaces the old plan.
- If HARVEST does not answer, nothing is published. Old states are not repeated.

## Two ways into the broker

| | DDS | HTTP mirror (`fiware-sync`) |
| --- | --- | --- |
| Path | ROS 2 node → Fast DDS → Orion-LD | HARVEST's API → NGSI-LD upsert |
| Entities | `RosGridTelemetry`, `RosTractorTelemetry`, `RosChargerTelemetry`, `RosFarmTelemetry`, `RosFarmRun`, `RosFarmEvents`, `RosSensorSet` | `FarmEnergySystem`, `ElectricTractor`, `ChargingStation`, `EnergyConsumer`, `TractorMotion`, `FarmTaskBoard`, `FarmRun`, … |
| Shape of a value | `value.data`, as DDS gives it | NGSI-LD, unchanged since earlier releases |
| Period | 1 s | 2 s |
| Needed for | readings on ROS 2 | existing FIWARE clients, real telemetry, the delivery of events, commands (`FarmCommand`) |

**One writer per attribute.** The two never write the same entity. That is required: Orion-LD
publishes all mapped attributes of an entity on ROS 2 again when anything in it is written over HTTP.
The two are linked: `ElectricTractor.rosTelemetry` is a relationship to the DDS entity.

**One source per reading in the history.** While both supply a tractor's battery, the history takes
the one from DDS and leaves the other out. If DDS falls silent, that is reported as a fault and the
mirror does not fill in. It does so only after somebody switches ROS 2 off. Analytics names the way
under "Into Orion-LD by".

## From a topic to an attribute

One list, [`harvest_integrations/dds/manifest.py`](../harvest_integrations/dds/manifest.py), names
every topic, its message type, entity and attribute. From it the one-shot service `dds-mapping`
writes the broker's configuration before the broker starts, for this stack's domain and for every
tractor and charger of every farm profile.

```bash
python3 -m harvest_integrations.dds show                                  # the 19 topics
python3 -m harvest_integrations.dds verify --broker http://localhost:1026  # has the broker loaded them?
python3 -m harvest_integrations.dds health --broker http://localhost:1026  # which link works?
```

| Topic | Entity | Attribute |
| --- | --- | --- |
| `/harvest/grid/draw_kw`, `pv_kw`, `price_eur_per_kwh`, `tariff`, `observation` | `urn:ngsi-ld:RosGridTelemetry:main` | `drawKw`, `pvKw`, `priceEurPerKwh`, `tariff`, `observation` |
| `/harvest/tractors/<id>/soc_pct`, `observation` | `urn:ngsi-ld:RosTractorTelemetry:<id>` | `socPct`, `observation` |
| `/harvest/tractors/<id>/sensors` | `urn:ngsi-ld:RosSensorSet:<id>` | `sensors` |
| `/harvest/chargers/<c>/observation` | `urn:ngsi-ld:RosChargerTelemetry:<c>` | `observation` |
| `/harvest/farm/observation` | `urn:ngsi-ld:RosFarmTelemetry:main` | `observation` |
| `/harvest/farm/run` | `urn:ngsi-ld:RosFarmRun:main` | `run` |
| `/harvest/farm/event` | `urn:ngsi-ld:RosFarmEvents:main` | `event` |

Poses, transforms, paths and images are not mapped. The broker gets a description of them instead:

```json
{"schema": "harvest-sensors/1", "asset": "tractor_1", "domain_id": 42, "rmw": "rmw_fastrtps_cpp",
 "streams": [
  {"name": "odom", "topic": "/harvest/tractors/tractor_1/odom", "type": "nav_msgs/msg/Odometry",
   "frame": "tractor_1/odom", "expected_hz": 5.0, "state": "publishing"},
  {"name": "camera/front", "kind": "rgb_camera", "type": "sensor_msgs/msg/Image",
   "image": {"width_px": 640, "height_px": 480, "hfov_deg": 90.0, "model": "pinhole"},
   "state": "not_published", "reason": "The browser view and the data-set recorder render this camera. …"}]}
```

(Shortened; the real document also has the stamp source, QoS, child frame, mount and calibration.)

## Messages with a number

A plain `Float32` does not say when it was measured or whether the one before it was lost. The history
is therefore built from observations:

```json
{"schema": "harvest-observation/1",
 "stream": "7ca06953aab64846b5eb8a49b8131724", "seq": 412, "sent_at": 1798711308.701,
 "run_id": "90177975-c773-46b4-8bf0-68aad50ca44d", "farm_min": 1233.0,
 "readings": [{"asset": "tractor_1", "observed_at": 1798711308.636, "reachable": true,
               "metrics": {"tractor.soc_pct": 80.0, "tractor.charging": false}}]}
```

- **Identity** is topic, `stream` (this start of this publisher) and `seq` (1, 2, 3, … without holes).
  It never is the time. A repeated number is a repeated delivery and is stored once; a missing number
  is a lost message and is shown as one.
- `observed_at` is when the source was read. A reading is published once and is not repeated to look alive.
- A device that does not answer gives `"reachable": false` and no metrics.
- A message has at most 16,384 bytes. A larger reading is held back, and a notice with its number says
  so ([why](dds-fiware-experimental-validation.md#7-the-two-size-limits-of-this-broker)).
- Metric names and units are those of `GET /api/analytics/catalog`.

A program of yours may publish such documents too. Plain values without documents are also recorded,
as a recording of their own (`ros2-<date>`), because nobody says which farm day they belong to.

## Who can see the topics

| Service | Network | Visible to |
| --- | --- | --- |
| `ros2-telemetry` (every engine) | the project's own Docker network | containers on that network, the broker included |
| `ros2-bridge-isaac` (only with Isaac Sim) | the computer's network, loopback only | programs on this computer |
| the same, with `HARVEST_DDS_SCOPE=lan` | the computer's network | every machine with the same domain |

- **A domain ID is no password.** Whoever is on the same network and in the same domain can read
  and publish. DDS security is not configured.
- RMW is `rmw_fastrtps_cpp`, the transport UDPv4. Shared memory is off because of a fault described in
  `docker-compose.yml`: programs of different users find each other and exchange nothing.
- Loopback is enforced by a Fast DDS profile, in every mode of the launcher, also when the dashboard
  is published on the network. ROS 2's own `ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST` is not enough:
  another computer that names this one in `ROS_STATIC_PEERS` still received everything.
- The broker's port (1026) is open to this computer only as well, unless `ORION_BIND_ADDRESS` says
  otherwise.
- The containers have no privileges, no Docker socket and a read-only copy of the repository.

Isaac Sim's bridge carries the simulator's goals and poses (`/harvest/sim/command`,
`/harvest/sim/telemetry`). It starts with the simulation, cannot be switched off while Isaac runs, and
stays until another engine starts or HARVEST stops, as in earlier releases. It publishes nothing the
broker takes in. The two services do not hear each other, so every topic has one publisher on each
network. On a computer whose Docker networks are bridged to the LAN this may be different; the probe
then reports "more than one publisher".

## Your own program

From this folder, with the message types and the right domain already set:

```bash
./run_harvest_dashboard.sh ros topic list
./run_harvest_dashboard.sh ros topic echo --once /harvest/tractors/tractor_1/odom
./run_harvest_dashboard.sh ros run tf2_ros tf2_echo map tractor_1/base_link
```

A program of your own runs in a Vulcanexus Jazzy container on the project's network
([`examples/ros2_subscriber.py`](../examples/ros2_subscriber.py)):

```bash
docker run --rm --network harvest_default -e ROS_DOMAIN_ID=42 \
    -e FASTDDS_BUILTIN_TRANSPORTS=UDPv4 -v "$PWD/examples:/examples:ro" \
    eprosima/vulcanexus:jazzy-desktop bash -c \
    'source /opt/vulcanexus/jazzy/setup.bash && python3 /examples/ros2_subscriber.py'
```

```text
tractor_1: 40 messages, 4.0 per second; now at x 25.4 m, y 23.1 m, heading 0 deg, 0.0 m/s, battery 56 %; 63 ms old on arrival (median)
tractor_2: 39 messages, 3.9 per second; now at x 139.8 m, y 18.0 m, heading 0 deg, 0.0 m/s, battery 41 %; 63 ms old on arrival (median)
tractor_3: 39 messages, 3.9 per second; now at x 84.1 m, y 16.7 m, heading 264 deg, 0.0 m/s, battery 99 %; 63 ms old on arrival (median)
```

The network is `<project>_default`; the project is the folder's name unless `COMPOSE_PROJECT_NAME`
says otherwise. To **receive**, plain ROS 2 Jazzy is enough. To **publish** something the broker shall
store, use Vulcanexus: only it announces message types in a form this broker reads. Offer reliable,
transient-local delivery (`ros2 topic pub --qos-durability transient_local …`): the broker can ask for
both, and nothing tells you when a publisher that offers less is not heard. Keep a message below 16 kB, as
HARVEST does: a very large one [ends this broker version](dds-fiware-experimental-validation.md#7-the-two-size-limits-of-this-broker).

A program that **subscribes at the broker** (NGSI-LD notifications) must answer first and work afterwards.
While one subscriber does not answer, the broker takes in nothing over DDS, for anybody
([measured](dds-fiware-experimental-validation.md#8-what-can-be-lost)).

## Commands

`ros2-telemetry` never listens to commands: a ROS 2 program cannot control the farm through it. Two
other services do, as in earlier releases, and pass `/harvest/fleet/command` to the same checks as every
other command:

- `ros2-bridge`, which the launcher's `full` mode starts instead of `ros2-telemetry`. Do not run both.
- `ros2-bridge-isaac`, from the start of Isaac Sim until another engine starts or HARVEST stops. Only
  programs on this computer reach it, unless `HARVEST_DDS_SCOPE=lan` opens it to the network.
  Diagnostics says when it is open.

The way from FIWARE to ROS 2 was tested with a command that switches an imaginary lamp, in a test
stack only ([section 9](dds-fiware-experimental-validation.md#9-the-way-back-one-harmless-command)). It
is not mapped in a normal launch. HARVEST's own `FarmCommand` still goes over HTTP.

## What is not published

- **Camera images.** The dashboard's pictures and the data-set recorder render them for themselves. No
  engine gives frames to a ROS 2 node yet, and a picture of the browser view is not sensor data. The
  topics `camera/front/image_raw`, `camera/rear/image_raw` and their `camera_info` are announced as
  unsupported in `diagnostics` and in the broker's sensor description.
- `/clock`, steering and drive joints, odometry covariance.

## When something is wrong

| Diagnostics says | Check |
| --- | --- |
| `no_sample` | Do publisher and broker have the same `ROS_DOMAIN_ID` and network? |
| `no_type_information` | Does the publisher run in Vulcanexus Jazzy? |
| `mapping_differs` | Start HARVEST again; the broker reads the mapping only at its start |
| `stale` | Does the publisher still run? The broker keeps showing the last value |
| `not_recorded` | `./run_harvest_dashboard.sh logs history` |
| all topics `stale` at once, for some seconds | Does another program subscribe at the broker and not answer? The broker waits for it, up to 15 s |
| more than one publisher | Is `ros2-bridge` running beside `ros2-telemetry`, or a program of yours on the same topic? Reported after 25 s, because DDS lists a node that crashed for another 20 s |

**The broker starts again and again** (`docker compose ps` shows Orion-LD with an uptime of seconds): a message
above its limit is stored, and ends it as soon as it finds a publisher on that topic. HARVEST's nodes send
nothing that large; look for a program of your own. Stop it, and "Disable ROS 2" in Diagnostics; then delete the
entity it wrote, and enable ROS 2 again:

```bash
curl -X DELETE http://127.0.0.1:1026/ngsi-ld/v1/entities/urn:ngsi-ld:<entity>
```

The history keeps everything it had stored before.

A node that crashes is started again after two seconds. With all three killed at once, messages arrived
again after 6.4 s, in the same session and the same run.

`./run_harvest_dashboard.sh logs ros2-telemetry` shows the nodes' own log.

## What changed

| Before | Now | Compatible? |
| --- | --- | --- |
| Image `ros:jazzy`, tag `harvest:ros2` | `eprosima/vulcanexus:jazzy-desktop`, tag `harvest:ros2-vulcanexus` | topic names and types are the same; the old image can be deleted |
| ROS 2 only in `full` and with Isaac | with every engine, by default | the `full` mode stays |
| `Float32` topics best effort, volatile | reliable, transient local ([why](dds-fiware-experimental-validation.md#12-more-about-this-broker-version)) | every subscriber that was matched still is; a *reliable* one is now matched too |
| Orion-LD without DDS, everything over HTTP | Orion-LD with its DDS module and a generated mapping | all earlier entities are written as before |
| `docker compose exec ros2-bridge …` | `./run_harvest_dashboard.sh ros …` | the former still works in `full` mode |
| Orion-LD published on all interfaces | this computer only, in every mode: it takes commands for the fleet and checks nobody's rights | `ORION_BIND_ADDRESS=0.0.0.0` restores it |
| Isaac Sim's ROS 2 channel found by every machine in the same domain | this computer only, in every mode, for the same reason | `HARVEST_DDS_SCOPE=lan` restores it |

The architecture is that of HARMONY and WISEPACK; what was taken over and under which licence is in
[`harvest_integrations/dds/NOTICE.md`](../harvest_integrations/dds/NOTICE.md).

## Tests

```bash
.venv/bin/python -m unittest tests.test_ros_telemetry tests.test_ros_health tests.test_ros_control \
    tests.test_dds_mapping tests.test_dds_messages tests.test_dds_history tests.test_dds_health   # no ROS needed
python3 scripts/validate_dds.py --parallel      # real broker, real ROS 2, in stacks of its own
```
