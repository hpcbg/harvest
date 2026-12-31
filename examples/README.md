# HARVEST integration examples

Small, standard-library-only scripts showing how external systems talk to the
HARVEST integration stack.  Start the stack first:

```bash
./run_harvest_dashboard.sh            # dashboard + device sim + FIWARE
```

| Script | Shows |
|---|---|
| `fleet_api_demo.py` | Reading live fleet snapshots and sending commands over the HTTP fleet API (`/api/fleet/*`) |
| `fiware_demo.py` | Reading the NGSI-LD mirror entities from Orion-LD and actuating the farm by PATCHing the `FarmCommand` entity |
| `device_io_demo.py` | Talking Modbus/OPC-UA directly through the `DeviceIO` protocol abstraction (requires `pip install -r requirements-integrations.txt`; run the farm simulator or expose its ports) |
| `isaac_sim_demo.py` | The Isaac Sim demonstrator: command a charge over the fleet API, watch the simulator drive the tractor to its charger and dock (start `isaac-demo` mode first, or `isaac` + `scripts/run_isaac_sim.sh`) |
| `telemetry_replay_demo.py` | Watching the real ZETRABOT mission replay: `GET /api/telemetry` (canonical state + replay progress), the replayed tractor in the fleet snapshot, and the `TractorTelemetry` NGSI-LD entity when a broker is up (start with `./run_harvest_dashboard.sh replay --file telemetry/telemetria_mision_63.csv --speed 20 [--stack fiware]`) |
| `ros2_subscriber.py` | A read-only ROS 2 node (`rclpy`): one tractor's position, speed, battery and planned route, with the age of every message. It runs inside the ROS image; the command is in [the ROS 2 reference](../docs/ros2-integration.md) |

`isaac_fast_demo.yaml` is not a script but a configuration **profile**: a compact
farm with six short jobs that shows the whole HARVEST → ROS 2 → Isaac Sim loop in
about a minute. Select it with `HARVEST_CONFIG_PROFILE=examples/isaac_fast_demo.yaml`
(its header has the commands); `config.yaml` is not modified.

Each script takes `--help`.  ROS 2 equivalents of `fleet_api_demo.py` are the
`/harvest/*` topics; with ROS 2 enabled (Diagnostics tab, or the `full` mode):

```bash
./run_harvest_dashboard.sh ros topic list
./run_harvest_dashboard.sh ros topic echo --once --full-length /harvest/fleet/snapshot
```
