# Repository structure

## Repository Structure

```
harvest/
├── main.py                   # Core simulation engine — scheduler, PV model, KPI computation
├── task_generator.py         # Realistic farm task generation (priority waves, PTO, deadlines)
├── config.yaml               # All simulation parameters — fleet, PV, consumers, scenarios
├── server.py                 # Local HTTP server bridging dashboard <-> simulation
├── dashboard.html            # Self-contained web UI (zero external dependencies)
├── requirements.txt          # Python dependencies
├── config.local.yaml         # Local overrides — gitignored, never committed (optional)
├── generate_prediction_overview.py  # Regenerates images/prediction_overview.png
├── predictor/                # Prediction module (TPI3)
│   ├── __init__.py           #   build_predictors() factory + public API
│   ├── base.py               #   Abstract base classes (BasePVPredictor, BaseLoadPredictor)
│   ├── static.py             #   Static profile wrapper — backward-compatible default
│   ├── synthetic.py          #   Synthetic training data generator
│   ├── nn_predictor.py       #   Neural network train + inference (Keras/TensorFlow)
│   └── weather.py            #   Open-Meteo live weather + offline seasonal stub
├── marl/                     # Multi-agent RL engine (T3.4)
│   ├── __init__.py           #   build_marl_engine() factory
│   ├── base.py               #   BaseAgent + observation dataclasses
│   ├── agents.py             #   TractorAgent, ChargingStationAgent, LoadAgent
│   └── environment.py        #   MARLEnvironment — replaces Scheduler.allocate_charging()
├── harvest_control/          # Fleet control interface (TPI2 / T3.2 bridge)
│   ├── __init__.py           #   Public re-exports
│   ├── interface.py          #   FleetInterface contract + state/command dataclasses
│   ├── sim_backend.py        #   SimulationFleetInterface + Adapters hook for pilot6
│   ├── demo_autonomous_control.py  # Runnable TPI2 demo — writes execution_log.csv
│   └── ros2_bridge.py        #   Skeleton ROS 2 node (Stage 3, guarded imports)
├── farmview/                 # Visualisation package
│   ├── __init__.py
│   ├── _colors.py
│   ├── _renderer.py          #   render_farm() — top-down farm map
│   ├── _marl.py              #   render_marl_log() — MARL agent dashboard
│   └── __main__.py           #   python -m farmview CLI
├── roi/                      # ROI & Investment analysis (long-term economics)
│   ├── __init__.py           #   run_roi_analysis() public API
│   ├── models.py             #   Typed assumptions / totals / cash-flow / result structures
│   ├── calculator.py         #   NPV, IRR, simple & discounted payback, ROI, escalation
│   ├── period_runner.py      #   Aggregates the simulator over exact/representative periods
│   ├── investments.py        #   Electric-vs-diesel, farm PV, roof PV, chargers, portfolio
│   ├── reliability.py        #   Outage expected-value model + avoided outage cost
│   ├── engine.py             #   Orchestrator: variants → investments → sensitivity
│   ├── validation.py         #   Central input validation + advisory warnings
│   ├── export.py             #   roi_summary.csv / roi_cashflows.csv / *.json writers
│   └── __main__.py           #   python -m roi CLI
├── harvest_integrations/     # External-integration layer (optional; see below)
│   ├── codec.py              #   Canonical fleet JSON schema (HTTP / FIWARE / ROS share it)
│   ├── runtime.py            #   Live fleet runtime behind /api/fleet/* (sim | devices)
│   ├── runs.py               #   Which farm day the data belong to; its events, kept until delivered
│   ├── motion.py             #   Per-tractor motion summaries (odometer, activity, blocked)
│   ├── activity.py           #   Metres, PTO energy and standby per tractor, for the simulated batteries
│   ├── ros_health.py         #   Does ROS 2 deliver?  The verdict behind Diagnostics
│   ├── commands.py           #   One command, one effect: the ledger at the actuation boundary
│   ├── charging.py           #   Return to charge: reserve, charger choice, queue, resuming, override
│   ├── intent.py             #   What a tractor is meant to be doing, and why it stands still
│   ├── energy_calibration.py #   A calibration of the consumption model, kept apart from the model
│   ├── sensor_streams.py     #   What an engine says about its camera topics (harvest-ros-cameras/1)
│   ├── analytics/            #   History and Analytics (docs/analytics.md)
│   │   ├── collector.py      #     The history service: Orion-LD's notifications -> database
│   │   ├── ingest.py         #     Checks and sorts what arrives; dds_intake.py, origins.py: DDS
│   │   ├── store.py          #     SQLite schema, migrations, retention
│   │   ├── summary.py, kpis.py #   Figures of a farm day and their arithmetic
│   │   ├── rules.py          #     Alert rules, where each is shown, and the engine that runs them
│   │   ├── baselines.py      #     What is usual on this farm: earlier comparable days (experimental)
│   │   ├── energy.py         #     What a day's distance, work and charge must have cost a battery
│   │   └── queries.py, http.py, catalog.py, settings.py  # Read API, metrics, configuration
│   ├── dds/                  #   ROS 2 topics -> Orion-LD over DDS (docs/ros2-integration.md)
│   │   ├── manifest.py       #     The one list of topics and attributes; mapping.py generates the
│   │   │                     #     broker's configuration from it
│   │   ├── observations.py   #     Numbered messages with run and time; values.py, farm.py, describe.py
│   │   ├── health.py         #     Broker, mapping, types, samples, history: link by link
│   │   ├── sandbox.py        #     The harmless command of the test stack
│   │   └── NOTICE.md         #     What was adapted from HARMONY and WISEPACK
│   ├── devices/              #   Protocol abstraction: DeviceIO seam + registry
│   │   ├── base.py           #     PointSpec / DeviceEndpoint / register_protocol()
│   │   ├── modbus_io.py      #     Modbus TCP backend (pymodbus)
│   │   ├── opcua_io.py       #     OPC-UA backend (asyncua.sync)
│   │   ├── fake_io.py        #     In-memory backend for tests
│   │   └── fleet_backend.py  #     DeviceFleetInterface (FleetInterface over field devices)
│   ├── farm/                 #   Shared farm model: conventions, layout, profiles, vehicle,
│   │   │                     #     sensor mounts, trailer model, routes, inventory, assets, CLI
│   │   ├── sensor_frames.py  #     The cameras as ROS 2 knows them: frames, transforms, CameraInfo
│   │   ├── profiles/         #     pilot6_grid / pilot6_offgrid_solar / pilot6_agrivoltaics /
│   │   │                     #     default_cross_tracks (optional study of the launch farm)
│   │   └── assets/           #     Prebuilt bundle: farm_assets.glb, .usda, manifest.json
│   ├── dataset/              #   Simulation-only driving datasets: recorder, software renderer,
│   │                         #     reader / validator / split / contact sheet, CLI
│   ├── control/              #   Host simulator controller: manager, engines registry,
│   │                         #     private socket daemon, operator access, service; ros.py
│   │                         #     switches the ROS 2 node
│   ├── simstate.py           #   One authority: accepts engine reports for the live session only
│   ├── simulators/           #   Farm-device simulator speaking real Modbus + OPC-UA, and
│   │   │                     #   the simulation engines behind one adapter interface
│   │   ├── farm_state.py     #     The simulated devices; battery.py: the one energy balance per tractor
│   │   ├── adapter.py        #     Engine adapter interface (harvest-sim contract)
│   │   ├── lightweight.py    #     Lightweight CPU engine (kinematic)
│   │   ├── mujoco_backend.py #     MuJoCo CPU engine (direct MJCF exporter + drive control)
│   │   ├── runner.py         #     Runs a CPU engine against the dashboard, no browser needed
│   │   └── isaac/            #     Optional Isaac Sim layer: contract, motion core,
│   │                         #     onboard cameras, trailer joint, towing decisions,
│   │                         #     GPU-free stub, robot-model registry, world, farm_scene
│   │                         #     (orchard layer + route guide), WebRTC, standalone app;
│   │                         #     ros_cameras.py: the cameras on ROS 2, on demand
│   ├── fiware/               #   NGSI-LD client, entity mapping, sync daemon
│   ├── telemetry/            #   Real ZETRABOT telemetry (inbound only, see below)
│   │   ├── model.py          #     TelemetryMessage, ZetrabotTelemetry, TelemetrySource seam
│   │   ├── zetrack.py        #     Zetrack V2 CSV schema + signal dictionary + CsvTelemetrySource
│   │   ├── normalizer.py     #     raw messages -> canonical state (unknowns preserved)
│   │   ├── replay.py         #     original-timeline replay (speed, gap compression)
│   │   ├── service.py        #     wiring into FleetRuntime / Diagnostics / FIWARE
│   │   ├── analysis.py       #     mission analysis: regimes, energy, gaps, data quality
│   │   ├── calibration.py    #     fit of the consumption model to a mission, and how far it goes
│   │   └── kpi.py            #     KPIs + provenance, real vs model, findings, JSON/CSV export
│   └── aws/                  #   AWS telemetry-source scaffold + README (no SDK by default)
├── telemetry/                # Supplied ZETRABOT mission export + Zetrack report (git-ignored)
├── ros2_ws/                  # ROS 2 workspace (built & run inside Docker)
│   └── src/harvest_ros/      #   fleet_bridge, telemetry, probe, isaac_bridge; topics/qos contract;
│                             #   rviz/: the farm map and the Isaac cameras, as RViz2 layouts
├── docker/                   # Dockerfile (app), Dockerfile.ros2 (Vulcanexus), fastdds/ (who may listen)
├── docker-compose.yml        # Full stack; profiles: devices / fiware / ros2-telemetry / ros2 / isaac[-demo]
├── run_harvest_dashboard.sh  # One-command startup (lite|core|devices|fiware|full|isaac…)
├── validate_harvest_stack.sh # End-to-end validation of the running stack
├── web/                      # The browser's own code: farmview.js (Live Farm), analytics.js,
│                             #   diagnostics.js (a stored run in Diagnostics), stored.js (shared); vendor/
├── examples/                 # HTTP / NGSI-LD / DeviceIO / Isaac / ROS 2 client examples
├── scripts/                  #   validate_stack.py, run_isaac_sim.sh (host Isaac launcher),
│                             #   validate_dds.py, measure_dds_latency.py (own test stack),
│                             #   reproduce_tractor3_stall.py, measure_standstills.py,
│                             #   measure_charging.py, evaluate_cross_track.py (evidence),
│                             #   ros_tools.py (RViz2, rosbag2 and ros2 beside a running stack;
│                             #   ros/replay_bag.py plays a recording where nothing can hear it)
├── requirements-integrations.txt  # Optional deps: pymodbus (pinned), asyncua
├── docs/                     # Detailed documentation (integrations, telemetry, ROI, …);
│                             #   evidence/: measurements the documents quote, media/: pictures
└── tests/                    # Unit + integration tests (stdlib unittest)
    ├── test_calculator.py    #   NPV / IRR / payback / ROI primitives
    ├── test_investments.py   #   Diesel litres, PV paired-sim, degradation, double-count
    ├── test_reliability.py   #   Islanding rule, expected-value outage cost
    ├── test_period_runner.py #   Period resolution, seasonality, determinism
    ├── test_integration.py   #   Existing sim preserved + ROI engine end-to-end
    ├── test_device_io.py     #   DeviceIO seam, point maps, protocol registry
    ├── test_fleet_backend.py #   DeviceFleetInterface mapping + command acks
    ├── test_fleet_codec.py   #   Fleet JSON schema round-trips
    ├── test_fleet_api.py     #   /api/fleet/* endpoints over live HTTP
    ├── test_fiware_entities.py #  NGSI-LD mapping + sync engine (stub broker)
    ├── test_ros_contract.py  #   ROS topic contract (no ROS required)
    ├── test_ros_telemetry.py, test_ros_health.py, test_ros_control.py  # topics, verdict, switch
    ├── test_isaac_ros_cameras.py #  Camera topics: frames, CameraInfo, one stamp, on demand, no
    │                         #   picture in the broker (no Isaac, no ROS required)
    ├── test_command_idempotency.py, test_sandbox_delivery.py  # One command, one effect
    ├── test_dds_*.py         #   Mapping, messages, health, farm, history of DDS readings
    ├── test_run_history.py   #   Farm days: identity, events, closing a stalled day
    ├── test_history_*.py     #   Collector and database, against a stand-in broker
    ├── test_analytics_*.py   #   KPIs, rules, API, and the tab in a real browser
    ├── test_monitoring.py    #   Waiting or stalled, missing is not zero, PV, power balance,
    │                         #   kinds of telemetry trouble, what is unusual (statistical)
    ├── test_charging_*.py    #   Return to charge: policy, service, whole days, API, browser
    ├── test_cross_track.py   #   Optional tracks across the rows of the large farm
    ├── test_energy_calibration.py, test_telemetry_calibration.py  # Calibration and its limits
    ├── test_live_energy.py, test_live_energy_days.py  # Battery balance: single flows, whole days
    ├── test_diagnostics_browser.py #  Stored events in Diagnostics, in a real browser
    ├── test_case_tractor3_stall.py #  The case study, played again and compared with its evidence
    ├── test_integration_browser.py #  Diagnostics' ROS 2 and DDS panels in a real browser
    ├── support/              #   Virtual farm, stand-in Orion-LD, invented farm days
    ├── test_isaac_contract.py #  Sim wire contract + shared motion core (no Isaac required)
    ├── test_isaac_robots.py   #  Robot registry, steering, WebRTC config, Isaac diagnostics
    ├── test_isaac_scene.py    #  Isaac spectator-camera framing, task-state colours
    ├── test_config_profile.py #  HARVEST_CONFIG_PROFILE overlay, the Isaac fast-demo profile
    ├── test_live_tasks.py     #  Live task layer: HARVEST schedules, the simulator reports
    ├── test_telemetry.py      #  Real telemetry: parsing, normalisation, replay, FIWARE
    ├── test_telemetry_kpi.py  #  Mission KPIs, provenance, real vs model, export, API
    └── test_protocol_integration.py # Live Modbus/OPC-UA loopback (auto-skips)
```

