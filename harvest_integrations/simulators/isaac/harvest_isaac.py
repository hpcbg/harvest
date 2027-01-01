"""
HARVEST Isaac Sim standalone app (Isaac Sim 6.x) -- the physical execution and
visualisation layer for the tractor fleet HARVEST already models.

    ./scripts/run_isaac_sim.sh                       # GUI if a display exists
    HARVEST_ISAAC_VIEW_MODE=webrtc ./scripts/run_isaac_sim.sh
    ./scripts/run_isaac_sim.sh --self-test           # boot, report READY, exit
    ./scripts/run_isaac_sim.sh --self-test-drive     # ...and prove a tractor drives
    ./scripts/run_isaac_sim.sh --self-test-preview   # ...and prove the browser preview
    ./scripts/run_isaac_sim.sh --self-test-ros-cameras   # ...and the camera topics
    ./scripts/run_isaac_sim.sh --list-models

Runs inside NVIDIA Isaac Sim's bundled Python (``python.sh``), never inside
HARVEST's environment -- start it with ``scripts/run_isaac_sim.sh``, which finds
the installation, scrubs and rebuilds the ROS environment and settles the
viewing mode (see that script and README.md here for why each step is
load-bearing).

WHAT THIS PROCESS IS RESPONSIBLE FOR, and nothing else: receiving latched scene,
goal and TASK commands on ``/harvest/sim/command`` (schema harvest-sim/1.3),
building the demonstration field, DRAWING HARVEST's tasks where they are,
DRIVING the tractors to them with wheel torques, running the work for as long as
HARVEST said it takes, and publishing MEASURED poses, motion, docking and task
progress on ``/harvest/sim/telemetry``.  While somebody is subscribed, it also
publishes the onboard cameras of the tractors as ROS 2 images with their
CameraInfo and frames (``ros_cameras.py``); otherwise it renders none of them.

IT DOES NOT SCHEDULE.  Which tractor does which task, in what order, by when and
whether a task is finished are HARVEST's answers (``harvest_integrations/tasks.py``
driving ``main.Scheduler``).  This process is told a location, a work radius and
a number of seconds; it reports where the tractor got to and how far through the
work it is, and HARVEST decides what that means.

HARVEST remains authoritative for everything that is not physics: battery SOC,
the energy model, charging schedules and decisions, task scheduling, prices, PV,
grid constraints, the MARL agents and the NGSI-LD semantic state.  None of that
is computed, cached or second-guessed here.  A tractor drives to a charger
because HARVEST assigned it one; whether it is charging, and at what power, is
HARVEST's answer, not this simulator's.

Import order is load-bearing (WISEPACK finding): argparse first so bad flags
fail in milliseconds, ``SimulationApp`` before any ``isaacsim``/``omni`` import,
the ``isaacsim.ros2.bridge`` extension before ``rclpy`` -- Isaac ships its own
ABI-compatible ROS 2 build and a host rclpy crashes inside its C extension.

Graceful absence of HARVEST: the app builds nothing until a scene command
arrives; it sits publishing "starting" telemetry, and because the command topic
is latched it also catches a scene published before it booted.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import tempfile
import sys
import time
from pathlib import Path
from typing import Optional

# The contract, the kinematics helpers, the robot registry and the streaming
# configuration are imported from the repository by path: Isaac's interpreter has
# no HARVEST packages installed, and these modules are pure stdlib (+PyYAML,
# which Isaac bundles) by design.
_HERE = Path(__file__).resolve()
sys.path.insert(0, str(_HERE.parents[3]))          # repo root
from harvest_integrations.simulators.isaac import contract           # noqa: E402
from harvest_integrations.simulators.isaac import farm_scene         # noqa: E402
from harvest_integrations.simulators.isaac import robots as robot_registry  # noqa: E402
from harvest_integrations.simulators.isaac import ros_cameras        # noqa: E402
from harvest_integrations.simulators.isaac import streaming          # noqa: E402
from harvest_integrations.visualization.producer import PreviewSettings  # noqa: E402

_TELEMETRY_PERIOD_S = 0.25
#: The circle a parked vehicle occupies, for routes planned round it.
_FOOTPRINT_RADIUS_M = 1.5
_LOG = "[harvest-isaac]"
_VERSION = "harvest-isaac/2.0"

#: A tractor counts as stopped below this speed.  Physics never settles at
#: exactly zero: the wheels keep micro-rolling against the ground.
_STOPPED_MPS = 0.15
_TOW_STALL_UPDATES = 480        # app updates (about 8 s) of pushing without moving

#: How many consecutive frames a tractor must be inside its work zone AND slow
#: before the work starts.  The articulation's instantaneous linear velocity is
#: NOISY -- measured on the live farm, a tractor making steady 3 m/s progress
#: reported 0.8, 0.8, 3.5, 1.9, 0.5 m/s on consecutive samples -- so a single
#: low reading is not evidence of having stopped, and acting on one would let a
#: tractor start "working" while still driving through the zone.
_ARRIVAL_FRAMES = 8

#: Beacon colour per activity, so the stream answers "what is this one doing?"
#: without a caption.  Matches the task-marker palette in scene.py.
_ACTIVITY_COLOURS = {
    "idle":       (0.55, 0.58, 0.62),
    "travelling": (0.98, 0.62, 0.05),
    "working":    (0.15, 0.95, 0.30),
    "charging":   (0.20, 0.55, 0.95),
}


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="HARVEST Isaac Sim layer")
    parser.add_argument("--headless", action="store_true",
                        help="run without the Isaac viewport")
    parser.add_argument("--robot-model", default=None,
                        help=f"model id from robot_models.yaml (or ${robot_registry.MODEL_ENV})")
    parser.add_argument("--list-models", action="store_true",
                        help="list the configured robot models and exit")
    parser.add_argument("--speed", type=float, default=contract.DEFAULT_SPEED_MPS,
                        help="tractor cruising speed, m/s (capped by the model)")
    parser.add_argument("--dock-radius", type=float,
                        default=contract.DEFAULT_DOCK_RADIUS_M,
                        help="a tractor is docked within this radius of its charger, m")
    parser.add_argument("--max-runtime", type=float, default=0.0,
                        help="exit after this many seconds (0 = run forever)")
    parser.add_argument("--self-test", action="store_true",
                        help="boot Isaac + the ROS 2 bridge, publish one "
                             "'starting' telemetry message and exit 0 -- "
                             "validates the environment without HARVEST")
    parser.add_argument("--self-test-drive", action="store_true",
                        help="build a local scene and drive one tractor under "
                             "physics, reporting measured displacement -- "
                             "validates the vehicle without HARVEST")
    parser.add_argument("--self-test-preview", action="store_true",
                        help="the --self-test-drive scene with the browser "
                             "preview forced on: drives, then checks that real "
                             "camera frames were captured, encoded and "
                             "published, and reports the measured rates")
    parser.add_argument("--self-test-camera", action="store_true",
                        help="--self-test-preview plus the Live Farm camera: "
                             "follows the driving tractor through the real "
                             "command mailbox, checks the camera prim moved, "
                             "then resets and checks its transform is EXACTLY "
                             "the original")
    parser.add_argument("--self-test-ros-cameras", action="store_true",
                        help="build a local scene, subscribe to the front and rear "
                             "camera topics of its tractor from a second node and "
                             "drive: checks that nothing is rendered without a "
                             "subscriber, that picture, CameraInfo and transform "
                             "carry one stamp, and that the transform is the pose "
                             "the renderer used for that frame")
    parser.add_argument("--self-test-report", metavar="FILE", default=None,
                        help="where --self-test-ros-cameras writes what it measured "
                             "(JSON); printed in any case")
    parser.add_argument("--record-dataset", metavar="DIR", default=None,
                        help="no ROS, no HARVEST: build the packaged farm, drive the "
                             "seeded scenario and record the onboard cameras natively "
                             "(RTX) into DIR, a new or empty directory "
                             "(docs/onboard-cameras-and-datasets.md)")
    parser.add_argument("--dataset-seed", type=int, default=0)
    parser.add_argument("--dataset-profile", default="pilot6_grid")
    parser.add_argument("--dataset-tractor", default="tractor_1")
    parser.add_argument("--dataset-cameras", default="front_rgb,rear_rgb")
    parser.add_argument("--dataset-sample-hz", type=float, default=5.0)
    parser.add_argument("--dataset-max-seconds", type=float, default=300.0)
    parser.add_argument("--dataset-max-frames", type=int, default=4000)
    parser.add_argument("--dataset-phases", default="",
                        help="comma-separated subset of the scenario's phases (default: all)")
    args = parser.parse_args()
    if args.self_test_camera:
        args.self_test_preview = True
    return args


def _tow_step(world, tow_states, rid, robot, goal, drive_target, arrival, farm_context,
              route_maps, shapes):
    """Towing for one tractor, one loop iteration (see towing.py).  Returns
    (drive_target, arrival, drive keyword arguments, trailer telemetry or None)."""
    from harvest_integrations.simulators.isaac import towing   # noqa: PLC0415

    unit = world.trailers.get(rid)
    state = tow_states.setdefault(rid, towing.TowState())
    implement = goal.get("implement")
    if unit is None or farm_context is None or unit.view is None:
        return drive_target, arrival, {}, None
    measured = unit.measure()

    def plan(start, end, clearance):
        if clearance not in route_maps:
            from harvest_integrations.farm.routes import RouteMap   # noqa: PLC0415
            route_maps[clearance] = (farm_context.routes if clearance == 0.0
                                     else RouteMap(farm_context.layout, clearance_m=clearance))
        # The other tractors are obstacles where they stand right now.
        return route_maps[clearance].plan(list(start), list(end), avoid=[
            (o.pose[0], o.pose[1], _FOOTPRINT_RADIUS_M)
            for oid, o in world.robots.items() if oid != rid])

    active = str(goal.get("activity") or "idle") in ("task", "charging")
    decision = towing.decide(
        state, implement=implement if active else None,
        target=goal.get("target") if active else None,
        pose=robot.pose, heading_deg=robot.heading_deg, speed_mps=robot.speed_mps,
        hitch_angle_deg=(measured or {}).get("hitch_angle_deg"),
        arrive_radius_m=arrival, plan=plan, shapes=shapes)
    # Told to roll and not rolling (pushing against something): stop, say so.
    pushing = decision["towing"] and decision["action"] == "steer" \
        and robot.last_command.linear_mps > 0.3 and robot.speed_mps < 0.05
    state.stalled = state.stalled + 1 if pushing else 0
    if state.stalled > _TOW_STALL_UPDATES:
        state.blocked_reason, decision["action"] = "no_progress", "hold"
    if decision["uncouple"]:
        unit.uncouple()
        print(f"{_LOG} {rid} uncoupled the bin trailer", flush=True)
    if decision["couple"]:
        if unit.couple():
            print(f"{_LOG} {rid} coupled the bin trailer (PhysX hitch joint); "
                  f"tow path {state.plan}", flush=True)
        else:
            state.mode, state.blocked_reason = "aligning", "trailer_no_room_to_couple"
    if state.mode == "none":
        return drive_target, arrival, {}, None
    block = measured if (state.mode == "attached" and measured) else {
        "schema": "harvest-trailer/1", "implement": implement, "attachment": state.mode
        if state.mode != "attached" else "attached"}
    block["reason"] = state.blocked_reason
    if decision["action"] == "hold":
        return None, arrival, {}, block
    if decision["action"] == "steer":
        extra = {"towing": decision["towing"], "pivot_only": bool(decision.get("pivot_only"))}
        if decision["towing"] and measured:
            from harvest_integrations.farm import trailer as trailer_model   # noqa: PLC0415
            fold = measured["hitch_angle_deg"]
            extra["yaw_guard"] = lambda dps, speed: math.degrees(trailer_model.safe_yaw_rate(
                math.radians(dps), speed, fold, scale=unit.scale))
        if decision["max_speed"] is not None:
            extra["speed_mps"] = decision["max_speed"]
        return decision["target"], decision["arrival"], extra, block
    return drive_target, arrival, {}, block


def _list_models() -> int:
    registry = robot_registry.load_registry()
    print(f"{_LOG} robot models in {robot_registry.REGISTRY_FILE.name} "
          f"(default: {registry['default_model']}):")
    for model in registry["models"].values():
        mark = " " if model.enabled else "-"
        print(f"  [{mark}] {model.id:24s} {model.provider:11s} "
              f"{model.display_name}")
        print(f"      {model.resembles}")
    print(f"{_LOG} '-' = disabled; select one with "
          f"{robot_registry.MODEL_ENV}=<id>")
    return 0


def main() -> int:                                     # noqa: PLR0915, PLR0912
    args = _parse_args()
    if args.list_models:
        return _list_models()

    # Resolve the robot model BEFORE booting Kit: a bad model id should fail in
    # milliseconds, not after ninety seconds of shader compilation.
    try:
        model = robot_registry.resolve_model(args.robot_model)
    except robot_registry.RobotModelError as exc:
        print(f"{_LOG} ERROR: {exc}", file=sys.stderr)
        return 4
    stream_config = streaming.StreamingConfig.from_env()
    # The browser preview: on for a real run unless HARVEST_ISAAC_PREVIEW=0.  The
    # self-tests leave the shared preview directory alone (a dashboard may be
    # watching a real farm through it) -- except --self-test-preview, whose
    # whole purpose is to publish into it.
    is_self_test = (args.self_test or args.self_test_drive or args.self_test_ros_cameras
                    or bool(args.record_dataset))
    try:
        preview_settings = PreviewSettings.from_env()
    except ValueError as exc:
        print(f"{_LOG} ERROR: {exc}", file=sys.stderr)
        return 9
    if args.self_test_preview:
        preview_settings = PreviewSettings(**{**preview_settings.__dict__,
                                              "enabled": True})
    print(f"{_LOG} robot model : {model.id} ({model.display_name})", flush=True)
    print(f"{_LOG} preview     : "
          f"{'not used by this self-test' if is_self_test else preview_settings.describe()}",
          flush=True)
    print(f"{_LOG} streaming   : "
          f"{'webrtc ' + stream_config.resolved_viewer_url() if stream_config.enabled else 'disabled'}",
          flush=True)
    try:
        camera_settings = ros_cameras.Settings.from_env()
    except ValueError as exc:
        print(f"{_LOG} ERROR: {exc}", file=sys.stderr)
        return 9
    if args.self_test_ros_cameras and not camera_settings.enabled:
        print(f"{_LOG} ERROR: --self-test-ros-cameras with {ros_cameras.ENV_ENABLED}=0",
              file=sys.stderr)
        return 9
    print(f"{_LOG} ROS cameras : {camera_settings.describe()}", flush=True)

    # ---- Isaac boot (only now do the heavyweight imports become legal) ------
    from isaacsim import SimulationApp                       # noqa: PLC0415
    simulation_app = SimulationApp(
        streaming.launch_config(stream_config, args.headless))

    import isaacsim.core.experimental.utils.app as app_utils  # noqa: PLC0415

    # ---- WebRTC, before anything slow, so a watching operator sees a picture
    # while the first stage is still being built.
    visualization = {"enabled": False, "state": "disabled", "detail": ""}
    try:
        visualization = streaming.enable(simulation_app, stream_config)
        if stream_config.enabled:
            print(f"{_LOG} WebRTC      : {visualization['detail']}", flush=True)
            for line in stream_config.client_hint().splitlines():
                print(f"{_LOG}   {line}", flush=True)
    except Exception as exc:                                 # noqa: BLE001
        # Reported, not fatal: the physical loop is the product, the stream is
        # how you watch it.  Telemetry carries the failure to Diagnostics.
        visualization = {"enabled": stream_config.enabled, "state": "failed",
                         "detail": f"{type(exc).__name__}: {exc}",
                         **stream_config.to_dict()}
        print(f"{_LOG} WARNING: WebRTC streaming unavailable: {exc}",
              file=sys.stderr, flush=True)

    from harvest_integrations.simulators.isaac.scene import HarvestWorld  # noqa: E402,PLC0415
    from harvest_integrations.simulators.isaac.preview import ViewportPreview  # noqa: E402,PLC0415

    # Created before the first stage so "waiting for the scene" is already
    # visible to the dashboard while Kit is still compiling shaders.  A plain
    # self-test gets no preview object at all.
    preview: Optional[ViewportPreview] = None
    if not is_self_test:
        preview = ViewportPreview(preview_settings).start()
    # The Live Farm camera controls.  Only with a preview (its session id is
    # what a camera request names) and only where the host controller has
    # provided a mailbox directory; otherwise the camera stays fixed, as before.
    camera_director = None
    if preview is not None:
        from harvest_integrations.simulators.isaac.camera_control import (  # noqa: PLC0415
            CameraDirector)
        selftest_dir = None
        if args.self_test_camera:
            selftest_dir = tempfile.mkdtemp(prefix="harvest-camera-selftest-")
        camera_director = CameraDirector(lambda: preview.publisher.session_id,
                                         directory=selftest_dir)
        if not camera_director.enabled:
            camera_director = None

    world = HarvestWorld(model)
    # Onboard cameras: prims on every chassis, rendered only on request.
    from harvest_integrations.simulators.isaac.onboard import OnboardSensors  # noqa: PLC0415
    world.sensors = OnboardSensors(model)
    # The live feed of one requested mount (operator action; see onboard.py).
    onboard_feed = None
    if preview is not None and camera_director is not None:
        from harvest_integrations.simulators.isaac.onboard import OnboardFeed  # noqa: PLC0415
        onboard_feed = OnboardFeed(world.sensors, lambda: preview.publisher.session_id,
                                   camera_director.directory, preview_settings.directory)
    # The same cameras on ROS 2 (ros_cameras.py): made once the node exists.
    ros_cams = None
    tow_states: dict = {}
    trailer_blocks: dict = {}
    route_maps: dict = {}
    tow_shapes: list = []
    # The shared farm model: resolved per scene (see build_world).  `guide`
    # hands the drive controller the next point of a planned route.
    farm_context = None
    guide = None
    world_problems: list = []
    world_scene: dict = {}
    attached = 0

    def build_world(scene: dict, fingerprint: str,
                    tasks: Optional[dict] = None) -> None:
        """Stop, rebuild, play, re-bind.  The only way the stage changes shape."""
        nonlocal attached, world_problems, world_scene, farm_context, guide, tow_shapes
        world_scene = scene
        tow_states.clear()
        trailer_blocks.clear()
        route_maps.clear()
        farm_context, farm_detail = farm_scene.load_farm(scene)
        if farm_context is not None:
            try:
                farm_context.write_layer(
                    os.environ.get("HARVEST_ISAAC_CAMERA_DIR") or tempfile.gettempdir())
            except OSError as exc:
                farm_context, farm_detail = None, f"the farm layer could not be written ({exc.strerror})"
        guide = farm_scene.WaypointGuide(farm_context.routes) if farm_context else None
        if farm_context is not None:
            from harvest_integrations.farm import inventory     # noqa: PLC0415
            tow_shapes = inventory.collision_shapes(farm_context.layout)
        else:
            tow_shapes = []
        print(f"{_LOG} farm: {farm_detail}"
              + ("" if farm_context else " — using the plain field"), flush=True)
        app_utils.stop()
        simulation_app.update()
        world.build(scene, fingerprint, tasks, farm=farm_context)
        app_utils.play()
        # A few updates before binding: PhysX publishes its articulation views
        # on the first simulation steps after play, and Articulation() on an
        # unstepped stage finds no DOFs.
        for _ in range(6):
            simulation_app.update()
        attached, world_problems = world.attach()
        for problem in world_problems:
            print(f"{_LOG} WARNING: {problem}", file=sys.stderr, flush=True)
        # The new stage took the viewport back to Kit's default perspective
        # camera; point it at the spectator camera again, every time.
        selected, camera_detail = streaming.select_spectator_camera()
        if selected:
            print(f"{_LOG} {camera_detail}, eye {world.camera.get('eye')} "
                  f"-> {world.camera.get('target')}", flush=True)
        else:
            print(f"{_LOG} WARNING: spectator camera not selected: "
                  f"{camera_detail}", file=sys.stderr, flush=True)
        # The preview captures the viewport's render product, which survives the
        # stage swap; what it must re-check is that the viewport is back on the
        # spectator camera.
        if preview is not None:
            preview.on_stage_built(selected)
        if camera_director is not None:
            camera_director.on_stage_built(world)
        if onboard_feed is not None:
            onboard_feed.on_stage_built()
        if ros_cams is not None:
            ros_cams.on_stage_built(world.robots)
        print(f"{_LOG} scene applied: {len(world.robots)} tractors "
              f"({attached} driveable), {len(world.chargers)} chargers, "
              f"{len(world.tasks)} task markers, fingerprint {fingerprint}",
              flush=True)

    if args.record_dataset:
        return _record_dataset(simulation_app, world, build_world, args, model,
                               lambda: (farm_context, guide, tow_shapes),
                               tow_states, route_maps)

    # ---- the self-test that needs no ROS at all -----------------------------
    if args.self_test_drive or args.self_test_preview:
        return _self_test_drive(simulation_app, app_utils, world, build_world,
                                args, model, preview,
                                camera_director if args.self_test_camera else None)

    # ---- ROS 2: the bridge extension first, THEN rclpy (Isaac's own build) --
    app_utils.enable_extension("isaacsim.ros2.bridge")
    simulation_app.update()

    import rclpy                                             # noqa: PLC0415
    from rclpy.qos import (DurabilityPolicy, HistoryPolicy,   # noqa: PLC0415
                           QoSProfile, ReliabilityPolicy)
    from std_msgs.msg import String                           # noqa: PLC0415

    latched = QoSProfile(reliability=ReliabilityPolicy.RELIABLE,
                         durability=DurabilityPolicy.TRANSIENT_LOCAL,
                         history=HistoryPolicy.KEEP_LAST, depth=1)
    rclpy.init()
    node = rclpy.create_node("harvest_isaac_sim")
    pending: list = []
    node.create_subscription(String, contract.SIM_COMMAND_TOPIC,
                             lambda m: pending.append(m.data), latched)
    telemetry_pub = node.create_publisher(
        String, contract.SIM_TELEMETRY_TOPIC, latched)

    # ---- the onboard cameras on ROS 2, rendered only while somebody listens --
    # Isaac's own clock of simulated seconds, now and at the moment a rendered
    # frame shows: with both, a picture is joined to the pose of ITS step.
    sim_now = sim_time_of = None
    cameras_off = {"schema": ros_cameras.SCHEMA, "enabled": False,
                   "reason": f"switched off ({ros_cameras.ENV_ENABLED}=0)"}
    if camera_settings.enabled:
        try:
            from isaacsim.core.simulation_manager import _simulation_manager  # noqa: PLC0415
            sim_clock = _simulation_manager.acquire_simulation_manager_interface()
            sim_now = sim_clock.get_simulation_time_monotonic
            sim_time_of = lambda reference: (                # noqa: E731
                sim_clock.get_simulation_time_monotonic_at_time(
                    (int(reference[0]), int(reference[1]))))
        except Exception as exc:                             # noqa: BLE001
            print(f"{_LOG} WARNING: Isaac's simulation clock is not available "
                  f"({type(exc).__name__}: {exc}); camera frames will be stamped with "
                  f"the newest step", file=sys.stderr, flush=True)
        try:
            from harvest_integrations.simulators.isaac.onboard import hull_z  # noqa: PLC0415
            ros_cams = ros_cameras.RosCameras(
                world.sensors, ros_cameras.RclpyWire(node), camera_settings,
                scale=world.sensors.scale, hull_m=hull_z(model),
                network=ros_cameras.network_facts(), sim_time_of=sim_time_of,
                trace=args.self_test_ros_cameras)
        except Exception as exc:                             # noqa: BLE001
            cameras_off = {"schema": ros_cameras.SCHEMA, "enabled": False,
                           "reason": f"not started: {type(exc).__name__}: {exc}"}
            print(f"{_LOG} WARNING: the camera topics are not available: {exc}",
                  file=sys.stderr, flush=True)

    def body_poses() -> dict:
        """tractor -> (position, orientation w x y z) of the chassis body, now."""
        out = {}
        for rid, robot in world.robots.items():
            pose = robot.body_pose()
            if pose is not None:
                out[rid] = pose
        return out

    def camera_tick() -> None:
        if ros_cams is not None:
            ros_cams.after_update(sim_now() if sim_now is not None else None, body_poses)

    started_ts = time.time()
    # Who is speaking, for HARVEST to tell this process from the one of an
    # earlier launch (harvest-sim/1.3).  The preview's session id where there is
    # one: it is the id the host controller already knows this process by.
    speaker = contract.Speaker(preview.publisher.session_id if preview is not None else None)
    goals: dict = {}
    charger_states: dict = {}
    task_goals: dict = {}
    #: Per-tractor work execution: which task is being worked, when the work
    #: started and whether it finished.  This is the ONLY task state this
    #: process keeps, and it is execution, not scheduling: a stopwatch against
    #: the number of seconds HARVEST said the work takes.
    work: dict = {}

    def telemetry_entities() -> dict:
        """Per-entity physical state, MEASURED from the simulated bodies.

        Never echoed back from the goals: a pose that merely repeats what was
        asked for cannot tell HARVEST that a tractor arrived, and would make
        docking an assertion instead of an observation.
        """
        out: dict = {}
        for rid, robot in world.robots.items():
            goal = goals.get(rid) or {}
            state = work.get(rid) or {}
            charger_id = goal.get("docked_charger")
            charger_pose = world.charger_pose(charger_id)
            distance_to_charger = (
                math.hypot(charger_pose[0] - robot.pose[0],
                           charger_pose[1] - robot.pose[1])
                if charger_pose else None)
            moving = robot.speed_mps > _STOPPED_MPS
            docked = bool(charger_pose is not None
                          and distance_to_charger is not None
                          and distance_to_charger <= args.dock_radius
                          and not moving)
            target = goal.get("target")
            out[rid] = {
                "kind": "tractor",
                "pose": [round(robot.pose[0], 2), round(robot.pose[1], 2)],
                "heading_deg": round(robot.heading_deg, 1),
                "speed_mps": round(robot.speed_mps, 2),
                "moving": moving,
                "docked": docked,
                "docked_charger": charger_id,
                "charging": bool(goal.get("charging")),
                # One definition of the vocabulary, in the contract, shared
                # with the GPU-free stand-in.
                "physical_state": contract.physical_state(
                    moving=moving, docked=docked,
                    charging=bool(goal.get("charging"))),
                "destination": ([round(float(target[0]), 2),
                                 round(float(target[1]), 2)] if target else None),
                "distance_to_target_m": round(
                    math.hypot(target[0] - robot.pose[0],
                               target[1] - robot.pose[1]), 2) if target else 0.0,
                "distance_to_charger_m": (round(distance_to_charger, 2)
                                          if distance_to_charger is not None else None),
                "drive": robot.last_command.reason,
                "driveable": robot.ready,
                # ---- the task half, all of it MEASURED or counted here ------
                "activity": contract.activity(
                    task_id=state.get("task_id"),
                    at_task=bool(state.get("at_task")),
                    charging=bool(goal.get("charging")), moving=moving),
                "task_id": state.get("task_id"),
                "at_task": bool(state.get("at_task")),
                "transit_progress_pct": round(
                    float(state.get("transit_progress_pct", 0.0)), 1),
                "task_progress_pct": round(
                    float(state.get("progress_pct", 0.0)), 1),
                "task_complete": bool(state.get("complete")),
                # ---- additive (harvest-sim/1.2) ----------------------------
                "yaw_rate_dps": (round(robot.yaw_rate_dps, 2)
                                 if robot.yaw_rate_dps is not None else None),
                "implement": goal.get("implement"),
                "state_ts": round(time.time(), 3),
            }
            block = trailer_blocks.get(rid)
            if block:
                out[rid]["trailer"] = {**block, "ts": out[rid]["state_ts"]}
                if block.get("reason"):
                    # Stopped short with a trailer: say so, and never "at task".
                    out[rid]["blocked"] = True
                    out[rid]["blocked_reason"] = block["reason"]
            route = guide.route(rid) if guide is not None else None
            if route is not None and target:
                # The PLANNED route (what the vehicle is aiming at), kept apart
                # from the pose above (where physics actually put it).
                out[rid]["route"] = {
                    "ok": route["ok"], "reason": route["reason"],
                    "points": [[round(p[0], 1), round(p[1], 1)]
                               for p in route["points"][:60]]}
            if robot.attach_error:
                out[rid]["error"] = robot.attach_error
        for cid, info in world.chargers.items():
            state = charger_states.get(cid) or {}
            out[cid] = {
                "kind": "charger",
                "pose": [round(info["pose"][0], 2), round(info["pose"][1], 2)],
                "active": bool(state.get("active")),
                "power_kw": round(float(state.get("power_kw", 0.0)), 3),
            }
        return out

    def publish_telemetry(state: str, detail: str = "") -> None:
        entities = telemetry_entities()
        stats = {
            "entities_synced": len(entities),
            "tractors_synced": len(world.robots),
            "tractors_driveable": attached,
            "tasks_drawn": len(world.tasks),
            "tasks_working": sum(1 for st in work.values() if st.get("at_task")),
            "sim_time_s": round(time.time() - started_ts, 1),
            "uptime_s": round(time.time() - started_ts, 1),
        }
        telemetry_pub.publish(String(data=json.dumps(contract.telemetry_message(
            simulator={
                "kind": "isaac",
                "state": state,
                "version": _VERSION,
                "started_ts": started_ts,
                "detail": detail or "NVIDIA Isaac Sim physical layer",
                # What the operator needs to watch it, and what is being
                # simulated -- both reported, never inferred downstream.
                "visualization": visualization,
                # The browser preview's own account of itself (counts and
                # rates only; the pixels never travel over ROS).
                "preview": preview.stats() if preview is not None else {},
                "camera": (camera_director.stats()
                           if camera_director is not None else {}),
                "robot_model": model.describe(),
                "onboard": world.sensors.stats() if world.sensors is not None else {},
                # The camera topics: states and counts.  Pictures never travel here.
                "ros_cameras": ros_cams.stats() if ros_cams is not None else cameras_off,
                "physics": "PhysX articulation, skid-steer wheel drives; bin trailer "
                           "on a PhysX revolute hitch joint",
                "problems": world_problems,
            },
            entities=entities, fingerprint=world.fingerprint, stats=stats,
            speaker=speaker))))

    app_utils.play()
    simulation_app.update()
    publish_telemetry("starting", "waiting for a HARVEST scene command")
    print(f"{_LOG} READY -- waiting for {contract.SIM_COMMAND_TOPIC} "
          f"(ROS_DOMAIN_ID {os.environ.get('ROS_DOMAIN_ID', '0')}, "
          f"RMW {os.environ.get('RMW_IMPLEMENTATION', '?')})", flush=True)

    if args.self_test:
        for _ in range(60):                       # let the publication match
            simulation_app.update()
            rclpy.spin_once(node, timeout_sec=0.0)
        print(f"{_LOG} self-test ok", flush=True)
        rclpy.shutdown()
        simulation_app.close()
        return 0

    if args.self_test_ros_cameras:
        code = _self_test_ros_cameras(simulation_app, world, build_world, args, rclpy, node,
                                      ros_cams, camera_tick, publish_telemetry)
        rclpy.shutdown()
        _close(simulation_app, code)
        return code

    started = time.time()
    last_telemetry = 0.0
    exit_code = 0
    try:
        while simulation_app.is_running():
            # ONE update per iteration: it renders a frame, steps physics and
            # services the livestream.  Never block the loop on ROS.
            simulation_app.update()
            # First of all, while the state is the one this update left: note
            # the step, and send the camera frames that are due (nothing, and
            # nothing is read, while nobody is subscribed).
            camera_tick()
            # After the update that rendered it: schedule (never wait for) the
            # next preview capture, at most HARVEST_ISAAC_PREVIEW_FPS times a
            # second by the wall clock.
            if camera_director is not None:
                camera_director.tick(world)
            if preview is not None:
                preview.tick()
            if onboard_feed is not None:
                onboard_feed.tick()
            rclpy.spin_once(node, timeout_sec=0.0)

            while pending:
                command = contract.parse_message(pending.pop(0))
                if command is None:
                    print(f"{_LOG} refused message with bad JSON/schema",
                          flush=True)
                    continue
                scene = command.get("scene")
                fingerprint = str(command.get("scene_fingerprint") or "")
                task_goals = dict(command.get("tasks") or {})
                if scene and fingerprint != world.fingerprint:
                    build_world(scene, fingerprint, task_goals)
                goals = dict(command.get("goals") or {})
                charger_states = dict(command.get("chargers") or {})
                for cid, charger in charger_states.items():
                    world.set_charger_active(cid, bool(charger.get("active")))
                world.sync_tasks(task_goals)
                if world.unknown_tasks and world.fingerprint:
                    # A task with no marker would be an invisible piece of the
                    # schedule.  Rebuild once, on the stopped stage, rather than
                    # authoring geometry into a playing one.
                    print(f"{_LOG} {len(world.unknown_tasks)} new task(s) "
                          f"without markers — rebuilding the stage", flush=True)
                    build_world(world_scene, world.fingerprint, task_goals)
                publish_telemetry("running")

            # ---- physics-in-the-loop: measure, steer, work -----------------
            now_wall = time.time()
            for rid, robot in world.robots.items():
                robot.measure()
                goal = goals.get(rid) or {}
                activity_kind = str(goal.get("activity") or "idle")
                task_id = goal.get("task_id")
                target = goal.get("target")

                state = work.get(rid)
                if state is None or state.get("task_id") != task_id:
                    # A new assignment (or none): the stopwatch restarts.  Note
                    # this is driven entirely by what HARVEST sent -- the
                    # simulator never decides that a task is over and picks
                    # another.
                    state = {"task_id": task_id, "started": None,
                             "at_task": False, "progress_pct": 0.0,
                             "transit_progress_pct": 0.0, "complete": False,
                             "start_distance_m": None, "settled": 0}
                    work[rid] = state

                if activity_kind == "task" and task_id and target:
                    radius = float(goal.get("work_radius_m", args.dock_radius))
                    distance = math.hypot(target[0] - robot.pose[0],
                                          target[1] - robot.pose[1])
                    if state["start_distance_m"] is None:
                        state["start_distance_m"] = max(distance, radius)
                    span = max(1e-6, state["start_distance_m"] - radius)
                    state["transit_progress_pct"] = max(
                        0.0, min(100.0, (1.0 - (distance - radius) / span) * 100.0))
                    # ARRIVAL IS MEASURED, and it needs the vehicle to have
                    # actually settled inside the zone: a tractor still rolling
                    # through at 4 m/s has not arrived anywhere, and one noisy
                    # low velocity sample is not proof that it stopped.
                    if distance <= radius and robot.speed_mps <= _STOPPED_MPS:
                        state["settled"] = state.get("settled", 0) + 1
                    elif distance > radius:
                        state["settled"] = 0
                    if state["settled"] >= _ARRIVAL_FRAMES:
                        state["at_task"] = True
                        if state["started"] is None:
                            state["started"] = now_wall
                            print(f"{_LOG} {rid} reached {task_id} "
                                  f"({distance:.1f} m from its centre) — "
                                  f"working", flush=True)
                    if state["started"] is not None:
                        # The work period is HARVEST's number, counted here.
                        seconds = max(1.0, float(goal.get("work_seconds", 30.0)))
                        elapsed = now_wall - state["started"]
                        state["progress_pct"] = min(100.0, elapsed / seconds * 100.0)
                        if state["progress_pct"] >= 100.0 and not state["complete"]:
                            state["complete"] = True
                            print(f"{_LOG} {rid} finished the work at {task_id} "
                                  f"after {elapsed:.0f}s — reporting completion",
                                  flush=True)
                elif activity_kind == "charging":
                    state["at_task"] = False

                # HOLD when idle rather than chasing HARVEST's semantic
                # position: after finishing a task the tractor is physically at
                # that task, and driving it back to a stale reported coordinate
                # would be motion nobody asked for.
                drive_target = None
                if activity_kind in ("task", "charging") and target:
                    drive_target = (float(target[0]), float(target[1]))
                arrival = (float(goal.get("work_radius_m", args.dock_radius))
                           if activity_kind == "task" else args.dock_radius)
                if guide is not None:
                    # Round the vine rows, not through them: the SAME controller,
                    # aimed at the next point of the planned route.  The last
                    # point is the goal itself with the goal's own radius.
                    drive_target, arrival = guide.next_point(
                        rid, robot.pose, drive_target, arrival,
                        others=[(o.pose[0], o.pose[1], _FOOTPRINT_RADIUS_M)
                                for oid, o in world.robots.items() if oid != rid])
                drive_target, arrival, tow_kwargs, trailer_blocks[rid] = _tow_step(
                    world, tow_states, rid, robot, goal, drive_target, arrival,
                    farm_context, route_maps, tow_shapes)
                robot.drive_towards(drive_target, arrival_radius_m=arrival,
                                    **{"speed_mps": args.speed, **tow_kwargs})
                robot.set_activity_colour(_ACTIVITY_COLOURS.get(
                    contract.activity(task_id=state.get("task_id"),
                                      at_task=bool(state.get("at_task")),
                                      charging=bool(goal.get("charging")),
                                      moving=robot.speed_mps > _STOPPED_MPS),
                    _ACTIVITY_COLOURS["idle"]))

            if time.time() - last_telemetry >= _TELEMETRY_PERIOD_S:
                publish_telemetry("running" if world.fingerprint else "starting")
                last_telemetry = time.time()

            if args.max_runtime and time.time() - started > args.max_runtime:
                print(f"{_LOG} max runtime reached, exiting", flush=True)
                break
    except Exception as exc:
        # Tell the bridge the backend died rather than letting it time out
        # (publish, then spin so the RELIABLE publication reaches the wire).
        publish_telemetry("error", f"{type(exc).__name__}: {exc}")
        print(f"{_LOG} fatal: {exc}", flush=True)
        exit_code = 1
        for _ in range(30):
            simulation_app.update()
        raise
    finally:
        # The preview first: its worker is stopped and the directory is left
        # saying "stopped", so the dashboard reports a stopped simulator rather
        # than a lost camera.
        if ros_cams is not None:
            ros_cams.close()
        if onboard_feed is not None:
            onboard_feed.close()
        if camera_director is not None:
            camera_director.close()
        if preview is not None:
            preview.close()
        rclpy.shutdown()
        _close(simulation_app, exit_code)
    return 0


# --------------------------------------------------------------------------- #
#  The camera topics, proved with a real subscriber: no HARVEST, no network
# --------------------------------------------------------------------------- #
def _self_test_ros_cameras(simulation_app, world, build_world, args, rclpy, node, cams,
                           camera_tick, publish_telemetry) -> int:
    """One tractor drives; a SECOND node subscribes to its front and rear
    camera, to ``/tf`` and to ``/tf_static``.  What is proved, on what arrived:

    * before anybody subscribes and after everybody left, nothing is rendered;
    * every picture has a CameraInfo and a transform ``odom -> base_link`` with
      EXACTLY its stamp, and the camera frames are in ``/tf_static``;
    * Isaac named the state each frame shows, and the pose sent with the
      picture is the pose of the camera the renderer used for it;
    * while the tractor moves, the step before or after would NOT have fitted:
      the join is to one step, not to about the right time.

    The tractor stands until the subscriber is there, drives off, and after
    five seconds is sent back where it came from: the pictures are taken while
    it drives and while it turns round.
    """
    from rclpy.qos import (DurabilityPolicy, HistoryPolicy,   # noqa: PLC0415
                           QoSProfile, ReliabilityPolicy)
    from sensor_msgs.msg import CameraInfo, Image             # noqa: PLC0415
    from tf2_msgs.msg import TFMessage                         # noqa: PLC0415

    from harvest_integrations.farm import sensor_frames       # noqa: PLC0415

    def fail(text: str) -> int:
        print(f"{_LOG} self-test-ros-cameras FAILED: {text}", file=sys.stderr, flush=True)
        return 5

    if cams is None:
        return fail("the camera topics could not be started (see the warning above)")
    rid = "tractor_selftest"
    scene = {"field": {"width": 400.0, "height": 400.0},
             "entities": [{"id": rid, "kind": "tractor", "home": [70.0, 50.0]},
                          {"id": "charger_selftest", "kind": "charger", "pose": [40.0, 40.0]},
                          {"id": "task_selftest", "kind": "charger", "pose": [330.0, 260.0]}]}
    build_world(scene, "selftest-ros-cameras")
    robot = world.robots.get(rid)
    if robot is None or not robot.ready:
        return fail(f"the tractor is not driveable: {getattr(robot, 'attach_error', 'absent')}")
    target = tuple(world.charger_pose("task_selftest") or (330.0, 260.0))
    behind = tuple(world.charger_pose("charger_selftest") or (40.0, 40.0))
    aim = [target]
    listener = rclpy.create_node("harvest_camera_selftest")
    got = {"image": [], "info": [], "tf": [], "static": []}
    subscriptions: list = []

    def spin(seconds: float, until=None, drive: bool = True) -> None:
        end = time.time() + seconds
        while time.time() < end and simulation_app.is_running():
            simulation_app.update()
            camera_tick()
            robot.measure()
            robot.drive_towards(aim[0] if drive else None,
                                arrival_radius_m=args.dock_radius, speed_mps=args.speed)
            rclpy.spin_once(node, timeout_sec=0.0)
            for _ in range(12):                       # a picture, its info and the transforms
                rclpy.spin_once(listener, timeout_sec=0.0)
            if until is not None and until():
                return

    stamp = lambda header: (int(header.stamp.sec), int(header.stamp.nanosec))   # noqa: E731

    # ---- 1. nobody listens ----------------------------------------------------
    spin(3.0, drive=False)
    idle = world.sensors.stats()
    sent_idle = dict(cams.sent)
    print(f"{_LOG} cameras, nobody subscribed: {idle['render_products']} render products, "
          f"{sent_idle['images']} pictures sent", flush=True)

    # ---- 2. a subscriber comes ------------------------------------------------
    reliable = QoSProfile(reliability=ReliabilityPolicy.RELIABLE,
                          durability=DurabilityPolicy.VOLATILE,
                          history=HistoryPolicy.KEEP_LAST, depth=10)
    latched = QoSProfile(reliability=ReliabilityPolicy.RELIABLE,
                         durability=DurabilityPolicy.TRANSIENT_LOCAL,
                         history=HistoryPolicy.KEEP_LAST, depth=1)
    for camera in sensor_frames.CAMERAS:
        subscriptions.append(listener.create_subscription(
            Image, ros_cameras.topic(rid, camera, ros_cameras.IMAGE),
            lambda m, c=camera: got["image"].append({
                "camera": c, "stamp": stamp(m.header), "frame": m.header.frame_id,
                "size": (m.width, m.height), "encoding": m.encoding, "bytes": len(m.data),
                "low": min(m.data[::997]), "high": max(m.data[::997]),
                "received": time.time()}), reliable))
        subscriptions.append(listener.create_subscription(
            CameraInfo, ros_cameras.topic(rid, camera, ros_cameras.INFO),
            lambda m, c=camera: got["info"].append({
                "camera": c, "stamp": stamp(m.header), "frame": m.header.frame_id,
                "k": list(m.k), "size": (m.width, m.height)}), reliable))
    subscriptions.append(listener.create_subscription(
        TFMessage, "/tf", lambda m: got["tf"].extend(
            (stamp(t.header), t.header.frame_id, t.child_frame_id) for t in m.transforms),
        QoSProfile(depth=100)))
    subscriptions.append(listener.create_subscription(
        TFMessage, "/tf_static", lambda m: got["static"].append(
            [(t.header.frame_id, t.child_frame_id) for t in m.transforms]), latched))
    began = time.time()
    wanted = 75

    def enough() -> bool:
        if time.time() - began > 5.0:
            aim[0] = behind                            # it has to turn round
        return all(sum(1 for m in got["image"] if m["camera"] == c) >= wanted
                   for c in sensor_frames.CAMERAS)
    spin(90.0, until=enough)
    listening_s = time.time() - began
    busy = world.sensors.stats()
    publish_telemetry("running")
    report_while_listening = cams.stats()

    # ---- 3. the subscriber leaves ----------------------------------------------
    for subscription in subscriptions:
        listener.destroy_subscription(subscription)
    spin(ros_cameras.LINGER_S + 2.5)
    after = world.sensors.stats()
    sent_after_1 = cams.sent["images"]
    spin(1.5)
    sent_after_2 = cams.sent["images"]
    listener.destroy_node()

    # ---- the verdict ------------------------------------------------------------
    problems: list = []
    trace = list(cams.trace or [])
    per_camera = {c: [m for m in got["image"] if m["camera"] == c]
                  for c in sensor_frames.CAMERAS}
    info_stamps = {(m["camera"], m["stamp"]): m for m in got["info"]}
    tf_stamps = {s for s, parent, child in got["tf"]
                 if parent == ros_cameras.frame(rid, "odom")
                 and child == ros_cameras.frame(rid, sensor_frames.BASE_FRAME)}
    manifest = world.sensors.manifest
    if idle["render_products"] or sent_idle["images"]:
        problems.append("something was rendered or sent before anybody subscribed")
    if after["render_products"] or sent_after_2 != sent_after_1:
        problems.append("rendering or sending went on after the last subscriber left")
    if busy["render_products"] != len(sensor_frames.CAMERAS):
        problems.append(f"{busy['render_products']} render products while two cameras "
                        f"were subscribed")
    without_info = without_tf = wrong = blank = 0
    for camera, messages in per_camera.items():
        mount = manifest["mounts"][sensor_frames.CAMERAS[camera]]
        if len(messages) < 20:
            problems.append(f"only {len(messages)} pictures of the {camera} camera arrived")
        for m in messages:
            info = info_stamps.get((camera, m["stamp"]))
            without_info += info is None
            without_tf += m["stamp"] not in tf_stamps
            wrong += (m["frame"] != ros_cameras.frame(rid, sensor_frames.optical_frame(camera))
                      or m["size"] != (mount["width_px"], mount["height_px"])
                      or m["encoding"] != ros_cameras.ENCODING
                      or m["bytes"] != mount["width_px"] * mount["height_px"] * 3
                      or (info is not None and (info["frame"] != m["frame"] or abs(
                          info["k"][0] - mount["intrinsics"]["fx"]) > 1e-6)))
            blank += m["high"] - m["low"] < 8
    if without_info:
        problems.append(f"{without_info} pictures without a CameraInfo of the same stamp")
    if without_tf:
        problems.append(f"{without_tf} pictures without a transform of the same stamp")
    if wrong:
        problems.append(f"{wrong} pictures with a wrong frame, size, encoding or calibration")
    if got["image"] and blank == len(got["image"]):     # the ground alone is one colour
        problems.append(f"all {blank} pictures are of one colour")
    static = {pair for message in got["static"] for pair in message}
    expected_static = {(ros_cameras.MAP_FRAME, ros_cameras.frame(rid, "odom"))}
    for camera in sensor_frames.CAMERAS:
        link = ros_cameras.frame(rid, sensor_frames.link_frame(camera))
        expected_static |= {(ros_cameras.frame(rid, sensor_frames.BASE_FRAME), link),
                            (link, ros_cameras.frame(rid, sensor_frames.optical_frame(camera)))}
    if cams.settings.tf == "full" and not expected_static <= static:
        problems.append(f"/tf_static lacks {sorted(expected_static - static)}")
    exact = [line for line in trace if line["sync"] == ros_cameras.EXACT]
    if len(exact) != len(trace) or not trace:
        problems.append(f"{len(trace) - len(exact)} of {len(trace)} pictures were not joined "
                        f"to the step Isaac named")
    checked = [line for line in trace if "check_deg" in line]
    worst_m = max((line["check_m"] for line in checked), default=None)
    worst_deg = max((line["check_deg"] for line in checked), default=None)
    if not checked:
        problems.append("the renderer's own camera pose was never available for the check")
    elif worst_m > 0.02 or worst_deg > 0.1:
        problems.append(f"the transform differs from the renderer's camera by up to "
                        f"{worst_m:.4f} m and {worst_deg:.3f} deg")
    # While it moves: would the step before or after have fitted as well?  One
    # number for both kinds of error: 1 is 5 mm or 0.02 degrees, far more than
    # the check itself is off by and far less than one step of a moving tractor.
    def off(line, offset=None):
        if offset is None:
            return line["check_m"] / 0.005 + line["check_deg"] / 0.02
        return (line["neighbours_m"].get(offset, 0.0) / 0.005
                + line["neighbours_deg"].get(offset, 0.0) / 0.02)
    moving = [line for line in checked if {-1, 1} <= set(line.get("neighbours_deg") or {})
              and min(off(line, -1), off(line, 1)) > 1.0]
    not_best = [line for line in moving
                if off(line) >= 0.5 * min(off(line, -1), off(line, 1))]
    best = len(moving) - len(not_best)
    turning = [line for line in moving if min(line["neighbours_deg"][-1],
                                              line["neighbours_deg"][1]) > 0.02]
    if len(moving) < 20 or len(turning) < 5:
        problems.append(f"only {len(moving)} pictures were taken while the tractor moved "
                        f"({len(turning)} while it turned): the join to one step is not proved")
    elif not_best:
        problems.append(f"in {len(not_best)} of {len(moving)} pictures taken in motion a "
                        f"neighbouring step fitted about as well as the joined one")
    rates = {camera: (round((len(m) - 1) / max(1e-6, m[-1]["received"] - m[0]["received"]), 2)
                      if len(m) > 1 else 0.0) for camera, m in per_camera.items()}
    for camera, rate in rates.items():
        if not 0.6 * cams.settings.rate_hz <= rate <= 1.4 * cams.settings.rate_hz:
            problems.append(f"the {camera} camera arrived at {rate} Hz, asked {cams.settings.rate_hz:g}")
    lags = [line["lag_steps"] for line in exact if line["lag_steps"] is not None]
    median = lambda values: (sorted(values)[len(values) // 2] if values else None)  # noqa: E731

    def errors(lines, unit, offset=None):
        if offset is None:
            return median([line[f"check_{unit}"] for line in lines])
        return median([line[f"neighbours_{unit}"][offset] for line in lines
                       if offset in line[f"neighbours_{unit}"]])
    document = {
        "schema": "harvest-isaac-ros-cameras-selftest/1",
        "measured_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "isaac": _VERSION, "tractor": rid, "asked_hz": cams.settings.rate_hz,
        "network": cams.network,
        "without_subscriber": {"render_products": idle["render_products"],
                               "pictures_sent": sent_idle["images"]},
        "with_subscriber": {
            "seconds": round(listening_s, 1), "render_products": busy["render_products"],
            "pictures_received": {c: len(m) for c, m in per_camera.items()},
            "received_hz": rates, "camera_info_received": len(got["info"]),
            "transforms_received": len(tf_stamps),
            "pictures_without_camera_info_of_the_same_stamp": int(without_info),
            "pictures_without_transform_of_the_same_stamp": int(without_tf),
            "pictures_of_one_colour": int(blank),       # the plain field: ground alone
            "static_transforms": sorted(f"{a} -> {b}" for a, b in static)},
        "after_the_subscriber_left": {
            "render_products": after["render_products"],
            "pictures_sent_afterwards": sent_after_2 - sent_after_1,
            "linger_s": ros_cameras.LINGER_S},
        "joined_to_a_step": {
            "pictures": len(trace), "by_reference_time": len(exact),
            "steps_behind": {"min": min(lags, default=None), "median": median(lags),
                             "max": max(lags, default=None)}},
        "against_the_renderer": {
            "what": "the optical frame from odom -> base_link at the picture's stamp and the "
                    "fixed camera transforms, against the camera pose of Isaac's CameraParams "
                    "annotator for the same frame",
            "pictures": len(checked), "max_m": worst_m, "max_deg": worst_deg,
            "in_motion": {
                "pictures": len(moving), "of_them_while_turning": len(turning),
                "joined_step_fits_best": best,
                "median_error_of_the_joined_step": {
                    "m": errors(moving, "m"), "deg": errors(turning, "deg")},
                "median_error_one_step_earlier": {
                    "m": errors(moving, "m", -1), "deg": errors(turning, "deg", -1)},
                "median_error_one_step_later": {
                    "m": errors(moving, "m", 1), "deg": errors(turning, "deg", 1)},
                "where_a_neighbour_fitted_about_as_well": not_best[:10]},
            "focal_length_px": {"renderer": next((l["fx_px"] for l in checked if "fx_px" in l), None)}},
        "report_while_listening": report_while_listening,
        "problems": problems,
        "passed": not problems,
    }
    text = json.dumps(document, indent=2, sort_keys=False)
    print(f"{_LOG} self-test-ros-cameras report:\n{text}", flush=True)
    if args.self_test_report:
        try:
            Path(args.self_test_report).write_text(text + "\n", encoding="utf-8")
        except OSError as exc:
            problems.append(f"the report could not be written: {exc}")
    for problem in problems:
        print(f"{_LOG} self-test-ros-cameras FAILED: {problem}", file=sys.stderr, flush=True)
    if problems:
        return 5
    print(f"{_LOG} self-test-ros-cameras ok", flush=True)
    return 0


# --------------------------------------------------------------------------- #
#  Native dataset recording: no ROS, no HARVEST, no network
# --------------------------------------------------------------------------- #
def _record_dataset(simulation_app, world, build_world, args, model, context,
                    tow_states, route_maps) -> int:
    """Drive the seeded scenario in the packaged farm and record the onboard
    cameras with Isaac's own renderer.  PhysX moves the vehicle (and the
    trailer, on its hitch joint); the frames are RTX render products of the
    chassis-parented cameras; the commands are this app's drive controller's.
    """
    import yaml                                             # noqa: PLC0415
    import omni.timeline                                    # noqa: PLC0415
    from harvest_integrations.dataset import scenario as scenarios   # noqa: PLC0415
    from harvest_integrations.dataset.episode_writer import EpisodeWriter  # noqa: PLC0415
    from harvest_integrations.dataset.recorder import RecordingError  # noqa: PLC0415
    from harvest_integrations.farm import profiles          # noqa: PLC0415
    from harvest_integrations.farm.layout import build_layout  # noqa: PLC0415
    from harvest_integrations.simulators.isaac.onboard import RENDERER_ID  # noqa: PLC0415

    repo = _HERE.parents[3]
    cfg = profiles.apply(yaml.safe_load((repo / "config.yaml").read_text(encoding="utf-8")) or {},
                         args.dataset_profile)
    layout, scene = build_layout(cfg), contract.scene_from_config(cfg)
    rid = args.dataset_tractor
    mounts = [m for m in args.dataset_cameras.split(",") if m]
    # The farm this stage is built from is the profile asked for here.
    os.environ["HARVEST_FARM_PROFILE"] = args.dataset_profile
    build_world(scene, contract.scene_fingerprint(scene))
    farm_context, guide, tow_shapes = context()
    robot = world.robots.get(rid)
    if robot is None or not robot.ready or farm_context is None:
        print(f"{_LOG} record-dataset FAILED: tractor {rid} is not driveable in the farm "
              f"({getattr(robot, 'attach_error', 'no such tractor')})", file=sys.stderr, flush=True)
        _shutdown(simulation_app, None, 5)
        return 5
    plan = scenarios.build("orchard_tow", layout, scene, rid, args.dataset_seed)
    if not world.sensors.request(rid, mounts):
        print(f"{_LOG} record-dataset FAILED: cameras unavailable: {world.sensors.problems}",
              file=sys.stderr, flush=True)
        _shutdown(simulation_app, None, 5)
        return 5
    timeline = omni.timeline.get_timeline_interface()
    try:
        writer = EpisodeWriter(
            out=args.record_dataset, mounts=mounts, tractor=rid, profile=args.dataset_profile,
            seed=args.dataset_seed, scenario={"name": plan["name"], "choices": plan["choices"]},
            layout_fingerprint=layout.get("fingerprint"), sensor_cfg=cfg,
            max_frames=args.dataset_max_frames,
            backend={"id": "isaac", "motion_model": "rigid_body_physics",
                     "motion_label": "PhysX articulation, skid-steer wheel drives",
                     "robot_model": model.describe(),
                     "vehicle_scale": world.sensors.stats()["vehicle_scale"],
                     "trailer": "physics (PhysX revolute hitch joint)",
                     "approximations": ["proxy vehicle (boxes and spheres), flat ground",
                                        "skid steering; no steering linkage"]},
            renderer={"id": RENDERER_ID, "available": True, "gpu": True,
                      "kind": "Isaac Sim RTX render products of chassis-parented cameras",
                      "intrinsics_checked": world.sensors.intrinsics_ok},
            control_source={"id": "scripted_goals+isaac_drive_controller",
                            "goals": f"scenario '{plan['name']}' (seeded)",
                            "low_level": "this app's closed-loop drive controller; its speed and "
                                         "yaw-rate commands and the wheel-speed targets are recorded",
                            "human_driver": False, "real_vehicle": False},
            timing={"sim_hz": None, "sample_hz": args.dataset_sample_hz,
                    "clock": "the Kit timeline (simulated seconds)",
                    "measured": "state read from PhysX after the app update of the record's tick",
                    "commanded": "the command applied after the PREVIOUS tick's measurement, i.e. "
                                 "in force during the interval that ended at this state",
                    "sync": "all mounts are read from the same app update: offset 0 s between cameras",
                    "state_image_offset": "NOT MEASURED: a frame is the newest completed render at "
                                          "the time the state is read and may be one or two app "
                                          "updates older than it",
                    "sync_tolerance_s": 0.0})
    except RecordingError as exc:
        print(f"{_LOG} record-dataset FAILED: {exc}", file=sys.stderr, flush=True)
        _shutdown(simulation_app, None, 2)
        return 2
    print(f"{_LOG} record-dataset: {rid}, cameras {mounts}, seed {args.dataset_seed}, "
          f"profile {args.dataset_profile} -> {writer.target}", flush=True)
    for _ in range(30):                                   # let the render products warm up
        simulation_app.update()
    tick, termination, next_sample, trailer_block = 0, None, 0.0, None
    t0 = timeline.get_current_time()
    period = 1.0 / max(0.1, args.dataset_sample_hz)
    radius = model.wheel_radius
    only = [name for name in args.dataset_phases.split(",") if name]
    for phase in plan["phases"]:
        if only and phase["name"] not in only:
            continue
        goal = phase["goal"]
        entry = {"name": phase["name"], "start_tick": tick + 1, "goal": goal["target"],
                 "implement": goal.get("implement"), "outcome": None}
        writer.phases.append(entry)
        guide.clear(rid)
        deadline = timeline.get_current_time() + phase["timeout_s"]
        settled = 0
        while simulation_app.is_running():
            last = robot.last_command
            simulation_app.update()
            tick += 1
            now = timeline.get_current_time() - t0
            robot.measure()
            target = (float(goal["target"][0]), float(goal["target"][1]))
            distance = math.hypot(target[0] - robot.pose[0], target[1] - robot.pose[1])
            arrive = float(goal.get("work_radius_m", 2.0))
            drive_target, arrival = guide.next_point(rid, robot.pose, target, arrive, others=[])
            drive_target, arrival, tow_kwargs, trailer_block = _tow_step(
                world, tow_states, rid, robot, goal, drive_target, arrival, farm_context,
                route_maps, tow_shapes)
            if now >= next_sample:
                next_sample = now + period
                attached = bool(trailer_block and trailer_block.get("attachment") == "attached")
                yaw_cmd = math.radians(last.yaw_rate_dps)
                measured = {
                    "pose_m": [round(robot.pose[0], 3), round(robot.pose[1], 3)],
                    "heading_deg": round(robot.heading_deg, 2), "speed_mps": round(robot.speed_mps, 3),
                    "yaw_rate_dps": (round(robot.yaw_rate_dps, 2) if robot.yaw_rate_dps is not None else None),
                    "moving": robot.speed_mps > _STOPPED_MPS,
                    "hitch_angle_deg": trailer_block.get("hitch_angle_deg") if attached else None,
                    "trailer_yaw_deg": trailer_block.get("yaw_deg") if attached else None,
                    "trailer_attachment": (trailer_block or {}).get("attachment", "none"),
                    "trailer_source": "physics" if attached else None,
                    "blocked": bool(trailer_block and trailer_block.get("reason")),
                    "blocked_reason": (trailer_block or {}).get("reason"),
                    "battery_soc_pct": None, "pitch_roll_deg": None}
                commanded = {
                    "goal_xy_m": goal["target"], "activity": goal["activity"],
                    "implement": goal.get("implement"),
                    "forward_speed_mps": round(last.linear_mps, 4), "yaw_rate_rps": round(yaw_cmd, 4),
                    "wheel_speed_left_rps": round((last.linear_mps - yaw_cmd * model.track / 2) / radius, 4),
                    "wheel_speed_right_rps": round((last.linear_mps + yaw_cmd * model.track / 2) / radius, 4),
                    "steering_angle_deg": None}
                route = guide.route(rid) or {}
                writer.add(tick=tick, sim_time_s=now, phase=phase["name"], task_id=goal.get("task_id"),
                           measured=measured, commanded=commanded, images=world.sensors.frames(),
                           derived={"distance_to_goal_m": round(distance, 2),
                                    "curvature_1pm": (round(math.radians(robot.yaw_rate_dps) / robot.speed_mps, 5)
                                                      if robot.yaw_rate_dps is not None and robot.speed_mps >= 0.2 else None)},
                           privileged={"planned_route": route.get("points"),
                                       "note": "not visible to any camera; never a model input"})
                if writer.samples % 50 == 0:
                    print(f"{_LOG}   {phase['name']}: t={now:.0f} s, {writer.seq} frames, "
                          f"{distance:.1f} m to go", flush=True)
            robot.drive_towards(drive_target, arrival_radius_m=arrival,
                                **{"speed_mps": args.speed, **tow_kwargs})
            settled = settled + 1 if (distance <= arrive and robot.speed_mps <= _STOPPED_MPS) else 0
            if settled >= 30:
                entry["outcome"] = "reached"
                break
            if trailer_block and trailer_block.get("reason"):
                entry["outcome"] = termination = f"blocked:{trailer_block['reason']}"
                break
            if timeline.get_current_time() >= deadline:
                entry["outcome"] = termination = "phase_timeout"
                break
            if now >= args.dataset_max_seconds:
                entry["outcome"] = termination = "max_seconds"
                break
            if writer.full:
                entry["outcome"] = termination = writer.full
                break
        entry["end_tick"] = tick
        if termination or not simulation_app.is_running():
            break
    unit = world.trailers.get(rid)
    doc = writer.close(termination or "scenario_completed", {
        "sim_seconds": round(timeline.get_current_time() - t0, 3),
        "engine_health": {"onboard": world.sensors.stats(),
                          "max_hitch_angle_deg": round(unit.max_angle_deg, 2) if unit else None,
                          "max_hitch_separation_m": round(unit.max_separation_m, 4) if unit else None}})
    world.sensors.release()
    print(f"{_LOG} record-dataset: {doc['counts']['frames']} frames, {doc['bytes'] / 1e6:.1f} MB, "
          f"{doc['sim_seconds']} s simulated in {doc['wall_seconds']} s; phases "
          + ", ".join(f"{p['name']}={p['outcome']}" for p in doc["phases"])
          + f"; ended {doc['termination_reason']}; hitch max "
          f"{doc['engine_health']['max_hitch_angle_deg']} deg, separation "
          f"{doc['engine_health']['max_hitch_separation_m']} m", flush=True)
    print(f"{_LOG} record-dataset ok -> {doc['path']}", flush=True)
    _shutdown(simulation_app, None)
    return 0


# --------------------------------------------------------------------------- #
#  Physics self-test: no ROS, no HARVEST, no network
# --------------------------------------------------------------------------- #
def _camera_matrix():
    """The spectator camera prim's authored transform, as 16 floats."""
    import omni.usd                                          # noqa: PLC0415
    from pxr import UsdGeom                                  # noqa: PLC0415

    from harvest_integrations.simulators.isaac import streaming  # noqa: PLC0415

    prim = omni.usd.get_context().get_stage().GetPrimAtPath(streaming.SPECTATOR_CAMERA)
    matrix = UsdGeom.Xformable(prim).GetOrderedXformOps()[0].Get()
    return tuple(float(matrix[r][c]) for r in range(4) for c in range(4))


def _camera_send(director, command, operation):
    """Put one operation in the director's mailbox exactly as the host
    controller does (visualization.camera.merge_command + an atomic replace)."""
    import json as _json                                     # noqa: PLC0415

    from harvest_integrations.simulators.isaac import camera_control  # noqa: PLC0415
    from harvest_integrations.visualization import camera as rig      # noqa: PLC0415

    session = director._session_id()
    checked = rig.validate_operation({"session_id": session, **operation})
    checked.pop("session_id")
    command = rig.merge_command(command, checked, (command or {}).get("id", 0) + 1,
                                "selftest")
    path = director.directory / camera_control.COMMAND_FILE
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(_json.dumps({"session_id": session, "command": command}))
    os.replace(tmp, path)
    return command


def _self_test_drive(simulation_app, app_utils, world, build_world, args,
                     model, preview=None, camera=None) -> int:
    """Build a one-tractor scene locally and prove the vehicle DRIVES.

    This is the test that would have caught every way a wheeled articulation can
    look fine and not move: wheels spinning without traction, a drive that is
    position- not velocity-controlled, a units error between rad/s and deg/s, a
    joint whose axis is wrong.  It reports MEASURED displacement and speed, and
    fails if the tractor did not get appreciably closer to its target.
    """
    # A LONG DRIVE WITH THE TARGET BEHIND THE VEHICLE, deliberately: the short
    # forward hop this test used to do passed while the controller was unable to
    # turn at speed, and on the live farm the tractors then arced away from their
    # tasks and one drove off the field.  The vehicle spawns pointing at the
    # charging area and is sent 300 m the other way, so it must pivot, cross the
    # field and stop.
    scene = {
        "field": {"width": 400.0, "height": 400.0},
        "entities": [
            {"id": "tractor_selftest", "kind": "tractor", "home": [70.0, 50.0]},
            {"id": "charger_selftest", "kind": "charger", "pose": [40.0, 40.0]},
            {"id": "task_selftest", "kind": "charger", "pose": [330.0, 260.0]},
        ],
    }
    build_world(scene, "selftest")
    robot = world.robots["tractor_selftest"]
    if not robot.ready:
        print(f"{_LOG} self-test-drive FAILED: articulation not bound: "
              f"{robot.attach_error}", file=sys.stderr, flush=True)
        _shutdown(simulation_app, preview, 5)
        return 5

    target = tuple(world.charger_pose("task_selftest") or (330.0, 260.0))
    robot.measure()
    start_pose = robot.pose
    start_distance = math.hypot(target[0] - start_pose[0],
                                target[1] - start_pose[1])
    print(f"{_LOG} self-test-drive: {model.id} at {start_pose} -> {target} "
          f"({start_distance:.1f} m), {robot.articulation.num_dofs} DOFs "
          f"{robot.articulation.dof_names}", flush=True)

    # ---- where IS the vehicle, actually? -----------------------------------
    # The chassis HEIGHT answers the question that the drive numbers alone
    # cannot: this vehicle is authored with its hull centre at
    # ground_clearance + height/2, so if the wheels are carrying it the root
    # stays at that height, and if the hull has settled onto the field it drops
    # to height/2 with the wheels turning in the air.  Measured before the
    # chassis was restructured: exactly the latter.
    #
    # READ FROM THE ARTICULATION ITSELF, and nothing else is wrapped.  Two
    # earlier versions of this check broke the very thing they measured: adding a
    # rigid body to a PLAYING stage, and wrapping articulation links in a
    # separate RigidPrim view, each invalidated the PhysX tensor views so every
    # read and every drive command failed with "Failed to get ... from backend".
    # If it is part of an articulation, ask the articulation.
    authored_hull_z = (float(model.body.get("ground_clearance_m", 0.22))
                       + float(model.body.get("height_m", 1.0)) / 2.0)
    print(f"{_LOG} chassis height authored at {authored_hull_z:.2f} m "
          f"(hull alone would rest at "
          f"{float(model.body.get('height_m', 1.0)) / 2.0:.2f} m)", flush=True)
    # A WINDOW INTO THE DRIVE, because "the tractor did not move" has half a
    # dozen possible causes that look identical from outside: a fixed-base
    # articulation, a joint axis in the wrong direction, a position drive where a
    # velocity drive was meant, a rad/s vs deg/s units error, wheels not touching
    # the ground, or torque saturation.  Each of those shows a different
    # signature in these four numbers.
    def _drive_report(tag: str) -> None:
        try:
            targets = robot.articulation.get_dof_velocity_targets().numpy()[0]
            actual = robot.articulation.get_dof_velocities().numpy()[0]
            linear, angular = robot.articulation.get_velocities()
            root_z = float(robot.articulation.get_world_poses()[0].numpy()[0][2])
            print(f"{_LOG}   {tag}: z={root_z:.3f} cmd={robot.last_command.reason} "
                  f"v={robot.last_command.linear_mps:.2f} m/s "
                  f"yaw={robot.last_command.yaw_rate_dps:.1f} deg/s | "
                  f"dof targets={[round(float(t), 2) for t in targets]} "
                  f"dof actual={[round(float(a), 2) for a in actual]} | "
                  f"body linear={[round(float(x), 2) for x in linear.numpy()[0]]} "
                  f"angular={[round(float(x), 2) for x in angular.numpy()[0]]}",
                  flush=True)
        except Exception as exc:                             # noqa: BLE001
            print(f"{_LOG}   {tag}: could not read DOF state: {exc}", flush=True)
        if robot.attach_error:
            print(f"{_LOG}   {tag}: error: {robot.attach_error}", flush=True)

    print(f"{_LOG} links={robot.articulation.num_links} "
          f"{robot.articulation.link_names} joints={robot.articulation.num_joints}",
          flush=True)

    # Long enough for 300 m at a believable field speed, plus the pivot.
    started_at = time.time()
    deadline = started_at + 180.0
    top_speed = 0.0
    report_at = started_at + 2.0
    updates = 0
    # ---- the Live Farm camera, through its real mailbox ---------------------
    camera_original = _camera_matrix() if camera is not None else None
    camera_command = None
    camera_follow_at = started_at + 3.0
    camera_followed = None
    while time.time() < deadline:
        simulation_app.update()
        updates += 1
        if camera is not None:
            camera.tick(world)
            if camera_follow_at and time.time() >= camera_follow_at:
                camera_follow_at = 0.0
                camera_command = _camera_send(camera, camera_command, {
                    "preset": "follow_tractor", "target_id": "tractor_selftest"})
                camera_command = _camera_send(camera, camera_command, {"zoom": 0.85})
            if camera.state.preset == "follow_tractor":
                camera_followed = (_camera_matrix()[12:15], tuple(robot.pose))
        if preview is not None:
            preview.tick()
        robot.measure()
        top_speed = max(top_speed, robot.speed_mps)
        robot.drive_towards(target, arrival_radius_m=args.dock_radius,
                            speed_mps=args.speed)
        remaining = math.hypot(target[0] - robot.pose[0],
                               target[1] - robot.pose[1])
        if time.time() >= report_at:
            _drive_report(f"t+{time.time() - started_at:.0f}s")
            report_at = time.time() + 10.0
        if remaining <= args.dock_radius:
            break
    loop_seconds = max(1e-6, time.time() - started_at)
    # The simulation step rate with whatever was running alongside it -- the
    # number to compare between a run with the preview and one without.
    print(f"{_LOG} loop rate: {updates / loop_seconds:.1f} updates/s over "
          f"{loop_seconds:.0f}s (browser preview "
          f"{'ON' if preview is not None else 'off'}, camera "
          f"{'FOLLOWING' if camera is not None else 'fixed'})", flush=True)
    camera_ok = True
    if camera is not None:
        def _spin(seconds: float) -> None:
            until = time.time() + seconds
            while time.time() < until:
                simulation_app.update()
                camera.tick(world)
                if preview is not None:
                    preview.tick()
        problems = []
        if camera_followed is None:
            problems.append("the follow command was never applied")
        else:
            eye, pose = camera_followed
            gap = math.hypot(eye[0] - pose[0], eye[1] - pose[1])
            print(f"{_LOG} camera: following -- eye {tuple(round(v, 1) for v in eye)} "
                  f"is {gap:.1f} m (horizontally) from the tractor at "
                  f"{tuple(round(v, 1) for v in pose)}; zoom {camera.state.zoom}",
                  flush=True)
            if gap > 40.0 or camera.state.zoom != 0.85:
                problems.append("the camera was not following the tractor")
        for operation in ({"preset": "top_down"}, {"yaw": 30.0}, {"pitch": 20.0}):
            camera_command = _camera_send(camera, camera_command, operation)
        _spin(1.0)
        top = _camera_matrix()
        print(f"{_LOG} camera: top-down + orbit + tilt applied -- state "
              f"{camera.state.to_dict()}", flush=True)
        if top == camera_original:
            problems.append("the camera prim did not move for top_down")
        camera_command = _camera_send(camera, camera_command, {"preset": "whole_farm"})
        _spin(1.0)
        restored = _camera_matrix()
        exact = restored == camera_original
        print(f"{_LOG} camera: reset -- transform "
              f"{'IDENTICAL to the original (all 16 values)' if exact else 'DIFFERS from the original'}; "
              f"applied {camera.operations_applied} command(s), refused "
              f"{camera.operations_refused}", flush=True)
        if not exact:
            problems.append("Reset view did not restore the original transform exactly")
        camera_ok = not problems
        for problem in problems:
            print(f"{_LOG} self-test-camera FAILED: {problem}", file=sys.stderr,
                  flush=True)
        if camera_ok:
            print(f"{_LOG} self-test-camera ok", flush=True)
    preview_ok = True
    if preview is not None:
        # Hold the final view for a moment so the last frames are of the parked
        # tractor, then judge the preview on what it actually published.
        hold_until = time.time() + 3.0
        while time.time() < hold_until:
            simulation_app.update()
            preview.tick()
        preview_ok = _report_preview(preview)
    robot.measure()
    remaining = math.hypot(target[0] - robot.pose[0], target[1] - robot.pose[1])
    travelled = math.hypot(robot.pose[0] - start_pose[0],
                           robot.pose[1] - start_pose[1])
    print(f"{_LOG} self-test-drive: pose {tuple(round(p, 2) for p in robot.pose)} "
          f"heading {robot.heading_deg:.0f} deg, travelled {travelled:.1f} m, "
          f"{remaining:.1f} m to go, top speed {top_speed:.2f} m/s", flush=True)
    docked = remaining <= args.dock_radius
    if docked and not camera_ok:
        _shutdown(simulation_app, preview, 5)
        return 5
    if docked and not preview_ok:
        print(f"{_LOG} self-test-preview FAILED: the tractor drove, but the "
              f"browser preview did not publish usable frames (see above)",
              file=sys.stderr, flush=True)
        _shutdown(simulation_app, preview, 5)
        return 5
    if docked:
        print(f"{_LOG} self-test-drive ok -- physically docked", flush=True)
        if preview is not None:
            print(f"{_LOG} self-test-preview ok", flush=True)
    elif travelled > 2.0:
        print(f"{_LOG} self-test-drive INCOMPLETE -- moved {travelled:.0f} m "
              f"under physics but did not reach the target, {remaining:.0f} m "
              f"short.  The controller is not converging.", file=sys.stderr,
              flush=True)
        _shutdown(simulation_app, preview, 5)
        return 5
    else:
        print(f"{_LOG} self-test-drive FAILED: the tractor did not move "
              f"({travelled:.2f} m)", file=sys.stderr, flush=True)
        _shutdown(simulation_app, preview, 5)
        return 5
    _shutdown(simulation_app, preview)
    return 0


def _shutdown(simulation_app, preview, code: int = 0) -> None:
    """Close the preview, THEN Kit.  In that order because ``SimulationApp.close``
    ends the process (measured: a ``finally`` after it never ran, and the
    preview directory was left claiming a running producer)."""
    if preview is not None:
        preview.close()
    _close(simulation_app, code)


def _close(simulation_app, code: int = 0) -> None:
    """End Kit and the process with this exit status.

    ``SimulationApp.close`` does not return: its fast shutdown ends the process
    by itself, and with status 0 unless it is told another one.  Measured: a
    self-test that printed FAILED and then returned 5 exited with 0.
    """
    if not code:
        simulation_app.close()
        return
    try:
        simulation_app.close(exit_code=code)
    except TypeError:                       # an Isaac Sim whose close() takes no status
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(code)


def _report_preview(preview) -> bool:
    """Print what the preview measured; True when it really published frames.

    Judged on the FILE a dashboard would read, not on the producer's own
    counters: the frame is read back, validated and decoded.
    """
    from harvest_integrations.visualization import frames         # noqa: PLC0415

    stats = preview.stats()
    print(f"{_LOG} preview: state {stats['state']}"
          f"{' (' + stats['reason'] + ')' if stats.get('reason') else ''}, "
          f"{stats['captures_delivered']}/{stats['captures_requested']} captures "
          f"delivered, {stats['frames_published']} frames published, "
          f"{stats['frames_dropped']} superseded, "
          f"{stats['measured_fps']:g} fps measured (target "
          f"{stats['target_fps']:g}), last encode+write {stats['encode_ms']:.1f} ms",
          flush=True)
    path = preview.publisher.directory / frames.FRAME_FILE
    try:
        frame = frames.unpack_frame(path.read_bytes())
        from PIL import Image                                      # noqa: PLC0415
        import io                                                  # noqa: PLC0415
        image = Image.open(io.BytesIO(frame.jpeg)).convert("RGB")
        extrema = image.getextrema()
    except Exception as exc:                                       # noqa: BLE001
        print(f"{_LOG} preview: no readable frame was published: "
              f"{type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
        return False
    age = time.time() - frame.captured_unix
    blank = all(low == high for low, high in extrema)
    print(f"{_LOG} preview: published frame {frame.sequence} is "
          f"{frame.width}x{frame.height}, {len(frame.jpeg)} bytes, "
          f"{age:.2f}s old, channel ranges {extrema}", flush=True)
    return (stats["frames_published"] >= 5 and not blank
            and age <= 5.0 and stats["measured_fps"] >= 0.5 * stats["target_fps"])


if __name__ == "__main__":
    sys.exit(main())
