"""
Canonical HARVEST ROS 2 topic contract (TEMPO ``tempo_bringup.topics`` pattern:
one module owns every name, everyone imports it, nothing is stringly typed
twice).

Rich objects travel as versioned JSON in ``std_msgs/String`` -- the same
``harvest-fleet/1.0`` schema served by ``GET /api/fleet/snapshot`` -- so the
ROS view, the HTTP API and the FIWARE entities can never drift apart.  Scalar
KPI topics are provided alongside for plotting/rqt convenience.

Per-tractor measurements use the standard ROS message types, one topic per
signal under ``/harvest/tractors/<id>/`` (see ``PER_TRACTOR``).

The topics that Orion-LD receives over DDS and turns into NGSI-LD attributes are
listed in ``harvest_integrations/dds/manifest.py``, with their entities: the
scalars here, the numbered ``.../observation`` documents that repeat them with
source, time and farm day, ``/harvest/farm/run`` and ``/harvest/farm/event``, and
``.../sensors``, which DESCRIBES the streams of ``PER_TRACTOR`` and
``CAMERA_TOPICS``.  Those streams themselves stay on ROS 2.

Single-writer discipline: every topic has one owner.  The fleet bridge
(``harvest_fleet_bridge``) owns the fleet, grid, farm, ``soc_pct`` and
``observation`` topics, the telemetry node (``harvest_telemetry``) the other
per-tractor topics and the transforms of its frames.  The camera topics
(``CAMERA_TOPICS``) belong to the simulator that renders them: Isaac Sim's own
node (``simulators/isaac/ros_cameras.py``), which also sends the transforms of
the camera frames.  FLEET_COMMAND belongs to decision/operator nodes; a bridge
started read-only does not even subscribe to it.
"""
import re

# Fleet-wide JSON snapshot (schema harvest-fleet/1.0), latched.
FLEET_SNAPSHOT = "/harvest/fleet/snapshot"

# Inbound: JSON command batches {"commands": [{type, target_id, value}]}.
FLEET_COMMAND = "/harvest/fleet/command"

# Outbound: JSON acks for each command batch, latched.
FLEET_ACK = "/harvest/fleet/ack"

# Scalar KPI telemetry (std_msgs/Float32).
GRID_DRAW_KW = "/harvest/grid/draw_kw"
GRID_PV_KW = "/harvest/grid/pv_kw"
GRID_PRICE = "/harvest/grid/price_eur_per_kwh"

# Latched String: current tariff period name (valle | llano | punta).
GRID_TARIFF = "/harvest/grid/tariff"

# Simulation channel (optional Isaac Sim / stub layer).  JSON, schema
# harvest-sim/1.0.  These strings are also defined in
# harvest_integrations/simulators/isaac/contract.py -- the simulator side
# cannot import this colcon package -- and tests/test_isaac_contract.py
# asserts the two stay identical.  SIM_COMMAND is written by the Isaac
# bridge; SIM_TELEMETRY by the simulator (Isaac or the isaac-demo stub).
SIM_COMMAND = "/harvest/sim/command"
SIM_TELEMETRY = "/harvest/sim/telemetry"


def tractor_soc(tractor_id: str) -> str:
    """Per-tractor SoC telemetry topic (std_msgs/Float32)."""
    return tractor(tractor_id, "soc_pct")


# --------------------------------------------------------------------------- #
#  Per-tractor measurements (harvest_telemetry)
# --------------------------------------------------------------------------- #
#: suffix -> (message type, expected rate in Hz or None for "on change",
#: where the time stamp comes from, what it holds).
PER_TRACTOR = {
    "odom": ("nav_msgs/msg/Odometry", 5.0, "the engine's step (state_ts)",
             "Pose in <id>/odom and velocity in <id>/base_link"),
    "battery_state": ("sensor_msgs/msg/BatteryState", 1.0, "the device read (observed)",
                      "Reported charge, 0 to 1; what is not measured is NaN"),
    "joint_states": ("sensor_msgs/msg/JointState", 5.0, "the engine's step (trailer.ts)",
                     "Trailer hitch and wheels, only while a trailer is coupled"),
    "path": ("nav_msgs/msg/Path", None, "when the plan was first seen",
             "The planned route in map; empty when there is none"),
    "diagnostics": ("diagnostic_msgs/msg/DiagnosticArray", 1.0, "when it was judged",
                    "Validity of each source, missed samples, state of the cameras"),
}
#: suffix -> (the frame a message is given in, the frame it describes).
FRAMES = {"odom": ("odom", "base_link"), "battery_state": ("base_link", None),
          "path": ("map", None)}
#: The onboard cameras.  NOT published by this package: a picture comes from the
#: engine that renders it.  Isaac Sim sends these from its own ROS 2 node, on
#: demand (``harvest_integrations/simulators/isaac/ros_cameras.py`` builds the
#: same names; tests/test_isaac_ros_cameras.py holds the two together).  The CPU
#: engines render nothing and publish none.  The telemetry node DESCRIBES them
#: from what the running engine reports, and a picture of the browser view would
#: not be a sensor reading.
CAMERA_TOPICS = {
    "camera/front/image_raw": "sensor_msgs/msg/Image",
    "camera/front/camera_info": "sensor_msgs/msg/CameraInfo",
    "camera/rear/image_raw": "sensor_msgs/msg/Image",
    "camera/rear/camera_info": "sensor_msgs/msg/CameraInfo",
}

#: The world frame: metres, x east, y north, z up, origin at the farm's
#: south-west corner.  Shared by all tractors.
MAP_FRAME = "map"


def safe_name(identifier: str) -> str:
    """A device id as a legal ROS name (usual ids are left as they are)."""
    name = re.sub(r"[^A-Za-z0-9_]", "_", str(identifier)) or "unnamed"
    return name if not name[0].isdigit() else f"t_{name}"


def tractor(tractor_id: str, suffix: str) -> str:
    return f"/harvest/tractors/{safe_name(tractor_id)}/{suffix}"


def frame(tractor_id: str, name: str) -> str:
    """A globally unique frame id: ``tractor_1/base_link``."""
    return f"{safe_name(tractor_id)}/{name}"
