"""Launch the HARVEST fleet bridge, the telemetry and, for Isaac Sim, its bridge.

    # beside Orion-LD, on the project's own Docker network
    ros2 launch harvest_ros bridge.launch.py accept_commands:=false \
        harvest_url:=http://harvest:8765
    # beside Isaac Sim, on the host's network: the simulator's channel only
    ros2 launch harvest_ros bridge.launch.py isaac_bridge:=true \
        observations:=false telemetry:=false probe:=false \
        harvest_url:=http://127.0.0.1:8765

Every topic has one publisher.  Two launches that can hear each other in the same
ROS domain would publish topics twice: run one there.

A node that crashes is started again after two seconds.  It counts its messages
from 1 under a new stream name, so the history can tell the two apart.
"""
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


AGAIN = {"respawn": True, "respawn_delay": 2.0}


def generate_launch_description() -> LaunchDescription:
    def argument(name: str, default: str, description: str) -> DeclareLaunchArgument:
        return DeclareLaunchArgument(name, default_value=default, description=description)

    def typed(name: str, kind: type) -> ParameterValue:
        # LaunchConfigurations substitute to strings; force the type.
        return ParameterValue(LaunchConfiguration(name), value_type=kind)

    def optional(executable: str, name: str, switch: str) -> Node:
        return Node(package="harvest_ros", executable=executable, name=name, output="screen",
                    condition=IfCondition(LaunchConfiguration(switch)), **AGAIN,
                    parameters=[{"harvest_url": LaunchConfiguration("harvest_url")}])

    return LaunchDescription([
        argument("harvest_url", "http://127.0.0.1:8765", "Base URL of the HARVEST fleet API"),
        argument("poll_period_s", "1.0", "Snapshot poll period in seconds"),
        argument("isaac_bridge", "false", "Also start the Isaac Sim bridge node"),
        argument("accept_commands", "true",
                 "false = read-only: do not subscribe to /harvest/fleet/command"),
        argument("observations", "true",
                 "Publish the numbered documents Orion-LD takes in over DDS"),
        argument("telemetry", "true", "Publish per-tractor measurements"),
        argument("probe", "true", "Subscribe in a separate process and report what arrives"),
        optional("isaac_bridge", "harvest_isaac_bridge", "isaac_bridge"),
        optional("telemetry", "harvest_telemetry", "telemetry"),
        optional("probe", "harvest_ros_probe", "probe"),
        Node(
            package="harvest_ros",
            executable="fleet_bridge",
            name="harvest_fleet_bridge",
            output="screen",
            **AGAIN,
            parameters=[{
                "harvest_url": LaunchConfiguration("harvest_url"),
                "poll_period_s": typed("poll_period_s", float),
                "accept_commands": typed("accept_commands", bool),
                "observations": typed("observations", bool),
            }],
        ),
    ])
