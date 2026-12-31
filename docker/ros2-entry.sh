#!/usr/bin/env bash
# Builds HARVEST's ROS 2 package and runs a command with it.
#
# The workspace is built out of tree, in the container's /tmp: the repository
# that is mounted at /harvest never collects build output, and may be mounted
# read-only.
set -eo pipefail                                  # the setup scripts need unset variables

source "${VULCANEXUS_HOME:-/opt/vulcanexus/jazzy}/setup.bash"
cd /harvest/ros2_ws
colcon --log-base /tmp/ros_log build --symlink-install \
  --build-base /tmp/ros_build --install-base /tmp/ros_install --base-paths src
source /tmp/ros_install/setup.bash
exec "$@"
