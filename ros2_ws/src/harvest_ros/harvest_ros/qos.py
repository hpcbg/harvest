"""
QoS profiles for the HARVEST bridge, built in code and passed explicitly to
every publisher/subscription (TEMPO ``tempo_bringup.qos`` pattern -- no XML
profile file that nothing loads).

* ``state_qos``     -- RELIABLE + TRANSIENT_LOCAL, depth 1: late joiners
  (dashboards, loggers) immediately receive the current snapshot/ack/tariff,
  and the plain numbers.  Those were BEST_EFFORT + VOLATILE in earlier releases.
  Every subscriber that was matched then still is, and Orion-LD needs it: its
  reader copies the QoS of the FIRST publisher it finds on a topic and keeps it
  until the broker restarts.  Whoever offers less after that is not heard, so
  the mapped topics offer the most there is.
* ``telemetry_qos`` -- BEST_EFFORT + VOLATILE, depth 5: for a subscriber that
  only wants the next value.  It asks for the least and is matched by everybody.
* ``measurement_qos`` -- RELIABLE + VOLATILE, depth 10: the per-tractor
  measurements.  A subscriber may ask for either reliability and is matched; a
  best-effort writer would silently deliver NOTHING to a default (reliable)
  reader such as RViz2 or robot_localization.  Bounded: ten samples are two
  seconds, and old ones are dropped, never waited for.
* ``mapped_qos``    -- RELIABLE + TRANSIENT_LOCAL, bounded: the documents that
  Orion-LD takes in over DDS.  The writer keeps the newest ones and hands them
  to a broker that comes back, so an outage shorter than ``depth`` messages
  loses nothing; what is older is lost, and its number is missing afterwards.
* ``command_qos``   -- RELIABLE, depth 10: commands must not be dropped.
  Unlike TEMPO's sub-second control loop, HARVEST decisions run at
  minutes-scale, so no Deadline/Liveliness watchdog is imposed here; loss of
  the bridge is detected by the snapshot topic going stale.
"""
from rclpy.qos import (
    DurabilityPolicy,
    HistoryPolicy,
    QoSProfile,
    ReliabilityPolicy,
)


def state_qos() -> QoSProfile:
    return QoSProfile(
        reliability=ReliabilityPolicy.RELIABLE,
        durability=DurabilityPolicy.TRANSIENT_LOCAL,
        history=HistoryPolicy.KEEP_LAST,
        depth=1,
    )


def telemetry_qos() -> QoSProfile:
    return QoSProfile(
        reliability=ReliabilityPolicy.BEST_EFFORT,
        durability=DurabilityPolicy.VOLATILE,
        history=HistoryPolicy.KEEP_LAST,
        depth=5,
    )


def measurement_qos() -> QoSProfile:
    return QoSProfile(
        reliability=ReliabilityPolicy.RELIABLE,
        durability=DurabilityPolicy.VOLATILE,
        history=HistoryPolicy.KEEP_LAST,
        depth=10,
    )


def mapped_qos(depth: int) -> QoSProfile:
    return QoSProfile(
        reliability=ReliabilityPolicy.RELIABLE,
        durability=DurabilityPolicy.TRANSIENT_LOCAL,
        history=HistoryPolicy.KEEP_LAST,
        depth=depth,
    )


def command_qos() -> QoSProfile:
    return QoSProfile(
        reliability=ReliabilityPolicy.RELIABLE,
        durability=DurabilityPolicy.VOLATILE,
        history=HistoryPolicy.KEEP_LAST,
        depth=10,
    )
