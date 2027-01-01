#!/usr/bin/env bash
# ----------------------------------------------------------------------------
# HARVEST — one-command startup (WISEPACK-style launcher)
#
#   ./run_harvest_dashboard.sh
#
# That is the whole startup.  Open the URL it prints: the dashboard opens on
# the Live Farm tab with a "Start simulation" button.  Nothing heavy has been
# started — Isaac Sim is NOT running, no GPU memory is in use and the farm day
# has not begun — so Operations, ROI and Diagnostics are usable at once, on a
# machine with or without a GPU.  Clicking Start simulation asks a small host
# controller (started here, unprivileged, as you) to launch Isaac Sim; the page
# shows each startup stage and then the live farm camera, with camera controls.
# Running this script again never starts or restarts the simulator.
#
#   ./run_harvest_dashboard.sh [mode]     explicit modes, for automation and
#                                         compatibility (not needed day to day)
#
# Modes (cumulative — each adds services to the previous one):
#   dashboard  [DEFAULT] devices + FIWARE + the host controller, with the
#              simulator left STOPPED until someone clicks Start simulation.
#              HARVEST's ROS 2 node starts with it when its image is already on
#              this computer (HARVEST_ROS below); Orion-LD takes its topics in
#              over DDS.  Without it FIWARE and Analytics work from the HTTP
#              mirror.  Published on this
#              computer only (127.0.0.1) so that "whoever can open the page" is
#              a user of this machine; see HARVEST_BIND_ADDRESS below.
#   lite       Run server.py directly on the host (no Docker; uses .venv if
#              present).  Exactly the pre-integration HARVEST experience.
#   core       Dashboard/API in Docker, reference-sim fleet backend.
#   devices    + farm-device simulator; fleet backend switches to real
#              Modbus TCP / OPC-UA clients talking to it.
#   fiware     + Orion-LD context broker, MongoDB, the NGSI-LD sync daemon and
#              the history collector behind the Analytics tab.
#              (the default before the dashboard mode existed; ask for it by
#              name where a script relied on that)
#   full       + HARVEST's ROS 2 node (Vulcanexus Jazzy, on the stack's own
#              network), which here also takes fleet commands from ROS 2.
#   isaac      the dashboard mode's services, AND Isaac Sim started at once
#              (through the same host controller the Start button uses), with
#              the dashboard published on all interfaces as before — see
#              harvest_integrations/simulators/isaac/README.md.
#              Watch it in ANY BROWSER: open the dashboard and choose the
#              Live Farm tab — the farm camera is relayed as a read-only MJPEG
#              preview, on by default (HARVEST_ISAAC_PREVIEW=0 switches it off).
#              Or, independently, watch it over WebRTC with NVIDIA's native
#              client (the WISEPACK-proven recipe):
#                HARVEST_ISAAC_VIEW_MODE=webrtc \\
#                HARVEST_ISAAC_STREAMING=1 \\
#                HARVEST_ISAAC_HEADLESS=1 \\
#                ./run_harvest_dashboard.sh isaac
#              then open the NVIDIA Isaac Sim WebRTC Streaming Client on the
#              URL this script prints.  HARVEST_ISAAC_AUTOSTART=0 keeps the
#              stack-only behaviour and leaves Isaac for you to start.
#   isaac-demo isaac + a GPU-free stand-in for the simulator (the same sync
#              core Isaac uses), so the full HARVEST->ROS 2->simulator loop
#              runs end-to-end without Isaac installed.
#
# Real ZETRABOT telemetry replay (inbound data; control paths are unchanged):
#   ./run_harvest_dashboard.sh replay --file telemetry/telemetria_mision_63.csv \
#                                     [--speed 20] [--max-gap 30] [--loop] \
#                                     [--start <iso>] [--end <iso>] [--stack <mode>]
#              Replays the Zetrack CSV export on its original timestamps
#              through the generic TelemetrySource seam.  Runs in `lite` mode
#              (host, no Docker) unless --stack names one of the modes above,
#              e.g. --stack fiware to see the TractorTelemetry NGSI-LD mirror.
#              The Diagnostics tab shows the "Real telemetry" panel; the
#              replayed tractor appears as zetrabot_<id> in the fleet API.
#              Same thing via environment for any mode:
#                HARVEST_TELEMETRY_SOURCE=csv HARVEST_TELEMETRY_FILE=<csv> \
#                HARVEST_TELEMETRY_SPEED=20 ./run_harvest_dashboard.sh fiware
#
# Management:
#   ./run_harvest_dashboard.sh stop      Stop and remove the whole stack
#   ./run_harvest_dashboard.sh clean     stop + delete the broker database
#                                        (mirrored NGSI-LD entities persist
#                                        across restarts otherwise); the
#                                        recorded Analytics history is kept
#   ./run_harvest_dashboard.sh clean --history   delete that history as well:
#                                        every recorded run, for good
#   ./run_harvest_dashboard.sh status    Show service state and health
#   ./run_harvest_dashboard.sh logs [service]
#   ./run_harvest_dashboard.sh ros <arguments of the ros2 command>
#                                        e.g. `ros topic list`, `ros topic echo
#                                        /harvest/grid/draw_kw`: run where the
#                                        topics are, on the stack's own network
#   ./run_harvest_dashboard.sh isaac-stop     Stop only Isaac Sim (the page
#                                        then offers Start simulation again)
#   ./run_harvest_dashboard.sh isaac-restart  Restart only Isaac Sim — the stack
#                                        keeps running and the bridge
#                                        re-discovers the simulator on its own
#
# Environment overrides:
#   HARVEST_PORT (8765) | ORION_PORT (1026) | ROS_DOMAIN_ID (42)
#   HARVEST_BIND_ADDRESS  interface the dashboard port is published on.
#                127.0.0.1 in the default mode: only this computer can open the
#                page, and whoever does may start the simulation and move the
#                camera.  0.0.0.0 (the default of every other mode) publishes
#                it to the network: other people can then WATCH, and starting
#                the simulation or moving the camera needs the operator token
#                in the file this script names (it is never printed).
#   ORION_BIND_ADDRESS (127.0.0.1)  the same for the context broker's port, in
#                every mode this computer only: the broker takes commands for
#                the fleet and asks nobody for a password.
#   HARVEST_ROS (auto)  HARVEST's ROS 2 node at the start of the default and the
#                isaac mode: auto = on if its image is already on this computer,
#                on = download it if need be (about 1.5 GB, once), off.  The
#                Diagnostics tab switches it at any time.  Its topics stay on the
#                stack's own network.
#   HARVEST_DDS_SCOPE (loopback)  who can use the topics of the Isaac Sim
#                bridge, on the host's network: loopback = programs on this
#                computer, lan = every machine on the network that uses the same
#                ROS_DOMAIN_ID.  That is no password, and the bridge takes
#                commands for the fleet.
#   HARVEST_CONTROL_DIR  private directory for the controller's Unix socket
#                (/tmp/harvest-control-<uid>), mounted into the dashboard
#                container only.
#   HARVEST_MUJOCO_AUTOSETUP (1)  the first launch prepares the MuJoCo CPU engine
#                in the background (project-local .venv-mujoco, needs package
#                access once).  0 = never install anything, for offline sites.
#   HARVEST_MUJOCO_PYTHON  use this interpreter for MuJoCo and set nothing up
#   HARVEST_AUTO_CHARGE  1 = the simulated tractors go back to charge by
#                themselves from the start of this launch (reserve, charger
#                choice, queue: docs/live-farm-simulation.md), 0 = they do not,
#                unset = as configured (integrations.charging_policy, shipped
#                off).  The Live Farm page switches it at any time.
#   HARVEST_READY_TIMEOUT (120) seconds per health gate before failing
#   HARVEST_CONFIG_PROFILE  optional YAML merged over config.yaml for this run
#                (unset = the default farm), e.g. examples/isaac_fast_demo.yaml
#                — the one-minute Isaac Sim documentation demo
#   isaac mode:  HARVEST_ISAAC_AUTOSTART (1) | HARVEST_ISAAC_VIEW_MODE
#                (desktop|webrtc|none) | HARVEST_ISAAC_STREAMING |
#                HARVEST_ISAAC_HEADLESS | HARVEST_ISAAC_STREAM_HOST |
#                HARVEST_ISAAC_SIGNAL_PORT (49100) |
#                HARVEST_ISAAC_STREAM_PORT (47998) |
#                HARVEST_ISAAC_ROBOT_MODEL | ISAAC_SIM_ROOT
#                — all read by scripts/run_isaac_sim.sh, which owns them
#   browser preview (Live Farm tab):
#                HARVEST_ISAAC_PREVIEW (1) | HARVEST_ISAAC_PREVIEW_FPS (5) |
#                HARVEST_ISAAC_PREVIEW_QUALITY (75) |
#                HARVEST_ISAAC_PREVIEW_SIZE (960x540) | HARVEST_ISAAC_PREVIEW_DIR
#                (/dev/shm/harvest-preview-<uid>) — read by Isaac; the directory
#                is also mounted read-only into the dashboard container.
#                HARVEST_PREVIEW_RELAY (1) | HARVEST_PREVIEW_MAX_VIEWERS (8) |
#                HARVEST_PREVIEW_ALLOWED_ORIGINS — read by server.py
#
# Exit codes: 0 ok | 2 usage | 6 port in use by a foreign process
#             7 services failed a health gate
# ----------------------------------------------------------------------------
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$REPO"

MODE="${1:-dashboard}"
HARVEST_PORT="${HARVEST_PORT:-8765}"
READY_TIMEOUT="${HARVEST_READY_TIMEOUT:-120}"

usage() { awk '/^# ----/{n++} n==1' "$0" | sed 's/^# \{0,1\}//'; }

# ── Real telemetry replay: `replay --file <csv> [...]` ───────────────────────
# Parses the replay options into the HARVEST_TELEMETRY_* environment that
# server.py / FleetRuntime read, then continues as the requested stack mode
# (`lite` by default).  Only the file path needs care: in Docker modes the
# repository is bind-mounted at /harvest, so the path must live inside it.
REPLAY_STACK="lite"
if [ "$MODE" = "replay" ]; then
  shift || true
  REPLAY_FILE=""; REPLAY_SPEED="20"; REPLAY_GAP="30"; REPLAY_LOOP="0"
  REPLAY_START=""; REPLAY_END=""
  while [ $# -gt 0 ]; do
    case "$1" in
      --file)    REPLAY_FILE="${2:-}"; shift 2 ;;
      --speed)   REPLAY_SPEED="${2:-}"; shift 2 ;;
      --max-gap) REPLAY_GAP="${2:-}"; shift 2 ;;
      --loop)    REPLAY_LOOP="1"; shift ;;
      --start)   REPLAY_START="${2:-}"; shift 2 ;;
      --end)     REPLAY_END="${2:-}"; shift 2 ;;
      --stack)   REPLAY_STACK="${2:-lite}"; shift 2 ;;
      -h|--help) usage; exit 0 ;;
      *) echo "replay: unknown option $1" >&2; usage; exit 2 ;;
    esac
  done
  [ -n "$REPLAY_FILE" ] || { echo "replay: --file <csv> is required" >&2; exit 2; }
  [ -f "$REPLAY_FILE" ] || { echo "replay: file not found: $REPLAY_FILE" >&2; exit 2; }
  case "$REPLAY_STACK" in
    lite) ;;
    core|devices|fiware|full|dashboard|isaac|isaac-demo)
      # Docker: the container sees the repo at /harvest -> make the path
      # repo-relative and refuse files outside the bind mount.
      abs="$(cd "$(dirname "$REPLAY_FILE")" && pwd)/$(basename "$REPLAY_FILE")"
      case "$abs" in
        "$REPO"/*) REPLAY_FILE="${abs#"$REPO"/}" ;;
        *) echo "replay: with --stack $REPLAY_STACK the CSV must be inside the repository" >&2
           echo "        (it is bind-mounted into the containers); copy it under telemetry/" >&2
           exit 2 ;;
      esac ;;
    *) echo "replay: unknown --stack $REPLAY_STACK" >&2; exit 2 ;;
  esac
  export HARVEST_TELEMETRY_SOURCE="csv"
  export HARVEST_TELEMETRY_FILE="$REPLAY_FILE"
  export HARVEST_TELEMETRY_SPEED="$REPLAY_SPEED"
  export HARVEST_TELEMETRY_MAX_GAP_S="$REPLAY_GAP"
  export HARVEST_TELEMETRY_LOOP="$REPLAY_LOOP"
  [ -n "$REPLAY_START" ] && export HARVEST_TELEMETRY_START="$REPLAY_START"
  [ -n "$REPLAY_END" ] && export HARVEST_TELEMETRY_END="$REPLAY_END"
  MODE="$REPLAY_STACK"
  echo "── Real telemetry replay: $REPLAY_FILE at ${REPLAY_SPEED}x (gap cap ${REPLAY_GAP}s," \
       "loop $REPLAY_LOOP) → stack mode $MODE ──"
fi

compose() { docker compose "$@"; }

# ── Browser preview: one private runtime directory, shared by path ───────────
# Isaac (on the host) writes the newest camera frame here; the dashboard reads
# it — directly in `lite` mode, through a READ-ONLY bind mount in the Docker
# modes (the two cannot share 127.0.0.1: the container's loopback is not the
# host's).  Same default as scripts/run_isaac_sim.sh and
# harvest_integrations/visualization/frames.py.  Created HERE, before compose
# runs: a bind-mount source Docker has to create is root-owned, and Isaac, which
# runs as you, could then not write to it.
if [ -z "${HARVEST_ISAAC_PREVIEW_DIR:-}" ]; then
  if [ -d /dev/shm ] && [ -w /dev/shm ]; then
    HARVEST_ISAAC_PREVIEW_DIR="/dev/shm/harvest-preview-$(id -u)"
  else
    HARVEST_ISAAC_PREVIEW_DIR="/tmp/harvest-preview-$(id -u)"
  fi
fi
export HARVEST_ISAAC_PREVIEW_DIR
preview_dir_prepare() { mkdir -p -m 700 "$HARVEST_ISAAC_PREVIEW_DIR" 2>/dev/null || true; }
preview_dir_clear() {   # the files, never the directory (it is a live bind mount)
  rm -f "$HARVEST_ISAAC_PREVIEW_DIR/frame.bin" "$HARVEST_ISAAC_PREVIEW_DIR/status.json" \
        2>/dev/null || true
}

# ── Isaac Sim on the host: started, owned and stopped BY PID ──────────────────
# Isaac cannot run in the HARVEST containers (WISEPACK rule: it needs the GPU,
# its own bundled Python and its own ROS 2 build), so `isaac` mode starts it on
# the host as a separate process group and remembers only its pid.  Ownership by
# pid, never by name: a `pkill -f isaac` on a shared machine would take out
# another project's simulator, and this machine has WISEPACK's on it.
#
# The run directory outlives this invocation because `stop` is a different one.
ISAAC_RUN_DIR="${HARVEST_ISAAC_RUN_DIR:-${TMPDIR:-/tmp}/harvest-isaac-$(id -u)}"
ISAAC_PIDFILE="$ISAAC_RUN_DIR/isaac.pid"
ISAAC_LOGFILE="$ISAAC_RUN_DIR/isaac.log"

# ONE OWNER.  Starting, stopping and identifying the simulator is done by
# harvest_integrations/control (plain python3, standard library only) -- the
# same code the dashboard's Start simulation button reaches through the host
# controller, under the same interprocess lock.  So this script and a browser
# can never start two simulators between them, and a pid that was recycled by
# an unrelated process is never signalled (identity = pid + kernel start time).
control_cli() { python3 -m harvest_integrations.control "$@"; }
isaac_pid()   { control_cli pid 2>/dev/null || true; }
isaac_start() { control_cli start; }
isaac_stop()  { control_cli stop; }

# ── The host controller: what the Start simulation button talks to ───────────
# A small unprivileged daemon, run as you, listening on a Unix socket in a
# private (0700) directory that is bind-mounted into the dashboard container
# and nowhere else.  No TCP port, no Docker socket, no shell: it accepts a few
# fixed operations and launches the simulator with the arguments and
# environment it was started with here.  Prepared BEFORE compose runs, for the
# same reason as the preview directory: a bind-mount source Docker has to
# create would be root-owned.
HARVEST_CONTROL_DIR="${HARVEST_CONTROL_DIR:-/tmp/harvest-control-$(id -u)}"
export HARVEST_CONTROL_DIR
export HARVEST_ISAAC_RUN_DIR="$ISAAC_RUN_DIR"
CONTROLLER_LOG="$ISAAC_RUN_DIR/controller.log"
OPERATOR_TOKEN_FILE="$HARVEST_CONTROL_DIR/operator.token"

control_dir_prepare() {
  mkdir -p -m 700 "$HARVEST_CONTROL_DIR" "$ISAAC_RUN_DIR" 2>/dev/null || true
  if [ ! -O "$HARVEST_CONTROL_DIR" ]; then
    echo "WARNING: $HARVEST_CONTROL_DIR is not owned by you; browser control of" >&2
    echo "         the simulator will be unavailable.  Remove it (it was probably" >&2
    echo "         created by a plain 'docker compose up') and run this again." >&2
    return 1
  fi
  chmod 700 "$HARVEST_CONTROL_DIR"
  # The operator token, for signing in from another computer.  Created once,
  # readable by you only, and never printed -- only its path is.
  if [ ! -s "$OPERATOR_TOKEN_FILE" ]; then
    ( umask 077; python3 -c "import secrets; print(secrets.token_urlsafe(32))" \
        >"$OPERATOR_TOKEN_FILE" )
  fi
  return 0
}

controller_running() { control_cli ping >/dev/null 2>&1; }

controller_start() {   # idempotent: a running controller is left alone
  control_dir_prepare || return 1
  controller_running && return 0
  # Detached from this terminal (it must outlive the script) and in its own
  # session; its output goes to a log outside the shared directory.
  HARVEST_CONTROL_PREPARE="device-sim" \
    setsid nohup python3 -m harvest_integrations.control serve \
      >>"$CONTROLLER_LOG" 2>&1 </dev/null 8>&- &
  local waited=0
  while [ "$waited" -lt 50 ]; do
    controller_running && return 0
    sleep 0.1; waited=$((waited + 1))
  done
  echo "WARNING: the simulator controller did not start (see $CONTROLLER_LOG)." >&2
  echo "         The dashboard works; Start simulation will say it is unavailable." >&2
  return 1
}

# ── MuJoCo CPU: prepared once, in the background ─────────────────────────────
# Finds a working MuJoCo and, only if there is none, runs
# scripts/setup_mujoco.sh into .venv-mujoco -- as you, inside this checkout,
# without delaying the dashboard.  A healthy environment is only checked (about
# a second, no network).  Called by the launching modes that offer the
# simulator selector; never by a page, status, stop or any other command.
MUJOCO_LOG="$ISAAC_RUN_DIR/mujoco_setup.log"
mujoco_prepare() {
  mkdir -p -m 700 "$ISAAC_RUN_DIR" 2>/dev/null || return 0
  setsid nohup python3 -m harvest_integrations.control mujoco-setup \
    >>"$MUJOCO_LOG" 2>&1 </dev/null 8>&- &
}

controller_stop() { control_cli quit >/dev/null 2>&1 || true; }
# The ROS 2 switch belongs to one stack: a new launch decides again (HARVEST_ROS).
ros_forget() { rm -f "$ISAAC_RUN_DIR/ros.json"; }

isaac_stream_url() {
  local host="${HARVEST_ISAAC_STREAM_HOST:-127.0.0.1}"
  local port="${HARVEST_ISAAC_SIGNAL_PORT:-49100}"
  printf '%s' "${HARVEST_ISAAC_STREAM_URL:-http://${host}:${port}}"
}

# All profiles, for stop/status/logs regardless of how the stack was started.
ALL="--profile devices --profile fiware --profile ros2 --profile ros2-telemetry --profile isaac --profile isaac-demo"

# ── The startup summary box ──────────────────────────────────────────────────
# The one piece of output that must survive every successful path: the user's
# next step is always a URL or a command from this box.
hline() { local l="$1" m="$2" r="$3" i; printf '%s' "$l"
          for ((i=0;i<65;i++)); do printf '%s' "$m"; done; printf '%s\n' "$r"; }
row()   { printf '║  %-11s : %-48s ║\n' "$1" "$2"; }
title() { printf '║  %-63s║\n' "$1"; }

print_banner() {   # $1 = headline
  echo
  hline "╔" "═" "╗"
  title "$1"
  hline "╟" "─" "╢"
  row "Dashboard"   "http://localhost:$HARVEST_PORT"
  row "Diagnostics" "http://localhost:$HARVEST_PORT  (Diagnostics tab)"
  row "Fleet API"   "http://localhost:$HARVEST_PORT/api/fleet/snapshot"
  if [ "${HARVEST_TELEMETRY_SOURCE:-none}" != "none" ]; then
    row "Telemetry" "http://localhost:$HARVEST_PORT/api/telemetry  (${HARVEST_TELEMETRY_SOURCE})"
  fi
  case "$MODE" in fiware|full|dashboard|isaac|isaac-demo)
    row "Analytics" "http://localhost:$HARVEST_PORT/#analytics"
    row "NGSI-LD"   "http://localhost:${ORION_PORT:-1026}/ngsi-ld/v1/entities" ;;
  esac
  case "$MODE" in
    dashboard)  if [ -n "$(isaac_pid)" ]; then
                  row "Simulation" "running - watch it on the Live Farm tab"
                else
                  row "Simulation" "stopped - click Start simulation (Live Farm)"
                fi
                if controller_running; then
                  row "Controller" "ready (host, unprivileged)"
                else
                  row "Controller" "NOT RUNNING - see $CONTROLLER_LOG"
                fi
                row "MuJoCo CPU" "$(control_cli mujoco-setup --status 2>/dev/null || true)"
                row "ROS 2" "${ROS_LINE:-see the Diagnostics tab}" ;;
    full)       row "ROS 2" "./run_harvest_dashboard.sh ros topic list" ;;
    isaac)      row "ROS 2" "${ROS_LINE:-see the Diagnostics tab}"
                if [ -n "$(isaac_pid)" ]; then
                  row "Isaac Sim" "running on the host, pid $(isaac_pid)"
                else
                  row "Isaac Sim" "not running - ./scripts/run_isaac_sim.sh"
                fi
                if [ "${HARVEST_ISAAC_PREVIEW:-1}" != "0" ]; then
                  row "Live Farm" "http://localhost:$HARVEST_PORT  (Live Farm tab)"
                fi
                if [ "${HARVEST_ISAAC_STREAMING:-0}" = "1" ] \
                   || [ "${HARVEST_ISAAC_VIEW_MODE:-}" = "webrtc" ]; then
                  row "Native view" "$(isaac_stream_url)  (WebRTC)"
                fi ;;
    isaac-demo) row "ROS 2" "./run_harvest_dashboard.sh ros topic list"
                row "Isaac Sim" "GPU-free stub active (isaac-demo mode)" ;;
  esac
  hline "╟" "─" "╢"
  row "Stop"     "./run_harvest_dashboard.sh stop"
  row "Logs"     "./run_harvest_dashboard.sh logs [service]"
  row "Validate" "./validate_harvest_stack.sh"
  hline "╚" "═" "╝"
}

case "$MODE" in
  -h|--help|help) usage; exit 0 ;;

  stop)
    isaac_stop
    controller_stop
    ros_forget
    control_cli mujoco-setup --cancel || true
    compose $ALL down --remove-orphans
    echo "HARVEST stack stopped."
    exit 0 ;;

  clean)
    case "${2:-}" in
      ""|--history) ;;
      *) echo "clean takes no option but --history" >&2; exit 2 ;;
    esac
    isaac_stop
    controller_stop
    ros_forget
    control_cli mujoco-setup --cancel || true
    if [ "${2:-}" = "--history" ]; then
      compose $ALL down --remove-orphans --volumes
      echo "HARVEST stack stopped; broker database and recorded history removed."
      exit 0
    fi
    # The broker's volume only: what the Analytics tab recorded cannot be
    # collected again, so deleting it has to be asked for by name.
    project="$(compose $ALL config 2>/dev/null | sed -n 's/^name: *//p' | head -n 1)"
    compose $ALL rm --stop --force --volumes >/dev/null    # with their anonymous volumes
    compose $ALL down --remove-orphans
    broker=""
    [ -z "$project" ] || broker="$(docker volume ls -q \
      --filter "label=com.docker.compose.project=$project" \
      --filter "label=com.docker.compose.volume=harvest_mongo")"
    [ -z "$broker" ] || docker volume rm "$broker" >/dev/null
    echo "HARVEST stack stopped and broker database removed."
    echo "The recorded Analytics history was kept (delete it: $0 clean --history)."
    exit 0 ;;

  isaac-stop)
    isaac_stop
    echo "The HARVEST stack and the controller are untouched: the Live Farm tab"
    echo "offers Start simulation again."
    exit 0 ;;

  isaac-restart)
    # The point of having this at all: the bridge re-discovers a restarted
    # simulator over DDS and re-sends the latched scene until the new process
    # acknowledges its fingerprint, so HARVEST itself never has to restart.
    control_cli restart || exit 1
    exit 0 ;;

  status)
    compose $ALL ps
    if [ -n "$(isaac_pid)" ]; then
      echo
      echo "Isaac Sim: running on the host, pid $(isaac_pid) (log $ISAAC_LOGFILE)"
    else
      echo
      echo "Isaac Sim: not running on this host (click Start simulation on the"
      echo "           Live Farm tab)"
    fi
    if controller_running; then
      echo "Controller: ready ($HARVEST_CONTROL_DIR)"
    else
      echo "Controller: not running (./run_harvest_dashboard.sh starts it)"
    fi
    exit 0 ;;

  logs)
    shift || true
    compose $ALL logs -f "$@"
    exit 0 ;;

  ros)
    # Where the topics are: inside the running node's container, which has the
    # right domain, transport and message types.
    shift || true
    [ $# -gt 0 ] || { echo "usage: $0 ros <arguments of the ros2 command>" >&2; exit 2; }
    for service in ros2-telemetry ros2-bridge; do
      if [ -n "$(compose $ALL ps -q --status running "$service" 2>/dev/null)" ]; then
        tty=""; { [ -t 0 ] && [ -t 1 ]; } || tty="-T"
        # shellcheck disable=SC2016  # expanded inside the container
        exec docker compose $ALL exec $tty "$service" bash -c \
          'source "${VULCANEXUS_HOME:-/opt/vulcanexus/jazzy}/setup.bash"
           [ -f /tmp/ros_install/setup.bash ] && source /tmp/ros_install/setup.bash
           exec ros2 "$@"' ros2 "$@"
      fi
    done
    echo "HARVEST's ROS 2 node is not running: Diagnostics tab, Enable ROS 2." >&2
    exit 1 ;;

  lite)
    # No Docker: the original lightweight path.  HARVEST_TELEMETRY_* (set by
    # `replay`, or by you) is inherited by server.py unchanged.
    PY="python3"
    [ -x "$REPO/.venv/bin/python" ] && PY="$REPO/.venv/bin/python"
    preview_dir_prepare
    echo "Starting HARVEST server on the host ($PY) ..."
    if [ "${HARVEST_TELEMETRY_SOURCE:-none}" != "none" ]; then
      echo "Real telemetry: ${HARVEST_TELEMETRY_SOURCE} ${HARVEST_TELEMETRY_FILE:-}" \
           "→ http://localhost:$HARVEST_PORT/api/telemetry (Diagnostics tab: Real telemetry)"
    fi
    exec "$PY" server.py ;;

  core|devices|fiware|full|dashboard|isaac|isaac-demo) ;;

  # (isaac-stop / isaac-restart are handled above, before profile selection.)

  *)
    echo "Unknown mode: $MODE" >&2
    usage
    exit 2 ;;
esac

# ── Profile / backend selection ───────────────────────────────────────────────
PROFILES=""
BACKEND="sim"
case "$MODE" in
  core)    ;;
  devices) PROFILES="--profile devices";                              BACKEND="devices" ;;
  fiware)  PROFILES="--profile devices --profile fiware";             BACKEND="devices" ;;
  full)    PROFILES="--profile devices --profile fiware --profile ros2"; BACKEND="devices" ;;
  dashboard)
           # The Isaac bridge comes up only when Isaac Sim is the engine that is
           # started, and HARVEST's ROS 2 node by the switch below: the
           # controller does both.
           PROFILES="--profile devices --profile fiware"; BACKEND="devices" ;;
  isaac)
           PROFILES="--profile devices --profile fiware --profile isaac"; BACKEND="devices" ;;
  isaac-demo)
           PROFILES="--profile devices --profile fiware --profile ros2-telemetry"
           PROFILES="$PROFILES --profile isaac --profile isaac-demo"
           BACKEND="devices" ;;
esac
export HARVEST_FLEET_BACKEND="$BACKEND"

# ── Browser control of the simulator (dashboard and isaac modes) ─────────────
# HARVEST_SIMULATOR_CONTROL tells server.py that a controller exists for this
# launch.  HARVEST_BIND_ADDRESS is used by Compose for the port mapping AND
# handed to the server, so the server's idea of "published on this computer
# only" cannot disagree with what Docker actually did.
CONTROL=0
case "$MODE" in
  dashboard) CONTROL=1; export HARVEST_BIND_ADDRESS="${HARVEST_BIND_ADDRESS:-127.0.0.1}" ;;
  isaac)     CONTROL=1; export HARVEST_BIND_ADDRESS="${HARVEST_BIND_ADDRESS:-0.0.0.0}" ;;
  *)         export HARVEST_BIND_ADDRESS="${HARVEST_BIND_ADDRESS:-0.0.0.0}" ;;
esac
export HARVEST_SIMULATOR_CONTROL="$CONTROL"

# ── ROS 2 on the host network: this computer only, unless asked otherwise ────
# The Isaac Sim bridge shares the host's network and takes commands for the
# fleet, so publishing the dashboard does not publish it too.
export HARVEST_DDS_SCOPE="${HARVEST_DDS_SCOPE:-loopback}"
case "$HARVEST_DDS_SCOPE" in
  loopback|lan) ;;
  *) echo "HARVEST_DDS_SCOPE must be loopback or lan, not '$HARVEST_DDS_SCOPE'" >&2; exit 2 ;;
esac
# Its programs reach the dashboard from this computer at HARVEST_LOCAL_HOST.
case "$HARVEST_BIND_ADDRESS" in
  ::1|"[::1]")       HARVEST_LOCAL_HOST="[::1]" ;;
  0.0.0.0|::|"[::]") HARVEST_LOCAL_HOST=127.0.0.1 ;;
  *)                 HARVEST_LOCAL_HOST="$HARVEST_BIND_ADDRESS" ;;
esac
export HARVEST_LOCAL_HOST
case "${HARVEST_ROS:=auto}" in
  auto|on|off) ;;
  *) echo "HARVEST_ROS must be auto, on or off, not '$HARVEST_ROS'" >&2; exit 2 ;;
esac

# ── The farm the live stack starts with ──────────────────────────────────────
# A profile ID from harvest_integrations/farm/profiles.py.  The canonical launch
# opens the Pilot 6 kiwi plantation (grid baseline); a launch that names its own
# HARVEST_CONFIG_PROFILE keeps exactly that farm.  Changed afterwards from the
# Live Farm tab (Farm selector), which restarts the device simulator with it.
if [ -z "${HARVEST_FARM_PROFILE:-}" ]; then
  if [ "$CONTROL" = "1" ] && [ -z "${HARVEST_CONFIG_PROFILE:-}" ]; then
    HARVEST_FARM_PROFILE="pilot6_grid"
  else
    HARVEST_FARM_PROFILE="default"
  fi
fi
export HARVEST_FARM_PROFILE HARVEST_PORT

# ── One launch at a time ─────────────────────────────────────────────────────
# Two launches of the same stack would race inside Compose (container name
# conflicts) and could both fail.  The second waits, then finds the stack up.
# Background processes started below must not inherit the lock: 8>&-
if command -v flock >/dev/null 2>&1 && mkdir -p -m 700 "$ISAAC_RUN_DIR" 2>/dev/null \
   && { exec 8>"$ISAAC_RUN_DIR/stack-launch.lock"; } 2>/dev/null; then
  if ! flock -n 8; then
    echo "Another launch is in progress; waiting for it ..."
    flock -w 900 8 || { echo "The other launch did not finish." >&2; exit 7; }
  fi
fi

# ── Port guard ────────────────────────────────────────────────────────────────
# WISEPACK pattern, with one refinement: if the port is held by OUR harvest
# container the stack is simply already up — reprint the summary (this is the
# most common way the URLs used to vanish) instead of failing.
if python3 - "$HARVEST_PORT" <<'PY'
import socket, sys
s = socket.socket()
try:
    s.settimeout(0.5); s.connect(("127.0.0.1", int(sys.argv[1])))
except OSError:
    sys.exit(1)   # free
sys.exit(0)       # in use
PY
then
  # "Ours" = the harvest service of THIS Compose project, running (asked of
  # Compose, so a custom COMPOSE_PROJECT_NAME or checkout name works too).
  if [ -n "$(compose ps -q --status running harvest 2>/dev/null)" ]; then
    # Converge, never restart: the stack is up, so make sure its controller is
    # too (it may have been killed) and leave the simulator exactly as it is.
    if [ "$CONTROL" = "1" ]; then controller_start || true; mujoco_prepare; fi
    print_banner "HARVEST is already running"
    echo
    echo "Note: mode/profile changes need './run_harvest_dashboard.sh stop' first."
    exit 0
  fi
  echo "Port $HARVEST_PORT is in use by another process." >&2
  echo "Free it or start with HARVEST_PORT=<other> $0 $MODE" >&2
  exit 6
fi

echo "── HARVEST mode: $MODE  (fleet backend: $BACKEND) ──────────────────────"
preview_dir_prepare
# The control directory exists before Compose mounts it in EVERY Docker mode
# (so Docker never creates it root-owned); the controller itself only where
# this launch offers browser control.
if [ "$CONTROL" = "1" ]; then controller_start || true; mujoco_prepare; else control_dir_prepare || true; fi
compose $PROFILES up --build -d
exec 8>&-                                  # the next launch may look now

# ── Bounded, checked health gates (each gate gets its own full timeout) ──────
wait_http() {   # $1 = label, $2 = url
  local deadline=$(( $(date +%s) + READY_TIMEOUT ))
  echo -n "Waiting for $1 "
  until python3 -c "import urllib.request as u; u.urlopen('$2', timeout=2)" 2>/dev/null; do
    if [ "$(date +%s)" -gt "$deadline" ]; then
      echo
      echo "$1 did not become healthy within ${READY_TIMEOUT}s:" >&2
      compose $ALL ps >&2
      echo "Inspect with: ./run_harvest_dashboard.sh logs" >&2
      exit 7
    fi
    echo -n "."; sleep 2
  done
  echo " ok"
}

wait_http "HARVEST API on :$HARVEST_PORT" "http://127.0.0.1:$HARVEST_PORT/health"
case "$MODE" in fiware|full|dashboard|isaac|isaac-demo)
  wait_http "Orion-LD on :${ORION_PORT:-1026}" "http://127.0.0.1:${ORION_PORT:-1026}/version" ;;
esac

# ── HARVEST's ROS 2 node, once the broker listens ─────────────────────────────
# On a thread of the controller: neither this script nor the dashboard waits for
# it, and the farm works the same if it fails.
[ "$CONTROL" != "1" ] || ROS_LINE="$(control_cli ros "$HARVEST_ROS" || true)"

# ── Isaac Sim, started AFTER the stack is healthy ─────────────────────────────
# In that order on purpose: the Isaac bridge derives its scene from
# GET /api/config, so a simulator that boots first would spend its first minute
# retrying HTTP.  The stack is quick and Isaac is slow, so this costs nothing.
#
# Not started, and reported as such, when HARVEST_ISAAC_AUTOSTART=0 -- the way to
# run Isaac in the foreground of another terminal (where you can watch its log)
# or under a debugger.
if [ "$MODE" = "isaac" ] && [ "${HARVEST_ISAAC_AUTOSTART:-1}" = "1" ]; then
  echo
  isaac_start || {
    echo "The HARVEST stack is up, but Isaac Sim did not start." >&2
    echo "Diagnostics will show 'Isaac Sim: inactive' until it does." >&2
  }
fi

print_banner "HARVEST is up"
case "$MODE" in
  dashboard)
    echo
    echo "Open http://localhost:$HARVEST_PORT — it starts on the Live Farm tab."
    echo "The simulation is STOPPED: choose a simulator (Automatic picks the best one"
    echo "this computer can run) and click Start simulation when you want it."
    echo "Farm profile: $HARVEST_FARM_PROFILE.  No GPU, ROS 2 or Isaac Sim is needed for the"
    echo "Lightweight CPU engine.  ROS 2 is optional: Diagnostics switches it on and off."
    echo "Operations, Analytics, ROI & Investment and Diagnostics work without it."
    echo "MuJoCo CPU is prepared in the background on the first launch; Live Farm shows"
    echo "when it is ready (log: $MUJOCO_LOG)."
    echo
    if [ "$HARVEST_BIND_ADDRESS" = "127.0.0.1" ] || [ "$HARVEST_BIND_ADDRESS" = "::1" ]; then
      echo "The dashboard is published on this computer only.  From another machine:"
      echo "  ssh -L $HARVEST_PORT:127.0.0.1:$HARVEST_PORT <user>@<this-host>"
    else
      echo "The dashboard is published on $HARVEST_BIND_ADDRESS: anyone who can reach it"
      echo "can watch.  Starting the simulation or moving the camera from there"
      echo "needs the operator token stored in: $OPERATOR_TOKEN_FILE"
    fi
    echo
    echo "Stop everything: ./run_harvest_dashboard.sh stop" ;;
  core|devices)
    echo
    echo "Optional services not started in this mode: FIWARE (fiware), ROS 2 (full)," ;
    echo "Isaac Sim (isaac / isaac-demo)." ;;
  fiware)
    echo
    echo "Optional services not started in this mode: ROS 2 (full), Isaac Sim (isaac)." ;;
  full)
    echo
    echo "Optional services not started in this mode: Isaac Sim (isaac / isaac-demo)." ;;
  isaac)
    echo
    echo "Isaac Sim runs on the HOST, outside Docker (it needs the GPU and its"
    echo "own bundled Python + ROS 2 build).  The Diagnostics tab shows its live"
    echo "state: inactive -> healthy once it has booted and synchronised."
    echo
    if [ "${HARVEST_ISAAC_PREVIEW:-1}" != "0" ]; then
      echo "TO WATCH THE FARM IN A BROWSER (no client to install):"
      echo "  open http://localhost:$HARVEST_PORT and choose the Live Farm tab."
      echo "  It shows the simulator's own farm camera, about"
      echo "  ${HARVEST_ISAAC_PREVIEW_FPS:-5} frames a second, and says 'Waiting for the first camera"
      echo "  frame' until Isaac has booted.  From another machine, reach the"
      echo "  dashboard port over a route you control, e.g."
      echo "    ssh -L $HARVEST_PORT:127.0.0.1:$HARVEST_PORT <user>@<this-host>"
    else
      echo "Browser preview: off (HARVEST_ISAAC_PREVIEW=0) — the Live Farm tab"
      echo "will say so.  Unset it and run isaac-restart to turn it back on."
    fi
    if [ "${HARVEST_ISAAC_STREAMING:-0}" = "1" ] \
       || [ "${HARVEST_ISAAC_VIEW_MODE:-}" = "webrtc" ]; then
      echo
      echo "TO WATCH THE NATIVE WEBRTC STREAM (optional, independent):"
      echo "  1. wait for '[harvest-isaac] READY' in $ISAAC_LOGFILE"
      echo "       tail -f $ISAAC_LOGFILE"
      echo "  2. open the NVIDIA Isaac Sim WebRTC Streaming Client (a browser"
      echo "     cannot show THIS stream -- the installed Isaac Sim 6.0.1 ships"
      echo "     no in-browser client; the Live Farm tab is the browser view)"
      echo "  3. connect it to  $(isaac_stream_url)"
      echo "     The client needs BOTH ports: ${HARVEST_ISAAC_SIGNAL_PORT:-49100}/TCP"
      echo "     (signalling) and ${HARVEST_ISAAC_STREAM_PORT:-47998}/UDP (media);"
      echo "     a TCP-only SSH tunnel negotiates a connection and shows no picture."
      echo "     From another machine:"
      echo "       ssh -L ${HARVEST_ISAAC_SIGNAL_PORT:-49100}:127.0.0.1:${HARVEST_ISAAC_SIGNAL_PORT:-49100} <user>@<this-host>"
    else
      echo
      echo "No native WebRTC stream in this mode.  To add one, restart with:"
      echo "  ./run_harvest_dashboard.sh stop"
      echo "  HARVEST_ISAAC_VIEW_MODE=webrtc HARVEST_ISAAC_STREAMING=1 \\"
      echo "  HARVEST_ISAAC_HEADLESS=1 ./run_harvest_dashboard.sh isaac"
    fi
    echo
    echo "Stop everything (stack + Isaac): ./run_harvest_dashboard.sh stop"
    echo "GPU-free stand-in instead:       ./run_harvest_dashboard.sh isaac-demo" ;;
esac
