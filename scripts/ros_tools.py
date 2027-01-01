#!/usr/bin/env python3
"""RViz2, rosbag2 and the ``ros2`` command for a running HARVEST stack, without a
ROS installation: each runs in a container of the stack's own ROS image, placed
beside the node whose topics it is about.

    python3 scripts/ros_tools.py rviz                    RViz2 on your display: the farm from above
    python3 scripts/ros_tools.py rviz --island isaac     ... Isaac Sim's cameras and their frames
    python3 scripts/ros_tools.py record                  record 12 s, play them back in isolation,
                                                         compare (see below)
    python3 scripts/ros_tools.py record --island isaac --seconds 20 --report out.json
    python3 scripts/ros_tools.py record --island isaac --pictures ~/harvest-pictures
    python3 scripts/ros_tools.py ros --island isaac topic hz /harvest/tractors/tractor_1/camera/front/image_raw

TWO ISLANDS.  HARVEST's ROS 2 topics live in two places that do not meet:

``project``  HARVEST's own Docker network: the tractors' odometry, transforms,
             trailer joints, batteries, routes and diagnostics, from
             ``harvest_telemetry``.  With every simulation engine.
``isaac``    this computer's own network, where Isaac Sim's ROS 2 node speaks:
             the onboard cameras (images and CameraInfo, on demand) and the
             transforms of their frames.  Only while Isaac Sim runs.

``record`` CHECKS A RECORDING AND ITS REPLAY.  A rosbag2 recorder is started
beside the publisher and only subscribes.  (On the Isaac island a subscriber is
what makes the simulator render: this exercises "on demand".)  A replayed pose
or picture looks exactly like a fresh one, so the recording is then played in a
container WITHOUT A NETWORK and in another ROS domain, where nothing of it can
reach the farm's ROS 2 graph, a bridge or the context broker.  There a second
recorder takes it down again, and the two bags are compared message by message
(``scripts/ros/replay_bag.py``).  A recording with pictures is also checked for
what a subscriber is promised: every received picture has a CameraInfo and a
transform of its tractor with exactly the same stamp.

Nothing here sends anything to HARVEST, to a device or to the broker.  Needs
Docker and a running HARVEST stack.  Standard library only.  Bags are temporary
files outside the repository unless ``--keep`` names a folder.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

REPO = Path(__file__).resolve().parents[1]
SETUP = 'source "${VULCANEXUS_HOME:-/opt/vulcanexus/jazzy}/setup.bash"'
#: island -> RViz2 layout (the repository is mounted at /harvest in the container)
RVIZ_CONFIGS = {"project": "/harvest/ros2_ws/src/harvest_ros/rviz/harvest.rviz",
                "isaac": "/harvest/ros2_ws/src/harvest_ros/rviz/harvest_cameras.rviz"}
#: island -> (the Compose services whose running container shows where the
#: topics are, the topics to record as a regular expression, what they are,
#: what to do when no such container runs)
ISLANDS = {
    "project": (("ros2-telemetry", "ros2-bridge"),
                r"^/harvest/tractors/[^/]+/(odom|joint_states|battery_state|path)$|^/tf$|^/tf_static$",
                "odometry, transforms, trailer joints, batteries and planned routes",
                "start HARVEST and switch ROS 2 on (Diagnostics tab)"),
    "isaac": (("ros2-bridge-isaac",),
              r"^/harvest/tractors/[^/]+/camera/(front|rear)/(image_raw|camera_info)$|^/tf$|^/tf_static$",
              "Isaac Sim's camera images, CameraInfo and the transforms of their frames",
              "start a simulation with Isaac Sim (Live Farm tab)"),
}
#: Copied from the running node's container: what decides who hears whom.
DDS_SETTINGS = ("ROS_DOMAIN_ID", "RMW_IMPLEMENTATION", "FASTDDS_BUILTIN_TRANSPORTS",
                "FASTDDS_DEFAULT_PROFILES_FILE", "HARVEST_DDS_SCOPE")


class Refused(Exception):
    """Said to the user; nothing was started."""


def run(argv: Sequence[str], **more: Any) -> subprocess.CompletedProcess:
    return subprocess.run(list(argv), text=True, capture_output=True, **more)


def node_of(island: str) -> Dict[str, Any]:
    """The running container beside which a tool is placed: its image, its
    network and the DDS settings of its processes."""
    if shutil.which("docker") is None:
        raise Refused("Docker is needed.")
    services, _, _, remedy = ISLANDS[island]
    for service in services:
        found = run(["docker", "compose", "--profile", "ros2", "--profile", "ros2-telemetry",
                     "--profile", "isaac", "ps", "-q", "--status", "running", service],
                    cwd=str(REPO)).stdout.split()
        if found:
            told = json.loads(run(["docker", "inspect", found[0]]).stdout)[0]
            env = dict(line.split("=", 1) for line in told["Config"]["Env"] if "=" in line)
            return {"id": found[0], "name": told["Name"].lstrip("/"), "image": told["Config"]["Image"],
                    "host_network": told["HostConfig"]["NetworkMode"] == "host",
                    "env": {key: env[key] for key in DDS_SETTINGS if key in env}}
    raise Refused(f"No running {' or '.join(services)} container in this Compose project: {remedy} first.")


def beside(node: Dict[str, Any]) -> List[str]:
    """``docker run`` arguments that put a container where that node's topics are."""
    where = ["--network", "host", "--ipc", "host"] if node["host_network"] \
        else ["--network", f"container:{node['id']}"]
    return where + [arg for key, value in node["env"].items() for arg in ("-e", f"{key}={value}")]


def as_me() -> List[str]:
    """Not as root: files it writes are the caller's, and a display lets it in."""
    return ["--user", f"{os.getuid()}:{os.getgid()}", "-e", "HOME=/tmp", "-e", "ROS_LOG_DIR=/tmp/ros"]


# --------------------------------------------------------------------------- #
def ros(args: argparse.Namespace) -> int:
    node = node_of(args.island)
    if not args.arguments:
        raise Refused("usage: ros_tools.py ros [--island isaac] <arguments of the ros2 command>")
    tty = ["-it"] if sys.stdin.isatty() and sys.stdout.isatty() else ["-i"]
    return subprocess.call(["docker", "run", "--rm", *tty, *as_me(), *beside(node),
                            "-v", f"{REPO}:/harvest:ro", node["image"], "bash", "-c",
                            f'{SETUP}; exec ros2 "$@"', "ros2", *args.arguments])


def display_key(display: str) -> Optional[Path]:
    """This display's key (its X cookie) in a file of its own, for a container.

    ~/.Xauthority files a key under this computer's name, which a container
    does not have, so the copy says "whatever the computer is called"
    (FamilyWild).  Only the keys of this display are copied; the file is the
    caller's alone and is removed when RViz2 ends."""
    source = os.environ.get("XAUTHORITY") or str(Path.home() / ".Xauthority")
    try:
        raw = Path(source).read_bytes()
    except OSError:
        return None
    number = display.rsplit(":", 1)[-1].split(".")[0].encode()
    out, at = bytearray(), 0
    while at + 2 <= len(raw):                       # family, then address, number, name, key
        at += 2
        fields: List[bytes] = []
        for _ in range(4):
            if at + 2 > len(raw):
                return None                         # not an Xauthority file
            size = int.from_bytes(raw[at:at + 2], "big")
            fields.append(raw[at + 2:at + 2 + size])
            at += 2 + size
        if at > len(raw):
            return None
        if fields[1] in (number, b""):
            out += b"\xff\xff" + b"".join(len(f).to_bytes(2, "big") + f for f in fields)
    if not out:
        return None
    target = Path(tempfile.mkdtemp(prefix="harvest-x-")) / "xauthority"
    target.touch(mode=0o600)
    target.write_bytes(bytes(out))
    return target


def rviz(args: argparse.Namespace) -> int:
    node = node_of(args.island)
    display = os.environ.get("DISPLAY")
    if not display:
        raise Refused("No DISPLAY: RViz2 needs a desktop session (or ssh -X).")
    argv = ["docker", "run", "--rm", *as_me(), *beside(node), "-e", f"DISPLAY={display}",
            "-e", "QT_X11_NO_MITSHM=1", "-v", "/tmp/.X11-unix:/tmp/.X11-unix",
            "-v", f"{REPO}:/harvest:ro"]
    key = display_key(display)
    if key is not None:
        argv += ["-e", "XAUTHORITY=/tmp/.harvest-xauthority",
                 "-v", f"{key}:/tmp/.harvest-xauthority:ro"]
    if args.software:
        argv += ["-e", "LIBGL_ALWAYS_SOFTWARE=1"]
    if args.name:
        argv += ["--name", args.name]
    print(f"RViz2 beside {node['name']} (ROS domain {node['env'].get('ROS_DOMAIN_ID', '0')}), "
          f"on display {display}. Close its window to end it.", flush=True)
    try:
        return subprocess.call(argv + [node["image"], "bash", "-c",
                                       f"{SETUP}; exec rviz2 -d {RVIZ_CONFIGS[args.island]}"])
    finally:
        if key is not None:
            shutil.rmtree(key.parent, ignore_errors=True)


def record(args: argparse.Namespace) -> int:
    node = node_of(args.island)
    _, pattern, what, _ = ISLANDS[args.island]
    live = int(node["env"].get("ROS_DOMAIN_ID", "0"))
    replay_domain = args.replay_domain if args.replay_domain is not None else (live + 1) % 100 + 100
    if replay_domain == live:
        raise Refused("The replay must not use the stack's own ROS domain.")
    work = Path(args.keep).resolve() if args.keep else Path(tempfile.mkdtemp(prefix="harvest-bag-"))
    work.mkdir(parents=True, exist_ok=True)
    if (work / "recorded").exists() or (work / "replayed").exists():
        raise Refused(f"{work} already holds a recording; name an empty folder.")
    mounts = ["-v", f"{work}:/work", "-v", f"{REPO}:/harvest:ro"]
    pictures = Path(args.pictures).expanduser().resolve() if args.pictures else None

    print(f"Recording {what}\n  beside {node['name']} (ROS domain {live}) for {args.seconds:g} s ...",
          flush=True)
    recorder = run(["docker", "run", "--rm", *as_me(), *beside(node), *mounts, node["image"], "bash", "-c",
                    f"{SETUP}; timeout -s INT {args.seconds:g} ros2 bag record -o /work/recorded "
                    f"--regex '{pattern}' > /work/record.log 2>&1; true"])
    if not (work / "recorded" / "metadata.yaml").exists():
        log = (work / "record.log").read_text()[-1500:] if (work / "record.log").exists() else ""
        print("Nothing was recorded.\n" + recorder.stderr[-800:] + log, file=sys.stderr)
        return 1

    print(f"Playing it back without a network, in ROS domain {replay_domain} ...", flush=True)
    began = time.time()
    replay = run(["docker", "run", "--rm", "--network", "none", *as_me(),
                  "-e", f"ROS_DOMAIN_ID={replay_domain}", "-e", "RMW_IMPLEMENTATION=rmw_fastrtps_cpp",
                  *mounts, node["image"], "bash", "-c",
                  f"{SETUP}; python3 /harvest/scripts/ros/replay_bag.py /work/recorded /work/replayed"
                  + (" /work/pictures" if pictures else "")])
    try:
        result = json.loads(replay.stdout.strip().splitlines()[-1])
    except (ValueError, IndexError):
        print("The replay gave no result.\n" + replay.stderr[-1500:], file=sys.stderr)
        return 1
    size = sum(f.stat().st_size for f in (work / "recorded").glob("*") if f.is_file())
    report = {
        "schema": "harvest-rosbag-check/1", "checked_unix": round(time.time(), 1),
        "island": args.island, "what": what, "recorded_beside": node["name"], "image": node["image"],
        "live": {"ros_domain_id": live, **{key.lower(): value for key, value in node["env"].items()
                                           if key != "ROS_DOMAIN_ID"}},
        "record_seconds": args.seconds, "bag_bytes": size,
        "replay": {"network": "none", "ros_domain_id": replay_domain,
                   "took_s": round(time.time() - began, 1),
                   "why": "a replayed message is indistinguishable from a fresh one; without a "
                          "network and in another domain it reaches no farm, bridge or broker"},
        **{key: result[key] for key in ("topics", "messages_recorded", "messages_replayed",
                                        "complete_and_identical", "play_status")},
        "cameras": result.get("cameras") or {},
        "cameras_synchronised": result.get("cameras_synchronised"),
    }
    width = max((len(name) for name in report["topics"]), default=10)
    for name, row in report["topics"].items():
        print(f"  {name:<{width}}  {row['recorded']:>5} recorded  {row['replayed']:>5} replayed  "
              + ("same" if row["identical"] else "DIFFERENT"))
    good = report["complete_and_identical"]
    print(("PASSED" if good else "FAILED")
          + f": {report['messages_replayed']} of {report['messages_recorded']} messages came back"
          + (", every one byte for byte the recorded one" if good else ""))
    if report["cameras"]:
        rows = report["cameras"].values()
        checked = sum(row["checked"] for row in rows)
        print(("PASSED" if report["cameras_synchronised"] else "FAILED")
              + f": of {checked} received pictures, "
              + f"{sum(row['with_camera_info_of_the_same_stamp'] for row in rows)} have a CameraInfo and "
              + f"{sum(row['with_transform_of_the_same_stamp'] for row in rows)} a transform of exactly "
              + "the same stamp"
              + f" ({sum(row['at_the_edges'] for row in rows)} more at the edges of the recording, "
              + "not checked)")
        good = good and bool(report["cameras_synchronised"])
    if pictures and (work / "pictures").is_dir():
        pictures.mkdir(parents=True, exist_ok=True)
        for picture in sorted((work / "pictures").glob("*.jpg")):
            shutil.copyfile(picture, pictures / picture.name)
        print(f"The last picture of each camera is in {pictures}")
    if args.report:
        Path(args.report).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if args.keep:
        print(f"Bags kept in {work}")
    else:
        shutil.rmtree(work, ignore_errors=True)
    return 0 if good else 1


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parts = parser.add_subparsers(dest="part", required=True)

    def part(name: str, work: Any, text: str) -> argparse.ArgumentParser:
        sub = parts.add_parser(name, help=text)
        sub.add_argument("--island", choices=sorted(ISLANDS), default="project",
                         help="project: HARVEST's Docker network (default); isaac: Isaac Sim's cameras")
        sub.set_defaults(work=work)
        return sub
    view = part("rviz", rviz, "RViz2 with HARVEST's layout, on your display")
    view.add_argument("--software", action="store_true", help="draw without the graphics card")
    view.add_argument("--name", help=argparse.SUPPRESS)
    bag = part("record", record, "record with rosbag2, replay in isolation, compare")
    bag.add_argument("--seconds", type=float, default=12.0, help="how long to record (default 12)")
    bag.add_argument("--replay-domain", type=int, default=None,
                     help="ROS domain of the replay (default: one the stack does not use)")
    bag.add_argument("--report", help="write the result here as JSON")
    bag.add_argument("--keep", help="keep the bags in this folder (default: temporary, removed)")
    bag.add_argument("--pictures", help="save the last recorded picture of each camera here (JPEG)")
    command = part("ros", ros, "any ros2 command, beside the node")
    command.add_argument("arguments", nargs=argparse.REMAINDER)
    args = parser.parse_args(argv)
    try:
        return int(args.work(args))
    except Refused as refused:
        print(str(refused), file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
