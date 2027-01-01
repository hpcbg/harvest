#!/usr/bin/env python3
"""Play a rosbag2 recording and check that what comes out is what went in.

Runs INSIDE a ROS 2 container that has no network (``scripts/ros_tools.py record``
starts it with ``--network none`` and a ROS domain of its own), so that a
replayed pose, picture or transform can never reach the farm's own ROS 2
graph, where it would look like a fresh measurement.

    python3 replay_bag.py <recorded bag> <folder for the re-recorded bag> [<folder for pictures>]

1. ``ros2 bag record --all`` listens in this container.
2. ``ros2 bag play`` plays the recording once, in real time.
3. Both bags are read back (rosbag2_py) and compared topic by topic: how many
   messages, and whether every message is byte for byte the one that was
   recorded, in the same order.
4. If the recording holds camera pictures, the RECEIVED messages are checked
   for what the publisher promises: every picture has a CameraInfo and a
   transform of its tractor with exactly the same stamp, and its frame hangs
   on that tractor through the fixed camera transforms (``cameras`` below).
   With a folder for pictures, the last picture of each camera is saved there
   as a JPEG.

Prints one JSON document.  Exit status 0 when every topic came back complete
and identical and no picture inside the recording lacks its partners.
"""
from __future__ import annotations

import hashlib
import json
import os
import signal
import subprocess
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import rosbag2_py
from rclpy.serialization import deserialize_message
from rosidl_runtime_py.utilities import get_message

OWN = ("/rosout", "/parameter_events", "/events/write_split", "/events/read_split")


def read(uri: str) -> Tuple[Dict[str, str], Dict[str, List[Tuple[str, int, bytes]]]]:
    """topic -> type, and topic -> [(digest, bag time in ns, first and last message kept)]."""
    reader = rosbag2_py.SequentialReader()
    reader.open(rosbag2_py.StorageOptions(uri=uri, storage_id=""),
                rosbag2_py.ConverterOptions(input_serialization_format="",
                                            output_serialization_format=""))
    types = {entry.name: entry.type for entry in reader.get_all_topics_and_types()}
    messages: Dict[str, List[Tuple[str, int, bytes]]] = {name: [] for name in types}
    while reader.has_next():
        topic, data, stamp = reader.read_next()
        rows = messages.setdefault(topic, [])
        # The bytes of the first and the last message are kept for their stamps.
        rows.append((hashlib.sha256(data).hexdigest(), int(stamp), bytes(data)))
        if len(rows) > 2:
            digest, at, _ = rows[-2]
            rows[-2] = (digest, at, b"")
    return types, messages


def stamp_of(message: Any) -> Optional[float]:
    """The time a message says it is of, in seconds, if it says one."""
    header = getattr(message, "header", None)
    if header is None and getattr(message, "transforms", None):
        header = message.transforms[0].header
    if header is None:
        return None
    return header.stamp.sec + header.stamp.nanosec / 1e9


def facts(kind: str, data: bytes) -> Dict[str, Any]:
    if not data:
        return {}
    try:
        message = deserialize_message(data, get_message(kind))
    except Exception as exc:                                     # noqa: BLE001
        return {"unreadable": f"{type(exc).__name__}: {exc}"}
    out: Dict[str, Any] = {"stamp_unix": stamp_of(message)}
    header = getattr(message, "header", None)
    if header is not None and header.frame_id:
        out["frame_id"] = header.frame_id
    if kind == "sensor_msgs/msg/Image":
        out.update(width=message.width, height=message.height, encoding=message.encoding,
                   bytes=len(message.data))
    if kind == "sensor_msgs/msg/CameraInfo":
        out.update(width=message.width, height=message.height, fx=message.k[0], fy=message.k[4],
                   cx=message.k[2], cy=message.k[5], distortion_model=message.distortion_model)
    if kind == "tf2_msgs/msg/TFMessage":
        out["frames"] = sorted({f"{t.header.frame_id} -> {t.child_frame_id}"
                                for t in message.transforms})[:12]
    return out


#: ROS's optical frame seen from the camera link (x, y, z, w): z along the view,
#: x to the right, y down (REP 103).
OPTICAL_IN_LINK = (-0.5, 0.5, -0.5, 0.5)


def _stamp(header: Any) -> Tuple[int, int]:
    return (int(header.stamp.sec), int(header.stamp.nanosec))


def _seconds(stamp: Tuple[int, int]) -> float:
    return stamp[0] + stamp[1] / 1e9


def _picture_facts(message: Any) -> Dict[str, Any]:
    """Is this a picture of something?  A few numbers of its pixels, no pixels."""
    data = bytes(message.data)
    sample = data[::101] or b"\0"
    return {"mean": round(sum(sample) / len(sample), 1), "darkest": min(sample),
            "brightest": max(sample), "different_values": len(set(sample))}


def _save(message: Any, path: str) -> Optional[str]:
    try:
        from PIL import Image
    except ImportError:
        return None
    if message.encoding != "rgb8":
        return None
    os.makedirs(os.path.dirname(path), exist_ok=True)
    Image.frombytes("RGB", (message.width, message.height), bytes(message.data), "raw", "RGB",
                    message.step).save(path, quality=88)
    return os.path.basename(path)


def cameras(uri: str, pictures: Optional[str] = None) -> Dict[str, Any]:
    """What a SUBSCRIBER got, camera by camera: pictures, and how many of them
    came with a CameraInfo and with a transform of the tractor of exactly the
    same stamp.  A recorder finds the topics one after the other, so the first
    and last pictures may lack a partner that was sent before it listened or
    after it stopped; those outside the time all three were recorded are
    counted apart (``at_the_edges``) and not held against the publisher."""
    reader = rosbag2_py.SequentialReader()
    reader.open(rosbag2_py.StorageOptions(uri=uri, storage_id=""),
                rosbag2_py.ConverterOptions(input_serialization_format="",
                                            output_serialization_format=""))
    types = {entry.name: entry.type for entry in reader.get_all_topics_and_types()}
    wanted = {name: get_message(kind) for name, kind in types.items()
              if kind in ("sensor_msgs/msg/Image", "sensor_msgs/msg/CameraInfo",
                          "tf2_msgs/msg/TFMessage")}
    if "sensor_msgs/msg/Image" not in types.values():
        return {}
    stamps: Dict[str, List[Tuple[int, int]]] = {}
    frames: Dict[str, set] = {}
    sizes: Dict[str, set] = {}
    last: Dict[str, Any] = {}
    moving: Dict[str, set] = {}                    # child frame -> stamps
    fixed: Dict[str, Tuple[str, Tuple[float, ...]]] = {}   # child -> (parent, rotation)
    while reader.has_next():
        topic, data, _ = reader.read_next()
        if topic not in wanted:
            continue
        message = deserialize_message(data, wanted[topic])
        kind = types[topic]
        if kind == "tf2_msgs/msg/TFMessage":
            for one in message.transforms:
                if topic == "/tf_static":
                    q = one.transform.rotation
                    fixed[one.child_frame_id] = (one.header.frame_id,
                                                 (round(q.x, 6), round(q.y, 6), round(q.z, 6),
                                                  round(q.w, 6)))
                else:
                    moving.setdefault(one.child_frame_id, set()).add(_stamp(one.header))
            continue
        stamps.setdefault(topic, []).append(_stamp(message.header))
        frames.setdefault(topic, set()).add(message.header.frame_id)
        if kind == "sensor_msgs/msg/Image":
            sizes.setdefault(topic, set()).add((message.width, message.height, message.encoding))
            last[topic] = message
    out: Dict[str, Any] = {}
    for topic in sorted(name for name, kind in types.items() if kind == "sensor_msgs/msg/Image"):
        shown = stamps.get(topic, [])
        info_topic = topic.rsplit("/", 1)[0] + "/camera_info"
        info = set(stamps.get(info_topic, []))
        frame = sorted(frames.get(topic, {""}))[0]
        chain = [frame]                            # optical frame -> link -> the moving body
        while chain[-1] in fixed and len(chain) < 8:
            chain.append(fixed[chain[-1]][0])
        body = chain[-1]
        poses = moving.get(body, set())
        row: Dict[str, Any] = {
            "pictures": len(shown), "frame": frame, "frame_chain": chain,
            "one_frame_and_size": len(frames.get(topic, ())) == 1 and len(sizes.get(topic, ())) == 1,
            "same_frame_as_camera_info": frames.get(topic) == frames.get(info_topic),
            "stamps_increase": all(a < b for a, b in zip(shown, shown[1:])),
            "optical_rotation_xyzw": list(fixed[frame][1]) if frame in fixed else None,
        }
        row["optical_rotation_is_rep103"] = row["optical_rotation_xyzw"] is not None and all(
            abs(a - b) < 1e-6 for a, b in zip(row["optical_rotation_xyzw"], OPTICAL_IN_LINK))
        if shown and info and poses:
            since = max(shown[0], min(info), min(poses))
            until = min(shown[-1], max(info), max(poses))
            inside = [stamp for stamp in shown if since <= stamp <= until]
        else:
            inside = []
        row.update(
            at_the_edges=len(shown) - len(inside), checked=len(inside),
            with_camera_info_of_the_same_stamp=sum(1 for stamp in inside if stamp in info),
            with_transform_of_the_same_stamp=sum(1 for stamp in inside if stamp in poses),
            transform_checked=f"{body.rsplit('/', 1)[0]}/odom -> {body}" if "/" in body else body,
            rate_hz=round((len(shown) - 1) / (_seconds(shown[-1]) - _seconds(shown[0])), 2)
            if len(shown) > 1 and shown[-1] != shown[0] else None)
        row["synchronised"] = bool(inside) and row["with_camera_info_of_the_same_stamp"] == len(inside) \
            and row["with_transform_of_the_same_stamp"] == len(inside)
        if topic in last:
            row["last_picture"] = _picture_facts(last[topic])
            if pictures:
                name = "-".join(part for part in topic.split("/")[3:-1] if part != "camera") + ".jpg"
                row["saved"] = _save(last[topic], os.path.join(pictures, name))
        out[topic] = row
    return out


def main() -> int:
    recorded, replayed = sys.argv[1], sys.argv[2]
    pictures = sys.argv[3] if len(sys.argv) > 3 else None
    wait = float(os.environ.get("HARVEST_REPLAY_WAIT_S", "4"))
    log = open(os.path.join(os.path.dirname(replayed) or ".", "replay.log"), "w", encoding="utf-8")
    recorder = subprocess.Popen(["ros2", "bag", "record", "--all", "-o", replayed],
                                stdout=log, stderr=subprocess.STDOUT)
    time.sleep(wait)
    began = time.time()
    # --delay: the publishers exist for that long before the first message, so
    # that the recorder has found every topic.
    played = subprocess.run(["ros2", "bag", "play", recorded, "--delay", str(wait),
                             "--disable-keyboard-controls"], stdout=log, stderr=subprocess.STDOUT)
    took = time.time() - began
    time.sleep(2.0)
    recorder.send_signal(signal.SIGINT)
    try:
        recorder.wait(30)
    except subprocess.TimeoutExpired:
        recorder.kill()
    log.close()

    types, before = read(recorded)
    _, after = read(replayed)
    topics: Dict[str, Any] = {}
    complete = played.returncode == 0
    for name in sorted(before):
        if name in OWN:
            continue
        a, b = before[name], after.get(name, [])
        same = [x[0] for x in a] == [y[0] for y in b]
        first, last = (facts(types[name], a[0][2]), facts(types[name], a[-1][2])) if a else ({}, {})
        topics[name] = {
            "type": types[name], "recorded": len(a), "replayed": len(b), "identical": same,
            "recorded_over_s": round((a[-1][1] - a[0][1]) / 1e9, 3) if len(a) > 1 else 0.0,
            "first": first, "last": last}
        if a and not same:
            complete = False
            back = {x[0] for x in b}
            topics[name]["missing"] = sum(1 for x in a if x[0] not in back)
    seen = cameras(recorded, pictures)
    in_step = all(row["synchronised"] for row in seen.values())
    print(json.dumps({
        "schema": "harvest-rosbag-replay/1",
        "ros_domain_id": os.environ.get("ROS_DOMAIN_ID"),
        "play_status": played.returncode, "play_took_s": round(took, 1),
        "topics": topics,
        "messages_recorded": sum(t["recorded"] for t in topics.values()),
        "messages_replayed": sum(t["replayed"] for t in topics.values()),
        "complete_and_identical": complete and bool(topics),
        "cameras": seen,
        "cameras_synchronised": in_step if seen else None,
    }))
    return 0 if complete and topics and in_step else 1


if __name__ == "__main__":
    sys.exit(main())
