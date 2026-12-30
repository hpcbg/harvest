#!/usr/bin/env python3
"""
TEST FIXTURE -- a stand-in for scripts/run_isaac_sim.sh.  NOT a simulator.

The host controller launches this exactly as it would launch Isaac Sim, so the
controller's process ownership, startup stages, failure reporting and camera
mailbox can be tested on a machine with no GPU.  It publishes numbered colour
cards labelled "TEST FIXTURE" (tests/support/fake_preview_producer.py), and it
runs the REAL camera director (simulators/isaac/camera_control.py) against a
made-up three-tractor field -- everything except the USD write.

Behaviour is chosen by environment, set by the test:

  FAKE_SIM_EXIT=<code>        exit at once with that code (launcher failures)
  FAKE_SIM_LOAD_S=<s>         silence before the first heartbeat ("Kit loading")
  FAKE_SIM_SCENE_S=<s>        heartbeat says waiting_for_scene for this long
  FAKE_SIM_FIRST_FRAME_S=<s>  then waiting_for_first_frame for this long
  FAKE_SIM_CRASH_AFTER_S=<s>  exit(1) without cleaning up after this long
  FAKE_SIM_MARK=<path>        append one line per launch (to count launches)
  FAKE_SIM_PAUSE_FILE=<path>  while this file exists, publish nothing (a camera
                              that stopped delivering while the process lives)
"""
import math
import os
import signal
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import fake_preview_producer as fake                              # noqa: E402
from harvest_integrations.simulators.isaac.camera_control import CameraDirector  # noqa: E402
from harvest_integrations.visualization import frames             # noqa: E402


class _Robot:
    def __init__(self, phase):
        self.phase, self.pose = phase, (0.0, 0.0)

    def step(self, t):
        self.pose = (50.0 + 30.0 * math.cos(t * 0.5 + self.phase),
                     50.0 + 30.0 * math.sin(t * 0.5 + self.phase))


class FakeWorld:
    """The attributes CameraDirector reads from HarvestWorld, and no more."""

    def __init__(self):
        self.camera = {"eye_exact": (38.2, -96.4, 171.9), "target_exact": (50.0, 50.0, 0.0)}
        self.field = {"origin": [-60.0, -60.0], "width": 220.0, "height": 220.0}
        self.robots = {f"tractor_{i}": _Robot(i * 2.1) for i in (1, 2, 3)}
        self.chargers = {"charger_1": {"pose": (10.0, 10.0)},
                         "charger_2": {"pose": (16.0, 10.0)}}
        self.tasks = {"task_001": (20.0, 80.0), "task_002": (85.0, 30.0),
                      "task_no_position": None}

    def task_position(self, task_id):
        return self.tasks.get(task_id)


def main() -> int:
    mark = os.environ.get("FAKE_SIM_MARK")
    if mark:
        with open(mark, "a", encoding="ascii") as handle:
            handle.write(f"{os.getpid()}\n")
    if os.environ.get("FAKE_SIM_EXIT"):
        print("[fake-simulator] TEST FIXTURE exiting as instructed", flush=True)
        return int(os.environ["FAKE_SIM_EXIT"])

    stop = {"now": False}
    signal.signal(signal.SIGTERM, lambda *_: stop.__setitem__("now", True))
    started = time.monotonic()

    def elapsed():
        return time.monotonic() - started

    def wait(seconds):
        end = elapsed() + seconds
        while elapsed() < end and not stop["now"]:
            time.sleep(0.02)

    crash_after = float(os.environ.get("FAKE_SIM_CRASH_AFTER_S", "0") or 0)
    wait(float(os.environ.get("FAKE_SIM_LOAD_S", "0.2")))
    producer = fake.FakeProducer(os.environ[frames.DIR_ENV], fps=10.0)
    world = FakeWorld()
    director = CameraDirector(lambda: producer.session_id, log=lambda line: None)
    scene_until = elapsed() + float(os.environ.get("FAKE_SIM_SCENE_S", "0.2"))
    frame_until = scene_until + float(os.environ.get("FAKE_SIM_FIRST_FRAME_S", "0.2"))
    built = False
    next_frame = 0.0
    pause_file = os.environ.get("FAKE_SIM_PAUSE_FILE")
    while not stop["now"]:
        now = elapsed()
        if crash_after and now > crash_after:
            os._exit(1)                         # a crash: no cleanup at all
        if pause_file and os.path.exists(pause_file):
            time.sleep(0.05)
            continue
        for robot in world.robots.values():
            robot.step(now)
        if now < scene_until:
            producer.write_status("starting", "waiting_for_scene")
        else:
            if not built:
                director.on_stage_built(world)
                built = True
            director.tick(world)
            if now < frame_until:
                producer.write_status("starting", "waiting_for_first_frame")
            elif now >= next_frame:
                producer.publish()
                producer.write_status("running")
                next_frame = now + 0.1
        time.sleep(0.01)
    director.close()
    producer.stop(clean=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
