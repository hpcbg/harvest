"""
A deterministic FAKE camera for CPU-only tests of the browser preview.

    python -m tests.support.fake_preview_producer --dir /tmp/preview --fps 5

Writes the same two files the real Isaac producer writes
(``harvest_integrations/visualization/frames.py``), but every frame is a flat
colour from a fixed six-colour cycle with its frame number drawn on it, and
every frame is stamped ``source: "fixture"``.  The relay passes that label
through, ``GET /api/visualization`` reports mode ``test-fixture`` and the
dashboard shows "TEST FIXTURE" on the picture -- so playback of this file can
never be mistaken for, or offered as proof of, a live Isaac Sim camera.

TEST-ONLY.  It lives under ``tests/`` and nothing in the application imports
it.  Needs Pillow (already a dependency of matplotlib).
"""
from __future__ import annotations

import argparse
import io
import json
import os
import sys
import time
import uuid
from pathlib import Path
from typing import Optional, Tuple

from harvest_integrations.visualization import frames

#: Frame ``n`` is ``PALETTE[n % 6]`` -- a test can tell frames apart by colour.
PALETTE: Tuple[Tuple[int, int, int], ...] = (
    (200, 40, 40), (40, 160, 60), (40, 80, 200),
    (220, 160, 30), (150, 60, 180), (40, 170, 180),
)


def colour_for(number: int) -> Tuple[int, int, int]:
    return PALETTE[number % len(PALETTE)]


def render(number: int, size: Tuple[int, int] = (320, 180)) -> bytes:
    """Frame ``number`` as JPEG bytes: flat colour, number and label drawn on."""
    from PIL import Image, ImageDraw                       # noqa: PLC0415
    image = Image.new("RGB", size, colour_for(number))
    draw = ImageDraw.Draw(image)
    draw.rectangle((0, 0, size[0] - 1, 22), fill=(0, 0, 0))
    draw.text((6, 6), f"TEST FIXTURE - not Isaac Sim - frame {number}",
              fill=(255, 255, 255))
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=85)
    return buffer.getvalue()


class FakeProducer:
    """Publishes fixture frames into ``directory`` on demand or in a loop."""

    def __init__(self, directory, *, fps: float = 5.0,
                 size: Tuple[int, int] = (320, 180),
                 session_id: Optional[str] = None) -> None:
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.fps = float(fps)
        self.size = size
        self.session_id = session_id or uuid.uuid4().hex[:16]
        self.sequence = 0

    def restart(self) -> None:
        """A new session: fresh id, and the sequence starts again from 1."""
        self.session_id = uuid.uuid4().hex[:16]
        self.sequence = 0

    def publish(self, *, captured_unix: Optional[float] = None,
                sequence: Optional[int] = None) -> int:
        """Write the next frame (or a specific ``sequence``); returns its number."""
        number = self.sequence + 1 if sequence is None else int(sequence)
        blob = frames.pack_frame(
            session_id=self.session_id, sequence=number,
            width=self.size[0], height=self.size[1],
            captured_unix=time.time() if captured_unix is None else captured_unix,
            source="fixture", jpeg=render(number, self.size))
        frames.write_atomic(self.directory, frames.FRAME_FILE, blob)
        self.sequence = max(self.sequence, number)
        return number

    def write_status(self, state: str = "running", reason: Optional[str] = None,
                     *, heartbeat_unix: Optional[float] = None) -> None:
        doc = {"schema": frames.SCHEMA, "session_id": self.session_id,
               "source": "fixture", "state": state, "reason": reason,
               "heartbeat_unix": time.time() if heartbeat_unix is None else heartbeat_unix,
               "pid": os.getpid(), "target_fps": self.fps,
               "frames_published": self.sequence, "measured_fps": self.fps}
        frames.write_atomic(self.directory, frames.STATUS_FILE,
                            json.dumps(doc).encode("utf-8"))

    def write_raw(self, blob: bytes) -> None:
        """Put arbitrary bytes where a frame belongs (invalid-data tests)."""
        frames.write_atomic(self.directory, frames.FRAME_FILE, blob)

    def stop(self, *, clean: bool = True) -> None:
        """``clean`` removes the frame and says "stopped"; otherwise just vanish,
        the way a killed process does."""
        if not clean:
            return
        try:
            (self.directory / frames.FRAME_FILE).unlink()
        except OSError:
            pass
        self.write_status("stopped", "producer_stopped")

    def run(self, seconds: float = 0.0) -> None:
        """Publish at ``fps`` until ``seconds`` elapse (0 = until interrupted)."""
        started = time.monotonic()
        self.write_status("starting", "waiting_for_first_frame")
        try:
            while not seconds or time.monotonic() - started < seconds:
                self.publish()
                self.write_status("running")
                time.sleep(1.0 / self.fps)
        except KeyboardInterrupt:
            pass
        finally:
            self.stop(clean=True)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--dir", default=frames.default_runtime_dir(),
                        help="preview runtime directory (default: the shared one)")
    parser.add_argument("--fps", type=float, default=5.0)
    parser.add_argument("--seconds", type=float, default=0.0,
                        help="stop after this long (0 = until Ctrl+C)")
    parser.add_argument("--size", default="320x180")
    args = parser.parse_args(argv)
    width, height = (int(v) for v in args.size.lower().split("x", 1))
    producer = FakeProducer(args.dir, fps=args.fps, size=(width, height))
    print(f"[fake-preview] TEST FIXTURE frames -> {producer.directory} "
          f"at {args.fps:g} fps, session {producer.session_id}", flush=True)
    producer.run(args.seconds)
    return 0


if __name__ == "__main__":
    sys.exit(main())
