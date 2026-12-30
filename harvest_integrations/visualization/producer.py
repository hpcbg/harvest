"""
The producer half of the browser preview: settings, and a bounded worker that
turns raw pixels into the files ``frames.py`` describes.

THE CONTRACT WITH THE SIMULATION THREAD.  ``FramePublisher.submit`` is the only
call the simulation loop makes per frame, and it does three things: takes a
lock for a pointer swap, stores the newest pixel buffer, and returns.  It never
encodes, never touches a disk and never waits for a viewer.  If the worker is
still busy with the previous frame, the previous PENDING frame is dropped and
counted -- the preview is allowed to lose frames, the farm is not allowed to
lose time.

ONE ENCODE PER FRAME, however many browsers are watching: the worker writes one
JPEG, and every viewer of the dashboard's relay is handed those same bytes.

No Kit import and no HTTP here.  Pillow is imported lazily by the worker, in
the process that actually encodes -- Isaac Sim's bundled Python ships it
(verified: Pillow 12.2.0 in Isaac Sim 6.0.1) -- so this module still imports in
an environment without it and reports ``encoder_unavailable`` instead of
crashing the simulator.
"""
from __future__ import annotations

import io
import json
import os
import threading
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Mapping, Optional, Tuple

from . import frames

_LOG = "[harvest-preview]"

ENABLE_ENV = "HARVEST_ISAAC_PREVIEW"
FPS_ENV = "HARVEST_ISAAC_PREVIEW_FPS"
QUALITY_ENV = "HARVEST_ISAAC_PREVIEW_QUALITY"
SIZE_ENV = "HARVEST_ISAAC_PREVIEW_SIZE"

DEFAULT_FPS = 5.0
DEFAULT_QUALITY = 75
DEFAULT_SIZE = (960, 540)

#: How often the worker rewrites status.json when nothing else happens.
HEARTBEAT_S = 1.0
#: The same failure is logged at most this often.
LOG_EVERY_S = 30.0


@dataclass(frozen=True)
class PreviewSettings:
    """Validated preview tunables.  A bad value is an error, not a silent default
    (the same convention as ``streaming.StreamingConfig``): it is caught before
    Kit boots, in milliseconds."""

    enabled: bool = True
    fps: float = DEFAULT_FPS
    quality: int = DEFAULT_QUALITY
    #: The frame is scaled DOWN to fit inside this box, proportions preserved.
    #: It is never stretched and never enlarged.
    max_width: int = DEFAULT_SIZE[0]
    max_height: int = DEFAULT_SIZE[1]
    directory: str = ""

    @staticmethod
    def from_env(env: Optional[Mapping[str, str]] = None, *,
                 default_enabled: bool = True) -> "PreviewSettings":
        env = os.environ if env is None else env
        problems = []

        raw = (env.get(ENABLE_ENV) or "").strip().lower()
        if raw == "":
            enabled = default_enabled
        elif raw in ("1", "true", "yes", "on"):
            enabled = True
        elif raw in ("0", "false", "no", "off"):
            enabled = False
        else:
            enabled = default_enabled
            problems.append(f"{ENABLE_ENV}={raw!r} is not 0 or 1")

        fps = DEFAULT_FPS
        raw = (env.get(FPS_ENV) or "").strip()
        if raw:
            try:
                fps = float(raw)
                if not 0.2 <= fps <= 30.0:
                    raise ValueError
            except ValueError:
                problems.append(f"{FPS_ENV}={raw!r} must be a number from 0.2 to 30")

        quality = DEFAULT_QUALITY
        raw = (env.get(QUALITY_ENV) or "").strip()
        if raw:
            try:
                quality = int(raw)
                if not 30 <= quality <= 95:
                    raise ValueError
            except ValueError:
                problems.append(f"{QUALITY_ENV}={raw!r} must be an integer from 30 to 95")

        width, height = DEFAULT_SIZE
        raw = (env.get(SIZE_ENV) or "").strip().lower()
        if raw:
            try:
                w, h = (int(part) for part in raw.split("x", 1))
                if not (160 <= w <= 1920 and 90 <= h <= 1080):
                    raise ValueError
                width, height = w, h
            except ValueError:
                problems.append(f"{SIZE_ENV}={raw!r} must look like 960x540, "
                                "between 160x90 and 1920x1080")

        if problems:
            raise ValueError("Isaac preview configuration is invalid:\n  - "
                             + "\n  - ".join(problems))
        return PreviewSettings(enabled=enabled, fps=fps, quality=quality,
                               max_width=width, max_height=height,
                               directory=frames.default_runtime_dir())

    def describe(self) -> str:
        if not self.enabled:
            return f"disabled ({ENABLE_ENV}=0)"
        return (f"MJPEG, up to {self.max_width}x{self.max_height} at "
                f"{self.fps:g} fps, JPEG quality {self.quality}")


def fit_within(width: int, height: int, max_width: int, max_height: int
               ) -> Tuple[int, int]:
    """The largest size with the SAME proportions that fits the box; never larger
    than the source."""
    scale = min(max_width / width, max_height / height, 1.0)
    return max(1, round(width * scale)), max(1, round(height * scale))


class EncoderUnavailable(RuntimeError):
    pass


class BlankFrame(RuntimeError):
    """A uniform frame -- what a renderer returns before its first real one."""


def encode_rgba_to_jpeg(pixels: bytes, width: int, height: int, *, quality: int,
                        max_width: int, max_height: int) -> Tuple[bytes, int, int]:
    """RGBA8 rows, top row first -> (JPEG bytes, width, height).

    That layout is what Isaac Sim 6.0.1's viewport capture delivers (verified on
    the installed build: ``TextureFormat.RGBA8_UNORM``, origin top-left).
    """
    try:
        from PIL import Image                            # noqa: PLC0415
    except ImportError as exc:
        raise EncoderUnavailable(str(exc)) from exc
    if len(pixels) < width * height * 4:
        raise ValueError("pixel buffer shorter than width*height*4")
    image = Image.frombuffer("RGBA", (width, height), pixels, "raw", "RGBA", 0, 1)
    image = image.convert("RGB")
    if all(low == high for low, high in image.getextrema()):
        raise BlankFrame()
    out_w, out_h = fit_within(width, height, max_width, max_height)
    if (out_w, out_h) != (width, height):
        image = image.resize((out_w, out_h), Image.BILINEAR)
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=int(quality), optimize=False)
    return buffer.getvalue(), out_w, out_h


class FramePublisher:
    """Encodes the newest submitted frame on a worker and publishes it.

    ``encoder`` is injectable so the bounded-queue behaviour is testable without
    Pillow or a GPU; production uses :func:`encode_rgba_to_jpeg`.
    """

    def __init__(self, settings: PreviewSettings, *, source: str = "isaac",
                 encoder: Optional[Callable[..., Tuple[bytes, int, int]]] = None,
                 log: Optional[Callable[[str], None]] = None) -> None:
        if source not in frames.SOURCES:
            raise ValueError(f"unknown preview source {source!r}")
        self.settings = settings
        self.source = source
        self.session_id = uuid.uuid4().hex[:16]
        self.directory = Path(settings.directory or frames.default_runtime_dir())
        self._encoder = encoder or encode_rgba_to_jpeg
        self._log = log or (lambda line: print(line, flush=True))
        self._cond = threading.Condition()
        self._pending: Optional[Tuple[bytes, int, int, float]] = None
        self._stop = False
        self._thread: Optional[threading.Thread] = None
        self._logged: Dict[str, float] = {}
        # Reported state.  Written by both threads under the condition's lock.
        self._state = "starting"
        self._reason = "waiting_for_scene"
        self._accepting = True
        self._owns_directory = True
        self.sequence = 0
        self.dropped = 0
        self.encode_ms = 0.0
        self._stamps: list = []

    # ------------------------------------------------------------ lifecycle --
    def start(self) -> "FramePublisher":
        """Create the directory if needed and start the worker.  Never raises:
        a preview that cannot start is reported, and the farm carries on."""
        try:
            self.directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        except OSError as exc:
            self._fail("write_failed", f"cannot create the preview directory: {exc}")
            self._accepting = False
            return self
        other = self._other_live_producer()
        if other:
            # Two simulators writing one directory would interleave two farms
            # into one picture.  The second one stays out, and says so locally.
            self._accepting = False
            self._owns_directory = False
            self._log(f"{_LOG} WARNING: another preview producer (pid {other}) is "
                      "already publishing here; this process publishes no preview")
            return self
        if not self.settings.enabled:
            # Say so in the directory, so the dashboard can explain WHY there is
            # no picture instead of guessing.
            # The worker still runs, only to keep that notice's heartbeat fresh:
            # written once it would look like a dead producer five seconds
            # later and the dashboard would fall back to "no camera".
            self._state, self._reason, self._accepting = "disabled", "preview_disabled", False
        self._remove(frames.FRAME_FILE)        # never inherit another session's frame
        self._write_status()
        self._thread = threading.Thread(target=self._run, name="harvest-preview",
                                        daemon=True)
        self._thread.start()
        return self

    def close(self) -> None:
        """Stop the worker and leave the directory saying so.  Idempotent."""
        with self._cond:
            if self._stop:
                return
            self._stop = True
            self._pending = None
            self._cond.notify_all()
        if self._thread is not None:
            self._thread.join(timeout=3.0)
        if not self._owns_directory:
            return
        self._state, self._reason = "stopped", "producer_stopped"
        self._remove(frames.FRAME_FILE)
        self._write_status()

    # ---------------------------------------------------- simulation thread --
    @property
    def accepting(self) -> bool:
        """False once capturing is pointless (disabled, no encoder, closed)."""
        return self._accepting and not self._stop

    def submit(self, pixels: bytes, width: int, height: int) -> bool:
        """Hand over the newest RGBA frame.  Non-blocking; may supersede one."""
        if not self.accepting:
            return False
        with self._cond:
            if self._pending is not None:
                self.dropped += 1
            self._pending = (pixels, int(width), int(height), time.time())
            self._cond.notify()
        return True

    def note(self, state: str, reason: str, detail: str = "") -> None:
        """Record why there is no picture (non-blocking; the worker writes it)."""
        if detail:
            self._log_limited(reason, detail)
        with self._cond:
            if self._state == "disabled":
                return
            self._state, self._reason = state, reason

    # --------------------------------------------------------------- worker --
    def _run(self) -> None:
        last_status = 0.0
        while True:
            with self._cond:
                if self._pending is None and not self._stop:
                    self._cond.wait(HEARTBEAT_S)
                if self._stop:
                    return
                job, self._pending = self._pending, None
            if job is not None:
                self._encode_and_publish(*job)
            now = time.monotonic()
            if now - last_status >= HEARTBEAT_S:
                self._write_status()
                last_status = now

    def _encode_and_publish(self, pixels: bytes, width: int, height: int,
                            captured_unix: float) -> None:
        started = time.perf_counter()
        try:
            jpeg, out_w, out_h = self._encoder(
                pixels, width, height, quality=self.settings.quality,
                max_width=self.settings.max_width,
                max_height=self.settings.max_height)
        except EncoderUnavailable as exc:
            self._accepting = False
            self._fail("encoder_unavailable",
                       f"Pillow is not importable in this interpreter ({exc}); "
                       "the preview is off, the farm is unaffected")
            return
        except BlankFrame:
            with self._cond:
                if self._state != "running":
                    self._state, self._reason = "starting", "waiting_for_first_frame"
            return
        except Exception as exc:                          # noqa: BLE001
            self._fail("encode_failed", f"{type(exc).__name__}: {exc}")
            return
        try:
            blob = frames.pack_frame(
                session_id=self.session_id, sequence=self.sequence + 1,
                width=out_w, height=out_h, captured_unix=captured_unix,
                source=self.source, jpeg=jpeg)
            frames.write_atomic(self.directory, frames.FRAME_FILE, blob)
        except (OSError, frames.FrameError) as exc:
            self._fail("write_failed", f"{type(exc).__name__}: {exc}")
            return
        self.encode_ms = (time.perf_counter() - started) * 1000.0
        now = time.monotonic()
        with self._cond:
            self.sequence += 1
            self._state, self._reason = "running", ""
            self._stamps = [s for s in self._stamps if now - s <= 5.0] + [now]
        if self.sequence == 1:
            self._write_status()               # "ready" is visible at once
            self._log(f"{_LOG} first frame published: {out_w}x{out_h}, "
                      f"{len(jpeg)} bytes, session {self.session_id}")

    # -------------------------------------------------------------- helpers --
    def _other_live_producer(self) -> Optional[int]:
        """The pid of a different, running process whose heartbeat here is fresh."""
        doc = frames.read_status(self.directory / frames.STATUS_FILE)
        if not doc or doc.get("state") in ("stopped", "disabled"):
            return None
        pid, beat = doc.get("pid"), doc.get("heartbeat_unix")
        if not isinstance(pid, int) or pid == os.getpid() \
                or not isinstance(beat, (int, float)):
            return None
        if time.time() - beat > 3.0 * HEARTBEAT_S:
            return None
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return None
        except OSError:
            pass                        # exists, owned by someone else
        return pid

    def measured_fps(self) -> float:
        with self._cond:
            stamps = list(self._stamps)
        if len(stamps) < 2 or stamps[-1] <= stamps[0]:
            return 0.0
        return round((len(stamps) - 1) / (stamps[-1] - stamps[0]), 2)

    def stats(self) -> Dict[str, Any]:
        return {"state": self._state, "reason": self._reason or None,
                "session_id": self.session_id, "frames_published": self.sequence,
                "frames_dropped": self.dropped,
                "measured_fps": self.measured_fps(),
                "encode_ms": round(self.encode_ms, 2)}

    def _fail(self, reason: str, detail: str) -> None:
        self._log_limited(reason, detail)
        with self._cond:
            self._state, self._reason = "error", reason

    def _log_limited(self, key: str, detail: str) -> None:
        now = time.monotonic()
        if now - self._logged.get(key, -LOG_EVERY_S) >= LOG_EVERY_S:
            self._logged[key] = now
            self._log(f"{_LOG} WARNING: {key}: {detail}")

    def _write_status(self) -> None:
        doc = {
            "schema": frames.SCHEMA, "session_id": self.session_id,
            "source": self.source, "state": self._state,
            "reason": self._reason or None,
            "heartbeat_unix": round(time.time(), 3), "pid": os.getpid(),
            "target_fps": self.settings.fps, "quality": self.settings.quality,
            "max_width": self.settings.max_width,
            "max_height": self.settings.max_height,
            "frames_published": self.sequence, "frames_dropped": self.dropped,
            "measured_fps": self.measured_fps(),
            "encode_ms": round(self.encode_ms, 2),
        }
        try:
            frames.write_atomic(self.directory, frames.STATUS_FILE,
                                json.dumps(doc).encode("utf-8"))
        except OSError as exc:
            self._log_limited("status_write", f"{type(exc).__name__}: {exc}")

    def _remove(self, name: str) -> None:
        try:
            (self.directory / name).unlink()
        except OSError:
            pass


__all__ = [
    "PreviewSettings", "FramePublisher", "EncoderUnavailable", "BlankFrame",
    "encode_rgba_to_jpeg", "fit_within", "ENABLE_ENV", "FPS_ENV", "QUALITY_ENV",
    "SIZE_ENV", "DEFAULT_FPS", "DEFAULT_QUALITY", "DEFAULT_SIZE",
]
