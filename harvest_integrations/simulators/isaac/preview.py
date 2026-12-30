"""
Browser preview capture for Isaac Sim 6.0.1 -- the ONLY place that reads pixels
out of Kit for the dashboard's Live Farm view.

WHAT IS CAPTURED.  The active viewport's own render product, while (and only
while) that viewport is showing ``/World/HarvestFieldCamera`` -- the camera
``scene.py`` authors and ``streaming.select_spectator_camera`` selects after
every stage build.  It is the same picture the desktop window and the WebRTC
stream show.  No second render product is created, so the preview adds no
second render of the scene; no desktop is mirrored; nothing is synthesised.

VERIFIED AGAINST THE INSTALLED 6.0.1 BUILD (headless, no stream, RTX 4090):

  * ``omni.kit.viewport.utility.get_active_viewport()`` returns a viewport in
    every view mode, including ``HARVEST_ISAAC_VIEW_MODE=none`` (1280x720);
  * ``capture_viewport_to_buffer(viewport, callback)`` calls back ON THE
    SIMULATION THREAD during ``SimulationApp.update()`` with
    ``(capsule, byte_size, width, height, TextureFormat.RGBA8_UNORM)``;
  * rows are top-first and bytes are R, G, B, A (checked with coloured cubes:
    red on the left, blue on the right, green above);
  * copying a 1280x720 frame out of the capsule takes about 0.9 ms;
  * the viewport object survives ``create_new_stage`` but its camera is reset
    to ``/OmniverseKit_Persp`` -- hence ``on_stage_built``.

THREADS.  Every Kit call here happens on the simulation thread, from
``tick()`` or from the capture callback.  The callback copies the pixels once
and hands the copy to ``FramePublisher``, whose worker does the JPEG encode and
the file write.  ``tick()`` never waits for either.

FAILURE IS NOT FATAL.  Anything that goes wrong is recorded as a state with a
reason, logged at most twice a minute, and the farm keeps running.
"""
from __future__ import annotations

import ctypes
import time
from typing import Any, Dict, Optional

from harvest_integrations.visualization.producer import (FramePublisher,
                                                         PreviewSettings)

from . import streaming

_LOG = "[harvest-isaac]"

#: A capture that has not called back after this long is considered lost (a
#: stage rebuild discards it) and another may be scheduled.
_CAPTURE_TIMEOUT_S = 2.0


class ViewportPreview:
    """Throttled capture of the spectator camera into a ``FramePublisher``."""

    def __init__(self, settings: PreviewSettings,
                 camera_path: str = streaming.SPECTATOR_CAMERA) -> None:
        self.settings = settings
        self.camera_path = camera_path
        self.publisher = FramePublisher(settings, source="isaac")
        self._period = 1.0 / settings.fps
        self._next_at = 0.0
        self._pending_since: Optional[float] = None
        self._viewport: Any = None
        self._capture: Any = None
        self._stage_built = False
        self._closed = False
        self.captures_requested = 0
        self.captures_delivered = 0
        ctypes.pythonapi.PyCapsule_GetPointer.restype = ctypes.c_void_p
        ctypes.pythonapi.PyCapsule_GetPointer.argtypes = [ctypes.py_object,
                                                          ctypes.c_char_p]

    def start(self) -> "ViewportPreview":
        self.publisher.start()
        return self

    @property
    def active(self) -> bool:
        return not self._closed and self.publisher.accepting

    # --------------------------------------------------- simulation thread --
    def on_stage_built(self, camera_selected: bool) -> None:
        """Re-attach after a stage replacement.

        ``build_world`` has just re-selected the spectator camera (or failed
        to).  Any capture scheduled against the old stage is forgotten, the
        viewport is looked up again, and the next ``tick`` captures at once.
        """
        self._stage_built = True
        self._viewport = None
        self._capture = None
        self._pending_since = None
        self._next_at = 0.0
        if not camera_selected:
            self.publisher.note("error", "camera_not_selected")

    def tick(self) -> None:
        """Call once per simulation-loop iteration.  Returns immediately unless
        a frame is due, and even then only SCHEDULES a capture."""
        if not self.active:
            return
        now = time.monotonic()
        if now < self._next_at:
            return
        if self._pending_since is not None:
            if now - self._pending_since < _CAPTURE_TIMEOUT_S:
                return                      # the last one has not come back yet
            self._pending_since = None
        self._next_at = now + self._period
        try:
            from omni.kit.viewport.utility import (              # noqa: PLC0415
                capture_viewport_to_buffer, get_active_viewport)

            if self._viewport is None:
                self._viewport = get_active_viewport()
            viewport = self._viewport
            if viewport is None:
                self.publisher.note("error", "no_viewport")
                return
            if str(viewport.camera_path) != self.camera_path:
                # Never publish Kit's default perspective view as "the farm".
                if self._stage_built:
                    self.publisher.note("error", "camera_not_selected")
                else:
                    self.publisher.note("starting", "waiting_for_scene")
                return
            self._capture = capture_viewport_to_buffer(viewport, self._on_capture)
            self._pending_since = now
            self.captures_requested += 1
        except Exception as exc:                                 # noqa: BLE001
            self._viewport = None
            self.publisher.note("error", "capture_failed",
                                f"{type(exc).__name__}: {exc}")

    def _on_capture(self, capsule: Any, byte_size: int, width: int, height: int,
                    texture_format: Any, *_extra: Any) -> None:
        """Kit's capture callback: one bounded copy, then hand off."""
        self._pending_since = None
        if self._closed:
            return
        try:
            if "RGBA8" not in str(texture_format):
                raise ValueError(f"unexpected texture format {texture_format}")
            width, height, byte_size = int(width), int(height), int(byte_size)
            if width <= 0 or height <= 0 or byte_size < width * height * 4:
                raise ValueError(f"short buffer: {byte_size} bytes for "
                                 f"{width}x{height}")
            pointer = ctypes.pythonapi.PyCapsule_GetPointer(capsule, None)
            if not pointer:
                raise ValueError("capture returned a null buffer")
            # THE SAFE COPY: the capsule's memory belongs to Kit and is only
            # valid inside this callback.
            pixels = ctypes.string_at(pointer, width * height * 4)
            self.captures_delivered += 1
            self.publisher.submit(pixels, width, height)
        except Exception as exc:                                 # noqa: BLE001
            self.publisher.note("error", "capture_failed",
                                f"{type(exc).__name__}: {exc}")

    # ------------------------------------------------------------ shutdown --
    def close(self) -> None:
        """Stop capturing and stop the worker.  Idempotent; never raises."""
        if self._closed:
            return
        self._closed = True
        self._viewport = None
        self._capture = None
        try:
            self.publisher.close()
        except Exception:                                        # noqa: BLE001
            pass

    def stats(self) -> Dict[str, Any]:
        out = self.publisher.stats()
        out.update({"enabled": self.settings.enabled,
                    "captures_requested": self.captures_requested,
                    "captures_delivered": self.captures_delivered,
                    "target_fps": self.settings.fps})
        return out


__all__ = ["ViewportPreview"]
