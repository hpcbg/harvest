"""
The dashboard half of the browser preview: one poller, one copy of the newest
JPEG, and an honest answer to "is this picture live?".

ONE UPSTREAM READ FOR EVERY VIEWER.  A single thread watches the runtime
directory; HTTP handler threads only ever read what it stored.  Ten browsers
cost one ``stat`` loop and ten sockets, not ten captures.

FRESHNESS IS MEASURED HERE, on this process's MONOTONIC clock, from the moment
a NEW (session, sequence) arrived -- plus however old that frame already was
when it was first seen.  Re-reading the same file can therefore never make an
old frame young again, and a file left behind by a previous session is old the
instant it is found: it is reported, never served.

STATES (``status()['state']``):

    disabled     the relay or the producer was switched off on purpose
    starting     a producer is alive but has not delivered a usable frame yet
    live         the newest frame is fresher than ``stale_after_s``
    stale        there WAS a live picture in this session and it stopped
    unavailable  no producer is feeding this directory
    error        the producer reports a fault, or what it writes is not a frame

Pure stdlib.  No Isaac, no fleet, no HTTP: ``server.py`` owns the sockets.
"""
from __future__ import annotations

import os
import threading
import time
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Tuple

from . import frames

STATES = ("disabled", "starting", "live", "stale", "unavailable", "error")

#: A frame is live for at least this long, or three frame intervals if longer.
MIN_STALE_AFTER_S = 5.0
#: The producer's heartbeat is rewritten every second; this many seconds of
#: silence means it is gone (or frozen), not merely between frames.
HEARTBEAT_STALE_S = 5.0

DEFAULT_MAX_VIEWERS = 8
MAX_VIEWERS_ENV = "HARVEST_PREVIEW_MAX_VIEWERS"
RELAY_ENV = "HARVEST_PREVIEW_RELAY"

#: What each reason means to a person, and -- separately -- what an operator
#: can do about it.  Fixed text: nothing a producer writes is echoed verbatim.
MESSAGES: Dict[str, Tuple[str, str]] = {
    "no_producer": (
        "No live camera is connected.",
        "Start the farm simulator with ./run_harvest_dashboard.sh isaac "
        "(needs Isaac Sim and a GPU on this host)."),
    "previous_session": (
        "No live camera is connected.",
        "Only a frame from an earlier simulator session was found; it is not "
        "shown. Start Isaac Sim with ./run_harvest_dashboard.sh isaac."),
    "producer_stopped": (
        "No live camera is connected — the simulator was stopped.",
        "Restart it with ./run_harvest_dashboard.sh isaac-restart."),
    "producer_silent": (
        "Camera lost — the simulator stopped sending frames.",
        "Check ./run_harvest_dashboard.sh status and the Isaac log; "
        "./run_harvest_dashboard.sh isaac-restart restarts only the simulator."),
    "frames_stopped": (
        "The simulator is running but has not delivered a new camera frame.",
        "It may be rebuilding the scene. If this persists, check the Isaac log "
        "for [harvest-preview] warnings."),
    "waiting_for_scene": (
        "Waiting for the first camera frame — the simulator has not built the "
        "farm yet.",
        "The farm appears once the Isaac bridge delivers HARVEST's scene; the "
        "Diagnostics tab shows the bridge state."),
    "waiting_for_first_frame": (
        "Waiting for the first camera frame.",
        "The renderer is still warming up; the first launch compiles shaders "
        "and can take a few minutes."),
    "preview_disabled": (
        "The browser preview was switched off for this simulator run.",
        "Restart Isaac Sim without HARVEST_ISAAC_PREVIEW=0."),
    "relay_disabled": (
        "The browser preview is switched off on this server.",
        "Restart the dashboard without HARVEST_PREVIEW_RELAY=0."),
    "encoder_unavailable": (
        "The simulator cannot encode camera frames.",
        "Pillow is missing from Isaac Sim's Python; install it with "
        "<ISAAC_SIM_ROOT>/python.sh -m pip install pillow, then restart Isaac."),
    "no_viewport": (
        "The simulator has no viewport to capture.",
        "Start Isaac Sim through scripts/run_isaac_sim.sh with "
        "HARVEST_ISAAC_VIEW_MODE=none, webrtc or desktop."),
    "camera_not_selected": (
        "The simulator's viewport is not showing the farm camera.",
        "The farm camera is selected after every scene build; check the Isaac "
        "log for 'spectator camera not selected'."),
    "capture_failed": (
        "The simulator could not capture the farm camera.",
        "Check the Isaac log for [harvest-preview] warnings."),
    "blank_frame": (
        "The simulator is rendering blank frames.",
        "Check the Isaac log for renderer (RTX / Vulkan / GPU memory) errors."),
    "encode_failed": (
        "The simulator could not encode a camera frame.",
        "Check the Isaac log for [harvest-preview] warnings."),
    "write_failed": (
        "The simulator could not publish camera frames.",
        "Check that the preview runtime directory exists and is writable by "
        "the user running Isaac Sim."),
    "invalid_frame": (
        "The camera data on this server is not a valid frame.",
        "Something other than the HARVEST simulator is writing to the preview "
        "runtime directory; restart Isaac Sim."),
}


def stale_after_s(target_fps: Optional[float]) -> float:
    """Five seconds, or three frame intervals, whichever is longer."""
    try:
        fps = float(target_fps) if target_fps else 0.0
    except (TypeError, ValueError):
        fps = 0.0
    return max(MIN_STALE_AFTER_S, 3.0 / fps) if fps > 0 else MIN_STALE_AFTER_S


def max_viewers_from_env() -> int:
    raw = (os.environ.get(MAX_VIEWERS_ENV) or "").strip()
    try:
        value = int(raw) if raw else DEFAULT_MAX_VIEWERS
    except ValueError:
        return DEFAULT_MAX_VIEWERS
    return min(64, max(1, value))


class PreviewRelay:
    """Latest-frame store with freshness, fed by one directory poller."""

    def __init__(self, directory: Optional[str] = None, *, enabled: bool = True,
                 max_viewers: int = DEFAULT_MAX_VIEWERS, poll_s: float = 0.05,
                 idle_poll_s: float = 0.5,
                 monotonic: Callable[[], float] = time.monotonic,
                 wall: Callable[[], float] = time.time) -> None:
        self.directory = Path(directory or frames.default_runtime_dir())
        self.enabled = bool(enabled)
        self.max_viewers = int(max_viewers)
        self._poll_s, self._idle_poll_s = float(poll_s), float(idle_poll_s)
        self._mono, self._wall = monotonic, wall
        self._cond = threading.Condition()
        self._thread: Optional[threading.Thread] = None
        self._closed = False
        # ---- everything below is guarded by self._cond ----------------------
        self._frame: Optional[frames.Frame] = None
        self._generation = 0            # relay-local: +1 per accepted frame
        self._received_mono = 0.0
        self._initial_age_s = 0.0
        self._seen_fresh_session: Optional[str] = None   # session that WAS live here
        self._frame_sig: Optional[Tuple[int, int, int]] = None
        self._status: Optional[Dict[str, Any]] = None
        self._status_seen_mono = 0.0    # when a NEW heartbeat value was last read
        self._status_initial_age_s = 0.0
        self._status_heartbeat: Optional[float] = None
        self._invalid = 0
        self._invalid_latest = False
        self._viewers = 0
        self._last_interest = monotonic()

    # ------------------------------------------------------------ lifecycle --
    def start(self) -> "PreviewRelay":
        if self.enabled and self._thread is None:
            self._thread = threading.Thread(target=self._run, name="preview-relay",
                                            daemon=True)
            self._thread.start()
        return self

    def close(self) -> None:
        with self._cond:
            self._closed = True
            self._cond.notify_all()
        if self._thread is not None:
            self._thread.join(timeout=2.0)

    @property
    def closed(self) -> bool:
        return self._closed

    def _run(self) -> None:
        while not self._closed:
            try:
                self.poll_once()
            except Exception:                              # noqa: BLE001
                pass                    # a poller that dies takes the view with it
            with self._cond:
                busy = (self._viewers > 0
                        or self._mono() - self._last_interest < 10.0)
            time.sleep(self._poll_s if busy else self._idle_poll_s)

    # --------------------------------------------------------------- poller --
    def poll_once(self) -> None:
        """Look at the directory once.  Public so tests can drive time by hand."""
        self._poll_status()
        self._poll_frame()

    def _poll_status(self) -> None:
        doc = frames.read_status(self.directory / frames.STATUS_FILE)
        now = self._mono()
        with self._cond:
            if doc is None:
                self._status = None
                self._status_heartbeat = None
                return
            heartbeat = doc.get("heartbeat_unix")
            if not isinstance(heartbeat, (int, float)):
                self._status = None
                return
            if heartbeat != self._status_heartbeat:
                # A heartbeat value this relay has not seen: start its clock,
                # crediting however old it already claims to be.
                self._status_heartbeat = float(heartbeat)
                self._status_seen_mono = now
                self._status_initial_age_s = max(0.0, self._wall() - float(heartbeat))
            self._status = doc

    def _poll_frame(self) -> None:
        path = self.directory / frames.FRAME_FILE
        try:
            st = path.stat()
        except OSError:
            with self._cond:
                # The file is GONE: a producer removes it when it starts and
                # when it stops, so this is a deliberate statement, not a lapse.
                if self._frame is not None or self._frame_sig is not None:
                    self._frame, self._frame_sig = None, None
                    self._seen_fresh_session = None
                    self._invalid_latest = False
                    self._cond.notify_all()
            return
        sig = (st.st_mtime_ns, st.st_size, st.st_ino)
        with self._cond:
            if sig == self._frame_sig:
                return                  # the same file: reading it again refreshes nothing
        if st.st_size > frames.MAX_JPEG_BYTES + frames.MAX_HEADER_BYTES + 64:
            self._reject(sig)
            return
        try:
            frame = frames.unpack_frame(path.read_bytes())
        except OSError:
            return                      # replaced under us; the next poll sees it
        except frames.FrameError:
            self._reject(sig)
            return
        now = self._mono()
        with self._cond:
            self._frame_sig = sig
            self._invalid_latest = False
            current = self._frame
            if current is not None and current.session_id == frame.session_id \
                    and frame.sequence <= current.sequence:
                return                  # not newer: never resets the clock
            self._frame = frame
            self._generation += 1
            self._received_mono = now
            self._initial_age_s = max(0.0, self._wall() - frame.captured_unix)
            if self._initial_age_s <= self._stale_after_locked():
                self._seen_fresh_session = frame.session_id
            self._cond.notify_all()

    def _reject(self, sig: Tuple[int, int, int]) -> None:
        with self._cond:
            self._frame_sig = sig
            self._invalid += 1
            self._invalid_latest = True

    # -------------------------------------------------------------- reading --
    def _stale_after_locked(self) -> float:
        return stale_after_s((self._status or {}).get("target_fps"))

    def _frame_age_locked(self) -> Optional[float]:
        if self._frame is None:
            return None
        return self._initial_age_s + (self._mono() - self._received_mono)

    def _fresh_locked(self) -> bool:
        age = self._frame_age_locked()
        return age is not None and age <= self._stale_after_locked()

    def _heartbeat_age_locked(self) -> Optional[float]:
        if self._status is None or self._status_heartbeat is None:
            return None
        return self._status_initial_age_s + (self._mono() - self._status_seen_mono)

    def touch(self) -> None:
        """Someone is looking: keep polling at the fast rate for a while."""
        with self._cond:
            self._last_interest = self._mono()

    def current(self) -> Optional[Tuple[int, frames.Frame]]:
        """``(generation, frame)`` when a FRESH frame exists, else None."""
        with self._cond:
            self._last_interest = self._mono()
            if self.enabled and self._fresh_locked():
                return self._generation, self._frame
            return None

    def wait_newer(self, generation: int, timeout: float
                   ) -> Optional[Tuple[int, frames.Frame]]:
        """Block up to ``timeout`` for a frame newer than ``generation``."""
        deadline = self._mono() + timeout
        with self._cond:
            while not self._closed:
                if self._generation != generation and self._frame is not None \
                        and self._fresh_locked():
                    return self._generation, self._frame
                remaining = deadline - self._mono()
                if remaining <= 0:
                    return None
                self._cond.wait(min(remaining, 0.5))
            return None

    def is_fresh(self) -> bool:
        with self._cond:
            return self.enabled and self._fresh_locked()

    # -------------------------------------------------------------- viewers --
    def acquire_viewer(self) -> bool:
        with self._cond:
            if self._closed or self._viewers >= self.max_viewers:
                return False
            self._viewers += 1
            return True

    def release_viewer(self) -> None:
        with self._cond:
            self._viewers = max(0, self._viewers - 1)

    @property
    def viewers(self) -> int:
        with self._cond:
            return self._viewers

    # --------------------------------------------------------------- status --
    def status(self) -> Dict[str, Any]:
        """The preview half of ``GET /api/visualization``.  Memory only: no I/O."""
        with self._cond:
            self._last_interest = self._mono()
            frame = self._frame
            fresh = self.enabled and self._fresh_locked()
            age = self._frame_age_locked()
            status = self._status or {}
            hb_age = self._heartbeat_age_locked()
            producer_alive = hb_age is not None and hb_age <= HEARTBEAT_STALE_S
            pstate = status.get("state") if producer_alive else None
            preason = status.get("reason") if producer_alive else None
            if preason not in frames.REASONS:
                preason = None
            was_live_here = (frame is not None
                             and self._seen_fresh_session == frame.session_id)

            if not self.enabled:
                state, reason = "disabled", "relay_disabled"
            elif fresh:
                state, reason = "live", None
            elif self._invalid_latest:
                state, reason = "error", "invalid_frame"
            elif pstate == "disabled":
                state, reason = "disabled", "preview_disabled"
            elif pstate == "error":
                state, reason = "error", preason or "capture_failed"
            elif pstate == "stopped":
                state, reason = "unavailable", "producer_stopped"
            elif pstate in ("starting", "running"):
                if was_live_here and frame.session_id == status.get("session_id"):
                    state, reason = "stale", "frames_stopped"
                else:
                    state = "starting"
                    reason = preason or "waiting_for_first_frame"
            elif was_live_here:
                state, reason = "stale", "producer_silent"
            elif frame is not None:
                state, reason = "unavailable", "previous_session"
            elif self._status is not None and status.get("state") == "stopped":
                state, reason = "unavailable", "producer_stopped"
            else:
                state, reason = "unavailable", "no_producer"

            message, fix = MESSAGES.get(reason, ("", "")) if reason else ("", "")
            # A frame that was never live in this relay's lifetime describes
            # nothing a viewer can see, so its details are withheld too.
            show = frame is not None and (fresh or was_live_here)
            return {
                "state": state,
                "reason": reason,
                "message": message or None,
                "operator_fix": fix or None,
                "session_id": frame.session_id if show else (
                    status.get("session_id") if producer_alive else None),
                "sequence": frame.sequence if show else None,
                "age_ms": int(round(age * 1000)) if (show and age is not None) else None,
                "width": frame.width if show else None,
                "height": frame.height if show else None,
                "source": (frame.source if show else
                           (status.get("source") if producer_alive
                            and status.get("source") in frames.SOURCES else None)),
                "target_fps": (status.get("target_fps")
                               if producer_alive else None),
                "measured_fps": (status.get("measured_fps")
                                 if producer_alive else None),
                "stale_after_ms": int(self._stale_after_locked() * 1000),
                "viewers": self._viewers,
                "max_viewers": self.max_viewers,
                "transport": "mjpeg",
            }


__all__ = ["PreviewRelay", "STATES", "MESSAGES", "stale_after_s",
           "max_viewers_from_env", "MIN_STALE_AFTER_S", "HEARTBEAT_STALE_S",
           "DEFAULT_MAX_VIEWERS", "MAX_VIEWERS_ENV", "RELAY_ENV"]
