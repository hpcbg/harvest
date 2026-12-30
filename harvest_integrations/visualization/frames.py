"""
The preview wire format: two small files in one private runtime directory.

WHY FILES.  Isaac Sim runs on the HOST; the dashboard normally runs in the
``harvest`` container on a bridged Docker network, where ``127.0.0.1`` is the
container, not the host.  WISEPACK's loopback-HTTP relay therefore cannot be
reached from here without publishing a new port on a routable interface.  A
directory that the launcher creates, Isaac writes and the dashboard container
mounts READ-ONLY needs no port at all, works unchanged for the Docker-free
``lite`` mode, and lets either side start, stop and restart in any order.

    frame.bin    MAGIC + one JSON header line + "\\n" + the JPEG bytes
    status.json  the producer's heartbeat and state, with or without a frame

ONE FILE PER FRAME, header and pixels together, replaced atomically
(``os.replace`` of a complete temporary file in the same directory).  A reader
therefore sees either the whole previous frame or the whole next one, and the
session id, sequence and dimensions it reads always describe the JPEG that
follows them -- which two separately-replaced files could not guarantee.

Pure stdlib and free of HARVEST imports: this module is loaded by Isaac Sim's
bundled interpreter, by ``server.py`` and by GPU-free tests alike.
"""
from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional

SCHEMA = "harvest-preview/1"
MAGIC = b"HARVESTPREVIEW1\n"

FRAME_FILE = "frame.bin"
STATUS_FILE = "status.json"

#: Where the dashboard container sees the directory (docker-compose.yml).
CONTAINER_DIR = "/run/harvest-preview"
DIR_ENV = "HARVEST_ISAAC_PREVIEW_DIR"

#: Hard limits a reader enforces before trusting anything in the directory.
MAX_HEADER_BYTES = 4096
MAX_JPEG_BYTES = 8 * 1024 * 1024
MAX_STATUS_BYTES = 16 * 1024
MIN_SIDE, MAX_SIDE = 16, 4096

#: Who made the picture.  ``fixture`` is the deterministic test producer and is
#: labelled as such all the way to the page: fixture playback must never read
#: as a live Isaac camera.
SOURCES = ("isaac", "fixture")

#: Producer states (status.json ``state``).
PRODUCER_STATES = ("starting", "running", "error", "disabled", "stopped")

#: Every reason either side may report.  A fixed vocabulary, because the reason
#: travels to a browser: free text from an exception could carry a private path.
REASONS = (
    # producer
    "waiting_for_scene", "waiting_for_first_frame", "preview_disabled",
    "encoder_unavailable", "no_viewport", "camera_not_selected",
    "capture_failed", "blank_frame", "encode_failed", "write_failed",
    # relay
    "no_producer", "previous_session", "producer_stopped", "producer_silent",
    "frames_stopped", "invalid_frame", "relay_disabled",
)

_SESSION_RE = re.compile(r"^[A-Za-z0-9_-]{8,64}$")


class FrameError(ValueError):
    """The bytes are not a complete, well-formed preview frame."""


def default_runtime_dir() -> str:
    """The directory both sides use when ``HARVEST_ISAAC_PREVIEW_DIR`` is unset.

    ``/dev/shm`` when it exists, so five frames a second never touch a disk;
    ``/tmp`` otherwise.  Per-user, like the launcher's Isaac run directory.
    The launcher, ``scripts/run_isaac_sim.sh`` and this function must agree --
    all three implement exactly this rule.
    """
    explicit = os.environ.get(DIR_ENV, "").strip()
    if explicit:
        return explicit
    uid = os.getuid() if hasattr(os, "getuid") else 0
    base = "/dev/shm" if os.path.isdir("/dev/shm") and os.access("/dev/shm", os.W_OK) else "/tmp"
    return f"{base}/harvest-preview-{uid}"


def valid_session_id(value: Any) -> bool:
    return isinstance(value, str) and bool(_SESSION_RE.match(value))


def is_jpeg(data: bytes) -> bool:
    """Starts with SOI and ends with EOI -- a truncated write fails this."""
    return (len(data) >= 4 and data[:2] == b"\xff\xd8" and data[-2:] == b"\xff\xd9")


@dataclass(frozen=True)
class Frame:
    session_id: str
    sequence: int
    width: int
    height: int
    captured_unix: float
    source: str
    jpeg: bytes


def pack_frame(*, session_id: str, sequence: int, width: int, height: int,
               captured_unix: float, source: str, jpeg: bytes) -> bytes:
    if not valid_session_id(session_id):
        raise FrameError("bad session id")
    if source not in SOURCES:
        raise FrameError("bad source")
    if not is_jpeg(jpeg) or len(jpeg) > MAX_JPEG_BYTES:
        raise FrameError("not a JPEG within the size limit")
    header = json.dumps({
        "schema": SCHEMA, "session_id": session_id, "sequence": int(sequence),
        "width": int(width), "height": int(height),
        "captured_unix": round(float(captured_unix), 3),
        "source": source, "jpeg_bytes": len(jpeg),
    }, separators=(",", ":")).encode("ascii")
    return MAGIC + header + b"\n" + jpeg


def unpack_frame(blob: bytes) -> Frame:
    """Validate and split one ``frame.bin``.  Raises :class:`FrameError`."""
    if not blob.startswith(MAGIC):
        raise FrameError("missing magic")
    end = blob.find(b"\n", len(MAGIC), len(MAGIC) + MAX_HEADER_BYTES + 1)
    if end < 0:
        raise FrameError("header not terminated")
    try:
        header = json.loads(blob[len(MAGIC):end].decode("ascii"))
    except (UnicodeDecodeError, ValueError) as exc:
        raise FrameError("header is not JSON") from exc
    if not isinstance(header, dict) or header.get("schema") != SCHEMA:
        raise FrameError("unknown schema")
    jpeg = blob[end + 1:]
    try:
        sequence = int(header["sequence"])
        width, height = int(header["width"]), int(header["height"])
        captured = float(header["captured_unix"])
        declared = int(header["jpeg_bytes"])
    except (KeyError, TypeError, ValueError) as exc:
        raise FrameError("header fields missing or mistyped") from exc
    if not valid_session_id(header.get("session_id")):
        raise FrameError("bad session id")
    if header.get("source") not in SOURCES:
        raise FrameError("bad source")
    if sequence < 0 or not (MIN_SIDE <= width <= MAX_SIDE) \
            or not (MIN_SIDE <= height <= MAX_SIDE):
        raise FrameError("sequence or dimensions out of range")
    if declared != len(jpeg) or len(jpeg) > MAX_JPEG_BYTES or not is_jpeg(jpeg):
        raise FrameError("JPEG payload truncated, oversized or malformed")
    return Frame(session_id=header["session_id"], sequence=sequence, width=width,
                 height=height, captured_unix=captured, source=header["source"],
                 jpeg=jpeg)


def write_atomic(directory: Path, name: str, data: bytes) -> None:
    """Replace ``directory/name`` with ``data`` so no reader sees a partial file."""
    tmp = directory / f".{name}.{os.getpid()}.tmp"
    with open(tmp, "wb") as handle:
        handle.write(data)
    os.replace(tmp, directory / name)


def read_status(path: Path) -> Optional[Dict[str, Any]]:
    """The producer's status document, or None when absent or unusable."""
    try:
        if path.stat().st_size > MAX_STATUS_BYTES:
            return None
        doc = json.loads(path.read_bytes().decode("utf-8"))
    except (OSError, ValueError, UnicodeDecodeError):
        return None
    if not isinstance(doc, dict) or doc.get("schema") != SCHEMA:
        return None
    if doc.get("state") not in PRODUCER_STATES or not valid_session_id(doc.get("session_id")):
        return None
    return doc


__all__ = [
    "SCHEMA", "MAGIC", "FRAME_FILE", "STATUS_FILE", "CONTAINER_DIR", "DIR_ENV",
    "MAX_JPEG_BYTES", "SOURCES", "PRODUCER_STATES", "REASONS", "Frame",
    "FrameError", "default_runtime_dir", "valid_session_id", "is_jpeg",
    "pack_frame", "unpack_frame", "write_atomic", "read_status",
]
