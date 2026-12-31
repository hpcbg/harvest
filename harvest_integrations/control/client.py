"""Talk to the host controller over its Unix socket.  Standard library only.

One request, one reply, each a single line of JSON.  Short timeouts: the
caller is an HTTP handler, and a controller that does not answer is reported as
unreachable -- never guessed to mean "the simulator is stopped".
"""
from __future__ import annotations

import json
import os
import socket
from pathlib import Path
from typing import Any, Dict, Optional

from .manager import (CONTAINER_CONTROL_DIR, CONTROL_DIR_ENV, SOCKET_NAME,
                      default_control_dir)

MAX_MESSAGE_BYTES = 65536
OPERATIONS = ("ping", "status", "choices", "start", "stop", "camera", "onboard", "ros")


class ControllerUnavailable(Exception):
    """No answer from the controller.  ``reason`` is a fixed word."""

    def __init__(self, reason: str):
        super().__init__(reason)
        self.reason = reason


def socket_path(directory: Optional[os.PathLike] = None) -> Path:
    if directory is not None:
        return Path(directory) / SOCKET_NAME
    if os.environ.get(CONTROL_DIR_ENV):
        return Path(os.environ[CONTROL_DIR_ENV]) / SOCKET_NAME
    container = Path(CONTAINER_CONTROL_DIR)
    if container.is_dir():
        return container / SOCKET_NAME
    return default_control_dir() / SOCKET_NAME


def request(operation: str, payload: Optional[Dict[str, Any]] = None, *,
            path: Optional[os.PathLike] = None, timeout: float = 3.0) -> Dict[str, Any]:
    if operation not in OPERATIONS:
        raise ValueError(f"unknown controller operation {operation!r}")
    target = Path(path) if path is not None else socket_path()
    message = json.dumps({"op": operation, "args": payload or {}},
                         separators=(",", ":")).encode("utf-8") + b"\n"
    try:
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sock:
            sock.settimeout(timeout)
            sock.connect(str(target))
            sock.sendall(message)
            chunks, total = [], 0
            while True:
                chunk = sock.recv(8192)
                if not chunk:
                    break
                chunks.append(chunk)
                total += len(chunk)
                if total > MAX_MESSAGE_BYTES:
                    raise ControllerUnavailable("bad_reply")
                if chunk.endswith(b"\n"):
                    break
    except FileNotFoundError:
        raise ControllerUnavailable("no_socket") from None
    except (ConnectionRefusedError, ConnectionResetError, BrokenPipeError):
        raise ControllerUnavailable("not_listening") from None
    except PermissionError:
        raise ControllerUnavailable("not_permitted") from None
    except socket.timeout:
        raise ControllerUnavailable("timeout") from None
    except OSError:
        raise ControllerUnavailable("socket_error") from None
    try:
        reply = json.loads(b"".join(chunks).decode("utf-8"))
    except (ValueError, UnicodeDecodeError):
        raise ControllerUnavailable("bad_reply") from None
    if not isinstance(reply, dict):
        raise ControllerUnavailable("bad_reply")
    return reply


__all__ = ["ControllerUnavailable", "OPERATIONS", "request", "socket_path"]
