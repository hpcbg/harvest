"""The host controller daemon: a Unix socket in a private directory.

WHO MAY CONNECT.  The directory is 0700 and the socket 0600, both owned by the
user who launched HARVEST, and every connection's kernel-reported peer
credentials are checked as well: only that user, or root (which is what the
dashboard container's process is on a default Docker install), is served.
There is no TCP listener and no authentication secret to leak -- reaching the
socket at all requires already being that user or root on this machine.

WHAT IT WILL DO.  A few fixed operations (see ``client.OPERATIONS``).  The
simulator's command line and environment were fixed when this process started;
a request carries no path, argument, environment variable or shell text, and
``start`` and ``stop`` accept an empty argument object only.
"""
from __future__ import annotations

import fcntl
import json
import os
import signal
import socket
import socketserver
import struct
import sys
import threading
from pathlib import Path
from typing import Any, Dict, Optional

from .client import MAX_MESSAGE_BYTES, OPERATIONS
from .manager import SOCKET_NAME, VERSION, SimulatorManager, default_control_dir

REQUEST_LIMIT_BYTES = 4096
_LOG = "[harvest-control]"
# sockaddr_un.sun_path holds 108 bytes on Linux, the closing zero included.
SOCKET_PATH_BYTES = 107


def _peer_uid(sock: socket.socket) -> Optional[int]:
    try:
        raw = sock.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, struct.calcsize("3i"))
        _pid, uid, _gid = struct.unpack("3i", raw)
        return uid
    except OSError:
        return None


def dispatch(manager: SimulatorManager, message: Any) -> Dict[str, Any]:
    """One request -> one reply.  Pure of sockets, so it is unit-testable."""
    if not isinstance(message, dict) or set(message) - {"op", "args"}:
        return {"ok": False, "reason": "bad_request"}
    operation, args = message.get("op"), message.get("args", {})
    if operation not in OPERATIONS or not isinstance(args, dict):
        return {"ok": False, "reason": "bad_request"}
    if operation == "ping":
        return {"ok": True, "schema": VERSION, "pid": os.getpid()}
    if operation == "status":
        return {"ok": True, "status": manager.status()} if not args else \
               {"ok": False, "reason": "bad_request"}
    if operation == "choices":
        return {"ok": True, **manager.choices(refresh=bool(args.get("refresh")))} \
            if not (set(args) - {"refresh"}) else {"ok": False, "reason": "bad_request"}
    if operation == "start":
        # A plain start, a deliberate restart, and -- by ID only -- which engine
        # and which farm profile.  The IDs are checked against closed lists by
        # the manager; nothing here is a path, an argument or shell text.
        if set(args) - {"restart", "engine", "profile"} \
                or not isinstance(args.get("restart", False), bool) \
                or not isinstance(args.get("engine", ""), str) \
                or not isinstance(args.get("profile", ""), str):
            return {"ok": False, "reason": "bad_request"}
        return manager.start(restart=bool(args.get("restart", False)),
                             engine=args.get("engine"), profile=args.get("profile"))
    if operation == "stop":
        # Unscoped (the launcher), or scoped to one launch (the browser).
        if set(args) - {"launch_id"} or not isinstance(args.get("launch_id", ""), str):
            return {"ok": False, "reason": "bad_request"}
        return manager.stop(launch_id=args.get("launch_id"))
    if operation == "onboard":
        return manager.onboard(args)
    if operation == "ros":
        # HARVEST's ROS 2 node, on or off.  Which service that means and how it is
        # started is fixed in ros.py.
        if set(args) != {"enabled"} or not isinstance(args["enabled"], bool):
            return {"ok": False, "reason": "bad_request"}
        return manager.switch_ros(args["enabled"])
    return manager.camera(args)


class _Handler(socketserver.StreamRequestHandler):
    timeout = 5.0

    def handle(self) -> None:
        server: "ControllerServer" = self.server          # type: ignore[assignment]
        uid = _peer_uid(self.request)
        if uid is None or uid not in server.allowed_uids:
            self._reply({"ok": False, "reason": "not_permitted"})
            return
        try:
            line = self.rfile.readline(REQUEST_LIMIT_BYTES + 1)
        except OSError:
            return
        if not line or len(line) > REQUEST_LIMIT_BYTES:
            self._reply({"ok": False, "reason": "bad_request"})
            return
        try:
            message = json.loads(line.decode("utf-8"))
        except (ValueError, UnicodeDecodeError):
            self._reply({"ok": False, "reason": "bad_request"})
            return
        try:
            reply = dispatch(server.manager, message)
        except Exception as exc:                               # noqa: BLE001
            print(f"{_LOG} request failed: {type(exc).__name__}: {exc}", flush=True)
            reply = {"ok": False, "reason": "controller_error"}
        self._reply(reply)

    def _reply(self, reply: Dict[str, Any]) -> None:
        data = json.dumps(reply, separators=(",", ":")).encode("utf-8") + b"\n"
        if len(data) > MAX_MESSAGE_BYTES:
            data = b'{"ok":false,"reason":"controller_error"}\n'
        try:
            self.wfile.write(data)
        except OSError:
            pass


class ControllerServer(socketserver.ThreadingMixIn, socketserver.UnixStreamServer):
    daemon_threads = True
    allow_reuse_address = False
    request_queue_size = 32

    def __init__(self, manager: SimulatorManager, directory: Path,
                 allowed_uids: Optional[set] = None) -> None:
        self.manager = manager
        self.directory = Path(directory)
        self.allowed_uids = allowed_uids if allowed_uids is not None else {os.getuid(), 0}
        self.directory.mkdir(parents=True, exist_ok=True)
        os.chmod(self.directory, 0o700)
        # One controller per directory, for as long as it lives.
        self._instance_lock = open(self.directory / "controller.lock", "a+")
        try:
            fcntl.flock(self._instance_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            self._instance_lock.close()
            raise AlreadyRunning() from None
        self.socket_path = self.directory / SOCKET_NAME
        if len(os.fsencode(str(self.socket_path))) > SOCKET_PATH_BYTES:
            self._instance_lock.close()        # bind() would say only "path too long"
            raise PathTooLong(self.socket_path)
        try:                                   # ours to remove: we hold the lock
            self.socket_path.unlink()
        except OSError:
            pass
        previous = os.umask(0o177)
        try:
            super().__init__(str(self.socket_path), _Handler)
        finally:
            os.umask(previous)
        (self.directory / "controller.pid").write_text(f"{os.getpid()}\n")

    def close(self) -> None:
        try:
            self.server_close()
        finally:
            for name in (SOCKET_NAME, "controller.pid"):
                try:
                    (self.directory / name).unlink()
                except OSError:
                    pass
            self._instance_lock.close()


class AlreadyRunning(Exception):
    pass


class PathTooLong(Exception):
    """The control directory is too deep for a Unix socket (107 bytes on Linux)."""

    def __init__(self, path: Path) -> None:
        super().__init__(
            f"the socket path {path} has {len(os.fsencode(str(path)))} bytes and a Unix "
            f"socket takes at most {SOCKET_PATH_BYTES}; give HARVEST_CONTROL_DIR a "
            f"shorter directory")


def serve(manager: SimulatorManager, directory: Optional[Path] = None) -> int:
    directory = Path(directory) if directory else default_control_dir()
    try:
        server = ControllerServer(manager, directory)
    except AlreadyRunning:
        print(f"{_LOG} a controller is already serving {directory}", flush=True)
        return 0
    except PathTooLong as exc:
        print(f"{_LOG} cannot start: {exc}", flush=True)
        return 2
    stop = threading.Event()

    def _terminate(_signum, _frame):
        stop.set()
    signal.signal(signal.SIGTERM, _terminate)
    signal.signal(signal.SIGINT, _terminate)
    thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.2},
                              name="harvest-control", daemon=True)
    thread.start()
    print(f"{_LOG} serving {server.socket_path} (pid {os.getpid()})", flush=True)
    try:
        stop.wait()
    finally:
        # The controller going away does NOT stop the simulator: `stop` does.
        server.shutdown()
        server.close()
        print(f"{_LOG} stopped", flush=True)
    return 0


__all__ = ["AlreadyRunning", "ControllerServer", "PathTooLong", "dispatch", "serve"]
