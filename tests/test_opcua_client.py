"""OPC-UA device client: connection hygiene and asyncua API compatibility.

Two defects met together in the Docker image (asyncua 3.0.1 from the unpinned
``asyncua>=1.0``): ``get_child`` stopped accepting a list of browse names, so
every tractor read failed AFTER connecting -- and the connected session was
dropped without being closed, leaking a thread and sockets on every poll until
the dashboard ran out of file descriptors (about 40 s in ``isaac-demo``).

These tests use a stand-in ``asyncua`` module, so they need no OPC-UA server
and run whichever asyncua (if any) is installed.

Run:  python -m unittest tests.test_opcua_client
"""
from __future__ import annotations

import importlib.util
import socket
import sys
import threading
import types
import unittest
from unittest import mock

from harvest_integrations.devices import opcua_io
from harvest_integrations.devices.base import DeviceEndpoint, PointSpec


class _Node:
    def __init__(self, world, name="objects"):
        self.world, self.name = world, name

    def get_child(self, path):
        self.world.paths.append(path)
        if self.world.strict and not isinstance(path, _RelativePath):
            raise TypeError("get_child takes a ua.RelativePath, got list")
        if not self.world.strict and not isinstance(path, list):
            raise TypeError("legacy get_child takes a list of browse names")
        names = path.names if isinstance(path, _RelativePath) else path
        if self.world.missing and any(self.world.missing in str(n) for n in names):
            raise RuntimeError("BadNoMatch")
        return _Node(self.world, "/".join(str(n) for n in names))

    def read_value(self):
        return 42


class _QualifiedName(str):
    @classmethod
    def from_string(cls, text):
        return cls(text)


class _RelativePath:
    def __init__(self, names):
        self.names = list(names)

    @classmethod
    def from_browse_names(cls, names):
        if not all(isinstance(n, _QualifiedName) for n in names):
            raise TypeError("from_browse_names takes QualifiedName objects")
        return cls(names)


class _World:
    """One fake asyncua installation; ``strict`` = the asyncua 3 API."""

    def __init__(self, strict, missing=None, refused=False):
        self.strict, self.missing, self.refused = strict, missing, refused
        self.paths, self.clients = [], []
        world = self

        class Client:
            def __init__(self, url):
                self.url, self.connected, self.disconnects = url, False, 0
                self.nodes = types.SimpleNamespace(objects=_Node(world))
                world.clients.append(self)

            def connect(self):
                if world.refused:
                    raise ConnectionRefusedError(111, "Connection refused")
                self.connected = True

            def disconnect(self):
                self.connected = False
                self.disconnects += 1

            def get_namespace_index(self, _uri):
                return 2

        ua = types.ModuleType("asyncua.ua")
        ua.QualifiedName = _QualifiedName
        ua.RelativePath = _RelativePath if strict else type("RelativePath", (), {})
        asyncua = types.ModuleType("asyncua")
        asyncua.ua = ua
        sync = types.ModuleType("asyncua.sync")
        sync.Client = Client
        self.modules = {"asyncua": asyncua, "asyncua.ua": ua, "asyncua.sync": sync}

    def open_clients(self):
        return [c for c in self.clients if c.connected]


def _device():
    return opcua_io.OpcUaDeviceIO(DeviceEndpoint(
        device_id="tractor_1", kind="tractor", protocol="opcua",
        options={"endpoint": "opc.tcp://example.invalid:4840/harvest/"},
        points={"soc_pct": PointSpec(name="soc_pct", address="soc_pct", scale=0.5)}))


class TestOpcUaClient(unittest.TestCase):
    def _run(self, world):
        return mock.patch.dict(sys.modules, world.modules)

    def test_reads_on_the_legacy_list_api(self):
        world = _World(strict=False)
        with self._run(world):
            self.assertEqual(_device().read(), {"soc_pct": 21.0})
        self.assertEqual(world.paths, [["2:tractor_1"], ["2:soc_pct"]])

    def test_reads_on_the_relative_path_api(self):
        world = _World(strict=True)
        with self._run(world):
            self.assertEqual(_device().read(), {"soc_pct": 21.0})
        self.assertTrue(all(isinstance(p, _RelativePath) for p in world.paths))
        self.assertEqual([p.names for p in world.paths], [["2:tractor_1"], ["2:soc_pct"]])

    def test_one_session_is_reused_across_reads(self):
        world = _World(strict=True)
        with self._run(world):
            device = _device()
            for _ in range(5):
                device.read()
        self.assertEqual(len(world.clients), 1)

    def test_a_failed_lookup_closes_the_session_it_opened(self):
        for strict in (False, True):
            with self.subTest(strict=strict):
                world = _World(strict=strict, missing="soc_pct")
                with self._run(world):
                    device = _device()
                    for _ in range(25):                 # 25 polls of a broken device
                        self.assertIsNone(device.read())
                self.assertEqual(len(world.clients), 25)
                self.assertEqual(world.open_clients(), [], "no session may be left open")
                self.assertTrue(all(c.disconnects == 1 for c in world.clients))

    def test_a_refused_connection_closes_its_client_too(self):
        """A client owns a thread and sockets before it is connected."""
        world = _World(strict=True, refused=True)
        with self._run(world):
            device = _device()
            for _ in range(5):                          # a server being restarted
                self.assertIsNone(device.read())
            self.assertEqual([c.disconnects for c in world.clients], [1] * 5)
            world.refused = False
            self.assertEqual(device.read(), {"soc_pct": 21.0})
        self.assertEqual(len(world.open_clients()), 1)

    @unittest.skipUnless(importlib.util.find_spec("asyncua"), "asyncua is not installed")
    def test_the_real_library_leaves_no_thread_behind(self):
        with socket.socket() as free:                   # a port nobody listens on
            free.bind(("127.0.0.1", 0))
            port = free.getsockname()[1]
        device = opcua_io.OpcUaDeviceIO(DeviceEndpoint(
            device_id="tractor_1", kind="tractor", protocol="opcua",
            options={"endpoint": f"opc.tcp://127.0.0.1:{port}/harvest/"},
            points={"soc_pct": PointSpec(name="soc_pct", address="soc_pct")}))
        before = threading.active_count()
        for _ in range(3):
            self.assertIsNone(device.read())
        self.assertEqual(threading.active_count(), before)


if __name__ == "__main__":
    unittest.main()
