"""DeviceFleetInterface mapping tests using the fake protocol (no network)."""
import importlib.util
import socket
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

import yaml

from harvest_control.interface import ChargerLevel, Command, CommandType
from harvest_integrations.devices import (
    DeviceEndpoint,
    DeviceFleetInterface,
    FakeDeviceIO,
    register_protocol,
)
from harvest_integrations.devices import fleet_backend
from harvest_integrations.runtime import build_device_endpoints

REPO = Path(__file__).resolve().parents[1]
_IOS = {}


def _capture_factory(endpoint):
    io = FakeDeviceIO(values={
        k: float(v) for k, v in (endpoint.options.get("initial") or {}).items()
    })
    _IOS[endpoint.device_id] = io
    return io


register_protocol("capture", _capture_factory)


def make_backend():
    _IOS.clear()
    endpoints = [
        DeviceEndpoint("grid", "grid", "capture", options={"initial": {
            "clock_min": 600, "grid_draw_kw": 4.2, "grid_cap_kw": 10.5,
            "pv_kw": 3.0, "tariff_code": 2, "price_eur_per_kwh": 0.20,
        }}),
        DeviceEndpoint("tractor_1", "tractor", "capture", options={"initial": {
            "soc_pct": 55.0, "energy_kwh": 24.6, "available": 1, "charging": 1,
            "discharging": 0, "discharge_kw": 0.0, "pos_x": 50.0, "pos_y": 60.0,
        }}),
        DeviceEndpoint("tractor_2", "tractor", "capture", options={"initial": {
            "soc_pct": 30.0, "energy_kwh": 13.4, "available": 0, "charging": 0,
        }}),
        DeviceEndpoint("charger_1", "charger", "capture", options={"initial": {
            "power_kw": 6.6, "level": 2, "occupied": 1,
        }}),
        DeviceEndpoint("load_1", "load", "capture",
                       options={"name": "cold storage",
                                "initial": {"power_kw": 1.2, "shed": 0}}),
    ]
    return DeviceFleetInterface(endpoints)


class TestSnapshotMapping(unittest.TestCase):
    def setUp(self):
        self.backend = make_backend()

    def test_grid_mapping(self):
        grid = self.backend.snapshot().grid
        self.assertEqual(grid.clock_min, 600)
        self.assertEqual(grid.tariff, "punta")
        self.assertAlmostEqual(grid.price_eur_per_kwh, 0.20)
        self.assertAlmostEqual(grid.pv_kw, 3.0)

    def test_tractor_mapping(self):
        snap = self.backend.snapshot()
        t1 = snap.tractor("tractor_1")
        self.assertAlmostEqual(t1.soc_pct, 55.0)
        self.assertTrue(t1.available)
        self.assertTrue(t1.charging)
        self.assertEqual(t1.position, (50.0, 60.0))
        self.assertIsNone(t1.current_task)          # tasks never come off the wire
        t2 = snap.tractor("tractor_2")
        self.assertFalse(t2.available)

    def test_charger_occupancy_resolves_tractor_id(self):
        charger = self.backend.snapshot().chargers[0]
        self.assertEqual(charger.level, ChargerLevel.FULL)
        self.assertEqual(charger.occupied_by, "tractor_1")   # occupied=1 -> first tractor

    def test_load_mapping(self):
        load = self.backend.snapshot().loads[0]
        self.assertEqual(load.name, "cold storage")
        self.assertFalse(load.shed)
        self.assertAlmostEqual(load.power_kw, 1.2)

    def test_offline_device_marks_tractor_unavailable(self):
        self.backend.snapshot()                     # prime the last-good cache
        _IOS["tractor_1"].offline = True
        t1 = self.backend.snapshot().tractor("tractor_1")
        self.assertFalse(t1.available)
        # Last-good values are retained rather than zeroed.
        self.assertAlmostEqual(t1.soc_pct, 55.0)

    def test_is_real_time(self):
        self.assertTrue(self.backend.is_real_time())


class TestCommandMapping(unittest.TestCase):
    def setUp(self):
        self.backend = make_backend()

    def test_charger_level_write(self):
        acks = self.backend.submit([Command.set_charger_level("charger_1", ChargerLevel.HALF)])
        self.assertTrue(acks[0].accepted)
        self.assertIn(("level", 1.0), _IOS["charger_1"].writes)

    def test_shed_and_restore(self):
        self.backend.submit([Command.shed_load("load_1")])
        self.backend.submit([Command.restore_load("load_1")])
        self.assertEqual(_IOS["load_1"].writes, [("shed", 1.0), ("shed", 0.0)])

    def test_charge_request_and_v2l(self):
        self.backend.submit([Command.request_charge("tractor_1")])
        self.backend.submit([Command.v2l_start("tractor_1", 3.3)])
        self.backend.submit([Command.v2l_stop("tractor_1")])
        self.assertEqual(
            _IOS["tractor_1"].writes,
            [("charge_request", 1.0), ("v2l_kw", 3.3), ("v2l_kw", 0.0)])

    def test_task_commands_rejected_with_reason(self):
        acks = self.backend.submit([Command.assign_task("tractor_1", "task_9")])
        self.assertFalse(acks[0].accepted)
        self.assertIn("not supported", acks[0].reason)

    def test_unknown_target_rejected(self):
        acks = self.backend.submit([Command.shed_load("no_such_load")])
        self.assertFalse(acks[0].accepted)

    def test_write_failure_rejected_not_raised(self):
        _IOS["load_1"].offline = True
        acks = self.backend.submit([Command.shed_load("load_1")])
        self.assertFalse(acks[0].accepted)


class TestSilentServer(unittest.TestCase):
    """A device that is off says so.  One that hangs, or whose cable was cut,
    says nothing, and must not hold up what the others have to say."""

    def setUp(self):
        self.answers = {name: threading.Event() for name in ("a", "b")}
        for event in self.answers.values():
            event.set()
        self.read_at = {}
        case = self

        class Slow(FakeDeviceIO):
            def read(self):
                case.answers[self.server].wait(20)
                case.read_at[self.name] = time.time()
                return dict(self.values)

        def factory(endpoint):
            io = Slow(values={"soc_pct": 50.0, "charge_request": 0.0})
            io.server, io.name = endpoint.options["server"], endpoint.device_id
            return io
        register_protocol("slow", factory)
        label = fleet_backend._endpoint_label
        labels = mock.patch.object(fleet_backend, "_endpoint_label",
                                   lambda ep: ep.options.get("server") or label(ep))
        labels.start()
        self.addCleanup(labels.stop)
        self.backend = DeviceFleetInterface([
            DeviceEndpoint(f"tractor_{n}", "tractor", "slow", options={"server": server})
            for n, server in enumerate("aab", start=1)])
        self.addCleanup(lambda: [e.set() for e in self.answers.values()])

    def ask(self):
        began = time.monotonic()
        snap = self.backend.snapshot()
        return time.monotonic() - began, {t.id: t.available for t in snap.tractors}, snap

    def test_it_is_waited_for_once_and_the_others_not_at_all(self):
        self.assertEqual(self.ask()[1], {f"tractor_{n}": True for n in (1, 2, 3)})
        self.answers["a"].clear()
        took, available, snap = self.ask()
        self.assertLess(took, fleet_backend.SILENT_SERVER_S + 0.5)
        self.assertEqual(available, {"tractor_1": False, "tractor_2": False, "tractor_3": True})
        self.assertEqual(snap.tractor("tractor_1").soc_pct, 50.0, "what it said last")
        self.assertFalse(snap.observed["tractor_1"]["reachable"])
        self.assertLess(self.ask()[0], 0.2)

    def test_a_command_to_it_is_refused_at_once(self):
        self.answers["a"].clear()
        self.ask()
        acks = self.backend.submit([Command(CommandType.REQUEST_CHARGE, f"tractor_{n}")
                                    for n in (1, 3)])
        self.assertEqual([(a.accepted, a.reason) for a in acks],
                         [(False, "tractor_1 does not answer"), (True, "")])

    def test_it_returns_with_the_time_of_its_reading(self):
        self.answers["a"].clear()
        self.ask()
        self.answers["a"].set()                         # the question of a while ago is answered
        time.sleep(0.2)
        read_at = dict(self.read_at)
        time.sleep(0.2)
        _, available, snap = self.ask()
        self.assertTrue(available["tractor_1"])
        self.assertAlmostEqual(snap.observed["tractor_1"]["ts"], read_at["tractor_1"], delta=0.05)
        self.assertTrue(self.ask()[1]["tractor_1"])
        self.assertGreater(self.read_at["tractor_1"], read_at["tractor_1"], "and is asked again")

    def test_a_slow_server_that_keeps_answering_is_waited_for(self):
        with mock.patch.object(fleet_backend, "SILENT_SERVER_S", 0.3):
            for reader in self.backend._readers.values():
                for io in reader.ios.values():
                    io.read = lambda io=io: time.sleep(0.2) or dict(io.values)
            took, available, _ = self.ask()
        self.assertTrue(all(available.values()), available)
        self.assertGreater(took, 0.35)

    def test_the_real_protocols_with_a_server_that_only_accepts(self):
        """As after ``docker pause``, or behind a firewall that drops packets."""
        for library in ("pymodbus", "asyncua"):
            if importlib.util.find_spec(library) is None:
                self.skipTest(f"{library} is not installed")
        with socket.create_server(("127.0.0.1", 0), backlog=64) as server:
            port = server.getsockname()[1]
            config = yaml.safe_load((REPO / "config.yaml").read_text(encoding="utf-8"))
            with mock.patch.dict("os.environ", {
                    "HARVEST_MODBUS_HOST": "127.0.0.1", "HARVEST_MODBUS_PORT": str(port),
                    "HARVEST_OPCUA_ENDPOINT": f"opc.tcp://127.0.0.1:{port}/harvest/"}):
                backend = DeviceFleetInterface(build_device_endpoints(config))
            self.addCleanup(backend.close)
            began = time.monotonic()
            first = backend.snapshot()
            waited = time.monotonic() - began
            for _ in range(5):
                backend.snapshot()
            self.assertGreaterEqual(len(first.observed), 5)
            self.assertFalse(any(o["reachable"] for o in first.observed.values()))
            self.assertLess(waited, 2 * fleet_backend.SILENT_SERVER_S + 0.5)
            self.assertLess(time.monotonic() - began - waited, 1.0)


if __name__ == "__main__":
    unittest.main()
