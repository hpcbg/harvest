"""Diagnostics collector + cross-protocol demo tests (no Docker required).

The FIWARE-dependent paths are pointed at a dead port so results do not depend
on whether a broker happens to be running on this machine.
"""
import os
import time
import unittest
from types import SimpleNamespace

from harvest_control.interface import TractorState
from harvest_integrations import diagnostics as diag
from harvest_integrations.runtime import FleetRuntime

DEAD_BROKER = "http://127.0.0.1:59999"


class _EnvGuard(unittest.TestCase):
    def setUp(self):
        self._saved = {k: os.environ.get(k) for k in ("ORION_URL", "HARVEST_MONGO_HOST")}
        os.environ["ORION_URL"] = DEAD_BROKER
        os.environ["HARVEST_MONGO_HOST"] = "127.0.0.1:59998"
        diag._cache._data.clear()
        self.runtime = FleetRuntime({})
        self.clients = diag.ClientRegistry()

    def tearDown(self):
        self.runtime.close()
        for k, v in self._saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        diag._cache._data.clear()


class TestClientRegistry(unittest.TestCase):
    def test_mark_and_age(self):
        reg = diag.ClientRegistry()
        self.assertIsNone(reg.age_s("ros2-bridge"))
        reg.mark("ros2-bridge")
        age = reg.age_s("ros2-bridge")
        self.assertIsNotNone(age)
        self.assertLess(age, 2.0)
        reg.mark(None)                       # no header — must be a no-op
        self.assertIsNone(reg.age_s("fiware-sync"))


class TestCollector(_EnvGuard):
    def _services(self):
        doc = diag.collect(self.runtime, self.clients)
        return {s["name"]: s for s in doc["services"]}, doc

    def test_service_states_sim_backend_nothing_running(self):
        services, doc = self._services()
        self.assertEqual(services["HARVEST API"]["state"], diag.HEALTHY)
        # Deliberate simulation reads as simulated, never as failure.
        self.assertEqual(services["Fleet backend"]["state"], diag.SIMULATED)
        # Optional components that were never started read as inactive.
        for name in ("Modbus adapter", "OPC-UA adapter", "Orion-LD broker",
                     "MongoDB", "FIWARE sync", "ROS 2 bridge", "Isaac Sim"):
            self.assertEqual(services[name]["state"], diag.INACTIVE, name)
        # Device rows exist even in sim mode, tagged with protocol 'sim'.
        self.assertGreater(len(doc["devices"]), 0)
        self.assertTrue(all(d["protocol"] == "sim" for d in doc["devices"]))
        self.assertTrue(all(d["reachable"] for d in doc["devices"]))

    def test_a_ros_heartbeat_is_not_a_delivery(self):
        """The bridge polls this API whether or not anyone receives its topics
        (tests/test_ros_health.py has the states that follow from receipt)."""
        self.clients.mark("ros2-bridge")
        services, _ = self._services()
        self.assertEqual(services["ROS 2 bridge"]["state"], diag.UNKNOWN)
        self.assertIn("nothing confirms", services["ROS 2 bridge"]["detail"])

    def test_inactive_details_point_to_launcher_modes(self):
        services, _ = self._services()
        self.assertIn("started with ./run_harvest_dashboard.sh.",
                      services["ROS 2 bridge"]["detail"], "the one command, no mode")
        self.assertIn("run_harvest_dashboard.sh devices",
                      services["Modbus adapter"]["detail"])

    def test_document_shape(self):
        _, doc = self._services()
        self.assertIn("ts", doc)
        self.assertEqual(doc["fleet"]["backend"], "sim")
        self.assertIn("state", doc["demo"])
        row = doc["devices"][0]
        for key in ("id", "kind", "protocol", "endpoint", "reachable",
                    "last_read_ts", "values"):
            self.assertIn(key, row)


class TestIsaacRow(_EnvGuard):
    """The Isaac Sim service row must stay honest in every state."""

    def _row(self, **controller):
        doc = diag.collect(self.runtime, self.clients, simulator=controller or None)
        return next(s for s in doc["services"] if s["name"] == "Isaac Sim")

    def _report(self, **sim):
        self.clients.report("isaac-bridge",
                            {"scene_ready": True, "simulator": sim})

    def test_never_enabled_is_inactive_with_instructions(self):
        row = self._row()
        self.assertEqual(row["state"], diag.INACTIVE)
        self.assertIn("run_harvest_dashboard.sh isaac", row["detail"])

    def test_bridge_waiting_for_simulator_is_not_an_error(self):
        self._report(connected=False, ever_connected=False)
        row = self._row()
        self.assertEqual(row["state"], diag.INACTIVE)
        self.assertIn("waiting for a simulator", row["detail"])
        self.assertIn("run_isaac_sim.sh", row["detail"])

    def test_stub_reads_as_simulated_never_healthy(self):
        self._report(connected=True, ever_connected=True, kind="stub",
                     state="running", entities_synced=5, telemetry_age_s=1.0,
                     scene_acknowledged=True)
        row = self._row()
        self.assertEqual(row["state"], diag.SIMULATED)
        self.assertIn("5 entities synced", row["detail"])

    def test_real_isaac_reads_as_healthy(self):
        self._report(connected=True, ever_connected=True, kind="isaac",
                     state="running", entities_synced=5, telemetry_age_s=2.0,
                     scene_acknowledged=True)
        row = self._row()
        self.assertEqual(row["state"], diag.HEALTHY)
        self.assertIn("isaac connected", row["detail"])
        self.assertEqual(row["simulator"]["entities_synced"], 5)

    def test_lost_simulator_is_failed(self):
        self._report(connected=False, ever_connected=True, telemetry_age_s=45.0)
        row = self._row()
        self.assertEqual(row["state"], diag.FAILED)
        self.assertIn("connection lost", row["detail"])

    def test_a_simulator_that_was_stopped_has_not_failed(self):
        """Its bridge stays up and still says: connection lost."""
        self._report(connected=False, ever_connected=True, telemetry_age_s=45.0, kind="isaac")
        for controller in ({"process": "stopped", "engine": None},
                           {"process": "running", "engine": "lightweight"},
                           {"process": "failed", "engine": "mujoco", "message": "It crashed."}):
            with self.subTest(controller):
                row = self._row(**controller)
                self.assertEqual(row["state"], diag.INACTIVE)
                self.assertIn("not running", row["detail"])

    def test_a_simulator_that_should_run_and_is_gone_has_failed(self):
        self._report(connected=False, ever_connected=True, telemetry_age_s=45.0, kind="isaac")
        self.assertEqual(self._row(process="running", engine="isaac")["state"], diag.FAILED)
        row = self._row(process="failed", engine="isaac", message="Isaac Sim stopped unexpectedly.")
        self.assertEqual((row["state"], row["detail"]),
                         (diag.FAILED, "Isaac Sim stopped unexpectedly."))

    def test_a_lost_stand_in_has_failed_whatever_the_controller_says(self):
        self._report(connected=False, ever_connected=True, telemetry_age_s=45.0, kind="stub")
        self.assertEqual(self._row(process="stopped", engine=None)["state"], diag.FAILED)

    def test_simulator_error_is_failed(self):
        self._report(connected=True, ever_connected=True, kind="isaac",
                     state="error", entities_synced=5, telemetry_age_s=1.0,
                     scene_acknowledged=True)
        self.assertEqual(self._row()["state"], diag.FAILED)


class TestDeviceBackendRows(unittest.TestCase):
    def test_diagnostics_reflect_reachability(self):
        from harvest_integrations.devices import (
            DeviceEndpoint, DeviceFleetInterface, FakeDeviceIO, register_protocol)
        ios = {}

        def factory(ep):
            ios[ep.device_id] = FakeDeviceIO(values={"power_kw": 1.0})
            return ios[ep.device_id]

        register_protocol("diagtest", factory)
        fleet = DeviceFleetInterface([
            DeviceEndpoint("load_a", "load", "diagtest"),
            DeviceEndpoint("load_b", "load", "diagtest"),
        ])
        rows = {r["id"]: r for r in fleet.diagnostics()}
        self.assertIsNone(rows["load_a"]["reachable"])   # nothing read yet

        fleet.snapshot()
        ios["load_b"].offline = True
        fleet.snapshot()
        rows = {r["id"]: r for r in fleet.diagnostics()}
        self.assertTrue(rows["load_a"]["reachable"])
        self.assertFalse(rows["load_b"]["reachable"])
        self.assertEqual(rows["load_b"]["values"], {"power_kw": 1.0})  # last-good
        self.assertEqual(rows["load_a"]["protocol"], "diagtest")


class TestSimulatedBatteries(unittest.TestCase):
    """Do the simulated tractors learn what they did, and does it add up?"""

    USE = {"model": 1, "exhausted": False, "seq": 7, "elapsed_min": 60.0, "start_kwh": 35.84,
           "driving_kwh": 0.5, "pto_kwh": 1.0, "standby_kwh": 0.3, "charged_kwh": 0.95,
           "v2l_kwh": 0.2, "short_kwh": 0.0, "distance_m": 1000.0,
           "parameters": {"capacity_kwh": 44.8, "driving_kwh_per_km": 0.5, "idle_kwh_per_h": 0.3,
                          "charging_efficiency": 0.95}}

    def row(self, use=USE, energy=34.79, **told):
        told = {"accepted": True, "written": 9, "failed": 0, "last_error": None, "state": "active",
                "run": "r", "tractors": {"tractor_1": {"distance_m": 1000.0}}, **told}
        snapshot = SimpleNamespace(tractors=[TractorState(
            id="tractor_1", soc_pct=energy / 0.448, energy_kwh=energy, available=True,
            charging=False, current_task=None, energy_use=use)])
        return diag._battery_row({"activity": told}, snapshot)

    def test_a_real_tractor_reports_its_own_battery(self):
        self.assertIsNone(diag._battery_row({}, SimpleNamespace(tractors=[])))
        self.assertNotIn("Simulated batteries", [s["name"] for s in diag.collect(
            None, diag.ClientRegistry())["services"]])

    def test_the_balance_is_shown_and_checked(self):
        name, state, detail, extra = self.row()
        self.assertEqual((name, state), ("Simulated batteries", diag.SIMULATED))
        self.assertIn("Estimate", detail)
        self.assertIn("0.50 kWh driving, 1.00 PTO work, 0.30 standby, 0.95 charged", detail)
        one = extra["batteries"]["tractors"]["tractor_1"]
        self.assertEqual((one["unexplained_kwh"], one["odometer_m"], one["distance_m"]),
                         (0.0, 1000.0, 1000.0))
        self.assertIn("35.84 + 0.95 - 2.00 = 34.79 kWh", extra["facts"][0])
        self.assertNotIn("UNEXPLAINED", extra["facts"][0])
        self.assertEqual(extra["facts"][1], "the devices reckon with 0.5 kWh per km, 0.3 kWh per "
                                            "hour of standing, and 95% of what a charger delivers")
        wrong = self.row(energy=34.0)[3]
        self.assertEqual(wrong["batteries"]["tractors"]["tractor_1"]["unexplained_kwh"], -0.79)
        self.assertIn("-0.790 UNEXPLAINED", wrong["facts"][0])

    def test_what_is_wrong_is_said(self):
        for name, state, words, told in (
                ("no farm day", diag.INACTIVE, "No farm day", {"state": "none"}),
                ("paused", diag.SIMULATED, "paused", {"state": "held"}),
                ("an old simulator", diag.FAILED, "start it again", {"accepted": False}),
                ("not delivered", diag.FAILED, "Nothing is lost", {"last_error": "timeout"})):
            with self.subTest(name):
                row = self.row(**told)
                self.assertEqual(row[1], state)
                self.assertIn(words, row[2])
        self.assertEqual(self.row(use=None)[1], diag.FAILED, "devices without the model")


class TestCrossProtocolDemo(_EnvGuard):
    def test_during_a_pause_it_says_why_nothing_happens(self):
        demo, paused = diag.CrossProtocolDemo(), self.runtime.status()
        self.runtime.status = lambda: {**paused, "activity": {"state": "held"}}
        demo._run(self.runtime)
        self.assertEqual(demo.status()["state"], "failed")
        self.assertIn("paused", demo.status()["summary"])
        self.assertEqual(demo.status()["steps"], [], "no command was given")

    def test_with_every_charger_taken_it_says_so_and_asks_for_nothing(self):
        demo, asked = diag.CrossProtocolDemo(), []
        snapshot = self.runtime.snapshot()
        for charger, tractor in zip(snapshot.chargers, snapshot.tractors):
            charger.occupied_by = tractor.id
        self.runtime.snapshot = lambda: snapshot
        self.runtime.submit = lambda commands: asked.extend(commands) or []
        demo._run(self.runtime)
        status = demo.status()
        self.assertEqual(status["state"], "failed")
        self.assertIn("no charger is free", status["summary"])
        self.assertIn(f"{snapshot.chargers[0].id}: {snapshot.tractors[0].id}", status["summary"])
        self.assertEqual((status["steps"], asked), ([], []))

    def test_a_charge_that_is_not_seen_is_explained_from_the_last_reading(self):
        snapshot = self.runtime.snapshot()
        tractor, charger = snapshot.tractors[0].id, snapshot.chargers[0]
        why = diag.CrossProtocolDemo._why_no_charge(snapshot, tractor)
        self.assertIn(f"no charger took {tractor} on", why)
        self.assertIn(f"{charger.id}: free", why)
        charger.occupied_by, charger.power_kw = tractor, 0.0
        snapshot.grid.energy = {"unmet_charging_kw": 6.6}
        why = diag.CrossProtocolDemo._why_no_charge(snapshot, tractor)
        self.assertIn(f"{tractor} is on {charger.id}, which delivers no power", why)
        self.assertIn("6.60 kW of charging demand is not served", why)
        snapshot.grid.energy = None
        self.assertTrue(diag.CrossProtocolDemo._why_no_charge(snapshot, tractor)
                        .endswith("delivers no power"))

    def test_demo_passes_on_sim_backend(self):
        demo = diag.CrossProtocolDemo()
        self.assertTrue(demo.start(self.runtime))
        self.assertFalse(demo.start(self.runtime))       # no concurrent runs
        deadline = time.time() + 60
        while demo.status()["state"] == "running" and time.time() < deadline:
            time.sleep(0.5)
        status = demo.status()
        self.assertEqual(status["state"], "passed", status)
        titles = [s["title"] for s in status["steps"]]
        self.assertEqual(titles[:3],
                         ["Baseline read", "Charge command", "Cross-protocol effect"])
        by_title = {s["title"]: s for s in status["steps"]}
        # Broker is dead in this test: reflection must SKIP, not fail.
        self.assertEqual(by_title["FIWARE reflection"]["status"], "skip")
        self.assertEqual(by_title["Release"]["status"], "ok")
        # A second run is allowed once the first finished.
        self.assertTrue(demo.start(self.runtime))
        while demo.status()["state"] == "running" and time.time() < deadline:
            time.sleep(0.5)
        self.assertEqual(demo.status()["state"], "passed")


if __name__ == "__main__":
    unittest.main()
