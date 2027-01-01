"""The charging policy in the live task service, and the way a charger choice
reaches the simulated devices.

No engine, no Docker, no network: the fleet below does what it is told, and the
farm clock moves when the test says so.  What is under test is the seam:

* the policy keeps tractors from HARVEST's scheduler and takes tasks away, and
  the scheduler still makes every assignment;
* a task that is taken away in the middle keeps the work that was done;
* a charge is asked for at a NAMED charger, and the devices honour the name;
* the simulator is told where to drive, and nothing about why.
"""
import copy
import unittest
from pathlib import Path

import yaml

from harvest_control.interface import (ChargerLevel, ChargerState, Command, CommandAck,
                                       CommandType, FleetSnapshot, GridState, TractorState)
from harvest_control.sim_backend import SimulationFleetInterface
from harvest_integrations import charging, codec, runs
from harvest_integrations.devices.base import DeviceEndpoint, PointSpec
from harvest_integrations.devices.fleet_backend import DeviceFleetInterface
from harvest_integrations.devices.opcua_io import OpcUaDeviceIO
from harvest_integrations.farm import profiles
from harvest_integrations.runtime import build_device_endpoints
from harvest_integrations.simulators.farm_state import FarmState
from harvest_integrations.simulators.isaac import contract
from harvest_integrations.simulators.opcua_server import charger_by_number
from harvest_integrations.tasks import LiveTaskService

REPO = Path(__file__).resolve().parents[1]
#: config.yaml alone: a computer's own config.local.yaml has no say in a test.
BASE = yaml.safe_load((REPO / "config.yaml").read_text(encoding="utf-8"))
PADS = {"charger_1": (84.0, 16.0), "charger_2": (90.0, 16.0)}
HOMES = {"tractor_1": (78.0, 26.0), "tractor_2": (88.0, 26.0), "tractor_3": (98.0, 26.0)}


def pilot(policy=None, **levels):
    """The pilot farm.  ``policy``: settings of the charging policy, which is
    then on; None leaves the configuration as it is shipped."""
    cfg = profiles.apply(copy.deepcopy(BASE), "pilot6_grid")
    if policy is not None:
        cfg.setdefault("integrations", {})["charging_policy"] = {"enabled": True, **policy}
    for entry in cfg["tractors"]["fleet"]:
        if entry["id"] in levels:
            entry["initial_soc_percent"] = levels[entry["id"]]
    return cfg


class Fleet:
    """A fleet that does what it is told, and remembers what it was told."""

    def __init__(self, cfg, clock_min=8 * 60.0):
        self.clock_min = clock_min
        self.soc = {e["id"]: float(e["initial_soc_percent"]) for e in cfg["tractors"]["fleet"]}
        self.occupied = {"charger_1": None, "charger_2": None}
        self.submitted = []
        self.exhausted = set()

    def snapshot(self):
        on = set(self.occupied.values())
        return FleetSnapshot(
            grid=GridState(self.clock_min, 2.0, 10.5, 0.0, "llano", 0.17),
            tractors=[TractorState(tid, self.soc[tid], 44.0 * self.soc[tid] / 100.0, True,
                                   tid in on and self.soc[tid] < 100.0, None, HOMES[tid],
                                   energy_use=({"exhausted": True} if tid in self.exhausted
                                               else None))
                      for tid in sorted(self.soc)],
            chargers=[ChargerState(cid, ChargerLevel.FULL, 6.6 if who else 0.0, who)
                      for cid, who in self.occupied.items()],
            loads=[])

    def submit(self, commands):
        for command in commands:
            self.submitted.append(command)
            if command.type == CommandType.REQUEST_CHARGE:
                wanted = command.value or next(
                    (c for c, who in self.occupied.items() if who is None), None)
                if wanted and self.occupied[wanted] is None \
                        and command.target_id not in self.occupied.values():
                    self.occupied[wanted] = command.target_id
            elif command.type == CommandType.RELEASE_CHARGE:
                for charger, who in self.occupied.items():
                    if who == command.target_id:
                        self.occupied[charger] = None
        return [CommandAck(c, True, "") for c in commands]

    def sent(self, kind):
        return [(c.target_id, c.value) for c in self.submitted if c.type == kind]


class ServiceCase(unittest.TestCase):
    def service(self, cfg, clock_min=8 * 60.0, **kw):
        self.fleet = Fleet(cfg, clock_min)
        service = LiveTaskService(cfg, self.fleet, tick_period_s=3600.0, **kw)
        self.addCleanup(service.stop)
        return service

    def minutes(self, service, count):
        for _ in range(count):
            self.fleet.clock_min += 1.0
            service.tick()

    def task(self, service, task_id):
        return next(row for row in service.document()["tasks"] if row["id"] == task_id)


class TestItIsOffAsShipped(ServiceCase):
    def test_nothing_charges_a_tractor_by_itself(self):
        service = self.service(pilot(tractor_3=5.0), clock_min=9 * 60.0)
        self.minutes(service, 5)
        self.assertEqual(self.fleet.sent(CommandType.REQUEST_CHARGE), [])
        brief = service.document()["charging"]
        self.assertEqual((brief["active"], brief["inactive_reason"]), (False, "switched off"))
        self.assertEqual(service.task_goals()["charging"], {})

    def test_the_shipped_configuration_names_every_setting(self):
        """So that switching it on is one word, and nothing is a hidden default."""
        shipped = BASE["integrations"]["charging_policy"]
        self.assertIs(shipped["enabled"], False)
        settings = charging.Settings.from_mapping(shipped)
        self.assertEqual(settings.problems, ())
        named = {name for name in charging.Settings.__dataclass_fields__ if name != "problems"}
        self.assertEqual(set(shipped), named)
        self.assertEqual(settings, charging.Settings(), "config.yaml and the code agree")


class TestTheSchedulerStillDecides(ServiceCase):
    def test_a_tractor_that_has_to_charge_is_given_no_work(self):
        service = self.service(pilot({"top_up_below_pct": 0}, tractor_3=15.0),
                               clock_min=9 * 60.0)
        self.minutes(service, 1)
        document = service.document()
        self.assertNotIn("tractor_3", document["assignments"])
        self.assertEqual(set(document["assignments"]), {"tractor_1", "tractor_2"})
        self.assertEqual(document["scheduler"], "main.Scheduler (HARVEST)")
        row = document["charging"]["tractors"]["tractor_3"]
        self.assertEqual((row["state"], row["need"], row["charger"]),
                         ("returning", "required", "charger_2"))
        self.assertIn("no new work before a charge", row["reason"])

    def test_the_charge_is_asked_for_at_the_charger_that_was_chosen(self):
        service = self.service(pilot({"top_up_below_pct": 0}, tractor_3=15.0))
        self.minutes(service, 3)
        self.assertEqual(self.fleet.sent(CommandType.REQUEST_CHARGE),
                         [("tractor_3", "charger_2")])
        self.assertEqual(self.fleet.occupied["charger_2"], "tractor_3")
        self.assertEqual(service.document()["charging"]["tractors"]["tractor_3"]["state"],
                         "charging")
        self.assertEqual(service.document()["charging"]["waits"]["tractor_3"]["intent"],
                         "charging")

    def test_from_the_resume_level_it_works_again_and_ends_its_charge(self):
        service = self.service(pilot({"top_up_below_pct": 0}, tractor_3=15.0),
                               clock_min=9 * 60.0)
        self.minutes(service, 4)
        self.assertNotIn("tractor_3", service.document()["assignments"])
        self.fleet.soc["tractor_3"] = 55.0
        self.minutes(service, 2)
        self.assertIn("tractor_3", service.document()["assignments"])
        self.assertIn(("tractor_3", None), self.fleet.sent(CommandType.RELEASE_CHARGE))
        self.assertEqual(self.fleet.occupied["charger_2"], None)

    def test_summary_lines_say_what_a_waiting_tractor_waits_for(self):
        service = self.service(pilot({"top_up_below_pct": 0},
                                     tractor_1=14.0, tractor_2=18.0, tractor_3=12.0))
        self.minutes(service, 1)
        lines = service.summary_lines()
        self.assertIn("tractor_2 -> waiting for a charger (place 1 in the queue)", lines)
        self.assertIn("tractor_3 -> charger_2, on its way to charge", lines)


class TestWhatEachTractorIsMeantToDo(ServiceCase):
    """``intents()``: the scheduler's assignment and the policy's plan in the
    words of intent.py, which travel with the motion summary so that a tractor
    that waits is not taken for one that is stuck."""

    def test_three_low_batteries_and_two_chargers(self):
        service = self.service(pilot({"top_up_below_pct": 0},
                                     tractor_1=14.0, tractor_2=18.0, tractor_3=12.0))
        said = lambda: {t: (row["intent"], row["wait_reason"], row.get("wait_left_min"))   # noqa: E731
                        for t, row in service.intents().items()}
        self.minutes(service, 1)
        self.assertEqual(said(), {"tractor_1": ("travel", "none", None),
                                  "tractor_2": ("wait", "charger_queue", None),
                                  "tractor_3": ("travel", "none", None)})
        # The places the policy sent them to: "arrived" is judged against these.
        plans = service.charging.plans()
        self.assertEqual({t: plans[t]["target"] for t in plans}, {
            "tractor_1": list(PADS["charger_1"]), "tractor_2": list(HOMES["tractor_2"]),
            "tractor_3": list(PADS["charger_2"])})
        self.minutes(service, 1)
        # Asked for the charge, not served yet: the only wait with an end, and
        # the end is the policy's own patience.
        self.assertEqual(said(), {"tractor_1": ("charge", "charger_power", charging.PATIENCE_MIN),
                                  "tractor_2": ("wait", "charger_queue", None),
                                  "tractor_3": ("charge", "charger_power", charging.PATIENCE_MIN)})
        self.minutes(service, 1)
        self.assertEqual(said(), {"tractor_1": ("charge", "charging", None),
                                  "tractor_2": ("wait", "charger_queue", None),
                                  "tractor_3": ("charge", "charging", None)})

    def test_with_the_policy_off_only_the_scheduler_speaks(self):
        service = self.service(pilot(), clock_min=9 * 60.0)
        self.assertEqual({row["intent"] for row in service.intents().values()}, {"idle"})
        self.minutes(service, 2)
        self.assertEqual(service.charging.plans(), {})
        self.assertEqual({t: (row["intent"], row["wait_reason"])
                          for t, row in service.intents().items()},
                         dict.fromkeys(HOMES, ("work", "none")))


class TestATaskThatIsTakenAway(ServiceCase):
    def started(self, **policy):
        """09:00 on the pilot farm: every tractor has a task and is on its way."""
        service = self.service(pilot({"top_up_below_pct": 0, "no_new_work_below_pct": 0,
                                      **policy}), clock_min=9 * 60.0 - 1)
        self.minutes(service, 1)
        self.mine = service.document()["assignments"]["tractor_1"]
        return service

    def test_on_its_way_it_is_queued_again_like_a_preempted_one(self):
        service = self.started()
        self.assertEqual(self.task(service, self.mine)["phase"], "TRANSIT")
        self.fleet.soc["tractor_1"] = 9.0
        self.fleet.submitted.clear()
        service.tick()
        row = self.task(service, self.mine)
        self.assertEqual(row["interruptions"], 1)
        self.assertNotEqual(row["assigned_tractor"], "tractor_1")
        self.assertEqual((row["progress_pct"], row["transit_progress_pct"]), (0.0, 0.0))
        self.assertIn(("tractor_1", None), self.fleet.sent(CommandType.PREEMPT_TASK))
        self.assertNotIn("tractor_1", service.document()["assignments"])
        policy = service.charging_document()
        self.assertEqual(policy["tractors"]["tractor_1"]["task_taken"], self.mine)
        self.assertEqual(policy["resumable_tasks"], {})

    def test_at_work_the_work_that_was_done_stays_done(self):
        service = self.started()
        self.minutes(service, 2)                              # arrived (the clock's own transit)
        self.assertEqual(self.task(service, self.mine)["phase"], "EXECUTING")
        duration = self.task(service, self.mine)["duration_minutes"]
        self.minutes(service, duration // 2)
        done = self.task(service, self.mine)["progress_pct"]
        self.assertGreater(done, 25.0)
        self.assertLess(done, 75.0)
        whole = service.task_goals()["tasks"][self.mine]["work_seconds"]
        self.fleet.soc["tractor_1"] = 9.0
        service.tick()
        row = self.task(service, self.mine)
        self.assertEqual((row["state"], row["interruptions"]), ("deferred", 1))
        self.assertAlmostEqual(row["progress_pct"], done, delta=0.1)
        self.assertEqual(service.charging_document()["resumable_tasks"], {self.mine: row["progress_pct"]})
        # Whoever continues it is told the rest of the work, not all of it.
        rest = service.task_goals()["tasks"][self.mine]["work_seconds"]
        self.assertAlmostEqual(rest, whole * (1.0 - done / 100.0), delta=0.1)
        # ... and its progress goes on from where it stood, to the end.
        seen, working = [], 0
        for _ in range(60):
            self.fleet.clock_min += 1.0
            service.tick()
            row = self.task(service, self.mine)
            if row["phase"] == "EXECUTING":
                working += 1
                seen.append(row["progress_pct"])
            if row["state"] == "completed":
                break
        self.assertEqual(row["state"], "completed")
        self.assertNotEqual(row["assigned_tractor"], "tractor_1", "it is still charging")
        self.assertGreaterEqual(min(seen), done - 0.1, "never started again from nothing")
        self.assertLessEqual(working, duration - duration // 2 + 2, "only the rest was worked")
        self.assertEqual(service.charging_document()["resumable_tasks"], {})

    def test_an_engines_report_counts_towards_the_rest_only(self):
        service = self.started()
        report = {"kind": "lightweight", "tractors": {"tractor_1": {
            "pose": [30.0, 62.0], "task_id": self.mine, "at_task": True, "moving": False,
            "transit_progress_pct": 100.0, "task_progress_pct": 40.0, "task_complete": False}}}
        service.report_physical(report)
        self.minutes(service, 2)
        self.assertAlmostEqual(self.task(service, self.mine)["progress_pct"], 40.0)
        self.fleet.soc["tractor_1"] = 9.0
        service.tick()
        self.assertEqual(self.task(service, self.mine)["state"], "deferred")
        # Another tractor is given it later, and its engine counts from nothing.
        task = service._tasks[self.mine]
        for other_task in service._tasks.values():            # nothing else is left to do
            if other_task is not task:
                service._complete(other_task, service._now(), "clock")
        self.minutes(service, 1)
        other = task.assigned_tractor_id
        self.assertIn(other, ("tractor_2", "tractor_3"))
        for reported, shown in ((0.0, 40.0), (50.0, 70.0), (100.0, 100.0)):
            service.report_physical({"kind": "lightweight", "tractors": {other: {
                "pose": [30.0, 62.0], "task_id": self.mine, "at_task": True, "moving": False,
                "transit_progress_pct": 100.0, "task_progress_pct": reported,
                "task_complete": reported >= 100.0}}})
            self.minutes(service, 1)
            self.assertAlmostEqual(task.progress_pct, shown, delta=0.01)
        self.assertEqual(self.task(service, self.mine)["state"], "completed")

    def test_a_new_farm_day_forgets_what_was_half_done(self):
        service = self.started()
        self.minutes(service, 6)
        self.fleet.soc["tractor_1"] = 9.0
        service.tick()
        self.assertTrue(service.charging_document()["resumable_tasks"])
        service.begin_day()
        self.assertEqual(service.charging_document()["resumable_tasks"], {})
        self.assertEqual(service.charging_document()["tractors"]["tractor_1"]["state"], "ready")


class TestWhatTheSimulatorIsTold(ServiceCase):
    def goals(self, service):
        return contract.goals_from_snapshot(
            contract.scene_from_config(service._raw),
            codec.snapshot_to_dict(self.fleet.snapshot()), service.task_goals())["goals"]

    def test_a_tractor_on_its_way_to_charge_is_sent_to_the_pad_that_is_kept_for_it(self):
        service = self.service(pilot({"top_up_below_pct": 0}, tractor_3=15.0))
        service.charging.settings = charging.Settings.from_mapping(
            {"enabled": True, "top_up_below_pct": 0})
        self.fleet.submit = lambda commands: [CommandAck(c, True, "") for c in commands]
        self.minutes(service, 1)
        goal = self.goals(service)["tractor_3"]
        self.assertEqual(goal["target"], [90.0, 16.0])
        self.assertEqual((goal["activity"], goal["purpose"]), ("charging", "returning"))
        self.assertEqual(goal["docked_charger"], "charger_2")
        self.assertIs(goal["charging"], False, "no power before it stands there")
        self.assertIsNone(goal["task_id"])

    def test_a_tractor_that_waits_is_sent_to_its_waiting_place(self):
        service = self.service(pilot({"top_up_below_pct": 0},
                                     tractor_1=14.0, tractor_2=18.0, tractor_3=12.0))
        self.minutes(service, 1)
        goal = self.goals(service)["tractor_2"]
        self.assertEqual(goal["target"], [88.0, 26.0])
        self.assertEqual((goal["activity"], goal["purpose"], goal["docked_charger"]),
                         ("charging", "queued", None))

    def test_a_tractor_that_makes_room_is_not_held_on_the_pad_it_leaves(self):
        service = self.service(pilot({"top_up_below_pct": 0},
                                     tractor_1=14.0, tractor_2=18.0, tractor_3=12.0))
        self.minutes(service, 3)
        self.assertEqual(self.fleet.occupied["charger_1"], "tractor_1")
        self.fleet.soc["tractor_1"] = 85.0
        self.fleet.submit = lambda commands: [CommandAck(c, True, "") for c in commands]
        self.minutes(service, 1)                              # released; the devices are slow
        self.assertEqual(self.fleet.occupied["charger_1"], "tractor_1")
        goal = self.goals(service)["tractor_1"]
        self.assertEqual(goal["target"], [78.0, 26.0])
        self.assertEqual((goal["purpose"], goal["docked_charger"]), ("leaving", None))

    def test_a_task_comes_before_a_top_up(self):
        service = self.service(pilot({}, tractor_2=55.0), clock_min=9 * 60.0 - 2)
        self.minutes(service, 1)
        self.assertEqual(self.goals(service)["tractor_2"]["purpose"], "returning")
        self.minutes(service, 2)                              # 09:00: the scheduler takes it
        goal = self.goals(service)["tractor_2"]
        self.assertEqual(goal["activity"], "task")
        self.assertNotIn("purpose", goal)

    def test_an_empty_tractor_is_sent_nowhere(self):
        service = self.service(pilot({"top_up_below_pct": 0}, tractor_3=1.5))
        self.fleet.exhausted.add("tractor_3")
        self.minutes(service, 2)
        goal = self.goals(service)["tractor_3"]
        self.assertEqual((goal["activity"], goal["target"]), ("idle", [98.0, 26.0]))
        self.assertEqual(service.document()["charging"]["tractors"]["tractor_3"]["state"],
                         "stranded")
        self.assertEqual(self.fleet.sent(CommandType.REQUEST_CHARGE), [])

    def test_without_the_policy_the_goals_are_as_they_always_were(self):
        service = self.service(pilot(None, tractor_3=15.0))
        self.minutes(service, 2)
        for goal in self.goals(service).values():
            self.assertEqual(goal["activity"], "idle")
            self.assertNotIn("purpose", goal)


class TestWhatAPersonAsks(ServiceCase):
    def test_it_can_be_switched_on_and_off_while_the_farm_runs(self):
        service = self.service(pilot(None, tractor_3=15.0))
        self.minutes(service, 2)
        self.assertEqual(self.fleet.sent(CommandType.REQUEST_CHARGE), [])
        answer = service.charging_command({"enabled": True})
        self.assertTrue(answer["accepted"] and answer["charging"]["active"])
        self.minutes(service, 3)
        self.assertIn(("tractor_3", "charger_2"), self.fleet.sent(CommandType.REQUEST_CHARGE))
        self.assertFalse(service.charging_command({"enabled": False})["charging"]["active"])

    def test_a_wrong_setting_changes_nothing(self):
        service = self.service(pilot({}))
        answer = service.charging_command({"settings": {"reserve_pct": 15, "queue": "lifo"}})
        self.assertFalse(answer["accepted"])
        self.assertIn("queue", answer["reason"])
        self.assertEqual(answer["charging"]["settings"]["reserve_pct"], 10.0)
        answer = service.charging_command({"settings": {"reserve_pct": 15}})
        self.assertEqual((answer["accepted"], answer["charging"]["settings"]["reserve_pct"]),
                         (True, 15.0))

    def test_one_tractor_can_be_taken_out_of_the_policys_hands(self):
        service = self.service(pilot({}, tractor_3=15.0))
        self.assertEqual(service.charging_command(
            {"tractor": "tractor_3", "action": "manual"})["mode"], "manual")
        self.minutes(service, 4)
        self.assertEqual(self.fleet.sent(CommandType.REQUEST_CHARGE)[:1],
                         [("tractor_2", "charger_2")], "only tractor_2 (55 %) tops up")
        self.assertNotIn("tractor_3", [t for t, _ in self.fleet.sent(CommandType.REQUEST_CHARGE)])

    def test_what_is_not_a_request_is_refused(self):
        service = self.service(pilot({}))
        for payload in ([], {}, {"tractor": "tractor_9", "action": "charge"},
                        {"tractor": "tractor_1", "action": "fly"}):
            answer = service.charging_command(payload)
            self.assertFalse(answer["accepted"], payload)
            self.assertTrue(answer["reason"])


class TestTheRecord(ServiceCase):
    def test_what_the_policy_did_is_in_the_run_with_its_reason(self):
        outbox = runs.EventOutbox()
        recorder = runs.RunRecorder(outbox, describe=lambda: {"farm_id": "test"})
        service = self.service(pilot({"top_up_below_pct": 0}, tractor_3=15.0),
                               recorder=recorder)
        self.minutes(service, 3)
        events = [e for e in outbox.retained() if e["kind"].startswith("charging.")]
        kinds = [e["kind"] for e in events]
        self.assertEqual(kinds[:4], ["charging.needs_charge", "charging.returning",
                                     "charging.asks_for_charge", "charging.charging"])
        run_id = recorder.current()["run_id"]
        for event in events:
            self.assertEqual((event["run_id"], event["tractor_id"]), (run_id, "tractor_3"))
            self.assertTrue(event["data"]["reason"])
            self.assertIn(event["kind"].split(".", 1)[1], charging.EVENTS)
        self.assertEqual(events[1]["subject"], "charger_2")
        self.assertAlmostEqual(events[0]["farm_min"], 481.0)


# ---------------------------------------------------------------------------------------
#  A charger can be named, all the way down to the simulated devices
# ---------------------------------------------------------------------------------------
class TestNamingACharger(unittest.TestCase):
    def fleet(self, cfg=None):
        endpoints = [DeviceEndpoint(e.device_id, e.kind, "fake", {}, e.points)
                     for e in build_device_endpoints(cfg or pilot())]
        return DeviceFleetInterface(endpoints)

    def test_the_command_carries_it_and_survives_the_wire(self):
        command = Command.request_charge("tractor_1", "charger_2")
        self.assertEqual((command.type, command.target_id, command.value),
                         (CommandType.REQUEST_CHARGE, "tractor_1", "charger_2"))
        self.assertIsNone(Command.request_charge("tractor_1").value)
        again = codec.command_from_dict(codec.command_to_dict(command))
        self.assertEqual(again, command)
        self.assertEqual(codec.commands_from_payload({"commands": [
            {"type": "request_charge", "target_id": "tractor_1"}]})[0].value, None)

    def test_the_tractor_is_told_before_it_is_asked(self):
        fleet = self.fleet()
        ack, = fleet.submit([Command.request_charge("tractor_1", "charger_2")])
        self.assertEqual((ack.accepted, ack.reason), (True, "at charger_2"))
        self.assertEqual(fleet._ios["tractor_1"].writes,
                         [("charge_target", 2.0), ("charge_request", 1.0)])

    def test_no_name_clears_an_earlier_choice(self):
        fleet = self.fleet()
        fleet.submit([Command.request_charge("tractor_1", "charger_2"),
                      Command.release_charge("tractor_1"),
                      Command.request_charge("tractor_1")])
        self.assertEqual(fleet._ios["tractor_1"].writes[-2:],
                         [("charge_target", 0.0), ("charge_request", 1.0)])

    def test_an_unknown_charger_is_refused_and_nothing_is_written(self):
        fleet = self.fleet()
        ack, = fleet.submit([Command.request_charge("tractor_1", "charger_9")])
        self.assertFalse(ack.accepted)
        self.assertIn("charger_9", ack.reason)
        self.assertEqual(fleet._ios["tractor_1"].writes, [])

    def test_a_tractor_that_cannot_be_told_takes_the_request_anyway(self):
        """A real tractor, or an older simulator: the request is not lost, and
        the answer says that the choice was."""
        cfg = pilot()
        cfg["integrations"]["fleet"]["source_kind"] = "field_devices"
        fleet = self.fleet(cfg)
        self.assertNotIn("charge_target", fleet._endpoints["tractor_1"].points)
        named, plain = fleet.submit([Command.request_charge("tractor_1", "charger_2"),
                                     Command.request_charge("tractor_2")])
        self.assertTrue(named.accepted and plain.accepted)
        self.assertIn("cannot be told a charger", named.reason)
        self.assertEqual(plain.reason, "")
        self.assertEqual(fleet._ios["tractor_1"].writes, [("charge_request", 1.0)])

    def test_only_the_bundled_simulator_is_asked_for_that_point(self):
        simulated = {e.device_id: e for e in build_device_endpoints(pilot())}
        spec = simulated["tractor_1"].points["charge_target"]
        self.assertEqual((spec.address, spec.writable, spec.optional),
                         ("Charge_Target", True, True))

    def test_a_missing_optional_node_is_no_broken_connection(self):
        """An older simulator has no Charge_Target.  Writing it must not drop the
        session that every reading of that tractor uses."""
        io = OpcUaDeviceIO(DeviceEndpoint("tractor_1", "tractor", "opcua", {}, {
            "charge_target": PointSpec("charge_target", "Charge_Target", writable=True,
                                       optional=True)}))
        io._client = object()                                   # connected, as far as it knows
        with self.assertRaises(LookupError):
            io.write("charge_target", 2)
        self.assertIsNotNone(io._client)

        fleet = self.fleet()
        device = fleet._ios["tractor_1"]

        def write_to_an_older_simulator(point, value):
            if point == "charge_target":
                raise LookupError(point)
            device.writes.append((point, float(value)))
        device.write = write_to_an_older_simulator
        ack, = fleet.submit([Command.request_charge("tractor_1", "charger_2")])
        self.assertTrue(ack.accepted)
        self.assertIn("cannot be told a charger", ack.reason)
        self.assertEqual(fleet._ios["tractor_1"].writes, [("charge_request", 1.0)])

    def test_the_reference_simulation_honours_a_name_too(self):
        fleet = SimulationFleetInterface()
        ack, = fleet.submit([Command.request_charge("T1", "CH2")])
        self.assertEqual((ack.accepted, ack.reason), (True, "docked at CH2"))
        taken, = fleet.submit([Command.request_charge("T2", "CH2")])
        self.assertEqual((taken.accepted, taken.reason), (False, "CH2 is taken"))
        self.assertFalse(fleet.submit([Command.request_charge("T2", "CH9")])[0].accepted)
        self.assertEqual(fleet.submit([Command.request_charge("T2")])[0].reason,
                         "docked at CH1")


class TestTheSimulatedDevices(unittest.TestCase):
    def setUp(self):
        self.farm = FarmState.from_config(pilot())
        self.t1, self.t2, self.t3 = self.farm.tractors

    def docked(self):
        return {c.id: c.docked for c in self.farm.chargers}

    def test_a_named_charger_is_taken_though_another_comes_first(self):
        self.t1.charge_request, self.t1.charge_target = True, "charger_2"
        self.farm.tick(60.0)
        self.assertEqual(self.docked(), {"charger_1": None, "charger_2": "tractor_1"})

    def test_without_a_name_it_is_the_first_free_one_as_before(self):
        self.t1.charge_request = True
        self.farm.tick(60.0)
        self.assertEqual(self.docked(), {"charger_1": "tractor_1", "charger_2": None})

    def test_a_named_charger_that_is_taken_is_waited_for(self):
        self.t1.charge_request, self.t1.charge_target = True, "charger_2"
        self.farm.tick(60.0)
        self.t2.charge_request, self.t2.charge_target = True, "charger_2"
        self.farm.tick(60.0)
        self.assertEqual(self.docked(), {"charger_1": None, "charger_2": "tractor_1"})
        self.assertFalse(self.t2.charging)
        self.t1.charge_request = False
        self.farm.tick(60.0)
        self.farm.tick(60.0)
        self.assertEqual(self.docked(), {"charger_1": None, "charger_2": "tractor_2"})

    def test_giving_power_back_does_not_ask_for_a_named_charger(self):
        self.t1.v2l_kw, self.t1.charge_target = 3.0, "charger_2"
        self.farm.tick(60.0)
        self.assertEqual(self.docked(), {"charger_1": "tractor_1", "charger_2": None})

    def test_the_node_holds_a_number_and_anything_else_means_any(self):
        self.assertEqual(charger_by_number(self.farm, 1), "charger_1")
        self.assertEqual(charger_by_number(self.farm, 2.0), "charger_2")
        for other in (0, 3, -1, None, "x"):
            self.assertIsNone(charger_by_number(self.farm, other), other)


if __name__ == "__main__":
    unittest.main()
