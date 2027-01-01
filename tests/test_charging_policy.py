"""The charging policy by itself: when a tractor goes back to charge, to which
charger, who waits, who gives way, and what a person can overrule.

No farm, no engine, no devices: the policy is shown tractors and chargers and
answers with decisions (harvest_integrations/charging.py).  The small yard below
stands in for the devices: it takes a charge request the way the simulated
devices do, and nothing else.
"""
import math
import os
import unittest
from unittest import mock

from harvest_control.interface import Command, CommandType
from harvest_integrations import charging
from harvest_integrations.charging import (CHARGING, LEAVING, QUEUED, READY, RETURNING,
                                           STRANDED, ChargePolicy, Seen, Settings)

CHARGERS = {"charger_1": (84.0, 16.0), "charger_2": (90.0, 16.0)}
HOMES = {"tractor_1": (78.0, 26.0), "tractor_2": (88.0, 26.0), "tractor_3": (98.0, 26.0)}
FIELD = (30.0, 62.0)                                    # a task in Block A
CAPACITY, PER_KM, SPEED = 44.0, 0.5, 10_000.0 / 60.0    # the pilot farm; 10 km/h


class Yard:
    """Three tractors, two chargers, and devices that do what they are asked."""

    def __init__(self, simulated=True, **settings):
        self.policy = ChargePolicy(
            Settings.from_mapping({"enabled": True, **settings}), chargers=CHARGERS,
            homes=HOMES, capacity_kwh=CAPACITY, driving_kwh_per_km=PER_KM,
            speed_m_per_min=SPEED, simulated=simulated)
        self.clock = 8 * 60.0
        self.soc = {"tractor_1": 90.0, "tractor_2": 90.0, "tractor_3": 90.0}
        self.pos = dict(HOMES)
        self.moving, self.task, self.exhausted = {}, {}, set()
        self.physical = True
        self.occupied = {"charger_1": None, "charger_2": None}
        self.sent = []

    def look(self, minutes=1.0):
        self.clock = (self.clock + minutes) % 1440.0
        seen = [Seen(id=t, soc_pct=self.soc[t], position=self.pos[t], physical=self.physical,
                     moving=self.moving.get(t, False), task=self.task.get(t),
                     exhausted=t in self.exhausted) for t in sorted(self.soc)]
        decision = self.policy.decide(self.clock, seen, dict(self.occupied))
        for tractor in decision.interrupt:
            self.task.pop(tractor, None)
        for command in decision.commands:
            self.devices(command)
        self.sent.extend(decision.commands)
        return decision

    def devices(self, command):
        """A request docks the tractor at the charger it names, if that is free."""
        tractor = command.target_id
        if command.type == CommandType.REQUEST_CHARGE:
            wanted = command.value or next((c for c, t in self.occupied.items() if t is None), None)
            if wanted and self.occupied[wanted] is None and tractor not in self.occupied.values():
                self.occupied[wanted] = tractor
        elif command.type == CommandType.RELEASE_CHARGE:
            for charger, who in self.occupied.items():
                if who == tractor:
                    self.occupied[charger] = None

    def drive(self):
        """Every tractor the policy is moving stands where it was sent."""
        for tractor, goal in self.policy.goals().items():
            self.pos[tractor] = (goal["target"][0], goal["target"][1])

    def state(self, tractor):
        return self.policy.plan(tractor).state

    def kinds(self, tractor=None):
        return [(c.type, c.target_id, c.value) for c in self.sent
                if tractor is None or c.target_id == tractor]


def return_level(metres, reserve=10.0, margin=2.0):
    return reserve + metres / 1000.0 * PER_KM * margin / CAPACITY * 100.0


class TestSettings(unittest.TestCase):
    def test_the_policy_is_off_unless_it_is_switched_on(self):
        self.assertFalse(Settings().enabled)
        self.assertFalse(Settings.from_config({}).enabled)
        self.assertTrue(Settings.from_config(
            {"integrations": {"charging_policy": {"enabled": True}}}).enabled)

    def test_the_environment_can_switch_it_either_way(self):
        on = {"integrations": {"charging_policy": {"enabled": True}}}
        with mock.patch.dict(os.environ, {"HARVEST_AUTO_CHARGE": "0"}):
            self.assertFalse(Settings.from_config(on).enabled)
        with mock.patch.dict(os.environ, {"HARVEST_AUTO_CHARGE": "1"}):
            self.assertTrue(Settings.from_config({}).enabled)
        with mock.patch.dict(os.environ, {"HARVEST_AUTO_CHARGE": "perhaps"}):
            self.assertTrue(Settings.from_config(on).enabled)

    def test_a_wrong_value_is_said_and_never_silently_used(self):
        settings = Settings.from_mapping({"reserve_pct": 1, "selection": "closest",
                                          "enabled": "yes", "trip_margin": "2", "colour": 3})
        text = " | ".join(settings.problems)
        for word in ("reserve_pct", "selection", "enabled", "trip_margin", "colour"):
            self.assertIn(word, text)
        self.assertEqual(settings.reserve_pct, charging.MIN_RESERVE_PCT)
        self.assertEqual(settings.selection, "nearest")
        self.assertFalse(settings.enabled)

    def test_a_tractor_that_may_work_again_is_not_sent_straight_back(self):
        settings = Settings.from_mapping({"no_new_work_below_pct": 40, "resume_at_pct": 30,
                                          "yield_at_pct": 20})
        self.assertEqual(settings.resume_at_pct, 45.0)
        self.assertEqual(settings.yield_at_pct, 45.0)
        self.assertEqual(len(settings.problems), 2)

    def test_changing_settings_while_it_runs_is_all_or_nothing(self):
        yard = Yard()
        wanted = yard.policy.configure({"reserve_pct": 15, "queue": "sideways"})
        self.assertTrue(wanted.problems)
        self.assertEqual(yard.policy.settings.reserve_pct, 10.0)
        wanted = yard.policy.configure({"reserve_pct": 15, "queue": "fifo"})
        self.assertFalse(wanted.problems)
        self.assertEqual((yard.policy.settings.reserve_pct, yard.policy.settings.queue),
                         (15.0, "fifo"))
        self.assertTrue(yard.policy.settings.enabled, "what was not named stays")


class TestWhenItIsOff(unittest.TestCase):
    def test_nothing_is_decided(self):
        yard = Yard(enabled=False)
        yard.soc["tractor_3"] = 4.0
        yard.task["tractor_3"] = "task_001"
        decision = yard.look()
        self.assertEqual((decision.withhold, decision.interrupt, decision.commands),
                         (set(), {}, []))
        self.assertEqual(yard.policy.goals(), {})
        self.assertEqual(yard.policy.document()["inactive_reason"], "switched off")

    def test_real_field_devices_are_never_commanded_unasked(self):
        yard = Yard(simulated=False)
        yard.soc["tractor_3"] = 4.0
        self.assertFalse(yard.look().commands)
        self.assertIn("real field devices", yard.policy.inactive_reason)
        allowed = Yard(simulated=False, allow_field_devices=True)
        allowed.soc["tractor_3"] = 4.0
        allowed.look()
        self.assertEqual(allowed.state("tractor_3"), RETURNING)

    def test_switching_it_off_lets_every_tractor_go(self):
        yard = Yard()
        yard.soc["tractor_3"] = 15.0
        self.assertIn("tractor_3", yard.look().withhold)
        yard.policy.configure({"enabled": False})
        decision = yard.look()
        self.assertEqual(decision.withhold, set())
        self.assertEqual(yard.state("tractor_3"), READY)
        self.assertEqual(decision.events[-1]["event"], "policy_off")


class TestTheReturnLevel(unittest.TestCase):
    def test_it_is_the_reserve_plus_the_way_to_the_nearest_charger(self):
        yard = Yard()
        yard.pos["tractor_1"] = FIELD
        metres = math.hypot(84.0 - 30.0, 16.0 - 62.0)
        seen = Seen("tractor_1", 50.0, FIELD)
        self.assertAlmostEqual(yard.policy.return_level(seen), return_level(metres), places=6)
        self.assertEqual(yard.policy.nearest(seen)[0], "charger_1")
        # A kilometre at 0.5 kWh/km, counted twice, of 44 kWh.
        self.assertAlmostEqual(yard.policy.trip_pct(1000.0), 2 * 0.5 / 44.0 * 100.0)

    def test_above_it_a_working_tractor_is_left_alone(self):
        yard = Yard(top_up_below_pct=0)
        yard.pos["tractor_1"], yard.task["tractor_1"] = FIELD, "task_001"
        yard.soc["tractor_1"] = return_level(70.94) + 0.2
        decision = yard.look()
        self.assertEqual((decision.interrupt, decision.withhold), ({}, set()))
        self.assertEqual(yard.state("tractor_1"), READY)

    def test_at_it_the_tractor_goes_back_out_of_its_task(self):
        yard = Yard()
        yard.pos["tractor_1"], yard.task["tractor_1"] = FIELD, "task_001"
        yard.soc["tractor_1"] = 10.1
        decision = yard.look()
        self.assertIn("tractor_1", decision.interrupt)
        self.assertIn("tractor_1", decision.withhold)
        self.assertEqual(yard.state("tractor_1"), RETURNING)
        reason = decision.interrupt["tractor_1"]
        for part in ("10.1 %", "return level 10.2 %", "reserve 10 %", "71 m", "charger_1"):
            self.assertIn(part, reason)
        self.assertEqual(yard.policy.goals()["tractor_1"], {
            "state": RETURNING, "charger": "charger_1", "target": [84.0, 16.0],
            "reason": reason})
        self.assertEqual(yard.policy.document()["tractors"]["tractor_1"]["task_taken"],
                         "task_001")

    def test_a_tractor_without_work_gets_none_below_the_second_level(self):
        yard = Yard(top_up_below_pct=0)
        yard.soc["tractor_2"] = 24.0
        decision = yard.look()
        self.assertIn("tractor_2", decision.withhold)
        self.assertEqual(yard.state("tractor_2"), RETURNING)
        self.assertIn("no new work before a charge", yard.policy.plan("tractor_2").reason)
        # ... and one that is at work goes on, down to the return level.
        yard = Yard(top_up_below_pct=0)
        yard.soc["tractor_2"], yard.task["tractor_2"] = 24.0, "task_002"
        self.assertEqual(yard.look().withhold, set())

    def test_a_battery_that_falls_fast_goes_back_before_the_level(self):
        """The stop takes time to reach a tractor at PTO work.  Measured without
        this on the pilot farm: sent back at 10.11 %, at the charger with 9.63 %."""
        yard = Yard(top_up_below_pct=0)
        yard.pos["tractor_1"], yard.task["tractor_1"] = FIELD, "task_001"
        level = return_level(70.94)
        yard.soc["tractor_1"] = level + 1.5
        self.assertEqual(yard.look().interrupt, {})
        yard.soc["tractor_1"] -= 0.38                          # 10 kW for a farm minute
        self.assertEqual(yard.look().interrupt, {}, "two minutes of it are 0.76 %: not yet")
        yard.soc["tractor_1"] -= 0.38
        decision = yard.look()
        self.assertAlmostEqual(yard.soc["tractor_1"], level + 0.74)
        reason = decision.interrupt["tractor_1"]
        for part in ("falls by 0.38 % a farm minute", "return level 10.2 %", "within 2 minutes"):
            self.assertIn(part, reason)
        self.assertEqual(yard.policy.document()["tractors"]["tractor_1"]["falling_pct_per_min"],
                         0.38)

    def test_a_battery_that_hardly_falls_goes_back_at_the_level(self):
        yard = Yard(top_up_below_pct=0)
        yard.pos["tractor_1"], yard.task["tractor_1"] = FIELD, "task_001"
        level = return_level(70.94)
        yard.soc["tractor_1"] = level + 0.1
        for _ in range(3):                                     # standby: 0.011 % a minute
            self.assertEqual(yard.look().interrupt, {})
            yard.soc["tractor_1"] -= 0.011
        self.assertEqual(yard.look().interrupt, {})
        yard.soc["tractor_1"] = level - 0.01
        self.assertIn("has reached the return level", yard.look().interrupt["tractor_1"])

    def test_the_fall_is_measured_over_farm_time_not_over_looks(self):
        yard = Yard(top_up_below_pct=0)
        yard.pos["tractor_1"], yard.task["tractor_1"] = FIELD, "task_001"
        yard.soc["tractor_1"] = 50.0
        yard.look()
        for _ in range(4):                                     # four looks in one farm minute
            yard.soc["tractor_1"] -= 0.1
            yard.look(0.25)
        self.assertAlmostEqual(yard.policy.plan("tractor_1").drop_per_min, 0.4)
        yard.soc["tractor_1"] -= 5.0                           # the farm stood still for a while
        yard.look(30.0)
        self.assertEqual(yard.policy.plan("tractor_1").drop_per_min, 0.0)
        yard.soc["tractor_1"] += 3.0                           # a charge is no fall
        yard.look()
        self.assertEqual(yard.policy.plan("tractor_1").drop_per_min, 0.0)


class TestAskingForTheCharge(unittest.TestCase):
    def setUp(self):
        self.yard = Yard(top_up_below_pct=0)
        self.yard.soc["tractor_3"] = 15.0

    def test_not_before_the_tractor_stands_at_its_charger(self):
        yard = self.yard
        yard.look()
        self.assertEqual(yard.policy.plan("tractor_3").charger, "charger_2")   # the nearest
        self.assertEqual(yard.sent, [])
        yard.pos["tractor_3"] = (90.0, 19.0)                # three metres short
        yard.look()
        self.assertEqual(yard.sent, [])
        yard.pos["tractor_3"], yard.moving["tractor_3"] = (90.0, 17.0), True
        yard.look()
        self.assertEqual(yard.sent, [], "still rolling")
        yard.moving["tractor_3"] = False
        decision = yard.look()
        self.assertEqual(yard.kinds(), [(CommandType.REQUEST_CHARGE, "tractor_3", "charger_2")])
        self.assertIn("asks_for_charge", [e["event"] for e in decision.events])
        yard.look()
        self.assertEqual(yard.state("tractor_3"), CHARGING)
        self.assertEqual(len(yard.sent), 1, "asked once: the devices have it")
        self.assertEqual(yard.policy.goals(), {}, "from here the devices say where it is")

    def test_without_an_engine_the_way_takes_the_time_the_model_says(self):
        yard = self.yard
        yard.physical = False
        yard.pos["tractor_3"] = (590.0, 16.0)               # 500 m from charger_2: 3 minutes
        yard.soc["tractor_3"] = 10.5
        yard.look()
        self.assertEqual(yard.state("tractor_3"), RETURNING)
        yard.look()
        yard.look()
        self.assertEqual(yard.sent, [])
        yard.look()
        self.assertEqual(yard.kinds(), [(CommandType.REQUEST_CHARGE, "tractor_3", "charger_2")])

    def test_a_request_the_devices_do_not_show_is_said_again(self):
        yard = self.yard
        yard.devices = lambda command: None                 # they do not answer
        yard.look()
        yard.drive()
        for _ in range(14):
            yard.look()
        self.assertEqual(len(yard.sent), 3)                 # at once, and after 6 and 12 minutes
        self.assertEqual(yard.state("tractor_3"), RETURNING)
        self.assertIn("tractor_3", yard.look().withhold)

    def test_the_first_charger_can_be_preferred_to_the_nearest(self):
        yard = Yard(top_up_below_pct=0, selection="first")
        yard.soc["tractor_3"] = 15.0
        yard.look()
        self.assertEqual(yard.policy.plan("tractor_3").charger, "charger_1")

    def test_a_charger_somebody_else_took_meanwhile_is_given_up(self):
        yard = self.yard
        yard.look()
        yard.occupied["charger_2"] = "tractor_1"            # a person sent tractor_1 there
        decision = yard.look()
        self.assertIn("charger_taken", [e["event"] for e in decision.events])
        self.assertEqual(yard.state("tractor_3"), QUEUED)
        yard.look()
        self.assertEqual((yard.state("tractor_3"), yard.policy.plan("tractor_3").charger),
                         (RETURNING, "charger_1"))


class TestTheQueue(unittest.TestCase):
    def low(self, **settings):
        yard = Yard(top_up_below_pct=0, **settings)
        yard.soc.update(tractor_1=14.0, tractor_2=18.0, tractor_3=12.0)
        return yard

    def test_two_chargers_for_three_tractors_the_lowest_first(self):
        yard = self.low()
        decision = yard.look()
        self.assertEqual(decision.withhold, {"tractor_1", "tractor_2", "tractor_3"})
        self.assertEqual((yard.state("tractor_3"), yard.state("tractor_1")),
                         (RETURNING, RETURNING))
        self.assertEqual(yard.state("tractor_2"), QUEUED)
        self.assertEqual(yard.policy.plan("tractor_3").charger, "charger_2")
        self.assertEqual(yard.policy.plan("tractor_1").charger, "charger_1")
        document = yard.policy.document()
        self.assertEqual(document["queue"], ["tractor_2"])
        self.assertEqual(document["tractors"]["tractor_2"]["queue_position"], 1)
        self.assertEqual(document["chargers"]["charger_1"]["kept_for"], "tractor_1")
        # It waits at its own place, and is told so as a goal.
        self.assertEqual(yard.policy.goals()["tractor_2"]["target"], [88.0, 26.0])
        self.assertEqual(yard.policy.waits()["tractor_2"]["wait_reason"], "charger_queue")

    def test_who_waited_longest_can_come_first_instead(self):
        yard = self.low(queue="fifo")
        yard.soc.update(tractor_1=90.0, tractor_3=90.0)
        yard.occupied.update(charger_1="tractor_1", charger_2="tractor_3")
        yard.look()                                         # tractor_2 (18 %) waits
        yard.soc["tractor_1"] = 90.0
        yard.policy.operator("tractor_1", "manual")         # the chargers stay taken
        yard.policy.operator("tractor_3", "manual")
        other = Seen("tractor_4", 11.0, (100.0, 30.0), True, False)
        yard.policy.homes["tractor_4"] = yard.policy.waiting["tractor_4"] = (100.0, 30.0)
        seen = [Seen(t, yard.soc[t], yard.pos[t], True, False) for t in sorted(yard.soc)]
        yard.policy.decide(yard.clock + 1, seen + [other], dict(yard.occupied))
        self.assertEqual(yard.policy.document()["queue"], ["tractor_2", "tractor_4"])
        yard.policy.configure({"queue": "need"})
        self.assertEqual(yard.policy.document()["queue"], ["tractor_4", "tractor_2"])

    def test_a_charged_tractor_gives_its_charger_up_to_one_that_waits(self):
        yard = self.low()
        yard.look()
        yard.drive()
        yard.look()
        yard.look()
        self.assertEqual((yard.state("tractor_1"), yard.state("tractor_3")), (CHARGING, CHARGING))
        yard.soc["tractor_1"] = 79.0
        self.assertEqual(yard.look().commands, [], "not charged enough to give way")
        yard.soc["tractor_1"] = 80.0
        decision = yard.look()
        self.assertEqual([(c.type, c.target_id) for c in decision.commands],
                         [(CommandType.RELEASE_CHARGE, "tractor_1")])
        self.assertEqual(yard.state("tractor_1"), LEAVING)
        self.assertIn("gives charger_1 up at 80.0 % for tractor_2 (18.0 %)",
                      yard.policy.plan("tractor_1").reason)
        # tractor_1 still stands on the pad: the charger is not handed on yet.
        yard.look()
        self.assertEqual(yard.state("tractor_2"), QUEUED)
        self.assertEqual(yard.policy.document()["chargers"]["charger_1"]["being_left_by"],
                         "tractor_1")
        self.assertEqual(yard.policy.goals()["tractor_1"]["target"], [78.0, 26.0])
        yard.pos["tractor_1"] = (84.0, 23.0)                # seven metres out
        yard.look()
        self.assertEqual(yard.policy.document()["chargers"]["charger_1"]["being_left_by"], None)
        yard.look()
        self.assertEqual((yard.state("tractor_2"), yard.policy.plan("tractor_2").charger),
                         (RETURNING, "charger_1"))
        self.assertEqual(yard.state("tractor_1"), LEAVING, "until it stands at its place")
        yard.pos["tractor_1"] = HOMES["tractor_1"]
        yard.look()
        self.assertEqual(yard.state("tractor_1"), READY)
        self.assertNotIn("tractor_1", yard.look().withhold)

    def test_only_one_tractor_gives_way_for_one_that_waits(self):
        yard = self.low()
        yard.look()
        yard.drive()
        yard.look()
        yard.look()
        yard.soc.update(tractor_1=95.0, tractor_3=96.0)
        decision = yard.look()
        self.assertEqual([c.target_id for c in decision.commands], ["tractor_3"],
                         "the fuller of the two")
        self.assertEqual(yard.look().commands, [])
        self.assertEqual(yard.state("tractor_1"), CHARGING)

    def test_an_idle_tractor_on_a_pad_makes_room(self):
        yard = Yard(top_up_below_pct=0)
        yard.pos["tractor_1"] = (84.0, 16.5)                # parked on charger_1, not charging
        yard.occupied["charger_2"] = "tractor_2"
        yard.policy.operator("tractor_2", "manual")
        yard.soc["tractor_3"] = 15.0
        decision = yard.look()
        self.assertEqual(yard.state("tractor_3"), QUEUED)
        self.assertEqual(yard.state("tractor_1"), LEAVING)
        self.assertEqual(decision.commands, [], "nothing to release: it was not charging")
        self.assertIn("makes room at charger_1 for tractor_3",
                      yard.policy.plan("tractor_1").reason)
        yard.drive()
        yard.look()
        self.assertEqual(yard.state("tractor_1"), READY)
        yard.look()
        self.assertEqual((yard.state("tractor_3"), yard.policy.plan("tractor_3").charger),
                         (RETURNING, "charger_1"))


class TestComingBackToWork(unittest.TestCase):
    def charged(self, level):
        yard = Yard(top_up_below_pct=0)
        yard.soc["tractor_3"] = 15.0
        yard.look()
        yard.drive()
        yard.look()
        yard.look()
        self.assertEqual(yard.state("tractor_3"), CHARGING)
        yard.soc["tractor_3"] = level
        return yard

    def test_not_before_the_resume_level(self):
        self.assertIn("tractor_3", self.charged(49.0).look().withhold)
        self.assertNotIn("tractor_3", self.charged(50.0).look().withhold)

    def test_a_tractor_the_scheduler_takes_ends_its_charge(self):
        yard = self.charged(60.0)
        yard.look()
        yard.task["tractor_3"] = "task_004"
        decision = yard.look()
        self.assertEqual([(c.type, c.target_id) for c in decision.commands],
                         [(CommandType.RELEASE_CHARGE, "tractor_3")])
        self.assertEqual(yard.state("tractor_3"), READY)
        self.assertEqual(yard.occupied["charger_2"], None)
        self.assertEqual(yard.look().commands, [])

    def test_a_full_tractor_stays_where_it_is_while_nobody_needs_the_charger(self):
        yard = self.charged(100.0)
        for _ in range(5):
            decision = yard.look()
        self.assertEqual((decision.commands, decision.withhold), ([], set()))
        self.assertEqual(yard.state("tractor_3"), CHARGING)


class TestTopUp(unittest.TestCase):
    def test_an_idle_tractor_takes_a_free_charger_and_stays_available(self):
        yard = Yard()
        yard.soc["tractor_2"] = 55.0
        decision = yard.look()
        self.assertEqual(yard.state("tractor_2"), RETURNING)
        self.assertEqual(decision.withhold, set(), "the scheduler may still give it work")
        self.assertIn("tops up at charger_2", yard.policy.plan("tractor_2").reason)
        yard.task["tractor_2"] = "task_002"
        yard.look()
        self.assertEqual(yard.state("tractor_2"), READY)
        self.assertEqual(yard.sent, [])

    def test_it_never_waits_in_the_queue(self):
        yard = Yard()
        yard.occupied.update(charger_1="tractor_1", charger_2="tractor_3")
        yard.soc["tractor_2"] = 55.0
        yard.look()
        self.assertEqual(yard.state("tractor_2"), READY)
        self.assertEqual(yard.policy.document()["queue"], [])

    def test_it_gives_way_to_a_tractor_that_needs_the_charge(self):
        yard = Yard()
        yard.soc.update(tractor_1=40.0, tractor_2=45.0)
        yard.look()
        yard.drive()
        yard.look()
        yard.look()
        self.assertEqual((yard.state("tractor_1"), yard.state("tractor_2")), (CHARGING, CHARGING))
        yard.soc["tractor_3"] = 15.0
        decision = yard.look()
        self.assertEqual([c.target_id for c in decision.commands], ["tractor_2"])
        self.assertEqual(yard.state("tractor_2"), LEAVING)
        self.assertEqual(yard.state("tractor_3"), QUEUED)

    def test_a_top_up_that_turns_into_need_is_treated_as_need(self):
        yard = Yard()
        yard.soc["tractor_2"] = 30.0
        yard.look()
        yard.drive()
        yard.look()
        yard.look()
        self.assertEqual(yard.policy.plan("tractor_2").need, charging.TOP_UP)
        yard.soc["tractor_2"] = 24.0                        # V2L, or a wrong reading
        self.assertIn("tractor_2", yard.look().withhold)
        self.assertEqual(yard.policy.plan("tractor_2").need, charging.REQUIRED)

    def test_zero_switches_it_off(self):
        yard = Yard(top_up_below_pct=0)
        yard.soc["tractor_2"] = 30.0
        yard.look()
        self.assertEqual(yard.state("tractor_2"), READY)


class TestWhatAPersonCanDo(unittest.TestCase):
    def test_a_manual_tractor_is_left_alone_whatever_its_battery_says(self):
        yard = Yard()
        self.assertEqual(yard.policy.operator("tractor_3", "manual"),
                         {"accepted": True, "mode": "manual"})
        yard.soc["tractor_3"], yard.task["tractor_3"] = 5.0, "task_001"
        decision = yard.look()
        self.assertEqual((decision.interrupt, decision.withhold, decision.commands),
                         ({}, set(), []))
        yard.policy.reset()                                 # a new farm day
        self.assertEqual(yard.policy.plan("tractor_3").mode, "manual")
        yard.policy.operator("tractor_3", "auto")
        self.assertIn("tractor_3", yard.look().interrupt)

    def test_a_tractor_can_be_sent_to_a_charger_of_ones_choice(self):
        yard = Yard(top_up_below_pct=0)
        yard.task["tractor_1"] = "task_001"
        self.assertTrue(yard.policy.operator("tractor_1", "charge", "charger_2")["accepted"])
        decision = yard.look()
        self.assertIn("an operator sent it to charge at charger_2",
                      decision.interrupt["tractor_1"])
        self.assertEqual((yard.state("tractor_1"), yard.policy.plan("tractor_1").charger),
                         (RETURNING, "charger_2"))
        yard.drive()
        yard.look()
        yard.look()
        self.assertEqual(yard.state("tractor_1"), CHARGING)
        # Charged at a person's wish: nobody takes it away before it is full.
        yard.soc["tractor_1"] = 95.0
        yard.soc.update(tractor_2=12.0, tractor_3=13.0)
        for _ in range(3):
            decision = yard.look()
        self.assertIn("tractor_1", decision.withhold)
        self.assertEqual(yard.state("tractor_1"), CHARGING)
        self.assertEqual(yard.state("tractor_3"), QUEUED)
        yard.soc["tractor_1"] = 100.0                       # what the person wanted is done
        decision = yard.look()
        self.assertEqual([(c.type, c.target_id) for c in decision.commands],
                         [(CommandType.RELEASE_CHARGE, "tractor_1")])
        self.assertEqual(yard.state("tractor_1"), LEAVING)

    def test_a_charger_one_named_is_waited_for(self):
        yard = Yard(top_up_below_pct=0)
        yard.occupied["charger_2"] = "tractor_3"
        yard.policy.operator("tractor_3", "manual")
        yard.policy.operator("tractor_1", "charge", "charger_2")
        yard.look()
        self.assertEqual(yard.state("tractor_1"), QUEUED, "charger_1 is free, but was not asked for")

    def test_what_cannot_be_done_is_refused_with_the_reason(self):
        yard = Yard()
        self.assertIn("unknown tractor", yard.policy.operator("tractor_9", "manual")["reason"])
        self.assertIn("unknown charger",
                      yard.policy.operator("tractor_1", "charge", "charger_9")["reason"])
        self.assertIn("unknown action", yard.policy.operator("tractor_1", "dance")["reason"])
        yard.policy.operator("tractor_2", "manual")
        self.assertIn("manual", yard.policy.operator("tractor_2", "charge")["reason"])
        off = Yard(enabled=False)
        self.assertIn("not active", off.policy.operator("tractor_1", "charge")["reason"])

    def test_ending_a_charge_holds_the_policy_off_for_a_while(self):
        yard = Yard()
        yard.soc["tractor_2"] = 20.0
        yard.look()
        yard.drive()
        yard.look()
        yard.look()
        self.assertEqual(yard.state("tractor_2"), CHARGING)
        self.assertEqual(yard.policy.operator("tractor_2", "release"), {"accepted": True})
        decision = yard.look()
        self.assertEqual([(c.type, c.target_id) for c in decision.commands],
                         [(CommandType.RELEASE_CHARGE, "tractor_2")])
        for _ in range(28):
            decision = yard.look()
        self.assertEqual((yard.state("tractor_2"), decision.withhold), (READY, set()))
        self.assertEqual(len(yard.sent), 2)
        for _ in range(4):
            yard.look()
        # Half an hour later it is still at 20 %, and still stands on the pad.
        self.assertEqual(yard.state("tractor_2"), CHARGING)
        self.assertEqual(yard.kinds("tractor_2")[-1],
                         (CommandType.REQUEST_CHARGE, "tractor_2", "charger_2"))

    def test_below_the_return_level_a_release_is_refused(self):
        yard = Yard()
        yard.soc["tractor_2"] = 9.0
        yard.look()
        answer = yard.policy.operator("tractor_2", "release")
        self.assertFalse(answer["accepted"])
        self.assertIn("Set it to manual to decide yourself", answer["reason"])

    def test_a_charge_asked_for_by_another_way_is_not_undone(self):
        yard = Yard()
        yard.devices(Command.request_charge("tractor_1"))   # the fleet API, FIWARE or ROS 2
        decision = yard.look()
        self.assertEqual(yard.state("tractor_1"), CHARGING)
        self.assertEqual(yard.policy.plan("tractor_1").need, charging.OPERATOR)
        self.assertEqual(decision.events[0]["event"], "charging_outside")
        yard.soc.update(tractor_2=12.0, tractor_3=13.0)
        for _ in range(4):
            decision = yard.look()
        self.assertEqual(yard.state("tractor_1"), CHARGING)
        self.assertNotIn((CommandType.RELEASE_CHARGE, "tractor_1", None), yard.kinds())

    def test_a_release_by_another_way_is_not_undone_either(self):
        yard = Yard()
        yard.soc["tractor_2"] = 40.0
        yard.look()
        yard.drive()
        yard.look()
        yard.look()
        yard.devices(Command.release_charge("tractor_2"))
        decision = yard.look()
        self.assertEqual(decision.events[0]["event"], "released_outside")
        self.assertEqual(yard.state("tractor_2"), READY)
        for _ in range(20):
            yard.look()
        self.assertEqual(yard.state("tractor_2"), READY, "no top-up for half an hour")


class TestAnEmptyBattery(unittest.TestCase):
    def test_the_policy_says_so_and_does_not_charge_it_in_the_field(self):
        yard = Yard()
        yard.pos["tractor_1"], yard.task["tractor_1"] = FIELD, "task_001"
        yard.soc["tractor_1"] = 1.9
        yard.exhausted.add("tractor_1")
        decision = yard.look()
        self.assertEqual(decision.interrupt, {"tractor_1": "its battery is empty"})
        self.assertEqual(yard.state("tractor_1"), STRANDED)
        self.assertEqual(decision.commands, [])
        self.assertIn("tractor_1", decision.withhold)
        self.assertIn("request_charge", yard.policy.plan("tractor_1").reason)
        self.assertEqual(yard.policy.waits()["tractor_1"]["wait_reason"], "battery_empty")
        self.assertIn("cannot drive", yard.policy.operator("tractor_1", "charge")["reason"])
        # A person asks for a charge: the devices charge it where it stands.
        yard.devices(Command.request_charge("tractor_1"))
        yard.look()
        self.assertEqual(yard.state("tractor_1"), CHARGING)
        yard.exhausted.clear()
        yard.soc["tractor_1"] = 3.5
        self.assertIn("tractor_1", yard.look().withhold)


class TestTheClock(unittest.TestCase):
    def test_midnight_is_a_minute_like_any_other(self):
        yard = Yard(top_up_below_pct=0)
        yard.clock = 1438.0
        yard.devices = lambda command: None
        yard.soc["tractor_3"] = 15.0
        yard.look()
        yard.drive()
        for _ in range(8):                                  # 23:59 ... 00:06
            yard.look()
        self.assertEqual(len(yard.sent), 2, "asked again six minutes later, across midnight")

    def test_a_clock_that_jumps_costs_no_time(self):
        yard = Yard(top_up_below_pct=0)
        yard.devices = lambda command: None
        yard.soc["tractor_3"] = 15.0
        yard.look()
        yard.drive()
        yard.look()
        yard.look(minutes=-300.0)                           # the devices were restarted
        yard.look()
        self.assertEqual(len(yard.sent), 1)


class TestTheDocument(unittest.TestCase):
    def test_it_says_what_every_tractor_does_and_why(self):
        yard = Yard()
        yard.soc.update(tractor_1=14.0, tractor_2=18.0, tractor_3=12.0)
        yard.look()
        document = yard.policy.document()
        self.assertEqual(document["schema"], "harvest-charging/1.0")
        self.assertTrue(document["active"] and document["enabled"])
        self.assertEqual(set(document["tractors"]), set(HOMES))
        row = document["tractors"]["tractor_3"]
        self.assertEqual((row["state"], row["mode"], row["need"], row["charger"]),
                         (RETURNING, "auto", "required", "charger_2"))
        self.assertEqual(row["soc_pct"], 12.0)
        self.assertAlmostEqual(row["return_at_pct"], return_level(math.hypot(8.0, 10.0)),
                               places=2)
        self.assertIn("no new work before a charge", row["reason"])
        self.assertEqual(document["settings"]["reserve_pct"], 10.0)
        self.assertEqual(document["settings"]["problems"], [])
        for event in document["events"]:
            self.assertIn(event["event"], charging.EVENTS)
            self.assertEqual(set(event), {"clock_min", "tractor", "event", "reason", "charger"})

    def test_every_event_it_can_record_is_in_the_list(self):
        """EVENTS is what docs and the history may rely on."""
        import re
        from pathlib import Path
        source = Path(charging.__file__).read_text(encoding="utf-8")
        named = set(re.findall(r'event="([a-z_]+)"', source))
        named |= set(re.findall(r'self\._note\([a-z_.]+, "([a-z_]+)"', source))
        self.assertTrue(named)
        self.assertLessEqual(named | set(charging.STATES), set(charging.EVENTS))


if __name__ == "__main__":
    unittest.main()
