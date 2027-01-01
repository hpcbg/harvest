"""Run identity, the event outbox, odometers, and their way to the broker."""
import json
import os
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

from harvest_integrations.fiware.client import (BATCH_ENTITIES, ContextBrokerClient,
                                                ContextBrokerError)
from harvest_integrations.fiware.sync import ContextSync
from harvest_integrations.motion import MotionTracker
from harvest_integrations.runs import EventOutbox, RunRecorder, config_hash, run_config
from tests.support.fake_orion import FakeOrion

REPO = Path(__file__).resolve().parents[1]


class Clock:
    def __init__(self):
        self.now = round(time.time(), 3)                # old events are trimmed by age

    def __call__(self):
        return self.now


def task(task_id, state, tractor=None, **more):
    return {"id": task_id, "state": state, "tractor": tractor, "name": task_id, **more}


class RecorderCase(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "outbox.sqlite3"
        self.clock = Clock()
        self.outbox = EventOutbox(self.path)
        self.addCleanup(self.outbox.close)
        self.recorder = self.new_recorder(self.outbox)

    def new_recorder(self, outbox):
        return RunRecorder(outbox, lambda: {"profile": "pilot6_grid", "engine": "lightweight",
                                            "source_kind": "simulation", "session_id": "launch:1"},
                           now=self.clock)

    def begin(self, reason="launch", clock_min=480, tasks=(), **more):
        return self.recorder.begin(reason, **{"day": "2026-06-01", "day_serial": 1, "segment": 0,
                                              "clock_min": clock_min, "config": {"a": 1},
                                              "tasks": tasks, **more})

    def kinds(self, outbox=None):
        return [e["kind"] for e in (outbox or self.outbox).retained()]


class TestRunIdentity(RecorderCase):
    def test_the_same_day_again_is_another_run(self):
        first = self.begin()
        second = self.begin("restart_day")
        self.assertEqual((first["day"], first["day_serial"]), (second["day"], second["day_serial"]))
        self.assertNotEqual(first["run_id"], second["run_id"])
        self.assertEqual(self.recorder.last_closed()["run_id"], first["run_id"])
        self.assertEqual(self.recorder.last_closed()["closed_reason"], "new_run")

    def test_a_silent_simulator_holds_the_run_and_a_finished_one_ends_it(self):
        run = self.begin()
        self.recorder.hold(session_ended=False)
        self.recorder.hold(session_ended=False)
        self.assertEqual(self.recorder.identity()["state"], "held")
        self.recorder.observe(clock_min=481, tasks=[])
        self.assertEqual(self.recorder.identity(), {
            "run_id": run["run_id"], "state": "active", "farm_min": 481.0,
            "session_id": run["session_id"]})
        self.recorder.hold(session_ended=True)
        self.assertIsNone(self.recorder.identity())
        self.outbox.flush()
        self.assertEqual(self.kinds(), ["run.started", "run.held", "run.resumed", "run.closed"])

    def test_the_final_sample_is_the_last_one_of_the_day_itself(self):
        self.begin()
        self.recorder.observe(clock_min=490, tasks=[], final={"grid": {"draw_kw": 5.0}})
        taken = self.clock.now
        self.clock.now += 30
        self.recorder.end("session_stopped")
        self.outbox.flush()
        closing = self.outbox.retained()[-1]
        self.assertEqual(closing["data"]["final"], {"grid": {"draw_kw": 5.0}, "ts": taken,
                                                    "farm_min": 490.0})
        self.assertEqual((closing["ts"], closing["farm_min"]), (self.clock.now, 490.0))

    def test_the_farm_clock_runs_on_over_midnight(self):
        self.begin(clock_min=1430)
        for clock, expected in ((1439, 1439.0), (0, 1440.0), (5, 1445.0)):
            self.recorder.observe(clock_min=clock, tasks=[])
            self.assertEqual(self.recorder.identity()["farm_min"], expected)
        self.assertEqual(self.recorder.farm_minute(1439), 1439.0)       # a slightly older read

    def test_equal_settings_have_equal_fingerprints(self):
        self.assertEqual(config_hash({"a": 1, "b": 2}), config_hash({"b": 2, "a": 1}))
        self.assertNotEqual(config_hash({"a": 1}), config_hash({"a": 2}))

    def test_a_run_describes_the_farm_it_ran_on(self):
        from main import load_yaml_with_local
        config = run_config(load_yaml_with_local("config.yaml"), [])
        for key in ("tractors", "chargers", "grid_cap_kw", "pv_peak_kw", "battery_capacity_kwh",
                    "farm_minutes_per_s"):
            self.assertIn(key, config)


class TestTaskEvents(RecorderCase):
    def test_every_transition_once_and_nothing_for_standing_still(self):
        self.begin(tasks=[task("T1", "pending"), task("T2", "pending")])
        for _ in range(3):
            self.recorder.observe(clock_min=481, tasks=[task("T1", "assigned", "tractor_1"),
                                                        task("T2", "pending")])
        self.recorder.observe(clock_min=482, tasks=[task("T1", "active", "tractor_1")])
        self.recorder.observe(clock_min=483, tasks=[task("T1", "completed", "tractor_1")])
        self.recorder.observe(clock_min=484, tasks=[task("T1", "completed", "tractor_1")])
        self.outbox.flush()
        events = [e for e in self.outbox.retained() if e["kind"].startswith("task.")]
        self.assertEqual([(e["kind"], e["subject"], e["tractor_id"]) for e in events],
                         [("task.assigned", "T1", "tractor_1"), ("task.started", "T1", "tractor_1"),
                          ("task.completed", "T1", "tractor_1")])
        self.assertEqual([e["farm_min"] for e in events], [481.0, 482.0, 483.0])

    def test_a_deadline_the_scheduler_extends_was_never_missed(self):
        self.begin()
        late = [task("T1", "missed"), task("T2", "missed")]
        self.recorder.observe(clock_min=481, tasks=late, day_complete=True, settled=False)
        self.recorder.observe(clock_min=481, tasks=[task("T1", "assigned", "tractor_1"),
                                                    task("T2", "missed")])
        self.outbox.flush()
        self.assertEqual([(e["kind"], e["subject"]) for e in self.outbox.retained()],
                         [("run.started", None), ("task.assigned", "T1"), ("task.missed", "T2")])

    def test_a_hand_over_names_both_tractors(self):
        self.begin(tasks=[task("T1", "assigned", "tractor_1")])
        self.recorder.observe(clock_min=481, tasks=[task("T1", "assigned", "tractor_2")])
        self.outbox.flush()
        event = self.outbox.retained()[-1]
        self.assertEqual((event["kind"], event["tractor_id"], event["data"]["previous_tractor"]),
                         ("task.reassigned", "tractor_2", "tractor_1"))


class TestTheEndOfADay(RecorderCase):
    """A farm-day record is closed whatever its tractors do."""

    def day(self, *states, clock_min=480, step=10.0, until=None, **more):
        """Two tasks: T1 done at 09:00, T2 as given, from ``clock_min`` on."""
        self.clock_min = clock_min
        self.begin(clock_min=clock_min, tasks=[task("T1", "pending"), task("T2", "pending")], **more)

    def pass_time(self, minutes, *rows, step=10.0):
        for _ in range(int(minutes / step)):
            self.clock_min += step
            self.clock.now += step
            self.recorder.observe(clock_min=self.clock_min % 1440.0, tasks=rows,
                                  day_complete=all(r["state"] in ("completed", "missed")
                                                   for r in rows))
        self.outbox.flush()

    def closed(self):
        return [e for e in self.outbox.retained() if e["kind"] == "run.closed"]

    done = task("T1", "completed", "tractor_1", progress=200.0, deadline_min=600.0)

    def stuck(self, **more):
        return task("T2", "assigned", "tractor_3", progress=4.0, deadline_min=844.0,
                    earliest_min=540.0, **more)

    def test_a_tractor_that_never_moves_again_does_not_keep_the_day_open(self):
        self.day()
        first = self.recorder.identity()["run_id"]
        self.recorder._closing = lambda: {"motion": {"tractor_3": {
            "task_id": "T2", "blocked": True, "blocked_reason": "trailer_no_room_to_couple"}}}
        self.pass_time(950, self.done, self.stuck())            # 23:50
        self.assertEqual(self.closed(), [], "the day is not over yet")
        self.pass_time(10, self.done, self.stuck())             # 24:00
        event = self.closed()[0]
        self.assertEqual((event["run_id"], event["farm_min"]), (first, 1440.0))
        self.assertEqual({k: event["data"][k] for k in (
            "reason", "outcome", "work_completed_min", "unfinished_total", "unfinished")}, {
                "reason": "work_unfinished", "outcome": "partial", "work_completed_min": None,
                "unfinished_total": 1, "unfinished": [{
                    "task_id": "T2", "name": "T2", "state": "assigned", "tractor": "tractor_3",
                    "deadline_min": 844.0, "without_progress_min": 950.0,
                    "blocked_reason": "trailer_no_room_to_couple"}]})
        self.assertFalse([e for e in self.outbox.retained() if e["subject"] == "T2"
                          and e["kind"] in ("task.completed", "task.missed", "task.released")])

    def test_the_work_goes_on_in_a_run_of_its_own(self):
        self.day()
        first = self.recorder.identity()["run_id"]
        self.pass_time(960, self.done, self.stuck())
        run = self.recorder.current()
        self.assertEqual((run["continues"], run["reason"], run["day"], run["state"],
                          run["farm_start_min"]),
                         (first, "carried_over", "2026-06-02", "active", 0.0))
        self.assertEqual(run["config"]["tasks_total"], 1)
        mine = [(e["kind"], e["subject"]) for e in self.outbox.retained()
                if e["run_id"] == run["run_id"]]
        self.assertEqual(mine, [("run.started", None), ("task.assigned", "T2")],
                         "what was done before is not reported a second time")
        # It frees itself in the morning and finishes, a day late.
        self.pass_time(120, self.done, task("T2", "active", "tractor_3", progress=150.0,
                                            deadline_min=844.0, earliest_min=540.0))
        self.pass_time(10, self.done, task("T2", "completed", "tractor_3", progress=200.0,
                                           deadline_min=844.0, earliest_min=540.0))
        last = [e for e in self.outbox.retained() if e["kind"] == "task.completed"][-1]
        self.assertEqual((last["farm_min"], last["data"]["deadline_min"]), (130.0, -596.0))
        self.assertGreater(last["farm_min"], last["data"]["deadline_min"], "late, and shown as late")
        self.assertEqual(self.outbox.retained()[-1]["kind"], "run.work_completed")

    def test_every_further_day_gets_its_own_record(self):
        self.day()
        self.pass_time(960 + 2 * 1440, self.done, self.stuck())
        ends = self.closed()
        self.assertEqual([e["data"]["reason"] for e in ends], ["work_unfinished"] * 3)
        self.assertEqual(len({e["run_id"] for e in ends}), 3)
        self.assertEqual([e["data"]["unfinished"][0]["without_progress_min"] for e in ends],
                         [950.0, 2390.0, 3830.0], "the same standstill, not three new ones")

    def test_work_that_goes_on_may_finish_after_midnight(self):
        self.day()
        self.pass_time(900, self.done, self.stuck())
        for step in range(20):                                  # until 02:20, slowly, but it moves
            self.pass_time(10, self.done, task("T2", "active", "tractor_3", progress=100.0 + step))
        self.assertEqual(self.closed(), [])
        self.recorder.begin("midnight", day="2026-06-02", day_serial=2, segment=0, clock_min=140,
                            config={"a": 1}, tasks=[])
        self.outbox.flush()
        self.assertEqual(self.closed()[0]["data"]["reason"], "next_day")

    def test_but_not_for_ever(self):
        self.day()
        self.pass_time(900, self.done, self.stuck())
        for step in range(60):                                  # it moves a little, all night
            self.pass_time(10, self.done, task("T2", "active", "tractor_3", progress=100.0 + step))
        event = self.closed()[0]
        self.assertEqual((event["data"]["reason"], event["farm_min"]), ("work_unfinished", 1800.0))

    def test_a_long_list_of_unfinished_work_is_cut_and_counted(self):
        rows = [task(f"T{i}", "pending") for i in range(180)]
        self.begin(tasks=rows)
        self.recorder.observe(clock_min=490, tasks=rows)
        self.recorder.end("session_stopped")
        self.outbox.flush()
        data = self.closed()[0]["data"]
        self.assertEqual((data["unfinished_total"], len(data["unfinished"])), (180, 50))


class TestOutbox(RecorderCase):
    def test_reading_on_from_a_cursor(self):
        for index in range(5):
            self.outbox.append("task.started", run_id="r", subject=str(index))
        self.outbox.flush()
        page = self.outbox.after(None, limit=2)
        self.assertEqual(([e["subject"] for e in page["events"]], page["more"]), (["0", "1"], True))
        rest = self.outbox.after(page["events"][-1]["event_id"], limit=10)
        self.assertEqual(([e["subject"] for e in rest["events"]], rest["more"]),
                         (["2", "3", "4"], False))
        self.assertTrue(rest["cursor_found"])

    def test_the_queue_is_bounded_and_says_what_it_dropped(self):
        small = EventOutbox(self.path.with_name("small.sqlite3"), max_events=10)
        self.addCleanup(small.close)
        for index in range(25):
            small.append("task.started", run_id="r", subject=str(index))
        small.flush()
        page = small.after(None, limit=100)
        self.assertLessEqual(page["retained"], 11)
        self.assertGreaterEqual(page["trimmed"], 14)
        self.assertEqual(page["last_seq"], 25)

    def test_a_killed_process_loses_nothing_and_its_run_is_closed_later(self):
        script = (
            "import os, sys; from pathlib import Path\n"
            "from harvest_integrations.runs import EventOutbox, RunRecorder\n"
            "box = EventOutbox(Path(sys.argv[1])); rec = RunRecorder(box)\n"
            "run = rec.begin('launch', day='2026-06-01', day_serial=1, segment=0, clock_min=480,"
            " config={}, tasks=[{'id': 'T1', 'state': 'assigned', 'tractor': 'tractor_1'}])\n"
            "box.flush(); print(run['run_id'], flush=True); os._exit(9)\n")
        path = self.path.with_name("killed.sqlite3")
        done = subprocess.run([sys.executable, "-c", script, str(path)], cwd=REPO, timeout=60,
                              capture_output=True, text=True,
                              env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"})
        self.assertEqual(done.returncode, 9, done.stderr)
        again = EventOutbox(path)
        self.addCleanup(again.close)
        self.new_recorder(again)
        again.flush()
        events = again.retained()
        self.assertEqual([e["kind"] for e in events],
                         ["run.started", "task.assigned", "run.closed"])
        self.assertEqual({e["run_id"] for e in events}, {done.stdout.strip()})
        self.assertEqual(events[-1]["data"]["reason"], "interrupted")
        self.assertTrue(events[-1]["data"]["end_unknown"])
        self.assertNotEqual(events[0]["stream_id"], events[-1]["stream_id"])

    def test_without_a_disk_events_still_flow_and_say_they_are_not_durable(self):
        box = EventOutbox(Path("/proc/nowhere/outbox.sqlite3"))
        self.addCleanup(box.close)
        box.append("run.started", run_id="r")
        box.flush()
        page = box.after(None)
        self.assertEqual((len(page["events"]), page["durable"]), (1, False))
        self.assertTrue(page["error"])


class TestMotion(unittest.TestCase):
    def report(self, tracker, x, ts, seq, session="s", **row):
        tracker.update({"kind": "lightweight", "ts": ts, "seq": seq, "tractors": {
            "tractor_1": {"pose": [x, 0.0], "moving": True, "state_ts": ts, **row}}}, session)
        return tracker.document(session)["tractors"]["tractor_1"]

    def test_the_odometer_adds_up_what_was_driven(self):
        tracker, start = MotionTracker(), time.time() - 5
        for index in range(21):
            row = self.report(tracker, index * 0.6, start + index * 0.2, index)
        self.assertAlmostEqual(row["distance_m"], 12.0)
        self.assertAlmostEqual(row["moving_s"], 4.0, places=3)

    def test_a_reset_position_is_not_a_drive(self):
        tracker, now = MotionTracker(), time.time() - 1
        self.report(tracker, 0.0, now, 1)
        row = self.report(tracker, 500.0, now + 0.2, 2)
        self.assertEqual((row["distance_m"], row["jumps_ignored"]), (0.0, 1))

    def test_a_new_session_starts_at_zero(self):
        tracker, now = MotionTracker(), time.time() - 1
        self.report(tracker, 0.0, now, 1)
        self.report(tracker, 0.5, now + 0.2, 2)
        self.assertEqual(self.report(tracker, 0.5, now + 0.4, 1, "other")["distance_m"], 0.0)


class FakeHarvest:
    """What the sync asks HARVEST for, from a real recorder."""

    def __init__(self, recorder):
        self.recorder, self.reported = recorder, []

    def snapshot(self):
        grid = {"clock_min": 480, "grid_draw_kw": 4.0, "grid_cap_kw": 10.5, "pv_kw": 0.0,
                "tariff": "flat", "price_eur_per_kwh": 0.2}
        return {"schema": "harvest-fleet/1.0", "grid": grid, "tractors": [], "chargers": [],
                "loads": [], "run": self.recorder.identity()}

    def runs_live(self, after=None, limit=200):
        self.recorder.outbox.flush()
        return {"run": self.recorder.current(), "last_closed": self.recorder.last_closed(),
                "motion": {"tractors": {}}, "outbox": self.recorder.outbox.after(after, limit)}

    def integrations_status(self):
        return {"clients": {}}

    def tasks(self):
        return {"day": "2026-06-01", "counts": {}, "tasks": [], "assignments": {}}

    def telemetry(self):
        return None

    def report_status(self, status):
        self.reported.append(status)


class TestBatches(unittest.TestCase):
    """The real broker dies when one notification exceeds 61 817 bytes, and one
    batch is one notification."""

    def setUp(self):
        self.orion = FakeOrion()
        self.addCleanup(self.orion.stop)
        self.broker = ContextBrokerClient(self.orion.start())
        self.broker.create_subscription({
            "id": "urn:ngsi-ld:Subscription:s", "type": "Subscription", "entities": [{"type": "A"}],
            "notification": {"endpoint": {"uri": "http://127.0.0.1:1/x"}}})

    @staticmethod
    def entity(number, size):
        return {"id": f"urn:ngsi-ld:A:{number}", "type": "A",
                "v": {"type": "Property", "value": "x" * size}}

    def test_a_large_batch_is_written_in_parts(self):
        batch = [self.entity(i, 1000) for i in range(200)]
        self.assertEqual(self.broker.upsert_entities(batch), [])
        self.assertEqual((self.orion.crashed, len(self.orion.entities)), (0, 200))
        self.assertGreater(sum("upsert" in r for r in self.orion.requests), 4)

    def test_a_small_one_is_one_request(self):
        self.broker.upsert_entities([self.entity(i, 400) for i in range(BATCH_ENTITIES)])
        self.assertEqual(sum("upsert" in r for r in self.orion.requests), 1)

    def test_not_many_at_once_or_the_brokers_log_grows_with_their_square(self):
        self.broker.upsert_entities([self.entity(i, 10) for i in range(2 * BATCH_ENTITIES + 1)])
        self.assertEqual(sum("upsert" in r for r in self.orion.requests), 3)

    def test_an_entity_too_large_for_any_notification_is_refused_and_named(self):
        errors = self.broker.upsert_entities([self.entity(1, 10), self.entity(2, 60_000),
                                              self.entity(3, 10)])
        self.assertEqual([e["entityId"] for e in errors], ["urn:ngsi-ld:A:2"])
        self.assertEqual((self.orion.crashed, len(self.orion.entities)), (0, 2))

    def test_attributes_too_large_for_any_notification_are_not_patched_either(self):
        """A PATCH is notified with the whole entity as well (review, lower
        priority: only the batch write was measured)."""
        self.broker.upsert_entities([self.entity(1, 10)])
        with self.assertRaises(ContextBrokerError) as refused:
            self.broker.patch_attrs("urn:ngsi-ld:A:1",
                                    {"v": {"type": "Property", "value": "x" * 60_000}})
        self.assertEqual(refused.exception.status, 413)
        self.assertIn("not sent", str(refused.exception))
        self.assertEqual(self.orion.crashed, 0)
        self.assertFalse([r for r in self.orion.requests if r.startswith("PATCH")])
        # What fits is written as before.
        self.broker.patch_attrs("urn:ngsi-ld:A:1", {"v": {"type": "Property", "value": "y"}})
        self.assertEqual(self.orion.entities["urn:ngsi-ld:A:1"]["v"]["value"], "y")


class TestDelivery(RecorderCase):
    def setUp(self):
        super().setUp()
        self.orion = FakeOrion()
        self.orion.start()
        self.addCleanup(self.orion.stop)
        self.harvest = FakeHarvest(self.recorder)
        self.sync = self.new_sync()

    def new_sync(self):
        return ContextSync(self.harvest, ContextBrokerClient(self.orion.url), 2.0)

    def events(self):
        return sorted((e for e in self.orion.entities.values() if e["type"] == "FarmEvent"),
                      key=lambda e: e["seq"]["value"])

    def test_events_arrive_once_with_stable_ids_and_a_mark(self):
        self.begin(tasks=[task("T1", "assigned", "tractor_1")])
        self.sync.sync_once()
        self.recorder.observe(clock_min=481, tasks=[task("T1", "active", "tractor_1")])
        self.recorder.observe(clock_min=481, tasks=[task("T1", "completed", "tractor_1")])
        self.sync.sync_once()
        self.sync.sync_once()
        self.assertEqual([e["kind"]["value"] for e in self.events()],
                         ["run.started", "task.assigned", "task.started", "task.completed"])
        self.assertEqual(self.sync.events_delivered, 4)
        mark = self.orion.entities["urn:ngsi-ld:FarmEventStream:main"]
        self.assertEqual((mark["deliveredSeq"]["value"], mark["lastSeq"]["value"]), (4, 4))

    def test_a_restarted_sync_goes_on_and_an_emptied_broker_gets_everything(self):
        self.begin(tasks=[task("T1", "assigned", "tractor_1")])
        self.sync.sync_once()
        again = self.new_sync()
        again.sync_once()
        self.assertEqual(again.events_delivered, 0)
        self.orion.entities.clear()
        again._mark_checked = float("-inf")
        again.sync_once()
        self.assertEqual(len(self.events()), 2)

    def test_an_outage_delays_events_and_loses_none(self):
        self.begin()
        port = self.orion.port
        self.orion.stop()
        for index in range(3):
            self.recorder.observe(clock_min=481 + index,
                                  tasks=[task(f"T{index}", "assigned", "tractor_1")])
            with self.assertRaises(Exception):
                self.sync.sync_once()
        self.orion.start(port)
        self.sync.sync_once()
        self.assertEqual([e["seq"]["value"] for e in self.events()], [1, 2, 3, 4])

    def test_an_event_the_broker_refuses_is_given_up_visibly(self):
        self.begin()
        self.recorder.outbox.append("task.started", run_id=self.recorder.identity()["run_id"],
                                    subject="T1")
        original = self.orion._upsert

        def refuse(batch):
            bad = [e for e in batch if (e.get("subject") or {}).get("value") == "T1"]
            status, body = original([e for e in batch if e not in bad])
            return (207, {"errors": [{"entityId": e["id"], "error": {"title": "no"}}
                                     for e in bad]}) if bad else (status, body)
        self.orion._upsert = refuse
        self.recorder.outbox.append("task.started", run_id=self.recorder.identity()["run_id"],
                                    subject="T2")
        for _ in range(8):
            self.sync.sync_once()
        self.assertEqual([(e.get("subject") or {}).get("value") for e in self.events()],
                         [None, "T2"])
        self.assertEqual(self.sync.status()["events"]["refused"], 1)

    def test_the_end_of_a_run_is_written_once(self):
        run = self.begin()
        self.sync.sync_once()
        self.recorder.end("session_stopped")
        self.sync.sync_once()
        entity = self.orion.entities[f"urn:ngsi-ld:FarmRun:{run['run_id']}"]
        self.assertEqual((entity["state"]["value"], entity["closedReason"]["value"]),
                         ("closed", "session_stopped"))
        entity["state"]["value"] = "touched"
        self.sync.sync_once()
        self.assertEqual(entity["state"]["value"], "touched")

    def test_old_events_and_runs_leave_the_broker(self):
        self.clock.now = time.time() - 3 * 86400
        self.begin()
        self.recorder.end("session_stopped")
        self.sync.sync_once()
        self.clock.now = time.time()
        fresh = self.begin()
        self.sync.sync_once()
        self.assertEqual(self.sync.expire(), 3)         # two events and the run
        kinds = sorted(e["type"] for e in self.orion.entities.values())
        self.assertEqual(kinds.count("FarmEvent"), 1)
        self.assertIn(f"urn:ngsi-ld:FarmRun:{fresh['run_id']}", self.orion.entities)

    def test_nothing_the_mirror_writes_can_be_taken_for_a_command(self):
        self.begin(tasks=[task("T1", "assigned", "tractor_1")])
        self.sync.sync_once()
        text = json.dumps([e for e in self.orion.entities.values()])
        self.assertNotIn("FarmCommand", text)


if __name__ == "__main__":
    unittest.main()
