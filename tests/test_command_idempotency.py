"""One command, one effect -- however often it is delivered, and whatever fails.

The real API handler (server.py) and the real FIWARE daemon, with a stand-in
broker (tests/support/fake_orion.py) and the reference simulation as the fleet.
What "an effect" is, is counted where the fleet is touched: FleetRuntime.submit.
No device, no Docker, and nothing leaves this process.

Review finding 1 (docs/phase4-handoff.md, section 18): a command without a
nonce was carried out at every poll; an answer that was lost, an acknowledgement
the broker did not take before a restart, and an old command that came again
after another one, each carried the command out a second time.
"""
import json
import sqlite3
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path
from unittest import mock

import server
from harvest_integrations import commands
from harvest_integrations.fiware import sync as fiware_sync
from harvest_integrations.fiware.client import ContextBrokerClient, ContextBrokerError
from harvest_integrations.fiware.entities import COMMAND_ENTITY_ID
from harvest_integrations.fiware.sync import ContextSync, HarvestApiClient, start_listener
from tests.support.fake_orion import FakeOrion

SHED = [{"type": "shed_load", "target_id": "LD1"}]
RESTORE = [{"type": "restore_load", "target_id": "LD1"}]


def call(method, url, payload=None):
    request = urllib.request.Request(
        url, data=None if payload is None else json.dumps(payload).encode(), method=method,
        headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=10) as answer:
            return answer.status, json.loads(answer.read().decode())
    except urllib.error.HTTPError as exc:
        return exc.code, json.loads(exc.read().decode())


class Stack(unittest.TestCase):
    """HARVEST's API with a ledger on disk, and every touch of the fleet counted."""

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.ledger_file = Path(folder.name) / commands.LEDGER_FILE
        self.new_ledger()
        self.addCleanup(self.forget_ledger)
        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), server.Handler)
        self.base = f"http://127.0.0.1:{self.httpd.server_address[1]}"
        thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(thread.join, 5)
        self.addCleanup(self.httpd.server_close)
        self.addCleanup(self.httpd.shutdown)
        runtime = server._get_fleet_runtime()                     # noqa: SLF001
        self.effects, self.fleet_error, real = [], None, runtime.submit

        def submit(given):
            self.effects.append([f"{c.type.value} {c.target_id}" for c in given])
            if self.fleet_error:
                raise RuntimeError(self.fleet_error)
            return real(given)
        patch = mock.patch.object(runtime, "submit", side_effect=submit)
        patch.start()
        self.addCleanup(patch.stop)

    @classmethod
    def tearDownClass(cls):
        if server._FLEET_RUNTIME is not None:                     # noqa: SLF001
            server._FLEET_RUNTIME.close()                         # noqa: SLF001
            server._FLEET_RUNTIME = None                          # noqa: SLF001

    def new_ledger(self):
        """What a restart of HARVEST does: the file is opened again."""
        self.forget_ledger()
        server._COMMAND_LEDGER = commands.CommandLedger(self.ledger_file)   # noqa: SLF001
        return server._COMMAND_LEDGER                             # noqa: SLF001

    @staticmethod
    def forget_ledger():
        if server._COMMAND_LEDGER is not None:                    # noqa: SLF001
            server._COMMAND_LEDGER.close()                        # noqa: SLF001
        server._COMMAND_LEDGER = None                             # noqa: SLF001

    def post(self, payload):
        return call("POST", f"{self.base}/api/fleet/command", payload)

    def shed(self):
        _, snapshot = call("GET", f"{self.base}/api/fleet/snapshot")
        return next(load["shed"] for load in snapshot["loads"] if load["id"] == "LD1")


class TestTheApi(Stack):
    def test_a_named_command_is_carried_out_once(self):
        first = self.post({"command_id": "op-1", "commands": SHED})
        again = self.post({"command_id": "op-1", "commands": SHED})
        self.assertEqual((first[0], again[0], len(self.effects)), (200, 200, 1))
        self.assertEqual((first[1]["state"], first[1]["duplicate"], again[1]["duplicate"]),
                         ("done", False, True))
        self.assertEqual(first[1]["acks"], again[1]["acks"], "word for word the first answer")
        self.assertTrue(self.shed())

    def test_the_first_answer_stands_whatever_happened_since(self):
        """Shed, restored by another command, and the first one comes again:
        it must not shed a second time."""
        self.post({"command_id": "op-1", "commands": SHED})
        self.post({"command_id": "op-2", "commands": RESTORE})
        status, body = self.post({"command_id": "op-1", "commands": SHED})
        self.assertEqual((status, body["duplicate"], self.shed()), (200, True, False))
        self.assertEqual(len(self.effects), 2)

    def test_at_once_from_many_sides_it_is_still_once(self):
        answers, gate = [], threading.Barrier(8)

        def send():
            gate.wait(5)
            answers.append(self.post({"command_id": "op-many", "commands": SHED}))
        threads = [threading.Thread(target=send) for _ in range(8)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(20)
        self.assertEqual((len(self.effects), {status for status, _ in answers}), (1, {200}))
        self.assertEqual(sorted(body["duplicate"] for _, body in answers), [False] + [True] * 7)

    def test_a_name_used_for_another_command_is_refused(self):
        self.post({"command_id": "op-1", "commands": SHED})
        status, body = self.post({"command_id": "op-1", "commands": RESTORE})
        self.assertEqual((status, body["state"], body["accepted"]), (409, "conflict", False))
        self.assertEqual((len(self.effects), self.shed()), (1, True))

    def test_what_is_no_command_uses_up_no_name(self):
        for bad in ({"command_id": "op 1", "commands": SHED},           # not a name
                    {"command_id": 7, "commands": SHED},
                    {"command_id": "x" * 129, "commands": SHED},
                    {"command_id": "op-1", "commands": [{"type": "warp", "target_id": "T1"}]},
                    {"command_id": "op-1", "commands": "x"}):
            status, body = self.post(bad)
            self.assertEqual((status, "error" in body), (400, True), bad)
        self.assertEqual(self.effects, [])
        self.assertEqual(self.post({"command_id": "op-1", "commands": SHED})[0], 200)
        self.assertEqual(len(self.effects), 1)

    def test_an_error_half_way_is_not_tried_again_under_the_same_name(self):
        self.fleet_error = "the device did not answer the second write"
        status, body = self.post({"command_id": "op-1", "commands": SHED})
        self.assertEqual((status, body["state"], body["duplicate"]), (500, "failed", False))
        self.fleet_error = None
        status, body = self.post({"command_id": "op-1", "commands": SHED})
        self.assertEqual((status, body["state"], body["duplicate"], body["accepted"]),
                         (409, "failed", True, False))
        self.assertIn("did not answer", body["error"])
        self.assertEqual(len(self.effects), 1, "what it did is not known: the sender decides")
        self.assertEqual(self.post({"command_id": "op-2", "commands": SHED})[0], 200)

    def test_it_outlives_a_restart_of_harvest(self):
        first = self.post({"command_id": "op-1", "commands": SHED})[1]
        self.assertTrue(self.new_ledger().durable)
        status, again = self.post({"command_id": "op-1", "commands": SHED})
        self.assertEqual((status, again["duplicate"], again["acks"]), (200, True, first["acks"]))
        self.assertEqual(len(self.effects), 1)

    def test_a_harvest_that_stopped_in_the_middle_says_it_does_not_know(self):
        self.forget_ledger()
        with sqlite3.connect(self.ledger_file) as db:               # written before the fleet
            db.execute("INSERT INTO commands (command_id, digest, state, received_unix) "
                       "VALUES ('op-1', ?, 'executing', 1.0)",
                       (commands.digest_of(SHED + [{"value": None}]),))
            db.execute("UPDATE commands SET digest = ? WHERE command_id = 'op-1'",
                       (commands.digest_of([{**SHED[0], "value": None}]),))
        self.new_ledger()
        status, body = self.post({"command_id": "op-1", "commands": SHED})
        self.assertEqual((status, body["state"], body["duplicate"]), (409, "indeterminate", True))
        self.assertIn("not known", body["error"])
        self.assertEqual(self.effects, [])

    def test_what_became_of_a_command_can_be_asked(self):
        self.post({"command_id": "op-1", "commands": SHED})
        status, record = call("GET", f"{self.base}/api/fleet/command?command_id=op-1")
        self.assertEqual((status, record["state"], record["result"]["accepted"]),
                         (200, "done", True))
        self.assertLessEqual(record["received_unix"], record["completed_unix"])
        status, record = call("GET", f"{self.base}/api/fleet/command?command_id=never")
        self.assertEqual((status, record["state"]), (404, "unknown"))
        status, ledger = call("GET", f"{self.base}/api/fleet/command")
        self.assertEqual((status, ledger["durable"], ledger["remembered"], ledger["executed"]),
                         (200, True, 1, 1))
        self.assertEqual(len(self.effects), 1, "asking is not doing")

    def test_a_ledger_that_cannot_be_written_carries_nothing_out(self):
        ledger = server._get_command_ledger()                     # noqa: SLF001
        ledger._db.execute("DROP TABLE commands")                 # noqa: SLF001
        status, body = self.post({"command_id": "op-1", "commands": SHED})
        self.assertEqual((status, body["state"]), (503, "unavailable"))
        self.assertEqual(self.effects, [])

    def test_a_command_without_a_name_is_what_it_always_was(self):
        for _ in range(2):
            status, body = self.post({"commands": SHED})
            self.assertEqual((status, body["accepted"]), (200, True))
            self.assertNotIn("command_id", body)
        self.assertEqual(len(self.effects), 2)


class TestTheLedger(unittest.TestCase):
    def test_without_a_state_folder_it_lasts_as_long_as_the_process(self):
        ledger = commands.CommandLedger()
        self.assertFalse(ledger.durable)
        done = []
        for _ in range(3):
            ledger.perform("a", SHED, lambda: done.append(1) or {"accepted": True})
        self.assertEqual((len(done), ledger.status()["repeated"]), (1, 2))

    def test_a_folder_that_cannot_be_used_is_said_and_not_fatal(self):
        with tempfile.NamedTemporaryFile() as not_a_folder:
            ledger = commands.CommandLedger(Path(not_a_folder.name) / "x" / commands.LEDGER_FILE)
        self.assertFalse(ledger.durable)
        self.assertTrue(ledger.status()["error"])
        self.assertEqual(ledger.perform("a", SHED, lambda: {"accepted": True}).state, "done")

    def test_old_names_are_forgotten_and_one_on_its_way_never_is(self):
        clock = [1000.0]
        ledger = commands.CommandLedger(max_commands=3, max_age_s=100.0, now=lambda: clock[0])
        for name in "abcd":
            clock[0] += 1
            ledger.perform(name, SHED, lambda: {"accepted": True})
        self.assertEqual([ledger.get(name) is not None for name in "abcd"],
                         [False, True, True, True])
        clock[0] += 500
        seen = []
        ledger.perform("e", SHED, lambda: seen.append(ledger.get("e").state) or {"accepted": True})
        self.assertEqual((seen, ledger.status()["remembered"]), (["executing"], 1))

    def test_key_order_does_not_make_another_command(self):
        self.assertEqual(commands.digest_of([{"type": "a", "target_id": "b"}]),
                         commands.digest_of([{"target_id": "b", "type": "a"}]))


class FlakyBroker(ContextBrokerClient):
    """Refuses the daemon's acknowledgements while it is told to."""
    refuse = False

    def patch_attrs(self, entity_id, attrs):
        if self.refuse and "lastNonce" in attrs:
            raise ContextBrokerError("the broker is restarting", 503)
        super().patch_attrs(entity_id, attrs)


class TestThroughTheBroker(Stack):
    """PATCH FarmCommand.command -> daemon -> HARVEST, by notification and by polling."""

    def setUp(self):
        super().setUp()
        self.orion = FakeOrion()
        self.addCleanup(self.orion.stop)
        self.broker_url = self.orion.start()
        self.sender = ContextBrokerClient(self.broker_url)
        listener = start_listener("127.0.0.1", 0)
        self.addCleanup(listener.server_close)
        self.addCleanup(listener.shutdown)
        self.notify = f"http://127.0.0.1:{listener.server_address[1]}/notify"
        self.addCleanup(self.empty_inbox)
        self.daemon = self.new_daemon()

    @staticmethod
    def empty_inbox():
        inbox = fiware_sync._NotificationHandler.inbox            # noqa: SLF001
        while not inbox.empty():
            inbox.get_nowait()

    def new_daemon(self):
        """What a restart of the daemon does: nothing is remembered but the broker."""
        self.empty_inbox()
        daemon = ContextSync(HarvestApiClient(self.base, timeout_s=10),
                             FlakyBroker(self.broker_url))
        daemon.ensure_command_entity()
        daemon.register_subscription(self.notify)
        return daemon

    def send(self, nonce, commands_=SHED):
        value = {"commands": commands_} if nonce is None else {"nonce": nonce,
                                                               "commands": commands_}
        self.sender.patch_attrs(COMMAND_ENTITY_ID, {"command": {
            "type": "Property", "value": json.dumps(value)}})

    def cycle(self, times=1):
        """The command part of the daemon's loop."""
        for _ in range(times):
            self.daemon.drain_notifications()
            self.daemon.poll_inbound()

    def shown(self):
        entity = self.orion.entities[COMMAND_ENTITY_ID]
        text = entity["lastResult"]["value"]
        return entity["lastNonce"]["value"], json.loads(text) if text else None

    def acks_written(self):
        return sum(1 for request in self.orion.requests
                   if request.startswith("PATCH") and "FarmCommand" in request)

    # -- missing nonce ------------------------------------------------------------
    def test_a_command_without_a_nonce_is_refused_once_and_never_carried_out(self):
        for nameless in (None, "", "two words"):
            with self.subTest(nonce=nameless):
                self.send(nameless)
                before = self.acks_written()
                self.cycle(4)
                nonce, result = self.shown()
                self.assertEqual((nonce, result["accepted"], result["state"]),
                                 ("", False, "refused"))
                self.assertIn("nonce", result["error"])
                self.assertEqual(self.acks_written() - before, 1, "said once, not every cycle")
        self.assertEqual(self.effects, [])
        self.assertFalse(self.shed())

    # -- carried out, and the answer was lost -----------------------------------------
    def test_an_answer_that_was_lost_is_asked_for_again_and_nothing_is_repeated(self):
        real, lost = self.daemon.harvest.submit_commands, []

        def answers_lost(payload):
            answer = real(payload)
            if len(lost) < 2:               # as a notification, and when polled
                lost.append(payload["command_id"])
                raise TimeoutError("timed out")
            return answer
        self.daemon.harvest.submit_commands = answers_lost
        self.send("n1")
        self.cycle()
        self.assertEqual((len(self.effects), self.shown()[0]), (1, ""), "done, and nobody was told")
        self.assertEqual(self.daemon.status()["commands"]["waiting"], 1)
        self.cycle()
        nonce, result = self.shown()
        self.assertEqual((len(self.effects), nonce), (1, "n1"))
        self.assertEqual((result["accepted"], result["state"], result["command_id"]),
                         (True, "done", "fiware:n1"))
        self.assertEqual(lost, ["fiware:n1"] * 2)

    # -- the broker did not take the acknowledgement ---------------------------------
    def test_an_acknowledgement_is_written_again_by_itself(self):
        self.daemon.broker.refuse = True
        self.send("n1")
        self.cycle(3)
        self.assertEqual((len(self.effects), self.shown()[0]), (1, ""))
        self.assertEqual(self.daemon.status()["commands"]["unacknowledged"], "n1")
        self.daemon.broker.refuse = False
        self.cycle()
        self.assertEqual((len(self.effects), self.shown()[0]), (1, "n1"))
        self.assertIsNone(self.daemon.status()["commands"]["unacknowledged"])

    def test_an_acknowledgement_that_failed_before_a_restart(self):
        self.daemon.broker.refuse = True
        self.send("n1")
        self.cycle()
        self.assertEqual((len(self.effects), self.shown()[0]), (1, ""))
        self.daemon = self.new_daemon()                     # it remembers nothing
        self.cycle(2)
        nonce, result = self.shown()
        self.assertEqual((len(self.effects), nonce), (1, "n1"), "one effect")
        self.assertEqual((result["accepted"], result["duplicate"]), (True, True),
                         "and its first answer, recovered")

    def test_both_restarted_and_still_once(self):
        self.daemon.broker.refuse = True
        self.send("n1")
        self.cycle()
        self.new_ledger()
        self.daemon = self.new_daemon()
        self.cycle(2)
        self.assertEqual((len(self.effects), self.shown()[0]), (1, "n1"))

    # -- an old command comes again -----------------------------------------------------
    def test_a_then_b_then_a_again(self):
        self.send("a", SHED)
        self.cycle()
        self.send("b", RESTORE)
        self.cycle()
        self.assertEqual((self.effects, self.shown()[0]),
                         ([["shed_load LD1"], ["restore_load LD1"]], "b"))
        self.daemon = self.new_daemon()
        # The broker delivers the notification about "a" once more ...
        self.daemon.process_command({"nonce": "a", "commands": SHED})
        self.cycle()
        self.assertEqual((len(self.effects), self.shed(), self.shown()[0]), (2, False, "b"),
                         "an old notification changes neither the farm nor the answer shown")
        # ... and its sender writes it again.
        self.send("a", SHED)
        self.cycle(2)
        nonce, result = self.shown()
        self.assertEqual((len(self.effects), self.shed()), (2, False))
        self.assertEqual((nonce, result["duplicate"], result["accepted"]), ("a", True, True),
                         "it is told what became of it the first time")

    def test_a_nonce_used_for_another_command_does_nothing(self):
        self.send("n1", SHED)
        self.cycle()
        for restarted in (False, True):
            with self.subTest(restarted=restarted):
                if restarted:
                    self.daemon = self.new_daemon()
                self.send("n1", RESTORE)            # the answer shown is still the one to "n1"
                self.cycle(2)
                self.assertEqual((len(self.effects), self.shed(), self.shown()[0]),
                                 (1, True, "n1"))
        # Once another command has been answered, HARVEST is asked, and says why not.
        self.send("n2", SHED)
        self.cycle()
        self.daemon = self.new_daemon()
        self.send("n1", RESTORE)
        self.cycle(2)
        nonce, result = self.shown()
        self.assertEqual((len(self.effects), self.shed()), (2, True))
        self.assertEqual((nonce, result["state"], result["accepted"]), ("n1", "conflict", False))

    # -- what nobody knows is said, not repeated ---------------------------------------
    def test_an_outcome_nobody_knows_is_told_as_that(self):
        self.fleet_error = "the charger stopped answering"
        self.send("n1")
        self.cycle(3)
        nonce, result = self.shown()
        self.assertEqual((len(self.effects), nonce), (1, "n1"))
        self.assertEqual((result["accepted"], result["state"]), (False, "failed"))
        self.assertIn("stopped answering", result["error"])

    def test_what_is_no_command_is_answered_once(self):
        self.send("n1", [{"type": "warp", "target_id": "T1"}])
        before = self.acks_written()
        self.cycle(3)
        nonce, result = self.shown()
        self.assertEqual((self.effects, nonce, result["accepted"]), ([], "n1", False))
        self.assertIn("invalid command payload", result["error"])
        self.assertEqual(self.acks_written() - before, 1)

    # -- HARVEST does not answer ---------------------------------------------------------
    def unreachable(self):
        self.reachable = False
        real_post, real_get = (self.daemon.harvest.submit_commands,
                               self.daemon.harvest.command_record)

        def gate(real):
            def guarded(*args):
                if not self.reachable:
                    raise ConnectionRefusedError("HARVEST is restarting")
                return real(*args)
            return guarded
        self.daemon.harvest.submit_commands = gate(real_post)
        self.daemon.harvest.command_record = gate(real_get)

    def test_commands_wait_for_harvest_and_keep_their_order(self):
        self.unreachable()
        self.send("a", SHED)
        self.cycle()
        self.send("b", RESTORE)
        self.cycle(2)
        self.assertEqual((self.effects, self.daemon.status()["commands"]["waiting"]), ([], 2))
        self.reachable = True
        self.cycle()
        self.assertEqual(self.effects, [["shed_load LD1"], ["restore_load LD1"]])
        self.assertEqual((self.shown()[0], self.shed()), ("b", False))

    def test_a_wish_from_long_ago_is_not_carried_out_late(self):
        clock = [0.0]
        self.daemon._clock = lambda: clock[0]                     # noqa: SLF001
        self.unreachable()
        self.send("a", SHED)
        self.cycle()
        clock[0] += fiware_sync.COMMAND_WAIT_S + 1
        self.reachable = True
        self.cycle()
        nonce, result = self.shown()
        self.assertEqual((self.effects, nonce), ([], "a"))
        self.assertEqual((result["state"], result["accepted"]), ("expired", False))
        self.cycle(2)
        self.assertEqual(self.effects, [], "and it stays given up")

    def test_given_up_while_harvest_is_still_away_nobody_knows(self):
        clock = [0.0]
        self.daemon._clock = lambda: clock[0]                     # noqa: SLF001
        self.unreachable()
        self.send("a", SHED)
        self.cycle()
        clock[0] += fiware_sync.COMMAND_WAIT_S + 1
        self.cycle()
        nonce, result = self.shown()
        self.assertEqual((nonce, result["state"], result["accepted"]),
                         ("a", "indeterminate", False))
        self.assertIn("command_id=fiware:a", result["error"])
        self.reachable = True
        self.cycle(2)
        self.assertEqual(self.effects, [])

    def test_given_up_after_an_answer_was_lost_the_first_answer_is_found(self):
        """It WAS carried out; the daemon only never heard so."""
        clock = [0.0]
        self.daemon._clock = lambda: clock[0]                     # noqa: SLF001
        real = self.daemon.harvest.submit_commands

        def never_heard(payload):
            real(payload)
            raise TimeoutError("timed out")
        self.daemon.harvest.submit_commands = never_heard
        self.send("a", SHED)
        self.cycle()
        self.assertEqual(len(self.effects), 1)
        clock[0] += fiware_sync.COMMAND_WAIT_S + 1
        self.cycle()
        nonce, result = self.shown()
        self.assertEqual((len(self.effects), nonce), (1, "a"))
        self.assertEqual((result["state"], result["accepted"], result["duplicate"]),
                         ("done", True, True))


if __name__ == "__main__":
    unittest.main()
