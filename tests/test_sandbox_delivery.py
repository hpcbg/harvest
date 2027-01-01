"""A command through the broker: lost on the way, answered into the void, or
received by a node that was restarted in between, and still carried out once.

Review finding 9 (docs/phase4-handoff.md, section 18).  The promise "the same id
is never carried out again" rested on a thousand ids in the memory of one
process, and nothing ever sent a command a second time.  No ROS, no DDS and no
broker here: the two ends are the real ones (``dds/sandbox.py``), what lies
between them is a line that loses what the test tells it to lose.
"""
import contextlib
import io
import json
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

from harvest_integrations import commands
from harvest_integrations.dds import __main__ as cli, manifest, sandbox
from tests.support.dds import mapped
from tests.support.fake_orion import FakeOrion

KEY = "sandbox-key-0123456789"


class Clock:
    def __init__(self, now=1_000_000.0):
        self.now = now

    def __call__(self):
        return self.now

    def sleep(self, seconds):
        self.now += seconds


class Line:
    """Broker and DDS between a sender and a desk: it holds the last answer, and
    it loses the deliveries and answers it is told to lose."""

    def __init__(self, desk):
        self.desk, self.ack = desk, None
        self.lose_commands = self.lose_answers = 0
        self.written = []

    def write(self, order):
        self.written.append(dict(order))
        if self.lose_commands:
            self.lose_commands -= 1
            return
        answer = self.desk and self.desk.receive(json.dumps(order))
        if self.lose_answers:
            self.lose_answers -= 1
        elif answer is not None:
            self.ack = answer

    def read(self):
        return self.ack


class DeskCase(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.file = Path(folder.name) / "sandbox.sqlite3"
        self.clock = Clock()
        self.desks = []
        self.addCleanup(lambda: [desk.ledger.close() for desk in self.desks
                                 if hasattr(desk, "ledger")])

    def desk(self, ledger=True, **more):
        """A node that has been up for a minute."""
        desk = sandbox.Desk(KEY, now=self.clock, **({"ledger": self.file} if ledger else {}),
                            **more)
        self.desks.append(desk)
        self.clock.now += 60
        return desk

    def order(self, action="lamp_on", **more):
        return sandbox.command(KEY, action, now=more.pop("now", self.clock.now), **more)

    def send(self, desk, order):
        return desk.receive(json.dumps(order))

    def deliver(self, line, order, **more):
        return sandbox.deliver(order, line.write, line.read, now=self.clock,
                               sleep=self.clock.sleep, **more)


class TestTheSameEnvelopeUntilAnswered(DeskCase):
    def test_a_first_delivery_that_is_lost_costs_a_repetition(self):
        line = Line(self.desk())
        line.lose_commands = 2
        order = self.order()
        got = self.deliver(line, order)
        self.assertEqual((got["outcome"], got["writes"], got["ack"]["lamp_switched"]),
                         ("executed", 3, 1))
        self.assertEqual(line.written, [order] * 3, "the same envelope, never signed anew")

    def test_an_answer_that_is_lost_is_given_again_and_the_lamp_is_left_alone(self):
        line = Line(self.desk())
        line.lose_answers = 1
        got = self.deliver(line, self.order())
        self.assertEqual((got["outcome"], got["writes"]), ("duplicate", 2))
        self.assertEqual((line.desk.lamp.switched, got["ack"]["lamp_switched"]), (1, 1))
        self.assertIn(got["outcome"], sandbox.DONE, "carried out, once: that is what it says")
        self.assertIsNotNone(got["ack"]["executed_at"])

    def test_no_answer_at_all_is_not_knowing_and_is_said_so(self):
        line = Line(self.desk())
        line.lose_answers = 10 ** 6
        order = self.order()
        got = self.deliver(line, order, wait_s=10.0)
        self.assertEqual((got["outcome"], got["ack"]), ("indeterminate", None))
        self.assertEqual(line.desk.lamp.switched, 1, "it was carried out, and nobody was told")
        self.assertGreaterEqual(got["writes"], 9)
        # Asked again later, also when the envelope is no longer good: answered.
        self.clock.now += 300
        line.lose_answers = 0
        got = self.deliver(line, order)
        self.assertEqual((got["outcome"], got["writes"], line.desk.lamp.switched),
                         ("duplicate", 1, 1))

    def test_nobody_there_is_not_knowing_either(self):
        line = Line(None)
        got = self.deliver(line, self.order(), wait_s=5.0)
        self.assertEqual((got["outcome"], got["ack"]), ("indeterminate", None))

    def test_it_is_not_sent_any_more_when_it_is_no_longer_good(self):
        line = Line(None)
        order = self.order()
        got = self.deliver(line, order, wait_s=600.0)
        self.assertLessEqual(got["waited_s"], sandbox.LIFETIME_S + 1.0)
        self.assertLessEqual(len(line.written), sandbox.LIFETIME_S + 1)

    def test_an_answer_to_an_earlier_try_is_not_taken_for_this_one(self):
        line = Line(self.desk())
        order = self.order(command_id="command-0001")
        self.assertEqual(self.deliver(line, order)["outcome"], "executed")
        line.lose_commands = 10 ** 6                    # the receiver is gone
        got = self.deliver(line, order, wait_s=3.0)
        self.assertEqual((got["outcome"], got["ack"]), ("indeterminate", None))

    def test_a_refusal_is_an_answer(self):
        line = Line(self.desk())
        forged = {**self.order(), "signature": "0" * 64}
        got = self.deliver(line, forged)
        self.assertEqual((got["outcome"], got["ack"]["reason"], got["writes"]),
                         ("refused", "not_authorized", 1))


class TestARestartedReceiver(DeskCase):
    def test_with_a_ledger_it_knows_what_it_did(self):
        """The same id signed anew after a restart was carried out again."""
        first = self.desk()
        order = self.order(command_id="command-0001")
        done = self.send(first, order)
        self.assertEqual((done["result"], done["durable"]), ("executed", True))
        first.ledger.close()
        self.clock.now += 2
        reborn = self.desk()
        again = self.send(reborn, order)
        self.assertEqual((again["result"], again["executed_at"]),
                         ("duplicate", done["executed_at"]))
        anew = self.send(reborn, self.order(command_id="command-0001"))
        self.assertEqual((anew["result"], anew["executed_at"]),
                         ("duplicate", done["executed_at"]))
        other = self.send(reborn, self.order("lamp_off", command_id="command-0001"))
        self.assertEqual((other["result"], other["reason"]), ("refused", "id_used_before"))
        self.assertEqual(reborn.lamp.switched, 0, "the new node has not touched its lamp")

    def test_with_a_ledger_a_command_it_missed_is_carried_out_once(self):
        """Issued while the node was away, sent again when it is back: a node
        that knows what it did can know what it did not."""
        self.desk().ledger.close()
        missed = self.order()
        self.clock.now += 5
        reborn = self.desk()
        line = Line(reborn)
        self.clock.now -= 60 - 1                        # it has only just started
        got = self.deliver(line, missed)
        self.assertEqual((got["outcome"], reborn.lamp.switched), ("executed", 1))
        self.assertEqual(self.deliver(line, missed)["outcome"], "duplicate")
        self.assertEqual(reborn.lamp.switched, 1)

    def test_without_one_it_says_that_it_cannot_know(self):
        first = self.desk(ledger=False)
        order = self.order()
        self.assertEqual(self.send(first, order)["durable"], False)
        self.clock.now += 1
        reborn = self.desk(ledger=False)
        self.clock.now -= 60 - 1
        again = self.send(reborn, order)
        self.assertEqual((again["result"], again["reason"]),
                         ("indeterminate", "issued_before_start"))
        self.assertEqual(reborn.lamp.switched, 0)
        self.assertGreater(again["vouches_from"], order["issued_at"])

    def test_nor_can_it_when_the_clock_of_the_sender_is_ahead(self):
        """Issued "after" the restart by the sender's clock, and carried out
        before it: the time of issue alone let it through a second time."""
        first = self.desk(ledger=False)
        order = self.order(now=self.clock.now + 4.0)
        self.assertEqual(self.send(first, order)["result"], "executed")
        self.clock.now += 2
        reborn = sandbox.Desk(KEY, now=self.clock)
        self.desks.append(reborn)
        self.clock.now += 1
        again = self.send(reborn, order)
        self.assertEqual((again["result"], reborn.lamp.switched), ("indeterminate", 0))

    def test_a_ledger_that_is_new_vouches_for_nothing_before_it(self):
        """The file was deleted between two runs: what was done is gone with it."""
        first = self.desk()
        order = self.order()
        self.assertEqual(self.send(first, order)["result"], "executed")
        first.ledger.close()
        for path in self.file.parent.iterdir():
            path.unlink()
        self.clock.now += 1
        reborn = sandbox.Desk(KEY, now=self.clock, ledger=self.file)
        self.desks.append(reborn)
        self.clock.now += 1
        again = self.send(reborn, order)
        self.assertEqual((again["result"], again["reason"], reborn.lamp.switched),
                         ("indeterminate", "issued_before_start", 0))

    def test_a_node_that_stopped_half_way_does_not_guess(self):
        class Dying(sandbox.Lamp):
            def switch(self, on):
                raise KeyboardInterrupt                 # the process is being killed

        first = self.desk(lamp=Dying())
        order = self.order()
        with self.assertRaises(KeyboardInterrupt):
            self.send(first, order)
        first.ledger.close()
        reborn = self.desk()
        self.clock.now -= 60 - 1
        for envelope in (order, self.order(command_id=order["command_id"])):
            again = self.send(reborn, envelope)
            self.assertEqual((again["result"], again["reason"]), ("indeterminate", "interrupted"))
        self.assertEqual(reborn.lamp.switched, 0)

    def test_a_lamp_that_fails_half_way_is_not_tried_again(self):
        class Broken(sandbox.Lamp):
            def switch(self, on):
                self.switched += 1
                raise OSError("the relay did not answer")

        desk = self.desk(lamp=Broken())
        order = self.order()
        for _ in range(3):
            answer = self.send(desk, order)
            self.assertEqual((answer["result"], answer["reason"]), ("indeterminate", "failed"))
        self.assertEqual(desk.lamp.switched, 1)

    def test_a_ledger_that_cannot_be_written_carries_nothing_out(self):
        desk = self.desk()
        desk.ledger._db.close()                         # the disk is gone
        answer = self.send(desk, self.order())
        self.assertEqual((answer["result"], answer["reason"], desk.lamp.switched),
                         ("indeterminate", "ledger_unavailable", 0))


class TestWhatIsRemembered(DeskCase):
    def test_an_id_is_not_forgotten_while_its_command_is_good(self):
        """A thousand ids were kept, the oldest went first, and its command, good
        for half a minute, was carried out a second time."""
        desk = self.desk(ledger=False, remember=2)
        first, second, third = (self.order() for _ in range(3))
        self.assertEqual([self.send(desk, o)["result"] for o in (first, second)],
                         ["executed", "executed"])
        full = self.send(desk, third)
        self.assertEqual((full["result"], full["reason"]), ("refused", "busy"))
        self.assertEqual(self.send(desk, first)["result"], "duplicate")
        self.assertEqual(desk.lamp.switched, 2)
        # A refusal is not a record: when there is room, the third is carried out.
        self.clock.now += sandbox.KEEP_S - 20
        self.assertEqual(self.send(desk, third)["reason"], "busy")
        self.clock.now += 21
        fourth = self.order()
        self.assertEqual(self.send(desk, fourth)["result"], "executed")
        self.assertEqual(self.send(desk, third)["reason"], "expired")

    def test_a_forgotten_id_is_not_carried_out_again_by_its_old_command(self):
        desk = self.desk(remember=2)
        old = self.order()
        self.assertEqual(self.send(desk, old)["result"], "executed")
        self.clock.now += sandbox.KEEP_S + 1
        for _ in range(2):
            self.assertEqual(self.send(desk, self.order())["result"], "executed")
        self.assertIsNone(desk.ledger.get(old["command_id"]), "forgotten by now")
        self.assertEqual(self.send(desk, old)["reason"], "expired")
        # Not even when the clock of the node is set back to when it was good.
        self.clock.now -= sandbox.KEEP_S
        again = self.send(desk, old)
        self.assertEqual((again["result"], again["reason"]),
                         ("indeterminate", "issued_before_start"))
        self.assertEqual(desk.lamp.switched, 3)

    def test_the_answer_says_what_the_record_is_worth(self):
        with_file, without = self.desk(), self.desk(ledger=False)
        self.assertEqual([self.send(d, self.order())["durable"] for d in (with_file, without)],
                         [True, False])
        self.assertEqual(with_file.ledger.status()["retention"]["keep_s"], sandbox.KEEP_S)


class Bridge:
    """Orion-LD's DDS module and the node behind it, for the command line: what
    is written into the command attribute reaches a desk, and the answer becomes
    the other attribute."""

    def __init__(self, orion, desk):
        self.orion, self.desk = orion, desk
        self.lose_commands = self.lose_answers = 0
        self.delivered = 0
        self._stop = threading.Event()
        self._seen = None
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self):
        target = f"{manifest.URN}{manifest.SANDBOX_COMMAND}:main"
        writes = 0
        while not self._stop.wait(0.005):
            with self.orion.lock:
                count = sum(r == f"PATCH /ngsi-ld/v1/entities/{target}/attrs"
                            for r in self.orion.requests)
                text = self.orion.entities[target]["command"].get("value")
            if count == writes:
                continue
            writes = count                              # every write is published again
            if self.lose_commands:
                self.lose_commands -= 1
                continue
            self.delivered += 1
            answer = self.desk.receive(text.get("data") if isinstance(text, dict) else text)
            if self.lose_answers:
                self.lose_answers -= 1
            elif answer is not None:
                self.orion.publish("/harvest/sandbox/ack", json.dumps(answer),
                                   at_ms=time.time() * 1000)

    def stop(self):
        self._stop.set()
        self._thread.join(2)


class TestCommandLine(unittest.TestCase):
    """``python -m harvest_integrations.dds command``: it sent one PATCH, and
    "no answer" was all it had to say."""

    def setUp(self):
        self.orion = FakeOrion(mapping=mapped(sandbox=True))
        self.addCleanup(self.orion.stop)
        self.url = self.orion.start()
        self.ahead = -60.0                              # the node started a minute ago
        self.desk = sandbox.Desk(KEY, now=lambda: time.time() + self.ahead)
        self.ahead = 0.0
        self.addCleanup(self.desk.ledger.close)
        self.bridge = Bridge(self.orion, self.desk)
        self.addCleanup(self.bridge.stop)

    def command(self, *arguments):
        out, err = io.StringIO(), io.StringIO()
        with mock.patch.dict("os.environ", {sandbox.KEY_ENV: KEY}), \
                contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = cli.main(["command", "--broker", self.url, "--every", "0.1", *arguments])
        return code, out.getvalue(), err.getvalue()

    def test_carried_out_and_answered(self):
        code, out, _ = self.command("--lamp", "on")
        self.assertEqual((code, json.loads(out)["result"], self.desk.lamp.on), (0, "executed", True))

    def test_a_lost_delivery_is_sent_again(self):
        self.bridge.lose_commands = 2
        code, out, err = self.command("--lamp", "on", "--wait", "5")
        self.assertEqual((code, json.loads(out)["result"]), (0, "executed"))
        self.assertEqual((self.desk.lamp.switched, self.bridge.delivered), (1, 1))
        self.assertIn("3 times", err)

    def test_a_lost_answer_is_asked_for_again(self):
        self.bridge.lose_answers = 1
        code, out, _ = self.command("--lamp", "on", "--wait", "5")
        self.assertEqual((code, json.loads(out)["result"]), (0, "duplicate"))
        self.assertEqual(self.desk.lamp.switched, 1)

    def test_no_answer_is_told_apart_from_a_refusal(self):
        self.bridge.lose_commands = 10 ** 6
        code, out, err = self.command("--lamp", "on", "--wait", "0.5")
        self.assertEqual((code, out), (2, ""))
        self.assertIn("not known", err)
        self.assertIn("--id", err)
        self.bridge.lose_commands = 0
        with mock.patch.dict("os.environ", {sandbox.KEY_ENV: "another-key-0123456789"}):
            out = io.StringIO()
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(io.StringIO()):
                code = cli.main(["command", "--broker", self.url, "--every", "0.1"])
        self.assertEqual((code, json.loads(out.getvalue())["reason"]), (1, "not_authorized"))
        self.assertEqual(self.desk.lamp.switched, 0)

    def test_the_same_id_again_is_the_same_command(self):
        code, out, _ = self.command("--lamp", "on", "--id", "command-0001")
        self.assertEqual((code, json.loads(out)["result"]), (0, "executed"))
        code, out, _ = self.command("--lamp", "on", "--id", "command-0001")
        self.assertEqual((code, json.loads(out)["result"]), (0, "duplicate"))
        self.assertEqual(self.desk.lamp.switched, 1)


class TestLedger(unittest.TestCase):
    """What the desk asks of the ledger beyond what HARVEST's own commands need."""

    def setUp(self):
        self.clock = Clock()

    def ledger(self, **more):
        ledger = commands.CommandLedger(None, now=self.clock, wait_s=0.0, **more)
        self.addCleanup(ledger.close)
        return ledger

    def test_a_young_name_is_kept_and_a_full_ledger_says_so(self):
        ledger = self.ledger(max_commands=2, keep_s=40.0)
        for name in ("a", "b"):
            ledger.perform(name, {}, dict)
            self.clock.now += 1
        with self.assertRaises(commands.LedgerFull):
            ledger.perform("c", {}, dict)
        self.assertIsNone(ledger.get("c"), "what was not taken is not on record")
        self.clock.now += 39
        self.assertEqual(ledger.perform("c", {}, dict).state, commands.DONE)
        self.assertEqual((ledger.get("a"), ledger.get("b").state), (None, commands.DONE))

    def test_it_knows_since_when_it_knows(self):
        ledger = self.ledger(max_commands=2, keep_s=10.0)
        created = self.clock.now
        self.assertEqual(ledger.known_since(), created)
        for name in ("a", "b", "c"):
            self.clock.now += 20
            ledger.perform(name, {}, dict)
        self.assertEqual(ledger.known_since(), created + 20, "when the name it dropped came")
        self.assertEqual(ledger.status()["known_since_unix"], created + 20)

    def test_without_a_keep_time_the_oldest_goes_as_before(self):
        ledger = self.ledger(max_commands=2)
        for name in ("a", "b", "c"):
            ledger.perform(name, {}, dict)
        self.assertEqual([ledger.get(n) is None for n in ("a", "b", "c")], [True, False, False])


if __name__ == "__main__":
    unittest.main()
