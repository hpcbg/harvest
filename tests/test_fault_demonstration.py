"""One farm day with faults that are put in on purpose, and what is said about it.

The devices are the marked fixture ``tests/support/faulty_farm.py``; scheduler,
engine, FIWARE mirror, history and rules are the real ones, in virtual time.  The
same day can be watched in a browser (docs/analytics.md, "Showing a fault").
"""
import tempfile
import unittest
from collections import Counter

import yaml

from harvest_control.interface import ChargerLevel, Command, CommandType
from harvest_integrations.analytics import queries
from tests.support.faulty_farm import DEAD_CHARGERS, FaultyFarmState
from tests.support.virtual_farm import REPO, VirtualFarm


def fixture_config():
    from main import deep_merge_config                          # noqa: PLC0415
    read = lambda name: yaml.safe_load((REPO / name).read_text(encoding="utf-8"))   # noqa: E731
    return deep_merge_config(read("config.yaml"), read("tests/fixtures/faulty_farm.yaml"))


class TestOneDay(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        folder = tempfile.TemporaryDirectory()
        cls.addClassCleanup(folder.cleanup)
        farm = cls.farm = VirtualFarm(folder.name, profile="default", config=fixture_config(),
                                      devices=FaultyFarmState)
        cls.addClassCleanup(farm.close)
        cls.run_id = farm.start_day()["run_id"]
        farm.until_farm_min(490)
        farm.request_charge("tractor_3")                        # charger_1, which will fail
        farm.until_farm_min(600)
        farm.request_charge("tractor_2")                        # charger_2, up to the grid cap
        farm.until_farm_min(660)
        level = lambda value: farm.submit([Command(             # noqa: E731
            CommandType.SET_CHARGER_LEVEL, "charger_2", value)])
        level(ChargerLevel.OFF.value)                           # somebody wants it to wait
        farm.until_farm_min(690)
        level(ChargerLevel.FULL.value)
        farm.until_farm_min(720)
        farm.broker_answers(False)
        farm.run(40)
        farm.broker_answers(True)
        farm.until_farm_min(800)
        farm.devices_answer(False)
        farm.run(40)
        farm.devices_answer(True)
        farm.until_farm_min(900)
        cls.alerts = farm.alerts()
        cls.found = {(a["rule"], a["asset_id"]): a for a in cls.alerts}

    def test_every_episode_has_one_alert_and_nothing_else_is_alarmed(self):
        self.assertEqual(Counter(a["rule"] for a in self.alerts), {
            "charging.no_delivery": 1, "fiware.degraded": 1, "telemetry.stale": 1,
            "battery.constant": 1}, [(a["rule"], a["asset_id"], a["title"]) for a in self.alerts])
        self.assertEqual({a["occurrences"] for a in self.alerts}, {1})

    def test_the_dead_charger(self):
        name, start, end = DEAD_CHARGERS[0]
        alert = next(a for a in self.alerts if a["rule"] == "charging.no_delivery")
        self.assertEqual((alert["severity"], alert["state"]), ("critical", "resolved"))
        self.assertEqual((alert["asset_id"], alert["title"]),
                         (name, "Charger 1 delivers nothing to Tractor 3"))
        self.assertAlmostEqual(alert["first_farm"], start, delta=3)
        self.assertAlmostEqual(alert["resolved_farm"], end, delta=3)
        # Five farm minutes of patience, and at most two readings.
        self.assertLessEqual(alert["detected_farm"] - alert["first_farm"], 5 + 2 * 2)

    def test_a_limited_supply_neither_raises_nor_clears_it(self):
        """From minute 600 the second tractor takes all that the grid cap leaves.
        A charger without a share looks like a dead one, so nothing is concluded:
        the alert of the first stays, and the second gets none when it is
        switched off for half an hour."""
        self.assertGreater(self.at("grid.unmet_charging_kw", "grid", 620), 1.0)
        self.assertEqual(self.at("charger.power_kw", "charger_2", 675), 0.0)
        self.assertGreater(self.at("charger.power_kw", "charger_2", 620), 2.0)
        self.assertGreater(self.at("charger.power_kw", "charger_1", 700), 2.0)

    def at(self, metric, asset, minute):
        return self.farm.history.store.db.execute(
            "SELECT value FROM samples JOIN series USING (series_id) WHERE metric = ? AND "
            "asset_id = ? ORDER BY ABS(farm - ?) LIMIT 1", (metric, asset, minute)).fetchone()[0]

    def test_an_outage_is_about_the_data_and_not_about_the_equipment(self):
        broker = next(a for a in self.alerts if a["rule"] == "fiware.degraded")
        devices = next(a for a in self.alerts if a["rule"] == "telemetry.stale")
        self.assertEqual((broker["category"], broker["state"]), ("service", "resolved"))
        self.assertIn("The context broker did not answer", broker["title"])
        self.assertEqual((devices["category"], devices["state"]), ("quality", "resolved"))
        for alert in (broker, devices):
            self.assertLess(alert["last_ms"] - alert["first_ms"], 60_000)

    def test_the_figures_leave_the_outages_out(self):
        with queries.History(self.farm.history.store.path) as reader:
            summary = reader.summary(self.run_id)
            gaps = reader.series(self.run_id, metric="grid.draw_kw")["series"][0]["gaps"]
        self.assertLess(summary["coverage"]["pct"], 100 * (1 - 70 / 420))
        self.assertEqual(len(gaps), 2, gaps)
        delivered = {c["asset_id"]: c["delivered_kwh"]["value"] for c in summary["chargers"]}
        self.assertGreater(delivered["charger_1"], 0)
        self.assertGreater(delivered["charger_2"], 0)


if __name__ == "__main__":
    unittest.main()
