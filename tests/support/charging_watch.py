"""A probe that measures a farm day with the charging policy as it happens.

For the virtual farm of tests/support/virtual_farm.py.  Used by the tests of
whole farm days (tests/test_charging_days.py) and by the program that writes
the evidence of them (scripts/measure_charging.py): both read the same
measurements, taken once a farm minute from the devices and the engine -- where
a tractor stood when a charge was asked for it and when the devices took it on,
how low each battery fell, who stood on which pad.
"""
import math

from harvest_control.interface import CommandType
from harvest_integrations import charging
from tests.support.virtual_farm import HZ


class Watch:
    """Measures a farm day as it happens."""

    def __init__(self, farm):
        self.farm = farm
        self.pads = dict(farm.service.charging.chargers)
        self.homes = dict(farm.service.charging.homes)
        self.requests, self.releases, self.dockings, self.undockings = [], [], [], []
        self.crowded, self.docked_in_queue = [], []
        self.docked = {c: None for c in self.pads}
        self.lowest, self.exhausted = {}, set()
        self.states = {}                     # tractor -> [(farm minute, policy state)]
        self.queued_away = {}                # tractor -> farthest from its place while queued
        self.tasks = {}                      # task -> [(farm minute, state, tractor, progress)]
        send = farm.fleet.submit

        def submit(commands):
            for command in commands:
                row = self.row(command.target_id)
                if command.type == CommandType.REQUEST_CHARGE:
                    self.requests.append({
                        "min": farm.farm_min(), "tractor": command.target_id,
                        "charger": command.value, "soc": self.soc(command.target_id),
                        "metres": self.metres(command.target_id, self.pads.get(command.value)),
                        "moving": bool(row.get("moving"))})
                elif command.type == CommandType.RELEASE_CHARGE:
                    self.releases.append({"min": farm.farm_min(), "tractor": command.target_id,
                                          "soc": self.soc(command.target_id)})
            return send(commands)
        farm.fleet.submit = submit
        farm.probes.append(self)

    def row(self, tractor):
        return (self.farm.engine.entities() if self.farm.engine else {}).get(tractor) or {}

    def metres(self, tractor, place):
        pose = self.row(tractor).get("pose")
        if not pose or place is None:
            return None
        return math.hypot(pose[0] - place[0], pose[1] - place[1])

    def soc(self, tractor):
        return next(t.soc_pct for t in self.farm.devices.tractors if t.id == tractor)

    def __call__(self, farm):
        if farm._steps % HZ or farm.recorder.current() is None:
            return
        minute = farm.farm_min()
        policy = farm.service.charging.document()
        for charger in farm.devices.chargers:
            before, now = self.docked[charger.id], charger.docked
            if now != before:
                if now:
                    self.dockings.append({
                        "min": minute, "charger": charger.id, "tractor": now,
                        "metres": self.metres(now, self.pads[charger.id]), "soc": self.soc(now)})
                if before:
                    self.undockings.append({"min": minute, "charger": charger.id,
                                            "tractor": before})
                self.docked[charger.id] = now
        for charger, pad in self.pads.items():
            near = sorted(t for t in self.homes
                          if (self.metres(t, pad) or 1e9) <= charging.BLOCK_RADIUS_M)
            if len(near) > 1:
                self.crowded.append((minute, charger, near))
        on_charge = {c.docked for c in farm.devices.chargers if c.docked}
        for tractor in farm.devices.tractors:
            self.lowest[tractor.id] = min(self.lowest.get(tractor.id, 100.0), tractor.soc_pct)
            if tractor.exhausted:
                self.exhausted.add(tractor.id)
            state = (policy["tractors"].get(tractor.id) or {}).get("state")
            history = self.states.setdefault(tractor.id, [])
            if not history or history[-1][1] != state:
                history.append((minute, state))
            if state == charging.QUEUED:
                if tractor.id in on_charge:
                    self.docked_in_queue.append((minute, tractor.id))
                away = self.metres(tractor.id, farm.service.charging.waiting[tractor.id]) or 0.0
                self.queued_away[tractor.id] = max(self.queued_away.get(tractor.id, 0.0), away)
        for row in farm.service.document()["tasks"]:
            history = self.tasks.setdefault(row["id"], [])
            if not history or history[-1][1:3] != (row["state"], row["assigned_tractor"]):
                history.append((minute, row["state"], row["assigned_tractor"],
                                row["progress_pct"]))

    def events(self, name=None, tractor=None):
        return [e for e in self.farm.service.charging.document()["events"]
                if (name is None or e["event"] == name)
                and (tractor is None or e["tractor"] == tractor)]

    def was(self, tractor, state):
        return [minute for minute, s in self.states.get(tractor, []) if s == state]
