"""TEST FIXTURE: HARVEST's simulated devices with a fault built in.

    python -m tests.support.faulty_farm --config config.yaml       # instead of farm_sim

It is the normal device simulator (``harvest_integrations.simulators.farm_sim``),
except that one charger is dead for a while: a tractor stands there, is connected
and asks for charge, and nothing flows.  Everything else, from the Modbus register
to the alert in the browser, is the real path.

For demonstrations in a stack of its own (docs/analytics.md, "Showing a fault").
``tests/fixtures/faulty_farm.yaml`` names the farm "TEST FIXTURE", and that name
stands on every run it leaves behind.
"""
from __future__ import annotations

from typing import Tuple

from harvest_integrations.simulators import farm_sim
from harvest_integrations.simulators.farm_state import FarmState

#: (charger, from, to): farm minutes of every day during which it delivers nothing.
DEAD_CHARGERS: Tuple[Tuple[str, float, float], ...] = (("charger_1", 560.0, 640.0),)


class FaultyFarmState(FarmState):
    def tick(self, sim_dt_s: float) -> None:
        minute = self.clock_min + sim_dt_s / 60.0
        dead = [c for c in self.chargers for name, start, end in DEAD_CHARGERS
                if c.id == name and start <= minute < end]
        rated = [c.rated_kw for c in dead]
        for charger in dead:
            charger.rated_kw = 0.0
        super().tick(sim_dt_s)
        for charger, kw in zip(dead, rated):
            charger.rated_kw = kw


def main() -> None:
    print("[faulty_farm] TEST FIXTURE, not a normal farm: "
          + "; ".join(f"{name} delivers nothing from farm minute {start:g} to {end:g}"
                      for name, start, end in DEAD_CHARGERS), flush=True)
    farm_sim.FarmState = FaultyFarmState
    farm_sim.main()


if __name__ == "__main__":
    main()
