"""The ZETRABOT-inspired orchard vehicle: estimated dimensions, in one place.

Zetrack publishes no dimensional drawing for ZETRABOT.  The numbers below were
ESTIMATED from the manufacturer's published photographs (proportions relative
to the tyres and the seat) and are an approximation, not validated CAD: a low,
flat load deck on a black chassis, four equal agricultural tyres on turquoise
rims, a navy tubular frame around an open driving position, a sensor bar with
two GNSS domes on a tall hoop, four battery ports per side between the axles
and three-point hitches at both ends.

What IS published (zetrack.eco specification table) and is used as given:
4 traction motors, 25.6 kW nominal / 45.2 kW peak, 18 km/h, 44.8 kWh in eight
5.6 kWh modules (four swappable), 6.6 kW AC charging through a Cetac/Mennekes
inlet, a 10 kW / 540 rpm electric PTO.  The Pilot 6 reference battery (44 kWh,
96 V, four 11 kWh 24 V packs in series) is a profile setting, kept separate.
"""
from __future__ import annotations

from typing import Any, Dict

VEHICLE: Dict[str, Any] = {
    "name": "ZETRABOT-inspired orchard vehicle",
    "basis": "Approximation estimated from the manufacturer's photographs. Not validated CAD.",
    # -- envelope (m) ---------------------------------------------------------
    "length_m": 2.60,            # deck, bumper bar to bumper bar
    "width_m": 1.36,             # over the tyres
    "deck_height_m": 1.02,       # top of the flat load deck
    "frame_height_m": 2.28,      # top of the sensor bar on the hoop
    "ground_clearance_m": 0.34,
    # -- running gear ---------------------------------------------------------
    "wheelbase_m": 1.46,
    "track_m": 1.06,             # tyre centre to tyre centre
    "wheel_radius_m": 0.40,
    "wheel_width_m": 0.30,
    "steering": "four equal driven wheels; modelled as skid steering",
    # -- physics estimates ----------------------------------------------------
    "mass_kg": 1450.0,           # estimate: 8 x 40 kg modules + chassis + motors
    "wheel_mass_kg": 38.0,
    "max_speed_mps": 5.0,        # 18 km/h (published)
    "work_speed_mps": 2.8,       # 10 km/h, HARVEST's eco speed
    "max_accel_mps2": 1.2,
    "max_brake_mps2": 2.5,
    "max_yaw_rate_dps": 55.0,
    "min_turn_radius_m": 0.0,    # skid steer can pivot; the planner keeps lanes clear anyway
    # -- what a route has to clear --------------------------------------------
    # Half the footprint diagonal (1.47 m) and a little: a skid-steer vehicle
    # turns on the spot, so its corners sweep that circle.  Obstacles are
    # inflated by this much when routes are planned.
    "clearance_radius_m": 1.6,
    "footprint_radius_m": 1.5,   # the circle another vehicle keeps out of
    # -- published electrical figures ----------------------------------------
    "published": {
        "traction_motors": 4, "nominal_power_kw": 25.6, "max_power_kw": 45.2,
        "max_speed_kmh": 18, "battery_kwh": 44.8, "battery_modules": 8,
        "module_kwh": 5.6, "swappable_modules": 4, "ac_charge_kw": 6.6,
        "charge_inlet": "Cetac/Mennekes", "pto_kw": 10, "pto_rpm": 540,
    },
    # Local frame: +x forward (the hitch-and-light-bar end the seat faces),
    # +y left, +z up, origin on the ground under the centre of the wheelbase.
    "charge_inlet_local": [-1.22, 0.42, 0.78],      # rear left corner, under the deck edge
    "hitch_rear_local": [-1.42, 0.0, 0.52],
    "hitch_front_local": [1.42, 0.0, 0.52],
}

#: Implements a task may name (``tasks[].implement`` in a profile).  They are
#: drawn attached; no cutting, pruning or harvesting process is simulated.
IMPLEMENTS = {
    "mower": {"label": "Mulching mower", "size": [0.9, 1.5, 0.45], "mount": "rear"},
    "trailer": {"label": "Bin trailer", "size": [2.2, 1.3, 0.9], "mount": "rear"},
    "platform": {"label": "Pruning platform", "size": [1.2, 1.2, 0.3], "mount": "deck"},
}

__all__ = ["VEHICLE", "IMPLEMENTS"]
