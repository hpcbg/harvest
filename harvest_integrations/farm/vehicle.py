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
#: ``mount`` says how the implement is carried, and that decides how it moves:
#: "rear" and "deck" implements are RIGID with the tractor (a three-point
#: mounted mower, a platform bolted to the deck); a "towed" implement hangs on
#: a pin and has its own axle, so it articulates -- see TRAILER below and
#: ``farm/trailer.py``.
IMPLEMENTS = {
    "mower": {"label": "Mulching mower", "size": [0.9, 1.5, 0.45], "mount": "rear"},
    "trailer": {"label": "Bin trailer", "size": [2.45, 1.6, 1.12], "mount": "towed"},
    "platform": {"label": "Pruning platform", "size": [1.2, 1.2, 0.3], "mount": "deck"},
}

#: The single-axle bin trailer, and the joint it hangs on.
#:
#: Every length is measured on the trailer MESH (``farm/assets.py``
#: ``implement_trailer``), which is itself an estimate -- no manufacturer
#: drawing of a ZETRABOT trailer exists in this repository.  Trailer frame:
#: origin at the DRAWBAR EYE projected on the ground, +x towards the tractor,
#: +y left, +z up.  The eye sits on the tractor's tow pin, which is the pivot.
TRAILER: Dict[str, Any] = {
    "name": "Single-axle bin trailer",
    "basis": ("Estimate: dimensions read from HARVEST's own procedural mesh; mass, inertia "
              "and the articulation limit are assumptions. Not a manufacturer specification."),
    # -- the joint -------------------------------------------------------------
    # The tow pin in the TRACTOR frame: on the centreline, 0.12 m behind the
    # rear face of the deck, between the lower links.  Behind the rear axle by
    # 0.69 m -- an offset hitch, which is why the trailer swings OUT at the
    # start of a turn.
    "tow_pin_local": [VEHICLE["hitch_rear_local"][0], 0.0, 0.44],
    "drawbar_eye_local": [0.0, 0.0, 0.44],      # trailer frame: the eye, on the pin
    "pin_radius_m": 0.03,
    # -- the body --------------------------------------------------------------
    "drawbar_length_m": 0.75,                   # eye to the front edge of the deck
    "hitch_to_axle_m": 1.70,                    # eye (pivot) to the axle line
    "axle_local": [-1.70, 0.0, 0.27],
    "wheel_radius_m": 0.27,
    "wheel_width_m": 0.16,
    "track_m": 1.44,                            # tyre centre to tyre centre
    "width_m": 1.60,                            # over the tyres
    "deck_width_m": 1.25,
    "body_front_m": -0.75, "body_rear_m": -2.45,   # deck extent along the trailer's x
    "height_m": 1.12,                           # top of the fruit bins, from the ground
    "mass_kg": 380.0,                           # ASSUMED: chassis + two part-filled bins
    "wheel_mass_kg": 12.0,
    # -- how far it may fold ---------------------------------------------------
    # Measured on the meshes: at about 57 degrees the front corner of the bin
    # deck reaches the plane of the tractor's rear face.  The limit is set just
    # inside that; the simulators refuse to go beyond it.
    "max_hitch_angle_deg": 55.0,
    # The tightest turn the towing tractor is planned to make.  On a steady
    # circle of this radius the hitch settles near 43 degrees (see
    # ``trailer.steady_hitch_angle_deg``), which leaves a margin to the limit.
    "min_turn_radius_m": 4.0,
    "tow_speed_mps": 2.2,                       # ASSUMED towing speed, below the work speed
}
TRAILER["tractor_hitch_offset_m"] = -TRAILER["tow_pin_local"][0]

__all__ = ["VEHICLE", "IMPLEMENTS", "TRAILER"]
