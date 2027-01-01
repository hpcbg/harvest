"""The plantation as data: parcels, vine rows, tracks, depot and equipment.

``build_layout(cfg)`` turns a HARVEST config into ONE description of the farm
that the 2D map, the browser 3D view, the OpenUSD stage, the MuJoCo model and
the route planner all read.  It is a pure function of the config, so a profile
that changes the energy model (a PV array, a battery, no grid) changes the
visible equipment in the same breath -- there is no second list to forget.

WHAT COMES FROM WHERE
* tractors, chargers and their positions, the grid limit, PV and storage: the
  HARVEST config, unchanged -- these are the things HARVEST simulates;
* parcels, row spacing, trellis dimensions, the yard, sheds and hedges:
  ``farm.layout`` in the config (a profile sets them), else conservative
  defaults.  They are DESIGN ASSUMPTIONS for a representative kiwi plantation,
  not a survey of a GARAIA site, and the layout says so in ``basis``.

Nothing here reads task goals: a parcel boundary is never inferred from where a
task happens to be.  Tasks are placed on the finished layout at run time.

Every object has a stable id (``parcel_a``, ``parcel_a/row_03``,
``parcel_a/row_03/vine_07``, ``charger_1``, ``depot/shed`` ...) that survives a
rebuild with the same config, and ``role`` says whether HARVEST simulates it
(``simulated``) or it is scenery (``decorative``).
"""
from __future__ import annotations

import hashlib
import json
import math
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from .conventions import FRAME, SCHEMA

Rect = Tuple[float, float, float, float]          # x0, y0, x1, y1

#: Trellis and orchard design assumptions (metres).  A T-bar ("cruceta")
#: trellis: a post every few metres with a crossarm carrying the wires the
#: canes are tied to.  Typical published kiwi spacings are 4.5-5 m between
#: rows and 3-6 m between vines; none of this is measured on a GARAIA parcel.
DESIGN_DEFAULTS: Dict[str, Any] = {
    "row_direction": "x",
    "row_spacing_m": 5.0,
    "vine_spacing_m": 5.0,
    "post_spacing_m": 5.0,
    "post_height_m": 1.85,
    "crossarm_width_m": 1.9,
    "canopy_width_m": 2.4,
    "canopy_thickness_m": 0.55,
    "wires_per_row": 3,
    "row_end_inset_m": 2.0,
    "perimeter_headland_m": 7.0,
    "track_width_m": 5.0,
    "bay_size_m": [3.2, 4.6],
    "min_row_length_m": 12.0,
}

#: Clearance kept free around every point a vehicle is sent to.
GOAL_CLEARANCE_M = 2.2

#: How wide a track ACROSS vine rows is when nothing else is said.  A row ends
#: 0.5 m outside a drawn track and its end post and anchor need 4.1 m of room
#: (routes.py), so 10 m leaves the route planner a strip of 2.8 m -- more than
#: one of its cells on any farm.  An 8 m track leaves 0.8 m, which the 1 m
#: cells of a farm above 6 ha find only where a cell centre happens to lie in
#: it (scripts/evaluate_cross_track.py, "widths").
CROSS_TRACK_WIDTH_M = 10.0


def _r(value: float, digits: int = 3) -> float:
    return round(float(value), digits)


def _rect(values: Sequence[float]) -> Rect:
    x0, y0, x1, y1 = (float(v) for v in values)
    return (min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1))


def _inside(rect: Rect, point: Sequence[float], margin: float = 0.0) -> bool:
    return (rect[0] - margin <= point[0] <= rect[2] + margin
            and rect[1] - margin <= point[1] <= rect[3] + margin)


def _overlap(a: Rect, b: Rect, margin: float = 0.0) -> bool:
    return not (a[2] + margin <= b[0] or b[2] + margin <= a[0]
                or a[3] + margin <= b[1] or b[3] + margin <= a[1])


def _clip(rect: Rect, bounds: Rect) -> Rect:
    return (max(rect[0], bounds[0]), max(rect[1], bounds[1]),
            min(rect[2], bounds[2]), min(rect[3], bounds[3]))


def _cross_track_rect(entry: Dict[str, Any], bounds: Rect, yard: Rect,
                      parcels: Sequence[Dict[str, Any]], gap: float) -> Optional[Rect]:
    """Where a track across the rows lies on THIS farm.  The rows run east-west,
    so it runs north-south, from headland to headland.

    ``at: yard_east``     on the seam east of the service yard, where the blocks
                          beside the yard meet the block east of it
    ``at: block_middle``  through the middle of a block: the one ``block``
                          names, else the largest

    None when it cannot be placed (an unknown place or block) or does not fit on
    the farm at its full width: such a track is not drawn.
    """
    width = float(entry.get("width_m") or CROSS_TRACK_WIDTH_M)
    at = str(entry.get("at") or "block_middle")
    if width <= 0.0:
        return None
    if at == "yard_east":
        centre = yard[2] + gap
    elif at == "block_middle":
        pool = [p for p in parcels if not entry.get("block") or p["id"] == str(entry["block"])]
        if not pool:
            return None
        block = max(pool, key=lambda p: (p["rect"][2] - p["rect"][0]) * (p["rect"][3] - p["rect"][1]))
        centre = (block["rect"][0] + block["rect"][2]) / 2.0
    else:
        return None
    rect = (centre - width / 2.0, bounds[1], centre + width / 2.0, bounds[3])
    return rect if rect[0] >= bounds[0] and rect[2] <= bounds[2] else None


def _xy(entry: Any, default: Tuple[float, float]) -> Tuple[float, float]:
    if isinstance(entry, dict):
        return (float(entry.get("x", default[0])), float(entry.get("y", default[1])))
    if isinstance(entry, (list, tuple)) and len(entry) >= 2:
        return (float(entry[0]), float(entry[1]))
    return default


def _letters(index: int) -> str:
    out = ""
    index += 1
    while index:
        index, rem = divmod(index - 1, 26)
        out = chr(ord("a") + rem) + out
    return out


# --------------------------------------------------------------------------- #
#  The layout
# --------------------------------------------------------------------------- #
def build_layout(cfg: Dict[str, Any]) -> Dict[str, Any]:
    """The farm layout for a (profile-merged) HARVEST config."""
    cfg = cfg or {}
    farm = cfg.get("farm") or {}
    spec = dict(farm.get("layout") or {})
    design = {**DESIGN_DEFAULTS, **{k: v for k, v in (spec.get("design") or {}).items()
                                    if k in DESIGN_DEFAULTS}}

    tractors = []
    for entry in (cfg.get("tractors") or {}).get("fleet") or []:
        if entry.get("enabled", True):
            tractors.append({"id": str(entry["id"]),
                             "home": list(_xy(entry.get("initial_location"), (50.0, 50.0)))})
    chargers = []
    for entry in (cfg.get("charging") or {}).get("stations") or []:
        chargers.append({"id": str(entry["id"]),
                         "pose": list(_xy(entry.get("location"), (40.0, 40.0))),
                         "max_power_kw": float(entry.get("max_power_kw", 0.0))})

    # ---- bounds: the configured map, else the same rule the wire contract uses
    points = [t["home"] for t in tractors] + [c["pose"] for c in chargers]
    area = farm.get("map") or {}
    width = float(area.get("width_m") or ((max(p[0] for p in points) + 20.0) if points else 100.0))
    height = float(area.get("height_m") or ((max(p[1] for p in points) + 20.0) if points else 100.0))
    bounds: Rect = (0.0, 0.0, width, height)

    # ---- the service yard: explicit, else around the chargers and the homes
    if spec.get("yard"):
        yard = _clip(_rect(spec["yard"]), bounds)
        yard_basis = "config"
    elif points:
        # Around the chargers, plus the tractors that start beside them.  A
        # tractor configured to start far out in the field does not drag the
        # yard across the farm; it gets a clearing of its own (below).
        core = [c["pose"] for c in chargers] or points
        centre = (sum(p[0] for p in core) / len(core), sum(p[1] for p in core) / len(core))
        core = core + [t["home"] for t in tractors
                       if math.hypot(t["home"][0] - centre[0], t["home"][1] - centre[1]) <= 35.0]
        pad = 7.5
        yard = _clip((min(p[0] for p in core) - pad, min(p[1] for p in core) - pad,
                      max(p[0] for p in core) + pad, max(p[1] for p in core) + pad), bounds)
        yard_basis = "derived from the configured charger and tractor positions"
    else:
        yard = (width / 2 - 12, height / 2 - 8, width / 2 + 12, height / 2 + 8)
        yard_basis = "default"

    track_w = float(design["track_width_m"])
    headland = float(design["perimeter_headland_m"])
    interior: Rect = (headland, headland, width - headland, height - headland)

    tracks: List[Dict[str, Any]] = []
    for index, entry in enumerate(spec.get("tracks") or []):
        rect = _clip(_rect(entry["rect"]), bounds)
        if rect[2] <= rect[0] or rect[3] <= rect[1]:
            continue                       # a rectangle that lies outside this farm
        tracks.append({"id": str(entry.get("id") or f"track_{index + 1}"),
                       "name": str(entry.get("name") or "Farm track"),
                       "rect": [_r(v) for v in rect],
                       "surface": str(entry.get("surface") or "gravel")})

    # ---- parcels: explicit, else what is left of the interior around the yard
    parcels: List[Dict[str, Any]] = []
    if spec.get("parcels"):
        for index, entry in enumerate(spec["parcels"]):
            parcels.append({
                "id": str(entry.get("id") or f"parcel_{_letters(index)}"),
                "name": str(entry.get("name") or f"Block {_letters(index).upper()}"),
                "rect": _clip(_rect(entry["rect"]), bounds),
                "agrivoltaic_rows": [int(v) for v in entry.get("agrivoltaic_rows") or []],
                "row_spacing_m": float(entry.get("row_spacing_m") or design["row_spacing_m"]),
            })
        parcel_basis = "config"
    else:
        gap = track_w
        candidates = [
            (interior[0], interior[1], yard[0] - gap, interior[3]),            # west
            (yard[2] + gap, interior[1], interior[2], interior[3]),            # east
            (max(interior[0], yard[0] - gap), yard[3] + gap,
             min(interior[2], yard[2] + gap), interior[3]),                    # north
            (max(interior[0], yard[0] - gap), interior[1],
             min(interior[2], yard[2] + gap), yard[1] - gap),                  # south
        ]
        # West/east take the full height; north/south only the strip between.
        for rect in candidates:
            if rect[2] - rect[0] >= 2 * design["row_spacing_m"] + 4 and \
                    rect[3] - rect[1] >= 2 * design["row_spacing_m"] and \
                    rect[2] - rect[0] >= design["min_row_length_m"]:
                index = len(parcels)
                parcels.append({"id": f"parcel_{_letters(index)}",
                                "name": f"Block {_letters(index).upper()}",
                                "rect": rect, "agrivoltaic_rows": [],
                                "row_spacing_m": float(design["row_spacing_m"])})
        parcel_basis = "derived: the field interior around the service yard"

    # ---- cross-tracks: tracks ACROSS the rows, placed from the farm itself ----
    # ``tracks`` above are rectangles in metres.  These say WHERE on the farm
    # they belong, so an overlay that asks for them fits whatever farm it is
    # merged over (farm/profiles/default_cross_tracks.yaml).
    for index, entry in enumerate(spec.get("cross_tracks") or []):
        rect = _cross_track_rect(entry, bounds, yard, parcels, track_w)
        if rect is not None:
            tracks.append({"id": str(entry.get("id") or f"track_cross_{index + 1}"),
                           "name": str(entry.get("name") or "Cross track"),
                           "rect": [_r(v) for v in rect],
                           "surface": str(entry.get("surface") or "gravel")})

    keep_out = [(yard, 1.0)] + [(_rect(t["rect"]), 0.5) for t in tracks]
    clearings: List[Dict[str, Any]] = []
    for tractor in tractors:
        if not _inside(yard, tractor["home"], 1.0):
            x, y = tractor["home"]
            keep_out.append(((x - 4.0, y - 2.0, x + 4.0, y + 2.0), 0.0))
            clearings.append({"id": f"clearing/{tractor['id']}",
                              "rect": [_r(x - 4.0), _r(y - 2.0), _r(x + 4.0), _r(y + 2.0)]})

    rows: List[Dict[str, Any]] = []
    inset = float(design["row_end_inset_m"])
    for parcel in parcels:
        x0, y0, x1, y1 = parcel["rect"]
        spacing = parcel["row_spacing_m"]
        count = int(math.floor((y1 - y0) / spacing + 1e-6))
        parcel_rows: List[str] = []
        for k in range(count):
            y = y0 + spacing / 2.0 + k * spacing
            segments = [(x0 + inset, x1 - inset)]
            for rect, margin in keep_out:
                if rect[1] - margin - 1.2 <= y <= rect[3] + margin + 1.2:
                    cut: List[Tuple[float, float]] = []
                    for a, b in segments:
                        if rect[2] + margin <= a or rect[0] - margin >= b:
                            cut.append((a, b))
                            continue
                        if a < rect[0] - margin:
                            cut.append((a, rect[0] - margin))
                        if b > rect[2] + margin:
                            cut.append((rect[2] + margin, b))
                    segments = cut
            segments = [s for s in segments if s[1] - s[0] >= design["min_row_length_m"]]
            for part, (a, b) in enumerate(segments):
                row_id = f"{parcel['id']}/row_{k + 1:02d}" + (f"{_letters(part)}" if len(segments) > 1 else "")
                rows.append({
                    "id": row_id, "parcel": parcel["id"], "index": k + 1,
                    "y": _r(y), "x0": _r(a), "x1": _r(b),
                    "agrivoltaic": (k + 1) in parcel["agrivoltaic_rows"],
                    # A modest, repeatable variation in vigour so the rows do
                    # not look stamped out.  Appearance only.
                    "variant": int(hashlib.sha256(row_id.encode()).digest()[0] % 3),
                })
                parcel_rows.append(row_id)
        parcel["rows"] = parcel_rows
        parcel["rect"] = [_r(v) for v in parcel["rect"]]
        parcel["area_ha"] = _r((x1 - x0) * (y1 - y0) / 10000.0, 3)

    depot = _build_depot(cfg, spec, design, bounds, yard, tractors, chargers, rows)
    equipment = _build_equipment(cfg, spec, design, bounds, yard, depot, rows, tractors,
                                 chargers, tracks)
    energy = _energy_summary(cfg)

    layout: Dict[str, Any] = {
        "schema": SCHEMA,
        "frame": dict(FRAME),
        "profile": {
            "id": str((farm.get("profile") or {}).get("id") or "default"),
            "label": str((farm.get("profile") or {}).get("label") or "Default farm"),
            "summary": str((farm.get("profile") or {}).get("summary") or ""),
            "study": bool((farm.get("profile") or {}).get("study", False)),
        },
        "site": {
            "name": str(farm.get("name") or "HARVEST demonstration farm"),
            "crop": str(spec.get("crop") or "kiwi"),
            "basis": str(spec.get("basis") or
                         "Representative reconstruction. Parcel shapes, row spacing and "
                         "trellis dimensions are design assumptions, not surveyed site data."),
            "parcel_basis": parcel_basis, "yard_basis": yard_basis,
        },
        "bounds": [_r(v) for v in bounds],
        "design": {k: design[k] for k in sorted(design)},
        "yard": {"id": "depot/yard", "rect": [_r(v) for v in yard], "surface": "gravel"},
        "tracks": tracks,
        "clearings": clearings,
        "parcels": parcels,
        "rows": rows,
        "depot": depot,
        "equipment": equipment,
        "chargers": chargers,
        "tractors": tractors,
        "energy": energy,
    }
    layout["camera_targets"] = _camera_targets(layout)
    layout["fingerprint"] = layout_fingerprint(layout)
    return layout


def _toward(origin: Sequence[float], target: Sequence[float]) -> Tuple[float, float]:
    """The axis-aligned unit direction from ``origin`` that best points at ``target``."""
    dx, dy = target[0] - origin[0], target[1] - origin[1]
    if abs(dx) >= abs(dy):
        return (1.0 if dx >= 0 else -1.0, 0.0)
    return (0.0, 1.0 if dy >= 0 else -1.0)


def _build_depot(cfg, spec, design, bounds: Rect, yard: Rect, tractors, chargers,
                 rows) -> Dict[str, Any]:
    """Charging bays, cabinets, the equipment shed and the grid cabinet.

    A charger's configured position is where the tractor PARKS (that is what
    the simulators dock on), so the cabinet stands at the head of the bay, on
    the side away from the open yard, and never on the pad.
    """
    depot_spec = spec.get("depot") or {}
    centre = ((yard[0] + yard[2]) / 2.0, (yard[1] + yard[3]) / 2.0)
    bay_w, bay_l = (float(v) for v in design["bay_size_m"])
    bays: List[Dict[str, Any]] = []
    if chargers:
        mean = (sum(c["pose"][0] for c in chargers) / len(chargers),
                sum(c["pose"][1] for c in chargers) / len(chargers))
        homes = [t["home"] for t in tractors] or [centre]
        open_side = (sum(h[0] for h in homes) / len(homes), sum(h[1] for h in homes) / len(homes))
        if math.hypot(open_side[0] - mean[0], open_side[1] - mean[1]) < 3.0:
            open_side = centre
        # Chargers in a line get their cabinets in a line, perpendicular to it.
        xs = max(c["pose"][0] for c in chargers) - min(c["pose"][0] for c in chargers)
        ys = max(c["pose"][1] for c in chargers) - min(c["pose"][1] for c in chargers)
        if depot_spec.get("bay_heading_deg") is not None:
            rad = math.radians(float(depot_spec["bay_heading_deg"]))
            head = (round(math.cos(rad)), round(math.sin(rad)))
        elif xs > ys + 0.5:
            head = (0.0, -1.0 if open_side[1] >= mean[1] else 1.0)
        elif ys > xs + 0.5:
            head = (-1.0 if open_side[0] >= mean[0] else 1.0, 0.0)
        else:
            away = _toward(open_side, mean)
            head = away if away != (0.0, 0.0) else (1.0, 0.0)
        # ``head`` points from the pad to its cabinet; a tractor noses in that way.
        heading = math.degrees(math.atan2(head[1], head[0]))
        for charger in chargers:
            pad = charger["pose"]
            cabinet = (pad[0] + head[0] * (bay_l / 2.0 + 0.55), pad[1] + head[1] * (bay_l / 2.0 + 0.55))
            bays.append({
                "id": charger["id"], "pad": [_r(pad[0]), _r(pad[1])],
                "heading_deg": _r(heading, 1),
                "size": [bay_w, bay_l],
                "cabinet": [_r(cabinet[0]), _r(cabinet[1])],
                "connector_side": "front",
                "max_power_kw": charger["max_power_kw"],
            })
    else:
        head, heading = (0.0, 1.0), 90.0

    # The shed stands behind the cabinets when there is room, else along the
    # yard edge furthest from the tractors.  Purely a building: decorative.
    shed = None
    if depot_spec.get("shed"):
        rect = _rect(depot_spec["shed"])
        shed = {"rect": [_r(v) for v in rect], "basis": "config"}
    elif bays:
        mean = (sum(b["cabinet"][0] for b in bays) / len(bays),
                sum(b["cabinet"][1] for b in bays) / len(bays))
        length, depth = 12.0, 7.0
        for offset in (5.4, 7.0):
            cx, cy = mean[0] + head[0] * offset, mean[1] + head[1] * offset
            rect = ((cx - length / 2, cy - depth / 2, cx + length / 2, cy + depth / 2)
                    if head[0] == 0 else
                    (cx - depth / 2, cy - length / 2, cx + depth / 2, cy + length / 2))
            if _inside(bounds, rect[:2], -1.0) and _inside(bounds, rect[2:], -1.0):
                shed = {"rect": [_r(v) for v in rect], "basis": "derived"}
                break
    if shed is not None:
        shed.update({"id": "depot/shed", "height_m": 4.2, "role": "decorative",
                     "door_side": [-head[0], -head[1]]})

    grid_kw = float((cfg.get("grid") or {}).get("max_power_kw", 0.0))
    grid_cabinet = None
    if grid_kw > 0.0:
        if depot_spec.get("grid_cabinet"):
            pos = _xy(depot_spec["grid_cabinet"], (yard[0] + 2, yard[1] + 2))
        elif bays:
            # Beside the last cabinet, along the cabinet line.
            last = bays[-1]["cabinet"]
            side = (-head[1], head[0])
            sign = 1.0
            if len(bays) > 1:
                first = bays[0]["cabinet"]
                sign = 1.0 if ((last[0] - first[0]) * side[0] + (last[1] - first[1]) * side[1]) >= 0 else -1.0
            pos = (last[0] + side[0] * sign * 2.6, last[1] + side[1] * sign * 2.6)
        else:
            pos = (yard[0] + 2.0, yard[1] + 2.0)
        grid_cabinet = {"id": "depot/grid_cabinet", "pos": [_r(pos[0]), _r(pos[1])],
                        "heading_deg": _r(heading + 180.0, 1), "rated_kw": grid_kw,
                        "role": "simulated", "sim_ref": "grid.max_power_kw",
                        "label": f"Grid connection {grid_kw:g} kW"}
    return {"bays": bays, "shed": shed, "grid_cabinet": grid_cabinet,
            "cabinet_direction": [head[0], head[1]]}


def _free_spot(candidates: Iterable[Tuple[float, float]], size: Tuple[float, float],
               taken: List[Rect], bounds: Rect, goals: List[Sequence[float]],
               rows: List[Dict[str, Any]]) -> Optional[Tuple[float, float]]:
    """The first candidate centre whose footprint is clear of everything."""
    for cx, cy in candidates:
        rect = (cx - size[0] / 2, cy - size[1] / 2, cx + size[0] / 2, cy + size[1] / 2)
        if not (_inside(bounds, rect[:2], -0.5) and _inside(bounds, rect[2:], -0.5)):
            continue
        if any(_overlap(rect, other, 0.6) for other in taken):
            continue
        if any(_inside(rect, goal, GOAL_CLEARANCE_M + 1.0) for goal in goals):
            continue
        if any(_overlap(rect, (row["x0"], row["y"] - 1.6, row["x1"], row["y"] + 1.6))
               for row in rows):
            continue
        taken.append(rect)
        return (cx, cy)
    return None


def _build_equipment(cfg, spec, design, bounds: Rect, yard: Rect, depot, rows,
                     tractors, chargers, tracks) -> List[Dict[str, Any]]:
    """Energy and farm equipment: what HARVEST simulates, and scenery."""
    out: List[Dict[str, Any]] = []
    eq_spec = spec.get("equipment") or {}
    goals = [t["home"] for t in tractors] + [c["pose"] for c in chargers]
    taken: List[Rect] = [tuple(t["rect"]) for t in tracks]
    for bay in depot["bays"]:
        pad, size = bay["pad"], max(bay["size"])
        taken.append((pad[0] - size / 2, pad[1] - size / 2, pad[0] + size / 2, pad[1] + size / 2))
        taken.append((bay["cabinet"][0] - 0.6, bay["cabinet"][1] - 0.6,
                      bay["cabinet"][0] + 0.6, bay["cabinet"][1] + 0.6))
    if depot.get("shed"):
        taken.append(tuple(depot["shed"]["rect"]))
    if depot.get("grid_cabinet"):
        pos = depot["grid_cabinet"]["pos"]
        taken.append((pos[0] - 0.7, pos[1] - 0.5, pos[0] + 0.7, pos[1] + 0.5))

    def corners(inset: float) -> List[Tuple[float, float]]:
        return [(yard[0] + inset, yard[3] - inset), (yard[2] - inset, yard[3] - inset),
                (yard[0] + inset, yard[1] + inset), (yard[2] - inset, yard[1] + inset),
                ((yard[0] + yard[2]) / 2, yard[3] - inset), ((yard[0] + yard[2]) / 2, yard[1] + inset),
                (yard[0] + inset, (yard[1] + yard[3]) / 2), (yard[2] - inset, (yard[1] + yard[3]) / 2)]

    def place(key: str, size: Tuple[float, float], inset: float) -> Optional[Tuple[float, float]]:
        explicit = (eq_spec.get(key) or {}).get("pos") if isinstance(eq_spec.get(key), dict) else None
        if explicit:
            pos = _xy(explicit, (0.0, 0.0))
            taken.append((pos[0] - size[0] / 2, pos[1] - size[1] / 2,
                          pos[0] + size[0] / 2, pos[1] + size[1] / 2))
            return pos
        return _free_spot(corners(inset), size, taken, bounds, goals, rows)

    # ---- PV: only what the energy model actually has ------------------------
    pv_kw = float((cfg.get("pv") or {}).get("farm_fixed_peak_kw", 0.0) or 0.0)
    agri = [row for row in rows if row.get("agrivoltaic")]
    agri_kw = float((eq_spec.get("agrivoltaics") or {}).get("peak_kw", 0.0) or 0.0) if agri else 0.0
    ground_kw = max(0.0, pv_kw - agri_kw)
    if ground_kw > 0.05:
        # 0.45 kWp per 1.13 x 2.0 m module is an assumption for drawing only.
        modules = max(2, int(math.ceil(ground_kw / 0.45)))
        per_table = 8
        tables = int(math.ceil(modules / per_table))
        columns = min(3, tables)
        size = (columns * 4.9, int(math.ceil(tables / columns)) * 5.0)
        pos = place("pv_array", size, max(size) / 2 + 1.5)
        if pos is None:                       # no room in the yard: on the shed roof
            out.append({"id": "energy/pv_array", "kind": "pv_roof", "asset": "pv_table",
                        "pos": None, "on": "depot/shed", "role": "simulated",
                        "sim_ref": "pv.farm_fixed_peak_kw", "peak_kw": _r(ground_kw),
                        "modules": modules, "label": f"PV array {ground_kw:g} kWp (on the shed roof)"})
        else:
            out.append({"id": "energy/pv_array", "kind": "pv_ground", "asset": "pv_table",
                        "pos": [_r(pos[0]), _r(pos[1])], "heading_deg": 0.0,
                        "tables": tables, "columns": columns, "modules": modules,
                        "size": [_r(size[0]), _r(size[1])],
                        "role": "simulated", "sim_ref": "pv.farm_fixed_peak_kw",
                        "peak_kw": _r(ground_kw), "label": f"PV array {ground_kw:g} kWp"})
    if agri and agri_kw > 0.05:
        out.append({"id": "energy/agrivoltaics", "kind": "agrivoltaic_canopy", "asset": "agri_panel",
                    "rows": [row["id"] for row in agri], "height_m": 4.2,
                    "role": "simulated", "sim_ref": "pv.farm_fixed_peak_kw", "peak_kw": _r(agri_kw),
                    "study": True,
                    "label": f"Agrivoltaic study: {agri_kw:g} kWp of elevated panels over "
                             f"{len(agri)} row(s)"})

    storage = cfg.get("storage") or {}
    if float(storage.get("capacity_kwh", 0.0) or 0.0) > 0.0:
        pos = place("storage", (3.2, 2.4), 3.0)
        out.append({"id": "energy/storage", "kind": "battery_storage", "asset": "battery_cabinet",
                    "pos": [_r(pos[0]), _r(pos[1])] if pos else None,
                    "heading_deg": 0.0, "role": "simulated", "sim_ref": "storage.capacity_kwh",
                    "capacity_kwh": float(storage["capacity_kwh"]),
                    "max_power_kw": float(storage.get("max_power_kw", 0.0) or 0.0),
                    "label": f"Battery storage {float(storage['capacity_kwh']):g} kWh"})

    # ---- irrigation: the pumps are HARVEST loads, so the pump house is real --
    pumps = [c for c in cfg.get("energy_consumers") or [] if "irrigation" in str(c.get("id", ""))]
    pos = place("pump_house", (3.4, 3.0), 3.2)
    if pos is not None:
        out.append({"id": "irrigation/pump_house", "kind": "pump_house", "asset": "pump_house",
                    "pos": [_r(pos[0]), _r(pos[1])], "heading_deg": 0.0,
                    "role": "simulated" if pumps else "decorative",
                    "sim_ref": ("energy_consumers: " + ", ".join(str(p["id"]) for p in pumps)) if pumps else None,
                    "label": ("Irrigation pump " + " / ".join(f"{float(p.get('power_kw', 0)):g} kW" for p in pumps[:1])
                              if pumps else "Irrigation pump house")})
        tank = _free_spot([(pos[0] + dx, pos[1] + dy) for dx, dy in
                           ((3.6, 0), (-3.6, 0), (0, 3.6), (0, -3.6))],
                          (3.0, 3.0), taken, bounds, goals, rows)
        if tank is not None:
            out.append({"id": "irrigation/tank", "kind": "water_tank", "asset": "water_tank",
                        "pos": [_r(tank[0]), _r(tank[1])], "heading_deg": 0.0,
                        "role": "decorative", "label": "Water tank"})
    pos = place("weather_station", (1.6, 1.6), 2.2)
    if pos is not None:
        out.append({"id": "weather/station", "kind": "weather_station", "asset": "weather_station",
                    "pos": [_r(pos[0]), _r(pos[1])], "heading_deg": 0.0,
                    "role": "decorative", "label": "Weather station"})
    return out


def _energy_summary(cfg: Dict[str, Any]) -> Dict[str, Any]:
    grid_kw = float((cfg.get("grid") or {}).get("max_power_kw", 0.0) or 0.0)
    pv_kw = float((cfg.get("pv") or {}).get("farm_fixed_peak_kw", 0.0) or 0.0)
    storage = cfg.get("storage") or {}
    model = (cfg.get("tractors") or {}).get("model") or {}
    return {
        "grid_connection_kw": grid_kw,
        "grid_connected": grid_kw > 0.0,
        "pv_peak_kw": pv_kw,
        "storage_kwh": float(storage.get("capacity_kwh", 0.0) or 0.0),
        "storage_kw": float(storage.get("max_power_kw", 0.0) or 0.0),
        "charger_kw": [float(c.get("max_power_kw", 0.0))
                       for c in (cfg.get("charging") or {}).get("stations") or []],
        "tractor_battery_kwh": float(model.get("battery_capacity_kwh", 0.0) or 0.0),
        "tractor_battery_voltage_v": model.get("battery_voltage_v"),
        "tractor_battery_packs": model.get("battery_packs"),
    }


def _camera_targets(layout: Dict[str, Any]) -> List[Dict[str, Any]]:
    targets: List[Dict[str, Any]] = [
        {"id": "whole_farm", "kind": "farm", "label": "Whole farm"}]
    yard = layout["yard"]["rect"]
    targets.append({"id": "charging_depot", "kind": "depot", "label": "Charging depot",
                    "pos": [_r((yard[0] + yard[2]) / 2), _r((yard[1] + yard[3]) / 2)]})
    for parcel in layout["parcels"]:
        rows = [row for row in layout["rows"] if row["parcel"] == parcel["id"]]
        if not rows:
            continue
        row = rows[len(rows) // 2]
        # Stand in the lane beside the middle row, looking along it.
        lane_y = row["y"] + parcel["row_spacing_m"] / 2.0
        targets.append({"id": f"orchard_row:{parcel['id']}", "kind": "orchard_row",
                        "label": f"Orchard row · {parcel['name']}", "parcel": parcel["id"],
                        "row": row["id"],
                        "pos": [_r(row["x0"] + (row["x1"] - row["x0"]) * 0.3), _r(lane_y)],
                        "heading_deg": 0.0})
    for tractor in layout["tractors"]:
        targets.append({"id": f"follow_tractor:{tractor['id']}", "kind": "tractor",
                        "label": f"Follow {tractor['id']}", "entity": tractor["id"]})
    return targets


def layout_fingerprint(layout: Dict[str, Any]) -> str:
    """A digest of everything static.  Two exports with the same fingerprint
    place the same objects in the same places."""
    static = {k: v for k, v in layout.items() if k != "fingerprint"}
    canonical = json.dumps(static, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode()).hexdigest()[:16]


# --------------------------------------------------------------------------- #
#  Validation
# --------------------------------------------------------------------------- #
def validate_layout(layout: Dict[str, Any],
                    goals: Optional[Iterable[Sequence[float]]] = None) -> List[str]:
    """Problems that would put scenery where a vehicle has to be.

    ``goals`` are extra points a vehicle will be sent to (task locations).
    """
    problems: List[str] = []
    bounds = tuple(layout["bounds"])
    ids = set()
    for group in ("parcels", "rows", "tracks", "equipment", "chargers", "tractors"):
        for item in layout[group]:
            if item["id"] in ids:
                problems.append(f"duplicate id {item['id']}")
            ids.add(item["id"])
    points = [(f"tractor {t['id']} home", t["home"]) for t in layout["tractors"]]
    points += [(f"charger {c['id']} pad", c["pose"]) for c in layout["chargers"]]
    points += [(f"goal {i}", list(g)) for i, g in enumerate(goals or [])]
    half = layout["design"]["crossarm_width_m"] / 2.0
    solids: List[Tuple[str, Rect]] = []
    if layout["depot"].get("shed"):
        solids.append(("the shed", tuple(layout["depot"]["shed"]["rect"])))
    for bay in layout["depot"]["bays"]:
        c = bay["cabinet"]
        solids.append((f"cabinet of {bay['id']}", (c[0] - 0.45, c[1] - 0.45, c[0] + 0.45, c[1] + 0.45)))
    for item in layout["equipment"]:
        if item.get("pos") and item["kind"] != "agrivoltaic_canopy":
            size = item.get("size") or [3.0, 3.0]
            p = item["pos"]
            solids.append((item["id"], (p[0] - size[0] / 2, p[1] - size[1] / 2,
                                        p[0] + size[0] / 2, p[1] + size[1] / 2)))
    for label, point in points:
        if not _inside(bounds, point):
            problems.append(f"{label} is outside the field")
        for name, rect in solids:
            if _inside(rect, point, 1.0):
                problems.append(f"{label} is inside {name}")
    for label, point in points[:len(layout["tractors"]) + len(layout["chargers"])]:
        for row in layout["rows"]:
            if row["x0"] - 1.0 <= point[0] <= row["x1"] + 1.0 and abs(point[1] - row["y"]) < half:
                problems.append(f"{label} is inside vine row {row['id']}")
    for row in layout["rows"]:
        for name, rect in solids:
            if _overlap((row["x0"], row["y"] - half, row["x1"], row["y"] + half), rect):
                problems.append(f"row {row['id']} runs through {name}")
    return problems


__all__ = ["DESIGN_DEFAULTS", "GOAL_CLEARANCE_M", "build_layout", "layout_fingerprint",
           "validate_layout"]
