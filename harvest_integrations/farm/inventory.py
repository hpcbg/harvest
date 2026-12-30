"""Everything placed on the farm, derived from the layout -- and nothing else.

Three views of the same layout, so no consumer re-derives positions:

``instances(layout)``         asset name -> placed copies (id rule, position,
                              heading, scale).  The browser instances a mesh
                              per asset, OpenUSD writes a PointInstancer per
                              asset, and both read these numbers.
``surfaces(layout)``          flat ground areas: tracks, the yard, mown lanes,
                              the soil strip under the vines, charging bays.
``collision_shapes(layout)``  the few simple shapes physics and the route
                              planner collide with.  A vine row is ONE thin box
                              (its line of trunks, posts and wires), not six
                              hundred leaves.

``inventory(layout)`` is the reviewable export: one record per object with a
stable id, its asset and whether HARVEST simulates it or it is scenery.
"""
from __future__ import annotations

import hashlib
import math
from typing import Any, Dict, Iterator, List, Tuple

INVENTORY_SCHEMA = "harvest-farm-inventory/1"

#: asset -> (category, role).  ``simulated`` only where HARVEST's model has it.
ASSETS: Dict[str, Tuple[str, str]] = {
    "vine": ("orchard", "decorative"),
    "trellis_post": ("orchard", "decorative"),
    "trellis_end": ("orchard", "decorative"),
    "trellis_wires": ("orchard", "decorative"),
    "irrigation_line": ("irrigation", "decorative"),
    "agri_bay": ("energy", "simulated"),
    "hedge": ("boundary", "decorative"),
    "tree": ("boundary", "decorative"),
    "charger_cabinet": ("depot", "simulated"),
    "shed": ("depot", "decorative"),
    "grid_cabinet": ("energy", "simulated"),
    "pv_table": ("energy", "simulated"),
    "battery_cabinet": ("energy", "simulated"),
    "pump_house": ("irrigation", "simulated"),
    "water_tank": ("irrigation", "decorative"),
    "weather_station": ("weather", "decorative"),
}

#: The shed mesh is modelled at this footprint and scaled to the layout's.
SHED_NOMINAL = (12.0, 7.0, 4.2)
HEDGE_UNIT_M = 4.0
ROW_END_STAY_M = 1.4


def _jitter(key: str, salt: str, span: float) -> float:
    """A repeatable value in [-span, span] for one object."""
    digest = hashlib.sha256(f"{key}|{salt}".encode()).digest()
    return (int.from_bytes(digest[:4], "big") / 0xFFFFFFFF * 2.0 - 1.0) * span


def _row_stations(row: Dict[str, Any], spacing: float, offset: float) -> List[float]:
    length = row["x1"] - row["x0"]
    count = max(0, int(math.floor((length - offset) / spacing + 1e-6)) + 1)
    return [row["x0"] + offset + k * spacing for k in range(count)
            if row["x0"] + offset + k * spacing <= row["x1"] + 1e-6]


def _item(item_id: str, pos, yaw: float = 0.0, scale=(1.0, 1.0, 1.0), **extra) -> Dict[str, Any]:
    out = {"id": item_id, "pos": [round(float(pos[0]), 3), round(float(pos[1]), 3),
                                  round(float(pos[2]) if len(pos) > 2 else 0.0, 3)],
           "yaw_deg": round(float(yaw), 2),
           "scale": [round(float(s), 3) for s in scale]}
    out.update(extra)
    return out


def instances(layout: Dict[str, Any]) -> Dict[str, List[Dict[str, Any]]]:
    """asset -> placed copies.  Deterministic for a layout."""
    design = layout["design"]
    out: Dict[str, List[Dict[str, Any]]] = {name: [] for name in ASSETS}
    post_h = float(design["post_height_m"])
    for row in layout["rows"]:
        rid, y = row["id"], row["y"]
        posts = _row_stations(row, float(design["post_spacing_m"]), 0.0)
        if posts and row["x1"] - posts[-1] > 1.5:
            posts.append(row["x1"])
        for k, x in enumerate(posts):
            end = k == 0 or k == len(posts) - 1
            out["trellis_end" if end else "trellis_post"].append(
                _item(f"{rid}/post_{k + 1:02d}", (x, y, 0.0), 0.0 if k == 0 else (180.0 if end else 0.0),
                      (1.0, 1.0, post_h / 1.85)))
        vines = _row_stations(row, float(design["vine_spacing_m"]),
                              float(design["post_spacing_m"]) / 2.0)
        vigour = (0.94, 1.0, 1.07)[row["variant"]]
        for k, x in enumerate(vines):
            vid = f"{rid}/vine_{k + 1:02d}"
            scale = vigour * (1.0 + _jitter(vid, "s", 0.09))
            out["vine"].append(_item(
                vid, (x + _jitter(vid, "x", 0.18), y + _jitter(vid, "y", 0.06), 0.0),
                _jitter(vid, "yaw", 9.0) + (180.0 if k % 2 else 0.0),
                (scale, scale, post_h / 1.85 * (1.0 + _jitter(vid, "h", 0.03))),
                variant=int(hashlib.sha256(vid.encode()).digest()[1] % 3)))
        length = row["x1"] - row["x0"]
        out["trellis_wires"].append(_item(f"{rid}/wires", (row["x0"], y, 0.0), 0.0,
                                          (length, 1.0, post_h / 1.85)))
        out["irrigation_line"].append(_item(f"{rid}/irrigation", (row["x0"], y, 0.0), 0.0,
                                            (length, 1.0, 1.0)))
        if row.get("agrivoltaic"):
            for k, x in enumerate(_row_stations(row, 5.0, 2.5)):
                out["agri_bay"].append(_item(f"{rid}/agri_{k + 1:02d}", (x, y, 0.0), 0.0))

    # ---- depot ---------------------------------------------------------------
    depot = layout["depot"]
    for bay in depot["bays"]:
        out["charger_cabinet"].append(_item(f"{bay['id']}/cabinet", bay["cabinet"],
                                            bay["heading_deg"] + 180.0, entity=bay["id"]))
    if depot.get("shed"):
        x0, y0, x1, y1 = depot["shed"]["rect"]
        long_x = (x1 - x0) >= (y1 - y0)
        door = depot["shed"].get("door_side") or [0.0, 1.0]
        # The mesh's doors face its local -y; turn that to the door side.
        yaw = math.degrees(math.atan2(door[1], door[0])) + 90.0
        length, depth = ((x1 - x0), (y1 - y0)) if long_x else ((y1 - y0), (x1 - x0))
        out["shed"].append(_item("depot/shed", ((x0 + x1) / 2, (y0 + y1) / 2, 0.0), yaw,
                                 (length / SHED_NOMINAL[0], depth / SHED_NOMINAL[1],
                                  depot["shed"].get("height_m", 4.2) / SHED_NOMINAL[2])))
    if depot.get("grid_cabinet"):
        g = depot["grid_cabinet"]
        out["grid_cabinet"].append(_item(g["id"], g["pos"], g["heading_deg"]))

    # ---- equipment -----------------------------------------------------------
    for item in layout["equipment"]:
        kind = item["kind"]
        if kind == "pv_ground" and item.get("pos"):
            columns = int(item.get("columns") or 1)
            lines = int(math.ceil(item["tables"] / columns))
            for k in range(int(item["tables"])):
                col, line = k % columns, k // columns
                x = item["pos"][0] + (col - (columns - 1) / 2.0) * 4.9
                y = item["pos"][1] + (line - (lines - 1) / 2.0) * 5.0
                out["pv_table"].append(_item(f"{item['id']}/table_{k + 1:02d}", (x, y, 0.0), 0.0))
        elif kind == "pv_roof" and depot.get("shed"):
            x0, y0, x1, y1 = depot["shed"]["rect"]
            out["pv_table"].append(_item(f"{item['id']}/roof", ((x0 + x1) / 2, (y0 + y1) / 2,
                                                              depot["shed"].get("height_m", 4.2) - 1.1),
                                         0.0, (1.6, 1.0, 0.45)))
        elif kind in ("battery_storage", "pump_house", "water_tank", "weather_station") \
                and item.get("pos"):
            out[item["asset"]].append(_item(item["id"], item["pos"], item.get("heading_deg", 0.0)))

    # ---- boundary vegetation: a hedge along the edges, a tree every so often --
    x0, y0, x1, y1 = layout["bounds"]
    inset = 1.6
    edges = [("s", (x0 + inset, y0 + inset), (x1 - inset, y0 + inset)),
             ("n", (x0 + inset, y1 - inset), (x1 - inset, y1 - inset)),
             ("w", (x0 + inset, y0 + inset), (x0 + inset, y1 - inset)),
             ("e", (x1 - inset, y0 + inset), (x1 - inset, y1 - inset))]
    solids = [tuple(layout["yard"]["rect"])] + [tuple(t["rect"]) for t in layout["tracks"]]
    if depot.get("shed"):
        solids.append(tuple(depot["shed"]["rect"]))
    for name, a, b in edges:
        length = math.hypot(b[0] - a[0], b[1] - a[1])
        count = max(1, int(round(length / HEDGE_UNIT_M)))
        yaw = math.degrees(math.atan2(b[1] - a[1], b[0] - a[0]))
        for k in range(count):
            t = (k + 0.5) / count
            px, py = a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t
            # Leave the farm's gateways open: no hedge across a track or the yard.
            if any(r[0] - 2.5 <= px <= r[2] + 2.5 and r[1] - 2.5 <= py <= r[3] + 2.5 for r in solids):
                continue
            hid = f"boundary/{name}/hedge_{k + 1:03d}"
            out["hedge"].append(_item(hid, (px, py, 0.0), yaw,
                                      (length / count / HEDGE_UNIT_M, 1.0 + _jitter(hid, "w", 0.12),
                                       1.0 + _jitter(hid, "h", 0.18))))
            if k % 6 == 3:
                tid = f"boundary/{name}/tree_{k + 1:03d}"
                grow = 1.0 + _jitter(tid, "s", 0.22)
                out["tree"].append(_item(tid, (px + _jitter(tid, "x", 0.6), py + _jitter(tid, "y", 0.4), 0.0),
                                         _jitter(tid, "yaw", 180.0), (grow, grow, grow)))
    return out


def surfaces(layout: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Flat ground areas, bottom-up.  ``kind`` picks the material."""
    design = layout["design"]
    out: List[Dict[str, Any]] = [
        {"id": "ground", "kind": "meadow", "rect": list(layout["bounds"]), "z": 0.0}]
    for track in layout["tracks"]:
        out.append({"id": track["id"], "kind": "track", "rect": track["rect"], "z": 0.012,
                    "name": track["name"]})
    out.append({"id": "depot/yard", "kind": "yard", "rect": layout["yard"]["rect"], "z": 0.016})
    for clearing in layout.get("clearings") or []:
        out.append({"id": clearing["id"], "kind": "track", "rect": clearing["rect"], "z": 0.012})
    half = float(design["canopy_width_m"]) / 2.0 * 0.55
    by_parcel: Dict[str, List[Dict[str, Any]]] = {}
    for row in layout["rows"]:
        by_parcel.setdefault(row["parcel"], []).append(row)
        out.append({"id": f"{row['id']}/soil", "kind": "vine_strip", "z": 0.02,
                    "rect": [row["x0"] - 0.6, row["y"] - half, row["x1"] + 0.6, row["y"] + half]})
    for parcel in layout["parcels"]:
        rows = sorted(by_parcel.get(parcel["id"], []), key=lambda r: (r["y"], r["x0"]))
        spacing = parcel["row_spacing_m"]
        seen = set()
        for row in rows:
            for side in (-1, 1):
                lane_y = round(row["y"] + side * spacing / 2.0, 3)
                key = (lane_y, row["x0"], row["x1"])
                if key in seen or not (parcel["rect"][1] <= lane_y <= parcel["rect"][3]):
                    continue
                seen.add(key)
                out.append({"id": f"{row['id']}/lane_{'n' if side > 0 else 's'}", "kind": "lane",
                            "z": 0.008,
                            "rect": [row["x0"] - 1.0, lane_y - 1.15, row["x1"] + 1.0, lane_y + 1.15]})
    for bay in layout["depot"]["bays"]:
        w, l = bay["size"]
        along_x = abs(math.cos(math.radians(bay["heading_deg"]))) > 0.5
        hx, hy = (l / 2, w / 2) if along_x else (w / 2, l / 2)
        out.append({"id": f"{bay['id']}/bay", "kind": "bay", "z": 0.03, "entity": bay["id"],
                    "rect": [bay["pad"][0] - hx, bay["pad"][1] - hy,
                             bay["pad"][0] + hx, bay["pad"][1] + hy]})
    # A drainage edge along the low (south) side of each parcel: scenery.
    for parcel in layout["parcels"]:
        x0, y0, x1, _y1 = parcel["rect"]
        if parcel.get("rows"):
            out.append({"id": f"{parcel['id']}/drain", "kind": "drain", "z": 0.004,
                        "rect": [x0, y0 - 1.1, x1, y0 - 0.5]})
    for item in out:
        item["rect"] = [round(float(v), 3) for v in item["rect"]]
    return out


def collision_shapes(layout: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Simple static shapes.  ``type`` is ``box`` (size = full x, y, z extents)
    or ``cylinder`` (size = radius, height); ``pos`` is the shape's centre."""
    design = layout["design"]
    post_h = float(design["post_height_m"])
    out: List[Dict[str, Any]] = []
    for row in layout["rows"]:
        # The row-end stays and their anchors reach ~1.4 m past the last post:
        # the shape covers them, so no route cuts the corner through a stay.
        length = row["x1"] - row["x0"] + 2 * ROW_END_STAY_M
        out.append({"id": f"{row['id']}/trellis", "type": "box", "kind": "trellis",
                    "pos": [(row["x0"] + row["x1"]) / 2, row["y"], post_h / 2],
                    "size": [length, 0.24, post_h], "yaw_deg": 0.0})
    depot = layout["depot"]
    if depot.get("shed"):
        x0, y0, x1, y1 = depot["shed"]["rect"]
        h = depot["shed"].get("height_m", 4.2)
        out.append({"id": "depot/shed", "type": "box", "kind": "building",
                    "pos": [(x0 + x1) / 2, (y0 + y1) / 2, h / 2],
                    "size": [x1 - x0, y1 - y0, h], "yaw_deg": 0.0})
    for bay in depot["bays"]:
        out.append({"id": f"{bay['id']}/cabinet", "type": "box", "kind": "charger",
                    "pos": [bay["cabinet"][0], bay["cabinet"][1], 0.85],
                    "size": [0.7, 0.5, 1.7], "yaw_deg": bay["heading_deg"] + 90.0})
    if depot.get("grid_cabinet"):
        pos = depot["grid_cabinet"]["pos"]
        out.append({"id": "depot/grid_cabinet", "type": "box", "kind": "cabinet",
                    "pos": [pos[0], pos[1], 0.9], "size": [1.2, 0.5, 1.8], "yaw_deg": 0.0})
    sizes = {"battery_storage": (3.0, 2.2, 2.3), "pump_house": (3.2, 2.8, 2.6),
             "weather_station": (0.5, 0.5, 2.6)}
    for item in layout["equipment"]:
        if not item.get("pos"):
            continue
        if item["kind"] == "pv_ground":
            out.append({"id": item["id"], "type": "box", "kind": "pv",
                        "pos": [item["pos"][0], item["pos"][1], 1.2],
                        "size": [item["size"][0], item["size"][1], 2.4], "yaw_deg": 0.0})
        elif item["kind"] == "water_tank":
            out.append({"id": item["id"], "type": "cylinder", "kind": "tank",
                        "pos": [item["pos"][0], item["pos"][1], 1.3], "size": [3.5, 3.5, 2.6],
                        "radius": 1.75, "height": 2.6, "yaw_deg": 0.0})
        elif item["kind"] in sizes:
            sx, sy, sz = sizes[item["kind"]]
            out.append({"id": item["id"], "type": "box", "kind": item["kind"],
                        "pos": [item["pos"][0], item["pos"][1], sz / 2],
                        "size": [sx, sy, sz], "yaw_deg": 0.0})
    for shape in out:
        shape["pos"] = [round(float(v), 3) for v in shape["pos"]]
        shape["size"] = [round(float(v), 3) for v in shape["size"]]
    return out


def iter_objects(layout: Dict[str, Any]) -> Iterator[Dict[str, Any]]:
    for asset, items in instances(layout).items():
        category, role = ASSETS[asset]
        for item in items:
            yield {"id": item["id"], "asset": asset, "category": category, "role": role,
                   "position_m": item["pos"], "heading_deg": item["yaw_deg"],
                   "scale": item["scale"]}


def inventory(layout: Dict[str, Any]) -> Dict[str, Any]:
    """The reviewable scene inventory for one layout."""
    objects = list(iter_objects(layout))
    counts: Dict[str, int] = {}
    for obj in objects:
        counts[obj["asset"]] = counts.get(obj["asset"], 0) + 1
    shapes = collision_shapes(layout)
    return {
        "schema": INVENTORY_SCHEMA,
        "layout_fingerprint": layout["fingerprint"],
        "profile": layout["profile"]["id"],
        "frame": layout["frame"],
        "counts": {"objects": len(objects), "by_asset": counts,
                   "collision_shapes": len(shapes),
                   "simulated": sum(1 for o in objects if o["role"] == "simulated"),
                   "decorative": sum(1 for o in objects if o["role"] == "decorative")},
        "objects": objects,
        "collision": shapes,
        "surfaces": surfaces(layout),
    }


__all__ = ["ASSETS", "INVENTORY_SCHEMA", "collision_shapes", "instances", "inventory",
           "iter_objects", "surfaces"]
