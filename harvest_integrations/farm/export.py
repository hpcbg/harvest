"""Exports of the shared farm model: one source, several consumers.

    assets (assets.py)  ->  farm_assets.glb + manifest.json   browser bundle
                        ->  farm_assets.usda                  OpenUSD asset layer
    layout (layout.py)  ->  farm layer (.usda)                instanced scenery,
                                                              ground, collision

The asset files are PREBUILT and packaged (``python -m harvest_integrations.farm
build``).  The farm layer is small and is written at run time from the layout,
so changing a task list or a profile never needs the assets rebuilt.  Dynamic
things -- vehicle poses, task state -- are in none of these files.

Axes.  HARVEST and the USD files are Z-up, metres.  glTF is Y-up, so the GLB
stores ``(X, Y, Z) = (x, z, -y)`` -- the same mapping the browser applies to
positions (conventions.FRAME["browser"]).

Pure standard library: USD is written as text (.usda), GLB with ``struct``.
"""
from __future__ import annotations

import hashlib
import json
import math
import struct
from array import array
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from . import assets as asset_lib
from . import inventory
from .conventions import FRAME
from .meshes import Mesh
from . import sensors as sensor_manifest
from .vehicle import IMPLEMENTS, TRAILER, VEHICLE

ASSET_SCHEMA = "harvest-farm-assets/1"
ASSET_DIR = Path(__file__).resolve().parent / "assets"
GLB_NAME, USD_NAME, MANIFEST_NAME = "farm_assets.glb", "farm_assets.usda", "manifest.json"

#: Which meshes stand in for which, nearest first.
LODS = {
    "vine": ["vine", "vine_lod1", "vine_lod2"],
    "hedge": ["hedge", "hedge_lod1"],
    "tree": ["tree", "tree_lod1"],
    "zetrabot": ["zetrabot", "zetrabot_lod1", "zetrabot_lod2"],
    "zetrabot_wheel": ["zetrabot_wheel", "zetrabot_wheel_lod1", "zetrabot_wheel_lod2"],
}
VARIANTS = {"vine": ["vine", "vine_b", "vine_c"]}


def _linear(c: float) -> float:
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


def geometry_fingerprint(meshes: Dict[str, Mesh]) -> str:
    """A digest of every vertex and triangle: equal fingerprints, equal assets."""
    digest = hashlib.sha256(asset_lib.VERSION.encode())
    for name in sorted(meshes):
        digest.update(name.encode())
        for material in sorted(meshes[name].parts):
            part = meshes[name].parts[material]
            digest.update(material.encode())
            digest.update(array("f", [round(c, 4) for p in part["p"] for c in p]).tobytes())
            digest.update(array("I", [i for tri in part["i"] for i in tri]).tobytes())
    return digest.hexdigest()[:16]


# --------------------------------------------------------------------------- #
#  GLB
# --------------------------------------------------------------------------- #
def build_glb(meshes: Dict[str, Mesh]) -> bytes:
    material_names = sorted({m for mesh in meshes.values() for m in mesh.parts})
    material_index = {name: k for k, name in enumerate(material_names)}
    gl_materials = []
    for name in material_names:
        spec = asset_lib.MATERIALS[name]
        entry: Dict[str, Any] = {
            "name": name,
            "pbrMetallicRoughness": {
                "baseColorFactor": [round(_linear(c), 5) for c in spec["color"]] + [1.0],
                "roughnessFactor": spec.get("rough", 0.8),
                "metallicFactor": spec.get("metal", 0.0)},
        }
        if spec.get("emissive"):
            entry["emissiveFactor"] = [round(_linear(c), 5) for c in spec["emissive"]]
        gl_materials.append(entry)

    blob = bytearray()
    views: List[Dict[str, Any]] = []
    accessors: List[Dict[str, Any]] = []
    gl_meshes: List[Dict[str, Any]] = []
    nodes: List[Dict[str, Any]] = []

    def push(data: bytes, target: int) -> int:
        while len(blob) % 4:
            blob.append(0)
        views.append({"buffer": 0, "byteOffset": len(blob), "byteLength": len(data),
                      "target": target})
        blob.extend(data)
        return len(views) - 1

    for name in sorted(meshes):
        primitives = []
        for material in sorted(meshes[name].parts):
            part = meshes[name].parts[material]
            pos = [(p[0], p[2], -p[1]) for p in part["p"]]
            nrm = [(n[0], n[2], -n[1]) for n in part["n"]]
            idx = [i for tri in part["i"] for i in tri]
            if not idx:
                continue
            view = push(array("f", [c for p in pos for c in p]).tobytes(), 34962)
            accessors.append({"bufferView": view, "componentType": 5126, "count": len(pos),
                              "type": "VEC3",
                              "min": [min(p[k] for p in pos) for k in range(3)],
                              "max": [max(p[k] for p in pos) for k in range(3)]})
            a_pos = len(accessors) - 1
            view = push(array("f", [c for n in nrm for c in n]).tobytes(), 34962)
            accessors.append({"bufferView": view, "componentType": 5126, "count": len(nrm),
                              "type": "VEC3"})
            a_nrm = len(accessors) - 1
            small = len(pos) < 65536
            view = push(array("H" if small else "I", idx).tobytes(), 34963)
            accessors.append({"bufferView": view, "componentType": 5123 if small else 5125,
                              "count": len(idx), "type": "SCALAR"})
            primitives.append({"attributes": {"POSITION": a_pos, "NORMAL": a_nrm},
                               "indices": len(accessors) - 1,
                               "material": material_index[material]})
        gl_meshes.append({"name": name, "primitives": primitives})
        nodes.append({"name": name, "mesh": len(gl_meshes) - 1})

    while len(blob) % 4:
        blob.append(0)
    document = {
        "asset": {"version": "2.0", "generator": f"harvest_integrations.farm {asset_lib.VERSION}"},
        "scene": 0, "scenes": [{"nodes": list(range(len(nodes)))}],
        "nodes": nodes, "meshes": gl_meshes, "materials": gl_materials,
        "accessors": accessors, "bufferViews": views, "buffers": [{"byteLength": len(blob)}],
    }
    text = json.dumps(document, separators=(",", ":")).encode("utf-8")
    text += b" " * (-len(text) % 4)
    total = 12 + 8 + len(text) + 8 + len(blob)
    return (struct.pack("<4sII", b"glTF", 2, total) + struct.pack("<I4s", len(text), b"JSON")
            + text + struct.pack("<I4s", len(blob), b"BIN\0") + bytes(blob))


def read_glb(data: bytes) -> Dict[str, Any]:
    """Parse a GLB written by :func:`build_glb` (checks and tests)."""
    magic, version, total = struct.unpack_from("<4sII", data, 0)
    if magic != b"glTF" or version != 2 or total != len(data):
        raise ValueError("not a glTF 2 binary")
    length, kind = struct.unpack_from("<I4s", data, 12)
    document = json.loads(data[20:20 + length].decode("utf-8"))
    offset = 20 + length
    blen, bkind = struct.unpack_from("<I4s", data, offset)
    if kind != b"JSON" or bkind != b"BIN\0":
        raise ValueError("unexpected GLB chunks")
    return {"json": document, "bin": data[offset + 8:offset + 8 + blen]}


def glb_positions(parsed: Dict[str, Any], node_name: str) -> List[Tuple[float, float, float]]:
    """Every vertex of one asset, converted back to the HARVEST frame."""
    doc, blob = parsed["json"], parsed["bin"]
    node = next(n for n in doc["nodes"] if n["name"] == node_name)
    out = []
    for prim in doc["meshes"][node["mesh"]]["primitives"]:
        acc = doc["accessors"][prim["attributes"]["POSITION"]]
        view = doc["bufferViews"][acc["bufferView"]]
        raw = struct.unpack_from(f"<{acc['count'] * 3}f", blob, view["byteOffset"])
        out.extend((raw[k], -raw[k + 2], raw[k + 1]) for k in range(0, len(raw), 3))
    return out


# --------------------------------------------------------------------------- #
#  OpenUSD (text)
# --------------------------------------------------------------------------- #
def _f(value: float) -> str:
    text = f"{value:.4f}".rstrip("0").rstrip(".")
    return "0" if text in ("-0", "") else text


def _usd_id(name: str) -> str:
    out = "".join(c if c.isalnum() or c == "_" else "_" for c in name)
    return out if not out[0].isdigit() else "_" + out


def _usd_materials(indent: str, root: str) -> List[str]:
    lines = [f'{indent}def Scope "Looks"', f"{indent}{{"]
    for name, spec in sorted(asset_lib.MATERIALS.items()):
        c = spec["color"]
        e = spec.get("emissive", (0.0, 0.0, 0.0))
        lines += [
            f'{indent}    def Material "{name}"', f"{indent}    {{",
            f"{indent}        token outputs:surface.connect = <{root}/Looks/{name}/Shader.outputs:surface>",
            f'{indent}        def Shader "Shader"', f"{indent}        {{",
            f'{indent}            uniform token info:id = "UsdPreviewSurface"',
            f"{indent}            color3f inputs:diffuseColor = ({_f(_linear(c[0]))}, {_f(_linear(c[1]))}, {_f(_linear(c[2]))})",
            f"{indent}            color3f inputs:emissiveColor = ({_f(_linear(e[0]))}, {_f(_linear(e[1]))}, {_f(_linear(e[2]))})",
            f"{indent}            float inputs:roughness = {_f(spec.get('rough', 0.8))}",
            f"{indent}            float inputs:metallic = {_f(spec.get('metal', 0.0))}",
            f"{indent}            token outputs:surface",
            f"{indent}        }}", f"{indent}    }}"]
    lines.append(f"{indent}}}")
    return lines


def build_asset_usda(meshes: Dict[str, Mesh], fingerprint: str) -> str:
    """The asset layer: one Xform per asset, a Mesh per material, Z-up, metres."""
    root = "/FarmAssets"
    out = ["#usda 1.0", "(", '    defaultPrim = "FarmAssets"', "    metersPerUnit = 1",
           '    upAxis = "Z"',
           '    doc = "HARVEST farm assets. Generated - do not edit; run python -m harvest_integrations.farm build"',
           "    customLayerData = {",
           f'        string harvest_assets_fingerprint = "{fingerprint}"',
           f'        string harvest_assets_version = "{asset_lib.VERSION}"',
           "    }", ")", "", 'def Scope "FarmAssets"', "{"]
    out += _usd_materials("    ", root)
    for name in sorted(meshes):
        _, category, role = asset_lib.BUILDERS[name]
        out += [f'    def Xform "{name}" (', '        kind = "component"',
                "        customData = {", f'            string harvest_category = "{category}"',
                f'            string harvest_role = "{role}"', "        }", "    )", "    {"]
        # Each asset carries its own Looks scope (internal references to the one
        # shared library), so the bindings survive when ONE asset is referenced
        # from another layer -- a binding that pointed outside the referenced
        # prim would be dropped by composition.
        used = [m for m in sorted(meshes[name].parts) if meshes[name].parts[m]["i"]]
        out += ['        def Scope "Looks"', "        {"]
        for material in used:
            out += [f'            def Material "{material}" (',
                    f"                references = <{root}/Looks/{material}>", "            )",
                    "            {", "            }"]
        out.append("        }")
        for material in sorted(meshes[name].parts):
            part = meshes[name].parts[material]
            if not part["i"]:
                continue
            c = asset_lib.MATERIALS[material]["color"]
            points = ", ".join(f"({_f(p[0])}, {_f(p[1])}, {_f(p[2])})" for p in part["p"])
            normals = ", ".join(f"({_f(n[0])}, {_f(n[1])}, {_f(n[2])})" for n in part["n"])
            indices = ", ".join(str(i) for tri in part["i"] for i in tri)
            counts = ", ".join("3" for _ in part["i"])
            out += [f'        def Mesh "{material}" (', '            prepend apiSchemas = ["MaterialBindingAPI"]',
                    "        )", "        {",
                    f"            int[] faceVertexCounts = [{counts}]",
                    f"            int[] faceVertexIndices = [{indices}]",
                    f"            point3f[] points = [{points}]",
                    f"            normal3f[] normals = [{normals}] (", '                interpolation = "vertex"', "            )",
                    f"            color3f[] primvars:displayColor = [({_f(_linear(c[0]))}, {_f(_linear(c[1]))}, {_f(_linear(c[2]))})]",
                    '            uniform token subdivisionScheme = "none"',
                    f"            rel material:binding = <{root}/{name}/Looks/{material}>",
                    "        }"]
        out.append("    }")
    out += ["}", ""]
    return "\n".join(out)


_SURFACE_COLOURS = {
    "meadow": (0.30, 0.46, 0.22), "lane": (0.36, 0.53, 0.26), "vine_strip": (0.36, 0.29, 0.19),
    "track": (0.66, 0.61, 0.50), "yard": (0.60, 0.58, 0.52), "bay": (0.50, 0.49, 0.44),
    "drain": (0.24, 0.36, 0.26),
}


def build_farm_usda(layout: Dict[str, Any], assets_path: str = "./" + USD_NAME,
                    assets_fingerprint: str = "") -> str:
    """The farm layer for one layout: ground, instanced scenery and coarse
    collision.  It REFERENCES the asset layer; nothing dynamic is in it."""
    placed = inventory.instances(layout)
    out = ["#usda 1.0", "(", '    defaultPrim = "Farm"', "    metersPerUnit = 1", '    upAxis = "Z"',
           "    customLayerData = {",
           f'        string harvest_layout_fingerprint = "{layout["fingerprint"]}"',
           f'        string harvest_assets_fingerprint = "{assets_fingerprint}"',
           f'        string harvest_profile = "{layout["profile"]["id"]}"',
           "    }", ")", "", 'def Xform "Farm"', "{", '    def Scope "Ground"', "    {"]
    by_kind: Dict[str, List[Dict[str, Any]]] = {}
    for surface in inventory.surfaces(layout):
        by_kind.setdefault(surface["kind"], []).append(surface)
    for kind in sorted(by_kind):
        points, indices = [], []
        for s in by_kind[kind]:
            x0, y0, x1, y1 = s["rect"]
            z = s["z"]
            base = len(points)
            points += [(x0, y0, z), (x1, y0, z), (x1, y1, z), (x0, y1, z)]
            indices += [base, base + 1, base + 2, base + 3]
        c = _SURFACE_COLOURS.get(kind, (0.5, 0.5, 0.5))
        out += [f'        def Mesh "{kind}"', "        {",
                f"            int[] faceVertexCounts = [{', '.join('4' for _ in by_kind[kind])}]",
                f"            int[] faceVertexIndices = [{', '.join(map(str, indices))}]",
                "            point3f[] points = [" + ", ".join(
                    f"({_f(p[0])}, {_f(p[1])}, {_f(p[2])})" for p in points) + "]",
                f"            color3f[] primvars:displayColor = [({_f(_linear(c[0]))}, {_f(_linear(c[1]))}, {_f(_linear(c[2]))})]",
                '            uniform token subdivisionScheme = "none"', "        }"]
    out += ["    }", '    def Scope "Scenery"', "    {"]
    for asset in sorted(placed):
        items = placed[asset]
        if not items:
            continue
        protos = VARIANTS.get(asset, [asset])
        positions = ", ".join(f"({_f(i['pos'][0])}, {_f(i['pos'][1])}, {_f(i['pos'][2])})" for i in items)
        orients = ", ".join(
            f"({_f(math.cos(math.radians(i['yaw_deg']) / 2))}, 0, 0, {_f(math.sin(math.radians(i['yaw_deg']) / 2))})"
            for i in items)
        scales = ", ".join(f"({_f(i['scale'][0])}, {_f(i['scale'][1])}, {_f(i['scale'][2])})" for i in items)
        proto_idx = ", ".join(str(int(i.get("variant", 0)) % len(protos)) for i in items)
        ids = ", ".join(f'"{i["id"]}"' for i in items)
        rels = ", ".join(f"</Farm/Scenery/{asset}/Prototypes/{p}>" for p in protos)
        out += [f'        def PointInstancer "{asset}"', "        {",
                f"            rel prototypes = [{rels}]",
                f"            int[] protoIndices = [{proto_idx}]",
                f"            point3f[] positions = [{positions}]",
                f"            quath[] orientations = [{orients}]",
                f"            float3[] scales = [{scales}]",
                f"            custom string[] harvest:ids = [{ids}]",
                '            def Scope "Prototypes"', "            {"]
        for proto in protos:
            out += [f'                def Xform "{proto}" (',
                    f"                    references = @{assets_path}@</FarmAssets/{proto}>",
                    "                )", "                {", "                }"]
        out += ["            }", "        }"]
    out += ["    }", '    def Scope "Collision" (', '        doc = "Coarse shapes shared with the route planner and the CPU physics engine"',
            "    )", "    {"]
    for shape in inventory.collision_shapes(layout):
        name = _usd_id(shape["id"])
        x, y, z = shape["pos"]
        if shape["type"] == "cylinder":
            body = [f'        def Cylinder "{name}" (', '            prepend apiSchemas = ["PhysicsCollisionAPI"]', "        )",
                    "        {", f"            double radius = {_f(shape['radius'])}",
                    f"            double height = {_f(shape['height'])}", '            uniform token axis = "Z"']
        else:
            sx, sy, sz = shape["size"]
            body = [f'        def Cube "{name}" (', '            prepend apiSchemas = ["PhysicsCollisionAPI"]', "        )",
                    "        {", "            double size = 1",
                    f"            float3 xformOp:scale = ({_f(sx)}, {_f(sy)}, {_f(sz)})"]
        body += [f"            double3 xformOp:translate = ({_f(x)}, {_f(y)}, {_f(z)})",
                 f"            float xformOp:rotateZ = {_f(shape.get('yaw_deg', 0.0))}",
                 '            uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:rotateZ"'
                 + (', "xformOp:scale"]' if shape["type"] != "cylinder" else "]"),
                 '            uniform token purpose = "guide"',
                 f'            custom string harvest:id = "{shape["id"]}"',
                 f'            custom string harvest:kind = "{shape["kind"]}"', "        }"]
        out += body
    out += ["    }", "}", ""]
    return "\n".join(out)


# --------------------------------------------------------------------------- #
#  Manifest and the packaged bundle
# --------------------------------------------------------------------------- #
def build_manifest(meshes: Dict[str, Mesh], fingerprint: str, glb_bytes: int) -> Dict[str, Any]:
    entries = {}
    for name in sorted(meshes):
        _, category, role = asset_lib.BUILDERS[name]
        lo, hi = meshes[name].bounds()
        entries[name] = {"category": category, "role": role,
                         "triangles": meshes[name].triangles(),
                         "vertices": meshes[name].vertices(),
                         "bounds": [[round(v, 3) for v in lo], [round(v, 3) for v in hi]],
                         "materials": sorted(meshes[name].parts)}
    return {
        "schema": ASSET_SCHEMA, "version": asset_lib.VERSION, "fingerprint": fingerprint,
        "frame": FRAME,
        "glb": {"file": GLB_NAME, "bytes": glb_bytes, "up_axis": "Y",
                "from_harvest": "(X, Y, Z) = (x, z, -y)"},
        "usd": {"file": USD_NAME, "up_axis": "Z", "meters_per_unit": 1, "root": "/FarmAssets"},
        "lods": LODS, "variants": VARIANTS,
        "materials": {name: {"color": list(spec["color"]), "rough": spec.get("rough", 0.8),
                             "metal": spec.get("metal", 0.0),
                             "emissive": list(spec.get("emissive", (0, 0, 0)))}
                      for name, spec in sorted(asset_lib.MATERIALS.items())},
        "assets": entries,
        "vehicle": {**VEHICLE, "wheels": [{"id": w[0], "pos": [w[1], w[2], w[3]]}
                                          for w in asset_lib.wheel_positions()]},
        "implements": IMPLEMENTS,
        "trailer": TRAILER,
        "sensors": sensor_manifest.manifest(),
        "provenance": asset_lib.PROVENANCE,
    }


def write_bundle(out_dir: Optional[Path] = None) -> Dict[str, Any]:
    """Build every asset and write the GLB, the USD layer and the manifest."""
    out_dir = Path(out_dir or ASSET_DIR)
    out_dir.mkdir(parents=True, exist_ok=True)
    meshes = asset_lib.build_all()
    fingerprint = geometry_fingerprint(meshes)
    glb = build_glb(meshes)
    (out_dir / GLB_NAME).write_bytes(glb)
    (out_dir / USD_NAME).write_text(build_asset_usda(meshes, fingerprint), encoding="utf-8")
    manifest = build_manifest(meshes, fingerprint, len(glb))
    (out_dir / MANIFEST_NAME).write_text(json.dumps(manifest, indent=1) + "\n", encoding="utf-8")
    return manifest


def packaged_manifest() -> Optional[Dict[str, Any]]:
    try:
        return json.loads((ASSET_DIR / MANIFEST_NAME).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


__all__ = ["ASSET_DIR", "ASSET_SCHEMA", "GLB_NAME", "LODS", "MANIFEST_NAME", "USD_NAME", "VARIANTS",
           "build_asset_usda", "build_farm_usda", "build_glb", "build_manifest",
           "geometry_fingerprint", "glb_positions", "packaged_manifest", "read_glb", "write_bundle"]
