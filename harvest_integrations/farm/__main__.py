"""Farm-model tools.

    python -m harvest_integrations.farm build [--out DIR]
        Rebuild the packaged asset bundle (GLB + manifest + OpenUSD layer).
    python -m harvest_integrations.farm layout [--profile ID] [--config FILE]
        Print the layout of a farm profile as JSON.
    python -m harvest_integrations.farm inventory [--profile ID]
        Print the scene inventory (every placed object, with stable IDs).
    python -m harvest_integrations.farm usd --out FILE [--profile ID]
        Write the OpenUSD farm layer for a profile (references the asset layer).
    python -m harvest_integrations.farm check
        Verify the packaged bundle matches what the code generates.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import build_layout, export, inventory, profiles, validate_layout


def _layout(args):
    from main import load_yaml_with_local                     # noqa: PLC0415
    cfg = profiles.apply(load_yaml_with_local(args.config), args.profile)
    return build_layout(cfg), cfg


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="python -m harvest_integrations.farm")
    sub = parser.add_subparsers(dest="command", required=True)
    build = sub.add_parser("build")
    build.add_argument("--out", default=None)
    sub.add_parser("check")
    for name in ("layout", "inventory", "usd"):
        cmd = sub.add_parser(name)
        cmd.add_argument("--profile", default=profiles.PREFERRED_PROFILE,
                         choices=sorted(profiles.REGISTRY))
        cmd.add_argument("--config", default="config.yaml")
        if name == "usd":
            cmd.add_argument("--out", required=True)
    args = parser.parse_args(argv)

    if args.command == "build":
        manifest = export.write_bundle(Path(args.out) if args.out else None)
        tris = sum(a["triangles"] for a in manifest["assets"].values())
        print(f"farm assets {manifest['version']} fingerprint {manifest['fingerprint']}: "
              f"{len(manifest['assets'])} assets, {tris} triangles, "
              f"GLB {manifest['glb']['bytes'] / 1024:.0f} KiB")
        return 0
    if args.command == "check":
        from . import assets as asset_lib                    # noqa: PLC0415
        packaged = export.packaged_manifest()
        current = export.geometry_fingerprint(asset_lib.build_all())
        if not packaged or packaged.get("fingerprint") != current:
            print(f"packaged bundle is out of date (code: {current}, packaged: "
                  f"{(packaged or {}).get('fingerprint')}). Run: python -m harvest_integrations.farm build")
            return 1
        print(f"packaged bundle matches the code ({current})")
        return 0
    layout, cfg = _layout(args)
    problems = validate_layout(layout, [
        [float(t["location"]["x"]), float(t["location"]["y"])]
        for t in cfg.get("tasks") or [] if isinstance(t, dict) and t.get("location")])
    for problem in problems:
        print(f"warning: {problem}", file=sys.stderr)
    if args.command == "layout":
        print(json.dumps(layout, indent=1))
    elif args.command == "inventory":
        print(json.dumps(inventory.inventory(layout), indent=1))
    else:
        manifest = export.packaged_manifest() or {}
        Path(args.out).write_text(export.build_farm_usda(
            layout, assets_path=str(export.ASSET_DIR / export.USD_NAME),
            assets_fingerprint=manifest.get("fingerprint", "")), encoding="utf-8")
        print(f"wrote {args.out} (layout {layout['fingerprint']})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
