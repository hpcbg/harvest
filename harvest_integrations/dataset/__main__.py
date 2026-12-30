"""``python -m harvest_integrations.dataset <command>`` -- local, opt-in.

    record      record one bounded episode (CPU engine + software renderer)
    validate    check an episode and print a summary
    sheet       write a contact sheet of front/rear pairs
    split       an episode-level train/validation split of several episodes

Examples
    python -m harvest_integrations.dataset record --engine lightweight --seed 7
    python -m harvest_integrations.dataset record --engine mujoco --seed 7 \\
        --tractor tractor_2 --cameras front_rgb,rear_rgb,hitch_cam --sample-hz 5
    python -m harvest_integrations.dataset validate datasets/ep-...
    python -m harvest_integrations.dataset sheet datasets/ep-... --out sheet.jpg
    python -m harvest_integrations.dataset split datasets/ep-* --validation 0.25

Needs numpy and Pillow for images (``pip install -r requirements-dataset.txt``
into the environment you run this with; the MuJoCo engine also needs
``scripts/setup_mujoco.sh``).  Simulation data only.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import List, Optional

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))


def _farm(profile: str):
    import yaml                                             # noqa: PLC0415
    from harvest_integrations.farm import profiles          # noqa: PLC0415
    from harvest_integrations.farm.layout import build_layout  # noqa: PLC0415
    from harvest_integrations.simulators.isaac import contract  # noqa: PLC0415
    cfg = yaml.safe_load((REPO / "config.yaml").read_text(encoding="utf-8")) or {}
    cfg = profiles.apply(cfg, profile)
    return cfg, build_layout(cfg), contract.scene_from_config(cfg)


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m harvest_integrations.dataset",
                                     description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    rec = sub.add_parser("record", help="record one bounded episode")
    rec.add_argument("--engine", default="lightweight", choices=("lightweight", "mujoco"))
    rec.add_argument("--profile", default="pilot6_grid")
    rec.add_argument("--tractor", default="tractor_1")
    rec.add_argument("--cameras", default="front_rgb,rear_rgb")
    rec.add_argument("--scenario", default="orchard_tow")
    rec.add_argument("--seed", type=int, default=0)
    rec.add_argument("--out", default=None, help="a new or empty directory (default: datasets/<episode id>)")
    rec.add_argument("--sim-hz", type=float, default=30.0)
    rec.add_argument("--sample-hz", type=float, default=5.0)
    rec.add_argument("--max-seconds", type=float, default=300.0)
    rec.add_argument("--max-frames", type=int, default=4000)
    rec.add_argument("--max-mb", type=float, default=512.0)
    rec.add_argument("--scale", type=float, default=1.0, help="image scale (0.5 = half size)")
    rec.add_argument("--no-images", action="store_true", help="states only")
    val = sub.add_parser("validate", help="check an episode")
    val.add_argument("episode")
    val.add_argument("--hash", action="store_true", help="also verify every image checksum")
    sheet = sub.add_parser("sheet", help="write a contact sheet")
    sheet.add_argument("episode")
    sheet.add_argument("--out", required=True)
    sheet.add_argument("--rows", type=int, default=6)
    spl = sub.add_parser("split", help="episode-level train/validation split")
    spl.add_argument("episodes", nargs="+")
    spl.add_argument("--validation", type=float, default=0.2)
    args = parser.parse_args(argv)

    from . import reader                                    # noqa: PLC0415
    if args.command == "record":
        from . import recorder                              # noqa: PLC0415
        cfg, layout, scene = _farm(args.profile)
        try:
            doc = recorder.record_episode(
                layout=layout, scene=scene, profile=args.profile, engine=args.engine,
                tractor=args.tractor, mounts=[m for m in args.cameras.split(",") if m],
                scenario=args.scenario, seed=args.seed, out=args.out, sim_hz=args.sim_hz,
                sample_hz=args.sample_hz, max_seconds=args.max_seconds, max_frames=args.max_frames,
                max_bytes=int(args.max_mb * 1024 * 1024), scale=args.scale,
                sensor_cfg=cfg, render=not args.no_images,
                progress=lambda text: print(f"  {text}", flush=True))
        except recorder.RecordingError as exc:
            print(f"Not recorded: {exc}", file=sys.stderr)
            return 2
        except ImportError as exc:
            print(f"Not recorded: {exc.name} is not installed for this interpreter.", file=sys.stderr)
            return 3
        print(f"Recorded {doc['counts']['frames']} frames ({doc['bytes'] / 1e6:.1f} MB) in "
              f"{doc['wall_seconds']} s -> {doc['path']}")
        print(f"  backend: {doc['simulation_backend']['id']}   renderer: {doc['image_renderer']['id']}   "
              f"control: {doc['control_source']['id']}")
        print("  phases: " + ", ".join(f"{p['name']}={p['outcome']}" for p in doc["phases"]))
        print(f"  ended: {doc['termination_reason']}")
        return 0
    if args.command == "validate":
        report = reader.validate(reader.load(args.episode), hash_images=args.hash)
        print(json.dumps(report, indent=1))
        return 0 if report["ok"] else 1
    if args.command == "sheet":
        print(reader.contact_sheet(reader.load(args.episode), args.out, rows=args.rows))
        return 0
    print(json.dumps(reader.split(args.episodes, args.validation), indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
