"""Read, check and look at a recorded episode: the example consumer.

    from harvest_integrations.dataset import reader
    episode = reader.load("datasets/ep-...")
    report = reader.validate(episode)            # calibration, time, sync, files
    pairs = reader.aligned_pairs(episode)        # observation -> the action that followed
    reader.contact_sheet(episode, "sheet.jpg")   # front/rear pairs, labels beside the images
    reader.split(["datasets/ep-a", "datasets/ep-b"], validation_fraction=0.25)

Standard library, plus Pillow for the two functions that open images.
This is a reader and a checker.  It trains nothing and controls nothing.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from . import SCHEMA


def load(path: Any) -> Dict[str, Any]:
    """``{"path", "episode", "calibration", "frames": [...], "annotations": {tick: {...}}}``."""
    root = Path(path)
    episode = json.loads((root / "episode.json").read_text(encoding="utf-8"))
    calibration = json.loads((root / "calibration.json").read_text(encoding="utf-8"))
    frames = [json.loads(line) for line in
              (root / "frames.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    notes: Dict[int, Any] = {}
    notes_path = root / "annotations.jsonl"
    if notes_path.is_file():
        for line in notes_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                notes[int(row["tick"])] = row
    return {"path": root, "episode": episode, "calibration": calibration,
            "frames": frames, "annotations": notes}


def _check_calibration(calibration: Dict[str, Any], problems: List[str]) -> None:
    for mount_id, mount in (calibration.get("mounts") or {}).items():
        k = mount.get("intrinsics") or {}
        want = (mount["width_px"] / 2.0) / math.tan(math.radians(mount["hfov_deg"]) / 2.0)
        if abs(k.get("fx", 0) - want) > 0.01 or abs(k.get("fy", 0) - want) > 0.01:
            problems.append(f"{mount_id}: fx/fy do not match the field of view")
        if abs(k.get("cx", -1) - mount["width_px"] / 2.0) > 1e-6 \
                or abs(k.get("cy", -1) - mount["height_px"] / 2.0) > 1e-6:
            problems.append(f"{mount_id}: principal point is not the image centre")
        r = mount.get("rotation_body_from_camera")
        if not r:
            problems.append(f"{mount_id}: no camera-to-body rotation")
            continue
        cols = [[r[row][c] for row in range(3)] for c in range(3)]
        for a in range(3):
            for b in range(a, 3):
                dot = sum(cols[a][i] * cols[b][i] for i in range(3))
                if abs(dot - (1.0 if a == b else 0.0)) > 1e-4:
                    problems.append(f"{mount_id}: rotation is not orthonormal")
        det = (r[0][0] * (r[1][1] * r[2][2] - r[1][2] * r[2][1])
               - r[0][1] * (r[1][0] * r[2][2] - r[1][2] * r[2][0])
               + r[0][2] * (r[1][0] * r[2][1] - r[1][1] * r[2][0]))
        if abs(det - 1.0) > 1e-4:
            problems.append(f"{mount_id}: rotation is not right-handed (det {det:.4f})")
        q = mount.get("quaternion_body_from_camera") or [0, 0, 0, 0]
        if abs(sum(v * v for v in q) - 1.0) > 1e-4:
            problems.append(f"{mount_id}: quaternion is not unit length")
        if not (0 < mount["near_m"] < mount["far_m"]):
            problems.append(f"{mount_id}: clipping planes are not ordered")


def validate(episode: Dict[str, Any], *, check_images: bool = True,
             hash_images: bool = False) -> Dict[str, Any]:
    """Check an episode and summarise it.  ``ok`` is False when anything in
    ``problems`` was found; ``warnings`` are things a consumer should know."""
    doc, frames, root = episode["episode"], episode["frames"], episode["path"]
    problems: List[str] = []
    warnings: List[str] = []
    if doc.get("schema") != SCHEMA:
        problems.append(f"schema is {doc.get('schema')!r}, expected {SCHEMA!r}")
    _check_calibration(episode["calibration"], problems)
    mounts = doc.get("mounts") or []
    timing = doc.get("timing") or {}
    step = timing.get("ticks_per_sample") or 1
    tolerance = float(timing.get("sync_tolerance_s") or 0.0)
    # sequence and time
    if [f["seq"] for f in frames] != list(range(len(frames))):
        problems.append("frame sequence numbers are not 0..n-1 in file order")
    per_mount: Dict[str, List[Dict[str, Any]]] = {m: [] for m in mounts}
    for frame in frames:
        if frame.get("episode_id") != doc.get("episode_id") or frame.get("session_id") != doc.get("session_id"):
            problems.append(f"seq {frame.get('seq')}: belongs to another episode or session")
            break
        per_mount.setdefault(frame["mount_id"], []).append(frame)
    gaps = 0
    for mount_id, rows in per_mount.items():
        times = [r["sim_time_s"] for r in rows]
        if any(b <= a for a, b in zip(times, times[1:])):
            problems.append(f"{mount_id}: timestamps are not strictly increasing")
        ticks = [r["tick"] for r in rows]
        gaps += sum(1 for a, b in zip(ticks, ticks[1:]) if is_gap(b - a, step))
    if gaps:
        warnings.append(f"{gaps} gap(s): samples not about {step} tick(s) apart")
    # multi-camera sync: every sample has all mounts, within tolerance
    groups: Dict[int, List[Dict[str, Any]]] = {}
    for frame in frames:
        groups.setdefault(frame["sync_group"], []).append(frame)
    complete, rejected, worst = 0, 0, 0.0
    for rows in groups.values():
        offsets = [abs(float(r.get("sync_offset_s") or 0.0)) for r in rows]
        spread = (max(r["sim_time_s"] + float(r.get("sync_offset_s") or 0.0) for r in rows)
                  - min(r["sim_time_s"] + float(r.get("sync_offset_s") or 0.0) for r in rows))
        worst = max(worst, spread, *offsets)
        if {r["mount_id"] for r in rows} == set(mounts) and spread <= tolerance + 1e-9:
            complete += 1
        else:
            rejected += 1
    if rejected:
        warnings.append(f"{rejected} sample(s) are incomplete or outside the sync tolerance "
                        f"({tolerance} s) and must not be used as camera pairs")
    # images
    missing_files, wrong_size, total_bytes = 0, 0, 0
    scale = episode["calibration"].get("image_scale") or 1.0
    with_images = [f for f in frames if f.get("image")]
    if check_images and with_images:
        try:
            from PIL import Image                           # noqa: PLC0415
        except ImportError:
            Image = None                                    # noqa: N806
            warnings.append("Pillow is not installed: image sizes were not checked")
        for frame in with_images:
            path = root / frame["image"]["path"]
            if not path.is_file():
                missing_files += 1
                continue
            total_bytes += path.stat().st_size
            mount = episode["calibration"]["mounts"][frame["mount_id"]]
            want = (int(round(mount["width_px"] * scale)), int(round(mount["height_px"] * scale)))
            if (frame["image"]["width_px"], frame["image"]["height_px"]) != want:
                wrong_size += 1
            elif Image is not None and frame["seq"] % 25 == 0:
                with Image.open(path) as image:
                    if image.size != want:
                        wrong_size += 1
            if hash_images and hashlib.sha256(path.read_bytes()).hexdigest() != frame["image"]["sha256"]:
                problems.append(f"seq {frame['seq']}: image does not match its recorded checksum")
    if missing_files:
        problems.append(f"{missing_files} image file(s) are missing")
    if wrong_size:
        problems.append(f"{wrong_size} image(s) do not have the calibrated size")
    if not with_images:
        warnings.append("this episode has no images (" + str((doc.get("image_renderer") or {}).get("reason")) + ")")
    # which labels are really there
    availability: Dict[str, int] = {}
    static: List[str] = []
    for group in ("measured", "commanded"):
        keys = sorted({k for f in frames for k in (f.get(group) or {})})
        for key in keys:
            values = [f[group].get(key) for f in frames if f["mount_id"] == (mounts[0] if mounts else f["mount_id"])]
            present = [v for v in values if v is not None]
            availability[f"{group}.{key}"] = len(present)
            if len(present) > 5 and all(v == present[0] for v in present) and key not in (
                    "activity", "implement", "trailer_attachment", "trailer_source", "blocked",
                    "blocked_reason", "goal_xy_m", "moving"):
                static.append(f"{group}.{key}")
    if static:
        warnings.append("constant for the whole episode (do not use as a label): " + ", ".join(static))
    counts = doc.get("counts") or {}
    if counts.get("dropped_frames"):
        warnings.append(f"{counts['dropped_frames']} frame(s) were dropped while recording")
    return {
        "ok": not problems, "problems": problems, "warnings": warnings,
        "episode_id": doc.get("episode_id"), "backend": (doc.get("simulation_backend") or {}).get("id"),
        "renderer": (doc.get("image_renderer") or {}).get("id"),
        "control_source": (doc.get("control_source") or {}).get("id"),
        "profile": doc.get("profile"), "seed": doc.get("seed"), "tractor": doc.get("tractor_id"),
        "mounts": mounts, "frames": len(frames), "samples": len(groups),
        "synchronised_samples": complete, "rejected_samples": rejected,
        "max_sync_offset_s": round(worst, 6), "gaps": gaps,
        "dropped_frames": counts.get("dropped_frames", 0),
        "sim_seconds": doc.get("sim_seconds"), "image_bytes": total_bytes,
        "phases": [(p["name"], p.get("outcome")) for p in doc.get("phases") or []],
        "termination_reason": doc.get("termination_reason"),
        "labels_present": availability, "static_labels": static,
        "never_simulated": sorted((doc.get("not_simulated") or {}).keys()),
    }


def is_gap(ticks: int, step: int) -> bool:
    """Whether two consecutive samples are NOT one sampling period apart.

    A live renderer (Isaac Sim) hits a period give or take a tick, so up to
    5 % of the period counts as jitter (the pair carries its real ``dt_s``);
    at short periods that is none, and a missing sample is always a gap.
    """
    return abs(ticks - step) > int(0.05 * step)


def aligned_pairs(episode: Dict[str, Any], mount: Optional[str] = None) -> List[Dict[str, Any]]:
    """Observation -> the action that FOLLOWED it.

    A record's ``commanded`` block is what was applied during the interval
    that ended at its own state, so the action taken after observing sample
    ``i`` is the ``commanded`` block of sample ``i + 1`` (and the state that
    resulted is that sample's ``measured``).  The last sample has no
    successor and is left out; a pair is not formed across a gap.
    """
    doc = episode["episode"]
    mount = mount or (doc.get("mounts") or [None])[0]
    step = (doc.get("timing") or {}).get("ticks_per_sample") or 1
    rows = [f for f in episode["frames"] if f["mount_id"] == mount]
    out = []
    for now, nxt in zip(rows, rows[1:]):
        if is_gap(nxt["tick"] - now["tick"], step):
            continue
        out.append({"tick": now["tick"], "sim_time_s": now["sim_time_s"],
                    "image": (now.get("image") or {}).get("path"),
                    "observation": now["measured"], "action": nxt["commanded"],
                    "next_state": nxt["measured"], "dt_s": nxt["sim_time_s"] - now["sim_time_s"],
                    "action_available": nxt["commanded"].get("forward_speed_mps") is not None})
    return out


def split(paths: Iterable[Any], validation_fraction: float = 0.2, salt: str = "harvest"
          ) -> Dict[str, List[str]]:
    """An EPISODE-level split: a whole episode goes to one side, so frames of
    one drive never sit on both sides.  Episodes of the same scenario, profile
    and seed drive the same route whatever the engine, so they stay together.
    Decided by a hash of that identity (the episode id where there is none),
    so adding episodes later never moves an existing one."""
    out: Dict[str, List[str]] = {"train": [], "validation": []}
    for path in sorted(str(p) for p in paths):
        doc = json.loads((Path(path) / "episode.json").read_text(encoding="utf-8"))
        scenario = doc.get("scenario")
        name = scenario.get("name") if isinstance(scenario, dict) else scenario
        key = doc["episode_id"] if doc.get("seed") is None else f"{name}:{doc.get('profile')}:{doc['seed']}"
        bucket = int(hashlib.sha256(f"{salt}:{key}".encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
        out["validation" if bucket < validation_fraction else "train"].append(path)
    return out


def contact_sheet(episode: Dict[str, Any], out: Any, *, rows: int = 6,
                  pair: Sequence[str] = ("front_rgb", "rear_rgb"), thumb_width: int = 320) -> Path:
    """A grid of synchronised camera pairs, evenly spaced through the episode.
    The labels are written in a margin BESIDE the pictures, never on them."""
    from PIL import Image, ImageDraw                        # noqa: PLC0415
    doc, root = episode["episode"], episode["path"]
    mounts = [m for m in pair if m in (doc.get("mounts") or [])] or list(doc.get("mounts") or [])[:2]
    by_tick: Dict[int, Dict[str, Dict[str, Any]]] = {}
    for frame in episode["frames"]:
        if frame.get("image"):
            by_tick.setdefault(frame["sync_group"], {})[frame["mount_id"]] = frame
    ticks = sorted(t for t, group in by_tick.items() if all(m in group for m in mounts))
    if not ticks:
        raise ValueError("this episode has no complete image samples to show")
    chosen = [ticks[round(k * (len(ticks) - 1) / max(1, rows - 1))] for k in range(min(rows, len(ticks)))]
    first = by_tick[chosen[0]][mounts[0]]["image"]
    thumb_height = int(round(thumb_width * first["height_px"] / first["width_px"]))
    margin, pad, head = 330, 8, 54
    width = margin + len(mounts) * (thumb_width + pad) + pad
    height = head + len(chosen) * (thumb_height + pad) + pad
    sheet = Image.new("RGB", (width, height), (250, 250, 248))
    draw = ImageDraw.Draw(sheet)
    backend = (doc.get("simulation_backend") or {}).get("id")
    draw.text((pad, 6), f"{doc['episode_id']}  ·  backend: {backend}  ·  renderer: "
                        f"{(doc.get('image_renderer') or {}).get('id')}", fill=(20, 20, 20))
    draw.text((pad, 22), f"profile: {doc.get('profile')}  ·  seed: {doc.get('seed')}  ·  "
                         f"tractor: {doc.get('tractor_id')}  ·  simulation only", fill=(20, 20, 20))
    for k, mount in enumerate(mounts):
        draw.text((margin + k * (thumb_width + pad) + pad, 38), mount, fill=(20, 20, 20))
    for r, tick in enumerate(chosen):
        y = head + r * (thumb_height + pad)
        frame = by_tick[tick][mounts[0]]
        m, c = frame["measured"], frame["commanded"]

        def fmt(value: Any, unit: str, digits: int = 1) -> str:
            return "missing" if value is None else f"{value:.{digits}f} {unit}"

        lines = [f"t = {frame['sim_time_s']:.1f} s   tick {tick}   {frame['phase']}",
                 f"speed {fmt(m.get('speed_mps'), 'm/s', 2)}   yaw rate {fmt(m.get('yaw_rate_dps'), 'deg/s')}",
                 f"heading {fmt(m.get('heading_deg'), 'deg')}",
                 f"hitch {fmt(m.get('hitch_angle_deg'), 'deg')}  ({m.get('trailer_attachment')})",
                 f"cmd speed {fmt(c.get('forward_speed_mps'), 'm/s', 2)}",
                 f"cmd yaw rate {fmt(c.get('yaw_rate_rps'), 'rad/s', 3)}"]
        for i, text in enumerate(lines):
            draw.text((pad, y + 4 + i * 15), text, fill=(30, 30, 30))
        for k, mount in enumerate(mounts):
            with Image.open(root / by_tick[tick][mount]["image"]["path"]) as image:
                sheet.paste(image.convert("RGB").resize((thumb_width, thumb_height)),
                            (margin + k * (thumb_width + pad) + pad, y))
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out, quality=88)
    return out


__all__ = ["aligned_pairs", "contact_sheet", "load", "split", "validate"]
