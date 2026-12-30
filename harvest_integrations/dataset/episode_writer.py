"""Write an episode whose frames come from a live renderer (Isaac Sim).

The same files and field names as ``recorder.record_episode`` -- one schema,
whatever produced the pixels -- for a producer that already holds finished RGB
arrays and measured states.  Standard library plus Pillow; no Kit imports, so
it is tested without a GPU.
"""
from __future__ import annotations

import hashlib
import io
import json
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from harvest_integrations.farm import sensors

from . import SCHEMA
from .recorder import NOT_SIMULATED, UNITS, RecordingError, safe_output_dir


class EpisodeWriter:
    def __init__(self, *, out: Optional[str], mounts: Sequence[str], tractor: str, profile: str,
                 seed: int, scenario: Dict[str, Any], backend: Dict[str, Any],
                 renderer: Dict[str, Any], control_source: Dict[str, Any],
                 timing: Dict[str, Any], layout_fingerprint: Optional[str] = None,
                 sensor_cfg: Optional[Dict[str, Any]] = None, max_frames: int = 4000,
                 max_bytes: int = 512 * 1024 * 1024) -> None:
        self.episode_id = f"ep-{time.strftime('%Y%m%dT%H%M%S')}-{uuid.uuid4().hex[:8]}"
        self.session_id = f"offline-{uuid.uuid4().hex[:12]}"
        self.target = safe_output_dir(out, self.episode_id)
        self.manifest = sensors.manifest(sensor_cfg)
        for mount in mounts:
            if mount not in self.manifest["mounts"]:
                raise RecordingError(f"unknown camera mount {mount!r}")
        self.mounts, self.tractor = list(mounts), tractor
        self.max_frames, self.max_bytes = max_frames, max_bytes
        self.seq = self.bytes = self.samples = self.gaps = self.incomplete = 0
        self.phases: List[Dict[str, Any]] = []
        self._last_tick: Optional[int] = None
        self._step: Optional[int] = None
        self.started = time.time()
        self.doc = {"schema": SCHEMA, "session_id": self.session_id, "episode_id": self.episode_id,
                    "created_unix": round(self.started, 3), "simulation_only": True, "seed": seed,
                    "scenario": scenario, "profile": profile,
                    "layout_fingerprint": layout_fingerprint, "tractor_id": tractor,
                    "mounts": self.mounts, "simulation_backend": backend,
                    "image_renderer": renderer, "control_source": control_source,
                    "timing": timing, "units": UNITS, "not_simulated": NOT_SIMULATED}
        self.target.mkdir(parents=True, exist_ok=True)
        for mount in self.mounts:
            (self.target / "frames" / mount).mkdir(parents=True, exist_ok=True)
        calibration = {**self.manifest, "mounts": {m: self.manifest["mounts"][m] for m in self.mounts},
                       "order": self.mounts, "image_scale": 1.0}
        (self.target / "calibration.json").write_text(json.dumps(calibration, indent=1), encoding="utf-8")
        self._frames = open(self.target / "frames.jsonl", "w", encoding="utf-8")
        self._notes = open(self.target / "annotations.jsonl", "w", encoding="utf-8")

    @property
    def full(self) -> Optional[str]:
        if self.seq >= self.max_frames:
            return "max_frames"
        if self.bytes >= self.max_bytes:
            return "max_bytes"
        return None

    def add(self, *, tick: int, sim_time_s: float, phase: str, task_id: Optional[str],
            measured: Dict[str, Any], commanded: Dict[str, Any], images: Dict[str, Any],
            derived: Optional[Dict[str, Any]] = None, privileged: Optional[Dict[str, Any]] = None,
            state_image_offset_s: Optional[float] = None) -> bool:
        """One sample: every mount or nothing (an incomplete set is counted and
        dropped, never written as a pair)."""
        from PIL import Image                                   # noqa: PLC0415
        if any(m not in images for m in self.mounts):
            self.incomplete += 1
            return False
        if self._last_tick is not None:
            step = tick - self._last_tick
            if self._step is None:
                self._step = step
            elif abs(step - self._step) > int(0.05 * self._step):   # as reader.is_gap
                self.gaps += 1
        self._last_tick = tick
        missing = sorted([f"measured.{k}" for k, v in measured.items() if v is None]
                         + [f"commanded.{k}" for k, v in commanded.items() if v is None])
        for mount in self.mounts:
            buffer = io.BytesIO()
            Image.fromarray(images[mount]).save(buffer, format="PNG", compress_level=6)
            data = buffer.getvalue()
            path = Path("frames") / mount / f"{self.seq:06d}.png"
            (self.target / path).write_bytes(data)
            record = {"schema": SCHEMA, "session_id": self.session_id, "episode_id": self.episode_id,
                      "seq": self.seq, "tick": tick, "sim_time_s": round(sim_time_s, 6),
                      "sync_group": tick, "sync_offset_s": 0.0,
                      "state_image_offset_s": state_image_offset_s,
                      "tractor_id": self.tractor, "mount_id": mount,
                      "calibration_version": self.manifest["calibration_version"],
                      "phase": phase, "task_id": task_id, "measured": measured,
                      "commanded": commanded, "missing": missing,
                      "image": {"path": str(path), "width_px": int(images[mount].shape[1]),
                                "height_px": int(images[mount].shape[0]), "bytes": len(data),
                                "sha256": hashlib.sha256(data).hexdigest()}}
            line = json.dumps(record, separators=(",", ":")) + "\n"
            self._frames.write(line)
            self.bytes += len(data) + len(line)
            self.seq += 1
        self._notes.write(json.dumps({"tick": tick, "phase": phase, "derived": derived or {},
                                      "privileged": privileged or {}}, separators=(",", ":")) + "\n")
        self.samples += 1
        return True

    def close(self, termination: str, extra: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        self._frames.close()
        self._notes.close()
        self.doc["timing"] = {**self.doc["timing"], "ticks_per_sample": self._step or 1}
        self.doc.update({
            "phases": self.phases, "termination_reason": termination,
            "counts": {"samples": self.samples, "frames": self.seq, "dropped_frames": self.incomplete,
                       "gaps": self.gaps, "write_errors": 0},
            "bytes": self.bytes, "wall_seconds": round(time.time() - self.started, 2),
            "limits": {"max_frames": self.max_frames, "max_bytes": self.max_bytes},
            "files": {"frames": "frames.jsonl", "calibration": "calibration.json",
                      "annotations": "annotations.jsonl", "images": "frames/<mount>/<seq>.png"},
            "claims": "Simulation data. No trained or validated driver; not for use on a real vehicle.",
            **(extra or {})})
        (self.target / "episode.json").write_text(json.dumps(self.doc, indent=1), encoding="utf-8")
        return {**self.doc, "path": str(self.target)}


__all__ = ["EpisodeWriter"]
