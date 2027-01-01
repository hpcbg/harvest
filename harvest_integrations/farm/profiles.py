"""Farm profiles: a named overlay that changes the plantation AND the energy
inputs together.

A profile is a YAML file merged over the launch configuration.  The registry is
closed -- a request names a profile ID, never a path -- and ``default`` means
"the configuration this stack was launched with", so the existing
``config.yaml`` (and any ``HARVEST_CONFIG_PROFILE`` given to the launcher) stays
available unchanged.
"""
from __future__ import annotations

import copy
from pathlib import Path
from typing import Any, Dict, List, Optional

_DIR = Path(__file__).resolve().parent / "profiles"

DEFAULT_PROFILE = "default"

#: id -> (label, overlay files merged in order, summary)
REGISTRY: Dict[str, Dict[str, Any]] = {
    "pilot6_grid": {
        "label": "Pilot 6 · grid",
        "files": ["pilot6_grid.yaml"],
        "summary": "Kiwi plantation on the documented 10.5 kW grid connection. "
                   "No PV and no stationary storage.",
    },
    "pilot6_offgrid_solar": {
        "label": "Pilot 6 · off-grid solar",
        "files": ["pilot6_grid.yaml", "pilot6_offgrid_solar.yaml"],
        "summary": "The same plantation with no grid: a PV array supplies tractor "
                   "charging and irrigation. Unmet demand is reported.",
    },
    "pilot6_agrivoltaics": {
        "label": "Pilot 6 · agrivoltaics study",
        "files": ["pilot6_grid.yaml", "pilot6_agrivoltaics.yaml"],
        "summary": "Study scenario: elevated panels over selected rows. "
                   "Crop effects and savings are not modelled.",
        "study": True,
    },
    DEFAULT_PROFILE: {
        "label": "Launch configuration",
        "files": [],
        "summary": "config.yaml as this stack was launched (with config.local.yaml "
                   "and any HARVEST_CONFIG_PROFILE).",
    },
    # The launch configuration with farm tracks drawn across its vine rows.  An
    # option of its own, so that "default" stays exactly what was launched.
    "default_cross_tracks": {
        "label": "Launch configuration · cross-tracks study",
        "files": ["default_cross_tracks.yaml"],
        "summary": "Study layout: the launch farm with two 10 m cross-tracks through "
                   "the vine rows. 2.3 % of the row length is given up on the shipped farm.",
        "study": True,
    },
}

#: What "Start simulation" uses when nobody chose.
PREFERRED_PROFILE = "pilot6_grid"


def known(profile_id: Any) -> bool:
    return isinstance(profile_id, str) and profile_id in REGISTRY


def listing() -> List[Dict[str, Any]]:
    return [{"id": pid, "label": meta["label"], "summary": meta["summary"],
             "study": bool(meta.get("study", False))}
            for pid, meta in REGISTRY.items()]


def merge(base: Dict[str, Any], overlay: Dict[str, Any]) -> Dict[str, Any]:
    out = copy.deepcopy(base)
    for key, value in (overlay or {}).items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def overlay(profile_id: str) -> Dict[str, Any]:
    """The merged overlay of a profile (empty for ``default``)."""
    if not known(profile_id):
        raise KeyError(profile_id)
    import yaml                                             # noqa: PLC0415
    merged: Dict[str, Any] = {}
    for name in REGISTRY[profile_id]["files"]:
        with open(_DIR / name, "r", encoding="utf-8") as handle:
            merged = merge(merged, yaml.safe_load(handle) or {})
    return merged


def apply(cfg: Dict[str, Any], profile_id: Optional[str]) -> Dict[str, Any]:
    """``cfg`` with a profile merged over it.  Lists are replaced, not appended."""
    profile_id = profile_id or DEFAULT_PROFILE
    if profile_id == DEFAULT_PROFILE:
        out = copy.deepcopy(cfg)
        farm = out.setdefault("farm", {})
        if not isinstance(farm.get("profile"), dict):
            farm["profile"] = {"id": DEFAULT_PROFILE,
                               "label": REGISTRY[DEFAULT_PROFILE]["label"],
                               "summary": REGISTRY[DEFAULT_PROFILE]["summary"]}
        return out
    return merge(cfg, overlay(profile_id))


__all__ = ["DEFAULT_PROFILE", "PREFERRED_PROFILE", "REGISTRY", "apply", "known",
           "listing", "overlay"]
