"""The configuration of Orion-LD's DDS module, generated from the manifest.

    python -m harvest_integrations.dds generate --output <file> [--domain 42]
    python -m harvest_integrations.dds generate --check
    python -m harvest_integrations.dds show

Generated before the broker starts (the ``dds-mapping`` service in
docker-compose.yml), so that the DDS domain is the ``ROS_DOMAIN_ID`` this stack
really uses and the fleet is the one its configuration really has.

Adapted from HARMONY's ``fiware_bridge/dds/generate_config.py`` and WISEPACK's
version of it (see NOTICE.md).  From them: the shape of the document, the rule
that ROS 2 ``/a/b`` is ``rt/a/b``, the list of messages that can be bridged, the
reserved ``status``, and that a topic which cannot be bridged is an error and
not a warning.  Different here: the topics come from ``manifest.py`` and are
expanded for the fleet; the domain has no default of its own; and an
``allowlist`` keeps the broker away from every topic that is not mapped --
without it Orion-LD subscribes to the whole ROS 2 graph, camera images
included, and files what it finds under ``urn:ngsi-ld:dds:default``.
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

from . import manifest
from .manifest import Fleet, Mapped

REPO = Path(__file__).resolve().parents[2]
#: Domains above 101 meet the ports Linux hands out by itself.
DOMAINS = range(0, 233)

_TOPIC = re.compile(r"/[A-Za-z_][A-Za-z0-9_]*(/[A-Za-z_][A-Za-z0-9_]*)*")
_ENTITY = re.compile(r"urn:ngsi-ld:[A-Za-z][A-Za-z0-9]*:[A-Za-z0-9_.\-]{1,120}")
_ATTRIBUTE = re.compile(r"[A-Za-z][A-Za-z0-9]{0,60}")


class MappingError(ValueError):
    """The mapping would lose or mix up data; the message lists every reason."""

    def __init__(self, problems: List[str]):
        super().__init__("; ".join(problems))
        self.problems = problems


def problems_of(rows: Iterable[Mapped]) -> List[str]:
    """Everything that would make the broker drop a topic or mix two of them."""
    out: List[str] = []
    topics: Dict[str, str] = {}
    attributes: Dict[Tuple[str, str], str] = {}
    sizes: Dict[str, int] = {}
    for row in rows:
        entry, target = row.entry, (row.entity_id, row.entry.attribute)
        if entry.message not in manifest.MESSAGES:
            out.append(f"{row.topic}: {entry.message} cannot be bridged to an attribute")
        # By the name as it is written in the manifest: a tractor may be called
        # anything, a topic of ours may not be a picture's.
        stream = sorted(manifest.SENSOR_STREAM_PARTS & set(entry.name.split("/")))
        if stream:
            out.append(f"{row.topic}: '{stream[0]}' names a raw sensor stream; pictures and "
                       "other sensor data stay on ROS 2 and are never mapped to the broker")
        if not _TOPIC.fullmatch(row.topic):
            out.append(f"{row.topic}: not a ROS 2 topic name")
        elif row.topic.rsplit("/", 1)[-1] == manifest.RESERVED_LEAF:
            out.append(f"{row.topic}: Orion-LD never bridges a topic that ends in "
                       f"'{manifest.RESERVED_LEAF}'; rename it")
        if not _ENTITY.fullmatch(row.entity_id) or not _ATTRIBUTE.fullmatch(entry.attribute):
            out.append(f"{row.topic}: {row.entity_id}.{entry.attribute} is no usable NGSI-LD name")
        if row.topic in topics:
            out.append(f"{row.topic}: mapped twice ({topics[row.topic]} and {row.entity_id})")
        if target in attributes:
            out.append(f"{row.entity_id}.{entry.attribute}: two writers, "
                       f"{attributes[target]} and {row.topic}")
        topics[row.topic], attributes[target] = row.entity_id, row.topic
        texts = manifest.MAX_TEXT if entry.message == manifest.STRING else 0
        sizes[row.entity_id] = sizes.get(row.entity_id, 0) + texts + manifest.ATTRIBUTE_OVERHEAD
    out.extend(f"{entity}: its attributes can add up to {size} bytes, and the broker dies when it "
               f"notifies more than {manifest.MAX_ENTITY}; give some an entity of their own"
               for entity, size in sizes.items() if size > manifest.MAX_ENTITY)
    return out


def topics_of(fleet: Fleet, *, sandbox: bool = False) -> Dict[str, Dict[str, str]]:
    """The ``ngsild.topics`` part, which the broker also returns on request."""
    rows = manifest.expand(fleet, sandbox=sandbox)
    found = problems_of(rows)
    if found:
        raise MappingError(found)
    return {row.dds_name: {"entityType": row.entry.entity_type, "entityId": row.entity_id,
                           "attribute": row.entry.attribute} for row in rows}


def document(domain: int, fleet: Fleet, *, sandbox: bool = False) -> Dict[str, Any]:
    if domain not in DOMAINS:
        raise MappingError([f"ROS_DOMAIN_ID {domain}: must be between 0 and {DOMAINS[-1]}"])
    topics = topics_of(fleet, sandbox=sandbox)
    return {"dds": {
        "ddsmodule": {"dds": {"domain": domain, "transport": "udp",
                              "allowlist": [{"name": name} for name in topics]}},
        "ngsild": {"topics": topics}}}


def digest(topics: Dict[str, Dict[str, str]]) -> str:
    """Two mappings are the same when these are."""
    return hashlib.sha256(json.dumps(topics, sort_keys=True).encode()).hexdigest()[:16]


# --------------------------------------------------------------------------- #
#  This installation's fleet
# --------------------------------------------------------------------------- #
def installed_fleet(repo: Path = REPO, profile: Optional[str] = None) -> Fleet:
    """Every tractor and charger any selectable farm of this checkout has.

    ``profile``: the launch overlay (``HARVEST_CONFIG_PROFILE``).  The device
    simulator reads config.yaml without config.local.yaml, the server with it;
    both fleets are covered.
    """
    import yaml                                                # noqa: PLC0415

    from ..farm import profiles                                # noqa: PLC0415

    def read(path: Path) -> Dict[str, Any]:
        return (yaml.safe_load(path.read_text(encoding="utf-8")) or {}) if path.exists() else {}
    base = read(repo / "config.yaml")
    configs = [base, _merged(base, read(repo / "config.local.yaml"))]
    if profile:
        path = Path(profile) if Path(profile).is_absolute() else repo / profile
        if not path.exists():
            raise MappingError([f"HARVEST_CONFIG_PROFILE={profile}: no such file"])
        configs += [_merged(config, read(path)) for config in configs]
    fleet = Fleet()
    for config in configs:
        for name in profiles.REGISTRY:
            fleet = fleet + manifest.fleet_of(profiles.apply(config, name))
    return fleet


def _merged(base: Dict[str, Any], over: Dict[str, Any]) -> Dict[str, Any]:
    out = dict(base)
    for key, value in over.items():
        out[key] = _merged(out[key], value) if isinstance(value, dict) \
            and isinstance(out.get(key), dict) else value
    return out


__all__ = ["DOMAINS", "MappingError", "REPO", "digest", "document", "installed_fleet",
           "problems_of", "topics_of"]
