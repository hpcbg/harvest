"""
Operational diagnostics for the HARVEST integration stack.

Feeds the dashboard's Diagnostics view (``GET /api/diagnostics``) and hosts
the cross-protocol demonstration (``POST /api/diagnostics/demo``).

Design rules, adapted from WISEPACK's diagnostics page:

* **read-only and allowlisted** — the collector reports a fixed set of
  services and per-device rows; no environment dumps, no Docker socket, no
  arbitrary shell commands;
* **honest states** — every component is one of ``healthy`` / ``simulated`` /
  ``inactive`` (optional, not started) / ``failed`` (expected but not
  answering) / ``unknown``.  Deliberate simulation must never read as a
  failure, and an optional service that was never started must never read as
  an error;
* **no protocol logic upstream** — the demo drives the fleet exclusively
  through the generic ``FleetInterface`` commands; which wire protocol serves
  which device is *reported* from the device diagnostics, never assumed.

Service reachability probes use short timeouts and a small TTL cache so the
dashboard's periodic polling stays cheap.
"""
from __future__ import annotations

import json
import os
import socket
import threading
import time
import urllib.error
import urllib.request
from functools import lru_cache
from typing import Any, Callable, Dict, List, Optional

from harvest_control.interface import Command

from . import activity, ros_health, sensor_streams
from .analytics import http as analytics_http
from .dds import health as dds_health, mapping
from .fiware.client import ContextBrokerClient

# Component states (the vocabulary the UI colour-codes).
HEALTHY = "healthy"
SIMULATED = "simulated"
INACTIVE = "inactive"     # optional component, not started — not an error
FAILED = "failed"         # expected/configured but not answering
UNKNOWN = "unknown"

_STARTED_AT = time.time()
_PROBE_TTL_S = 2.5


# --------------------------------------------------------------------------- #
#  Client heartbeats (daemons announce themselves via X-Harvest-Client)
# --------------------------------------------------------------------------- #
class ClientRegistry:
    """Last-seen timestamps of the API's clients (fiware-sync, ros2-bridge,
    isaac-bridge ...), plus an optional status document per client.

    The daemons already poll the fleet API; tagging their requests with an
    ``X-Harvest-Client`` header turns that existing traffic into a liveness
    signal — no extra heartbeat endpoint needed.  Clients with richer state
    (the Isaac bridge) additionally push a status blob to
    ``POST /api/integrations/status``; the registry only stores and ages it —
    interpretation stays in :func:`collect`, so no integration-specific logic
    leaks into server.py.
    """

    def __init__(self) -> None:
        self._seen: Dict[str, float] = {}
        self._status: Dict[str, tuple[float, Any]] = {}
        self._lock = threading.Lock()

    def mark(self, label: Optional[str]) -> None:
        if label:
            with self._lock:
                self._seen[str(label)] = time.time()

    def age_s(self, label: str) -> Optional[float]:
        with self._lock:
            ts = self._seen.get(label)
        return None if ts is None else max(0.0, time.time() - ts)

    def report(self, label: str, status: Any) -> None:
        """Store a client's pushed status document (and mark it seen)."""
        now = time.time()
        with self._lock:
            self._seen[str(label)] = now
            self._status[str(label)] = (now, status)

    def latest(self, label: str) -> Optional[Dict[str, Any]]:
        """The freshest status document for ``label`` with its age, or None."""
        with self._lock:
            hit = self._status.get(label)
        if hit is None:
            return None
        return {"age_s": max(0.0, time.time() - hit[0]), "status": hit[1]}

    def statuses(self) -> Dict[str, Any]:
        """All pushed statuses (for ``GET /api/integrations/status``)."""
        with self._lock:
            labels = list(self._status)
        return {label: self.latest(label) for label in labels}


# --------------------------------------------------------------------------- #
#  Probes (cached)
# --------------------------------------------------------------------------- #
class _TtlCache:
    def __init__(self, ttl_s: float = _PROBE_TTL_S):
        self.ttl_s = ttl_s
        self._data: Dict[str, tuple[float, Any]] = {}
        self._lock = threading.Lock()

    def get(self, key: str, producer: Callable[[], Any]) -> Any:
        now = time.time()
        with self._lock:
            hit = self._data.get(key)
            if hit and now - hit[0] < self.ttl_s:
                return hit[1]
        value = producer()
        with self._lock:
            self._data[key] = (now, value)
        return value


_cache = _TtlCache()


def _http_get_json(url: str, timeout: float = 1.5) -> Optional[Any]:
    try:
        with urllib.request.urlopen(url, timeout=timeout) as resp:
            body = resp.read().decode("utf-8", "replace")
            return json.loads(body) if body.strip() else {}
    except Exception:
        return None


def _tcp_alive(host: str, port: int, timeout: float = 1.0) -> bool:
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


def orion_url() -> str:
    return os.environ.get("ORION_URL", "http://127.0.0.1:1026").rstrip("/")


def _mongo_target() -> tuple[str, int]:
    raw = os.environ.get("HARVEST_MONGO_HOST", "127.0.0.1:27017")
    host, _, port = raw.partition(":")
    return host or "127.0.0.1", int(port or 27017)


def _probe_orion() -> Optional[Dict[str, Any]]:
    return _cache.get("orion", lambda: _http_get_json(f"{orion_url()}/version"))


def _probe_mongo() -> bool:
    host, port = _mongo_target()
    return _cache.get("mongo", lambda: _tcp_alive(host, port))


def _probe_entities() -> Optional[Dict[str, Any]]:
    """Entity counts + freshness/sync info from the broker (one cached pass)."""
    def produce():
        base = orion_url()
        counts: Dict[str, int] = {}
        for etype in ("ElectricTractor", "ChargingStation", "EnergyConsumer",
                      "FarmEnergySystem", "TractorTelemetry"):
            rows = _http_get_json(
                f"{base}/ngsi-ld/v1/entities?type={etype}&limit=100&options=keyValues")
            if rows is None:
                return None
            counts[etype] = len(rows)
        grid = _http_get_json(
            f"{base}/ngsi-ld/v1/entities/urn:ngsi-ld:FarmEnergySystem:main")
        observed = None
        if isinstance(grid, dict):
            observed = (grid.get("gridDrawKw") or {}).get("observedAt")
        command = _http_get_json(
            f"{base}/ngsi-ld/v1/entities/urn:ngsi-ld:FarmCommand:main?options=keyValues")
        return {
            "counts": counts,
            "grid_observed_at": observed,
            "last_nonce": (command or {}).get("lastNonce") or "",
        }
    return _cache.get("entities", produce)


#: Kept between two looks: the broker does not say how old a plain value is.
_dds_memory = dds_health.Memory()


@lru_cache(maxsize=1)
def _dds_topics() -> Dict[str, Any]:
    """The mapping this configuration needs; it cannot change while we run."""
    return mapping.topics_of(
        mapping.installed_fleet(profile=os.environ.get("HARVEST_CONFIG_PROFILE") or None),
        sandbox=os.environ.get("HARVEST_DDS_SANDBOX") == "1")


def _probe_dds(wanted: Optional[bool], stopped_unix: Optional[float] = None) -> Dict[str, Any]:
    """From ROS 2 over DDS into the broker and the history, link by link.  Read
    from the broker and the history themselves, never from the publisher."""
    def produce():
        try:
            topics = _dds_topics()
        except (mapping.MappingError, OSError) as exc:
            return {"schema": dds_health.SCHEMA, "state": "mapping_differs", "links": [],
                    "topics": [], "message": f"No topic mapping for this configuration: {exc}",
                    "next_action": None, "newest_ms": None, "digest": None, "recorder": None,
                    "behind": [], "concerns": []}
        status, history = analytics_http.answer(analytics_http.PREFIX + "health", {})
        recorder = (history.get("collector") or {}).get("dds") if status == 200 else None
        return dds_health.document(ContextBrokerClient(orion_url(), timeout_s=1.5), topics,
                                   wanted=wanted, recorder=recorder, memory=_dds_memory,
                                   stopped_ms=stopped_unix and int(stopped_unix * 1000))
    return _cache.get(f"dds:{wanted}:{stopped_unix}", produce)


def _observed_age_s(observed_at: Optional[str]) -> Optional[float]:
    if not observed_at:
        return None
    try:
        import datetime as dt
        ts = dt.datetime.fromisoformat(observed_at.replace("Z", "+00:00"))
        return max(0.0, dt.datetime.now(dt.timezone.utc).timestamp() - ts.timestamp())
    except ValueError:
        return None


# --------------------------------------------------------------------------- #
#  The collector
# --------------------------------------------------------------------------- #
#: The state of the ROS 2 integration (ros_health.STATES) in this page's words.
_ROS_ROW = {"delivering": HEALTHY, "waiting": HEALTHY, "starting": UNKNOWN, "unverified": UNKNOWN,
            "disabled": INACTIVE, "unavailable": INACTIVE,
            "failed": FAILED, "silent": FAILED, "interrupted": FAILED}
#: And that of the way from ROS 2 into the broker (dds/health.py).
_DDS_ROW = {"recorded": HEALTHY, "arriving": HEALTHY, "off": INACTIVE,
            "broker_unreachable": INACTIVE, "dds_not_enabled": INACTIVE, "no_sample": UNKNOWN,
            "mapping_differs": FAILED, "no_type_information": FAILED, "stale": FAILED,
            # Stored, but not all of it or not as it should be: no other word of
            # this page says "look at it", and its text says what exactly.
            "not_recorded": FAILED, "degraded": FAILED}


def collect(runtime, clients: ClientRegistry, tasks: Any = None,
            ros: Optional[Dict[str, Any]] = None,
            simulator: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Build the full diagnostics document.

    ``runtime`` is the live :class:`FleetRuntime` (may be ``None`` when
    harvest_integrations could not be created — reported, not raised).
    ``tasks`` is the optional :class:`~harvest_integrations.tasks.LiveTaskService`;
    absent, the farm-tasks row says so rather than disappearing.  ``ros`` is
    :func:`harvest_integrations.ros_health.document` with the controller's
    account; without it, what the bridges themselves report.  ``simulator`` is
    the controller's status: it knows a stopped simulator from a lost one.
    """
    now = time.time()
    ros = ros_health.document(clients) if ros is None else ros
    services: List[Dict[str, Any]] = []

    def svc(name: str, state: str, detail: str, **extra: Any) -> None:
        services.append({"name": name, "state": state, "detail": detail, **extra})

    # HARVEST API — if this code runs, the server is answering.
    svc("HARVEST API", HEALTHY,
        f"server.py up {int(now - _STARTED_AT)}s, endpoints /simulate /api/roi /api/fleet/*")

    # Fleet backend + devices.
    devices: List[Dict[str, Any]] = []
    batteries = None
    if runtime is None:
        svc("Fleet backend", FAILED, "FleetRuntime could not be created")
    else:
        status = runtime.status()
        try:
            snapshot = runtime.snapshot()          # refresh device health
            devices = runtime.device_diagnostics()
            batteries = _battery_row(status, snapshot)
        except Exception as exc:
            svc("Fleet backend", FAILED, f"snapshot failed: {exc}")
            devices = []
        else:
            # Real-telemetry rows are inbound data, not field devices: they
            # must never count as unreachable devices or as a protocol adapter.
            field_devices = [d for d in devices if d.get("layer") != "telemetry"]
            if status["backend"] == "devices":
                unreachable = [d["id"] for d in field_devices if d["reachable"] is False]
                if unreachable:
                    svc("Fleet backend", FAILED,
                        f"devices backend — unreachable: {', '.join(unreachable[:6])}",
                        backend="devices")
                else:
                    svc("Fleet backend", HEALTHY,
                        f"devices backend — {len(field_devices)} endpoints via Modbus/OPC-UA",
                        backend="devices")
            else:
                svc("Fleet backend", SIMULATED,
                    f"reference simulation, {status['sim_minutes_per_s']:g} sim-min/s "
                    "(switch with HARVEST_FLEET_BACKEND=devices)",
                    backend=status["backend"])

    # Farm simulator / field devices: summarised from the device rows.
    if runtime is not None and runtime.status()["backend"] == "devices":
        by_proto: Dict[str, List[Dict[str, Any]]] = {}
        for d in devices:
            if d.get("layer") == "telemetry":
                continue        # reported by the "Real telemetry" row, not as an adapter
            by_proto.setdefault(d["protocol"], []).append(d)
        for proto, rows in sorted(by_proto.items()):
            ok = sum(1 for r in rows if r["reachable"])
            label = {"modbus": "Modbus adapter", "opcua": "OPC-UA adapter"}.get(
                proto, f"{proto} adapter")
            state = HEALTHY if ok == len(rows) else (FAILED if ok == 0 else FAILED)
            svc(label, state,
                f"{ok}/{len(rows)} devices answering ({rows[0]['endpoint']})")
    else:
        svc("Modbus adapter", INACTIVE,
            "not in use — sim backend (start with ./run_harvest_dashboard.sh devices)")
        svc("OPC-UA adapter", INACTIVE,
            "not in use — sim backend (start with ./run_harvest_dashboard.sh devices)")

    # Do the simulated tractors learn what they did, and does their energy add up?
    if batteries is not None:
        name, state, detail, extra = batteries
        _name_calibration(tasks, snapshot, extra)
        svc(name, state, detail, **extra)

    # FIWARE: broker, datastore, sync daemon.
    version = _probe_orion()
    entities = _probe_entities() if version is not None else None
    if version is None:
        svc("Orion-LD broker", INACTIVE,
            f"not reachable at {orion_url()} — optional "
            "(start with ./run_harvest_dashboard.sh fiware)")
    else:
        counts = (entities or {}).get("counts", {})
        svc("Orion-LD broker", HEALTHY,
            f"NGSI-LD {version.get('orionld version', '?')} — "
            f"{sum(counts.values())} mirrored entities", counts=counts)
    svc("MongoDB", HEALTHY if _probe_mongo() else INACTIVE,
        "broker datastore answering" if _probe_mongo()
        else f"not reachable at {':'.join(map(str, _mongo_target()))} — optional")

    sync_age = clients.age_s("fiware-sync")
    mirror_age = _observed_age_s((entities or {}).get("grid_observed_at"))
    if sync_age is None or sync_age > 120.0:   # long-stopped optional != error
        svc("FIWARE sync", INACTIVE if version is None else FAILED,
            "daemon not seen — optional" if version is None
            else "broker is up but the sync daemon is not polling this API")
    else:
        fresh = sync_age < 15.0
        detail = f"last poll {sync_age:.0f}s ago"
        if mirror_age is not None:
            detail += f", broker mirror age {mirror_age:.0f}s"
        if (entities or {}).get("last_nonce"):
            detail += f", last command nonce {entities['last_nonce']}"
        svc("FIWARE sync", HEALTHY if fresh else FAILED,
            detail if fresh else f"stale — {detail}")

    # ROS 2: optional for the CPU engines, required by Isaac Sim.  Healthy only
    # when a subscriber of its own receives the messages (ros_health.py); a
    # bridge that merely polls this API has shown no such thing.
    svc("ROS 2 bridge", _ROS_ROW[ros["state"]],
        " ".join(filter(None, (ros["message"], ros["next_action"]))), ros_state=ros["state"])

    # From there into FIWARE: Orion-LD takes part in DDS itself.  What counts is
    # what stands in the broker and in the history, not what was sent.
    dds = _probe_dds(ros["expected"] if ros["supported"] or ros["expected"] else None,
                     ros.get("stopped_unix"))
    svc("ROS 2 to FIWARE over DDS", _DDS_ROW[dds["state"]],
        " ".join(filter(None, (dds["message"], dds["next_action"]))), dds_state=dds["state"])

    # Isaac Sim: optional physical/3D simulation layer.  The isaac-bridge
    # pushes its status (bridge + simulator view) to
    # POST /api/integrations/status; every state below must stay honest:
    # a deliberately-not-started or stopped simulator is INACTIVE, a stand-in
    # is SIMULATED, only a lost connection is FAILED.
    name, state, detail, extra = _isaac_row(clients, bool(ros["supported"]), simulator)
    svc(name, state, detail, **extra)

    # Farm tasks: HARVEST's own work schedule, and which layer is executing it.
    name, state, detail, extra = _tasks_row(tasks)
    svc(name, state, detail, **extra)

    # Real ZETRABOT telemetry: the inbound data source (CSV replay today, AWS
    # later).  Never "simulated": a replay is REAL data on its original
    # timeline, and the row says so, with the source type and the mission.
    telemetry_doc = _telemetry_document(runtime)
    name, state, detail, extra = _telemetry_row(telemetry_doc)
    svc(name, state, detail, **extra)

    return {
        "ts": now,
        "services": services,
        "devices": devices,
        "fleet": runtime.status() if runtime is not None else None,
        "demo": DEMO.status(),
        "telemetry": telemetry_doc,
        "ros": ros,
        "dds": dds,
    }


def _telemetry_document(runtime) -> Dict[str, Any]:
    if runtime is None:
        return {"state": "inactive", "tractors": [], "error": "", "source": None}
    try:
        return runtime.telemetry_document()
    except Exception as exc:                                       # noqa: BLE001
        return {"state": "failed", "tractors": [], "source": None,
                "error": f"telemetry document failed: {exc}"}


def _fmt(value: Any, unit: str = "", nd: int = 2) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, (int, float)):
        return f"{value:.{nd}f}{unit}"
    return f"{value}{unit}"


def _telemetry_row(doc: Dict[str, Any]) -> tuple[str, str, str, Dict[str, Any]]:
    """The 'Real telemetry' service row: (name, state, detail, extras).

    inactive: no source configured (optional, with the launcher command);
    failed: configured but not delivering (bad file, AWS scaffold, replay
    error); healthy: records flowing (replay running or finished, or live
    and fresh).  A finished replay stays healthy -- the data was real and was
    delivered in full -- and the detail says it has ended.
    """
    name = "Real telemetry"
    state = doc.get("state")
    source = doc.get("source") or {}
    kind = source.get("kind") or "?"
    if state == "inactive":
        return (name, INACTIVE,
                "no real telemetry source — optional (replay the ZETRABOT mission with "
                "./run_harvest_dashboard.sh replay --file telemetry/telemetria_mision_63.csv "
                "--speed 20)", {})
    if state == "failed" or doc.get("error"):
        return (name, FAILED, f"telemetry source {kind}: {doc.get('error') or 'failed'}",
                {"telemetry": {"source": kind}})

    replay = doc.get("replay") or {}
    mode = doc.get("mode") or "?"
    tractors = doc.get("tractors") or []
    facts: List[str] = []
    for t in tractors:
        facts.append(f"tractor {t.get('harvest_id')} (ZETRABOT id {t.get('tractor_id')}), "
                     f"mission {t.get('mission_id') or '?'}, source {t.get('source')}")
        facts.append(f"  latest telemetry {t.get('timestamp') or 'n/a'}, "
                     f"{t.get('messages', 0)} messages")
        facts.append(f"  SOC {_fmt(t.get('soc_pct'), ' %', 1)}  "
                     f"{_fmt(t.get('battery_voltage_v'), ' V', 1)} / "
                     f"{_fmt(t.get('battery_current_a'), ' A', 1)}  "
                     f"power {_fmt(t.get('battery_power_kw'), ' kW')} (derived)")
        facts.append(f"  discharged {_fmt(t.get('discharged_energy_kwh'), ' kWh')} "
                     f"(session {_fmt(t.get('discharged_energy_session_kwh'), ' kWh')})")
        facts.append(f"  battery {_fmt(t.get('battery_temp_c'), ' °C', 0)}, "
                     f"oil {_fmt(t.get('oil_temp_c'), ' °C', 0)}, motors "
                     + ", ".join(f"{k} {_fmt(v, '°C', 0)}" for k, v in sorted((t.get('motor_temp_c') or {}).items())))
        facts.append(f"  PTO {_fmt(t.get('pto_active'))} {_fmt(t.get('pto_speed_rpm'), ' rpm', 0)}, "
                     f"drive {_fmt(t.get('drive_active'))}, speed {_fmt(t.get('speed_kmh'), ' km/h', 1)}")
    if mode == "replay":
        pos = replay.get("position") or "—"
        rstate = replay.get("state") or "?"
        detail = (f"{kind} — replay {rstate}, {replay.get('progress_pct', 0):.1f}% "
                  f"({replay.get('index', 0)}/{replay.get('total', 0)} messages) at "
                  f"{replay.get('speed', 1)}x, position {pos}")
        if replay.get("gaps_compressed"):
            detail += f", {replay['gaps_compressed']} idle gaps compressed"
        if rstate == "failed":
            return (name, FAILED, detail + f" — {replay.get('error')}", {"facts": facts})
        if rstate == "pending" or (rstate == "running" and not tractors):
            return (name, HEALTHY, detail + " — waiting for the first message", {"facts": facts})
        return (name, HEALTHY, detail, {"facts": facts, "telemetry": {"source": kind, "mode": mode}})
    # live
    if not tractors:
        return (name, FAILED, f"{kind} — live source connected but no records received yet",
                {"facts": facts})
    stale = [t["harvest_id"] for t in tractors if not t.get("available")]
    if stale:
        return (name, FAILED, f"{kind} — live, but no fresh data for {', '.join(stale)}",
                {"facts": facts})
    return (name, HEALTHY, f"{kind} — live, {len(tractors)} tractor(s) reporting",
            {"facts": facts, "telemetry": {"source": kind, "mode": mode}})


def _isaac_row(clients: ClientRegistry, from_page: bool = False,
               controller: Optional[Dict[str, Any]] = None
               ) -> tuple[str, str, str, Dict[str, Any]]:
    """The Isaac Sim service row: (name, state, detail, extras).

    ``from_page``: this launch can start the simulator from the dashboard, so
    nobody is sent to the command line.  ``controller``: its status, if there is
    one: a simulator that is gone was stopped, or has failed, and it knows which.

    Distinguishes: never enabled (INACTIVE/optional), bridge up but waiting
    for a simulator (INACTIVE with instructions), stand-in connected
    (SIMULATED), Isaac connected (HEALTHY), and connection lost or simulator
    error (FAILED).
    """
    name = "Isaac Sim"
    info = clients.latest("isaac-bridge")
    status = info["status"] if info and isinstance(info["status"], dict) else {}
    sim = status.get("simulator") or {}
    gone = info is None or info["age_s"] > 20.0 or not sim.get("connected")
    stopped = False
    if controller and gone and sim.get("kind") != "stub":
        process = controller.get("process")
        if process == "failed" and controller.get("engine") == "isaac":
            return (name, FAILED, " ".join(filter(None, (
                controller.get("message"), controller.get("next_action"))))
                or "Isaac Sim has stopped with an error", {})
        stopped = process in ("stopped", "failed") or controller.get("engine") != "isaac"
    if info is None or info["age_s"] > 120.0 or stopped:
        return (name, INACTIVE, "not running — optional " + (
                "(choose Isaac Sim in Live Farm, then Start simulation)" if from_page else
                "(start with ./run_harvest_dashboard.sh isaac, or isaac-demo for the "
                "GPU-free stand-in)"), {})
    if info["age_s"] > 20.0:
        return (name, FAILED,
                f"isaac bridge was running but silent for {info['age_s']:.0f}s",
                {})

    extra: Dict[str, Any] = {"simulator": sim}
    if not sim.get("connected"):
        if sim.get("ever_connected"):
            age = sim.get("telemetry_age_s")
            return (name, FAILED,
                    "simulator connection lost — last telemetry "
                    f"{age:.0f}s ago" if isinstance(age, (int, float))
                    else "simulator connection lost", extra)
        return (name, INACTIVE, "bridge running, waiting for a simulator — " + (
                "choose Isaac Sim in Live Farm, then Start simulation" if from_page else
                "start Isaac Sim with ./scripts/run_isaac_sim.sh, or use isaac-demo for the "
                "GPU-free stand-in"), extra)

    kind = str(sim.get("kind") or "?")
    detail = (f"{kind} connected — sim state {sim.get('state', '?')}, "
              f"{sim.get('entities_synced', 0)} entities synced, "
              f"telemetry {sim.get('telemetry_age_s', 0):.0f}s ago")
    if not sim.get("scene_acknowledged"):
        detail += ", scene not yet acknowledged"
    extra["facts"] = _isaac_facts(sim, status.get("ros") or {})
    if sim.get("state") == "error":
        return (name, FAILED, f"{kind} reported an error — {detail}", extra)
    # A stand-in must read as deliberate simulation, never as a live Isaac.
    return (name, SIMULATED if kind == "stub" else HEALTHY, detail, extra)


def _tasks_row(service: Any) -> tuple[str, str, str, Dict[str, Any]]:
    """The farm-tasks row: what work exists, who has it, who is executing it.

    HEALTHY when HARVEST's scheduler is running the task layer.  The row states
    plainly whether execution is driven by the PHYSICAL simulator (Isaac has the
    tractor at the work zone and is reporting progress) or by HARVEST's own clock
    (no simulator connected) — the same honesty rule as everywhere else here: a
    clock-driven task must not read as a physically executed one.
    """
    name = "Farm tasks"
    if service is None:
        return (name, INACTIVE,
                "task service not running — optional (needs the simulation "
                "module; see harvest_integrations/tasks.py)", {})
    try:
        document = service.document()
        lines = service.summary_lines()
    except Exception as exc:                                   # noqa: BLE001
        return (name, FAILED, f"task service error: {exc}", {})

    counts = document.get("counts") or {}
    execution = str(document.get("execution") or "?")
    detail = (f"{document.get('clock', '?')} — "
              + ", ".join(f"{counts.get(k, 0)} {k}"
                          for k in ("active", "assigned", "pending",
                                    "completed", "deferred", "missed"))
              + f"; executed by {execution}")
    facts = [f"scheduler: {document.get('scheduler', '?')} — HARVEST decides "
             "assignment, priorities and completion"]
    if execution == "physical":
        facts.append(f"execution: physical, reported by "
                     f"{document.get('physical_source') or 'the simulator'}")
    elif execution == "held":
        facts.append("execution: waiting - the farm day starts when the "
                     "simulator is started from Live Farm")
    else:
        facts.append("execution: HARVEST's clock (no simulator reporting "
                     "physical progress)")
    facts.extend(lines)
    if document.get("last_error"):
        facts.append(f"problem: {document['last_error']}")
    extra: Dict[str, Any] = {"facts": facts, "tasks": {
        "counts": counts, "execution": execution,
        "clock": document.get("clock"),
        "assignments": document.get("assignments") or {}}}
    # A task layer that has fallen behind its own clock is a real fault, but a
    # farm with nothing due is not: only an error makes this row unhealthy.
    return (name, HEALTHY, detail, extra)


#: The readings of a balance are rounded one by one: this much is nothing.
_ROUNDING_KWH = 0.0015


def _name_calibration(tasks: Any, snapshot: Any, extra: Dict[str, Any]) -> None:
    """Says with the batteries when the consumption model is calibrated, and
    when the devices do not follow what HARVEST was started with.

    HARVEST puts the PTO factor into each task; the devices read the kWh per km
    and per hour of standing themselves.  A device simulator from before the
    calibration, or one that does not see the same configuration, goes on with
    the nominal values: then the two halves of one model disagree, and a battery
    level means neither.
    """
    try:
        calibration = tasks.energy_calibration()
    except AttributeError:
        return
    if not calibration:
        return
    facts = extra.setdefault("facts", [])
    facts.append(calibration["label"])
    used = next((t.energy_use.get("parameters") for t in snapshot.tractors if t.energy_use), None)
    apart = []
    if calibration.get("applied") and used:
        for name in ("driving_kwh_per_km", "idle_kwh_per_h"):
            wanted, have = calibration.get(name), used.get(name)
            if wanted is not None and have is not None and abs(float(have) - wanted) > 1e-9:
                apart.append(f"{name} {float(have):g} instead of {wanted:g}")
    if apart:
        facts.append("THE DEVICES DO NOT FOLLOW THE CALIBRATION (" + ", ".join(apart)
                     + "): stop HARVEST and start it again, so that the device simulator "
                     "reads the same configuration.")
    extra["energy_calibration"] = {**calibration, "devices_follow": not apart}


def _battery_row(status: Dict[str, Any], snapshot: Any
                 ) -> Optional[tuple[str, str, str, Dict[str, Any]]]:
    """The energy balance of the simulated tractors (simulators/battery.py): an
    estimate, so never better than SIMULATED.  None for real tractors, which
    report their own batteries.
    """
    told = status.get("activity")
    if told is None:
        return None
    name, facts, rows = "Simulated batteries", [], {}
    for t in snapshot.tractors:
        use = t.energy_use
        if not use:
            continue
        explained = (use["start_kwh"] + use["charged_kwh"] - use["v2l_kwh"] - use["driving_kwh"]
                     - use["pto_kwh"] - use["standby_kwh"])
        rows[t.id] = {
            "soc_pct": round(t.soc_pct, 2), "energy_kwh": round(t.energy_kwh, 3), **use,
            "unexplained_kwh": round(t.energy_kwh - explained, 3) + 0.0,       # never "-0.000"
            "odometer_m": (told.get("tractors") or {}).get(t.id, {}).get("distance_m")}
        used = use["driving_kwh"] + use["pto_kwh"] + use["standby_kwh"] + use["v2l_kwh"]
        gap = rows[t.id]["unexplained_kwh"]
        facts.append(
            f"{t.id}: {t.soc_pct:.2f} %, {use['start_kwh']:.2f} + {use['charged_kwh']:.2f} - "
            f"{used:.2f} = {t.energy_kwh:.2f} kWh"
            + (f"; {gap:+.3f} UNEXPLAINED" if abs(gap) > _ROUNDING_KWH else "")
            + ("; EMPTY, stopped" if use["exhausted"] else ""))
    used_model = next((t.energy_use.get("parameters") for t in snapshot.tractors
                       if t.energy_use), None)
    if used_model:
        facts.append("the devices reckon with {driving_kwh_per_km:g} kWh per km, "
                     "{idle_kwh_per_h:g} kWh per hour of standing, and "
                     "{charging_efficiency:.0%} of what a charger delivers".format(**used_model))
    extra = {"facts": facts, "batteries": {"state": told.get("state"), "run": told.get("run"),
                                           "written": told.get("written"),
                                           "failed": told.get("failed"), "tractors": rows}}
    if told.get("accepted") is False or (snapshot.tractors and not rows):
        return (name, FAILED, "The running device simulator is from before this version: its "
                "batteries change only by charging and V2L. Stop HARVEST and start it again.",
                extra)
    if told.get("last_error"):
        return (name, FAILED, "What the tractors did cannot be delivered to their batteries: "
                f"{told['last_error']}. Nothing is lost: the next delivery brings the totals.",
                extra)
    state = told.get("state")
    if state == activity.NONE:
        return (name, INACTIVE, "No farm day is running, so the tractors use no energy.", extra)
    if state == activity.HELD:
        return (name, SIMULATED, "The farm day is paused: no energy flows in or out.", extra)
    total = {k: sum(r[k] for r in rows.values()) for k in (
        "driving_kwh", "pto_kwh", "standby_kwh", "charged_kwh")}
    return (name, SIMULATED, "Estimate from configured consumption, not a measurement. This farm "
            f"day: {total['driving_kwh']:.2f} kWh driving, {total['pto_kwh']:.2f} PTO work, "
            f"{total['standby_kwh']:.2f} standby, {total['charged_kwh']:.2f} charged. Below: start + "
            "charged - used = now.", extra)


def _camera_fact(told: Any) -> Optional[str]:
    """One line about the camera topics on ROS 2, from the simulator's own
    account of them (``sensor_streams``); None when it gave none.  What it says
    it sends -- nothing here subscribes, because a subscriber makes it render."""
    report = sensor_streams.checked(told)
    if report is None:
        return None
    facts = sensor_streams.summary(report)
    if not facts["available"]:
        return f"ROS 2 cameras: not published — {facts['detail']}"
    network = facts.get("network") or {}
    reach = {"loopback": "for programs on this computer",
             "lan": "for every machine on the network",
             "project": "for HARVEST's containers"}.get(network.get("scope") or "")
    where = f"ROS domain {network.get('domain_id', '?')}" + (f", {reach}" if reach else "")
    if not facts["subscribed"]:
        line = (f"ROS 2 cameras: on demand — none of {facts['cameras']} subscribed, so nothing "
                f"is rendered for ROS 2 ({where})")
    else:
        rate = f" at {facts['rate_hz']:g} Hz" if facts.get("rate_hz") else ""
        line = (f"ROS 2 cameras: on demand — {facts['publishing']} of {facts['cameras']} "
                f"sending{rate}, {facts['subscribed']} subscribed ({where})")
        if facts["refused"]:
            line += (f"; {facts['refused']} not rendered, more are subscribed than it renders "
                     "at a time")
        if facts["failed"]:
            line += f"; {facts['failed']} could not be rendered"
        if facts.get("sync") == "reference_time":
            line += "; each picture carries the time of the step it shows"
        elif facts.get("sync"):
            line += "; pictures are stamped with the newest step (the renderer gave no time)"
        check = facts.get("tf_check") or {}
        if check.get("frames") and check.get("max_m") is not None \
                and check.get("max_deg") is not None:
            line += (f"; camera frames against the renderer's over {check['frames']} pictures: "
                     f"at most {check['max_m'] * 1000:.1f} mm, {check['max_deg']:.3f}°")
            if check.get("outside") and check.get("tolerance_m") is not None \
                    and check.get("tolerance_deg") is not None:
                # One step of a driving tractor is tens of millimetres: such a
                # picture was sent with the pose of a neighbouring step.
                line += (f" ({check['outside']} of them more than "
                         f"{check['tolerance_m'] * 1000:g} mm or {check['tolerance_deg']:g}° off)")
        if check.get("withheld"):
            # A frame whose camera stood where another step had it: not sent,
            # the frame after it was taken instead.
            line += (f"; {check['withheld']} frame{'s' if check['withheld'] != 1 else ''} "
                     "withheld because the renderer's camera did not fit its step")
    return line + ". Pictures stay on ROS 2; FIWARE gets none."


#: How many tractors get their own line before the list is summarised.  This is
#: an OPERATIONAL diagnostics view, not a simulation monitor: enough to see that
#: the fleet is synchronised and what the one interesting tractor is doing, and
#: no more.
_ISAAC_FACT_TRACTORS = 6


def _isaac_facts(sim: Dict[str, Any], ros: Dict[str, Any]) -> List[str]:
    """A handful of short lines about the live simulation.

    Everything here is REPORTED by the simulator and the bridge; nothing is
    inferred or recomputed, so a line that disagrees with HARVEST's own view is
    a real disagreement worth seeing rather than a rendering artefact.
    """
    facts: List[str] = []

    model = sim.get("robot_model") or {}
    if model:
        size = ""
        if model.get("length_m") and model.get("width_m"):
            size = f", {model['length_m']:.2g}×{model['width_m']:.2g} m"
        facts.append(f"model: {model.get('id', '?')} "
                     f"({model.get('provider', '?')}{size})")
    if sim.get("physics"):
        facts.append(f"physics: {sim['physics']}")

    view = sim.get("visualization") or {}
    if view.get("state") == "serving" and view.get("viewer_url"):
        facts.append(
            f"WebRTC: enabled, {view['viewer_url']} "
            f"({view.get('signal_port', '?')}/TCP + "
            f"{view.get('stream_port', '?')}/UDP) — open it with the NVIDIA "
            "Isaac Sim WebRTC Streaming Client")
    elif view.get("state") == "failed":
        facts.append(f"WebRTC: FAILED — {view.get('detail', 'no detail')}")
    elif view:
        facts.append("WebRTC: not enabled "
                     "(HARVEST_ISAAC_VIEW_MODE=webrtc to stream)")

    preview = sim.get("preview") or {}
    if preview.get("state") == "running":
        facts.append(
            f"browser preview: publishing, {preview.get('measured_fps', 0):g} fps "
            f"(target {preview.get('target_fps', '?')}), "
            f"{preview.get('frames_published', 0)} frames — Live Farm tab")
    elif preview.get("state") == "disabled":
        facts.append("browser preview: off (HARVEST_ISAAC_PREVIEW=0)")
    elif preview:
        facts.append(f"browser preview: {preview.get('state', '?')}"
                     + (f" ({preview['reason']})" if preview.get("reason") else ""))

    cameras = _camera_fact(sim.get("ros_cameras"))
    if cameras:
        facts.append(cameras)

    if ros:
        facts.append(
            f"ROS 2/DDS: connected, domain {ros.get('domain_id', '?')}, "
            f"{ros.get('rmw', '?')}, transport {ros.get('transport', '?')}")

    synced = sim.get("tractors_synced")
    driveable = sim.get("tractors_driveable")
    if synced is not None:
        run = ("running" if sim.get("state") == "running"
               else str(sim.get("state") or "?"))
        facts.append(
            f"simulation: {run}, {synced} tractor(s) synchronised"
            + (f", {driveable} driveable" if driveable is not None else "")
            + (f", sim time {sim['sim_time_s']:.0f}s"
               if isinstance(sim.get("sim_time_s"), (int, float)) else ""))

    entities = sim.get("entities") or {}
    tractors = [(eid, row) for eid, row in sorted(entities.items())
                if isinstance(row, dict) and row.get("kind") == "tractor"]
    for eid, row in tractors[:_ISAAC_FACT_TRACTORS]:
        pose = row.get("pose") or [0.0, 0.0]
        line = (f"{eid}: {row.get('physical_state', '?')} at "
                f"({pose[0]:.1f}, {pose[1]:.1f})")
        if isinstance(row.get("heading_deg"), (int, float)):
            line += f" hdg {row['heading_deg']:.0f}°"
        if isinstance(row.get("speed_mps"), (int, float)):
            line += f" {row['speed_mps']:.1f} m/s"
        charger = row.get("docked_charger")
        if charger:
            distance = row.get("distance_to_charger_m")
            line += (f" → {charger}"
                     + (f" {distance:.1f} m" if isinstance(distance, (int, float))
                        else ""))
            line += ", docked" if row.get("docked") else ", approaching"
        elif row.get("destination"):
            destination = row["destination"]
            line += f" → ({destination[0]:.1f}, {destination[1]:.1f})"
        if row.get("error"):
            line += f" — {row['error']}"
        facts.append(line)
    if len(tractors) > _ISAAC_FACT_TRACTORS:
        facts.append(f"… and {len(tractors) - _ISAAC_FACT_TRACTORS} more tractor(s)")

    for problem in (sim.get("problems") or [])[:3]:
        facts.append(f"problem: {problem}")
    return facts


# --------------------------------------------------------------------------- #
#  Cross-protocol demonstration
# --------------------------------------------------------------------------- #
class CrossProtocolDemo:
    """Scripted, observable demonstration of the DeviceIO abstraction.

    Sequence (all through the generic ``FleetInterface`` — no protocol code):

    1. read a fleet snapshot and note grid draw + charger power (served over
       **Modbus** in the devices backend);
    2. issue ``REQUEST_CHARGE`` for the lowest-SoC tractor (written over
       **OPC-UA** in the devices backend);
    3. wait until the tractor reports charging and a charger reports power —
       i.e. the OPC-UA command became visible through the Modbus meter;
    4. if Orion-LD is reachable, show the same state change mirrored as
       NGSI-LD (``charging`` on the ElectricTractor entity);
    5. release the charge request and confirm the fleet returns to rest.

    Runs on its own thread; the UI polls :meth:`status` for the step trace.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._thread: Optional[threading.Thread] = None
        self._state: Dict[str, Any] = {"state": "idle", "steps": []}

    # -- public ---------------------------------------------------------------
    def start(self, runtime) -> bool:
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                return False
            self._state = {"state": "running", "started_ts": time.time(),
                           "steps": []}
            self._thread = threading.Thread(
                target=self._run, args=(runtime,), name="crossproto-demo",
                daemon=True)
            self._thread.start()
            return True

    def status(self) -> Dict[str, Any]:
        with self._lock:
            return json.loads(json.dumps(self._state))   # deep copy

    # -- internals ------------------------------------------------------------
    def _step(self, title: str, status: str, detail: str = "",
              data: Optional[Dict[str, Any]] = None) -> None:
        with self._lock:
            self._state["steps"].append({
                "ts": time.time(), "title": title, "status": status,
                "detail": detail, "data": data or {},
            })

    def _finish(self, ok: bool, summary: str) -> None:
        with self._lock:
            self._state["state"] = "passed" if ok else "failed"
            self._state["summary"] = summary
            self._state["finished_ts"] = time.time()

    def _grid_view(self, snap) -> Dict[str, Any]:
        return {
            "grid_draw_kw": round(snap.grid.grid_draw_kw, 2),
            "pv_kw": round(snap.grid.pv_kw, 2),
            "chargers": {c.id: round(c.power_kw, 2) for c in snap.chargers},
        }

    @staticmethod
    def _why_no_charge(snap, tractor_id: str) -> str:
        """What the last reading shows of a charge that was asked for and not seen."""
        on = next((c for c in snap.chargers if c.occupied_by == tractor_id), None)
        if on is None:
            taken = ", ".join(f"{c.id}: {c.occupied_by or 'free'}" for c in snap.chargers)
            return (f"no charger took {tractor_id} on within 25 s ({taken or 'no charger'}): "
                    f"the request was accepted and is released again")
        if on.power_kw <= 0.05:
            unmet = (snap.grid.energy or {}).get("unmet_charging_kw")
            limited = (f": the supply is limited, {float(unmet):.2f} kW of charging demand "
                       f"is not served" if isinstance(unmet, (int, float)) and unmet > 0.05 else "")
            return f"{tractor_id} is on {on.id}, which delivers no power{limited}"
        return (f"{tractor_id} is on {on.id} ({on.power_kw:.2f} kW) but does not report "
                f"charging")

    def _run(self, runtime) -> None:
        try:
            protocols = {d["id"]: d["protocol"] for d in runtime.device_diagnostics()}
            snap = runtime.snapshot()
            candidates = [t for t in snap.tractors if t.available and not t.charging]
            if not candidates:
                self._finish(False, "no available non-charging tractor to demonstrate with")
                return
            if (runtime.status().get("activity") or {}).get("state") == activity.HELD:
                self._finish(False, "the farm day is paused, so no energy flows: start the "
                                    "simulator again and repeat this")
                return
            if snap.chargers and not snap.free_chargers():
                # A request would only wait (the charging policy, or a person,
                # has every charger in use): say so instead of timing out.
                taken = ", ".join(f"{c.id}: {c.occupied_by}" for c in snap.chargers)
                self._finish(False, f"no charger is free ({taken}), so a charge request would "
                                    f"only wait: repeat this when a charger is free")
                return
            tractor = min(candidates, key=lambda t: t.soc_pct)
            t_proto = protocols.get(tractor.id, "?")
            meter_proto = protocols.get("grid", "?")

            self._step(
                "Baseline read", "ok",
                f"grid meter via {meter_proto}: draw {snap.grid.grid_draw_kw:.2f} kW; "
                f"{tractor.id} at {tractor.soc_pct:.1f}% SoC (via {t_proto})",
                self._grid_view(snap))
            baseline_draw = snap.grid.grid_draw_kw

            acks = runtime.submit([Command.request_charge(tractor.id)])
            if not acks[0].accepted:
                self._step("Charge command", "fail",
                           f"REQUEST_CHARGE({tractor.id}) rejected: {acks[0].reason}")
                self._finish(False, "charge command rejected")
                return
            self._step(
                "Charge command", "ok",
                f"REQUEST_CHARGE({tractor.id}) accepted — written via {t_proto} "
                "through the common DeviceIO seam")

            deadline = time.time() + 25.0
            charging_snap = None
            while time.time() < deadline:
                time.sleep(1.0)
                snap = runtime.snapshot()
                t = snap.tractor(tractor.id)
                active = [c for c in snap.chargers if c.power_kw > 0.05]
                if t.charging and active:
                    charging_snap = snap
                    break
            if charging_snap is None:
                why = self._why_no_charge(snap, tractor.id)
                self._step("Cross-protocol effect", "fail", why, self._grid_view(snap))
                runtime.submit([Command.release_charge(tractor.id)])
                self._finish(False, "charging not observed: " + why)
                return
            active = [c for c in charging_snap.chargers if c.power_kw > 0.05]
            self._step(
                "Cross-protocol effect", "ok",
                f"{tractor.id} charging at {active[0].id} "
                f"({active[0].power_kw:.2f} kW); grid draw "
                f"{baseline_draw:.2f} → {charging_snap.grid.grid_draw_kw:.2f} kW "
                f"— observed via {meter_proto}",
                self._grid_view(charging_snap))

            # FIWARE reflection (optional — reported honestly either way).
            if _http_get_json(f"{orion_url()}/version", timeout=2.0) is None:
                self._step("FIWARE reflection", "skip",
                           "Orion-LD not running — start the fiware profile to "
                           "see the same state as NGSI-LD")
            else:
                entity_url = (f"{orion_url()}/ngsi-ld/v1/entities/"
                              f"urn:ngsi-ld:ElectricTractor:{tractor.id}"
                              "?options=keyValues")
                # The sync daemon pushes every ~2 s; give it a few cycles.
                entity = None
                for _ in range(5):
                    entity = _http_get_json(entity_url, timeout=3.0)
                    if entity and entity.get("charging"):
                        break
                    time.sleep(2.0)
                if entity and entity.get("charging"):
                    self._step("FIWARE reflection", "ok",
                               f"urn:ngsi-ld:ElectricTractor:{tractor.id} shows "
                               "charging=true in the context broker",
                               {"entity": {k: entity.get(k) for k in
                                           ("socPct", "charging", "energyKwh")}})
                elif entity is None:
                    self._step("FIWARE reflection", "fail",
                               f"broker is up but has no entity for {tractor.id} "
                               "— is the fiware-sync service running?")
                else:
                    self._step("FIWARE reflection", "fail",
                               "entity did not reflect charging=true in time "
                               "(is the fiware-sync service healthy?)")

            runtime.submit([Command.release_charge(tractor.id)])
            time.sleep(2.0)
            snap = runtime.snapshot()
            self._step(
                "Release", "ok",
                f"RELEASE_CHARGE({tractor.id}) issued; grid draw back to "
                f"{snap.grid.grid_draw_kw:.2f} kW", self._grid_view(snap))

            failed = [s for s in self.status()["steps"] if s["status"] == "fail"]
            self._finish(not failed,
                         "command in over one protocol, effect observed over the "
                         "other, mirrored to NGSI-LD — all through one DeviceIO seam"
                         if not failed else "one or more steps failed")
        except Exception as exc:
            self._step("Demo error", "fail", str(exc))
            self._finish(False, f"demo crashed: {exc}")


DEMO = CrossProtocolDemo()
